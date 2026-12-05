import FastQwenKit
import Foundation

func usage() -> Never {
  FileHandle.standardError.write("""
    fastqwen-swift (Swift + Metal engine for Qwen4-35B-A3B-FP8)
      -m DIR             model directory
      -p TEXT            user prompt (chat template applied)    --raw: use -p as raw text
      --system TEXT      optional system prompt                  --effort off|low|high|xhigh (default high)
      -n N               max new tokens (default 512)
      --temp T --top-k K --top-p P --presence P --seed S   (temp 0 = greedy)
      --fp8-dense M      none|main|all: re-quantize BF16 projections to block FP8 on the GPU (default none)
      --chunk N          prefill chunk (default 4096)     --ctx N   max context (default 16384)
      --test-ids a,b,c --dump FILE [--prefill]     per-position logits for validation
      --tokenize FILE    print token ids of a text file (tokenizer check)
      --bench N          greedy-decode N tokens and report speed
      -f FILE            read the prompt text from FILE
      --prompt-tokens N  repeat/truncate the prompt token ids to exactly N tokens (long-context benchmarks)
      --report N         print throughput every N tokens during prefill and decode
      --mtp              speculative decoding with the model's MTP head (lossless)

    """.data(using: .utf8)!)
  exit(1)
}

var dir = "", prompt = "", system = "", effort = "high", testIds = "", dump = "", tokFile = ""
var raw = false, prefillTest = false
var maxNew = 512, bench = 0, promptTokens = 0, report = 0
var temp: Float = 1.0, topK = 20, topP: Float = 0.95, presence: Float = 0
var seed: UInt64 = 1234
var opts = ModelOptions()
var args = Array(CommandLine.arguments.dropFirst())
var i = 0
func next() -> String { i += 1; guard i < args.count else { usage() }; return args[i] }
while i < args.count {
  switch args[i] {
  case "-m": dir = next()
  case "-p": prompt = next()
  case "--system": system = next()
  case "--raw": raw = true
  case "--effort": effort = next()
  case "-n": maxNew = Int(next())!
  case "--temp": temp = Float(next())!
  case "--top-k": topK = Int(next())!
  case "--top-p": topP = Float(next())!
  case "--presence": presence = Float(next())!
  case "--seed": seed = UInt64(next())!
  case "--fp8-dense": opts.denseFP8 = DenseFP8(rawValue: next()) ?? .none
  case "--chunk": opts.maxChunk = Int(next())!
  case "--ctx": opts.maxContext = Int(next())!
  case "--test-ids": testIds = next()
  case "--dump": dump = next()
  case "--prefill": prefillTest = true
  case "--tokenize": tokFile = next()
  case "--bench": bench = Int(next())!
  case "-f": prompt = String(decoding: try Data(contentsOf: URL(fileURLWithPath: next())), as: UTF8.self)
  case "--prompt-tokens": promptTokens = Int(next())!
  case "--report": report = Int(next())!
  case "--mtp": opts.mtp = true
  default: usage()
  }
  i += 1
}
if dir.isEmpty { usage() }

if !tokFile.isEmpty {
  let tok = try Tokenizer(dir: dir)
  let text = String(decoding: try Data(contentsOf: URL(fileURLWithPath: tokFile)), as: UTF8.self)
  print(tok.encode(text, allowSpecial: false).map(String.init).joined(separator: ","))
  exit(0)
}

let model = try Model(dir: dir, options: opts)
let cfg = model.cfg
if let tstr = ProcessInfo.processInfo.environment["FQ_DEBUG_QKV"] {
  let T = Int(tstr)!
  let x = (0..<(T * cfg.hidden)).map { Float(sin(Double($0) * 0.37)) }
  let y = model.debugQKV(x, T: T)
  try y.withUnsafeBufferPointer { try Data(buffer: $0).write(to: URL(fileURLWithPath: dump)) }
  exit(0)
}

if !testIds.isEmpty {
  let ids = testIds.split(separator: ",").map { Int($0)! }
  var all: [Float] = []
  if prefillTest {
    var s = 0
    while s < ids.count {
      let e = min(ids.count, s + opts.maxChunk)
      all += model.forward(Array(ids[s..<e]), allLogits: true)
      s = e
    }
  } else {
    for id in ids { all += model.forward([id]) }
  }
  try all.withUnsafeBufferPointer { try Data(buffer: $0).write(to: URL(fileURLWithPath: dump)) }
  FileHandle.standardError.write("wrote \(ids.count) x \(cfg.vocab) logits to \(dump)\n".data(using: .utf8)!)
  exit(0)
}

// ---------------- sampling
struct RNG { var s: UInt64; mutating func next() -> Double { s = s &* 6364136223846793005 &+ 1442695040888963407; return Double(s >> 11) / Double(1 << 53) } }
var rng = RNG(s: seed)
var seen = [Bool](repeating: false, count: cfg.vocab)
func sample(_ lgIn: [Float]) -> Int {
  var lg = lgIn
  if presence != 0 { for i in 0..<lg.count where seen[i] { lg[i] -= presence } }
  var best = 0
  if temp <= 0 {
    var bv = -Float.infinity
    for i in 0..<lg.count where lg[i] > bv { bv = lg[i]; best = i }
  } else {
    let K = topK > 0 ? min(topK, lg.count) : lg.count
    let idx = Array((0..<lg.count).sorted { lg[$0] > lg[$1] }.prefix(K))
    let mx = lg[idx[0]]
    var p = idx.map { Double(exp((lg[$0] - mx) / temp)) }
    let sum = p.reduce(0, +)
    var cum = 0.0, cut = K
    for j in 0..<K { cum += p[j] / sum; if cum >= Double(topP) { cut = j + 1; break } }
    p = Array(p.prefix(cut))
    var r = rng.next() * p.reduce(0, +)
    best = idx[cut - 1]
    for j in 0..<cut { r -= p[j]; if r <= 0 { best = idx[j]; break } }
  }
  seen[best] = true
  return best
}

let tok = try Tokenizer(dir: dir)
var ids = raw ? tok.encode(prompt, allowSpecial: true) : tok.chatPrompt(system: system, user: prompt, effort: effort)
if promptTokens > 0 && !ids.isEmpty { let src = ids; ids = (0..<promptTokens).map { src[$0 % src.count] } }
let imEnd = tok.special("<|im_end|>") ?? -1, eot = tok.special("<|endoftext|>") ?? -1
FileHandle.standardError.write("[fq-swift] prompt: \(ids.count) tokens\n".data(using: .utf8)!)
var logits: [Float] = []
let t0 = Date()
var s = 0, lastR = 0, tR = t0
while s < ids.count {
  let e = min(ids.count, s + opts.maxChunk)
  logits = model.forward(Array(ids[s..<e]))
  s = e
  if report > 0 && (s / report != lastR / report || s == ids.count) {
    let t = Date()
    FileHandle.standardError.write(String(format: "[fq-swift] prefill %6d/%d  %.1f tok/s (last %d: %.1f tok/s)\n", s, ids.count,
      Double(s) / t.timeIntervalSince(t0), s - lastR, Double(s - lastR) / t.timeIntervalSince(tR)).data(using: .utf8)!)
    tR = t; lastR = s
  }
}
let tp = Date().timeIntervalSince(t0)
FileHandle.standardError.write(String(format: "[fq-swift] prefill %.1f tok/s (%.2fs)\n", Double(ids.count) / tp, tp).data(using: .utf8)!)
if bench > 0 { temp = 0; maxNew = bench }

var pending: [UInt8] = []
func emit(_ b: [UInt8]) {
  pending += b
  // hold back an incomplete trailing UTF-8 sequence
  var cut = pending.count
  var k = 1
  while k <= 4 && k <= pending.count {
    let c = pending[pending.count - k]
    if c & 0xC0 == 0x80 { k += 1; continue }
    let need = c < 0x80 ? 1 : (c >> 5 == 6 ? 2 : (c >> 4 == 14 ? 3 : (c >> 3 == 30 ? 4 : 1)))
    if k < need { cut = pending.count - k }
    break
  }
  FileHandle.standardOutput.write(Data(pending[0..<cut]))
  pending.removeFirst(cut)
}
if !raw && bench == 0 && effort != "off" { emit(Array("<think>".utf8)) }
var nGen = 0
let tg0 = Date()
var tRd = tg0
let idsOut: FileHandle? = ProcessInfo.processInfo.environment["FQ_IDS_OUT"].flatMap {
  FileManager.default.createFile(atPath: $0, contents: nil); return FileHandle(forWritingAtPath: $0) }
func logId(_ t: Int) { idsOut?.write((nGen == 0 ? "\(t)" : ",\(t)").data(using: .utf8)!) }
if model.mtpOn {
  // MTP speculative decoding, depth 1: draft d for the token after `cur`, verify [cur, d] in one forward.
  // Accept iff the main model's own sample there equals d -> output distribution unchanged.
  let V = cfg.vocab
  var steps = 0, acc = 0, stop = false
  func put(_ t: Int) {
    if bench == 0 && (t == imEnd || t == eot) { stop = true; return }
    if bench == 0 { emit(tok.idToBytes[t]) }
    logId(t)
    nGen += 1
    if report > 0 && nGen % report == 0 {
      let t2 = Date()
      FileHandle.standardError.write(String(format: "[fq-swift] decode %6d tokens (ctx %d)  avg %.2f tok/s, last %d: %.2f tok/s, accept %.1f%%\n",
        nGen, ids.count + nGen, Double(nGen) / t2.timeIntervalSince(tg0), report, Double(report) / t2.timeIntervalSince(tRd),
        100.0 * Double(acc) / Double(max(1, steps))).data(using: .utf8)!)
      tRd = t2
    }
    if nGen >= maxNew { stop = true }
  }
  var cur = sample(logits)
  var pend = [cur]
  while true {
    put(cur)
    if stop { break }
    let d = model.mtpDraft(pend)
    let lg = model.specForward([cur, d])
    let s1 = sample(Array(lg[0..<V]))
    steps += 1
    if s1 == d {
      acc += 1
      put(d)
      if stop { break }
      cur = sample(Array(lg[V..<(2 * V)]))
      pend = [d, cur]
    } else {
      model.specReject()
      cur = s1
      pend = [s1]
    }
  }
  let tg = Date().timeIntervalSince(tg0)
  print("")
  FileHandle.standardError.write(String(format: "[fq-swift] decode %d tokens, %.2f tok/s | MTP accept %.1f%% (%d/%d), %.2f tokens/step\n",
    nGen, Double(nGen) / tg, 100.0 * Double(acc) / Double(max(1, steps)), acc, steps, Double(nGen) / Double(max(1, steps))).data(using: .utf8)!)
  exit(0)
}
while nGen < maxNew {
  let nxt = sample(logits)
  if bench == 0 && (nxt == imEnd || nxt == eot) { break }
  if bench == 0 { emit(tok.idToBytes[nxt]) }
  logId(nxt)
  logits = model.forward([nxt])
  nGen += 1
  if report > 0 && nGen % report == 0 {
    let t = Date()
    FileHandle.standardError.write(String(format: "[fq-swift] decode %6d tokens (ctx %d)  avg %.2f tok/s, last %d: %.2f tok/s\n",
      nGen, ids.count + nGen, Double(nGen) / t.timeIntervalSince(tg0), report, Double(report) / t.timeIntervalSince(tRd)).data(using: .utf8)!)
    tRd = t
  }
}
let tg = Date().timeIntervalSince(tg0)
if model.profile && model.profN > 0 {
  let n = Double(model.profN)
  FileHandle.standardError.write(String(format: "[fq-swift] per call: wall %.2f ms, CPU encode %.2f ms, GPU %.2f ms (last cmd buffer only for prefill)\n",
    model.profWall / n * 1e3, model.profEncode / n * 1e3, model.profGPU / n * 1e3).data(using: .utf8)!)
  let (bw, ms) = model.benchLMHead(iters: 20)
  FileHandle.standardError.write(String(format: "[fq-swift] lm_head GEMV: %.1f GB/s (%.2f ms)\n", bw, ms).data(using: .utf8)!)
  FileHandle.standardError.write(String(format: "[fq-swift] MoE decode layer: %.3f ms\n", model.benchMoE(iters: 40)).data(using: .utf8)!)
}
print("")
FileHandle.standardError.write(String(format: "[fq-swift] decode %d tokens, %.2f tok/s\n", nGen, Double(nGen) / tg).data(using: .utf8)!)
