import Foundation

/// tiktoken-style byte-level BPE for Qwen4 (tiktoken.model + 276 special slots) with a hand-written equivalent of
///   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
public final class Tokenizer {
  private var ranks: [[UInt8]: Int] = [:]
  public private(set) var idToBytes: [[UInt8]] = []
  private var specials: [([UInt8], Int)] = []  // longest first
  private var specialMap: [String: Int] = [:]

  public init(dir: String) throws {
    let data = try Data(contentsOf: URL(fileURLWithPath: dir + "/tiktoken.model"))
    let text = String(decoding: data, as: UTF8.self)
    for line in text.split(separator: "\n") {
      let parts = line.split(separator: " ")
      guard parts.count == 2, let r = Int(parts[1]), let b = Data(base64Encoded: String(parts[0])) else { continue }
      let bytes = [UInt8](b)
      ranks[bytes] = r
      if idToBytes.count <= r { idToBytes += Array(repeating: [], count: r + 1 - idToBytes.count) }
      idToBytes[r] = bytes
    }
    let first = idToBytes.count
    var known: [Int: String] = [:]
    if let tc = try? Data(contentsOf: URL(fileURLWithPath: dir + "/tokenizer_config.json")),
       let j = try? JSONSerialization.jsonObject(with: tc) as? [String: Any],
       let atd = j["added_tokens_decoder"] as? [String: [String: Any]] {
      for (k, v) in atd { if let id = Int(k), let c = v["content"] as? String { known[id] = c } }
    }
    for id in first..<(first + 276) {
      let s = known[id] ?? "<|reserved_token_\(id)|>"
      idToBytes.append(Array(s.utf8))
      specialMap[s] = id
      specials.append((Array(s.utf8), id))
    }
    specials.sort { $0.0.count > $1.0.count }
  }

  public func special(_ s: String) -> Int? { specialMap[s] }

  // 1 = L, 2 = M, 3 = N, 0 = other
  @inline(__always) private static func cat(_ u: Unicode.Scalar) -> Int {
    switch u.properties.generalCategory {
    case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter: return 1
    case .nonspacingMark, .spacingMark, .enclosingMark: return 2
    case .decimalNumber, .letterNumber, .otherNumber: return 3
    default: return 0
    }
  }
  @inline(__always) private static func isWS(_ c: UInt32) -> Bool {
    return (c >= 0x9 && c <= 0xD) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A)
      || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000
  }

  func pretokenize(_ bytes: [UInt8]) -> [ArraySlice<UInt8>] {
    // decode UTF-8 (lossy, like the C++ engine) keeping byte offsets
    var cps: [UInt32] = [], cats: [Int] = [], offs: [Int] = []
    var i = 0
    while i < bytes.count {
      let c = bytes[i]
      var cp: UInt32, n: Int
      if c < 0x80 { cp = UInt32(c); n = 1 }
      else if c >> 5 == 6 { cp = UInt32(c & 0x1F); n = 2 }
      else if c >> 4 == 14 { cp = UInt32(c & 0x0F); n = 3 }
      else if c >> 3 == 30 { cp = UInt32(c & 0x07); n = 4 }
      else { cp = 0xFFFD; n = 1 }
      if i + n > bytes.count { cp = 0xFFFD; n = 1 }
      if n > 1 { for k in 1..<n { cp = (cp << 6) | UInt32(bytes[i + k] & 0x3F) } }
      offs.append(i)
      cps.append(cp)
      cats.append(Unicode.Scalar(cp).map { Tokenizer.cat($0) } ?? 0)
      i += n
    }
    offs.append(bytes.count)
    let n = cps.count
    var out: [ArraySlice<UInt8>] = []
    func isLM(_ k: Int) -> Bool { cats[k] == 1 || cats[k] == 2 }
    func isPunct(_ k: Int) -> Bool { !Tokenizer.isWS(cps[k]) && cats[k] == 0 }
    func lower(_ c: UInt32) -> UInt32 { (c >= 65 && c <= 90) ? c + 32 : c }
    var p = 0
    while p < n {
      var end = 0
      if cps[p] == 0x27, p + 1 < n {  // '
        let a = lower(cps[p + 1]), b = p + 2 < n ? lower(cps[p + 2]) : 0
        if a == 0x73 || a == 0x74 || a == 0x6D || a == 0x64 { end = p + 2 }  // s t m d
        else if (a == 0x72 && b == 0x65) || (a == 0x76 && b == 0x65) || (a == 0x6C && b == 0x6C) { end = p + 3 }  // re ve ll
      }
      if end == 0 {
        let opt = cps[p] != 13 && cps[p] != 10 && cats[p] != 1 && cats[p] != 3
        var j = -1
        if opt && p + 1 < n && isLM(p + 1) { j = p + 1 } else if isLM(p) { j = p }
        if j >= 0 { var k = j; while k < n && isLM(k) { k += 1 }; end = k }
      }
      if end == 0 && cats[p] == 3 { end = p + 1 }
      if end == 0 {
        var j = p
        if cps[j] == 0x20 && j + 1 < n && isPunct(j + 1) { j += 1 }
        if isPunct(j) {
          var k = j
          while k < n && isPunct(k) { k += 1 }
          while k < n && (cps[k] == 13 || cps[k] == 10) { k += 1 }
          end = k
        }
      }
      if end == 0 && Tokenizer.isWS(cps[p]) {
        var k = p
        while k < n && Tokenizer.isWS(cps[k]) { k += 1 }
        var lastNL = -1
        for q in p..<k where cps[q] == 13 || cps[q] == 10 { lastNL = q }
        if lastNL >= 0 { end = lastNL + 1 }
        else if k == n { end = k }
        else if k - p >= 2 { end = k - 1 }
        else { end = k }
      }
      if end == 0 { end = p + 1 }
      out.append(bytes[offs[p]..<offs[end]])
      p = end
    }
    return out
  }

  private func bpe(_ piece: ArraySlice<UInt8>, _ out: inout [Int]) {
    let arr = Array(piece)
    if let r = ranks[arr] { out.append(r); return }
    var b = Array(0...arr.count)
    func rankOf(_ i: Int) -> Int {
      if i + 2 >= b.count { return Int.max }
      return ranks[Array(arr[b[i]..<b[i + 2]])] ?? Int.max
    }
    var r = (0..<b.count).map { rankOf($0) }
    while b.count > 2 {
      var best = Int.max, bi = 0
      for i in 0..<(b.count - 2) where r[i] < best { best = r[i]; bi = i }
      if best == Int.max { break }
      b.remove(at: bi + 1)
      r.remove(at: bi + 1)
      r[bi] = rankOf(bi)
      if bi > 0 { r[bi - 1] = rankOf(bi - 1) }
    }
    for i in 0..<(b.count - 1) { out.append(ranks[Array(arr[b[i]..<b[i + 1]])]!) }
  }

  public func encode(_ text: String, allowSpecial: Bool) -> [Int] {
    let bytes = Array(text.utf8)
    var out: [Int] = []
    func plain(_ s: ArraySlice<UInt8>) { for piece in pretokenize(Array(s)) { bpe(piece, &out) } }
    if !allowSpecial { plain(bytes[...]); return out }
    var start = 0, i = 0
    while i < bytes.count {
      var matched = false
      if bytes[i] == 0x3C {  // <
        for (sp, id) in specials where i + sp.count <= bytes.count && bytes[i..<(i + sp.count)].elementsEqual(sp) {
          if i > start { plain(bytes[start..<i]) }
          out.append(id)
          i += sp.count
          start = i
          matched = true
          break
        }
      }
      if !matched { i += 1 }
    }
    if start < bytes.count { plain(bytes[start...]) }
    return out
  }

  public func decodeBytes(_ ids: [Int]) -> [UInt8] { ids.flatMap { $0 >= 0 && $0 < idToBytes.count ? idToBytes[$0] : [] } }

  /// Qwen4 chat protocol (encoding_qwen4.py): reasoning-effort system line, optional system, one user turn.
  public func chatPrompt(system: String, user: String, effort: String) -> [Int] {
    var ids: [Int] = []
    func sp(_ s: String) { ids += encode(s, allowSpecial: true) }
    func dt(_ s: String) { ids += encode(s, allowSpecial: false) }
    if !effort.isEmpty { sp("<|im_start|>system\n"); dt("Reasoning effort is set to \(effort)."); sp("<|im_end|>\n") }
    if !system.isEmpty { sp("<|im_start|>system\n"); dt(system); sp("<|im_end|>\n") }
    sp("<|im_start|>user\n"); dt(user); sp("<|im_end|>\n")
    sp("<|im_start|>assistant\n"); sp("<think>")
    if effort == "off" { sp("</think>") }
    return ids
  }
}
