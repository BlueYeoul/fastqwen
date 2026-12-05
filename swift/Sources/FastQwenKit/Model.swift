import Foundation
import Metal

// argument structs (layout mirrors the MSL structs: all 4-byte fields)
struct GemvArgs { var rows, cols, scols, T, ystride, xstride: UInt32 }
struct GemmArgs { var T, R, K, scols, isfp8: UInt32 }
struct MoeArgs { var hidden, inter, K, gscols, dscols, accum, T: UInt32 }
struct HcArgs { var hs, hc: UInt32; var eps: Float; var nd, ni, dfp8, dscols, ifp8, iscols, ncols: UInt32 }
struct HcUpArgs { var hs, hc, K, fp8, scols: UInt32 }
struct DnArgs { var T, C, nk, nv, dk, dv, vd: UInt32; var eps: Float }
struct AttnArgs {
  var T, pos0, nh, nkv, hd, rot: UInt32
  var theta, eps: Float
  var ih, id, G, gbudget, maxsel: UInt32
  var ms1: UInt32 = 0, ms2: UInt32 = 0  // M-RoPE sections (text only here: all three positions are equal)
}
struct ExpertPtrs { var g, gs, u, us, d, ds: UInt64 }

/// A projection weight on the GPU: BF16 or block-FP8 (+ scale), possibly re-quantised into an owned buffer.
struct Lin {
  var fp8: Bool
  var rows: Int, cols: Int
  var w: MTLBuffer, wOff: Int
  var s: MTLBuffer?, sOff: Int = 0
  var scols: Int = 0
  var bytes: Int { fp8 ? rows * cols : rows * cols * 2 }
}

public enum DenseFP8: String { case none, main, all }

public struct ModelOptions {
  public var maxChunk = 4096
  public var maxContext = 16384
  public var denseFP8: DenseFP8 = .none
  public var verbose = true
  public var mtp = false  // load the MTP head for speculative decoding
  public init() {}
}

struct GatedResW { var norm: MTLBuffer; var down: Lin; var up: Lin; var inject: Lin? }
struct LinAttnW { var qkv, z, b, a, out: Lin; var convW, negA, dtb, normW: MTLBuffer }
struct FullAttnW { var q, k, v, o, idx: Lin; var qn, kn, iqn, ikn: MTLBuffer }
struct MoEW {
  var router: Lin
  var gate: [Lin], up: [Lin], down: [Lin]
  var shGate, shUp, shDown, shG: Lin
  var table: MTLBuffer  // [E] ExpertPtrs
}
final class PLEW {
  var shards: [UnsafePointer<UInt8>] = []
  var shardRows = 0, rowDim = 0
  var scale: Float = 1
  var mult: [Int64] = [], sizes: [Int64] = [], offsets: [Int64] = []
  var key: Lin!, value: Lin!
  var normKey: MTLBuffer!, normQuery: MTLBuffer!, normConv: MTLBuffer!, convW: MTLBuffer!
}
struct LayerW {
  var attnHC: GatedResW, mlpHC: GatedResW
  var full: Bool
  var lin: LinAttnW?
  var att: FullAttnW?
  var moe: MoEW
  var ple: PLEW?
}

public final class Model {
  public let cfg: Config
  public let gpu: GPU
  let st: SafeTensors
  let opt: ModelOptions
  var layers: [LayerW] = []
  var embed: TensorRef!
  var lmHead: Lin!
  var finalMix: GatedResW!
  var ownedBuffers: [MTLBuffer] = []
  // MTP head (multi-token prediction): fc_embedding/fc_hidden + one full-attention MoE layer (layers[nLayers]) + mixer
  public private(set) var mtpOn = false
  var fcEmb: Lin!, fcHid: Lin!, normEmb: MTLBuffer!, normHid: MTLBuffer!, mtpMix: GatedResW!
  var bHmIn: MTLBuffer!, bMtpTok: MTLBuffer!  // main-model final H rows ([row 0] = H of the token before the chunk)
  var linSck: [MTLBuffer?] = [], linConvCk: [MTLBuffer?] = [], pleConvCk: [MTLBuffer?] = []  // rollback checkpoints
  var ck: UInt32 = 0xFFFF_FFFF
  var hlastRow = 0, mtpRow = 0, mtpPos = 0, specT = 0

  // scratch (sized for maxChunk tokens)
  var bH: MTLBuffer!
  var bHn: MTLBuffer!
  var bM: MTLBuffer!
  var bA: MTLBuffer!
  var bMixed: MTLBuffer!
  var bY: MTLBuffer!
  var bZ: MTLBuffer!
  var bQKV: MTLBuffer!
  var bDZ: MTLBuffer!
  var bDB: MTLBuffer!
  var bDA: MTLBuffer!
  var bCore: MTLBuffer!
  var bQG: MTLBuffer!
  var bK: MTLBuffer!
  var bV: MTLBuffer!
  var bQ: MTLBuffer!
  var bGate: MTLBuffer!
  var bIQK: MTLBuffer!
  var bIQ: MTLBuffer!
  var bAttn: MTLBuffer!
  var bSel: MTLBuffer!
  var bCnt: MTLBuffer!
  var bSC: MTLBuffer!
  var bLogitsE: MTLBuffer!
  var bIds: MTLBuffer!
  var bWts: MTLBuffer!
  var bMoeH: MTLBuffer!
  var bSG: MTLBuffer!
  var bSU: MTLBuffer!
  var bSGate: MTLBuffer!
  var bXe: MTLBuffer!
  var bGe: MTLBuffer!
  var bUe: MTLBuffer!
  var bDe: MTLBuffer!
  var bIdxE: MTLBuffer!
  var bWE: MTLBuffer!
  var bPleE: MTLBuffer!
  var bPleKey: MTLBuffer!
  var bPleVal: MTLBuffer!
  var bPleQn: MTLBuffer!
  var bPleGV: MTLBuffer!
  var bPleGVN: MTLBuffer!
  var bTok: MTLBuffer!
  var bLogits: MTLBuffer!
  var bR: MTLBuffer!
  var bAttnPart: MTLBuffer!
  static let splitT = 16, maxSplit = 32, scoreRows = 1024
  let fuse = ProcessInfo.processInfo.environment["FQ_NOFUSE"] == nil
  var sharedSlot = false  // shared expert runs as routed slot K (FP8 shared weights with the routed shapes)
  // state
  var linConv: [MTLBuffer?] = [], linS: [MTLBuffer?] = []
  var kCache: [MTLBuffer?] = [], vCache: [MTLBuffer?] = [], ikCache: [MTLBuffer?] = [], kcCache: [MTLBuffer?] = []
  var ropePos: MTLBuffer? = nil
  var pleConv: [MTLBuffer?] = []
  public private(set) var history: [Int] = []
  public var profile = ProcessInfo.processInfo.environment["FQ_PROFILE"] != nil
  public var profEncode = 0.0, profGPU = 0.0, profWall = 0.0, profN = 0
  var maxSel = 0, maxGroups = 0, logitRows = 1

  public init(dir: String, options: ModelOptions = ModelOptions()) throws {
    let t0 = Date()
    opt = options
    let c = try Config.load(dir: dir)
    let gpuL = try GPU()
    let stL = try SafeTensors(dir: dir, device: gpuL.device)
    cfg = c
    gpu = gpuL
    st = stL
    let st = stL, gpu = gpuL
    let P = "model.language_model."
    embed = try st.get(P + "embed_tokens.weight")

    func lin(_ name: String) throws -> Lin {
      let t = try st.get(name + ".weight")
      precondition(t.offset % 8 == 0, "tensor \(name) not 8-byte aligned")
      if t.dtype == .BF16 { return Lin(fp8: false, rows: t.shape[0], cols: t.shape[1], w: st.buffer(t), wOff: t.offset) }
      guard t.dtype == .F8_E4M3 else { throw FQError.msg("unsupported dtype \(name)") }
      let s = try st.get(name + ".weight_scale_inv")
      return Lin(fp8: true, rows: t.shape[0], cols: t.shape[1], w: st.buffer(t), wOff: t.offset, s: st.buffer(s),
                 sOff: s.offset, scols: s.shape[1])
    }
    func fbuf(_ a: [Float]) -> MTLBuffer {
      let b = gpu.device.makeBuffer(bytes: a, length: max(4, a.count * 4), options: .storageModeShared)!
      return b
    }
    func vec(_ name: String, add: Float = 0) throws -> MTLBuffer { fbuf(try st.floats(name, add: add)) }
    func gres(_ pre: String, _ combine: Bool) throws -> GatedResW {
      GatedResW(norm: try vec(pre + "hc_norm.weight", add: 1), down: try lin(pre + "input_mix_weight_down"),
                up: try lin(pre + "input_mix_weight_up"), inject: combine ? try lin(pre + "block_inject_weight") : nil)
    }
    lmHead = try lin("lm_head")
    finalMix = try gres(P + "hyper_connection_mixer.", false)
    func loadLayer(_ pre: String, full: Bool, withPle: Bool) throws -> LayerW {
      var linW: LinAttnW? = nil, attW: FullAttnW? = nil
      if !full {
        let a = pre + "linear_attn."
        var negA = try st.floats(a + "A_log")
        negA = negA.map { -exp($0) }
        linW = LinAttnW(qkv: try lin(a + "in_proj_qkv"), z: try lin(a + "in_proj_z"), b: try lin(a + "in_proj_b"),
                        a: try lin(a + "in_proj_a"), out: try lin(a + "out_proj"), convW: try vec(a + "conv1d.weight"),
                        negA: fbuf(negA), dtb: try vec(a + "dt_bias"), normW: try vec(a + "norm.weight"))
      } else {
        let a = pre + "self_attn."
        attW = FullAttnW(q: try lin(a + "q_proj"), k: try lin(a + "k_proj"), v: try lin(a + "v_proj"),
                         o: try lin(a + "o_proj"), idx: try lin(a + "indexer.index_qk_proj"),
                         qn: try vec(a + "q_norm.weight", add: 1), kn: try vec(a + "k_norm.weight", add: 1),
                         iqn: try vec(a + "indexer.q_layernorm.weight", add: 1),
                         ikn: try vec(a + "indexer.k_layernorm.weight", add: 1))
      }
      let m = pre + "mlp."
      var g: [Lin] = [], u: [Lin] = [], d: [Lin] = []
      var ptrs: [ExpertPtrs] = []
      for e in 0..<c.nExperts {
        let ep = m + "experts.\(e)."
        let gl = try lin(ep + "gate_proj"), ul = try lin(ep + "up_proj"), dl = try lin(ep + "down_proj")
        guard gl.fp8 && ul.fp8 && dl.fp8 else { throw FQError.msg("experts expected FP8") }
        g.append(gl); u.append(ul); d.append(dl)
        func addr(_ b: MTLBuffer, _ o: Int) -> UInt64 { b.gpuAddress + UInt64(o) }
        ptrs.append(ExpertPtrs(g: addr(gl.w, gl.wOff), gs: addr(gl.s!, gl.sOff), u: addr(ul.w, ul.wOff),
                               us: addr(ul.s!, ul.sOff), d: addr(dl.w, dl.wOff), ds: addr(dl.s!, dl.sOff)))
      }
      ptrs.append(ExpertPtrs(g: 0, gs: 0, u: 0, us: 0, d: 0, ds: 0))  // slot E: shared expert (filled after quantisation)
      let table = gpu.device.makeBuffer(bytes: ptrs, length: ptrs.count * MemoryLayout<ExpertPtrs>.stride,
                                        options: .storageModeShared)!
      let moe = MoEW(router: try lin(m + "gate"), gate: g, up: u, down: d,
                     shGate: try lin(m + "shared_expert.gate_proj"), shUp: try lin(m + "shared_expert.up_proj"),
                     shDown: try lin(m + "shared_expert.down_proj"), shG: try lin(m + "shared_expert_gate"), table: table)
      var pleW: PLEW? = nil
      if withPle {
        let p = PLEW()
        let e = pre + "ple."
        var i = 0
        while st.has(e + "ple_embedding.ngram_embedding.shard_\(i).weight") {
          let t = try st.get(e + "ple_embedding.ngram_embedding.shard_\(i).weight")
          p.shards.append(t.ptr.assumingMemoryBound(to: UInt8.self))
          if i == 0 { p.shardRows = t.shape[0]; p.rowDim = t.shape[1] }
          i += 1
        }
        p.scale = try st.floats(e + "ple_embedding.ngram_embedding.weight_scale")[0]
        p.mult = try st.int64s(e + "ple_embedding.layer_multipliers")
        p.sizes = try st.int64s(e + "ple_embedding.ngram_heads_vocab_sizes")
        p.offsets = try st.int64s(e + "ple_embedding.ngram_heads_offsets")
        p.key = try lin(e + "key_proj"); p.value = try lin(e + "value_proj")
        p.normKey = try vec(e + "norm_key.weight", add: 1); p.normQuery = try vec(e + "norm_query.weight", add: 1)
        p.normConv = try vec(e + "norm_conv.weight", add: 1); p.convW = try vec(e + "conv1d.weight")
        pleW = p
      }
      return LayerW(attnHC: try gres(pre + "attn_hyper_connection.", true),
                    mlpHC: try gres(pre + "mlp_hyper_connection.", true), full: full, lin: linW, att: attW, moe: moe,
                    ple: pleW)
    }
    for l in 0..<c.nLayers {
      layers.append(try loadLayer(P + "layers.\(l).", full: c.isFull[l], withPle: c.pleLayerIds.contains(l + 1)))
    }
    mtpOn = options.mtp && st.has("mtp.fc_embedding.weight")
    if options.mtp && !mtpOn { FileHandle.standardError.write("[fq-swift] --mtp: checkpoint has no MTP weights, disabled\n".data(using: .utf8)!) }
    if mtpOn && !(fuse && c.linDK == 128 && c.linDV == 128) {
      FileHandle.standardError.write("[fq-swift] --mtp needs the fused DeltaNet path, disabled\n".data(using: .utf8)!)
      mtpOn = false
    }
    if mtpOn {
      layers.append(try loadLayer("mtp.layers.0.", full: true, withPle: false))
      fcEmb = try lin("mtp.fc_embedding"); fcHid = try lin("mtp.fc_hidden")
      normEmb = try vec("mtp.pre_fc_norm_embedding.weight", add: 1)  // (1+w); hidden: per-stream group norm
      normHid = try vec("mtp.pre_fc_norm_hidden.weight", add: 1)
      mtpMix = try gres("mtp.hyper_connection_mixer.", false)
    }


    // scratch
    precondition(c.idxHeads <= 4 && c.idxHeads * c.idxDim <= 512 && c.idxDim % 4 == 0, "qsa_score: unsupported indexer shape")
    precondition(c.headDim <= 256 && c.headDim % 32 == 0, "attn_fwd: head_dim must be <= 256")
    let T = options.maxChunk, hs = c.hidden, W = c.hc * c.hidden
    let C = 2 * c.linNK * c.linDK + c.linNV * c.linDV, vd = c.linNV * c.linDV
    maxSel = c.idxBudget + c.idxRatio - 1
    maxGroups = options.maxContext / c.idxRatio + 1
    logitRows = max(1, min(T, (64 << 20) / (c.vocab * 4)))  // all-logits rows (64 MB cap)
    let g = gpu
    func fb(_ n: Int) -> MTLBuffer { g.buffer(n * 4) }
    bH = fb(T * W); bHn = fb(T * W); bM = fb(T * W); bA = fb(T * max(c.hcLowrank, 16)); bMixed = fb(T * hs)
    bY = fb(T * hs); bZ = fb(T * c.hc)
    bQKV = fb(T * C); bDZ = fb(T * vd); bDB = fb(T * c.linNV); bDA = fb(T * c.linNV); bCore = fb(T * vd)
    bQG = fb(T * c.nHeads * 2 * c.headDim); bK = fb(T * c.nKV * c.headDim); bV = fb(T * c.nKV * c.headDim)
    bQ = fb(T * c.nHeads * c.headDim); bGate = fb(T * c.nHeads * c.headDim)
    bIQK = fb(T * (c.idxHeads + 1) * c.idxDim); bIQ = fb(T * c.idxHeads * c.idxDim); bAttn = fb(T * c.nHeads * c.headDim)
    bSel = fb(T * maxSel); bCnt = fb(T); bSC = fb(min(T, Model.scoreRows) * maxGroups)
    bLogitsE = fb(T * c.nExperts); bIds = fb(4 * (c.topK + 1)); bWts = fb(4 * (c.topK + 1)); bR = fb(16); bAttnPart = fb(Model.splitT * c.nHeads * Model.maxSplit * (c.headDim + 2)); bMoeH = fb(4 * (c.topK + 1) * c.moeInter)
    bSG = fb(T * c.sharedInter); bSU = fb(T * c.sharedInter); bSGate = fb(T)
    bXe = fb(T * hs); bGe = fb(T * c.moeInter); bUe = fb(T * c.moeInter); bDe = fb(T * hs)
    bIdxE = fb(T * c.topK); bWE = fb(T * c.topK)
    bPleE = fb(T * c.pleEmbedDim); bPleKey = fb(T * W); bPleVal = fb(T * hs); bPleQn = fb(T * W)
    bPleGV = fb(T * W); bPleGVN = fb(T * W)
    bTok = fb(T); bLogits = fb((logitRows + 1) * c.vocab)
    if mtpOn { bHmIn = fb((T + 1) * W); bMtpTok = fb(16) }
    // state
    for l in 0..<layers.count {  // + MTP layer (full attention) when enabled
      if !layers[l].full {
        linConv.append(fb((c.convK - 1) * C)); linS.append(fb(c.linNV * c.linDK * c.linDV))
        linConvCk.append(mtpOn ? fb((c.convK - 1) * C) : nil); linSck.append(mtpOn ? fb(c.linNV * c.linDK * c.linDV) : nil)
        kCache.append(nil); vCache.append(nil); ikCache.append(nil); kcCache.append(nil)
      } else {
        linConv.append(nil); linS.append(nil); linConvCk.append(nil); linSck.append(nil)
        if ropePos == nil {  // (p, p, p) rope positions per cache row (the shader takes M-RoPE positions)
          let n = options.maxContext + 16
          let rp = g.buffer(n * 12)
          let q = rp.contents().bindMemory(to: UInt32.self, capacity: n * 3)
          for i in 0..<(n * 3) { q[i] = UInt32(i / 3) }
          ropePos = rp
        }
        kCache.append(g.buffer(options.maxContext * c.nKV * c.headDim * 2))
        vCache.append(g.buffer(options.maxContext * c.nKV * c.headDim * 2))
        ikCache.append(fb(options.maxContext * c.idxDim)); kcCache.append(fb(maxGroups * c.idxDim))
      }
      pleConv.append(layers[l].ple != nil ? fb((c.pleConvK - 1) * c.ngramSize * W) : nil)
      pleConvCk.append(layers[l].ple != nil && mtpOn ? fb((c.pleConvK - 1) * c.ngramSize * W) : nil)
    }
    if options.denseFP8 != .none { try quantizeDense(options.denseFP8) }
    sharedSlot = fuse && layers.allSatisfy { L in
      let m = L.moe
      return m.shGate.fp8 && m.shUp.fp8 && m.shDown.fp8 && m.shGate.rows == c.moeInter &&
        m.shGate.scols == m.gate[0].scols && m.shDown.scols == m.down[0].scols
    }
    if sharedSlot {
      for L in layers {
        let m = L.moe
        func addr(_ b: MTLBuffer, _ o: Int) -> UInt64 { b.gpuAddress + UInt64(o) }
        m.table.contents().assumingMemoryBound(to: ExpertPtrs.self)[c.nExperts] = ExpertPtrs(
          g: addr(m.shGate.w, m.shGate.wOff), gs: addr(m.shGate.s!, m.shGate.sOff), u: addr(m.shUp.w, m.shUp.wOff),
          us: addr(m.shUp.s!, m.shUp.sOff), d: addr(m.shDown.w, m.shDown.wOff), ds: addr(m.shDown.s!, m.shDown.sOff))
      }
    }
    reset()
    if options.verbose {
      let el = Date().timeIntervalSince(t0)
      let gb = Double(st.fileBuffers.reduce(0) { $0 + $1.length }) / 1e9
      FileHandle.standardError.write(String(format: "[fq-swift] %@ | loaded %d layers in %.2fs | dense bytes/token %.2f GB | GPU-mapped weights %.1f GB\n",
                                            gpu.device.name, layers.count, el, Double(denseBytesPerToken()) / 1e9, gb).data(using: .utf8)!)
    }
  }

  func denseBytesPerToken() -> Int {
    var b = lmHead.bytes + finalMix.down.bytes + finalMix.up.bytes
    for L in layers.prefix(cfg.nLayers) {
      for g in [L.attnHC, L.mlpHC] { b += g.down.bytes + g.up.bytes + (g.inject?.bytes ?? 0) }
      if let a = L.att { b += a.q.bytes + a.k.bytes + a.v.bytes + a.o.bytes + a.idx.bytes }
      if let a = L.lin { b += a.qkv.bytes + a.z.bytes + a.out.bytes + a.a.bytes + a.b.bytes }
      b += L.moe.router.bytes + L.moe.shGate.bytes + L.moe.shUp.bytes + L.moe.shDown.bytes
      b += cfg.topK * (L.moe.gate[0].bytes + L.moe.up[0].bytes + L.moe.down[0].bytes)
    }
    return b
  }

  /// Re-quantise BF16 projections to 128x128 block FP8 on the GPU.
  func quantizeDense(_ mode: DenseFP8) throws {
    let cb = gpu.queue.makeCommandBuffer()!
    let e = gpu.encoder(cb)
    let filter = ProcessInfo.processInfo.environment["FQ_FP8_FILTER"].map { Set($0.split(separator: ",").map(String.init)) }
    var tag = ""
    func q(_ L: inout Lin) {
      if L.fp8 { return }
      if let f = filter, !f.contains(tag) { return }
      let br = (L.rows + 127) / 128, bc = (L.cols + 127) / 128
      let qb = gpu.buffer(L.rows * L.cols), sb = gpu.buffer(br * bc * 4)
      ownedBuffers += [qb, sb]
      e.buf(L.w, L.wOff, 0); e.buf(qb, 0, 1); e.buf(sb, 0, 2); e.u32(L.rows, 3); e.u32(L.cols, 4)
      e.run2("quant_fp8_block", gx: bc, gy: br, threads: 256)
      L = Lin(fp8: true, rows: L.rows, cols: L.cols, w: qb, wOff: 0, s: sb, sOff: 0, scols: bc)
    }
    tag = "lm"; q(&lmHead)
    for i in 0..<layers.count {
      if layers[i].full {
        tag = "q"; q(&layers[i].att!.q); tag = "k"; q(&layers[i].att!.k); tag = "v"; q(&layers[i].att!.v); tag = "o"; q(&layers[i].att!.o)
      } else {
        tag = "qkv"; q(&layers[i].lin!.qkv); tag = "z"; q(&layers[i].lin!.z); tag = "out"; q(&layers[i].lin!.out)
      }
      tag = "sh"; q(&layers[i].moe.shGate); q(&layers[i].moe.shUp); q(&layers[i].moe.shDown)
      tag = "ple"
      if let p = layers[i].ple { q(&p.key!); q(&p.value!) }
      if mode == .all {
        q(&layers[i].attnHC.down); q(&layers[i].attnHC.up); q(&layers[i].mlpHC.down); q(&layers[i].mlpHC.up)
        if layers[i].full { q(&layers[i].att!.idx) }
      }
    }
    if mode == .all { q(&finalMix.down); q(&finalMix.up) }
    if mtpOn {
      q(&fcEmb); q(&fcHid)
      if mode == .all { q(&mtpMix.down); q(&mtpMix.up) }
    }
    e.e.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    if let d = ProcessInfo.processInfo.environment["FQ_DUMP_Q"], let L = layers[Int(ProcessInfo.processInfo.environment["FQ_DEBUG_LAYER"] ?? "0")!].lin?.qkv, L.fp8 {
      try Data(bytes: L.w.contents(), count: L.rows * L.cols).write(to: URL(fileURLWithPath: d + "/q.bin"))
      try Data(bytes: L.s!.contents(), count: ((L.rows + 127) / 128) * L.scols * 4).write(to: URL(fileURLWithPath: d + "/s.bin"))
    }
  }

  public func reset() {
    history = []
    hlastRow = 0; mtpRow = 0; mtpPos = 0; specT = 0
    for b in linConv + linS + pleConv { if let b = b { memset(b.contents(), 0, b.length) } }
  }

  // ------------------------------------------------------------------ building blocks
  func linear(_ e: Enc, _ L: Lin, x: MTLBuffer, xOff: Int = 0, y: MTLBuffer, yOff: Int = 0, T: Int) {
    if T >= 8 {
      e.buf(x, xOff, 0); e.buf(L.w, L.wOff, 1); e.buf(y, yOff, 2)
      e.bytes(GemmArgs(T: UInt32(T), R: UInt32(L.rows), K: UInt32(L.cols), scols: UInt32(L.scols), isfp8: L.fp8 ? 1 : 0), 3)
      e.buf(L.s ?? L.w, L.s != nil ? L.sOff : 0, 4)
      e.run2("gemm_w", gx: (L.rows + 63) / 64, gy: (T + 31) / 32, threads: 128)
      return
    }
    var t = 0
    while t < T {
      let n = min(4, T - t)
      e.buf(L.w, L.wOff, 0); e.buf(x, xOff + t * L.cols * 4, 1); e.buf(y, yOff + t * L.rows * 4, 2)
      e.bytes(GemvArgs(rows: UInt32(L.rows), cols: UInt32(L.cols), scols: UInt32(L.scols), T: UInt32(n),
                       ystride: UInt32(L.rows), xstride: UInt32(L.cols)), 3)
      let sk = L.rows < 2048 && L.cols >= 1024  // few rows: split K across a whole threadgroup per row
      if L.fp8 { e.buf(L.s!, L.sOff, 4) }
      if sk { e.run(L.fp8 ? "gemv_fp8_sk" : "gemv_bf16_sk", groups: L.rows, threads: 256) }
      else { e.run(L.fp8 ? "gemv_fp8" : "gemv_bf16", groups: (L.rows + 7) / 8, threads: 256) }
      t += n
    }
  }

  func rmsGroup(_ e: Enc, x: MTLBuffer, xOff: Int = 0, w: MTLBuffer, out: MTLBuffer, rows: Int, gsize: Int, groups: Int) {
    e.buf(x, xOff, 0); e.buf(w, 0, 1); e.buf(out, 0, 2); e.u32(gsize, 3); e.u32(groups, 4); e.f32(cfg.eps, 5)
    e.run("rms_group", groups: rows, threads: 256)
  }

  /// hyper-connection mixer: H -> mixed (+ injection logits Z when the block has an inject weight)
  func gatedResidual(_ e: Enc, _ g: GatedResW, H: MTLBuffer, Hoff: Int = 0, T: Int) {
    let hs = cfg.hidden, hc = cfg.hc
    if T <= 4 && fuse {  // 2 dispatches (grid y = token): norm+down+inject+silu, then up+sigmoid+mix
      let I = g.inject ?? g.down
      let a = HcArgs(hs: UInt32(hs), hc: UInt32(hc), eps: cfg.eps, nd: UInt32(g.down.rows), ni: UInt32(g.inject?.rows ?? 0),
                     dfp8: g.down.fp8 ? 1 : 0, dscols: UInt32(g.down.scols), ifp8: I.fp8 ? 1 : 0, iscols: UInt32(I.scols),
                     ncols: UInt32(hs * hc))
      e.buf(H, Hoff, 0); e.buf(g.norm, 0, 1); e.buf(g.down.w, g.down.wOff, 2); e.buf(g.down.s ?? g.down.w, g.down.s != nil ? g.down.sOff : 0, 3)
      e.buf(I.w, I.wOff, 4); e.buf(I.s ?? I.w, I.s != nil ? I.sOff : 0, 5); e.buf(bA, 0, 6); e.buf(bZ, 0, 7); e.buf(bR, 0, 8)
      e.bytes(a, 9)
      e.run2("hc_down", gx: Int(a.nd + a.ni), gy: T, threads: 256)
      let u = HcUpArgs(hs: UInt32(hs), hc: UInt32(hc), K: UInt32(g.up.cols), fp8: g.up.fp8 ? 1 : 0, scols: UInt32(g.up.scols))
      e.buf(H, Hoff, 0); e.buf(g.norm, 0, 1); e.buf(g.up.w, g.up.wOff, 2); e.buf(g.up.s ?? g.up.w, g.up.s != nil ? g.up.sOff : 0, 3)
      e.buf(bA, 0, 4); e.buf(bR, 0, 5); e.buf(bMixed, 0, 6); e.bytes(u, 7)
      e.run2("hc_up_mix", gx: (hs + 7) / 8, gy: T, threads: 256)
      return
    }
    e.buf(H, Hoff, 0); e.buf(g.norm, 0, 1); e.buf(bHn, 0, 2); e.u32(hs, 3); e.u32(hc, 4); e.f32(cfg.eps, 5)
    e.run("rms_group", groups: T * hc, threads: 256)
    e.group()
    linear(e, g.down, x: bHn, y: bA, T: T)
    if let inj = g.inject { linear(e, inj, x: bHn, y: bZ, T: T) }
    e.end()
    e.buf(bA, 0, 0); e.f32(1.0 / Float(hc), 1); e.u32(T * g.down.rows, 2); e.elems("silu_scale", T * g.down.rows)
    linear(e, g.up, x: bA, y: bM, T: T)
    e.buf(bM, 0, 0); e.buf(bHn, 0, 1); e.buf(bMixed, 0, 2); e.u32(hs, 3); e.u32(hc, 4); e.u32(T * hs, 5)
    e.elems("hc_mix", T * hs)
  }

  func inject(_ e: Enc, T: Int) {
    let n = T * cfg.hc * cfg.hidden
    e.buf(bH, 0, 0); e.buf(bY, 0, 1); e.buf(bZ, 0, 2); e.u32(cfg.hidden, 3); e.u32(cfg.hc, 4); e.u32(n, 5)
    e.elems("hc_inject", n)
  }

  func deltanet(_ e: Enc, _ l: Int, T: Int) {
    let w = layers[l].lin!, c = cfg
    let C = 2 * c.linNK * c.linDK + c.linNV * c.linDV, vd = c.linNV * c.linDV
    e.group()
    linear(e, w.qkv, x: bMixed, y: bQKV, T: T)
    linear(e, w.z, x: bMixed, y: bDZ, T: T)
    linear(e, w.b, x: bMixed, y: bDB, T: T)
    linear(e, w.a, x: bMixed, y: bDA, T: T)
    e.end()
    let useCk = ck < UInt32(T) && linSck[l] != nil  // checkpoint after step ck (speculative rollback)
    e.buf(bQKV, 0, 0); e.buf(linConv[l]!, 0, 1); e.buf(w.convW, 0, 2); e.u32(T, 3); e.u32(C, 4); e.u32(c.convK, 5)
    e.buf(useCk ? linConvCk[l]! : linConv[l]!, 0, 6); e.u32(useCk ? Int(ck) : 0xFFFF_FFFF, 7)
    e.elems("dn_conv", C)
    let reg = fuse && c.linDK == 128 && c.linDV == 128  // register-resident recurrence (+ in-kernel q/k norm)
    if !reg {
      e.buf(bQKV, 0, 0); e.u32(C, 1); e.u32(c.linNK, 2); e.u32(c.linDK, 3)
      e.run("dn_qk_norm", groups: T * 2 * c.linNK, threads: 32)
    }
    e.buf(bQKV, 0, 0); e.buf(bDZ, 0, 1); e.buf(bDB, 0, 2); e.buf(bDA, 0, 3); e.buf(linS[l]!, 0, 4)
    e.buf(w.negA, 0, 5); e.buf(w.dtb, 0, 6); e.buf(w.normW, 0, 7); e.buf(bCore, 0, 8)
    e.bytes(DnArgs(T: UInt32(T), C: UInt32(C), nk: UInt32(c.linNK), nv: UInt32(c.linNV), dk: UInt32(c.linDK),
                   dv: UInt32(c.linDV), vd: UInt32(vd), eps: c.eps), 9)
    e.buf(useCk ? linSck[l]! : linS[l]!, 0, 10); e.u32(useCk ? Int(ck) : 0xFFFF_FFFF, 11)
    if reg { e.run("dn_recurrent_reg", groups: c.linNV, threads: 1024) }
    else { e.run("dn_recurrent", groups: c.linNV, threads: (c.linDV + 31) / 32 * 32) }
    linear(e, w.out, x: bCore, y: bY, T: T)
  }

  func attention(_ e: Enc, _ l: Int, T: Int, pos0: Int) {
    let w = layers[l].att!, c = cfg
    e.group()
    linear(e, w.q, x: bMixed, y: bQG, T: T)
    linear(e, w.k, x: bMixed, y: bK, T: T)
    linear(e, w.v, x: bMixed, y: bV, T: T)
    linear(e, w.idx, x: bMixed, y: bIQK, T: T)
    e.end()
    let G = c.idxRatio
    let args = AttnArgs(T: UInt32(T), pos0: UInt32(pos0), nh: UInt32(c.nHeads), nkv: UInt32(c.nKV), hd: UInt32(c.headDim),
                        rot: UInt32(c.rotDim), theta: c.ropeTheta, eps: c.eps, ih: UInt32(c.idxHeads), id: UInt32(c.idxDim),
                        G: UInt32(G), gbudget: UInt32(c.idxBudget / G), maxsel: UInt32(maxSel))
    e.buf(bQG, 0, 0); e.buf(bK, 0, 1); e.buf(bV, 0, 2); e.buf(bQ, 0, 3); e.buf(bGate, 0, 4)
    e.buf(kCache[l]!, 0, 5); e.buf(vCache[l]!, 0, 6); e.buf(w.qn, 0, 7); e.buf(w.kn, 0, 8); e.bytes(args, 9)
    e.buf(ropePos!, 0, 10)
    e.run("attn_prep", groups: T * (c.nHeads + c.nKV), threads: 256)
    e.buf(bIQK, 0, 0); e.buf(bIQ, 0, 1); e.buf(ikCache[l]!, 0, 2); e.buf(w.iqn, 0, 3); e.bytes(args, 4); e.buf(ropePos!, 0, 5)
    e.run("idx_prep", groups: T * (c.idxHeads + 1), threads: 128)
    let g0 = pos0 / G, g1 = (pos0 + T) / G
    if g1 > g0 {
      e.buf(ikCache[l]!, 0, 0); e.buf(kcCache[l]!, 0, 1); e.buf(w.ikn, 0, 2); e.bytes(args, 3); e.u32(g0, 4); e.buf(ropePos!, 0, 5)
      e.run("idx_compress", groups: g1 - g0, threads: 128)
    }
    // score + select in sub-batches of scoreRows queries (bounded score scratch at long context / big chunks)
    var t0 = 0
    while t0 < T {
      let tb = min(Model.scoreRows, T - t0)
      var b = args
      b.T = UInt32(tb); b.pos0 = UInt32(pos0 + t0)
      let gb1 = (pos0 + t0 + tb) / G
      let iqOff = t0 * c.idxHeads * c.idxDim * 4
      if gb1 > Int(args.gbudget) {
        e.buf(bIQ, iqOff, 0); e.buf(kcCache[l]!, 0, 1); e.buf(bSC, 0, 2); e.bytes(b, 3); e.u32(maxGroups, 4)
        e.run2("qsa_score", gx: (gb1 + 255) / 256, gy: tb, threads: 256)
      }
      e.buf(bIQ, iqOff, 0); e.buf(kcCache[l]!, 0, 1); e.buf(bSC, 0, 2); e.buf(bSel, t0 * maxSel * 4, 3); e.buf(bCnt, t0 * 4, 4)
      e.bytes(b, 5); e.u32(maxGroups, 6)
      e.run("qsa_select", groups: tb, threads: 1024)
      t0 += tb
    }
    e.buf(bQ, 0, 0); e.buf(kCache[l]!, 0, 1); e.buf(vCache[l]!, 0, 2); e.buf(bSel, 0, 3); e.buf(bCnt, 0, 4)
    e.buf(bGate, 0, 5); e.buf(bAttn, 0, 6); e.bytes(args, 7)
    // flash-decoding split for small T once the attended set is large enough to be worth it
    let gqa = fuse && (c.headDim == 256 || c.headDim == 128) && c.nHeads % c.nKV == 0 && c.nHeads / c.nKV <= 8
    let S = T <= Model.splitT ? min(Model.maxSplit, max(1, min(pos0 + T, maxSel) / (gqa ? 64 : 128))) : 1
    e.buf(bAttnPart, 0, 8); e.u32(S, 9)
    let sdiv = SIMD2<UInt32>(UInt32(gqa ? 64 : 128), UInt32(Model.maxSplit))  // per-row split count (T-invariant)
    e.bytes(sdiv, 10)
    if gqa { e.run2("attn_gqa", gx: T * c.nKV, gy: S, threads: 256) }
    else { e.run2("attn_fwd", gx: T * c.nHeads, gy: S, threads: 256) }
    if S > 1 {
      e.buf(bAttnPart, 0, 0); e.buf(bGate, 0, 1); e.buf(bAttn, 0, 2); e.bytes(args, 3); e.u32(S, 4)
      e.buf(bCnt, 0, 5); e.bytes(sdiv, 6)
      e.run("attn_combine", groups: T * c.nHeads, threads: 256)
    }
    linear(e, w.o, x: bAttn, y: bY, T: T)
  }

  /// MoE for T <= 4 tokens, fully on the GPU (router top-k + fused expert kernels via the pointer table).
  func moeDecode(_ e: Enc, _ m: MoEW, T: Int) {
    let c = cfg
    if sharedSlot {  // router + shared gate -> top-k (+ shared slot K) -> gate_up(K+1) -> down(K+1)
      e.group()
      linear(e, m.router, x: bMixed, y: bLogitsE, T: T)
      linear(e, m.shG, x: bMixed, y: bSGate, T: T)
      e.end()
      e.buf(bLogitsE, 0, 0); e.buf(bIds, 0, 1); e.buf(bWts, 0, 2); e.u32(c.nExperts, 3); e.u32(c.topK, 4)
      e.u32(c.normTopK ? 1 : 0, 5); e.buf(bSGate, 0, 6); e.u32(c.nExperts, 7)
      e.run("router_topk", groups: T, threads: 256)
      let a = MoeArgs(hidden: UInt32(c.hidden), inter: UInt32(c.moeInter), K: UInt32(c.topK + 1),
                      gscols: UInt32(m.gate[0].scols), dscols: UInt32(m.down[0].scols), accum: 0, T: UInt32(T))
      e.buf(m.table, 0, 0); e.buf(bIds, 0, 1); e.buf(bMixed, 0, 2); e.buf(bMoeH, 0, 3); e.bytes(a, 4)
      e.run("moe_gate_up", groups: (T * (c.topK + 1) * c.moeInter + 7) / 8, threads: 256)
      e.buf(m.table, 0, 0); e.buf(bIds, 0, 1); e.buf(bWts, 0, 2); e.buf(bMoeH, 0, 3); e.buf(bY, 0, 4); e.bytes(a, 5)
      e.run("moe_down", groups: (T * c.hidden + 7) / 8, threads: 256)
      return
    }
    sharedExpert(e, m, T: T, router: true)
    let a = MoeArgs(hidden: UInt32(c.hidden), inter: UInt32(c.moeInter), K: UInt32(c.topK),
                    gscols: UInt32(m.gate[0].scols), dscols: UInt32(m.down[0].scols), accum: 1, T: UInt32(T))
    e.group()
    linear(e, m.shDown, x: bSG, y: bY, T: T)
    e.buf(m.table, 0, 0); e.buf(bIds, 0, 1); e.buf(bMixed, 0, 2); e.buf(bMoeH, 0, 3); e.bytes(a, 4)
    e.run("moe_gate_up", groups: (T * c.topK * c.moeInter + 7) / 8, threads: 256)
    e.end()
    e.buf(bY, 0, 0); e.buf(bSGate, 0, 1); e.u32(c.hidden, 2); e.u32(T * c.hidden, 3); e.elems("row_sigmoid_scale", T * c.hidden)
    e.buf(m.table, 0, 0); e.buf(bIds, 0, 1); e.buf(bWts, 0, 2); e.buf(bMoeH, 0, 3); e.buf(bY, 0, 4); e.bytes(a, 5)
    e.run("moe_down", groups: (T * c.hidden + 7) / 8, threads: 256)
  }

  /// shared expert gate/up (+ router logits and, for T == 1, top-k), leaving silu(g)*u in bSG
  func sharedExpert(_ e: Enc, _ m: MoEW, T: Int, router: Bool) {
    let c = cfg
    e.group()
    linear(e, m.shGate, x: bMixed, y: bSG, T: T)
    linear(e, m.shUp, x: bMixed, y: bSU, T: T)
    linear(e, m.shG, x: bMixed, y: bSGate, T: T)
    if router { linear(e, m.router, x: bMixed, y: bLogitsE, T: T) }
    e.end()
    e.group()
    e.buf(bSG, 0, 0); e.buf(bSU, 0, 1); e.buf(bSG, 0, 2); e.u32(T * c.sharedInter, 3); e.elems("silu_mul", T * c.sharedInter)
    if router && T <= 4 {
      e.buf(bLogitsE, 0, 0); e.buf(bIds, 0, 1); e.buf(bWts, 0, 2); e.u32(c.nExperts, 3); e.u32(c.topK, 4)
      e.u32(c.normTopK ? 1 : 0, 5); e.buf(bSGate, 0, 6); e.u32(0xFFFF_FFFF, 7)
      e.run("router_topk", groups: T, threads: 256)
    }
    e.end()
  }

  /// MoE prefill: router logits -> CPU top-k / grouping (one sync per layer) -> per-expert batched GEMMs.
  func moePrefill(_ cb: inout MTLCommandBuffer, _ e: inout Enc, _ m: MoEW, T: Int) {
    let c = cfg, E = c.nExperts, K = c.topK, hs = c.hidden, I = c.moeInter
    sharedExpert(e, m, T: T, router: true)
    linear(e, m.shDown, x: bSG, y: bY, T: T)
    e.buf(bY, 0, 0); e.buf(bSGate, 0, 1); e.u32(c.hidden, 2); e.u32(T * c.hidden, 3); e.elems("row_sigmoid_scale", T * c.hidden)
    e.e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    let lg = bLogitsE.contents().assumingMemoryBound(to: Float.self)
    var toks = [[(Int, Float)]](repeating: [], count: E)
    for t in 0..<T {
      let row = lg + t * E
      var mx = -Float.infinity
      for i in 0..<E { mx = max(mx, row[i]) }
      var p = [Float](repeating: 0, count: E)
      var sum: Float = 0
      for i in 0..<E { p[i] = exp(row[i] - mx); sum += p[i] }
      var chosen: [(Int, Float)] = []
      for _ in 0..<K {
        var bi = 0, bv: Float = -1
        for i in 0..<E where p[i] > bv { bv = p[i]; bi = i }
        chosen.append((bi, bv / sum)); p[bi] = -2
      }
      let ws = chosen.reduce(0) { $0 + $1.1 }
      for (i, w) in chosen { toks[i].append((t, c.normTopK ? w / ws : w)) }
    }
    cb = gpu.queue.makeCommandBuffer()!
    e = gpu.encoder(cb)
    e.e.useResources(st.fileBuffers + ownedBuffers, usage: .read)  // owned: re-quantised weights reached via the expert table
    let idx = bIdxE.contents().assumingMemoryBound(to: UInt32.self)
    let wv = bWE.contents().assumingMemoryBound(to: Float.self)
    var base = 0
    for ex in 0..<E where !toks[ex].isEmpty {
      let n = toks[ex].count
      for (i, (t, w)) in toks[ex].enumerated() { idx[base + i] = UInt32(t); wv[base + i] = w }
      e.buf(bMixed, 0, 0); e.buf(bIdxE, base * 4, 1); e.buf(bXe, 0, 2); e.u32(hs, 3); e.u32(n * hs, 4)
      e.elems("gather_rows", n * hs)
      linear(e, m.gate[ex], x: bXe, y: bGe, T: n)
      linear(e, m.up[ex], x: bXe, y: bUe, T: n)
      e.buf(bGe, 0, 0); e.buf(bUe, 0, 1); e.buf(bGe, 0, 2); e.u32(n * I, 3); e.elems("silu_mul", n * I)
      linear(e, m.down[ex], x: bGe, y: bDe, T: n)
      e.buf(bDe, 0, 0); e.buf(bIdxE, base * 4, 1); e.buf(bWE, base * 4, 2); e.buf(bY, 0, 3); e.u32(hs, 4); e.u32(n * hs, 5)
      e.elems("scatter_add_rows", n * hs)
      base += n
    }
  }

  func ple(_ e: Enc, _ l: Int, _ p: PLEW, T: Int) {
    let c = cfg, hs = c.hidden, hc = c.hc, W = hs * hc, D = c.pleEmbedDim, n = c.ngramSize, hpn = c.headsPerNgram
    let p0 = history.count - T
    let eos = c.eos
    let ev = bPleE.contents().assumingMemoryBound(to: Float.self)
    history.withUnsafeBufferPointer { hist in
      for t in 0..<T {
        let pos = p0 + t
        func tok(_ s: Int) -> Int64 {
          if s == 0 { return Int64(hist[pos]) }
          if pos - s < 0 { return Int64(eos) }
          for j in (pos - s)..<pos where hist[j] == eos { return Int64(eos) }
          return Int64(hist[pos - s])
        }
        var col = 0
        for ng in 2...n {
          var mixed = UInt64(bitPattern: tok(0)) &* UInt64(bitPattern: p.mult[0])
          for q in 1..<ng { mixed ^= UInt64(bitPattern: tok(q)) &* UInt64(bitPattern: p.mult[q]) }
          let sm = Int64(bitPattern: mixed)
          for h in 0..<hpn {
            let hi = (ng - 2) * hpn + h
            var r = sm % p.sizes[hi]
            if r < 0 { r += p.sizes[hi] }
            let row = Int(r + p.offsets[hi])
            let src = p.shards[row / p.shardRows] + (row % p.shardRows) * p.rowDim
            let dst = ev + t * D + col * p.rowDim
            for i in 0..<p.rowDim { dst[i] = fp8ToFloat(src[i]) * p.scale }
            col += 1
          }
        }
      }
    }
    e.group()
    linear(e, p.key, x: bPleE, y: bPleKey, T: T)
    linear(e, p.value, x: bPleE, y: bPleVal, T: T)
    rmsGroup(e, x: bH, w: p.normQuery, out: bPleQn, rows: T * hc, gsize: hs, groups: hc)
    e.end()
    rmsGroup(e, x: bPleKey, w: p.normKey, out: bPleKey, rows: T * hc, gsize: hs, groups: hc)
    e.buf(bPleKey, 0, 0); e.buf(bPleQn, 0, 1); e.buf(bPleVal, 0, 2); e.buf(bPleGV, 0, 3); e.u32(hs, 4); e.u32(hc, 5)
    e.run("ple_gate", groups: T * hc, threads: 256)
    rmsGroup(e, x: bPleGV, w: p.normConv, out: bPleGVN, rows: T * hc, gsize: hs, groups: hc)
    e.buf(bPleGVN, 0, 0); e.buf(bPleGV, 0, 1); e.buf(pleConv[l]!, 0, 2); e.buf(p.convW, 0, 3); e.buf(bH, 0, 4)
    e.u32(T, 5); e.u32(W, 6); e.u32(c.pleConvK, 7); e.u32(n, 8)
    let useCk = ck < UInt32(T) && pleConvCk[l] != nil
    e.buf(useCk ? pleConvCk[l]! : pleConv[l]!, 0, 9); e.u32(useCk ? Int(ck) : 0xFFFF_FFFF, 10)
    e.elems("ple_conv", W)
  }

  // ------------------------------------------------------------------ forward
  /// Feed T (<= maxChunk) tokens. Returns logits of the last token, or of every token if allLogits.
  public func forward(_ ids: [Int], allLogits: Bool = false) -> [Float] { run(ids, allLogits: allLogits, mtpFeed: true) }

  /// One MTP-head layer over T rows: H rows [hrow0, hrow0+T) of bHmIn (main-model H at positions pos0..) combined
  /// with the embeddings of the next tokens; leaves the MTP H in bH.
  func mtpLayer(_ cb: inout MTLCommandBuffer, _ e: inout Enc, hrow0: Int, T: Int, tok: MTLBuffer, tokOff: Int, pos0: Int) {
    let c = cfg, hs = c.hidden, hc = c.hc, W = hs * hc, l = c.nLayers
    let L = layers[l]
    e.buf(st.buffer(embed), embed.offset, 0); e.buf(tok, tokOff, 1); e.buf(bXe, 0, 2); e.u32(hs, 3); e.u32(1, 4); e.u32(T * hs, 5)
    e.elems("embed", T * hs)
    e.group()
    rmsGroup(e, x: bXe, w: normEmb, out: bXe, rows: T, gsize: hs, groups: 1)
    rmsGroup(e, x: bHmIn, xOff: hrow0 * W * 4, w: normHid, out: bHn, rows: T * hc, gsize: hs, groups: hc)
    e.end()
    e.group()
    linear(e, fcHid, x: bHn, y: bM, T: T * hc)
    linear(e, fcEmb, x: bXe, y: bDe, T: T)
    e.end()
    e.buf(bM, 0, 0); e.buf(bDe, 0, 1); e.buf(bH, 0, 2); e.u32(hs, 3); e.u32(hc, 4); e.u32(T * W, 5)
    e.elems("mtp_combine", T * W)
    gatedResidual(e, L.attnHC, H: bH, T: T)
    attention(e, l, T: T, pos0: pos0)
    inject(e, T: T)
    gatedResidual(e, L.mlpHC, H: bH, T: T)
    if T <= 4 { moeDecode(e, L.moe, T: T) } else { moePrefill(&cb, &e, L.moe, T: T) }
    inject(e, T: T)
  }

  func run(_ ids: [Int], allLogits: Bool, mtpFeed: Bool) -> [Float] {
    let c = cfg, T = ids.count, W = c.hc * c.hidden
    precondition(T > 0 && T <= opt.maxChunk, "chunk too large")
    precondition(history.count + T <= opt.maxContext, "context overflow (raise --ctx)")
    let tStart = Date()
    let pos0 = history.count
    history += ids
    let tk = bTok.contents().assumingMemoryBound(to: UInt32.self)
    for (i, v) in ids.enumerated() { tk[i] = UInt32(v) }
    var cb = gpu.queue.makeCommandBuffer()!
    var e = gpu.encoder(cb)
    e.e.useResources(st.fileBuffers + ownedBuffers, usage: .read)  // owned: re-quantised weights reached via the expert table
    if mtpOn && hlastRow > 0 {  // bHmIn row 0 = H of the token before this chunk
      e.buf(bHmIn, hlastRow * W * 4, 0); e.buf(bHmIn, 0, 1); e.u32(W, 2); e.elems("copy_f32", W)
    }
    let n = T * W
    e.buf(st.buffer(embed), embed.offset, 0); e.buf(bTok, 0, 1); e.buf(bH, 0, 2); e.u32(c.hidden, 3); e.u32(c.hc, 4); e.u32(n, 5)
    e.elems("embed", n)
    for l in 0..<c.nLayers {
      let L = layers[l]
      if let p = L.ple { ple(e, l, p, T: T) }
      gatedResidual(e, L.attnHC, H: bH, T: T)
      if L.full { attention(e, l, T: T, pos0: pos0) } else { deltanet(e, l, T: T) }
      inject(e, T: T)
      gatedResidual(e, L.mlpHC, H: bH, T: T)
      if T <= 4 { moeDecode(e, L.moe, T: T) } else { moePrefill(&cb, &e, L.moe, T: T) }
      inject(e, T: T)
    }
    if mtpOn {  // bHmIn rows 1..T = final H of this chunk
      e.buf(bH, 0, 0); e.buf(bHmIn, W * 4, 1); e.u32(n, 2); e.elems("copy_f32", n)
    }
    let To = allLogits ? T : 1
    precondition(To <= logitRows, "allLogits needs a small vocabulary or chunk")
    gatedResidual(e, finalMix, H: bH, Hoff: (T - To) * W * 4, T: To)
    linear(e, lmHead, x: bMixed, y: bLogits, T: To)
    if mtpOn && mtpFeed {
      // MTP rows whose next token is already known: (H_{p-1}, x_p) for p = pos0..pos0+T-1 (p >= 1)
      let j0 = pos0 == 0 ? 1 : 0
      if T - j0 > 0 { mtpLayer(&cb, &e, hrow0: j0, T: T - j0, tok: bTok, tokOff: j0 * 4, pos0: pos0 + j0 - 1) }
      mtpRow = T; mtpPos = pos0 + T - 1
    }
    if mtpOn { hlastRow = T }
    e.e.endEncoding()
    let tEnc = Date()
    cb.commit()
    cb.waitUntilCompleted()
    if let err = cb.error { fatalError("GPU error: \(err)") }
    if profile {
      profEncode += tEnc.timeIntervalSince(tStart); profGPU += cb.gpuEndTime - cb.gpuStartTime
      profWall += Date().timeIntervalSince(tStart); profN += 1
    }
    let lp = bLogits.contents().assumingMemoryBound(to: Float.self)
    return Array(UnsafeBufferPointer(start: lp, count: To * c.vocab))
  }

  /// MTP: run the head over the pending rows (positions whose next token is now known: `toks`, <= 4);
  /// returns the greedy draft for the token after the last of them.
  public func mtpDraft(_ toks: [Int]) -> Int {
    let n = toks.count
    precondition(mtpOn && n >= 1 && n <= 4 && mtpPos + n == history.count, "mtpDraft: bad state")
    let tk = bMtpTok.contents().assumingMemoryBound(to: UInt32.self)
    for (i, v) in toks.enumerated() { tk[i] = UInt32(v) }
    var cb = gpu.queue.makeCommandBuffer()!
    var e = gpu.encoder(cb)
    e.e.useResources(st.fileBuffers + ownedBuffers, usage: .read)
    mtpLayer(&cb, &e, hrow0: mtpRow, T: n, tok: bMtpTok, tokOff: 0, pos0: mtpPos)
    gatedResidual(e, mtpMix, H: bH, Hoff: (n - 1) * cfg.hc * cfg.hidden * 4, T: 1)
    linear(e, lmHead, x: bMixed, y: bLogits, T: 1)
    e.e.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    if let err = cb.error { fatalError("GPU error: \(err)") }
    mtpPos += n; mtpRow += n
    let lp = bLogits.contents().assumingMemoryBound(to: Float.self)
    var best = 0
    var bv = -Float.infinity
    for i in 0..<cfg.vocab where lp[i] > bv { bv = lp[i]; best = i }
    return best
  }

  /// Verify step: T (2..4) tokens with all logits; recurrent states checkpointed after the first token.
  public func specForward(_ ids: [Int]) -> [Float] {
    precondition(mtpOn && ids.count >= 2 && ids.count <= 4, "specForward: needs --mtp and 2..4 tokens")
    let pos0 = history.count
    ck = 0
    let lg = run(ids, allLogits: true, mtpFeed: false)
    ck = 0xFFFF_FFFF
    mtpRow = 1; mtpPos = pos0; specT = ids.count
    return lg
  }

  /// Drafts rejected: keep only the first token of the last specForward.
  public func specReject() {
    precondition(specT >= 2, "specReject without specForward")
    for l in 0..<cfg.nLayers {
      if linSck[l] != nil { swap(&linS[l], &linSck[l]); swap(&linConv[l], &linConvCk[l]) }
      if pleConvCk[l] != nil { swap(&pleConv[l], &pleConvCk[l]) }
    }
    history.removeLast(specT - 1)
    hlastRow = 1; specT = 0
  }
}

@inline(__always) func fp8ToFloat(_ b: UInt8) -> Float {
  let h = UInt16(b & 0x7F) << 7 | UInt16(b & 0x80) << 8
  return Float(Float16(bitPattern: h)) * 256
}

extension Model {
  /// Debug: y = W x for layer-0 DeltaNet in_proj_qkv (after any re-quantisation), T tokens.
  public func debugQKV(_ x: [Float], T: Int) -> [Float] {
    let li = Int(ProcessInfo.processInfo.environment["FQ_DEBUG_LAYER"] ?? "0")!
    let L = layers[li].lin!.qkv
    memcpy(bMixed.contents(), x, x.count * 4)
    let cb = gpu.queue.makeCommandBuffer()!
    let e = gpu.encoder(cb)
    linear(e, L, x: bMixed, y: bQKV, T: T)
    e.e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    let p = bQKV.contents().assumingMemoryBound(to: Float.self)
    return Array(UnsafeBufferPointer(start: p, count: T * L.rows))
  }
}

extension Model {
  /// Microbenchmark: run the lm_head projection `iters` times in one command buffer; returns GB/s.
  public func benchLMHead(iters: Int) -> (Double, Double) {
    let cb = gpu.queue.makeCommandBuffer()!
    let e = gpu.encoder(cb)
    for _ in 0..<iters { linear(e, lmHead, x: bMixed, y: bLogits, T: 1) }
    e.e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    let dt = cb.gpuEndTime - cb.gpuStartTime
    return (Double(lmHead.bytes * iters) / dt / 1e9, dt / Double(iters) * 1e3)
  }
  /// Microbenchmark: one decode-shaped MoE layer (router+top-k+experts), `iters` times; returns ms/iter.
  public func benchMoE(iters: Int) -> Double {
    let cb = gpu.queue.makeCommandBuffer()!
    let e = gpu.encoder(cb)
    e.e.useResources(st.fileBuffers + ownedBuffers, usage: .read)  // owned: re-quantised weights reached via the expert table
    for i in 0..<iters { moeDecode(e, layers[i % cfg.nLayers].moe, T: 1) }
    e.e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    return (cb.gpuEndTime - cb.gpuStartTime) / Double(iters) * 1e3
  }
}
