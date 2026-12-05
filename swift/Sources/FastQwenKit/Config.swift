import Foundation

public struct Config {
  public var hidden = 0, hc = 0, hcLowrank = 0
  public var headDim = 0, nHeads = 0, nKV = 0, rotDim = 0
  public var linNK = 0, linNV = 0, linDK = 0, linDV = 0, convK = 0
  public var nExperts = 0, topK = 0, moeInter = 0, sharedInter = 0
  public var nLayers = 0, vocab = 0, eos = 0
  public var eps: Float = 1e-6, ropeTheta: Float = 1e7
  public var normTopK = true
  public var ngramSize = 0, headsPerNgram = 0, pleEmbedDim = 0, pleConvK = 0
  public var pleLayerIds: [Int] = []
  public var isFull: [Bool] = []
  public var idxHeads = 0, idxDim = 0, idxBudget = 0, idxRatio = 0

  public static func load(dir: String) throws -> Config {
    let data = try Data(contentsOf: URL(fileURLWithPath: dir + "/config.json"))
    guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else { throw FQError.msg("config") }
    let j = (root["text_config"] as? [String: Any]) ?? root
    func i(_ k: String) throws -> Int {
      guard let v = j[k] as? NSNumber else { throw FQError.msg("config key \(k)") }
      return v.intValue
    }
    func f(_ k: String) throws -> Float {
      guard let v = j[k] as? NSNumber else { throw FQError.msg("config key \(k)") }
      return v.floatValue
    }
    var c = Config()
    c.hidden = try i("hidden_size"); c.hc = try i("hc_count"); c.hcLowrank = try i("hc_lowrank")
    c.headDim = try i("head_dim"); c.nHeads = try i("num_attention_heads"); c.nKV = try i("num_key_value_heads")
    c.linNK = try i("linear_num_key_heads"); c.linNV = try i("linear_num_value_heads")
    c.linDK = try i("linear_key_head_dim"); c.linDV = try i("linear_value_head_dim"); c.convK = try i("linear_conv_kernel_dim")
    c.nExperts = try i("num_experts"); c.topK = try i("num_experts_per_tok")
    c.moeInter = try i("moe_intermediate_size"); c.sharedInter = try i("shared_expert_intermediate_size")
    c.nLayers = try i("num_hidden_layers"); c.vocab = try i("vocab_size")
    if let arr = j["eos_token_id"] as? [NSNumber] { c.eos = arr[0].intValue } else { c.eos = try i("eos_token_id") }
    c.eps = try f("rms_norm_eps")
    if let nt = j["norm_topk_prob"] as? Bool { c.normTopK = nt }
    let rp = j["rope_parameters"] as! [String: Any]
    c.ropeTheta = (rp["rope_theta"] as! NSNumber).floatValue
    let prf = (rp["partial_rotary_factor"] as? NSNumber)?.doubleValue ?? 1.0
    c.rotDim = Int(Double(c.headDim) * prf)
    c.ngramSize = try i("ngram_size"); c.headsPerNgram = try i("heads_per_ngram")
    c.pleEmbedDim = (j["ple_embed_dim"] as? NSNumber)?.intValue ?? c.hidden
    c.pleConvK = try i("ple_conv_kernel_size")
    c.pleLayerIds = (j["ple_layer_ids"] as? [NSNumber])?.map { $0.intValue } ?? []
    c.isFull = (j["layer_types"] as! [String]).map { $0 == "full_attention" }
    c.idxHeads = try i("indexer_n_heads"); c.idxDim = try i("indexer_head_dim")
    c.idxBudget = try i("indexer_budget"); c.idxRatio = try i("indexer_compress_ratio")
    return c
  }
}
