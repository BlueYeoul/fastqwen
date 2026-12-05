#include "model.h"

#include <arm_neon.h>

#include <algorithm>
#include <numeric>

#include "json.h"

namespace fq {

static inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
static inline float sigm(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float softplus(float x) { return x > 20.f ? x : std::log1p(std::exp(x)); }

// ------------------------------------------------------------------------------------------------ config
Config Config::load(const std::string& dir) {
  std::string s = read_file(dir + "/config.json");
  Json root = Json::parse(s.data(), s.size());
  const Json& j = root.find("text_config") ? root["text_config"] : root;
  Config c;
  c.hidden = (int)j["hidden_size"].i();
  c.hc = (int)j["hc_count"].i();
  c.hc_lowrank = (int)j["hc_lowrank"].i();
  c.head_dim = (int)j["head_dim"].i();
  c.n_heads = (int)j["num_attention_heads"].i();
  c.n_kv = (int)j["num_key_value_heads"].i();
  c.lin_nk = (int)j["linear_num_key_heads"].i();
  c.lin_nv = (int)j["linear_num_value_heads"].i();
  c.lin_dk = (int)j["linear_key_head_dim"].i();
  c.lin_dv = (int)j["linear_value_head_dim"].i();
  c.conv_k = (int)j["linear_conv_kernel_dim"].i();
  c.n_experts = (int)j["num_experts"].i();
  c.top_k = (int)j["num_experts_per_tok"].i();
  c.moe_inter = (int)j["moe_intermediate_size"].i();
  c.shared_inter = (int)j["shared_expert_intermediate_size"].i();
  c.n_layers = (int)j["num_hidden_layers"].i();
  c.vocab = (int)j["vocab_size"].i();
  const Json& eos = j["eos_token_id"];
  c.eos = (int)(eos.type == Json::Arr ? eos.arr[0].i() : eos.i());
  c.eps = (float)j["rms_norm_eps"].d();
  if (auto* nt = j.find("norm_topk_prob")) c.norm_topk = nt->b;
  const Json& rp = j["rope_parameters"];
  c.rope_theta = (float)rp["rope_theta"].d();
  double prf = rp.find("partial_rotary_factor") ? rp["partial_rotary_factor"].d() : 1.0;
  c.rot_dim = (int)(c.head_dim * prf);
  c.ngram_size = (int)j["ngram_size"].i();
  c.heads_per_ngram = (int)j["heads_per_ngram"].i();
  c.ple_embed_dim = j.find("ple_embed_dim") && j["ple_embed_dim"].type == Json::Num ? (int)j["ple_embed_dim"].i() : c.hidden;
  c.ple_conv_k = (int)j["ple_conv_kernel_size"].i();
  for (auto& v : j["ple_layer_ids"].arr) c.ple_layer_ids.push_back((int)v.i());
  for (auto& v : j["layer_types"].arr) c.is_full.push_back(v.str == "full_attention");
  c.idx_heads = (int)j["indexer_n_heads"].i();
  c.idx_dim = (int)j["indexer_head_dim"].i();
  c.idx_budget = (int)j["indexer_budget"].i();
  c.idx_ratio = (int)j["indexer_compress_ratio"].i();
  FQ_CHECK(j["indexer_kv_heads"].i() == 1, "indexer_kv_heads must be 1\n");
  if (auto* ms = rp.find("mrope_section")) {
    FQ_CHECK(rp.find("mrope_interleaved") && rp["mrope_interleaved"].b, "only interleaved M-RoPE is supported\n");
    c.mrope_h = (int)ms->arr[1].i();
    c.mrope_w = (int)ms->arr[2].i();
  }
  if (const Json* v = root.find("vision_config")) {
    const Json& vc = *v;
    c.vis.depth = (int)vc["depth"].i();
    c.vis.hidden = (int)vc["hidden_size"].i();
    c.vis.heads = (int)vc["num_heads"].i();
    c.vis.inter = (int)vc["intermediate_size"].i();
    c.vis.patch = (int)vc["patch_size"].i();
    c.vis.merge = (int)vc["spatial_merge_size"].i();
    c.vis.temporal = (int)vc["temporal_patch_size"].i();
    c.vis.out = (int)vc["out_hidden_size"].i();
    c.vis.n_pos = (int)vc["num_position_embeddings"].i();
    if (const Json* r = vc.find("rope_parameters"))
      if (r->is_obj() && r->find("rope_theta")) c.vis.theta = (float)(*r)["rope_theta"].d();
    c.image_token = (int)root["image_token_id"].i();
    c.vision_start = (int)root["vision_start_token_id"].i();
    c.vision_end = (int)root["vision_end_token_id"].i();
  }
  return c;
}

// ------------------------------------------------------------------------------------------------ loading
Linear Model::load_linear(const std::string& name) {
  const TensorRef& t = st_->get(name + ".weight");
  Linear L;
  FQ_CHECK(t.shape.size() == 2, "linear %s not 2D\n", name.c_str());
  L.rows = (int)t.shape[0];
  L.cols = (int)t.shape[1];
  if (t.dtype == DType::BF16) {
    L.kind = Linear::BF16;
    L.bf16 = (const uint16_t*)t.data;
  } else if (t.dtype == DType::F8_E4M3) {
    L.kind = Linear::FP8;
    L.fp8 = t.data;
    const TensorRef& s = st_->get(name + ".weight_scale_inv");
    FQ_CHECK(s.dtype == DType::F32, "scale dtype for %s\n", name.c_str());
    L.scale = (const float*)s.data;
    L.scale_cols = (int)s.shape[1];
    FQ_CHECK(s.shape[0] == (L.rows + 127) / 128 && s.shape[1] == (L.cols + 127) / 128, "scale shape %s\n", name.c_str());
  } else {
    FQ_CHECK(false, "unsupported dtype for %s\n", name.c_str());
  }
  return L;
}

std::vector<float> Model::load_vec(const std::string& name, float add) {
  const TensorRef& t = st_->get(name);
  std::vector<float> v(t.numel());
  for (size_t i = 0; i < v.size(); i++) {
    float x;
    switch (t.dtype) {
      case DType::BF16: x = bf16_to_f32(((const uint16_t*)t.data)[i]); break;
      case DType::F32: x = ((const float*)t.data)[i]; break;
      case DType::F16: x = f16_bits_to_f32(((const uint16_t*)t.data)[i]); break;
      default: FQ_CHECK(false, "load_vec dtype %s\n", name.c_str());
    }
    v[i] = x + add;
  }
  return v;
}

Model::Model(const std::string& dir, const Options& opt) : opt_(opt) {
  double t0 = now_s();
  c_ = Config::load(dir);
  st_ = std::make_unique<SafeTensors>(dir);
  int nt = opt.threads > 0 ? opt.threads : (int)std::thread::hardware_concurrency();
  pool_ = std::make_unique<ThreadPool>(nt);
  const std::string P = "model.language_model.";
  embed_ = (const uint16_t*)st_->get(P + "embed_tokens.weight").data;
  lm_head_ = load_linear("lm_head");
  auto load_gr = [&](const std::string& pre, bool combine) {
    GatedRes g;
    g.norm = load_vec(pre + "hc_norm.weight", 1.0f);
    g.down = load_linear(pre + "input_mix_weight_down");
    g.up = load_linear(pre + "input_mix_weight_up");
    if (combine) g.inject = load_linear(pre + "block_inject_weight");
    return g;
  };
  final_mix_ = load_gr(P + "hyper_connection_mixer.", false);
  L_.resize(c_.n_layers);
  for (int l = 0; l < c_.n_layers; l++) {
    std::string pre = P + "layers." + std::to_string(l) + ".";
    LayerW& w = L_[l];
    w.attn_hc = load_gr(pre + "attn_hyper_connection.", true);
    w.mlp_hc = load_gr(pre + "mlp_hyper_connection.", true);
    w.full = c_.is_full[l];
    if (!w.full) {
      std::string a = pre + "linear_attn.";
      w.lin.qkv = load_linear(a + "in_proj_qkv");
      w.lin.z = load_linear(a + "in_proj_z");
      w.lin.b = load_linear(a + "in_proj_b");
      w.lin.a = load_linear(a + "in_proj_a");
      w.lin.out = load_linear(a + "out_proj");
      w.lin.conv_w = load_vec(a + "conv1d.weight");
      w.lin.negA = load_vec(a + "A_log");
      for (auto& v : w.lin.negA) v = -std::exp(v);
      w.lin.dt_bias = load_vec(a + "dt_bias");
      w.lin.norm_w = load_vec(a + "norm.weight");
    } else {
      std::string a = pre + "self_attn.";
      w.att.q = load_linear(a + "q_proj");
      w.att.k = load_linear(a + "k_proj");
      w.att.v = load_linear(a + "v_proj");
      w.att.o = load_linear(a + "o_proj");
      w.att.idx_qk = load_linear(a + "indexer.index_qk_proj");
      w.att.q_norm = load_vec(a + "q_norm.weight", 1.f);
      w.att.k_norm = load_vec(a + "k_norm.weight", 1.f);
      w.att.iq_norm = load_vec(a + "indexer.q_layernorm.weight", 1.f);
      w.att.ik_norm = load_vec(a + "indexer.k_layernorm.weight", 1.f);
    }
    std::string m = pre + "mlp.";
    w.moe.router = load_linear(m + "gate");
    w.moe.gate.resize(c_.n_experts);
    w.moe.up.resize(c_.n_experts);
    w.moe.down.resize(c_.n_experts);
    for (int e = 0; e < c_.n_experts; e++) {
      std::string ep = m + "experts." + std::to_string(e) + ".";
      w.moe.gate[e] = load_linear(ep + "gate_proj");
      w.moe.up[e] = load_linear(ep + "up_proj");
      w.moe.down[e] = load_linear(ep + "down_proj");
    }
    w.moe.sh_gate = load_linear(m + "shared_expert.gate_proj");
    w.moe.sh_up = load_linear(m + "shared_expert.up_proj");
    w.moe.sh_down = load_linear(m + "shared_expert.down_proj");
    w.moe.sh_g = load_linear(m + "shared_expert_gate");
    if (std::find(c_.ple_layer_ids.begin(), c_.ple_layer_ids.end(), l + 1) != c_.ple_layer_ids.end()) {
      auto p = std::make_unique<PLEW>();
      std::string e = pre + "ple.";
      for (int i = 0;; i++) {
        std::string sn = e + "ple_embedding.ngram_embedding.shard_" + std::to_string(i) + ".weight";
        if (!st_->has(sn)) break;
        const TensorRef& t = st_->get(sn);
        FQ_CHECK(t.dtype == DType::F8_E4M3, "ngram shard dtype\n");
        p->shards.push_back(t.data);
        if (i == 0) { p->shard_rows = t.shape[0]; p->row_dim = (int)t.shape[1]; }
        FQ_CHECK(t.shape[0] == p->shard_rows, "unequal ngram shards\n");
        st_->advise_random(sn);
      }
      p->scale = load_vec(e + "ple_embedding.ngram_embedding.weight_scale")[0];
      auto ld64 = [&](const std::string& n) {
        const TensorRef& t = st_->get(n);
        FQ_CHECK(t.dtype == DType::I64, "i64 %s\n", n.c_str());
        return std::vector<int64_t>((const int64_t*)t.data, (const int64_t*)t.data + t.numel());
      };
      p->mult = ld64(e + "ple_embedding.layer_multipliers");
      p->sizes = ld64(e + "ple_embedding.ngram_heads_vocab_sizes");
      p->offsets = ld64(e + "ple_embedding.ngram_heads_offsets");
      p->key = load_linear(e + "key_proj");
      p->value = load_linear(e + "value_proj");
      p->norm_key = load_vec(e + "norm_key.weight", 1.f);
      p->norm_query = load_vec(e + "norm_query.weight", 1.f);
      p->norm_conv = load_vec(e + "norm_conv.weight", 1.f);
      p->conv_w = load_vec(e + "conv1d.weight");
      w.ple = std::move(p);
    }
  }
  rope_inv_.resize(c_.rot_dim / 2);
  for (int i = 0; i < c_.rot_dim / 2; i++)
    rope_inv_[i] = (float)(1.0 / std::pow((double)c_.rope_theta, (2.0 * i) / c_.rot_dim));

  // Optional: re-quantize the big BF16 projections to block FP8 — halves bytes streamed per decoded token.
  if (opt.dense_fp8 != DenseFP8::None) {
    double tq = now_s();
    std::vector<Linear*> q = {&lm_head_};
    for (auto& w : L_) {
      if (w.full) { q.push_back(&w.att.q); q.push_back(&w.att.k); q.push_back(&w.att.v); q.push_back(&w.att.o); }
      else { q.push_back(&w.lin.qkv); q.push_back(&w.lin.z); q.push_back(&w.lin.out); }
      q.push_back(&w.moe.sh_gate); q.push_back(&w.moe.sh_up); q.push_back(&w.moe.sh_down);
      if (w.ple) { q.push_back(&w.ple->key); q.push_back(&w.ple->value); }
      if (opt.dense_fp8 == DenseFP8::All) {
        for (GatedRes* g : {&w.attn_hc, &w.mlp_hc}) { q.push_back(&g->down); q.push_back(&g->up); }
        if (w.full) q.push_back(&w.att.idx_qk);
      }
    }
    if (opt.dense_fp8 == DenseFP8::All) { q.push_back(&final_mix_.down); q.push_back(&final_mix_.up); }
    for (Linear* L : q) quantize_to_fp8(*L, *pool_);
    if (opt.verbose) fprintf(stderr, "[fq] quantized %zu dense projections to FP8 in %.2fs\n", q.size(), now_s() - tq);
  }
  reset();
  if (opt.verbose)
    fprintf(stderr, "[fq] loaded %d layers (%zu shards) in %.2fs, threads=%d, dense bytes/token=%.2f GB\n", c_.n_layers,
            st_->files().size(), now_s() - t0, nt, dense_bytes_per_token() / 1e9);
}

size_t Model::dense_bytes_per_token() const {
  size_t b = lm_head_.bytes() + final_mix_.down.bytes() + final_mix_.up.bytes();
  for (auto& w : L_) {
    for (const GatedRes* g : {&w.attn_hc, &w.mlp_hc}) b += g->down.bytes() + g->up.bytes() + g->inject.bytes();
    if (w.full) b += w.att.q.bytes() + w.att.k.bytes() + w.att.v.bytes() + w.att.o.bytes() + w.att.idx_qk.bytes();
    else b += w.lin.qkv.bytes() + w.lin.z.bytes() + w.lin.out.bytes() + w.lin.a.bytes() + w.lin.b.bytes();
    b += w.moe.router.bytes() + w.moe.sh_gate.bytes() + w.moe.sh_up.bytes() + w.moe.sh_down.bytes();
    b += (size_t)c_.top_k * (w.moe.gate[0].bytes() + w.moe.up[0].bytes() + w.moe.down[0].bytes());
  }
  return b;
}

void Model::reset() {
  hist_.clear();
  lin_state_.assign(c_.n_layers, {});
  att_state_.assign(c_.n_layers, {});
  ple_conv_.assign(c_.n_layers, {});
  int C = 2 * c_.lin_nk * c_.lin_dk + c_.lin_nv * c_.lin_dv;
  for (int l = 0; l < c_.n_layers; l++) {
    if (!c_.is_full[l]) {
      lin_state_[l].conv.assign((size_t)(c_.conv_k - 1) * C, 0.f);
      lin_state_[l].S.assign((size_t)c_.lin_nv * c_.lin_dk * c_.lin_dv, 0.f);
    }
    if (L_[l].ple) ple_conv_[l].assign((size_t)(c_.ple_conv_k - 1) * c_.ngram_size * c_.hc * c_.hidden, 0.f);
  }
}

// ------------------------------------------------------------------------------------------------ helpers
void Model::group_norm(const float* x, const float* w1p, int T, int groups, int gsize, float* out) {
  auto body = [&](int64_t a, int64_t b) {
    for (int64_t tg = a; tg < b; tg++) {
      const float* xi = x + tg * gsize;
      float* o = out + tg * gsize;
      const float* w = w1p + (tg % groups) * gsize;
      float inv = 1.0f / std::sqrt(sumsq_f32(xi, gsize) / gsize + c_.eps);
      for (int i = 0; i < gsize; i++) o[i] = xi[i] * inv * w[i];
    }
  };
  int64_t n = (int64_t)T * groups;
  if (n >= 64) pool_->parallel_for(n, 8, body);
  else body(0, n);
}

static void rope_inplace(float* x, int rot, float pos, const float* inv) {
  int h = rot / 2;
  for (int i = 0; i < h; i++) {
    float f = pos * inv[i];
    float cs = std::cos(f), sn = std::sin(f);
    float a = x[i], b = x[i + h];
    x[i] = a * cs - b * sn;
    x[i + h] = b * cs + a * sn;
  }
}

static void rmsnorm1p(float* x, int n, const float* w1p, float eps) {
  float inv = 1.0f / std::sqrt(sumsq_f32(x, n) / n + eps);
  for (int i = 0; i < n; i++) x[i] = x[i] * inv * w1p[i];
}

// hyper-connection input mixer: produces the block input (mixed) and the per-stream injection weights.
void Model::gated_residual(const GatedRes& g, const float* H, int T, float* mixed, float* inj) {
  const int hs = c_.hidden, hc = c_.hc, W = hs * hc;
  std::vector<float> Hn((size_t)T * W), a((size_t)T * g.down.rows), m((size_t)T * W);
  group_norm(H, g.norm.data(), T, hc, hs, Hn.data());
  linear(g.down, Hn.data(), a.data(), T, *pool_);
  for (auto& v : a) v = silu(v / hc);
  linear(g.up, a.data(), m.data(), T, *pool_);
  auto body = [&](int64_t t0, int64_t t1) {
    for (int64_t t = t0; t < t1; t++) {
      float* mx = mixed + t * hs;
      const float* mt = m.data() + t * W;
      const float* ht = Hn.data() + t * W;
      for (int i = 0; i < hs; i++) mx[i] = 0;
      for (int s = 0; s < hc; s++)
        for (int i = 0; i < hs; i++) mx[i] += sigm(mt[s * hs + i]) * ht[s * hs + i];
      for (int i = 0; i < hs; i++) mx[i] *= 1.0f / hc;
    }
  };
  if (T > 1) pool_->parallel_for(T, 1, body);
  else body(0, 1);
  if (inj) {
    linear(g.inject, Hn.data(), inj, T, *pool_);
    for (int i = 0; i < T * hc; i++) inj[i] = 2.0f * sigm(inj[i] / hc);
  }
}

void Model::inject(float* H, const float* y, const float* inj, int T) {
  const int hs = c_.hidden, hc = c_.hc;
  for (int t = 0; t < T; t++)
    for (int s = 0; s < hc; s++) axpy_f32(H + ((size_t)t * hc + s) * hs, y + (size_t)t * hs, inj[t * hc + s], hs);
}

// ------------------------------------------------------------------------------------------------ Gated DeltaNet
void Model::deltanet(int l, const float* x, int T, float* y) {
  const LinearAttnW& w = L_[l].lin;
  LinState& S = lin_state_[l];
  const int nk = c_.lin_nk, nv = c_.lin_nv, dk = c_.lin_dk, dv = c_.lin_dv, K = c_.conv_k;
  const int kd = nk * dk, vd = nv * dv, C = 2 * kd + vd;
  std::vector<float> qkv((size_t)T * C), z((size_t)T * vd), b((size_t)T * nv), a((size_t)T * nv);
  linear(w.qkv, x, qkv.data(), T, *pool_);
  linear(w.z, x, z.data(), T, *pool_);
  linear(w.b, x, b.data(), T, *pool_);
  linear(w.a, x, a.data(), T, *pool_);
  // causal depthwise conv (kernel K) with rolling state, then SiLU — in place on qkv
  pool_->parallel_for(C, 256, [&](int64_t c0, int64_t c1) {
    std::vector<float> win(K);
    for (int64_t c = c0; c < c1; c++) {
      const float* wc = w.conv_w.data() + c * K;
      for (int j = 0; j < K - 1; j++) win[j] = S.conv[(size_t)j * C + c];
      for (int t = 0; t < T; t++) {
        win[K - 1] = qkv[(size_t)t * C + c];
        float o = 0;
        for (int j = 0; j < K; j++) o += wc[j] * win[j];
        for (int j = 0; j < K - 1; j++) win[j] = win[j + 1];
        qkv[(size_t)t * C + c] = silu(o);
      }
      for (int j = 0; j < K - 1; j++) S.conv[(size_t)j * C + c] = win[j];
    }
  });
  // l2-normalize q, k per head; scale q by 1/sqrt(dk)
  for (int t = 0; t < T; t++) {
    float* row = qkv.data() + (size_t)t * C;
    for (int h = 0; h < 2 * nk; h++) {
      float* v = row + h * dk;
      float inv = 1.0f / std::sqrt(sumsq_f32(v, dk) + 1e-6f);
      if (h < nk) inv *= 1.0f / std::sqrt((float)dk);
      for (int i = 0; i < dk; i++) v[i] *= inv;
    }
  }
  std::vector<float> core((size_t)T * vd);
  const int rep = nv / nk;
  pool_->parallel_for(nv, 1, [&](int64_t h0, int64_t h1) {
    std::vector<float> kv(dv), delta(dv);
    for (int64_t h = h0; h < h1; h++) {
      float* Sh = S.S.data() + (size_t)h * dk * dv;
      int kh = (int)h / rep;
      for (int t = 0; t < T; t++) {
        const float* row = qkv.data() + (size_t)t * C;
        const float* q = row + kh * dk;
        const float* k = row + kd + kh * dk;
        const float* v = row + 2 * kd + h * dv;
        float beta = sigm(b[(size_t)t * nv + h]);
        float g = std::exp(w.negA[h] * softplus(a[(size_t)t * nv + h] + w.dt_bias[h]));
        std::fill(kv.begin(), kv.end(), 0.f);
        for (int i = 0; i < dk; i++) {
          float* Si = Sh + (size_t)i * dv;
          float32x4_t gg = vdupq_n_f32(g), kk = vdupq_n_f32(k[i]);
          for (int j = 0; j < dv; j += 4) {
            float32x4_t s = vmulq_f32(vld1q_f32(Si + j), gg);
            vst1q_f32(Si + j, s);
            vst1q_f32(&kv[j], vfmaq_f32(vld1q_f32(&kv[j]), s, kk));
          }
        }
        for (int j = 0; j < dv; j++) delta[j] = (v[j] - kv[j]) * beta;
        float* o = core.data() + (size_t)t * vd + h * dv;
        for (int j = 0; j < dv; j++) o[j] = 0;
        for (int i = 0; i < dk; i++) {
          float* Si = Sh + (size_t)i * dv;
          float32x4_t kk = vdupq_n_f32(k[i]), qq = vdupq_n_f32(q[i]);
          for (int j = 0; j < dv; j += 4) {
            float32x4_t s = vfmaq_f32(vld1q_f32(Si + j), kk, vld1q_f32(&delta[j]));
            vst1q_f32(Si + j, s);
            vst1q_f32(o + j, vfmaq_f32(vld1q_f32(o + j), s, qq));
          }
        }
        // gated RMSNorm (weight * norm(o) * sigmoid(z))
        float inv = 1.0f / std::sqrt(sumsq_f32(o, dv) / dv + c_.eps);
        const float* zz = z.data() + (size_t)t * vd + h * dv;
        for (int j = 0; j < dv; j++) o[j] = w.norm_w[j] * (o[j] * inv) * sigm(zz[j]);
      }
    }
  });
  linear(w.out, core.data(), y, T, *pool_);
}

// ------------------------------------------------------------------------------------------------ attention + QSA
void Model::attention(int l, const float* x, int T, float* y) {
  const FullAttnW& w = L_[l].att;
  AttnState& A = att_state_[l];
  const int nh = c_.n_heads, nkv = c_.n_kv, hd = c_.head_dim, rot = c_.rot_dim;
  const int ih = c_.idx_heads, id = c_.idx_dim, G = c_.idx_ratio;
  const int p0 = A.n;
  std::vector<float> qg((size_t)T * nh * 2 * hd), k((size_t)T * nkv * hd), v((size_t)T * nkv * hd);
  std::vector<float> iqk((size_t)T * (ih + 1) * id);
  linear(w.q, x, qg.data(), T, *pool_);
  linear(w.k, x, k.data(), T, *pool_);
  linear(w.v, x, v.data(), T, *pool_);
  linear(w.idx_qk, x, iqk.data(), T, *pool_);
  std::vector<float> q((size_t)T * nh * hd), gate((size_t)T * nh * hd), iq((size_t)T * ih * id);
  A.K.resize((size_t)(p0 + T) * nkv * hd);
  A.V.resize((size_t)(p0 + T) * nkv * hd);
  A.ik.resize((size_t)(p0 + T) * id);
  for (int t = 0; t < T; t++) {
    float pos = (float)(p0 + t);
    for (int h = 0; h < nh; h++) {
      const float* src = qg.data() + ((size_t)t * nh + h) * 2 * hd;
      float* qq = q.data() + ((size_t)t * nh + h) * hd;
      memcpy(qq, src, hd * 4);
      memcpy(gate.data() + ((size_t)t * nh + h) * hd, src + hd, hd * 4);
      rmsnorm1p(qq, hd, w.q_norm.data(), c_.eps);
      rope_inplace(qq, rot, pos, rope_inv_.data());
    }
    for (int h = 0; h < nkv; h++) {
      float* kk = k.data() + ((size_t)t * nkv + h) * hd;
      rmsnorm1p(kk, hd, w.k_norm.data(), c_.eps);
      rope_inplace(kk, rot, pos, rope_inv_.data());
    }
    for (int i = 0; i < nkv * hd; i++) {
      A.K[(size_t)(p0 + t) * nkv * hd + i] = f32_to_f16_bits(k[(size_t)t * nkv * hd + i]);
      A.V[(size_t)(p0 + t) * nkv * hd + i] = f32_to_f16_bits(v[(size_t)t * nkv * hd + i]);
    }
    const float* irow = iqk.data() + (size_t)t * (ih + 1) * id;
    for (int h = 0; h < ih; h++) {
      float* qq = iq.data() + ((size_t)t * ih + h) * id;
      memcpy(qq, irow + h * id, id * 4);
      rmsnorm1p(qq, id, w.iq_norm.data(), c_.eps);
      rope_inplace(qq, rot, pos, rope_inv_.data());
    }
    memcpy(A.ik.data() + (size_t)(p0 + t) * id, irow + ih * id, id * 4);
  }
  A.n = p0 + T;
  // newly completed compression groups: mean -> norm -> rope(at group start)
  int ng_old = p0 / G, ng_new = A.n / G;
  A.kc.resize((size_t)ng_new * id);
  for (int g = ng_old; g < ng_new; g++) {
    float* kc = A.kc.data() + (size_t)g * id;
    for (int i = 0; i < id; i++) {
      float s = 0;
      for (int j = 0; j < G; j++) s += A.ik[(size_t)(g * G + j) * id + i];
      kc[i] = s / G;
    }
    rmsnorm1p(kc, id, w.ik_norm.data(), c_.eps);
    rope_inplace(kc, rot, (float)(g * G), rope_inv_.data());
  }
  // token selection per query
  const int gbudget = c_.idx_budget / G;
  std::vector<std::vector<int>> sel(T);
  std::vector<char> dense(T, 0);
  pool_->parallel_for(T, 1, [&](int64_t t0, int64_t t1) {
    std::vector<float> sc;
    std::vector<int> ord;
    for (int64_t t = t0; t < t1; t++) {
      int p = p0 + (int)t, cg = (p + 1) / G;
      if (cg <= gbudget) { dense[t] = 1; continue; }
      sc.resize(cg);
      const float* qi = iq.data() + (size_t)t * ih * id;
      for (int g = 0; g < cg; g++) {
        float s = 0;
        for (int h = 0; h < ih; h++) s += std::max(0.f, dot_f32(qi + h * id, A.kc.data() + (size_t)g * id, id));
        sc[g] = s;
      }
      ord.resize(cg);
      std::iota(ord.begin(), ord.end(), 0);
      // ties (common: relu makes many scores exactly 0) broken toward the earlier group, deterministically
      std::nth_element(ord.begin(), ord.begin() + gbudget, ord.end(),
                       [&](int a, int b) { return sc[a] > sc[b] || (sc[a] == sc[b] && a < b); });
      ord.resize(gbudget);
      std::sort(ord.begin(), ord.end());
      auto& s = sel[t];
      s.clear();
      for (int g : ord)
        for (int j = 0; j < G; j++) s.push_back(g * G + j);
      for (int i = cg * G; i <= p; i++) s.push_back(i);
    }
  });
  // attention per (token, head)
  std::vector<float> out((size_t)T * nh * hd);
  const float scale = 1.0f / std::sqrt((float)hd);
  const int rep = nh / nkv;
  pool_->parallel_for((int64_t)T * nh, 1, [&](int64_t a0, int64_t a1) {
    std::vector<float> sc, acc(hd), kf(hd);
    for (int64_t it = a0; it < a1; it++) {
      int t = (int)(it / nh), h = (int)(it % nh), kvh = h / rep, p = p0 + t;
      const float* qq = q.data() + ((size_t)t * nh + h) * hd;
      int n = dense[t] ? p + 1 : (int)sel[t].size();
      sc.resize(n);
      float mx = -INFINITY;
      for (int j = 0; j < n; j++) {
        int idx = dense[t] ? j : sel[t][j];
        const uint16_t* kr = A.K.data() + ((size_t)idx * nkv + kvh) * hd;
        float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0);
        for (int i = 0; i < hd; i += 8) {
          float16x8_t kh = vreinterpretq_f16_u16(vld1q_u16(kr + i));
          s0 = vfmaq_f32(s0, vcvt_f32_f16(vget_low_f16(kh)), vld1q_f32(qq + i));
          s1 = vfmaq_f32(s1, vcvt_high_f32_f16(kh), vld1q_f32(qq + i + 4));
        }
        float s = vaddvq_f32(vaddq_f32(s0, s1)) * scale;
        sc[j] = s;
        mx = std::max(mx, s);
      }
      float sum = 0;
      for (int j = 0; j < n; j++) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
      std::fill(acc.begin(), acc.end(), 0.f);
      for (int j = 0; j < n; j++) {
        int idx = dense[t] ? j : sel[t][j];
        const uint16_t* vr = A.V.data() + ((size_t)idx * nkv + kvh) * hd;
        float32x4_t pw = vdupq_n_f32(sc[j] / sum);
        for (int i = 0; i < hd; i += 8) {
          float16x8_t vh = vreinterpretq_f16_u16(vld1q_u16(vr + i));
          vst1q_f32(&acc[i], vfmaq_f32(vld1q_f32(&acc[i]), vcvt_f32_f16(vget_low_f16(vh)), pw));
          vst1q_f32(&acc[i + 4], vfmaq_f32(vld1q_f32(&acc[i + 4]), vcvt_high_f32_f16(vh), pw));
        }
      }
      float* o = out.data() + ((size_t)t * nh + h) * hd;
      const float* gt = gate.data() + ((size_t)t * nh + h) * hd;
      for (int i = 0; i < hd; i++) o[i] = acc[i] * sigm(gt[i]);
    }
  });
  linear(w.o, out.data(), y, T, *pool_);
}

// ------------------------------------------------------------------------------------------------ MoE
void Model::moe(const MoEW& m, const float* x, int T, float* y) {
  const int hs = c_.hidden, E = c_.n_experts, K = c_.top_k, I = c_.moe_inter, SI = c_.shared_inter;
  std::vector<float> logits((size_t)T * E);
  linear(m.router, x, logits.data(), T, *pool_);
  std::vector<int> topi((size_t)T * K);
  std::vector<float> topw((size_t)T * K);
  for (int t = 0; t < T; t++) {
    float* lg = logits.data() + (size_t)t * E;
    float mx = *std::max_element(lg, lg + E), sum = 0;
    for (int e = 0; e < E; e++) { lg[e] = std::exp(lg[e] - mx); sum += lg[e]; }
    for (int e = 0; e < E; e++) lg[e] /= sum;
    std::vector<int> ord(E);
    std::iota(ord.begin(), ord.end(), 0);
    std::partial_sort(ord.begin(), ord.begin() + K, ord.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    float ws = 0;
    for (int k = 0; k < K; k++) ws += lg[ord[k]];
    for (int k = 0; k < K; k++) {
      topi[t * K + k] = ord[k];
      topw[t * K + k] = c_.norm_topk ? lg[ord[k]] / ws : lg[ord[k]];
    }
  }
  // shared expert (gated)
  std::vector<float> sg((size_t)T * SI), su((size_t)T * SI), sgate(T);
  linear(m.sh_gate, x, sg.data(), T, *pool_);
  linear(m.sh_up, x, su.data(), T, *pool_);
  for (size_t i = 0; i < sg.size(); i++) sg[i] = silu(sg[i]) * su[i];
  linear(m.sh_down, sg.data(), y, T, *pool_);
  linear(m.sh_g, x, sgate.data(), T, *pool_);
  for (int t = 0; t < T; t++) {
    float g = sigm(sgate[t]);
    for (int i = 0; i < hs; i++) y[(size_t)t * hs + i] *= g;
  }

  if (T == 1) {
    // Decode: two fused parallel regions over all K experts (gate+up rows, then down rows with weighted sum).
    std::vector<float> h((size_t)K * 2 * I);
    pool_->parallel_for((int64_t)K * 2 * I, 32, [&](int64_t a, int64_t b) {
      while (a < b) {
        int k = (int)(a / (2 * I)), rr = (int)(a % (2 * I));
        int e = topi[k];
        const Linear& W = rr < I ? m.gate[e] : m.up[e];
        int r0 = rr % I, r1 = std::min<int64_t>(I, r0 + (b - a));
        if (rr < I) r1 = std::min(r1, I);
        linear_rows_1(W, x, h.data() + (size_t)k * 2 * I + (rr < I ? 0 : I), r0, r1);
        a += r1 - r0;
      }
    });
    for (int k = 0; k < K; k++) {
      float* hk = h.data() + (size_t)k * 2 * I;
      for (int i = 0; i < I; i++) hk[i] = silu(hk[i]) * hk[I + i];
    }
    pool_->parallel_for(hs, 16, [&](int64_t r0, int64_t r1) {
      for (int64_t r = r0; r < r1; r++) {
        float s = 0;
        for (int k = 0; k < K; k++) s += topw[k] * row_dot(m.down[topi[k]], (int)r, h.data() + (size_t)k * 2 * I);
        y[r] += s;
      }
    });
    return;
  }
  // Prefill: group tokens by expert.
  std::vector<std::vector<std::pair<int, float>>> toks(E);
  for (int t = 0; t < T; t++)
    for (int k = 0; k < K; k++) toks[topi[t * K + k]].push_back({t, topw[t * K + k]});
  std::vector<float> partial((size_t)T * K * hs, 0.f);  // per (token, slot) outputs, summed at the end
  std::vector<int> slot_of((size_t)T * E, -1);
  for (int t = 0; t < T; t++)
    for (int k = 0; k < K; k++) slot_of[(size_t)t * E + topi[t * K + k]] = k;
  auto run_expert = [&](int e, bool parallel) {
    auto& tl = toks[e];
    int n = (int)tl.size();
    if (!n) return;
    std::vector<float> X((size_t)n * hs), G((size_t)n * I), U((size_t)n * I), D((size_t)n * hs);
    for (int i = 0; i < n; i++) memcpy(X.data() + (size_t)i * hs, x + (size_t)tl[i].first * hs, hs * 4);
    if (parallel) {
      linear(m.gate[e], X.data(), G.data(), n, *pool_);
      linear(m.up[e], X.data(), U.data(), n, *pool_);
    } else {
      for (int i = 0; i < n; i++) {
        linear_rows_1(m.gate[e], X.data() + (size_t)i * hs, G.data() + (size_t)i * I, 0, I);
        linear_rows_1(m.up[e], X.data() + (size_t)i * hs, U.data() + (size_t)i * I, 0, I);
      }
    }
    for (size_t i = 0; i < G.size(); i++) G[i] = silu(G[i]) * U[i];
    if (parallel) linear(m.down[e], G.data(), D.data(), n, *pool_);
    else
      for (int i = 0; i < n; i++) linear_rows_1(m.down[e], G.data() + (size_t)i * I, D.data() + (size_t)i * hs, 0, hs);
    for (int i = 0; i < n; i++) {
      int t = tl[i].first, k = slot_of[(size_t)t * E + e];
      float* dst = partial.data() + ((size_t)t * K + k) * hs;
      const float* src = D.data() + (size_t)i * hs;
      for (int j = 0; j < hs; j++) dst[j] = tl[i].second * src[j];
    }
  };
  std::vector<int> small;
  for (int e = 0; e < E; e++) {
    if ((int)toks[e].size() >= 16) run_expert(e, true);
    else if (!toks[e].empty()) small.push_back(e);
  }
  pool_->parallel_for((int64_t)small.size(), 1, [&](int64_t a, int64_t b) {
    for (int64_t i = a; i < b; i++) run_expert(small[i], false);
  });
  for (int t = 0; t < T; t++)
    for (int k = 0; k < K; k++) axpy_f32(y + (size_t)t * hs, partial.data() + ((size_t)t * K + k) * hs, 1.0f, hs);
}

// ------------------------------------------------------------------------------------------------ PLE (n-gram)
void Model::ple(const PLEW& p, int l, float* H, int T) {
  const int hs = c_.hidden, hc = c_.hc, W = hs * hc, D = c_.ple_embed_dim, n = c_.ngram_size;
  const int hpn = c_.heads_per_ngram, nheads = (n - 1) * hpn;
  const int p0 = (int)hist_.size() - T;  // hist_ already holds this chunk's tokens
  const int eos = c_.eos;
  FQ_CHECK(nheads * p.row_dim == D, "ple dims\n");
  std::vector<float> e((size_t)T * D);
  for (int t = 0; t < T; t++) {
    int pos = p0 + t;
    auto tok = [&](int s) -> int64_t {
      if (s == 0) return hist_[pos];
      if (pos - s < 0) return eos;
      for (int j = pos - s; j < pos; j++)
        if (hist_[j] == eos) return eos;
      return hist_[pos - s];
    };
    int col = 0;
    for (int ng = 2; ng <= n; ng++) {
      uint64_t mixed = (uint64_t)tok(0) * (uint64_t)p.mult[0];
      for (int q = 1; q < ng; q++) mixed ^= (uint64_t)tok(q) * (uint64_t)p.mult[q];
      int64_t sm = (int64_t)mixed;
      for (int h = 0; h < hpn; h++, col++) {
        int hi = (ng - 2) * hpn + h;
        int64_t r = sm % p.sizes[hi];
        if (r < 0) r += p.sizes[hi];
        int64_t row = r + p.offsets[hi];
        const uint8_t* src = p.shards[row / p.shard_rows] + (row % p.shard_rows) * p.row_dim;
        float* dst = e.data() + (size_t)t * D + col * p.row_dim;
        for (int i = 0; i < p.row_dim; i++) dst[i] = fp8e4m3_to_f32(src[i]) * p.scale;
      }
    }
  }
  std::vector<float> key((size_t)T * W), val((size_t)T * hs), qn((size_t)T * W), gv((size_t)T * W), gvn((size_t)T * W);
  linear(p.key, e.data(), key.data(), T, *pool_);
  group_norm(key.data(), p.norm_key.data(), T, hc, hs, key.data());
  linear(p.value, e.data(), val.data(), T, *pool_);
  group_norm(H, p.norm_query.data(), T, hc, hs, qn.data());
  for (int t = 0; t < T; t++)
    for (int s = 0; s < hc; s++) {
      size_t o = (size_t)t * W + s * hs;
      float g = dot_f32(key.data() + o, qn.data() + o, hs) / std::sqrt((float)hs);
      g = std::sqrt(std::max(std::fabs(g), 1e-6f)) * (g > 0 ? 1.f : (g < 0 ? -1.f : 0.f));
      float sg = sigm(g);
      for (int i = 0; i < hs; i++) gv[o + i] = sg * val[(size_t)t * hs + i];
    }
  group_norm(gv.data(), p.norm_conv.data(), T, hc, hs, gvn.data());
  // dilated causal depthwise conv (kernel Kc, dilation n) over gvn with rolling state of (Kc-1)*n steps
  const int Kc = c_.ple_conv_k, dil = n, P = (Kc - 1) * dil;
  std::vector<float>& st = ple_conv_[l];
  pool_->parallel_for(W, 256, [&](int64_t c0, int64_t c1) {
    std::vector<float> ext(P + T);
    for (int64_t c = c0; c < c1; c++) {
      for (int j = 0; j < P; j++) ext[j] = st[(size_t)j * W + c];
      for (int t = 0; t < T; t++) ext[P + t] = gvn[(size_t)t * W + c];
      const float* wc = p.conv_w.data() + c * Kc;
      for (int t = 0; t < T; t++) {
        float o = 0;
        for (int j = 0; j < Kc; j++) o += wc[j] * ext[t + j * dil];
        H[(size_t)t * W + c] += gv[(size_t)t * W + c] + silu(o);
      }
      for (int j = 0; j < P; j++) st[(size_t)j * W + c] = ext[T + j];
    }
  });
}

// ------------------------------------------------------------------------------------------------ forward
void Model::forward(const int* ids, int T, std::vector<float>& logits, bool all_logits) {
  const int hs = c_.hidden, hc = c_.hc, W = hs * hc;
  for (int t = 0; t < T; t++) hist_.push_back(ids[t]);
  std::vector<float> H((size_t)T * W), mixed((size_t)T * hs), y((size_t)T * hs), inj((size_t)T * hc);
  for (int t = 0; t < T; t++) {
    const uint16_t* er = embed_ + (size_t)ids[t] * hs;
    for (int s = 0; s < hc; s++)
      for (int i = 0; i < hs; i++) H[(size_t)t * W + s * hs + i] = bf16_to_f32(er[i]);
  }
  for (int l = 0; l < c_.n_layers; l++) {
    LayerW& w = L_[l];
    if (w.ple) ple(*w.ple, l, H.data(), T);
    gated_residual(w.attn_hc, H.data(), T, mixed.data(), inj.data());
    if (w.full) attention(l, mixed.data(), T, y.data());
    else deltanet(l, mixed.data(), T, y.data());
    inject(H.data(), y.data(), inj.data(), T);
    gated_residual(w.mlp_hc, H.data(), T, mixed.data(), inj.data());
    moe(w.moe, mixed.data(), T, y.data());
    inject(H.data(), y.data(), inj.data(), T);
  }
  int To = all_logits ? T : 1;
  const float* Hl = H.data() + (size_t)(T - To) * W;
  gated_residual(final_mix_, Hl, To, mixed.data(), nullptr);
  logits.resize((size_t)To * c_.vocab);
  linear(lm_head_, mixed.data(), logits.data(), To, *pool_);
}

}  // namespace fq
