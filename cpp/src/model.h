#pragma once
#include <memory>
#include <string>
#include <vector>

#include "kernels.h"
#include "safetensors.h"
#include "threadpool.h"

namespace fq {

class ImageStore;

struct Config {
  int hidden = 0, hc = 0, hc_lowrank = 0;
  int head_dim = 0, n_heads = 0, n_kv = 0, rot_dim = 0;
  int lin_nk = 0, lin_nv = 0, lin_dk = 0, lin_dv = 0, conv_k = 0;
  int n_experts = 0, top_k = 0, moe_inter = 0, shared_inter = 0;
  int n_layers = 0, vocab = 0, eos = 0;
  float eps = 1e-6f, rope_theta = 1e7f;
  bool norm_topk = true;
  int ngram_size = 0, heads_per_ngram = 0, ple_embed_dim = 0, ple_conv_k = 0;
  std::vector<int> ple_layer_ids;  // one-indexed
  std::vector<bool> is_full;
  int idx_heads = 0, idx_dim = 0, idx_budget = 0, idx_ratio = 0;
  // interleaved multimodal RoPE: rotary frequency j uses the H position if j % 3 == 1 && j < 3 * mrope_h, the W
  // position if j % 3 == 2 && j < 3 * mrope_w, else T (0 = plain RoPE; text tokens have T == H == W)
  int mrope_h = 0, mrope_w = 0;
  // vision tower (0 depth = none)
  struct Vision {
    int depth = 0, hidden = 0, heads = 0, inter = 0, patch = 0, merge = 0, temporal = 0, out = 0, n_pos = 0;
    float theta = 10000.f;
  } vis;
  int image_token = -1, vision_start = -1, vision_end = -1;
  static Config load(const std::string& dir);
};

enum class DenseFP8 { None, Main, All };

struct GatedRes {
  std::vector<float> norm;  // 1 + w, [hc*hidden]
  Linear down, up, inject;
};
struct LinearAttnW {
  Linear qkv, z, b, a, out;
  std::vector<float> conv_w;  // [C][K]
  std::vector<float> negA, dt_bias, norm_w;
};
struct FullAttnW {
  Linear q, k, v, o, idx_qk;
  std::vector<float> q_norm, k_norm, iq_norm, ik_norm;  // all 1+w
};
struct MoEW {
  Linear router;
  std::vector<Linear> gate, up, down;
  Linear sh_gate, sh_up, sh_down, sh_g;
};
struct PLEW {
  std::vector<const uint8_t*> shards;
  int64_t shard_rows = 0;
  int row_dim = 0;
  float scale = 1;
  std::vector<int64_t> mult, sizes, offsets;
  Linear key, value;
  std::vector<float> norm_key, norm_query, norm_conv;  // 1+w
  std::vector<float> conv_w;                           // [C][K]
};
struct LayerW {
  GatedRes attn_hc, mlp_hc;
  bool full = false;
  LinearAttnW lin;
  FullAttnW att;
  MoEW moe;
  std::unique_ptr<PLEW> ple;
};

struct Options {
  int threads = 0;
  DenseFP8 dense_fp8 = DenseFP8::None;
  bool verbose = true;
  int max_chunk = 256;      // Metal: scratch is sized for this many tokens per forward()
  int max_context = 16384;  // Metal: KV cache capacity
  bool mtp = false;         // Metal: load the MTP head for speculative decoding
  int mtp_depth = 1;        // Metal: max draft tokens per verify step (1..6)
  int snapshots = 6;        // Metal: prefix-cache snapshot slots
  int lanes = 2;            // Metal: attention-cache lanes (memory is committed only where written)
  bool vision = true;       // Metal: load the vision tower (if the checkpoint has one)
  double expert_cache_gb = 0;  // Metal: > 0 keeps the routed experts in a pool of this size, loaded on demand
  std::string expert_cache_dir;  // Metal: where the expert file goes (empty: ~/Library/Caches/fastqwen; "none": shards)
};

// Memory owned / mapped by an engine (bytes)
struct MemInfo {
  size_t weights_gpu = 0;      // mmap'd checkpoint shards wrapped as GPU buffers (unified memory, no copy)
  size_t weights_cpu = 0;      // mmap'd shards read by the CPU only (PLE n-gram tables)
  size_t weights_requant = 0;  // BF16 projections re-quantized to block FP8 (owned copies)
  size_t weights_gpu_resident = 0, weights_cpu_resident = 0;  // of the mapped shards, in memory (sampled mincore)
  size_t kv_capacity = 0;      // attention K/V + indexer caches, allocated for the full context
  size_t kv_used = 0;          // the part holding the current tokens
  size_t state = 0;            // recurrent states, speculative checkpoints, prefix snapshot
  size_t other = 0;            // scratch activations, small weight vectors, tables
  size_t expert_cache = 0, expert_cache_cap = 0;  // expert pool: filled / capacity (0 = all experts mapped)
  long expert_hits = 0, expert_loads = 0;          // per (MoE call, expert): found in the pool / read from SSD
  double expert_load_s = 0;                        // time spent reading experts
  size_t gpu_allocated = 0;    // MTLDevice.currentAllocatedSize
  size_t gpu_budget = 0;       // MTLDevice.recommendedMaxWorkingSetSize
  int ctx_used = 0, ctx_max = 0;
  size_t owned() const { return weights_requant + kv_capacity + state + other + expert_cache; }
};

// Common interface of the CPU (NEON/Accelerate) and GPU (Metal) engines.
class Engine {
 public:
  virtual ~Engine() = default;
  virtual const Config& cfg() const = 0;
  virtual void reset() = 0;
  // after a GpuError: drop every cached state (all lanes, all snapshots) so the next request starts clean
  virtual void recover() { reset(); }
  // Feed T tokens; returns logits for the last token (or all T if all_logits) in `logits` ([T or 1][vocab]).
  virtual void forward(const int* ids, int T, std::vector<float>& logits, bool all_logits = false) = 0;

  // MTP speculative decoding (Metal engine with --mtp)
  virtual bool has_mtp() const { return false; }
  // Run the MTP head over the pending rows (main-model positions whose next token is now known: `toks`, n <= 7);
  // returns the greedy draft for the token after the last of them. With drafts/k > 1 the head is chained on its
  // own output for up to k greedy drafts (drafts[0] is the returned one): draft j > 1 is made and kept only while
  // the product of the drafts' softmax probabilities stays >= p_min. *n_drafts receives the count kept.
  virtual int mtp_draft(const int*, int, int* drafts = nullptr, int k = 1, float p_min = 0.f, int* n_drafts = nullptr) {
    return -1;
  }
  // Verify step: feed T tokens with all logits, keeping a rollback point after the first.
  virtual void spec_forward(const int* ids, int T, std::vector<float>& logits) { forward(ids, T, logits, true); }
  // Keep only the first `keep` tokens (1 <= keep < T) of the last spec_forward.
  virtual void spec_reject(int keep = 1) {}

  // Prefix cache (Metal engine): tokens currently in the cache, and saved states in numbered slots. The recurrent
  // (DeltaNet, conv) states cannot be rewound, so a snapshot is the only way back to an earlier position;
  // attention caches are position-indexed and need no copy (a snapshot stays usable while the cached tokens
  // before its position are unchanged). save_snapshot stores the state at the current end of tokens(); valid
  // right after forward(). restore_snapshot switches to the snapshot's lane and rewinds tokens() to its position.
  virtual const std::vector<int>& tokens() const = 0;
  // Cache lanes: separate attention-cache regions (each max_context tokens), so that interleaved conversations
  // (e.g. a chat UI's title-generation request between two chat turns) do not overwrite each other's cache. The
  // recurrent state is shared: after set_lane() the caller must restore a snapshot of that lane or reset().
  virtual int lanes() const { return 1; }
  virtual int lane() const { return 0; }
  virtual void set_lane(int) {}
  virtual const std::vector<int>& lane_tokens(int) const { return tokens(); }  // tokens cached in a lane
  virtual int snapshot_slots() const { return 0; }
  virtual bool save_snapshot(int slot) { return false; }
  virtual bool restore_snapshot(int slot) { return false; }
  virtual int max_context() const { return 1 << 30; }
  // residency: also estimate which mapped weight pages are in memory (sampled mincore over the shards)
  virtual MemInfo mem_info(bool residency = false) const { return {}; }
  // Vision (Metal engine): encode one image's patches (vision.h ImagePatches layout, gh x gw patch grid) into its
  // language-model embeddings, out = [gh*gw / merge^2][hidden]. Prompt token ids >= vocab are image tokens, resolved
  // through the image store (their embeddings and M-RoPE positions).
  virtual bool has_vision() const { return false; }
  virtual bool encode_image(const float* patches, int gh, int gw, std::vector<float>& out) { return false; }
  virtual void set_image_store(const ImageStore* s) {}
  // Hint that a later forward() will feed ids[0..T) (ids[-n_before..-1] are the tokens just before them): start
  // reading what it will need from storage in the background. Optional.
  virtual void prefetch(const int* ids, int T, int n_before) {}
};

class Model : public Engine {
 public:
  Model(const std::string& dir, const Options& opt);
  const Config& cfg() const override { return c_; }
  void reset() override;
  void forward(const int* ids, int T, std::vector<float>& logits, bool all_logits = false) override;
  int pos() const { return (int)hist_.size(); }
  const std::vector<int>& tokens() const override { return hist_; }
  ThreadPool& pool() { return *pool_; }
  size_t dense_bytes_per_token() const;

 private:
  Linear load_linear(const std::string& name);
  std::vector<float> load_vec(const std::string& name, float add = 0.f);

  void gated_residual(const GatedRes& g, const float* H, int T, float* mixed, float* inj);
  void inject(float* H, const float* y, const float* inj, int T);
  void deltanet(int l, const float* x, int T, float* y);
  void attention(int l, const float* x, int T, float* y);
  void moe(const MoEW& m, const float* x, int T, float* y);
  void ple(const PLEW& p, int l, float* H, int T);
  void group_norm(const float* x, const float* w1p, int T, int groups, int gsize, float* out);

  Config c_;
  Options opt_;
  std::unique_ptr<SafeTensors> st_;
  std::unique_ptr<ThreadPool> pool_;
  std::vector<float> embed_unused_;
  const uint16_t* embed_ = nullptr;
  Linear lm_head_;
  GatedRes final_mix_;
  std::vector<LayerW> L_;
  std::vector<float> rope_inv_;

  // ---- state ----
  std::vector<int> hist_;
  struct LinState {
    std::vector<float> conv;  // [(K-1)][C]
    std::vector<float> S;     // [nv][dk][dv]
  };
  struct AttnState {
    std::vector<uint16_t> K, V;  // f16 [n][nkv*hd]
    std::vector<float> ik;       // raw indexer keys [n][idim]
    std::vector<float> kc;       // compressed+roped [ngroups][idim]
    int n = 0;
  };
  std::vector<LinState> lin_state_;
  std::vector<AttnState> att_state_;
  std::vector<std::vector<float>> ple_conv_;  // per layer (empty if no PLE)
};

}  // namespace fq
