#pragma once
#include <functional>
#include <vector>

#include "model.h"
#include "sampler.h"

namespace fq {

struct GenResult {
  enum Finish { Stop, Length, Cancelled };
  Finish finish = Stop;
  int n_prompt = 0, n_cached = 0, n_gen = 0;
  double t_prompt = 0, t_gen = 0;  // seconds
  long draft_n = 0, draft_accepted = 0, steps = 0;  // steps: speculative verify passes
  long lookup_drafts = 0;  // drafts proposed by prompt lookup (the rest by the MTP head)
};

// Prompt processing with a prefix cache + token generation (plain or MTP speculative). One request at a time.
class Generator {
 public:
  // depth: draft tokens per speculative verify step (1..6)
  // p_min: keep chaining drafts while the product of their probabilities is >= p_min
  Generator(Engine& e, int chunk, std::vector<int> stop_ids, int depth = 1, float p_min = 0.f)
      : e_(e), chunk_(chunk), depth_(depth), pmin_(p_min), stop_(std::move(stop_ids)) {}

  // on_token(id) is called for every generated token except the stop tokens; return false to stop early.
  // depth: MTP draft tokens per step (0 = plain decoding; capped at the constructor's depth)
  GenResult run(const std::vector<int>& prompt, Sampler& smp, int max_tokens, int depth,
                const std::function<bool(int)>& on_token, float p_min = -1.f);
  int max_depth() const { return depth_; }
  // after a GpuError: forget the prefix cache and reset the engine (every lane and snapshot)
  void recover() {
    for (Snap& s : snaps_) s.toks.clear();
    e_.recover();
  }

  // tokens that can still be generated after a prompt of n tokens
  int room(int n_prompt) const { return e_.max_context() - n_prompt - depth_ - 2; }
  Engine& engine() { return e_; }
  // Token that opens a chat message (<|im_start|>): prefill also keeps a snapshot where the prompt's last message
  // starts, so a request that edits or regenerates only that message reuses everything before it.
  void set_message_token(int t) { msgTok_ = t; }
  // a snapshot every `n` prompt tokens (at chunk boundaries) in long prompts
  void set_snapshot_every(int n) { every_ = n; }

 private:
  void prefill(const std::vector<int>& p, std::vector<float>& lg, GenResult& r);
  int lookup(int cur, int d1, int* out, int n) const;
  bool is_stop(int t) const {
    for (int s : stop_) if (s == t) return true;
    return false;
  }
  Engine& e_;
  int chunk_, depth_;
  float pmin_;
  std::vector<int> stop_;
  int msgTok_ = -1, every_ = 8192;
  struct Snap {
    std::vector<int> toks;      // prompt prefix it holds (always a prefix of its lane's cached tokens)
    std::vector<float> logits;  // last-token logits (end-of-prompt snapshots: an exact repeat needs no forward)
    long stamp = 0;             // last use
    int lane = 0;
  };
  std::vector<long> laneStamp_;  // last use of each cache lane
  std::vector<Snap> snaps_;  // one per engine slot; empty toks = free
  long clock_ = 0;
  void save(const std::vector<int>& p, size_t n, const std::vector<float>* lg);
};

}  // namespace fq
