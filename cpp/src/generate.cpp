#include "generate.h"

#include <algorithm>

namespace fq {

static bool is_prefix(const std::vector<int>& a, const std::vector<int>& b, size_t n) {
  return n <= a.size() && n <= b.size() && std::equal(a.begin(), a.begin() + n, b.begin());
}

// snapshot of the engine state after p[0..n) (the engine has just fed exactly that) into a free or the least
// recently used slot
void Generator::save(const std::vector<int>& p, size_t n, const std::vector<float>* lg) {
  int slot = -1, lane = e_.lane();
  for (int i = 0; i < (int)snaps_.size(); i++) {
    if (snaps_[i].lane == lane && snaps_[i].toks.size() == n) return;  // same prefix of p: already there
    if (slot < 0 || snaps_[i].toks.empty() || (!snaps_[slot].toks.empty() && snaps_[i].stamp < snaps_[slot].stamp))
      slot = i;
  }
  if (slot < 0) return;
  Snap& s = snaps_[slot];
  if (!e_.save_snapshot(slot)) { s.toks.clear(); return; }
  s.toks.assign(p.begin(), p.begin() + n);
  if (lg) s.logits = *lg; else s.logits.clear();
  s.stamp = ++clock_;
  s.lane = lane;
}

void Generator::prefill(const std::vector<int>& p, std::vector<float>& lg, GenResult& r) {
  // Reuse the longest of: the live cache when the prompt extends it (e.g. the previous prompt plus the tokens
  // generated for it), or a snapshot holding a prefix of the prompt (end of an earlier prompt, start of its last
  // message, every `every_` tokens), in any cache lane. A kept snapshot is always a prefix of its lane's cached
  // tokens, so its attention cache entries are still in place. A prompt that shares (almost) nothing with any
  // lane goes to the least recently used lane, so that a short unrelated request (a chat UI's title / tag
  // generation) does not evict the conversation in the other.
  const int NL = std::max(1, e_.lanes());
  if (snaps_.size() != (size_t)e_.snapshot_slots()) snaps_.assign(e_.snapshot_slots(), Snap{});
  if (laneStamp_.size() != (size_t)NL) laneStamp_.assign(NL, 0);
  const int cur = e_.lane();
  size_t liveN = 0;  // reusable live prefix (the recurrent state always belongs to the current lane)
  {
    const std::vector<int>& live = e_.tokens();
    if (!live.empty() && live.size() < p.size() && is_prefix(live, p, live.size())) liveN = live.size();
  }
  std::vector<size_t> reuse(NL, 0);
  std::vector<int> bestSnap(NL, -1);
  reuse[cur] = liveN;
  for (int i = 0; i < (int)snaps_.size(); i++) {
    const Snap& s = snaps_[i];
    size_t n = s.toks.size();
    if (n == 0 || s.lane >= NL || n <= reuse[s.lane] || n > p.size() || (n == p.size() && s.logits.empty())) continue;
    if (!is_prefix(s.toks, p, n) || !is_prefix(s.toks, e_.lane_tokens(s.lane), n)) continue;
    reuse[s.lane] = n;
    bestSnap[s.lane] = i;
  }
  int lane = cur;
  for (int l = 0; l < NL; l++)
    if (reuse[l] > reuse[lane]) lane = l;
  const size_t kMinReuse = 64;
  if (reuse[lane] < kMinReuse && NL > 1) {  // nothing worth keeping: take the least recently used lane
    lane = 0;
    for (int l = 1; l < NL; l++)
      if (laneStamp_[l] < laneStamp_[lane]) lane = l;
    if (reuse[lane] == 0) bestSnap[lane] = -1;
  }
  laneStamp_[lane] = ++clock_;
  size_t start = 0;
  int best = bestSnap[lane];
  if (lane == cur && liveN > 0 && liveN >= reuse[lane]) {
    start = liveN;
    best = -1;
  } else if (best >= 0 && e_.restore_snapshot(best)) {
    start = snaps_[best].toks.size();
    snaps_[best].stamp = clock_;
  } else {
    if (best >= 0) snaps_[best].toks.clear();
    best = -1;
    e_.set_lane(lane);
    e_.reset();
  }
  // this lane's cache past p's common prefix is about to be overwritten: its snapshots that are not a prefix of p go
  for (Snap& s : snaps_)
    if (s.lane == lane && !s.toks.empty() && !is_prefix(s.toks, p, s.toks.size())) s.toks.clear();
  r.n_cached = (int)start;
  if (start == p.size()) {  // exact repeat of a snapshotted prompt
    lg = snaps_[best].logits;
    return;
  }
  // where the last message starts: the second-to-last message token (the last opens the assistant reply)
  size_t msg = 0;
  if (msgTok_ >= 0) {
    int seen = 0;
    for (size_t i = p.size(); i-- > 0;)
      if (p[i] == msgTok_ && ++seen == 2) { msg = i; break; }
  }
  size_t nextEvery = (start / every_ + 1) * (size_t)every_;
  for (size_t i = start; i < p.size();) {
    size_t end = std::min(i + chunk_, p.size());
    bool atMsg = msg > i && msg < end && msg >= start + 64;  // (close to the reused prefix: not worth a split)
    if (atMsg) end = msg;  // one extra chunk boundary so the snapshot lands exactly there
    int n = (int)(end - i);
    if (end < p.size())  // read the next chunk's n-gram table rows while this one runs
      e_.prefetch(p.data() + end, (int)std::min<size_t>(chunk_, p.size() - end), (int)std::min<size_t>(end, 2));
    e_.forward(p.data() + i, n, lg);
    i = end;
    if (i == p.size()) save(p, i, &lg);
    else if (atMsg || i >= nextEvery) save(p, i, nullptr);
    while (nextEvery <= i) nextEvery += every_;
  }
}

// Prompt-lookup drafts: find the most recent earlier occurrence of the n-gram ending in (cur, d1) (n = 4..2) in the
// cached tokens + cur + d1 and propose up to n following tokens. Returns the number proposed.
int Generator::lookup(int cur, int d1, int* out, int n) const {
  const std::vector<int>& h = e_.tokens();
  const int vocab = e_.cfg().vocab;
  size_t L = h.size() + 2;
  auto at = [&](size_t i) { return i < h.size() ? h[i] : i == h.size() ? cur : d1; };
  for (int g = 4; g >= 2; g--) {
    if (L < (size_t)g + 1) continue;
    // candidate end positions e (exclusive) of an earlier match, newest first; the match must leave >= 1 follower
    for (size_t e = L - 1; e >= (size_t)g; e--) {
      bool ok = true;
      for (int j = 1; j <= g && ok; j++) ok = at(e - j) == at(L - j);
      if (!ok) continue;
      int c = 0;
      // stop at image tokens (virtual ids >= vocab: never generated)
      while (c < n && e + c < L && at(e + c) < vocab) { out[c] = at(e + c); c++; }
      return c;
    }
  }
  return 0;
}

GenResult Generator::run(const std::vector<int>& prompt, Sampler& smp, int max_tokens, int depth,
                         const std::function<bool(int)>& on_token, float p_min) {
  if (p_min < 0) p_min = pmin_;
  GenResult r;
  r.n_prompt = (int)prompt.size();
  max_tokens = std::min(max_tokens, room(r.n_prompt));
  std::vector<float> lg;
  double t0 = now_s();
  prefill(prompt, lg, r);
  double t1 = now_s();
  r.t_prompt = t1 - t0;
  if (max_tokens <= 0) {
    r.finish = GenResult::Length;
    return r;
  }

  if (depth > 0 && e_.has_mtp()) {
    // MTP speculative decoding, depth k: chain k greedy drafts after `cur`, verify [cur, d1..dk] in one forward.
    // Draft i is accepted iff the main model's own sample at that position equals it (and all before it were
    // accepted), so the output distribution is unchanged. The first rejected position yields the corrected token;
    // with all accepted, the last logits give a bonus token.
    const int V = e_.cfg().vocab;
    const int k = std::max(1, std::min({depth, depth_, 6}));
    bool stop = false;
    auto emit = [&](int t) {
      if (is_stop(t)) { r.finish = GenResult::Stop; stop = true; return; }
      if (!on_token(t)) { r.finish = GenResult::Cancelled; stop = true; return; }
      if (++r.n_gen >= max_tokens) { r.finish = GenResult::Length; stop = true; }
    };
    int cur = smp.sample(lg);
    std::vector<int> pend{cur}, in(k + 1);
    std::vector<float> li;
    int drafts[6];
    while (true) {
      emit(cur);
      if (stop) break;
      // draft 1: MTP head. Drafts 2..k: prompt lookup — the continuation of the latest earlier occurrence of the
      // last tokens (..., cur, d1) in the context (agent loops repeat formats, names and copied values). The MTP
      // head is chained on its own output instead only when p_min > 0 (its 2nd/3rd drafts are weak).
      int m = 1;
      if (p_min > 0) {
        e_.mtp_draft(pend.data(), (int)pend.size(), drafts, k, p_min, &m);
      } else {
        drafts[0] = e_.mtp_draft(pend.data(), (int)pend.size());
        if (k > 1) m += lookup(cur, drafts[0], drafts + 1, k - 1);
      }
      r.lookup_drafts += m - 1;
      in[0] = cur;
      for (int i = 0; i < m; i++) in[i + 1] = drafts[i];
      e_.spec_forward(in.data(), m + 1, lg);
      int a = 0, next = -1;
      for (; a <= m; a++) {
        li.assign(lg.begin() + (size_t)a * V, lg.begin() + (size_t)(a + 1) * V);
        int s = smp.sample(li);
        if (a < m) r.draft_n++;
        if (a == m || s != drafts[a]) { next = s; break; }
        r.draft_accepted++;
      }
      r.steps++;
      // a drafts accepted; `next` follows them
      if (a < m) e_.spec_reject(1 + a);
      pend.assign(drafts, drafts + a);
      for (int i = 0; i < a && !stop; i++) emit(drafts[i]);
      if (stop) break;
      cur = next;
      pend.push_back(cur);
    }
  } else {
    while (true) {
      int next = smp.sample(lg);
      if (is_stop(next)) { r.finish = GenResult::Stop; break; }
      if (!on_token(next)) { r.finish = GenResult::Cancelled; break; }
      if (++r.n_gen >= max_tokens) { r.finish = GenResult::Length; break; }
      e_.forward(&next, 1, lg);
    }
  }
  r.t_gen = now_s() - t1;
  return r;
}

}  // namespace fq
