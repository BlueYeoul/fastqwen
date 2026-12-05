#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

namespace fq {

// temperature / top-k / top-p / presence-penalty sampling; temp <= 0 is greedy
struct Sampler {
  float temp = 1.0f, top_p = 0.95f, presence = 0.f;
  int top_k = 20;
  std::mt19937_64 rng{1234};
  std::vector<char> seen;
  int sample(std::vector<float>& lg) {
    int V = (int)lg.size();
    if ((int)seen.size() < V) seen.assign(V, 0);
    if (presence != 0.f)
      for (int i = 0; i < V; i++)
        if (seen[i]) lg[i] -= presence;
    int best;
    if (temp <= 0.f) {
      best = (int)(std::max_element(lg.begin(), lg.end()) - lg.begin());
    } else {
      int K = top_k > 0 ? std::min(top_k, V) : V;
      std::vector<int> idx(V);
      std::iota(idx.begin(), idx.end(), 0);
      std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
      std::vector<double> p(K);
      double mx = lg[idx[0]], sum = 0;
      for (int i = 0; i < K; i++) { p[i] = std::exp((lg[idx[i]] - mx) / temp); sum += p[i]; }
      double cum = 0;
      int cut = K;
      for (int i = 0; i < K; i++) {
        cum += p[i] / sum;
        if (cum >= top_p) { cut = i + 1; break; }
      }
      double s2 = 0;
      for (int i = 0; i < cut; i++) s2 += p[i];
      double r = std::uniform_real_distribution<double>(0, s2)(rng);
      best = idx[cut - 1];
      for (int i = 0; i < cut; i++) {
        r -= p[i];
        if (r <= 0) { best = idx[i]; break; }
      }
    }
    seen[best] = 1;
    return best;
  }
};

}  // namespace fq
