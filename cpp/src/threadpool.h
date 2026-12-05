#pragma once
// Low-latency fork/join pool. Decode issues ~500 parallel regions per token, so workers spin briefly on an
// atomic generation counter before falling back to a futex-style wait (std::atomic::wait).
#include <pthread.h>

#include <atomic>
#include <functional>
#include <thread>
#include <vector>

namespace fq {

class ThreadPool {
 public:
  explicit ThreadPool(int n) : n_(n < 1 ? 1 : n) {
    for (int i = 1; i < n_; i++) workers_.emplace_back([this, i] { loop(i); });
  }
  ~ThreadPool() {
    stop_.store(true);
    gen_.fetch_add(1);
    gen_.notify_all();
    for (auto& t : workers_) t.join();
  }
  int size() const { return n_; }

  // fn(begin, end) over [0, n) in chunks of `grain`.
  template <class F>
  void parallel_for(int64_t n, int64_t grain, F&& fn) {
    if (n <= 0) return;
    if (grain < 1) grain = 1;
    if (n <= grain || n_ == 1) {
      fn((int64_t)0, n);
      return;
    }
    std::function<void(int64_t, int64_t)> f = fn;
    job_ = &f;
    n_items_ = n;
    grain_ = grain;
    next_.store(0, std::memory_order_relaxed);
    pending_.store(n_ - 1, std::memory_order_relaxed);
    gen_.fetch_add(1, std::memory_order_release);
    gen_.notify_all();
    work();
    while (pending_.load(std::memory_order_acquire) != 0) {
#if defined(__aarch64__)
      __asm__ __volatile__("yield");
#endif
    }
    job_ = nullptr;
  }

 private:
  void work() {
    auto& f = *job_;
    while (true) {
      int64_t b = next_.fetch_add(grain_, std::memory_order_relaxed);
      if (b >= n_items_) break;
      int64_t e = b + grain_ < n_items_ ? b + grain_ : n_items_;
      f(b, e);
    }
  }
  void loop(int /*idx*/) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    uint64_t seen = gen_.load();
    while (true) {
      uint64_t g;
      int spins = 0;
      while ((g = gen_.load(std::memory_order_acquire)) == seen) {
        if (++spins < 20000) {
#if defined(__aarch64__)
          __asm__ __volatile__("yield");
#endif
        } else {
          gen_.wait(seen);
        }
      }
      seen = g;
      if (stop_.load()) return;
      work();
      pending_.fetch_sub(1, std::memory_order_release);
    }
  }

  int n_;
  std::vector<std::thread> workers_;
  std::atomic<uint64_t> gen_{0};
  std::atomic<int64_t> next_{0};
  std::atomic<int> pending_{0};
  std::atomic<bool> stop_{false};
  std::function<void(int64_t, int64_t)>* job_ = nullptr;
  int64_t n_items_ = 0, grain_ = 1;
};

}  // namespace fq
