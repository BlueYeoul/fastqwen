#pragma once
// Small thread pool for blocking I/O-ish work (page faults on mmap'd files): many threads so that many reads are in
// flight at once (SSDs need queue depth). Two priorities: parallel_for (blocking, high) and background (fire and
// forget, low; a new background batch cancels the unstarted rest of the previous one).
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace fq {

class IoPool {
 public:
  explicit IoPool(int n) {
    for (int i = 0; i < n; i++) th_.emplace_back([this] { loop(); });
  }
  ~IoPool() {
    {
      std::lock_guard<std::mutex> g(m_);
      stop_ = true;
      for (auto& b : lo_) b->next = b->n;
    }
    cv_.notify_all();
    for (auto& t : th_) t.join();
  }
  IoPool(const IoPool&) = delete;
  IoPool& operator=(const IoPool&) = delete;

  // f(i) for i in [0, n), on the pool and the calling thread; returns when all are done
  void parallel_for(int n, std::function<void(int)> f) {
    if (n <= 0) return;
    auto b = std::make_shared<Batch>(std::move(f), n);
    {
      std::lock_guard<std::mutex> g(m_);
      hi_.push_back(b);
    }
    cv_.notify_all();
    while (true) {  // help
      int i;
      {
        std::lock_guard<std::mutex> g(m_);
        i = take(hi_, b);
      }
      if (i < 0) break;
      b->f(i);
      finish(*b);
    }
    std::unique_lock<std::mutex> lk(m_);
    done_.wait(lk, [&] { return b->done.load() == b->n; });
  }

  // f(i) for i in [0, n) on the pool when it has nothing more urgent; returns at once
  void background(int n, std::function<void(int)> f) {
    if (n <= 0) return;
    auto b = std::make_shared<Batch>(std::move(f), n);
    {
      std::lock_guard<std::mutex> g(m_);
      for (auto& o : lo_) o->next = o->n;  // stale prefetch
      lo_.clear();
      lo_.push_back(b);
    }
    cv_.notify_all();
  }

  int threads() const { return (int)th_.size(); }

 private:
  struct Batch {
    Batch(std::function<void(int)> f_, int n_) : f(std::move(f_)), n(n_) {}
    std::function<void(int)> f;
    int n, next = 0;              // next guarded by m_
    std::atomic<int> done{0};
  };

  // next index of b (or of the queue front when b is null); -1 when exhausted. Caller holds m_.
  static int take(std::deque<std::shared_ptr<Batch>>& q, const std::shared_ptr<Batch>& b) {
    if (b ? b->next >= b->n : q.empty()) return -1;
    Batch& x = b ? *b : *q.front();
    int i = x.next++;
    if (x.next >= x.n)
      for (auto it = q.begin(); it != q.end(); ++it)
        if (it->get() == &x) { q.erase(it); break; }
    return i;
  }
  void finish(Batch& b) {
    if (b.done.fetch_add(1) + 1 == b.n) {
      std::lock_guard<std::mutex> g(m_);
      done_.notify_all();
    }
  }
  void loop() {
    std::unique_lock<std::mutex> lk(m_);
    while (true) {
      cv_.wait(lk, [&] { return stop_ || !hi_.empty() || !lo_.empty(); });
      if (stop_) return;
      auto& q = !hi_.empty() ? hi_ : lo_;
      std::shared_ptr<Batch> b = q.front();
      int i = take(q, b);
      lk.unlock();
      if (i >= 0) {
        b->f(i);
        finish(*b);
      }
      lk.lock();
    }
  }

  std::mutex m_;
  std::condition_variable cv_, done_;
  std::deque<std::shared_ptr<Batch>> hi_, lo_;
  std::vector<std::thread> th_;
  bool stop_ = false;
};

}  // namespace fq
