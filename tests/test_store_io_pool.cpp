// IoPool unit and concurrency tests: empty (n=0), single-chunk (n=1, dst and scratch), multi-chunk (n=8, n=32),
// on_chunk / on_gu_done / on_done callbacks, promote, cancel, batch submit, and parallel multi-chunk worker wake-up.
#include "store/io_pool.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

static inline uint8_t pat(uint64_t x) { x ^= x >> 7; x *= 0x9E3779B97F4A7C15ULL; return (uint8_t)(x >> 56); }

struct DoneEvent {
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  void signal() {
    std::lock_guard<std::mutex> lk(mu);
    done = true;
    cv.notify_all();
  }
  bool wait_ms(int ms) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return done; });
  }
};

static bool check_pattern(const char* buf, uint64_t off, uint32_t len) {
  for (uint32_t i = 0; i < len; i++) {
    if ((uint8_t)buf[i] != pat(off + i)) return false;
  }
  return true;
}

int main() {
  const uint32_t CHUNK_LEN = 256;
  const uint32_t STRIDE = 512;
  const uint32_t N_SLOTS = 64;
  const char* tmp = getenv("TMPDIR");
  std::string path = std::string(tmp ? tmp : "/tmp") + "/ms_test_io_pool_" + std::to_string(getpid()) + ".bin";
  {
    std::vector<uint8_t> data((size_t)N_SLOTS * STRIDE);
    for (size_t i = 0; i < data.size(); i++) data[i] = pat(i);
    FILE* f = fopen(path.c_str(), "wb");
    CHECK(f != nullptr, "fopen %s", path.c_str());
    if (!f) return 1;
    size_t nw = fwrite(data.data(), 1, data.size(), f);
    fclose(f);
    CHECK(nw == data.size(), "fwrite %zu/%zu", nw, data.size());
  }
  int fd = open(path.c_str(), O_RDONLY);
  CHECK(fd >= 0, "open %s", path.c_str());
  if (fd < 0) { unlink(path.c_str()); return 1; }

  // 1. Empty request (n == 0): callbacks run synchronously, no reads issued.
  {
    ms::IoPool pool(4);
    int chunk_calls = 0, gu_calls = 0, done_calls = 0;
    auto req = std::make_shared<ms::IoRequest>();
    req->on_chunk = [&](ms::IoRequest&, size_t, const char*, long long) { chunk_calls++; };
    req->on_gu_done = [&] { gu_calls++; };
    req->on_done = [&](ms::IoRequest&) { done_calls++; };
    pool.submit(req);
    CHECK(chunk_calls == 0 && gu_calls == 1 && done_calls == 1, "n=0 callbacks: chunk=%d gu=%d done=%d", chunk_calls, gu_calls, done_calls);
    CHECK(req->bytes.load() == 0 && req->errors.load() == 0 && pool.reads() == 0, "n=0 counters");
  }

  // 2. Single-chunk request (n == 1): explicit dst and worker scratch (dst == nullptr).
  {
    ms::IoPool pool(4);
    // 2a. Explicit dst
    {
      std::vector<char> out(CHUNK_LEN, 0);
      DoneEvent ev;
      std::atomic<int> chunk_calls{0}, gu_calls{0}, done_calls{0};
      auto req = std::make_shared<ms::IoRequest>();
      req->chunks.push_back({fd, 3 * STRIDE, CHUNK_LEN, out.data(), 0});
      req->on_chunk = [&](ms::IoRequest&, size_t idx, const char* data, long long got) {
        chunk_calls++;
        CHECK(idx == 0 && data == out.data() && got == CHUNK_LEN, "n=1 dst on_chunk");
      };
      req->on_gu_done = [&] { gu_calls++; };
      req->on_done = [&](ms::IoRequest&) { done_calls++; ev.signal(); };
      pool.submit(req);
      CHECK(ev.wait_ms(5000), "n=1 dst timeout");
      CHECK(chunk_calls == 1 && gu_calls == 1 && done_calls == 1, "n=1 dst callbacks");
      CHECK(req->bytes.load() == CHUNK_LEN && req->errors.load() == 0, "n=1 dst counters");
      CHECK(check_pattern(out.data(), 3 * STRIDE, CHUNK_LEN), "n=1 dst data");
    }
    // 2b. Worker scratch buffer (dst == nullptr)
    {
      std::vector<char> copied(CHUNK_LEN, 0);
      DoneEvent ev;
      std::atomic<int> chunk_calls{0}, gu_calls{0}, done_calls{0};
      auto req = std::make_shared<ms::IoRequest>();
      req->chunks.push_back({fd, 7 * STRIDE, CHUNK_LEN, nullptr, 1});
      req->on_chunk = [&](ms::IoRequest&, size_t idx, const char* data, long long got) {
        chunk_calls++;
        CHECK(idx == 0 && data != nullptr && got == CHUNK_LEN, "n=1 scratch on_chunk");
        if (data && got == CHUNK_LEN) memcpy(copied.data(), data, CHUNK_LEN);
      };
      req->on_gu_done = [&] { gu_calls++; };
      req->on_done = [&](ms::IoRequest&) { done_calls++; ev.signal(); };
      pool.submit(req);
      CHECK(ev.wait_ms(5000), "n=1 scratch timeout");
      CHECK(chunk_calls == 1 && gu_calls == 0 && done_calls == 1, "n=1 scratch callbacks (tag=1 => no gu_done)");
      CHECK(check_pattern(copied.data(), 7 * STRIDE, CHUNK_LEN), "n=1 scratch data");
      CHECK(pool.reads() == 2 && pool.bytes() == 2 * CHUNK_LEN, "n=1 pool stats");
    }
  }

  // 3. Multi-chunk single requests (n == 8 and n == 32): data integrity, on_chunk, on_gu_done, on_done.
  for (int n : {8, 32}) {
    ms::IoPool pool(n);
    std::vector<char> out((size_t)n * CHUNK_LEN, 0);
    std::vector<std::atomic<int>> seen(n);
    for (int i = 0; i < n; i++) seen[i].store(0);

    const int n_gu = n / 2;
    std::atomic<int> gu_chunks_done{0}, all_chunks_done{0}, gu_calls{0}, done_calls{0};
    std::atomic<bool> gu_saw_all{false}, done_saw_all{false};
    DoneEvent ev;

    auto req = std::make_shared<ms::IoRequest>();
    req->chunks.reserve(n);
    for (int i = 0; i < n; i++) {
      uint32_t tag = (i < n_gu) ? 0u : 1u;
      req->chunks.push_back({fd, (uint64_t)i * STRIDE, CHUNK_LEN, out.data() + (size_t)i * CHUNK_LEN, tag});
    }
    req->on_chunk = [&](ms::IoRequest& r, size_t idx, const char* data, long long got) {
      CHECK(idx < (size_t)n && got == CHUNK_LEN && data == out.data() + idx * CHUNK_LEN, "n=%d on_chunk %zu", n, idx);
      seen[idx].fetch_add(1);
      if (r.chunks[idx].tag == 0) gu_chunks_done.fetch_add(1, std::memory_order_acq_rel);
      all_chunks_done.fetch_add(1, std::memory_order_acq_rel);
    };
    req->on_gu_done = [&] {
      gu_calls.fetch_add(1);
      gu_saw_all.store(gu_chunks_done.load(std::memory_order_acquire) == n_gu);
    };
    req->on_done = [&](ms::IoRequest&) {
      done_calls.fetch_add(1);
      done_saw_all.store(all_chunks_done.load(std::memory_order_acquire) == n);
      ev.signal();
    };

    pool.submit(req);
    CHECK(ev.wait_ms(5000), "n=%d timeout", n);
    CHECK(gu_calls.load() == 1 && gu_saw_all.load(), "n=%d on_gu_done calls=%d saw_all=%d", n, gu_calls.load(), (int)gu_saw_all.load());
    CHECK(done_calls.load() == 1 && done_saw_all.load(), "n=%d on_done calls=%d saw_all=%d", n, done_calls.load(), (int)done_saw_all.load());
    CHECK(req->bytes.load() == (uint64_t)n * CHUNK_LEN && req->errors.load() == 0, "n=%d counters", n);
    bool all_ok = true;
    for (int i = 0; i < n; i++) {
      all_ok &= (seen[i].load() == 1) && check_pattern(out.data() + (size_t)i * CHUNK_LEN, (uint64_t)i * STRIDE, CHUNK_LEN);
    }
    CHECK(all_ok, "n=%d chunk data/coverage", n);
  }

  // 4. Promote: moving a queued low-priority request to demand queue runs it ahead of earlier prefetch requests.
  {
    ms::IoPool pool(1);
    std::vector<char> b0(CHUNK_LEN), b1(CHUNK_LEN), b2(CHUNK_LEN);
    DoneEvent blocker_started, blocker_release, d1, d2;
    std::mutex order_mu;
    std::vector<int> order;

    auto r0 = std::make_shared<ms::IoRequest>();
    r0->chunks.push_back({fd, 0, CHUNK_LEN, b0.data(), 0});
    r0->on_chunk = [&](ms::IoRequest&, size_t, const char*, long long) {
      blocker_started.signal();
      blocker_release.wait_ms(5000);
    };

    auto r1 = std::make_shared<ms::IoRequest>();
    r1->priority = 1;
    r1->chunks.push_back({fd, STRIDE, CHUNK_LEN, b1.data(), 0});
    r1->on_done = [&](ms::IoRequest&) {
      { std::lock_guard<std::mutex> lk(order_mu); order.push_back(1); }
      d1.signal();
    };

    auto r2 = std::make_shared<ms::IoRequest>();
    r2->priority = 1;
    r2->chunks.push_back({fd, 2 * STRIDE, CHUNK_LEN, b2.data(), 0});
    r2->on_done = [&](ms::IoRequest&) {
      { std::lock_guard<std::mutex> lk(order_mu); order.push_back(2); }
      d2.signal();
    };

    pool.submit(r0);
    CHECK(blocker_started.wait_ms(5000), "promote: blocker did not start");
    pool.submit(r1);
    pool.submit(r2);
    CHECK(pool.queued_prefetch_requests() == 2, "promote: expected 2 queued prefetches, got %zu", pool.queued_prefetch_requests());
    pool.promote(r2.get());
    CHECK(pool.queued_prefetch_requests() == 1, "promote: expected 1 queued prefetch after promote, got %zu", pool.queued_prefetch_requests());
    blocker_release.signal();
    CHECK(d1.wait_ms(5000) && d2.wait_ms(5000), "promote: timeout waiting for requests");
    CHECK(order.size() == 2 && order[0] == 2 && order[1] == 1, "promote: expected order [2, 1], got [%d, %d]",
          order.size() > 0 ? order[0] : -1, order.size() > 1 ? order[1] : -1);
    CHECK(check_pattern(b1.data(), STRIDE, CHUNK_LEN) && check_pattern(b2.data(), 2 * STRIDE, CHUNK_LEN), "promote: data");
  }

  // 5. Cancel: cancelling a queued low-priority request skips unstarted chunks and invokes on_done.
  {
    ms::IoPool pool(1);
    std::vector<char> b0(CHUNK_LEN), bc(8 * CHUNK_LEN);
    DoneEvent blocker_started, blocker_release, blocker_done, cancel_done;
    std::atomic<int> cancel_chunks{0}, cancel_done_calls{0};

    auto r0 = std::make_shared<ms::IoRequest>();
    r0->chunks.push_back({fd, 0, CHUNK_LEN, b0.data(), 0});
    r0->on_chunk = [&](ms::IoRequest&, size_t, const char*, long long) {
      blocker_started.signal();
      blocker_release.wait_ms(5000);
    };
    r0->on_done = [&](ms::IoRequest&) { blocker_done.signal(); };

    auto rc = std::make_shared<ms::IoRequest>();
    rc->priority = 1;
    for (int i = 0; i < 8; i++) rc->chunks.push_back({fd, (uint64_t)i * STRIDE, CHUNK_LEN, bc.data() + (size_t)i * CHUNK_LEN, 0});
    rc->on_chunk = [&](ms::IoRequest&, size_t, const char*, long long) { cancel_chunks.fetch_add(1); };
    rc->on_done = [&](ms::IoRequest&) { cancel_done_calls.fetch_add(1); cancel_done.signal(); };

    pool.submit(r0);
    CHECK(blocker_started.wait_ms(5000), "cancel: blocker did not start");
    pool.submit(rc);
    CHECK(pool.queued_prefetch_requests() == 1, "cancel: expected 1 queued prefetch");
    pool.cancel(rc.get());
    CHECK(cancel_done.wait_ms(5000), "cancel: on_done did not fire");
    CHECK(rc->cancelled.load() && cancel_done_calls.load() == 1 && cancel_chunks.load() == 0,
          "cancel: cancelled=%d done=%d chunks=%d", (int)rc->cancelled.load(), cancel_done_calls.load(), cancel_chunks.load());
    CHECK(pool.queued_prefetch_requests() == 0, "cancel: queue not emptied");
    blocker_release.signal();
    CHECK(blocker_done.wait_ms(5000), "cancel: blocker did not finish");
  }

  // 6. Parallel wake-up / concurrent multi-chunk regression test:
  //    Block the first worker(s) inside on_chunk on a barrier until peer workers enter on_chunk concurrently.
  {
    const int kWorkers = 8;
    ms::IoPool pool(kWorkers);
    std::vector<char> out((size_t)kWorkers * CHUNK_LEN, 0);

    // Let all worker threads park in cv_.wait before submitting.
    std::this_thread::sleep_for(std::chrono::milliseconds(10));

    std::mutex bar_mu;
    std::condition_variable bar_cv;
    int arrived = 0;
    std::atomic<int> max_concurrent{0};
    std::atomic<int> in_flight{0};
    std::atomic<bool> timed_out{false};
    DoneEvent ev;

    auto req = std::make_shared<ms::IoRequest>();
    for (int i = 0; i < kWorkers; i++) {
      req->chunks.push_back({fd, (uint64_t)i * STRIDE, CHUNK_LEN, out.data() + (size_t)i * CHUNK_LEN, 0});
    }
    req->on_chunk = [&](ms::IoRequest&, size_t, const char*, long long) {
      int cur = in_flight.fetch_add(1) + 1;
      int prev = max_concurrent.load();
      while (cur > prev && !max_concurrent.compare_exchange_weak(prev, cur)) {}

      std::unique_lock<std::mutex> lk(bar_mu);
      arrived++;
      if (arrived >= kWorkers) {
        bar_cv.notify_all();
      } else {
        if (!bar_cv.wait_for(lk, std::chrono::seconds(5), [&] { return arrived >= kWorkers; })) {
          timed_out.store(true);
        }
      }
      in_flight.fetch_sub(1);
    };
    req->on_done = [&](ms::IoRequest&) { ev.signal(); };

    pool.submit(req);
    CHECK(ev.wait_ms(6000), "parallel wakeup: on_done timeout");
    CHECK(!timed_out.load() && arrived == kWorkers && max_concurrent.load() == kWorkers,
          "parallel wakeup: timed_out=%d arrived=%d max_concurrent=%d (expected %d)",
          (int)timed_out.load(), arrived, max_concurrent.load(), kWorkers);
    bool data_ok = true;
    for (int i = 0; i < kWorkers; i++) {
      data_ok &= check_pattern(out.data() + (size_t)i * CHUNK_LEN, (uint64_t)i * STRIDE, CHUNK_LEN);
    }
    CHECK(data_ok, "parallel wakeup: chunk data");
  }

  // 7. Batch submit sanity check.
  {
    ms::IoPool pool(4);
    std::vector<char> b0(CHUNK_LEN), b1(CHUNK_LEN);
    DoneEvent d0, d1;
    auto r0 = std::make_shared<ms::IoRequest>();
    r0->chunks.push_back({fd, 10 * STRIDE, CHUNK_LEN, b0.data(), 0});
    r0->on_done = [&](ms::IoRequest&) { d0.signal(); };
    auto r1 = std::make_shared<ms::IoRequest>();
    r1->chunks.push_back({fd, 11 * STRIDE, CHUNK_LEN, b1.data(), 0});
    r1->on_done = [&](ms::IoRequest&) { d1.signal(); };
    std::vector<ms::IoRequestPtr> batch = {r0, r1};
    pool.submit(batch);
    CHECK(batch.empty(), "batch submit must clear input vector");
    CHECK(d0.wait_ms(5000) && d1.wait_ms(5000), "batch submit timeout");
    CHECK(check_pattern(b0.data(), 10 * STRIDE, CHUNK_LEN) && check_pattern(b1.data(), 11 * STRIDE, CHUNK_LEN), "batch submit data");
  }

  close(fd);
  unlink(path.c_str());
  printf("test_store_io_pool: %s\n", fails ? "FAILED" : "OK");
  return fails ? 1 : 0;
}
