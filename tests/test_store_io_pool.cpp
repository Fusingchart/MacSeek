// Pure-CPU unit tests for ms::IoPool: single/batch submit (empty & non-empty), cancellation, promotion,
// queued_prefetch_requests, global tag==0 priority scheduling, on_chunk / scratch path, error accounting,
// and parallel multi-chunk single-request worker wake-up.
#include "store/io_pool.hpp"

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
#include <utility>
#include <vector>

using namespace ms;

namespace {

struct TempFile {
  int fd = -1;
  std::vector<char> data;

  explicit TempFile(size_t size) : data(size) {
    for (size_t i = 0; i < size; i++) data[i] = (char)((i * 131 + 17) & 0xff);
    char tmpl[] = "/tmp/macseek_io_pool_test_XXXXXX";
    fd = mkstemp(tmpl);
    if (fd < 0) {
      perror("mkstemp");
      abort();
    }
    unlink(tmpl);  // hermetic cleanup even on abort
    size_t written = 0;
    while (written < size) {
      ssize_t w = pwrite(fd, data.data() + written, size - written, (off_t)written);
      if (w <= 0) {
        perror("pwrite");
        abort();
      }
      written += (size_t)w;
    }
  }

  ~TempFile() {
    if (fd >= 0) close(fd);
  }
};

struct Latch {
  std::mutex mu;
  std::condition_variable cv;
  int count;

  explicit Latch(int n) : count(n) {}

  void count_down() {
    std::lock_guard<std::mutex> lk(mu);
    if (--count <= 0) cv.notify_all();
  }

  void wait() {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return count <= 0; });
  }

  bool wait_for_ms(int ms) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return count <= 0; });
  }
};

struct Gate {
  std::mutex mu;
  std::condition_variable cv;
  bool arrived = false;
  bool released = false;

  void arrive_and_wait() {
    std::unique_lock<std::mutex> lk(mu);
    arrived = true;
    cv.notify_all();
    cv.wait(lk, [&] { return released; });
  }

  void wait_arrived() {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return arrived; });
  }

  bool wait_released_for_ms(int ms) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return released; });
  }

  void release() {
    std::lock_guard<std::mutex> lk(mu);
    released = true;
    cv.notify_all();
  }
};

bool test_empty_and_batch_submit(const TempFile& tf) {
  bool ok = true;
  IoPool pool(4);

  // 1. Single empty submit
  {
    auto req = std::make_shared<IoRequest>();
    std::atomic<int> gu_calls{0}, done_calls{0};
    req->on_gu_done = [&] { gu_calls++; };
    req->on_done = [&](IoRequest&) { done_calls++; };
    pool.submit(req);
    ok &= gu_calls.load() == 1;
    ok &= done_calls.load() == 1;
    ok &= req->bytes.load() == 0;
    ok &= req->errors.load() == 0;
  }

  // 2. All-empty batch submit (including re-entrant submit inside on_done to prove mu_ is not held)
  {
    std::atomic<int> gu_calls{0}, done_calls{0}, reentrant_done{0};
    std::vector<IoRequestPtr> batch;
    for (int i = 0; i < 3; i++) {
      auto req = std::make_shared<IoRequest>();
      req->priority = i % 2;
      req->on_gu_done = [&] { gu_calls++; };
      req->on_done = [&, i](IoRequest&) {
        done_calls++;
        if (i == 0) {
          auto nested = std::make_shared<IoRequest>();
          nested->on_done = [&](IoRequest&) { reentrant_done++; };
          pool.submit(nested);
        }
      };
      batch.push_back(std::move(req));
    }
    pool.submit(batch);
    ok &= batch.empty();
    ok &= gu_calls.load() == 3;
    ok &= done_calls.load() == 3;
    ok &= reentrant_done.load() == 1;
    ok &= pool.reads() == 0;
    ok &= pool.queued_prefetch_requests() == 0;
  }

  // 3. Mixed empty and non-empty batch submit
  {
    Latch latch(4);
    std::atomic<int> empty_gu{0}, empty_done{0};
    std::atomic<int> r1_gu{0}, r1_done{0};
    std::atomic<int> r2_gu{0}, r2_done{0};
    std::vector<char> buf1(1024), buf2(2048);

    auto e1 = std::make_shared<IoRequest>();
    e1->priority = 0;
    e1->on_gu_done = [&] { empty_gu++; };
    e1->on_done = [&](IoRequest&) { empty_done++; latch.count_down(); };

    auto r1 = std::make_shared<IoRequest>();
    r1->priority = 0;
    r1->chunks.push_back({tf.fd, 128, 512, buf1.data(), 0});
    r1->chunks.push_back({tf.fd, 640, 512, buf1.data() + 512, 1});
    r1->on_gu_done = [&] { r1_gu++; };
    r1->on_done = [&](IoRequest&) { r1_done++; latch.count_down(); };

    auto e2 = std::make_shared<IoRequest>();
    e2->priority = 1;
    e2->on_gu_done = [&] { empty_gu++; };
    e2->on_done = [&](IoRequest&) { empty_done++; latch.count_down(); };

    auto r2 = std::make_shared<IoRequest>();
    r2->priority = 1;
    r2->chunks.push_back({tf.fd, 4096, 2048, buf2.data(), 0});
    r2->on_gu_done = [&] { r2_gu++; };
    r2->on_done = [&](IoRequest&) { r2_done++; latch.count_down(); };

    std::vector<IoRequestPtr> batch = {e1, r1, e2, r2};
    pool.submit(batch);
    ok &= batch.empty();
    latch.wait();

    ok &= empty_gu.load() == 2 && empty_done.load() == 2;
    ok &= r1_gu.load() == 1 && r1_done.load() == 1;
    ok &= r2_gu.load() == 1 && r2_done.load() == 1;
    ok &= r1->bytes.load() == 1024 && r1->errors.load() == 0;
    ok &= r2->bytes.load() == 2048 && r2->errors.load() == 0;
    ok &= memcmp(buf1.data(), tf.data.data() + 128, 1024) == 0;
    ok &= memcmp(buf2.data(), tf.data.data() + 4096, 2048) == 0;
    ok &= pool.reads() == 3;
    ok &= pool.bytes() == 3072;
  }

  printf("empty_and_batch_submit: %s\n", ok ? "ok" : "FAIL");
  return ok;
}

bool test_cancel_queued_and_inflight(const TempFile& tf) {
  bool ok = true;
  IoPool pool(1);

  // 1. Cancel a queued priority=1 request while a priority=0 demand request is running
  {
    Gate gate;
    Latch demand_latch(2);
    std::vector<char> b_buf(256), d_buf(256), pf_buf(512);
    std::atomic<int> pf_chunks{0}, pf_done{0};
    std::atomic<int> demand_done{0};

    auto blocker = std::make_shared<IoRequest>();
    blocker->priority = 0;
    blocker->chunks.push_back({tf.fd, 0, 256, b_buf.data(), 0});
    blocker->on_chunk = [&](IoRequest&, size_t, const char*, long long) { gate.arrive_and_wait(); };
    blocker->on_done = [&](IoRequest&) { demand_done++; demand_latch.count_down(); };
    pool.submit(blocker);
    gate.wait_arrived();

    auto pf = std::make_shared<IoRequest>();
    pf->priority = 1;
    pf->chunks.push_back({tf.fd, 512, 256, pf_buf.data(), 0});
    pf->chunks.push_back({tf.fd, 768, 256, pf_buf.data() + 256, 1});
    pf->on_chunk = [&](IoRequest&, size_t, const char*, long long) { pf_chunks++; };
    pf->on_done = [&](IoRequest&) { pf_done++; };
    pool.submit(pf);

    auto demand = std::make_shared<IoRequest>();
    demand->priority = 0;
    demand->chunks.push_back({tf.fd, 1024, 256, d_buf.data(), 0});
    demand->on_done = [&](IoRequest&) { demand_done++; demand_latch.count_down(); };
    pool.submit(demand);

    ok &= pool.queued_prefetch_requests() == 1;
    pool.cancel(pf.get());
    ok &= pool.queued_prefetch_requests() == 0;
    ok &= pf->cancelled.load();
    ok &= pf_done.load() == 1;
    ok &= pf_chunks.load() == 0;
    ok &= pf->bytes.load() == 0;

    gate.release();
    demand_latch.wait();
    ok &= demand_done.load() == 2;
    ok &= memcmp(b_buf.data(), tf.data.data(), 256) == 0;
    ok &= memcmp(d_buf.data(), tf.data.data() + 1024, 256) == 0;
    ok &= pf_done.load() == 1;
    ok &= pf_chunks.load() == 0;
  }

  // 2. Cancel a partially in-flight priority=1 request while a priority=0 demand request is also queued
  {
    Gate gate;
    Latch done_latch(2);
    std::vector<char> pf_buf(768), d_buf(256);
    std::atomic<int> pf_chunks{0}, pf_done{0};
    std::atomic<int> demand_done{0};

    auto pf = std::make_shared<IoRequest>();
    pf->priority = 1;
    pf->chunks.push_back({tf.fd, 0, 256, pf_buf.data(), 0});
    pf->chunks.push_back({tf.fd, 256, 256, pf_buf.data() + 256, 0});
    pf->chunks.push_back({tf.fd, 512, 256, pf_buf.data() + 512, 1});
    pf->on_chunk = [&](IoRequest&, size_t idx, const char*, long long) {
      pf_chunks++;
      if (idx == 0) gate.arrive_and_wait();
    };
    pf->on_done = [&](IoRequest&) { pf_done++; done_latch.count_down(); };
    pool.submit(pf);
    gate.wait_arrived();

    // Chunk 0 is in-flight; chunks 1 and 2 remain queued in q_[1].
    ok &= pool.queued_prefetch_requests() == 1;

    auto demand = std::make_shared<IoRequest>();
    demand->priority = 0;
    demand->chunks.push_back({tf.fd, 2048, 256, d_buf.data(), 0});
    demand->on_done = [&](IoRequest&) { demand_done++; done_latch.count_down(); };
    pool.submit(demand);

    pool.cancel(pf.get());
    ok &= pool.queued_prefetch_requests() == 0;
    // Chunk 0 has not finished yet, so on_done must not have fired yet.
    ok &= pf_done.load() == 0;

    gate.release();
    done_latch.wait();
    ok &= pf_done.load() == 1;
    ok &= pf_chunks.load() == 1;
    ok &= pf->bytes.load() == 256;
    ok &= memcmp(pf_buf.data(), tf.data.data(), 256) == 0;
    ok &= demand_done.load() == 1;
    ok &= demand->bytes.load() == 256;
    ok &= memcmp(d_buf.data(), tf.data.data() + 2048, 256) == 0;
  }

  printf("cancel_queued_and_inflight: %s\n", ok ? "ok" : "FAIL");
  return ok;
}

bool test_promote_and_queued_prefetch(const TempFile& tf) {
  bool ok = true;
  IoPool pool(1);
  Gate gate;
  Latch latch(3);
  std::vector<char> b_buf(128), buf1(128), buf2(128);

  std::mutex order_mu;
  std::vector<int> done_order;

  auto blocker = std::make_shared<IoRequest>();
  blocker->priority = 0;
  blocker->chunks.push_back({tf.fd, 0, 128, b_buf.data(), 0});
  blocker->on_chunk = [&](IoRequest&, size_t, const char*, long long) { gate.arrive_and_wait(); };
  blocker->on_done = [&](IoRequest&) { latch.count_down(); };
  pool.submit(blocker);
  gate.wait_arrived();

  auto pf1 = std::make_shared<IoRequest>();
  pf1->priority = 1;
  pf1->chunks.push_back({tf.fd, 128, 128, buf1.data(), 0});
  pf1->on_done = [&](IoRequest&) {
    { std::lock_guard<std::mutex> lk(order_mu); done_order.push_back(1); }
    latch.count_down();
  };

  auto pf2 = std::make_shared<IoRequest>();
  pf2->priority = 1;
  pf2->chunks.push_back({tf.fd, 256, 128, buf2.data(), 0});
  pf2->on_done = [&](IoRequest&) {
    { std::lock_guard<std::mutex> lk(order_mu); done_order.push_back(2); }
    latch.count_down();
  };

  std::vector<IoRequestPtr> batch = {pf1, pf2};
  pool.submit(batch);
  ok &= pool.queued_prefetch_requests() == 2;

  // Promote pf2 from q_[1] to q_[0]; calling promote again should be a no-op.
  pool.promote(pf2.get());
  ok &= pool.queued_prefetch_requests() == 1;
  ok &= pf2->priority == 0;
  pool.promote(pf2.get());
  ok &= pool.queued_prefetch_requests() == 1;

  gate.release();
  latch.wait();

  ok &= pool.queued_prefetch_requests() == 0;
  ok &= done_order.size() == 2 && done_order[0] == 2 && done_order[1] == 1;
  ok &= memcmp(buf1.data(), tf.data.data() + 128, 128) == 0;
  ok &= memcmp(buf2.data(), tf.data.data() + 256, 128) == 0;

  printf("promote_and_queued_prefetch: %s\n", ok ? "ok" : "FAIL");
  return ok;
}

bool test_global_tag0_priority(const TempFile& tf) {
  bool ok = true;
  IoPool pool(1);
  Gate gate;
  Latch latch(3);
  std::vector<char> b_buf(128), a_buf(384), c_buf(256);

  std::mutex log_mu;
  std::vector<std::string> events;
  auto record = [&](std::string ev) {
    std::lock_guard<std::mutex> lk(log_mu);
    events.push_back(std::move(ev));
  };

  auto blocker = std::make_shared<IoRequest>();
  blocker->priority = 0;
  blocker->chunks.push_back({tf.fd, 0, 128, b_buf.data(), 0});
  blocker->on_chunk = [&](IoRequest&, size_t, const char*, long long) { gate.arrive_and_wait(); };
  blocker->on_done = [&](IoRequest&) { latch.count_down(); };
  pool.submit(blocker);
  gate.wait_arrived();

  std::atomic<int> a_gu{0}, b_gu{0};

  auto reqA = std::make_shared<IoRequest>();
  reqA->priority = 0;
  reqA->chunks.push_back({tf.fd, 128, 128, a_buf.data(), 0});
  reqA->chunks.push_back({tf.fd, 256, 128, a_buf.data() + 128, 0});
  reqA->chunks.push_back({tf.fd, 384, 128, a_buf.data() + 256, 1});
  reqA->on_chunk = [&](IoRequest&, size_t i, const char*, long long) {
    record("A:" + std::to_string(i));
  };
  reqA->on_gu_done = [&] {
    a_gu++;
    record("A:gu_done");
  };
  reqA->on_done = [&](IoRequest&) { latch.count_down(); };

  auto reqB = std::make_shared<IoRequest>();
  reqB->priority = 0;
  reqB->chunks.push_back({tf.fd, 512, 128, c_buf.data(), 0});
  reqB->chunks.push_back({tf.fd, 640, 128, c_buf.data() + 128, 1});
  reqB->on_chunk = [&](IoRequest&, size_t i, const char*, long long) {
    record("B:" + std::to_string(i));
  };
  reqB->on_gu_done = [&] {
    b_gu++;
    record("B:gu_done");
  };
  reqB->on_done = [&](IoRequest&) { latch.count_down(); };

  std::vector<IoRequestPtr> batch = {reqA, reqB};
  pool.submit(batch);
  gate.release();
  latch.wait();

  const std::vector<std::string> expected = {
      "A:0", "A:1", "A:gu_done", "B:0", "B:gu_done", "A:2", "B:1",
  };
  ok &= a_gu.load() == 1 && b_gu.load() == 1;
  ok &= events == expected;
  ok &= memcmp(a_buf.data(), tf.data.data() + 128, 384) == 0;
  ok &= memcmp(c_buf.data(), tf.data.data() + 512, 256) == 0;

  printf("global_tag0_priority: %s\n", ok ? "ok" : "FAIL");
  return ok;
}

bool test_scratch_on_chunk_and_errors(const TempFile& tf) {
  bool ok = true;
  IoPool pool(2, 64 << 10);

  // 1. dst == nullptr scratch path + on_chunk inspection
  {
    Latch latch(1);
    std::vector<char> captured;
    long long got_bytes = -1;
    bool non_null_data = false;

    auto req = std::make_shared<IoRequest>();
    req->priority = 0;
    req->chunks.push_back({tf.fd, 1000, 1500, nullptr, 0});
    req->on_chunk = [&](IoRequest&, size_t i, const char* data, long long got) {
      if (i == 0) {
        non_null_data = (data != nullptr);
        got_bytes = got;
        if (data && got > 0) captured.assign(data, data + got);
      }
    };
    req->on_done = [&](IoRequest&) { latch.count_down(); };
    pool.submit(req);
    latch.wait();

    ok &= non_null_data;
    ok &= got_bytes == 1500;
    ok &= req->bytes.load() == 1500;
    ok &= req->errors.load() == 0;
    ok &= captured.size() == 1500 && memcmp(captured.data(), tf.data.data() + 1000, 1500) == 0;
  }

  // 2. Invalid and closed file descriptors -> errors accounting
  {
    char tmpl[] = "/tmp/macseek_io_pool_closed_XXXXXX";
    int closed_fd = mkstemp(tmpl);
    if (closed_fd < 0) {
      perror("mkstemp");
      return false;
    }
    unlink(tmpl);
    close(closed_fd);

    Latch latch(1);
    std::vector<char> buf(128);
    std::atomic<int> chunk_calls{0}, neg_got{0}, done_calls{0};

    auto req = std::make_shared<IoRequest>();
    req->priority = 0;
    req->chunks.push_back({-1, 0, 64, buf.data(), 0});
    req->chunks.push_back({closed_fd, 0, 64, nullptr, 1});
    req->on_chunk = [&](IoRequest&, size_t, const char*, long long got) {
      chunk_calls++;
      if (got < 0) neg_got++;
    };
    req->on_done = [&](IoRequest&) {
      done_calls++;
      latch.count_down();
    };
    pool.submit(req);
    latch.wait();

    ok &= chunk_calls.load() == 2;
    ok &= neg_got.load() == 2;
    ok &= done_calls.load() == 1;
    ok &= req->errors.load() == 2;
    ok &= req->bytes.load() == 0;
  }

  printf("scratch_on_chunk_and_errors: %s\n", ok ? "ok" : "FAIL");
  return ok;
}

bool test_multi_chunk_single_request_wakeup(const TempFile& tf) {
  bool ok = true;
  constexpr int kWorkers = 8;
  constexpr uint32_t kChunkLen = 256;
  IoPool pool(kWorkers);

  // 1. Deterministic warm-up barrier so every worker thread has entered run() before the test request.
  {
    std::vector<char> warm_buf((size_t)kWorkers * kChunkLen, 0);
    Latch warm_arrived(kWorkers);
    Gate warm_gate;
    Latch warm_done(1);

    auto warm = std::make_shared<IoRequest>();
    for (int i = 0; i < kWorkers; i++) {
      warm->chunks.push_back({tf.fd, (uint64_t)i * kChunkLen, kChunkLen, warm_buf.data() + (size_t)i * kChunkLen, 0});
    }
    warm->on_chunk = [&](IoRequest&, size_t, const char*, long long) {
      warm_arrived.count_down();
      warm_gate.wait_released_for_ms(5000);
    };
    warm->on_done = [&](IoRequest&) { warm_done.count_down(); };

    pool.submit(warm);
    ok &= warm_arrived.wait_for_ms(5000);
    warm_gate.release();
    ok &= warm_done.wait_for_ms(5000);
  }

  // 2. Single-request multi-chunk submit (n == kWorkers) wakes all workers concurrently.
  {
    std::vector<char> out((size_t)kWorkers * kChunkLen, 0);
    Latch arrived(kWorkers);
    Gate release_gate;
    Latch done_latch(1);
    std::atomic<int> in_flight{0}, max_concurrent{0}, gu_calls{0}, done_calls{0};
    std::atomic<bool> timed_out{false};

    auto req = std::make_shared<IoRequest>();
    for (int i = 0; i < kWorkers; i++) {
      uint32_t tag = (i < kWorkers / 2) ? 0u : 1u;
      req->chunks.push_back({tf.fd, (uint64_t)i * kChunkLen, kChunkLen, out.data() + (size_t)i * kChunkLen, tag});
    }
    req->on_chunk = [&](IoRequest&, size_t, const char*, long long) {
      int cur = in_flight.fetch_add(1) + 1;
      int prev = max_concurrent.load();
      while (cur > prev && !max_concurrent.compare_exchange_weak(prev, cur)) {}
      arrived.count_down();
      if (!release_gate.wait_released_for_ms(5000)) timed_out.store(true);
      in_flight.fetch_sub(1);
    };
    req->on_gu_done = [&] { gu_calls++; };
    req->on_done = [&](IoRequest&) {
      done_calls++;
      done_latch.count_down();
    };

    pool.submit(req);
    const bool all_arrived = arrived.wait_for_ms(5000);
    release_gate.release();
    const bool completed = done_latch.wait_for_ms(5000);

    ok &= all_arrived && completed && !timed_out.load();
    ok &= max_concurrent.load() == kWorkers;
    ok &= gu_calls.load() == 1 && done_calls.load() == 1;
    ok &= req->bytes.load() == (uint64_t)kWorkers * kChunkLen && req->errors.load() == 0;
    ok &= memcmp(out.data(), tf.data.data(), (size_t)kWorkers * kChunkLen) == 0;
  }

  // 3. Larger multi-chunk single request (n == 32) verifies on_chunk / on_gu_done / on_done ordering and data.
  {
    constexpr int kChunks = 32;
    constexpr int kGuChunks = kChunks / 2;
    std::vector<char> out((size_t)kChunks * kChunkLen, 0);
    std::vector<std::atomic<int>> seen(kChunks);
    for (int i = 0; i < kChunks; i++) seen[i].store(0);
    Latch done_latch(1);
    std::atomic<int> gu_chunks_done{0}, all_chunks_done{0}, gu_calls{0}, done_calls{0};
    std::atomic<bool> gu_saw_all{false}, done_saw_all{false};

    auto req = std::make_shared<IoRequest>();
    for (int i = 0; i < kChunks; i++) {
      uint32_t tag = (i < kGuChunks) ? 0u : 1u;
      req->chunks.push_back({tf.fd, (uint64_t)i * kChunkLen, kChunkLen, out.data() + (size_t)i * kChunkLen, tag});
    }
    req->on_chunk = [&](IoRequest& r, size_t idx, const char* data, long long got) {
      if (idx < (size_t)kChunks && got == kChunkLen && data == out.data() + idx * kChunkLen) {
        seen[idx].fetch_add(1);
      }
      if (r.chunks[idx].tag == 0) gu_chunks_done.fetch_add(1, std::memory_order_acq_rel);
      all_chunks_done.fetch_add(1, std::memory_order_acq_rel);
    };
    req->on_gu_done = [&] {
      gu_calls++;
      gu_saw_all.store(gu_chunks_done.load(std::memory_order_acquire) == kGuChunks);
    };
    req->on_done = [&](IoRequest&) {
      done_calls++;
      done_saw_all.store(all_chunks_done.load(std::memory_order_acquire) == kChunks);
      done_latch.count_down();
    };

    pool.submit(req);
    ok &= done_latch.wait_for_ms(5000);
    ok &= gu_calls.load() == 1 && gu_saw_all.load();
    ok &= done_calls.load() == 1 && done_saw_all.load();
    ok &= req->bytes.load() == (uint64_t)kChunks * kChunkLen && req->errors.load() == 0;
    for (int i = 0; i < kChunks; i++) ok &= seen[i].load() == 1;
    ok &= memcmp(out.data(), tf.data.data(), (size_t)kChunks * kChunkLen) == 0;
  }

  // 4. Single-chunk (n == 1) with tag == 1 must not invoke on_gu_done.
  {
    std::vector<char> out(kChunkLen, 0);
    Latch done_latch(1);
    std::atomic<int> gu_calls{0}, done_calls{0};
    auto req = std::make_shared<IoRequest>();
    req->chunks.push_back({tf.fd, 512, kChunkLen, out.data(), 1});
    req->on_gu_done = [&] { gu_calls++; };
    req->on_done = [&](IoRequest&) {
      done_calls++;
      done_latch.count_down();
    };
    pool.submit(req);
    ok &= done_latch.wait_for_ms(5000);
    ok &= gu_calls.load() == 0 && done_calls.load() == 1;
    ok &= memcmp(out.data(), tf.data.data() + 512, kChunkLen) == 0;
  }

  printf("multi_chunk_single_request_wakeup: %s\n", ok ? "ok" : "FAIL");
  return ok;
}

}  // namespace

int main() {
  TempFile tf(16384);
  bool ok = true;
  ok &= test_empty_and_batch_submit(tf);
  ok &= test_cancel_queued_and_inflight(tf);
  ok &= test_promote_and_queued_prefetch(tf);
  ok &= test_global_tag0_priority(tf);
  ok &= test_scratch_on_chunk_and_errors(tf);
  ok &= test_multi_chunk_single_request_wakeup(tf);
  printf(ok ? "test_store_io_pool: ALL OK\n" : "test_store_io_pool: FAILED\n");
  return ok ? 0 : 1;
}
