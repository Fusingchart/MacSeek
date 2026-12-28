// CPU-only IoPool unit tests: batch-scoped tag==0 priority, single-batch wait_gu() parity,
// promoted prefetch batch isolation, legacy global scan mode, and multi-threaded data integrity.
#include "store/io_pool.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(c, ...) do { \
  if (!(c)) { \
    fails++; \
    fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
    fprintf(stderr, __VA_ARGS__); \
    fprintf(stderr, "\n"); \
  } \
} while (0)

namespace {

struct TempFile {
  std::string path;
  int fd = -1;
  std::vector<char> data;

  explicit TempFile(size_t size) : data(size) {
    for (size_t i = 0; i < size; i++) data[i] = (char)((i * 131 + 17) & 0xff);
    char tmpl[] = "/tmp/macseek_test_io_pool_XXXXXX";
    fd = mkstemp(tmpl);
    if (fd < 0) { perror("mkstemp"); abort(); }
    path = tmpl;
    size_t written = 0;
    while (written < size) {
      ssize_t w = write(fd, data.data() + written, size - written);
      if (w <= 0) { perror("write"); abort(); }
      written += (size_t)w;
    }
  }

  ~TempFile() {
    if (fd >= 0) close(fd);
    if (!path.empty()) unlink(path.c_str());
  }
};

struct Gate {
  std::mutex mu;
  std::condition_variable cv;
  bool entered = false;
  bool released = false;

  ms::IoRequestPtr make_blocker(int fd) {
    auto r = std::make_shared<ms::IoRequest>();
    r->priority = 0;
    r->chunks.push_back({fd, 0, 64, nullptr, 0});
    r->on_chunk = [this](ms::IoRequest&, size_t, const char*, long long) {
      std::unique_lock<std::mutex> lk(mu);
      entered = true;
      cv.notify_all();
      cv.wait(lk, [this] { return released; });
    };
    return r;
  }

  void wait_entered() {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [this] { return entered; });
  }

  void release() {
    std::lock_guard<std::mutex> lk(mu);
    released = true;
    cv.notify_all();
  }
};

struct DispatchEvent {
  int group;
  int req;
  uint32_t tag;
};

struct CompletionLatch {
  std::mutex mu;
  std::condition_variable cv;
  int remaining;

  explicit CompletionLatch(int n) : remaining(n) {}

  void done() {
    std::lock_guard<std::mutex> lk(mu);
    if (--remaining == 0) cv.notify_all();
  }

  void wait() {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [this] { return remaining == 0; });
  }
};

ms::IoRequestPtr make_tagged_request(
    int fd, int group_id, int req_id, int n_gu, int n_down, int prio,
    std::vector<char>& dst, std::mutex& log_mu, std::vector<DispatchEvent>& log,
    std::atomic<int>& gu_done_count, CompletionLatch& latch) {
  constexpr uint32_t kChunk = 256;
  dst.assign((size_t)(n_gu + n_down) * kChunk, 0);
  auto r = std::make_shared<ms::IoRequest>();
  r->priority = prio;
  for (int i = 0; i < n_gu; i++) {
    uint64_t off = (uint64_t)((group_id * 16 + req_id * 4 + i) * kChunk);
    r->chunks.push_back({fd, off, kChunk, dst.data() + (size_t)i * kChunk, 0u});
  }
  for (int i = 0; i < n_down; i++) {
    uint64_t off = (uint64_t)((group_id * 16 + req_id * 4 + n_gu + i) * kChunk);
    r->chunks.push_back({fd, off, kChunk, dst.data() + (size_t)(n_gu + i) * kChunk, 1u});
  }
  r->on_chunk = [group_id, req_id, &log_mu, &log](ms::IoRequest& req, size_t ci, const char*, long long) {
    std::lock_guard<std::mutex> lk(log_mu);
    log.push_back({group_id, req_id, req.chunks[ci].tag});
  };
  r->on_gu_done = [&gu_done_count]() { gu_done_count.fetch_add(1, std::memory_order_relaxed); };
  r->on_done = [&latch](ms::IoRequest&) { latch.done(); };
  return r;
}

// Test 1: MACSEEK_IOPOOL_BATCH_SCOPE=1 finishes all Group 0 tag==1 chunks before popping Group 1 tag==0 chunks.
void test_batch_scoped_two_groups(const TempFile& tf) {
  setenv("MACSEEK_IOPOOL_BATCH_SCOPE", "1", 1);
  ms::IoPool pool(1);

  Gate gate;
  pool.submit(gate.make_blocker(tf.fd));
  gate.wait_entered();

  std::mutex log_mu;
  std::vector<DispatchEvent> log;
  std::atomic<int> gu_done{0};
  CompletionLatch latch(4);
  std::vector<char> bufs[4];

  std::vector<ms::IoRequestPtr> g0, g1;
  g0.push_back(make_tagged_request(tf.fd, 0, 0, 2, 2, 0, bufs[0], log_mu, log, gu_done, latch));
  g0.push_back(make_tagged_request(tf.fd, 0, 1, 2, 2, 0, bufs[1], log_mu, log, gu_done, latch));
  g1.push_back(make_tagged_request(tf.fd, 1, 0, 2, 2, 0, bufs[2], log_mu, log, gu_done, latch));
  g1.push_back(make_tagged_request(tf.fd, 1, 1, 2, 2, 0, bufs[3], log_mu, log, gu_done, latch));
  auto g0_r0 = g0[0], g0_r1 = g0[1], g1_r0 = g1[0], g1_r1 = g1[1];

  pool.submit(g0);
  pool.submit(g1);
  CHECK(g0_r0->batch_id != 0 && g0_r0->batch_id == g0_r1->batch_id,
        "Group 0 requests must share a non-zero batch_id (%llu vs %llu)",
        (unsigned long long)g0_r0->batch_id, (unsigned long long)g0_r1->batch_id);
  CHECK(g1_r0->batch_id != 0 && g1_r0->batch_id == g1_r1->batch_id,
        "Group 1 requests must share a non-zero batch_id (%llu vs %llu)",
        (unsigned long long)g1_r0->batch_id, (unsigned long long)g1_r1->batch_id);
  CHECK(g0_r0->batch_id != g1_r0->batch_id,
        "Group 0 and Group 1 must have distinct batch_ids (%llu)",
        (unsigned long long)g0_r0->batch_id);

  gate.release();
  latch.wait();

  CHECK(log.size() == 16, "expected 16 chunks, got %zu", log.size());
  CHECK(gu_done.load() == 4, "expected 4 on_gu_done callbacks, got %d", gu_done.load());

  int last_g0_tag0 = -1, first_g0_tag1 = 1000, last_g0_tag1 = -1;
  int first_g1_tag0 = 1000, last_g1_tag0 = -1, first_g1_tag1 = 1000;
  for (int i = 0; i < (int)log.size(); i++) {
    const auto& e = log[i];
    if (e.group == 0 && e.tag == 0) last_g0_tag0 = i;
    if (e.group == 0 && e.tag == 1) { if (first_g0_tag1 == 1000) first_g0_tag1 = i; last_g0_tag1 = i; }
    if (e.group == 1 && e.tag == 0) { if (first_g1_tag0 == 1000) first_g1_tag0 = i; last_g1_tag0 = i; }
    if (e.group == 1 && e.tag == 1) { if (first_g1_tag1 == 1000) first_g1_tag1 = i; }
  }
  CHECK(last_g0_tag0 < first_g0_tag1,
        "Group 0 tag==0 must finish before Group 0 tag==1 (last_g0_tag0=%d first_g0_tag1=%d)",
        last_g0_tag0, first_g0_tag1);
  CHECK(last_g0_tag1 < first_g1_tag0,
        "Group 0 tag==1 must finish before Group 1 tag==0 (last_g0_tag1=%d first_g1_tag0=%d)",
        last_g0_tag1, first_g1_tag0);
  CHECK(last_g1_tag0 < first_g1_tag1,
        "Group 1 tag==0 must finish before Group 1 tag==1 (last_g1_tag0=%d first_g1_tag1=%d)",
        last_g1_tag0, first_g1_tag1);
}

// Test 2: Single 6-request decode batch still completes all tag==0 chunks before any tag==1 chunk.
void test_single_decode_batch_gu_parity(const TempFile& tf) {
  setenv("MACSEEK_IOPOOL_BATCH_SCOPE", "1", 1);
  ms::IoPool pool(1);

  Gate gate;
  pool.submit(gate.make_blocker(tf.fd));
  gate.wait_entered();

  constexpr int kExperts = 6;
  std::mutex log_mu;
  std::vector<DispatchEvent> log;
  std::atomic<int> gu_done{0};
  CompletionLatch latch(kExperts);
  std::vector<char> bufs[kExperts];
  std::vector<ms::IoRequestPtr> batch;
  for (int i = 0; i < kExperts; i++) {
    batch.push_back(make_tagged_request(tf.fd, 0, i, 2, 2, 0, bufs[i], log_mu, log, gu_done, latch));
  }
  pool.submit(batch);

  gate.release();
  latch.wait();

  CHECK(log.size() == (size_t)(kExperts * 4), "expected %d chunks, got %zu", kExperts * 4, log.size());
  CHECK(gu_done.load() == kExperts, "expected %d on_gu_done callbacks, got %d", kExperts, gu_done.load());

  int last_tag0 = -1, first_tag1 = 1000;
  for (int i = 0; i < (int)log.size(); i++) {
    if (log[i].tag == 0) last_tag0 = i;
    else if (first_tag1 == 1000) first_tag1 = i;
  }
  CHECK(last_tag0 == kExperts * 2 - 1 && first_tag1 == kExperts * 2,
        "single 6-request batch must complete all tag==0 before any tag==1 (last_tag0=%d first_tag1=%d)",
        last_tag0, first_tag1);
}

// Test 3: Two promoted prefetch requests from one q_[1] batch receive distinct batch_id values.
void test_promoted_prefetch_distinct_batch_ids(const TempFile& tf) {
  setenv("MACSEEK_IOPOOL_BATCH_SCOPE", "1", 1);
  ms::IoPool pool(1);

  Gate gate;
  pool.submit(gate.make_blocker(tf.fd));
  gate.wait_entered();

  std::mutex log_mu;
  std::vector<DispatchEvent> log;
  std::atomic<int> gu_done{0};
  CompletionLatch latch(2);
  std::vector<char> bufs[2];

  std::vector<ms::IoRequestPtr> pf;
  pf.push_back(make_tagged_request(tf.fd, 0, 0, 2, 2, 1, bufs[0], log_mu, log, gu_done, latch));
  pf.push_back(make_tagged_request(tf.fd, 1, 0, 2, 2, 1, bufs[1], log_mu, log, gu_done, latch));
  auto r0 = pf[0], r1 = pf[1];

  pool.submit(pf);
  const uint64_t pf_bid0 = r0->batch_id;
  const uint64_t pf_bid1 = r1->batch_id;
  CHECK(pf_bid0 != 0 && pf_bid0 == pf_bid1,
        "prefetch batch should initially share batch_id (%llu vs %llu)",
        (unsigned long long)pf_bid0, (unsigned long long)pf_bid1);

  pool.promote(r0.get());
  pool.promote(r1.get());
  CHECK(r0->batch_id != pf_bid0 && r1->batch_id != pf_bid1,
        "promoted requests must receive fresh batch_ids (pf=%llu r0=%llu r1=%llu)",
        (unsigned long long)pf_bid0, (unsigned long long)r0->batch_id, (unsigned long long)r1->batch_id);
  CHECK(r0->batch_id != r1->batch_id,
        "promoted requests from one prefetch batch must receive distinct batch_ids (%llu vs %llu)",
        (unsigned long long)r0->batch_id, (unsigned long long)r1->batch_id);

  gate.release();
  latch.wait();

  CHECK(log.size() == 8, "expected 8 chunks, got %zu", log.size());
  int last_r0_tag1 = -1, first_r1_tag0 = 1000;
  for (int i = 0; i < (int)log.size(); i++) {
    if (log[i].group == 0 && log[i].tag == 1) last_r0_tag1 = i;
    if (log[i].group == 1 && log[i].tag == 0 && first_r1_tag0 == 1000) first_r1_tag0 = i;
  }
  CHECK(last_r0_tag1 < first_r1_tag0,
        "promoted r0 tag==1 must finish before promoted r1 tag==0 (last_r0_tag1=%d first_r1_tag0=%d)",
        last_r0_tag1, first_r1_tag0);
}

// Test 4: MACSEEK_IOPOOL_BATCH_SCOPE=0 (and unset) preserves legacy global tag==0 lookahead.
void test_legacy_global_scan(const TempFile& tf, bool unset_env) {
  if (unset_env) unsetenv("MACSEEK_IOPOOL_BATCH_SCOPE");
  else setenv("MACSEEK_IOPOOL_BATCH_SCOPE", "0", 1);
  ms::IoPool pool(1);

  Gate gate;
  pool.submit(gate.make_blocker(tf.fd));
  gate.wait_entered();

  std::mutex log_mu;
  std::vector<DispatchEvent> log;
  std::atomic<int> gu_done{0};
  CompletionLatch latch(4);
  std::vector<char> bufs[4];

  std::vector<ms::IoRequestPtr> g0, g1;
  g0.push_back(make_tagged_request(tf.fd, 0, 0, 2, 2, 0, bufs[0], log_mu, log, gu_done, latch));
  g0.push_back(make_tagged_request(tf.fd, 0, 1, 2, 2, 0, bufs[1], log_mu, log, gu_done, latch));
  g1.push_back(make_tagged_request(tf.fd, 1, 0, 2, 2, 0, bufs[2], log_mu, log, gu_done, latch));
  g1.push_back(make_tagged_request(tf.fd, 1, 1, 2, 2, 0, bufs[3], log_mu, log, gu_done, latch));

  pool.submit(g0);
  pool.submit(g1);

  gate.release();
  latch.wait();

  CHECK(log.size() == 16, "expected 16 chunks, got %zu", log.size());
  int last_g1_tag0 = -1, first_g0_tag1 = 1000;
  for (int i = 0; i < (int)log.size(); i++) {
    if (log[i].group == 1 && log[i].tag == 0) last_g1_tag0 = i;
    if (log[i].group == 0 && log[i].tag == 1 && first_g0_tag1 == 1000) first_g0_tag1 = i;
  }
  CHECK(last_g1_tag0 < first_g0_tag1,
        "legacy mode (%s) should dispatch Group 1 tag==0 before Group 0 tag==1 (last_g1_tag0=%d first_g0_tag1=%d)",
        unset_env ? "unset" : "0", last_g1_tag0, first_g0_tag1);
}

// Test 5: Multi-threaded concurrent batch reads preserve exact bytes and callbacks.
void test_multithreaded_integrity(const TempFile& tf) {
  setenv("MACSEEK_IOPOOL_BATCH_SCOPE", "1", 1);
  ms::IoPool pool(4);

  constexpr int kBatches = 4;
  constexpr int kReqsPerBatch = 4;
  constexpr int kTotal = kBatches * kReqsPerBatch;
  std::mutex log_mu;
  std::vector<DispatchEvent> log;
  std::atomic<int> gu_done{0};
  CompletionLatch latch(kTotal);
  std::vector<char> bufs[kTotal];
  std::vector<ms::IoRequestPtr> all_reqs;

  for (int b = 0; b < kBatches; b++) {
    std::vector<ms::IoRequestPtr> batch;
    for (int i = 0; i < kReqsPerBatch; i++) {
      int idx = b * kReqsPerBatch + i;
      auto r = make_tagged_request(tf.fd, b % 2, i, 2, 2, 0, bufs[idx], log_mu, log, gu_done, latch);
      all_reqs.push_back(r);
      batch.push_back(std::move(r));
    }
    pool.submit(batch);
  }
  latch.wait();

  CHECK(gu_done.load() == kTotal, "expected %d on_gu_done callbacks, got %d", kTotal, gu_done.load());
  for (int idx = 0; idx < kTotal; idx++) {
    const auto& r = all_reqs[idx];
    CHECK(r->errors.load() == 0, "request %d had %d errors", idx, r->errors.load());
    for (size_t ci = 0; ci < r->chunks.size(); ci++) {
      const auto& c = r->chunks[ci];
      CHECK(memcmp(c.dst, tf.data.data() + c.off, c.len) == 0,
            "byte mismatch in request %d chunk %zu", idx, ci);
    }
  }
}

}  // namespace

int main() {
  TempFile tf(64 * 1024);

  test_batch_scoped_two_groups(tf);
  test_single_decode_batch_gu_parity(tf);
  test_promoted_prefetch_distinct_batch_ids(tf);
  test_legacy_global_scan(tf, false);
  test_legacy_global_scan(tf, true);
  test_multithreaded_integrity(tf);

  if (fails) {
    fprintf(stderr, "test_io_pool: %d failure(s)\n", fails);
    return 1;
  }
  printf("test_io_pool: ALL OK\n");
  return 0;
}
