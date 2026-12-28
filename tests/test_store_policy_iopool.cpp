// CPU guardrail tests for EvictionPolicy (LRU, LFU, Static) in src/store/policy.cpp
// and IoPool priority queueing, promotion, cancellation, and callbacks in src/store/io_pool.cpp.
#include "store/experts.hpp"
#include "store/io_pool.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

static int g_fails = 0;
#define CHECK(cond, ...)                                                                        \
  do {                                                                                          \
    if (!(cond)) {                                                                              \
      g_fails++;                                                                                \
      fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                      \
      fprintf(stderr, __VA_ARGS__);                                                             \
      fprintf(stderr, "\n");                                                                    \
    }                                                                                           \
  } while (0)

namespace {

static bool always_ok(const void*, int) { return true; }

struct PinMask {
  std::vector<uint8_t> pinned;
};
static bool not_pinned(const void* ctx, int slot) {
  const auto* pm = static_cast<const PinMask*>(ctx);
  return slot >= 0 && (size_t)slot < pm->pinned.size() && pm->pinned[slot] == 0;
}

void test_policy_lru_and_static() {
  CHECK(strcmp(ms::policy_name(ms::PolicyKind::LRU), "lru") == 0, "policy_name LRU");
  CHECK(strcmp(ms::policy_name(ms::PolicyKind::LFU), "lfu") == 0, "policy_name LFU");
  CHECK(strcmp(ms::policy_name(ms::PolicyKind::Static), "static") == 0, "policy_name Static");

  for (ms::PolicyKind kind : {ms::PolicyKind::LRU, ms::PolicyKind::Static}) {
    auto pol = ms::make_policy(kind, 0.5, 1024, 0);
    // 6 slots: slots 0,1,2,3 in class 0; slots 4,5 in class 1.
    pol->init({0, 0, 0, 0, 1, 1}, 2, 100);

    pol->on_insert(0, 10);
    pol->on_insert(1, 11);
    pol->on_insert(2, 12);
    // LRU order in class 0 (MRU -> LRU): 2, 1, 0
    CHECK(pol->victim(0, always_ok, nullptr) == 0, "%s initial LRU victim", ms::policy_name(kind));

    // Touch slot 0 -> order: 0, 2, 1
    pol->on_access(0, 10);
    CHECK(pol->victim(0, always_ok, nullptr) == 1, "%s after access(0)", ms::policy_name(kind));

    // Cold insert slot 3 -> placed at tail (first victim)
    pol->on_insert_cold(3, 13);
    CHECK(pol->victim(0, always_ok, nullptr) == 3, "%s cold insert is first victim", ms::policy_name(kind));

    // Pinned / non-evictable slots are skipped
    PinMask pm{{0, 1, 0, 1, 0, 0}};
    CHECK(pol->victim(0, not_pinned, &pm) == 2, "%s skips pinned slots 3 and 1 -> picks 2", ms::policy_name(kind));

    // Evicting slot 3 unlinks it -> next unpinned victim is 1
    pol->on_evict(3, 13);
    CHECK(pol->victim(0, always_ok, nullptr) == 1, "%s after evict(3)", ms::policy_name(kind));

    // Class 1 is completely isolated from class 0
    pol->on_insert(4, 20);
    pol->on_insert(5, 21);
    CHECK(pol->victim(1, always_ok, nullptr) == 4, "%s class 1 isolation", ms::policy_name(kind));

    // All slots pinned -> returns -1
    PinMask all_pin{{1, 1, 1, 1, 1, 1}};
    CHECK(pol->victim(0, not_pinned, &all_pin) == -1, "%s returns -1 when none evictable", ms::policy_name(kind));
  }
}

void test_policy_lfu() {
  // Exact LFU (sample = 0), aging period = 10, decay = 0.5
  auto pol = ms::make_policy(ms::PolicyKind::LFU, 0.5, 10, 0);
  // 4 slots in class 0, 40*4 = 160 keys (n_exp = 4 -> layer = key / 4)
  pol->init({0, 0, 0, 0}, 1, 160);

  pol->on_insert(0, 0);
  pol->on_insert(1, 1);
  pol->on_insert(2, 2);
  pol->on_access(0, 0);
  pol->on_access(0, 0);  // key 0 count = 2
  pol->on_access(1, 1);  // key 1 count = 1
  pol->on_access(2, 2);  // key 2 count = 1 (more recent than slot 1)

  // Least frequent with oldest tick tie-break -> slot 1
  CHECK(pol->victim(0, always_ok, nullptr) == 1, "LFU least frequent + oldest tie-break");

  // Cold insert slot 3 -> preferred over any accessed slot (score -1.0)
  pol->on_insert_cold(3, 3);
  CHECK(pol->victim(0, always_ok, nullptr) == 3, "LFU prefers cold unused prefetch slot");

  // Accessing cold slot 3 promotes it out of cold list
  pol->on_access(3, 3);
  pol->on_access(3, 3);
  pol->on_access(3, 3);  // key 3 count = 3
  CHECK(pol->victim(0, always_ok, nullptr) == 1, "LFU after promoting cold slot 3");

  // add_weight boosts slot 1 above slot 2
  pol->add_weight(1, 5.0);
  CHECK(pol->victim(0, always_ok, nullptr) == 2, "LFU after add_weight(1, 5.0)");

  // Layer weight: layer 1 (key 4) has weight 10.0 vs layer 0 (key 2) weight 1.0
  pol->on_evict(2, 2);
  pol->set_layer_weight(1, 10.0);
  pol->on_insert(2, 4);
  pol->on_access(2, 4);  // count[4] += 10.0
  CHECK(pol->victim(0, always_ok, nullptr) == 0, "LFU layer_weight protects layer 1 key");

  // Sampled LFU (sample = 4, > 2*sample = 8 slots -> 20 slots in class 0)
  auto sp = ms::make_policy(ms::PolicyKind::LFU, 0.5, 1000, 4);
  std::vector<int> cls(20, 0);
  sp->init(cls, 1, 20);
  for (int i = 0; i < 20; i++) {
    sp->on_insert(i, (uint32_t)i);
    sp->add_weight((uint32_t)i, (double)(i + 1));
  }
  int v = sp->victim(0, always_ok, nullptr);
  CHECK(v >= 0 && v < 20, "sampled LFU returns valid evictable slot (%d)", v);
}

void test_iopool_basic_and_callbacks() {
  std::string path = "/tmp/ms_test_iopool_" + std::to_string((long)getpid()) + ".bin";
  std::vector<uint8_t> data(65536);
  for (size_t i = 0; i < data.size(); i++) data[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);
  {
    FILE* f = fopen(path.c_str(), "wb");
    CHECK(f != nullptr, "create temp file");
    fwrite(data.data(), 1, data.size(), f);
    fclose(f);
  }
  int fd = open(path.c_str(), O_RDONLY);
  CHECK(fd >= 0, "open temp file");

  ms::IoPool pool(2, 32768);
  CHECK(pool.threads() == 2, "pool threads == 2");

  // 1) Empty chunks request fires on_gu_done and on_done immediately
  {
    auto r = std::make_shared<ms::IoRequest>();
    bool gu = false, dn = false;
    r->on_gu_done = [&] { gu = true; };
    r->on_done = [&](ms::IoRequest&) { dn = true; };
    pool.submit(r);
    CHECK(gu && dn, "empty request immediately invokes callbacks");
  }

  // 2) Multi-chunk request: 2 tag==0 (gate+up) chunks + 1 tag==1 (down) chunk (scratch dst==nullptr)
  {
    std::vector<char> dst0(4096, 0), dst1(4096, 0), scratch_copy(4096, 0);
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    std::atomic<int> gu_fired{0};
    std::atomic<int> chunk_calls{0};

    auto r = std::make_shared<ms::IoRequest>();
    r->chunks = {
        {fd, 1024, 4096, dst0.data(), 0},
        {fd, 8192, 4096, dst1.data(), 0},
        {fd, 16384, 4096, nullptr, 1},
    };
    r->on_chunk = [&](ms::IoRequest&, size_t idx, const char* buf, long long got) {
      chunk_calls.fetch_add(1);
      if (idx == 2 && got == 4096) memcpy(scratch_copy.data(), buf, 4096);
    };
    r->on_gu_done = [&] { gu_fired.fetch_add(1); };
    r->on_done = [&](ms::IoRequest&) {
      std::lock_guard<std::mutex> g(mu);
      done = true;
      cv.notify_one();
    };
    pool.submit(r);
    {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return done; });
    }
    CHECK(chunk_calls.load() == 3, "all 3 chunks read");
    CHECK(gu_fired.load() == 1, "on_gu_done fired once");
    CHECK(r->errors.load() == 0 && r->bytes.load() == 12288, "request bytes == 12288");
    CHECK(memcmp(dst0.data(), data.data() + 1024, 4096) == 0, "chunk 0 data exact");
    CHECK(memcmp(dst1.data(), data.data() + 8192, 4096) == 0, "chunk 1 data exact");
    CHECK(memcmp(scratch_copy.data(), data.data() + 16384, 4096) == 0, "scratch chunk 2 data exact");
    CHECK(pool.reads() >= 3 && pool.bytes() >= 12288, "pool stats updated");
  }

  close(fd);
  unlink(path.c_str());
}

void test_iopool_priority_promote_cancel() {
  std::string path = "/tmp/ms_test_iopool_prio_" + std::to_string((long)getpid()) + ".bin";
  std::vector<uint8_t> data(16384, 0x5A);
  {
    FILE* f = fopen(path.c_str(), "wb");
    fwrite(data.data(), 1, data.size(), f);
    fclose(f);
  }
  int fd = open(path.c_str(), O_RDONLY);
  CHECK(fd >= 0, "open prio temp file");

  // Single worker thread so queueing order is 100% deterministic while worker is paused inside blocker's on_chunk.
  ms::IoPool pool(1, 16384);

  std::mutex gate_mu;
  std::condition_variable gate_cv;
  bool blocker_entered = false;
  bool release_blocker = false;

  std::mutex order_mu;
  std::condition_variable order_cv;
  std::vector<std::string> exec_order;
  int completed = 0;

  auto record = [&](const char* name, bool read_happened) {
    std::lock_guard<std::mutex> g(order_mu);
    if (read_happened) exec_order.push_back(name);
    completed++;
    order_cv.notify_all();
  };

  // Blocker request occupies the single worker until we finish enqueuing + promoting + cancelling.
  char bbuf[64];
  auto blocker = std::make_shared<ms::IoRequest>();
  blocker->priority = 0;
  blocker->chunks = {{fd, 0, 64, bbuf, 0}};
  blocker->on_chunk = [&](ms::IoRequest&, size_t, const char*, long long) {
    std::unique_lock<std::mutex> lk(gate_mu);
    blocker_entered = true;
    gate_cv.notify_all();
    gate_cv.wait(lk, [&] { return release_blocker; });
  };
  blocker->on_done = [&](ms::IoRequest&) { record("blocker", true); };
  pool.submit(blocker);

  {
    std::unique_lock<std::mutex> lk(gate_mu);
    gate_cv.wait(lk, [&] { return blocker_entered; });
  }

  // Enqueue 3 prefetch requests (priority = 1) and 1 demand request (priority = 0) via batch submit.
  char p1buf[64], p2buf[64], p3buf[64], dbuf[64];
  std::atomic<int> p2_chunks_read{0};
  auto pf1 = std::make_shared<ms::IoRequest>();
  pf1->priority = 1;
  pf1->chunks = {{fd, 64, 64, p1buf, 0}};
  pf1->on_done = [&](ms::IoRequest&) { record("pf1_kept", true); };

  auto pf2_cancel = std::make_shared<ms::IoRequest>();
  pf2_cancel->priority = 1;
  pf2_cancel->chunks = {{fd, 128, 64, p2buf, 0}};
  pf2_cancel->on_chunk = [&](ms::IoRequest&, size_t, const char*, long long) { p2_chunks_read.fetch_add(1); };
  pf2_cancel->on_done = [&](ms::IoRequest& r) {
    CHECK(r.cancelled.load(), "cancelled request has cancelled==true");
    record("pf2_cancelled", false);
  };

  auto pf3_promote = std::make_shared<ms::IoRequest>();
  pf3_promote->priority = 1;
  pf3_promote->chunks = {{fd, 192, 64, p3buf, 0}};
  pf3_promote->on_done = [&](ms::IoRequest&) { record("pf3_promoted", true); };

  auto demand = std::make_shared<ms::IoRequest>();
  demand->priority = 0;
  demand->chunks = {{fd, 256, 64, dbuf, 0}};
  demand->on_done = [&](ms::IoRequest&) { record("demand", true); };

  std::vector<ms::IoRequestPtr> batch = {pf1, pf2_cancel, pf3_promote, demand};
  pool.submit(batch);
  CHECK(batch.empty(), "batch submit clears vector");
  CHECK(pool.queued_prefetch_requests() == 3, "3 prefetch requests queued (got %zu)", pool.queued_prefetch_requests());

  // Promote pf3_promote from q_[1] to q_[0]
  pool.promote(pf3_promote.get());
  CHECK(pf3_promote->priority == 0, "promoted request has priority 0");
  CHECK(pool.queued_prefetch_requests() == 2, "2 prefetch requests left after promote");

  // Cancel pf2_cancel while still queued in q_[1]
  pool.cancel(pf2_cancel.get());
  CHECK(pool.queued_prefetch_requests() == 1, "1 prefetch request left after cancel");
  CHECK(p2_chunks_read.load() == 0, "cancelled request never read any chunks");

  // Release the blocker and wait for all 5 requests to complete.
  {
    std::lock_guard<std::mutex> g(gate_mu);
    release_blocker = true;
  }
  gate_cv.notify_all();

  {
    std::unique_lock<std::mutex> lk(order_mu);
    order_cv.wait(lk, [&] { return completed == 5; });
  }

  // Expected execution order of non-cancelled requests:
  // 1) blocker, 2) demand (was already in q_[0]), 3) pf3_promoted (promoted to q_[0]), 4) pf1_kept (still in q_[1])
  CHECK(exec_order.size() == 4, "4 non-cancelled requests executed (got %zu)", exec_order.size());
  if (exec_order.size() == 4) {
    CHECK(exec_order[0] == "blocker", "order[0] == blocker (got %s)", exec_order[0].c_str());
    CHECK(exec_order[1] == "demand", "order[1] == demand (got %s)", exec_order[1].c_str());
    CHECK(exec_order[2] == "pf3_promoted", "order[2] == pf3_promoted (got %s)", exec_order[2].c_str());
    CHECK(exec_order[3] == "pf1_kept", "order[3] == pf1_kept (got %s)", exec_order[3].c_str());
  }
  CHECK(p2_chunks_read.load() == 0, "cancelled request still has 0 chunks read");

  close(fd);
  unlink(path.c_str());
}

}  // namespace

int main() {
  test_policy_lru_and_static();
  test_policy_lfu();
  test_iopool_basic_and_callbacks();
  test_iopool_priority_promote_cancel();
  printf("test_store_policy_iopool: %s\n", g_fails ? "FAILED" : "all checks OK");
  return g_fails ? 1 : 0;
}
