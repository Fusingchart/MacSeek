// Unit tests for EvictionPolicy implementations in src/store/policy.cpp (LFU cold FIFO drain,
// busy/leased cold skipping, cold promotion, walk-bound fallback, multi-class isolation).
#include "store/experts.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace ms;

static int fails = 0;
#define CHECK(c, ...)                                                                        \
  do {                                                                                       \
    if (!(c)) {                                                                              \
      fails++;                                                                               \
      fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                   \
      fprintf(stderr, __VA_ARGS__);                                                          \
      fprintf(stderr, "\n");                                                                 \
    }                                                                                        \
  } while (0)

namespace {

struct PolicyCtx {
  const std::vector<uint8_t>* evictable;
  uint64_t ok_calls = 0;
};

bool check_evictable(const void* p, int s) {
  auto* ctx = static_cast<PolicyCtx*>(const_cast<void*>(p));
  ctx->ok_calls++;
  return (*ctx->evictable)[s] != 0;
}

// T1: 2,000-slot LFU class with default lfu_sample=64 always evicts the oldest evictable cold slot first.
void test_lfu_drains_cold_fifo_in_2000_slot_class() {
  const int N = 2000;
  const int N_COLD = 20;
  const int N_WARM = N - N_COLD;
  std::vector<int> cls(N, 0);
  auto pol = make_policy(PolicyKind::LFU, 0.5, 262144, 64);
  pol->init(cls, 1, N * 2);

  std::vector<uint8_t> evictable(N, 1);
  for (int s = 0; s < N_WARM; s++) {
    pol->on_insert(s, (uint32_t)s);
    pol->on_access(s, (uint32_t)s);
  }
  for (int i = 0; i < N_COLD; i++) {
    int s = N_WARM + i;
    pol->on_insert_cold(s, (uint32_t)s);
  }

  // Draining all 20 cold slots must select them in exact FIFO order with 1 ok() check each and 0 warm evictions.
  for (int i = 0; i < N_COLD; i++) {
    PolicyCtx ctx{&evictable, 0};
    int expected = N_WARM + i;
    int v = pol->victim(0, check_evictable, &ctx);
    CHECK(v == expected, "expected oldest cold slot %d, got %d", expected, v);
    CHECK(ctx.ok_calls == 1, "expected 1 ok() check for ready cold head, got %llu", (unsigned long long)ctx.ok_calls);
    pol->on_evict(v, (uint32_t)v);
  }

  // Once the cold FIFO is empty, victim() falls back to sampled LFU over warm slots.
  PolicyCtx ctx{&evictable, 0};
  int v = pol->victim(0, check_evictable, &ctx);
  CHECK(v >= 0 && v < N_WARM, "expected warm victim after cold FIFO drained, got %d", v);
  CHECK(ctx.ok_calls >= 64, "expected sampled LFU fallback (>=64 ok calls), got %llu", (unsigned long long)ctx.ok_calls);
}

// T2: Non-evictable (loading or leased) head cold slot is skipped; if all cold slots are busy, falls back to LFU.
void test_lfu_skips_busy_cold_head_and_falls_back() {
  const int N = 2000;
  std::vector<int> cls(N, 0);
  auto pol = make_policy(PolicyKind::LFU, 0.5, 262144, 64);
  pol->init(cls, 1, N * 2);

  std::vector<uint8_t> evictable(N, 1);
  for (int s = 0; s < N - 3; s++) {
    pol->on_insert(s, (uint32_t)s);
    pol->on_access(s, (uint32_t)s);
    // Make slot 0 the hottest warm slot and others have weight 2; slot 1 stays at weight 1.
    if (s != 1) pol->on_access(s, (uint32_t)s);
  }

  const int c0 = N - 3, c1 = N - 2, c2 = N - 1;
  pol->on_insert_cold(c0, (uint32_t)c0);
  pol->on_insert_cold(c1, (uint32_t)c1);
  pol->on_insert_cold(c2, (uint32_t)c2);

  // Mark head cold slot c0 as loading/leased (non-evictable): must skip c0 and return c1 in 2 checks.
  evictable[c0] = 0;
  {
    PolicyCtx ctx{&evictable, 0};
    int v = pol->victim(0, check_evictable, &ctx);
    CHECK(v == c1, "expected next ready cold slot %d, got %d", c1, v);
    CHECK(ctx.ok_calls == 2, "expected 2 ok() checks skipping busy head, got %llu", (unsigned long long)ctx.ok_calls);
  }

  // Mark all cold slots non-evictable: must fall back to sampled LFU over warm slots.
  evictable[c1] = 0;
  evictable[c2] = 0;
  {
    PolicyCtx ctx{&evictable, 0};
    int v = pol->victim(0, check_evictable, &ctx);
    CHECK(v >= 0 && v < c0, "expected warm fallback when all cold slots busy, got %d", v);
  }

  // When c0 finishes loading / lease is released, it becomes evictable first again.
  evictable[c0] = 1;
  {
    PolicyCtx ctx{&evictable, 0};
    int v = pol->victim(0, check_evictable, &ctx);
    CHECK(v == c0, "expected released cold head %d, got %d", c0, v);
    CHECK(ctx.ok_calls == 1, "expected 1 ok() check once head is ready, got %llu", (unsigned long long)ctx.ok_calls);
  }
}

// T3: Promoting a cold slot via on_access (accepted draft / demand hit) or on_insert unlinks it from the cold FIFO.
void test_lfu_cold_promotion_unlinks_from_fifo() {
  const int N = 256;
  std::vector<int> cls(N, 0);
  auto pol = make_policy(PolicyKind::LFU, 0.5, 262144, 64);
  pol->init(cls, 1, N * 2);

  std::vector<uint8_t> evictable(N, 1);
  for (int s = 0; s < N - 3; s++) {
    pol->on_insert(s, (uint32_t)s);
    pol->on_access(s, (uint32_t)s);
  }

  // Mirror ExpertCache::ensure() for speculative drafts: load_locked calls on_insert, then ensure calls on_insert_cold.
  const int c0 = N - 3, c1 = N - 2, c2 = N - 1;
  for (int s : {c0, c1, c2}) {
    pol->on_insert(s, (uint32_t)s);
    pol->on_insert_cold(s, (uint32_t)s);
  }

  // Promote c0 via on_access (accepted draft) and c1 via on_insert: only c2 remains cold.
  pol->on_access(c0, (uint32_t)c0);
  pol->on_insert(c1, (uint32_t)c1);

  PolicyCtx ctx{&evictable, 0};
  int v = pol->victim(0, check_evictable, &ctx);
  CHECK(v == c2, "expected remaining cold slot %d, got %d", c2, v);
  CHECK(ctx.ok_calls == 1, "expected 1 ok() check, got %llu", (unsigned long long)ctx.ok_calls);
}

// T4: Deterministic cold-walk cap prevents a long chain of busy cold slots from stalling victim().
void test_lfu_cold_walk_bound_and_fallback() {
  const int N = 200;
  const int SAMPLE = 4;  // cold_cap = 8 * 4 = 32
  std::vector<int> cls(N, 0);
  auto pol = make_policy(PolicyKind::LFU, 0.5, 262144, SAMPLE);
  pol->init(cls, 1, N * 2);

  std::vector<uint8_t> evictable(N, 1);
  // Warm slots: [0, 100)
  for (int s = 0; s < 100; s++) {
    pol->on_insert(s, (uint32_t)s);
    pol->on_access(s, (uint32_t)s);
  }
  // 50 busy cold slots followed by 1 ready cold slot beyond 8 * SAMPLE = 32.
  for (int s = 100; s < 150; s++) {
    pol->on_insert_cold(s, (uint32_t)s);
    evictable[s] = 0;
  }
  pol->on_insert_cold(150, 150u);
  evictable[150] = 1;

  PolicyCtx ctx{&evictable, 0};
  int v = pol->victim(0, check_evictable, &ctx);
  CHECK(v >= 0 && evictable[v], "expected an evictable victim, got %d", v);
  // Cold walk is bounded at 8*SAMPLE (32) + sampled LFU at most 8*SAMPLE (32) = <= 64 checks.
  CHECK(ctx.ok_calls <= (uint64_t)(16 * SAMPLE), "walk exceeded deterministic bound: %llu ok() calls",
        (unsigned long long)ctx.ok_calls);
}

// T5: Exact scan mode (sample=0), multi-class isolation, and -1 when no slot is evictable.
void test_lfu_exact_mode_multiclass_and_none_evictable() {
  const int N = 60;
  std::vector<int> cls(N);
  for (int s = 0; s < N; s++) cls[s] = (s < 30) ? 0 : 1;

  auto pol = make_policy(PolicyKind::LFU, 0.5, 262144, 0);
  pol->init(cls, 2, N * 2);

  std::vector<uint8_t> evictable(N, 1);
  for (int s = 0; s < N; s++) {
    pol->on_insert(s, (uint32_t)s);
    pol->on_access(s, (uint32_t)s);
  }
  // Insert cold slot in class 1 only; class 0 must not see it.
  pol->on_insert_cold(45, 45u);
  {
    PolicyCtx ctx{&evictable, 0};
    int v0 = pol->victim(0, check_evictable, &ctx);
    CHECK(v0 >= 0 && v0 < 30, "class 0 victim out of range: %d", v0);
  }
  {
    PolicyCtx ctx{&evictable, 0};
    int v1 = pol->victim(1, check_evictable, &ctx);
    CHECK(v1 == 45, "class 1 expected cold slot 45, got %d", v1);
    CHECK(ctx.ok_calls == 1, "expected 1 ok() check in exact mode for cold head, got %llu",
          (unsigned long long)ctx.ok_calls);
  }

  // Mark all slots in class 1 non-evictable: must return -1.
  for (int s = 30; s < 60; s++) evictable[s] = 0;
  {
    PolicyCtx ctx{&evictable, 0};
    int v1 = pol->victim(1, check_evictable, &ctx);
    CHECK(v1 == -1, "expected -1 when all slots non-evictable, got %d", v1);
  }
}

}  // namespace

int main() {
  test_lfu_drains_cold_fifo_in_2000_slot_class();
  test_lfu_skips_busy_cold_head_and_falls_back();
  test_lfu_cold_promotion_unlinks_from_fifo();
  test_lfu_cold_walk_bound_and_fallback();
  test_lfu_exact_mode_multiclass_and_none_evictable();
  printf("test_store_policy: %s\n", fails ? "FAILED" : "OK");
  return fails ? 1 : 0;
}
