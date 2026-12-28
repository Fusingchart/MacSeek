// CPU guardrail tests for memguard arena sizing across 64, 96, 128, and 192 GiB profiles
// and 0.00 MB swap-growth invariants.
#include "store/memguard.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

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

static constexpr uint64_t GiB(double x) { return (uint64_t)(x * 1073741824.0); }
static constexpr uint64_t MiB(uint64_t x) { return x << 20; }

static ms::MemStatus make_profile(uint64_t total_gib, uint64_t avail_gib, uint64_t self_footprint_gib,
                                  uint64_t swap_used = 0) {
  ms::MemStatus m;
  m.total = total_gib << 30;
  m.available = avail_gib << 30;
  m.free = (avail_gib / 2) << 30;
  m.inactive = m.available - m.free;
  m.self_rss = self_footprint_gib << 30;
  m.self_footprint = self_footprint_gib << 30;
  m.swap_total = 16ull << 30;
  m.swap_used = swap_used;
  return m;
}

static void test_memory_profiles() {
  // Production defaults from src/model/ds41.mm:
  // planned = 2.0 GiB, headroom = 3.0 GiB, default cap = 45.5 GiB, default GPU budget = 60.0 GiB.
  const uint64_t planned = GiB(2.0);
  const uint64_t headroom = GiB(3.0);
  const uint64_t default_cap = GiB(45.5);
  const uint64_t gpu_budget_64 = GiB(60.0);

  // 1) 64 GiB Mac (e.g. M5 Pro 64 GiB): 52 GiB available, 12 GiB resident weights footprint.
  //    Available allows 52 - 3 - 2 = 47 GiB, clamped by default_cap (45.5 GiB) and GPU budget (60 - 12 - 2 = 46 GiB) -> 45.5 GiB.
  {
    auto m64 = make_profile(64, 52, 12);
    uint64_t arena = ms::recommend_arena_bytes_for(m64, planned, headroom, default_cap, gpu_budget_64);
    CHECK(arena == default_cap, "64 GiB normal: got %.2f GiB, expected 45.50 GiB", arena / 1073741824.0);

    // Under tighter OS pressure (46 GiB available): 46 - 3 - 2 = 41 GiB (< 45.5 GiB cap).
    auto m64_tight = make_profile(64, 46, 12);
    uint64_t arena_tight = ms::recommend_arena_bytes_for(m64_tight, planned, headroom, default_cap, gpu_budget_64);
    CHECK(arena_tight == GiB(41.0), "64 GiB tight: got %.2f GiB, expected 41.00 GiB", arena_tight / 1073741824.0);

    // Constrained by GPU budget (self_footprint = 16 GiB -> budget left = 60 - 16 - 2 = 42 GiB).
    auto m64_gpu = make_profile(64, 54, 16);
    uint64_t arena_gpu = ms::recommend_arena_bytes_for(m64_gpu, planned, headroom, default_cap, gpu_budget_64);
    CHECK(arena_gpu == GiB(42.0), "64 GiB gpu-budget bound: got %.2f GiB, expected 42.00 GiB", arena_gpu / 1073741824.0);
  }

  // 2) 96 GiB Mac: 80 GiB available, 12 GiB resident footprint.
  //    With default 45.5 GiB cap -> 45.5 GiB. With raised cap/budget (84 GiB) -> 70 GiB (gpu budget 84 - 12 - 2 = 70 GiB).
  {
    auto m96 = make_profile(96, 80, 12);
    uint64_t arena_def = ms::recommend_arena_bytes_for(m96, planned, headroom, default_cap, gpu_budget_64);
    CHECK(arena_def == default_cap, "96 GiB default cap: got %.2f GiB, expected 45.50 GiB", arena_def / 1073741824.0);

    uint64_t arena_uncapped = ms::recommend_arena_bytes_for(m96, planned, headroom, ~0ull, 0);
    CHECK(arena_uncapped == GiB(75.0), "96 GiB uncapped: got %.2f GiB, expected 75.00 GiB", arena_uncapped / 1073741824.0);

    uint64_t arena_96_budget = ms::recommend_arena_bytes_for(m96, planned, headroom, ~0ull, GiB(84.0));
    CHECK(arena_96_budget == GiB(70.0), "96 GiB 84G budget: got %.2f GiB, expected 70.00 GiB", arena_96_budget / 1073741824.0);
  }

  // 3) 128 GiB Mac: 110 GiB available, 12 GiB resident footprint.
  {
    auto m128 = make_profile(128, 110, 12);
    uint64_t arena_def = ms::recommend_arena_bytes_for(m128, planned, headroom, default_cap, gpu_budget_64);
    CHECK(arena_def == default_cap, "128 GiB default cap: got %.2f GiB, expected 45.50 GiB", arena_def / 1073741824.0);

    uint64_t arena_uncapped = ms::recommend_arena_bytes_for(m128, planned, headroom, ~0ull, 0);
    CHECK(arena_uncapped == GiB(105.0), "128 GiB uncapped: got %.2f GiB, expected 105.00 GiB", arena_uncapped / 1073741824.0);

    uint64_t arena_128_budget = ms::recommend_arena_bytes_for(m128, planned, headroom, ~0ull, GiB(112.0));
    CHECK(arena_128_budget == GiB(98.0), "128 GiB 112G budget: got %.2f GiB, expected 98.00 GiB", arena_128_budget / 1073741824.0);
  }

  // 4) 192 GiB Mac Studio/Ultra: 172 GiB available, 12 GiB resident footprint.
  {
    auto m192 = make_profile(192, 172, 12);
    uint64_t arena_def = ms::recommend_arena_bytes_for(m192, planned, headroom, default_cap, gpu_budget_64);
    CHECK(arena_def == default_cap, "192 GiB default cap: got %.2f GiB, expected 45.50 GiB", arena_def / 1073741824.0);

    uint64_t arena_uncapped = ms::recommend_arena_bytes_for(m192, planned, headroom, ~0ull, 0);
    CHECK(arena_uncapped == GiB(167.0), "192 GiB uncapped: got %.2f GiB, expected 167.00 GiB", arena_uncapped / 1073741824.0);

    uint64_t arena_192_budget = ms::recommend_arena_bytes_for(m192, planned, headroom, ~0ull, GiB(176.0));
    CHECK(arena_192_budget == GiB(162.0), "192 GiB 176G budget: got %.2f GiB, expected 162.00 GiB", arena_192_budget / 1073741824.0);
  }

  // 5) Underflow / zero-headroom / exhausted GPU budget guardrails (never wrap around).
  {
    auto m_low = make_profile(64, 4, 12);
    CHECK(ms::recommend_arena_bytes_for(m_low, planned, headroom, default_cap, gpu_budget_64) == 0,
          "available < headroom+planned must return 0");

    auto m_exact = make_profile(64, 5, 12);
    CHECK(ms::recommend_arena_bytes_for(m_exact, planned, headroom, default_cap, gpu_budget_64) == 0,
          "available == headroom+planned must return 0");

    auto m_gpu_full = make_profile(64, 50, 59);
    CHECK(ms::recommend_arena_bytes_for(m_gpu_full, planned, headroom, default_cap, gpu_budget_64) == 0,
          "self_footprint + planned >= gpu_budget must return 0");

    // Extreme uint64 overflow test on headroom + planned
    CHECK(ms::recommend_arena_bytes_for(m_low, ~0ull - 10, 100, default_cap, 0) == 0,
          "headroom + planned uint64 overflow must saturate to 0");
  }
}

static void test_swap_grew_invariants() {
  ms::MemStatus before = make_profile(64, 50, 10, 0);
  ms::MemStatus same = make_profile(64, 48, 12, 0);
  ms::MemStatus plus_1b = make_profile(64, 48, 12, 1);
  ms::MemStatus plus_1mb = make_profile(64, 48, 12, MiB(1));
  ms::MemStatus plus_64mb = make_profile(64, 48, 12, MiB(64));
  ms::MemStatus plus_64mb_1b = make_profile(64, 48, 12, MiB(64) + 1);

  // Strict 0.00 MB swap-growth invariant (slack == 0):
  CHECK(!ms::swap_grew(before, same, 0), "0.00 MB swap growth must not trigger");
  CHECK(ms::swap_grew(before, plus_1b, 0), "+1 byte swap growth must trigger with slack=0");
  CHECK(ms::swap_grew(before, plus_1mb, 0), "+1 MiB swap growth must trigger with slack=0");

  // Default 64 MiB slack boundary:
  CHECK(!ms::swap_grew(before, same), "0 growth with default slack must be false");
  CHECK(!ms::swap_grew(before, plus_64mb), "exact 64 MiB boundary must be false");
  CHECK(ms::swap_grew(before, plus_64mb_1b), "64 MiB + 1 B must trigger default slack");

  // Swap shrinking (before > after) must never wrap or false-trigger:
  CHECK(!ms::swap_grew(plus_64mb, before, 0), "decreasing swap must be false (slack=0)");
  CHECK(!ms::swap_grew(plus_64mb, before), "decreasing swap must be false (default slack)");
}

static void test_live_mem_status() {
  ms::MemStatus m = ms::mem_status();
  std::string s = m.str();
  CHECK(!s.empty() && s.find("GiB") != std::string::npos, "MemStatus::str() formatting: %s", s.c_str());
  CHECK(m.total > 0, "live mem_status().total > 0");
  CHECK(m.available <= m.total, "live mem_status().available <= total");
  // Smoke-check live recommend_arena_bytes() wrapper does not crash or exceed cap.
  const uint64_t cap = GiB(1.0);
  uint64_t r = ms::recommend_arena_bytes(0, 0, cap);
  CHECK(r <= cap, "live recommend_arena_bytes <= cap");
  printf("test_memguard_arena: live host: %s\n", s.c_str());
}

int main() {
  test_memory_profiles();
  test_swap_grew_invariants();
  test_live_mem_status();
  printf("test_memguard_arena: %s\n", g_fails ? "FAILED" : "all checks OK");
  return g_fails ? 1 : 0;
}
