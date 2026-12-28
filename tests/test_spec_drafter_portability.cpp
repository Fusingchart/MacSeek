// Pure C++ CPU unit tests for SpecDrafter normalized cost-curve scaling across Apple Silicon M2-M5 step times
// and MoE prefill cooperative-tensor layout fallback selection logic.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "core/env.hpp"
#include "kernels/quant.hpp"
#include "model/spec_drafter.hpp"

using ms::ds41::SpecDrafter;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::abort();                                                              \
    }                                                                            \
  } while (0)

namespace {

constexpr float kLegacyHits[9] = {0.f, 39.0f, 50.5f, 62.0f, 74.0f, 90.0f, 107.0f, 125.0f, 143.0f};
constexpr float kLegacyMiss[9] = {0.f, 39.0f, 58.0f, 71.0f, 85.0f, 102.0f, 120.0f, 138.0f, 156.0f};

struct ScopedEnv {
  const char* name;
  bool had_prev = false;
  std::string prev;

  ScopedEnv(const char* n, const char* val) : name(n) {
    if (const char* old = getenv(n)) {
      had_prev = true;
      prev = old;
    }
    if (val) setenv(n, val, 1);
    else unsetenv(n);
  }
  ~ScopedEnv() {
    if (had_prev) setenv(name, prev.c_str(), 1);
    else unsetenv(name);
  }
};

void warmup_k1(SpecDrafter& d, double step_ms, int steps) {
  for (int i = 0; i < steps; i++) d.record_step(1, 1, step_ms, 0);
}

// Feed a deterministic repeating 16-token pattern so Tier 1 (S4+) has high-confidence candidates up to K=8.
int32_t seed_repeating_suffix(SpecDrafter& d) {
  std::vector<int32_t> pattern;
  for (int i = 0; i < 16; i++) pattern.push_back(100 + i);
  d.observe(pattern.data(), (int)pattern.size(), /*online=*/false);
  d.mark_prompt_end();
  // Repeat the pattern once more online, then feed its first 8 tokens so next 8 tokens match exactly.
  for (int32_t tok : pattern) d.observe_one(tok, /*online=*/true, /*margin=*/2.5f);
  for (int i = 0; i < 8; i++) d.observe_one(pattern[i], /*online=*/true, /*margin=*/2.5f);
  return pattern[7];
}

// Seed an ambiguous low-confidence trigram (a, b) -> c with calibrated p ~= 0.26 (below M5 Pro +2.5% breakeven).
int32_t seed_low_prob_trigram(SpecDrafter& d) {
  const int32_t a = 5001, b = 5002, c = 5003, alt = 5004;
  // Two low-margin occurrences of (a, b) -> c and one of (a, b) -> alt (cnt=2, total=3, ambig>0).
  d.observe_one(9001, false, -1.f);
  d.observe_one(a, false, -1.f);
  d.observe_one(b, false, -1.f);
  d.observe_one(c, true, 0.5f);  // ambig (margin < 0.9f), w=1
  d.observe_one(9002, false, -1.f);
  d.observe_one(a, false, -1.f);
  d.observe_one(b, false, -1.f);
  d.observe_one(c, true, 0.5f);  // ambig, w=1 -> cnt=2
  d.observe_one(9003, false, -1.f);
  d.observe_one(a, false, -1.f);
  d.observe_one(b, false, -1.f);
  d.observe_one(alt, true, 0.5f);  // ambig, w=1 -> total=3
  // End history with fresh prefix + (a, b) so S4+/S3+ do not match, only Tier 3 trigram fires.
  d.observe_one(9004, false, -1.f);
  d.observe_one(a, false, -1.f);
  d.observe_one(b, false, -1.f);
  return b;
}

void test_legacy_fixed_priors_byte_exact() {
  ScopedEnv env("MACSEEK_SPEC_NORM_CURVE", "0");
  SpecDrafter d;
  CHECK(!d.norm_curve_enabled());
  for (int k = 1; k <= 8; k++) {
    const float h = d.cost_ms(k);
    const float m = d.cost_miss_ms(k);
    CHECK(std::memcmp(&h, &kLegacyHits[k], sizeof(float)) == 0);
    CHECK(std::memcmp(&m, &kLegacyMiss[k], sizeof(float)) == 0);
  }

  // Legacy mode does not rescale unmeasured K=2..8 after K=1 updates -> reproduces Ultra deadlock at 15.0 ms.
  warmup_k1(d, 15.0, 40);
  CHECK(d.cost_ms(1) < 16.0f);
  for (int k = 2; k <= 8; k++) {
    const float h = d.cost_ms(k);
    const float m = d.cost_miss_ms(k);
    CHECK(std::memcmp(&h, &kLegacyHits[k], sizeof(float)) == 0);
    CHECK(std::memcmp(&m, &kLegacyMiss[k], sizeof(float)) == 0);
  }
  int32_t cur = seed_repeating_suffix(d);
  int32_t out[8] = {};
  int tier = -1;
  int k_ultra_legacy = d.propose(cur, out, tier);
  CHECK(k_ultra_legacy == 1);

  // Legacy mode at M3 Pro (79.8 ms) over-proposes on low-probability ambiguous trigram.
  d.reset();
  warmup_k1(d, 79.8, 40);
  CHECK(d.cost_ms(1) > 75.0f);
  cur = seed_low_prob_trigram(d);
  int k_m3pro_legacy = d.propose(cur, out, tier);
  CHECK(k_m3pro_legacy >= 2);
}

void test_high_bandwidth_reachability() {
  // Default (unset) and explicit MACSEEK_SPEC_NORM_CURVE=1 both enable normalized ratio scaling.
  {
    ScopedEnv env("MACSEEK_SPEC_NORM_CURVE", nullptr);
    SpecDrafter d;
    CHECK(d.norm_curve_enabled());
  }

  ScopedEnv env("MACSEEK_SPEC_NORM_CURVE", "1");
  const double fast_chips_ms[] = {15.0, 21.9};  // M2/M3 Ultra (15.0 ms), M4 Max (21.9 ms)
  for (double step_ms : fast_chips_ms) {
    // Verify immediate rescaling after the very first K=1 step as well as after convergence.
    for (int warmup_steps : {1, 40}) {
      for (int target_k = 2; target_k <= 8; target_k++) {
        SpecDrafter::Options opt;
        opt.max_k = target_k;
        SpecDrafter ref(opt);
        warmup_k1(ref, 39.0, warmup_steps);
        int32_t cur_ref = seed_repeating_suffix(ref);
        int32_t out_ref[8] = {};
        int tier_ref = 0;
        int k_ref = ref.propose(cur_ref, out_ref, tier_ref);
        CHECK(k_ref >= 2 && tier_ref == 1);

        SpecDrafter d(opt);
        CHECK(d.norm_curve_enabled());
        warmup_k1(d, step_ms, warmup_steps);

        const float c1 = d.cost_ms(1);
        const float base_rate = 1.0f / c1;
        for (int k = 2; k <= 8; k++) {
          const float exp_hit = c1 * (kLegacyHits[k] / 39.0f);
          const float exp_miss = c1 * (kLegacyMiss[k] / 39.0f);
          CHECK(std::fabs(d.cost_ms(k) - exp_hit) < 1e-4f);
          CHECK(std::fabs(d.cost_miss_ms(k) - exp_miss) < 1e-4f);
          // Every draft length K=2..8 must be reachable (rate > base_rate * 1.025) at high confidence.
          const float rate_k = (float)k / d.cost_ms(k);
          CHECK(rate_k > base_rate * 1.025f);
        }

        int32_t cur = seed_repeating_suffix(d);
        int32_t out[8] = {};
        float probs[8] = {};
        int tier = 0;
        int k_got = d.propose(cur, out, tier, probs);
        CHECK(k_got == k_ref);
        CHECK(tier == 1);
      }
    }
  }
}

void test_low_bandwidth_no_overproposal() {
  ScopedEnv env("MACSEEK_SPEC_NORM_CURVE", "1");
  const double slow_chips_ms[] = {39.0, 59.9, 79.8};  // M5 Pro (39.0), M2 Pro (59.9), M3 Pro (79.8)
  int k_m5_high = 0;
  for (double step_ms : slow_chips_ms) {
    SpecDrafter d;
    warmup_k1(d, step_ms, 40);
    int32_t cur = seed_low_prob_trigram(d);
    int32_t out[8] = {};
    int tier = -1;
    int k_got = d.propose(cur, out, tier);
    CHECK(k_got == 1);
    CHECK(tier == 0);

    // High-confidence repeating suffix must match the M5 Pro reference K on slower Pro chips.
    d.reset();
    warmup_k1(d, step_ms, 40);
    cur = seed_repeating_suffix(d);
    k_got = d.propose(cur, out, tier);
    if (step_ms == 39.0) k_m5_high = k_got;
    CHECK(k_got >= 2 && k_got == k_m5_high);
    CHECK(tier == 1);
  }
}

void test_novel_prose_k1_fallback_parity() {
  ScopedEnv env("MACSEEK_SPEC_NORM_CURVE", "1");
  const double chip_ms[] = {15.0, 21.9, 39.0, 59.9, 79.8};
  for (double step_ms : chip_ms) {
    SpecDrafter d;
    warmup_k1(d, step_ms, 30);
    // Strictly novel token stream (no repeated n-grams).
    for (int i = 0; i < 64; i++) {
      const int32_t tok = 20000 + i;
      d.observe_one(tok, /*online=*/true, /*margin=*/1.2f);
      int32_t out[8] = {};
      int tier = -1;
      int k_got = d.propose(tok, out, tier);
      CHECK(k_got == 1);
      CHECK(tier == 0);
      CHECK(out[0] == tok);
    }
  }
}

void test_per_length_ema_preserved() {
  ScopedEnv env("MACSEEK_SPEC_NORM_CURVE", "1");
  SpecDrafter d;
  warmup_k1(d, 21.9, 20);
  const float before_k4_hit = d.cost_ms(4);
  const float before_k4_miss = d.cost_miss_ms(4);
  CHECK(before_k4_hit < kLegacyHits[4]);

  // Execute K=4 (both a hit and a miss) so k_seen_[4] > 0.
  d.record_step(4, 4, 36.0, 1);
  d.record_step(4, 2, 42.0, 1);
  const float measured_k4_hit = d.cost_ms(4);
  const float measured_k4_miss = d.cost_miss_ms(4);
  CHECK(measured_k4_hit != before_k4_hit);
  CHECK(measured_k4_miss != before_k4_miss);

  // Subsequent K=1 steps at a different latency must NOT overwrite measured K=4,
  // while unmeasured K=2,3,5..8 continue to rescale from live K=1.
  warmup_k1(d, 15.0, 20);
  CHECK(d.cost_ms(4) == measured_k4_hit);
  CHECK(d.cost_miss_ms(4) == measured_k4_miss);
  const float c1 = d.cost_ms(1);
  for (int k : {2, 3, 5, 6, 7, 8}) {
    CHECK(std::fabs(d.cost_ms(k) - c1 * (kLegacyHits[k] / 39.0f)) < 1e-4f);
    CHECK(std::fabs(d.cost_miss_ms(k) - c1 * (kLegacyMiss[k] / 39.0f)) < 1e-4f);
  }
}

void test_moe_layout_fallback_selection() {
  // 1) Default env (path=1, layout_check=true): path=1 iff probe returns 0 mismatches.
  {
    int calls = 0;
    int p = ms::q::select_moe_prefill_path(-1, 1, true, [&] { calls++; return 0; });
    CHECK(p == 1 && calls == 1);
  }
  {
    int calls = 0;
    int p = ms::q::select_moe_prefill_path(-1, 1, true, [&] { calls++; return 1; });
    CHECK(p == 0 && calls == 1);
  }
  {
    // Simulated M3 Max mismatch count (bad=15232) must fall back to TG-memory path=0.
    int calls = 0;
    int p = ms::q::select_moe_prefill_path(-1, 1, true, [&] { calls++; return 15232; });
    CHECK(p == 0 && calls == 1);
  }

  // 2) MACSEEK_MOEP_PATH=0 override must select path=0 without running the probe.
  {
    int calls = 0;
    int p = ms::q::select_moe_prefill_path(-1, 0, true, [&] { calls++; return 0; });
    CHECK(p == 0 && calls == 0);
  }
  // Explicit MoePrefillArgs::path=0 must also select path=0 without probing.
  {
    int calls = 0;
    int p = ms::q::select_moe_prefill_path(0, 1, true, [&] { calls++; return 0; });
    CHECK(p == 0 && calls == 0);
  }
  // Explicit MoePrefillArgs::path=1 still probes when layout_check=true and falls back on mismatch.
  {
    int calls = 0;
    int p_ok = ms::q::select_moe_prefill_path(1, 0, true, [&] { calls++; return 0; });
    CHECK(p_ok == 1 && calls == 1);
    int p_bad = ms::q::select_moe_prefill_path(1, 0, true, [&] { calls++; return 15232; });
    CHECK(p_bad == 0 && calls == 2);
  }

  // 3) MACSEEK_MOEP_LAYOUT_CHECK=0 disables the startup probe while still honoring MACSEEK_MOEP_PATH=0.
  {
    int calls = 0;
    int p1 = ms::q::select_moe_prefill_path(-1, 1, false, [&] { calls++; return 15232; });
    CHECK(p1 == 1 && calls == 0);
    int p0 = ms::q::select_moe_prefill_path(-1, 0, false, [&] { calls++; return 0; });
    CHECK(p0 == 0 && calls == 0);
  }

  // 4) Environment flag defaults and overrides.
  {
    ScopedEnv ep("MACSEEK_MOEP_PATH", nullptr);
    ScopedEnv ec("MACSEEK_MOEP_LAYOUT_CHECK", nullptr);
    CHECK(ms::env_int("MACSEEK_MOEP_PATH", 1) == 1);
    CHECK(ms::env_int("MACSEEK_MOEP_LAYOUT_CHECK", 1) == 1);
  }
  {
    ScopedEnv ep("MACSEEK_MOEP_PATH", "0");
    ScopedEnv ec("MACSEEK_MOEP_LAYOUT_CHECK", "0");
    int calls = 0;
    int p = ms::q::select_moe_prefill_path(-1, (int)ms::env_int("MACSEEK_MOEP_PATH", 1),
                                           ms::env_int("MACSEEK_MOEP_LAYOUT_CHECK", 1) != 0,
                                           [&] { calls++; return 0; });
    CHECK(p == 0 && calls == 0);
  }
}

}  // namespace

int main() {
  test_legacy_fixed_priors_byte_exact();
  test_high_bandwidth_reachability();
  test_low_bandwidth_no_overproposal();
  test_novel_prose_k1_fallback_parity();
  test_per_length_ema_preserved();
  test_moe_layout_fallback_selection();
  printf("test_spec_drafter_portability: all checks passed\n");
  return 0;
}
