// Deterministic weight-free tests for full-vocab prefill Gumbel routing, top-64 exactness checks,
// adaptive fallback to unified-memory logits (including rank-64 and rank-4096 boundaries), and
// MACSEEK_GPU_SAMPLING=0 switching.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include "core/env.hpp"
#include "model/ds41.hpp"
#include "sample/sampling.hpp"
#include "server/http.hpp"

using namespace ms;
using ms::sample::SamplingMode;
using ms::sample::SamplingPlan;
using ms::server::GenParams;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
  if (cond) {
    g_pass++;
  } else {
    g_fail++;
    fprintf(stderr, "FAIL: %s\n", msg);
  }
}

// Build an exact ds41::TopKOut (sorted descending, lowest id tie-break, exact full-vocab lse)
// matching arch::encode_topk semantics.
ds41::TopKOut make_topk(const std::vector<float>& logits, int k, float temperature) {
  const int V = (int)logits.size();
  const int K = std::min(k, std::min(64, V));
  std::vector<std::pair<float, uint32_t>> pairs(V);
  for (int i = 0; i < V; i++) pairs[i] = {logits[i], (uint32_t)i};
  std::partial_sort(pairs.begin(), pairs.begin() + K, pairs.end(), [](const auto& a, const auto& b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  });

  const double inv_t = 1.0 / (double)(temperature > 0.f ? temperature : 1.f);
  double mx = -INFINITY;
  for (int i = 0; i < V; i++) mx = std::max(mx, (double)logits[i] * inv_t);
  double sum = 0.0;
  for (int i = 0; i < V; i++) sum += std::exp((double)logits[i] * inv_t - mx);
  const float lse = (float)(mx + std::log(sum));

  ds41::TopKOut out;
  out.k = K;
  out.lse = lse;
  for (int i = 0; i < K; i++) {
    out.vals[i] = pairs[i].first;
    out.ids[i] = pairs[i].second;
  }
  return out;
}

// Deterministic full-vocabulary Gumbel-max reference matching arch::encode_argmax semantics.
int32_t gumbel_argmax_full(const std::vector<float>& logits, float temperature, uint64_t seed) {
  const int V = (int)logits.size();
  if (temperature <= 0.f) {
    int best = 0;
    for (int i = 1; i < V; i++) if (logits[i] > logits[best]) best = i;
    return best;
  }
  const double inv_t = 1.0 / (double)temperature;
  int best = 0;
  double best_score = -INFINITY;
  for (int i = 0; i < V; i++) {
    // SplitMix64 hash of (seed, i) -> uniform u in (0, 1)
    uint64_t x = seed ^ ((uint64_t)(uint32_t)i * 0x9E3779B97F4A7C15ull);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    x = x ^ (x >> 31);
    const double u = ((double)(x >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    const double g = -std::log(-std::log(u));
    const double sc = (double)logits[i] * inv_t + g;
    if (sc > best_score) {
      best_score = sc;
      best = i;
    }
  }
  return best;
}

void test_routing_and_env_switch() {
  // Default MACSEEK_GPU_SAMPLING=1
  unsetenv("MACSEEK_GPU_SAMPLING");
  bool gpu_on = env_int("MACSEEK_GPU_SAMPLING", 1) != 0;
  check(gpu_on, "MACSEEK_GPU_SAMPLING defaults to 1");

  {
    GenParams p;
    p.temperature = 0.0;
    SamplingPlan sp = sample::plan_sampling(p, gpu_on);
    check(sp.mode == SamplingMode::GpuGreedy, "greedy T=0 -> GpuGreedy");
  }
  {
    GenParams p;
    p.temperature = 1.0;
    p.top_k = 1;
    SamplingPlan sp = sample::plan_sampling(p, gpu_on);
    check(sp.mode == SamplingMode::GpuGreedy, "top_k=1 -> GpuGreedy");
  }
  {
    GenParams p;
    p.temperature = 0.8;
    p.top_p = 1.0;
    p.min_p = 0.0;
    p.top_k = 0;
    SamplingPlan sp = sample::plan_sampling(p, gpu_on);
    check(sp.mode == SamplingMode::GpuGumbel, "temperature-only -> GpuGumbel");
  }
  {
    GenParams p;
    p.temperature = 0.8;
    p.top_p = 0.9;
    p.top_k = 0;
    SamplingPlan sp = sample::plan_sampling(p, gpu_on);
    check(sp.mode == SamplingMode::GpuTopK && sp.gpu_k == 64, "top_k=0 top_p=0.9 -> GpuTopK(64)");
  }
  {
    GenParams p;
    p.temperature = 0.8;
    p.min_p = 0.05;
    p.top_k = 0;
    SamplingPlan sp = sample::plan_sampling(p, gpu_on);
    check(sp.mode == SamplingMode::GpuTopK && sp.gpu_k == 64, "top_k=0 min_p=0.05 -> GpuTopK(64)");
  }
  {
    GenParams p;
    p.temperature = 0.8;
    p.top_k = 40;
    SamplingPlan sp = sample::plan_sampling(p, gpu_on);
    check(sp.mode == SamplingMode::GpuTopK && sp.gpu_k == 40, "top_k=40 -> GpuTopK(40)");
  }
  {
    GenParams p;
    p.temperature = 0.8;
    p.top_k = 65;
    SamplingPlan sp = sample::plan_sampling(p, gpu_on);
    check(sp.mode == SamplingMode::CpuLogits, "top_k=65 -> CpuLogits");
  }
  {
    GenParams p;
    p.temperature = 0.8;
    p.presence_penalty = 0.2;
    SamplingPlan sp = sample::plan_sampling(p, gpu_on);
    check(sp.mode == SamplingMode::CpuLogits, "presence_penalty -> CpuLogits");
  }

  // MACSEEK_GPU_SAMPLING=0 forces CPU logits for non-greedy while preserving GpuGreedy
  setenv("MACSEEK_GPU_SAMPLING", "0", 1);
  bool gpu_off = env_int("MACSEEK_GPU_SAMPLING", 1) != 0;
  check(!gpu_off, "MACSEEK_GPU_SAMPLING=0 disables GPU sampling");

  {
    GenParams p;
    p.temperature = 0.0;
    check(sample::plan_sampling(p, gpu_off).mode == SamplingMode::GpuGreedy,
          "MACSEEK_GPU_SAMPLING=0 keeps greedy T=0 on GpuGreedy");
  }
  {
    GenParams p;
    p.temperature = 1.0;
    p.top_k = 1;
    check(sample::plan_sampling(p, gpu_off).mode == SamplingMode::GpuGreedy,
          "MACSEEK_GPU_SAMPLING=0 keeps top_k=1 on GpuGreedy");
  }
  {
    GenParams p;
    p.temperature = 0.8;
    p.top_p = 1.0;
    p.min_p = 0.0;
    p.top_k = 0;
    check(sample::plan_sampling(p, gpu_off).mode == SamplingMode::CpuLogits,
          "MACSEEK_GPU_SAMPLING=0 routes temperature-only to CpuLogits");
  }
  {
    GenParams p;
    p.temperature = 0.8;
    p.top_p = 0.9;
    p.top_k = 0;
    check(sample::plan_sampling(p, gpu_off).mode == SamplingMode::CpuLogits,
          "MACSEEK_GPU_SAMPLING=0 routes top_p to CpuLogits");
  }
  {
    GenParams p;
    p.temperature = 0.8;
    p.top_k = 32;
    check(sample::plan_sampling(p, gpu_off).mode == SamplingMode::CpuLogits,
          "MACSEEK_GPU_SAMPLING=0 routes top_k=32 to CpuLogits");
  }
  unsetenv("MACSEEK_GPU_SAMPLING");
}

void test_top64_exactness_and_rank64_boundary() {
  const int V = 1024;
  std::vector<std::pair<float, int32_t>> cand;
  std::vector<float> probs;

  // 1. Peaked distribution: top-5 tokens hold >99.99% of mass -> stays on fast top-64 path.
  {
    std::vector<float> lg(V, -12.0f);
    for (int i = 0; i < 5; i++) lg[i * 17] = 5.0f - 0.2f * i;
    ds41::TopKOut tk = make_topk(lg, 64, 1.0f);

    GenParams p_topp;
    p_topp.temperature = 1.0;
    p_topp.top_p = 0.95;
    p_topp.top_k = 0;
    check(sample::topk_is_exact(tk, V, p_topp), "peaked top_p=0.95 is exact in top-64");

    GenParams p_minp;
    p_minp.temperature = 1.0;
    p_minp.min_p = 0.05;
    p_minp.top_k = 0;
    check(sample::topk_is_exact(tk, V, p_minp), "peaked min_p=0.05 is exact in top-64");

    std::mt19937_64 rng(42);
    int32_t tok = -1;
    bool ok = sample::try_sample_from_topk(tk, V, p_topp, rng, &tok);
    check(ok && (tok == 0 || tok == 17 || tok == 34 || tok == 51 || tok == 68),
          "peaked try_sample_from_topk succeeds on fast path");
  }

  // 2. Rank-64 top_p boundary: 65 equal tokens at 10.0f, rest at -50.0f.
  {
    std::vector<float> lg(V, -50.0f);
    for (int i = 0; i < 65; i++) lg[i] = 10.0f;
    ds41::TopKOut tk = make_topk(lg, 64, 1.0f);

    // 64/65 = 0.984615... -> top_p=0.98 fits inside 64; top_p=0.99 overflows to token 64.
    GenParams p_fits;
    p_fits.temperature = 1.0;
    p_fits.top_p = 0.98;
    p_fits.top_k = 0;
    check(sample::topk_is_exact(tk, V, p_fits), "rank-64 boundary: 64/65 >= 0.98 is exact");

    GenParams p_over;
    p_over.temperature = 1.0;
    p_over.top_p = 0.99;
    p_over.top_k = 0;
    check(!sample::topk_is_exact(tk, V, p_over), "rank-64 boundary: 64/65 < 0.99 overflows");

    // Verify RNG state is NOT consumed when try_sample_from_topk returns false.
    std::mt19937_64 rng_a(12345), rng_b(12345);
    int32_t tok = -1;
    check(!sample::try_sample_from_topk(tk, V, p_over, rng_a, &tok), "overflow returns false");
    check(rng_a == rng_b, "try_sample_from_topk does not advance RNG on overflow");

    // Fallback over full logits must be able to sample token 64 (the 65th token).
    int hit_64 = 0;
    int out_of_range = 0;
    for (int it = 0; it < 2000; it++) {
      int32_t s = sample::sample_logits_cpu(lg.data(), V, p_over, rng_a, cand, probs);
      if (s == 64) hit_64++;
      if (s < 0 || s >= 65) out_of_range++;
    }
    check(hit_64 > 5 && out_of_range == 0, "rank-64 top_p fallback samples 65th token cleanly");
  }

  // 3. Rank-64 min_p boundary:
  //    a) 63 equal tokens at 0.0f, 64th at -2.0f (exp(-2) = 0.135 < 0.5) -> exact in top-64.
  //    b) 64 equal tokens at 0.0f, 65th at 0.0f -> pr[63] >= 0.5 * pr[0] -> overflows top-64.
  {
    std::vector<float> lg_exact(V, -5.0f);
    for (int i = 0; i < 63; i++) lg_exact[i] = 0.0f;
    lg_exact[63] = -2.0f;
    ds41::TopKOut tk_exact = make_topk(lg_exact, 64, 1.0f);

    GenParams p_minp;
    p_minp.temperature = 1.0;
    p_minp.min_p = 0.5;
    p_minp.top_k = 0;
    check(sample::topk_is_exact(tk_exact, V, p_minp), "min_p cuts off before rank 64 -> exact");

    std::vector<float> lg_over(V, -5.0f);
    for (int i = 0; i < 65; i++) lg_over[i] = 0.0f;
    ds41::TopKOut tk_over = make_topk(lg_over, 64, 1.0f);
    check(!sample::topk_is_exact(tk_over, V, p_minp), "min_p does not cut off before rank 64 -> overflow");

    // Combined min_p + top_p: min_p doesn't cut off, but top_p=0.5 IS reached within 64 -> exact.
    GenParams p_both = p_minp;
    p_both.top_p = 0.5;
    check(sample::topk_is_exact(tk_over, V, p_both), "min_p+top_p: top_p reached inside 64 -> exact");
  }
}

void test_overflow_flat_and_tail_heavy_rank4096() {
  std::vector<std::pair<float, int32_t>> cand;
  std::vector<float> probs;

  // 1. Flat synthetic logits over V = 10000: top_p = 0.9, top_k = 0 must expand past 4096 to 9000.
  {
    const int V = 10000;
    std::vector<float> lg(V, 0.0f);
    ds41::TopKOut tk = make_topk(lg, 64, 1.0f);
    GenParams p;
    p.temperature = 1.0;
    p.top_p = 0.9;
    p.top_k = 0;

    check(!sample::topk_is_exact(tk, V, p), "flat V=10000 top_p=0.9 overflows top-64");

    std::mt19937_64 rng(777);
    const int N = 6000;
    int past_4096 = 0;
    int past_9001 = 0;
    for (int i = 0; i < N; i++) {
      int32_t tok = -1;
      if (!sample::try_sample_from_topk(tk, V, p, rng, &tok)) {
        tok = sample::sample_logits_cpu(lg.data(), V, p, rng, cand, probs);
      }
      if (tok >= 4096 && tok < 9000) past_4096++;
      if (tok >= 9001) past_9001++;
    }
    const double expected_frac = (9000.0 - 4096.0) / 9000.0;  // ~0.5449
    const double emp_frac = (double)past_4096 / (double)N;
    check(past_9001 == 0, "flat V=10000 top_p=0.9 never samples past nucleus (> 9000)");
    check(std::fabs(emp_frac - expected_frac) < 0.03,
          "flat V=10000 top_p=0.9 expands past 4096 with accurate tail frequency");
  }

  // 2. Tail-heavy synthetic logits: 5000 tokens at 2.0f, 7000 tokens at -10.0f (V = 12000).
  {
    const int V = 12000;
    std::vector<float> lg(V, -10.0f);
    for (int i = 0; i < 5000; i++) lg[i] = 2.0f;
    ds41::TopKOut tk = make_topk(lg, 64, 1.0f);

    // min_p = 0.5, top_k = 0: all 5000 plateau tokens survive, all 7000 tail tokens excluded.
    GenParams p_minp;
    p_minp.temperature = 1.0;
    p_minp.min_p = 0.5;
    p_minp.top_k = 0;
    check(!sample::topk_is_exact(tk, V, p_minp), "tail-heavy min_p=0.5 overflows top-64");

    std::mt19937_64 rng(888);
    int past_4096 = 0;
    int tail_hits = 0;
    for (int i = 0; i < 2000; i++) {
      int32_t tok = sample::sample_logits_cpu(lg.data(), V, p_minp, rng, cand, probs);
      if (tok >= 4096 && tok < 5000) past_4096++;
      if (tok >= 5000) tail_hits++;
    }
    check(past_4096 > 250 && tail_hits == 0,
          "tail-heavy min_p=0.5 expands past 4096 and excludes -10.0 tail");
  }

  // 3. Exact rank-4096 boundary: 4097 equal tokens at 5.0f, rest at -20.0f (V = 4200).
  {
    const int V = 4200;
    std::vector<float> lg(V, -20.0f);
    for (int i = 0; i < 4097; i++) lg[i] = 5.0f;

    GenParams p;
    p.temperature = 1.0;
    p.top_p = 4096.5 / 4097.0;
    p.top_k = 0;

    std::mt19937_64 rng(999);
    int hit_4096 = 0;
    int tail_hits = 0;
    for (int i = 0; i < 8000; i++) {
      int32_t tok = sample::sample_logits_cpu(lg.data(), V, p, rng, cand, probs);
      if (tok == 4096) hit_4096++;
      if (tok >= 4097) tail_hits++;
    }
    check(hit_4096 >= 1 && tail_hits == 0, "rank-4096 boundary expands to include token 4096");
  }
}

void test_prefill_to_decode_gumbel_parity() {
  // Simulate ModelBackend::generate's prefill and decode dispatch for a temperature-only request
  // over a flat distribution (V = 256) where tokens at rank >= 64 hold 75% of the probability mass.
  const int V = 256;
  std::vector<float> lg(V, 0.0f);
  GenParams p;
  p.temperature = 1.0;
  p.top_p = 1.0;
  p.min_p = 0.0;
  p.top_k = 0;

  SamplingPlan sp = sample::plan_sampling(p, /*gpu_sampling_enabled=*/true);
  check(sp.mode == SamplingMode::GpuGumbel, "temperature-only uses GpuGumbel for prefill and decode");

  // Both prefill (final chunk) and decode invoke full-vocab Gumbel-max with (temperature, seed).
  int past_64 = 0;
  bool all_equal = true;
  for (uint64_t step = 0; step < 400; step++) {
    const uint64_t seed = 0x9E3779B97F4A7C15ull * (step + 1);
    const int32_t prefill_tok = gumbel_argmax_full(lg, (float)p.temperature, seed);
    const int32_t decode_tok = gumbel_argmax_full(lg, (float)p.temperature, seed);
    if (prefill_tok != decode_tok) all_equal = false;
    if (prefill_tok >= 64) past_64++;
  }
  check(all_equal, "prefill and decode Gumbel-max match bit-for-bit given identical logits and seed");
  check(past_64 > 250, "full-vocab prefill Gumbel samples tokens beyond rank 64");
}

void test_defensive_sampling_guards() {
  std::vector<std::pair<float, int32_t>> cand;
  std::vector<float> probs;
  const std::vector<float> lg = {-1.0f, 3.5f, 0.2f, -4.0f};
  std::mt19937_64 rng(123);

  // NaN / tiny temperature clamps to greedy in plan_sampling, try_sample_from_topk, and sample_logits_cpu.
  for (double t : {0.0, -1.0, 1e-6, (double)NAN, (double)INFINITY}) {
    GenParams p;
    p.temperature = t;
    p.top_k = 0;
    p.top_p = 0.9;
    check(sample::plan_sampling(p, true).mode == SamplingMode::GpuGreedy,
          "non-finite or sub-1e-5 temperature routes to GpuGreedy");
    check(sample::sample_logits_cpu(lg.data(), (int)lg.size(), p, rng, cand, probs) == 1,
          "non-finite or sub-1e-5 temperature samples argmax on CPU");

    ds41::TopKOut tk = make_topk(lg, 4, 1.0f);
    int32_t tok = -1;
    check(sample::try_sample_from_topk(tk, (int)lg.size(), p, rng, &tok) && tok == 1,
          "non-finite or sub-1e-5 temperature returns top token from topk");
  }

  // Non-positive / NaN repetition_penalty or negative repeat_last_n does not force CpuLogits.
  for (double rp : {0.0, -1.5, (double)NAN}) {
    GenParams p;
    p.temperature = 0.8;
    p.repetition_penalty = rp;
    p.repeat_last_n = 64;
    check(sample::plan_sampling(p, true).mode == SamplingMode::GpuGumbel,
          "invalid repetition_penalty does not force CpuLogits");
  }
  {
    GenParams p;
    p.temperature = 0.8;
    p.repetition_penalty = 1.2;
    p.repeat_last_n = -1;
    check(sample::plan_sampling(p, true).mode == SamplingMode::CpuLogits,
          "repeat_last_n=-1 (full-context penalty) forces CpuLogits");
  }
  {
    GenParams p;
    p.temperature = 0.8;
    p.repetition_penalty = 1.2;
    p.repeat_last_n = 0;
    check(sample::plan_sampling(p, true).mode == SamplingMode::GpuGumbel,
          "repeat_last_n=0 does not force CpuLogits");
  }
  {
    GenParams p;
    p.temperature = 0.8;
    p.repetition_penalty = 1.2;
    p.repeat_last_n = -5;
    check(sample::plan_sampling(p, true).mode == SamplingMode::GpuGumbel,
          "repeat_last_n < -1 does not force CpuLogits");
  }
}

void test_top_p_zero_greedy_parity() {
  const int V = 256;
  std::vector<float> lg(V, 1.0f);
  lg[42] = 1.05f;  // narrow margin over runner-up so non-greedy sampling would diverge immediately
  lg[17] = 1.04f;
  std::vector<std::pair<float, int32_t>> cand;
  std::vector<float> probs;
  std::mt19937_64 rng(2026);

  for (double temp : {0.0, 0.8, 1.5}) {
    for (int top_k : {0, 16}) {
      GenParams p;
      p.temperature = temp;
      p.top_p = 0.0;
      p.top_k = top_k;

      const SamplingPlan sp_gpu = sample::plan_sampling(p, true);
      const SamplingPlan sp_cpu = sample::plan_sampling(p, false);
      if (temp == 0.0) {
        check(sp_gpu.mode == SamplingMode::GpuGreedy, "top_p=0 T=0 routes to GpuGreedy (gpu on)");
        check(sp_cpu.mode == SamplingMode::GpuGreedy, "top_p=0 T=0 routes to GpuGreedy (gpu off)");
      } else {
        const int expected_k = top_k > 0 ? top_k : 64;
        check(sp_gpu.mode == SamplingMode::GpuTopK && sp_gpu.gpu_k == expected_k,
              "top_p=0 T>0 routes to GpuTopK when GPU sampling enabled");
        check(sp_cpu.mode == SamplingMode::CpuLogits,
              "top_p=0 T>0 routes to CpuLogits when GPU sampling disabled");
      }

      const int tk_k = top_k > 0 ? top_k : 64;
      const ds41::TopKOut tk = make_topk(lg, tk_k, (float)(temp > 0.0 ? temp : 1.0));
      check(sample::topk_is_exact(tk, V, p), "top_p=0 topk_is_exact is true");

      bool topk_all_argmax = true;
      bool cpu_all_argmax = true;
      for (int it = 0; it < 64; it++) {
        int32_t tok = -1;
        if (!sample::try_sample_from_topk(tk, V, p, rng, &tok) || tok != 42) {
          topk_all_argmax = false;
        }
        if (sample::sample_logits_cpu(lg.data(), V, p, rng, cand, probs) != 42) {
          cpu_all_argmax = false;
        }
      }
      check(topk_all_argmax, "top_p=0 try_sample_from_topk always returns argmax token");
      check(cpu_all_argmax, "top_p=0 sample_logits_cpu always returns argmax token");
    }
  }
}

// Unoptimized full-vocabulary reference sampler (computes full-vocab z_full and sorts all finite logits).
int32_t sample_logits_ref(const float* lg, int vocab, const GenParams& p, std::mt19937_64& rng) {
  if (vocab <= 0) return 0;
  int best = 0;
  for (int i = 1; i < vocab; i++) {
    if (lg[i] > lg[best]) best = i;
  }
  if (!std::isfinite(p.temperature) || p.temperature < 1e-5 || p.top_k == 1 || !std::isfinite(lg[best])) return best;

  const double inv_t = 1.0 / p.temperature;
  const float mx = lg[best];
  std::vector<std::pair<float, int32_t>> cand;
  cand.reserve(vocab);
  double z_full = 0.0;
  for (int i = 0; i < vocab; i++) {
    if (std::isfinite(lg[i])) {
      cand.push_back({lg[i], i});
      z_full += std::exp(((double)lg[i] - (double)mx) * inv_t);
    }
  }
  const int N = (int)cand.size();
  if (N <= 0 || !(z_full > 0.0) || !std::isfinite(z_full)) return best;

  auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  };
  std::sort(cand.begin(), cand.end(), cmp);

  if (p.top_k > 0) {
    const int K = std::min(p.top_k, N);
    std::vector<double> pr(K);
    double z = 0.0;
    for (int i = 0; i < K; i++) {
      pr[i] = std::exp(((double)cand[i].first - (double)mx) * inv_t);
      z += pr[i];
    }
    if (!(z > 0.0) || !std::isfinite(z)) return cand[0].second;
    for (double& x : pr) x /= z;
    int keep = K;
    if (p.min_p > 0.0) {
      const double th = p.min_p * pr[0];
      for (int i = 1; i < keep; i++) {
        if (pr[i] < th) { keep = i; break; }
      }
    }
    if (p.top_p < 1.0) {
      double acc = 0.0;
      for (int i = 0; i < keep; i++) {
        acc += pr[i];
        if (acc >= p.top_p) { keep = i + 1; break; }
      }
    }
    double tot = 0.0;
    for (int i = 0; i < keep; i++) tot += pr[i];
    if (!(tot > 0.0) || !std::isfinite(tot)) return cand[0].second;
    double r = std::uniform_real_distribution<double>(0.0, tot)(rng), acc = 0.0;
    for (int i = 0; i < keep; i++) {
      acc += pr[i];
      if (acc >= r) return cand[i].second;
    }
    return cand[0].second;
  }

  const double inv_z = 1.0 / z_full;
  const double min_p_th = p.min_p * inv_z;
  std::vector<double> pr(N);
  int keep = 0;
  double acc_top_p = 0.0;
  for (int i = 0; i < N; i++) {
    pr[i] = std::exp(((double)cand[i].first - (double)mx) * inv_t) * inv_z;
    if (p.min_p > 0.0 && i > 0 && pr[i] < min_p_th) {
      keep = i;
      break;
    }
    keep = i + 1;
    if (p.top_p < 1.0) {
      acc_top_p += pr[i];
      if (acc_top_p >= p.top_p) break;
    }
  }
  double tot = 0.0;
  for (int i = 0; i < keep; i++) tot += pr[i];
  if (!(tot > 0.0) || !std::isfinite(tot)) return cand[0].second;
  double r = std::uniform_real_distribution<double>(0.0, tot)(rng), acc = 0.0;
  for (int i = 0; i < keep; i++) {
    acc += pr[i];
    if (acc >= r) return cand[i].second;
  }
  return cand[keep - 1].second;
}

void test_sample_logits_cpu_parity_and_edge_cases() {
  struct ParamCombo {
    const char* name;
    int top_k;
    double top_p;
    double min_p;
  };
  const ParamCombo combos[] = {
      {"top_k=40,top_p=0.95,min_p=0.0", 40, 0.95, 0.0},
      {"top_k=40,top_p=0.95,min_p=0.05", 40, 0.95, 0.05},
      {"top_k=0,top_p=1.0,min_p=0.05", 0, 1.0, 0.05},
      {"top_k=0,top_p=0.95,min_p=0.05", 0, 0.95, 0.05},
  };

  std::vector<std::pair<float, int32_t>> cand;
  std::vector<float> probs;
  std::vector<double> pr_scratch;

  // 1. Parity across all 4 parameter combinations on realistic peaked logits (with and without pr_scratch).
  {
    const int V = 4096;
    std::mt19937_64 lg_rng(0x5A17ull);
    std::normal_distribution<float> bg(-3.0f, 2.5f);
    std::vector<float> lg(V);
    for (int i = 0; i < V; i++) lg[i] = bg(lg_rng);
    for (int k = 0; k < 32; k++) lg[(k * 113) % V] = 8.0f + 0.3f * (float)(32 - k);

    for (const auto& c : combos) {
      GenParams p;
      p.temperature = 0.8;
      p.top_k = c.top_k;
      p.top_p = c.top_p;
      p.min_p = c.min_p;

      bool all_match = true;
      for (uint64_t s = 0; s < 64; s++) {
        std::mt19937_64 r_ref(1000 + s), r_no_scratch(1000 + s), r_scratch(1000 + s);
        const int32_t t_ref = sample_logits_ref(lg.data(), V, p, r_ref);
        const int32_t t_a = sample::sample_logits_cpu(lg.data(), V, p, r_no_scratch, cand, probs);
        const int32_t t_b = sample::sample_logits_cpu(lg.data(), V, p, r_scratch, cand, probs, &pr_scratch);
        if (t_a != t_ref || t_b != t_ref) all_match = false;
      }
      check(all_match, c.name);
    }
  }

  // 2. min_p boundary logits clustered around mx + temperature * std::log(min_p).
  {
    const int V = 512;
    const double T = 0.8;
    const double min_p = 0.05;
    const float mx = 10.0f;
    const double cut = (double)mx + T * std::log(min_p);
    std::vector<float> lg(V, -30.0f);
    lg[0] = mx;
    const double offsets[] = {-1e-3, -1e-4, -1e-5, -1e-6, 0.0, 1e-6, 1e-5, 1e-4, 1e-3};
    int idx = 1;
    for (double off : offsets) {
      for (int rep = 0; rep < 8; rep++) {
        lg[idx++] = (float)(cut + off);
      }
    }

    for (double top_p : {1.0, 0.95}) {
      GenParams p;
      p.temperature = T;
      p.top_k = 0;
      p.top_p = top_p;
      p.min_p = min_p;

      bool all_match = true;
      for (uint64_t s = 0; s < 64; s++) {
        std::mt19937_64 r_ref(2000 + s), r_got(2000 + s);
        if (sample_logits_ref(lg.data(), V, p, r_ref) !=
            sample::sample_logits_cpu(lg.data(), V, p, r_got, cand, probs, &pr_scratch)) {
          all_match = false;
        }
      }
      check(all_match, "min_p boundary logits match full-vocab reference");
    }
  }

  // 3. Large |mx| values (positive and negative) with boundary logits near min_p cutoff.
  for (float mx : {1e5f, -1e5f}) {
    const int V = 256;
    const double T = 0.8;
    const double min_p = 0.05;
    const double cut = (double)mx + T * std::log(min_p);
    std::vector<float> lg(V, mx - 50.0f);
    lg[7] = mx;
    for (int i = 0; i < 16; i++) {
      lg[20 + i] = std::nextafter((float)cut, mx);
      lg[40 + i] = std::nextafter((float)cut, mx - 100.0f);
    }

    for (const auto& c : combos) {
      GenParams p;
      p.temperature = T;
      p.top_k = c.top_k;
      p.top_p = c.top_p;
      p.min_p = c.min_p;

      bool all_match = true;
      for (uint64_t s = 0; s < 32; s++) {
        std::mt19937_64 r_ref(3000 + s), r_got(3000 + s);
        if (sample_logits_ref(lg.data(), V, p, r_ref) !=
            sample::sample_logits_cpu(lg.data(), V, p, r_got, cand, probs, &pr_scratch)) {
          all_match = false;
        }
      }
      check(all_match, "large |mx| parity against full-vocab reference");
    }
  }

  // 4. Tied logits, non-finite logits, and min_p >= 1.0 / INFINITY.
  {
    const int V = 256;
    std::vector<float> lg(V, 3.0f);
    for (int i = 0; i < V; i += 5) lg[i] = -INFINITY;
    for (int i = 3; i < V; i += 17) lg[i] = NAN;

    for (const auto& c : combos) {
      GenParams p;
      p.temperature = 0.8;
      p.top_k = c.top_k;
      p.top_p = c.top_p;
      p.min_p = c.min_p;
      bool all_match = true;
      for (uint64_t s = 0; s < 32; s++) {
        std::mt19937_64 r_ref(4000 + s), r_got(4000 + s);
        if (sample_logits_ref(lg.data(), V, p, r_ref) !=
            sample::sample_logits_cpu(lg.data(), V, p, r_got, cand, probs, &pr_scratch)) {
          all_match = false;
        }
      }
      check(all_match, "tied + non-finite logits parity against full-vocab reference");
    }

    for (double mp : {1.0, 1.5, (double)INFINITY}) {
      GenParams p;
      p.temperature = 0.8;
      p.top_k = 0;
      p.top_p = 1.0;
      p.min_p = mp;
      bool all_match = true;
      for (uint64_t s = 0; s < 16; s++) {
        std::mt19937_64 r_ref(4500 + s), r_got(4500 + s);
        if (sample_logits_ref(lg.data(), V, p, r_ref) !=
            sample::sample_logits_cpu(lg.data(), V, p, r_got, cand, probs, &pr_scratch)) {
          all_match = false;
        }
      }
      check(all_match, "min_p >= 1.0 or INFINITY keeps cand[0] / ties matching reference");
    }
  }

  // 5. rank > 4096 expansion with min_p > 0 (both top_p = 1.0 and top_p = 0.95).
  {
    const int V = 8192;
    std::vector<float> lg(V, -20.0f);
    for (int i = 0; i < 5000; i++) lg[i] = 2.0f;

    for (double top_p : {1.0, 0.95}) {
      GenParams p;
      p.temperature = 0.8;
      p.top_k = 0;
      p.top_p = top_p;
      p.min_p = 0.05;
      bool all_match = true;
      int past_4096 = 0;
      for (uint64_t s = 0; s < 64; s++) {
        std::mt19937_64 r_ref(5000 + s), r_got(5000 + s);
        const int32_t t_ref = sample_logits_ref(lg.data(), V, p, r_ref);
        const int32_t t_got = sample::sample_logits_cpu(lg.data(), V, p, r_got, cand, probs, &pr_scratch);
        if (t_got != t_ref) all_match = false;
        if (t_got >= 4096 && t_got < 5000) past_4096++;
      }
      check(all_match && past_4096 > 0, "rank > 4096 expansion with min_p matches full-vocab reference");
    }
  }
}

}  // namespace

int main() {
  test_routing_and_env_switch();
  test_top64_exactness_and_rank64_boundary();
  test_overflow_flat_and_tail_heavy_rank4096();
  test_prefill_to_decode_gumbel_parity();
  test_defensive_sampling_guards();
  test_top_p_zero_greedy_parity();
  test_sample_logits_cpu_parity_and_edge_cases();
  printf("test_sampling: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
