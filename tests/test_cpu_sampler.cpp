// Unit and regression tests for ms::sample::CpuSampler: exact logit and token-sequence parity against
// reference penalties + exact full-vocab sample_logits_cpu(), sliding-window eviction, multi-request reuse,
// rank-4096 full-vocab expansion with penalties, and edge cases.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unordered_map>
#include <vector>

#include "sample/sampling.hpp"

using namespace ms;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::abort();                                                              \
    }                                                                            \
  } while (0)

namespace {

// Reference implementation: unoptimized sort+unique / unordered_map penalties + exact full-vocab sample_logits_cpu().
int32_t ref_sample(std::vector<float>& lg, const server::GenParams& p, const std::vector<int32_t>& hist,
                   const std::vector<int32_t>& gen, const std::vector<int32_t>& eog, std::mt19937_64& rng) {
  const int V = (int)lg.size();
  if (V <= 0) return 0;
  for (const auto& [id, b] : p.logit_bias) {
    if (id >= 0 && id < V) lg[id] += b;
  }
  if (p.ignore_eos) {
    for (int32_t e : eog) {
      if (e >= 0 && e < V) lg[e] = -INFINITY;
    }
  }
  if (p.repetition_penalty != 1.0 && p.repeat_last_n != 0) {
    const size_t n = p.repeat_last_n < 0 ? hist.size() : std::min(hist.size(), (size_t)p.repeat_last_n);
    std::vector<int32_t> seen(hist.end() - n, hist.end());
    std::sort(seen.begin(), seen.end());
    seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
    for (int32_t id : seen) {
      if (id >= 0 && id < V) {
        lg[id] = lg[id] > 0 ? lg[id] / (float)p.repetition_penalty : lg[id] * (float)p.repetition_penalty;
      }
    }
  }
  if (p.presence_penalty != 0.0 || p.frequency_penalty != 0.0) {
    std::unordered_map<int32_t, int> cnt;
    for (int32_t id : gen) cnt[id]++;
    for (const auto& [id, c] : cnt) {
      if (id >= 0 && id < V) lg[id] -= (float)(p.frequency_penalty * c + p.presence_penalty);
    }
  }

  std::vector<std::pair<float, int32_t>> cand;
  std::vector<float> probs;
  return sample::sample_logits_cpu(lg.data(), V, p, rng, cand, probs);
}

bool logits_equal_exact(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); i++) {
    if (std::isnan(a[i]) && std::isnan(b[i])) continue;
    if (a[i] != b[i]) return false;
  }
  return true;
}

// Generate realistic peaked logits (a few high-probability tokens + noisy background with +/- values).
std::vector<float> make_logits(int V, std::mt19937_64& gen_rng) {
  std::normal_distribution<float> bg(-2.0f, 3.0f);
  std::vector<float> lg(V);
  for (int i = 0; i < V; i++) lg[i] = bg(gen_rng);
  // Add a realistic peak of ~24 elevated tokens.
  for (int k = 0; k < 24 && k < V; k++) {
    int id = (int)(gen_rng() % (uint64_t)V);
    lg[id] = 6.0f + 0.35f * (float)(24 - k);
  }
  return lg;
}

void verify_sequence(const char* name, int V, const std::vector<int32_t>& prompt, const server::GenParams& p,
                     const std::vector<int32_t>& eog, int steps, uint64_t seed) {
  sample::CpuSampler sampler(V, eog);
  std::vector<int32_t> hist = prompt;
  std::vector<int32_t> gen;
  sampler.begin_request(hist, p);

  std::mt19937_64 rng_ref(seed);
  std::mt19937_64 rng_got(seed);
  std::mt19937_64 logit_rng(seed ^ 0xA5A5A5A55A5A5A5Aull);

  for (int s = 0; s < steps; s++) {
    std::vector<float> lg_ref = make_logits(V, logit_rng);
    // Ensure an EOG token occasionally has the highest logit when testing ignore_eos.
    if (p.ignore_eos && !eog.empty() && (s % 3 == 0)) {
      int32_t e = eog[(size_t)s % eog.size()];
      if (e >= 0 && e < V) lg_ref[e] = 50.0f;
    }
    std::vector<float> lg_got = lg_ref;

    const int32_t tok_ref = ref_sample(lg_ref, p, hist, gen, eog, rng_ref);
    const int32_t tok_got = sampler.sample(lg_got, p, rng_got);

    if (!logits_equal_exact(lg_got, lg_ref)) {
      fprintf(stderr, "[%s] step %d: modified logits mismatch\n", name, s);
      CHECK(false);
    }
    if (tok_got != tok_ref) {
      fprintf(stderr, "[%s] step %d: sampled token mismatch (got=%d, ref=%d)\n", name, s, tok_got, tok_ref);
      CHECK(false);
    }
    if (p.ignore_eos) {
      for (int32_t e : eog) CHECK(tok_got != e);
    }

    int32_t evicted = -1;
    if (p.repeat_last_n > 0 && hist.size() >= (size_t)p.repeat_last_n) {
      evicted = hist[hist.size() - (size_t)p.repeat_last_n];
    }
    hist.push_back(tok_got);
    gen.push_back(tok_got);
    sampler.observe_token(tok_got, evicted);
  }
}

void test_penalties_and_sampling_modes() {
  const int V = 2048;
  const std::vector<int32_t> eog = {0, 1, 2047};
  std::mt19937_64 prng(42);
  std::vector<int32_t> prompt(120);
  for (auto& t : prompt) t = (int32_t)(prng() % (uint64_t)V);

  // 1. repetition_penalty with repeat_last_n = -1, 0, 64, 8 (and < 1.0)
  for (int rln : {-1, 0, 64, 8}) {
    server::GenParams p;
    p.temperature = 0.8;
    p.top_p = 0.95;
    p.repetition_penalty = 1.15;
    p.repeat_last_n = rln;
    verify_sequence("rep_penalty", V, prompt, p, eog, 40, 100 + (uint64_t)(rln + 10));
  }
  {
    server::GenParams p;
    p.temperature = 0.8;
    p.top_p = 0.9;
    p.repetition_penalty = 0.85;
    p.repeat_last_n = 32;
    verify_sequence("rep_penalty_lt1", V, prompt, p, eog, 30, 201);
  }

  // 2. presence_penalty & frequency_penalty
  {
    server::GenParams p;
    p.temperature = 0.7;
    p.top_p = 0.9;
    p.presence_penalty = 0.6;
    p.frequency_penalty = 0.35;
    verify_sequence("pres_freq_penalty", V, prompt, p, eog, 40, 301);
  }

  // 3. logit_bias (including out-of-range IDs) & ignore_eos
  {
    server::GenParams p;
    p.temperature = 0.9;
    p.top_p = 0.92;
    p.ignore_eos = true;
    p.logit_bias = {{-5, 10.0f}, {7, 8.5f}, {42, -12.0f}, {V, 10.0f}, {V + 99, -5.0f}};
    verify_sequence("bias_ignore_eos", V, prompt, p, eog, 30, 401);
  }

  // 4. min_p alone (top_p = 1.0 -> min_p pre-filter path)
  {
    server::GenParams p;
    p.temperature = 0.85;
    p.top_p = 1.0;
    p.top_k = 0;
    p.min_p = 0.05;
    p.repetition_penalty = 1.1;
    p.repeat_last_n = 64;
    verify_sequence("min_p_only", V, prompt, p, eog, 40, 501);
  }

  // 5. Combined min_p > 0 and top_p < 1.0 (must preserve z normalization via -20*T floor)
  {
    server::GenParams p;
    p.temperature = 0.9;
    p.top_p = 0.85;
    p.top_k = 0;
    p.min_p = 0.05;
    p.repetition_penalty = 1.1;
    p.presence_penalty = 0.2;
    p.frequency_penalty = 0.1;
    verify_sequence("min_p_and_top_p", V, prompt, p, eog, 40, 601);
  }

  // 6. top_k <= 256 (partial_sort path) and top_k > 256 (nth_element + sort path)
  {
    server::GenParams p;
    p.temperature = 0.8;
    p.top_k = 32;
    p.top_p = 0.95;
    verify_sequence("top_k_32", V, prompt, p, eog, 30, 701);
  }
  {
    server::GenParams p;
    p.temperature = 0.8;
    p.top_k = 512;
    p.top_p = 0.95;
    p.min_p = 0.02;
    verify_sequence("top_k_512", V, prompt, p, eog, 30, 702);
  }

  // 7. Greedy modes (temperature <= 0.0, top_k == 1)
  {
    server::GenParams p;
    p.temperature = 0.0;
    p.repetition_penalty = 1.2;
    p.presence_penalty = 0.5;
    p.frequency_penalty = 0.2;
    p.ignore_eos = true;
    verify_sequence("greedy_temp0", V, prompt, p, eog, 30, 801);
  }
  {
    server::GenParams p;
    p.temperature = 0.9;
    p.top_k = 1;
    p.repetition_penalty = 1.2;
    verify_sequence("greedy_topk1", V, prompt, p, eog, 30, 802);
  }

  // 8. Untruncated softmax (top_k = 0, top_p = 1.0, min_p = 0.0)
  {
    server::GenParams p;
    p.temperature = 0.75;
    p.top_k = 0;
    p.top_p = 1.0;
    p.min_p = 0.0;
    p.repetition_penalty = 1.1;
    verify_sequence("untruncated_softmax", V, prompt, p, eog, 20, 901);
  }

  // 9. Large vocabulary (DeepSeek-V4.1-Flash V = 129280) with all penalties active
  {
    const int V_large = 129280;
    std::vector<int32_t> large_prompt(512);
    for (auto& t : large_prompt) t = (int32_t)(prng() % (uint64_t)V_large);
    server::GenParams p;
    p.temperature = 0.8;
    p.top_p = 0.95;
    p.min_p = 0.05;
    p.repetition_penalty = 1.1;
    p.repeat_last_n = -1;
    p.presence_penalty = 0.2;
    p.frequency_penalty = 0.15;
    p.ignore_eos = true;
    p.logit_bias = {{100, 1.5f}, {200, -3.0f}};
    verify_sequence("large_vocab_129280", V_large, large_prompt, p, {0, 1, 2}, 16, 1001);
  }
}

void test_sliding_window_eviction() {
  const int V = 64;
  sample::CpuSampler sampler(V, {});

  server::GenParams p;
  p.temperature = 0.0;  // greedy so we can inspect exact logits
  p.repetition_penalty = 2.0;
  p.repeat_last_n = 4;

  // Case A: evicted_rep_tok == tok (count == 1 in window). Must not double-insert or drop from rep_active_.
  {
    std::vector<int32_t> hist = {10, 20, 30, 40};
    sampler.begin_request(hist, p);

    auto check_penalized_set = [&](const std::vector<int32_t>& expected_active) {
      std::vector<float> lg(V, 4.0f);
      std::mt19937_64 rng(1);
      sampler.sample(lg, p, rng);
      for (int id = 0; id < V; id++) {
        const bool in_set = std::find(expected_active.begin(), expected_active.end(), id) != expected_active.end();
        const float want = in_set ? 2.0f : 4.0f;  // 4.0 / 2.0 == 2.0 (if double-applied it would be 1.0!)
        CHECK(lg[id] == want);
      }
    };

    check_penalized_set({10, 20, 30, 40});

    // Evict 10 and emit 10 -> window becomes [20, 30, 40, 10]
    sampler.observe_token(10, 10);
    check_penalized_set({10, 20, 30, 40});

    // Evict 20 and emit 20 -> window becomes [30, 40, 10, 20]
    sampler.observe_token(20, 20);
    check_penalized_set({10, 20, 30, 40});

    // Evict 30 (middle of rep_active_) and emit 50 -> window becomes [40, 10, 20, 50]
    sampler.observe_token(50, 30);
    check_penalized_set({10, 20, 40, 50});

    // Evict 40 and emit 50 (duplicate of existing active) -> window becomes [10, 20, 50, 50]
    sampler.observe_token(50, 40);
    check_penalized_set({10, 20, 50});

    // Evict 10 (first in rep_active_) and emit 60 -> window becomes [20, 50, 50, 60]
    sampler.observe_token(60, 10);
    check_penalized_set({20, 50, 60});

    // Evict 20 and emit 60 -> window becomes [50, 50, 60, 60]
    sampler.observe_token(60, 20);
    check_penalized_set({50, 60});

    // Evict 50 (count 2 -> 1, must stay active!) and emit 61 -> window becomes [50, 60, 60, 61]
    sampler.observe_token(61, 50);
    check_penalized_set({50, 60, 61});

    // Evict 50 (count 1 -> 0, removed) and emit 62 -> window becomes [60, 60, 61, 62]
    sampler.observe_token(62, 50);
    check_penalized_set({60, 61, 62});
  }

  // Case B: single unique token in window evicted to 0 (swap-and-pop when pos == back).
  {
    std::vector<int32_t> hist = {5, 5, 5, 5};
    sampler.begin_request(hist, p);
    sampler.observe_token(5, 5);  // still all 5s
    sampler.observe_token(6, 5);  // [5, 5, 5, 6]
    sampler.observe_token(6, 5);  // [5, 5, 6, 6]
    sampler.observe_token(6, 5);  // [5, 6, 6, 6]
    sampler.observe_token(6, 5);  // [6, 6, 6, 6] -> 5 removed
    std::vector<float> lg(V, 4.0f);
    std::mt19937_64 rng(2);
    sampler.sample(lg, p, rng);
    CHECK(lg[5] == 4.0f);
    CHECK(lg[6] == 2.0f);
  }
}

void test_multi_request_reuse() {
  const int V = 256;
  sample::CpuSampler sampler(V, {0});
  std::mt19937_64 rng(99);

  // Request 1: heavy penalties on prompt + generated tokens.
  {
    server::GenParams p;
    p.temperature = 0.0;
    p.repetition_penalty = 3.0;
    p.repeat_last_n = -1;
    p.presence_penalty = 5.0;
    p.frequency_penalty = 2.0;
    sampler.begin_request({1, 2, 3, 4}, p);
    sampler.observe_token(10, -1);
    sampler.observe_token(10, -1);
    sampler.observe_token(20, -1);
    std::vector<float> lg(V, 9.0f);
    sampler.sample(lg, p, rng);
    CHECK(lg[1] == 3.0f);
    CHECK(lg[10] == 3.0f - (2.0f * 2 + 5.0f));
    CHECK(lg[20] == 3.0f - (2.0f * 1 + 5.0f));
  }

  // Request 2: no penalties -> zero stale state from Request 1.
  {
    server::GenParams p;
    p.temperature = 0.0;
    sampler.begin_request({1, 2, 3, 4}, p);
    std::vector<float> lg(V, 9.0f);
    sampler.sample(lg, p, rng);
    for (int i = 0; i < V; i++) CHECK(lg[i] == 9.0f);
  }

  // Request 3: penalties active again on a disjoint prompt -> old tokens (1,2,3,4,10,20) must NOT be penalized.
  {
    server::GenParams p;
    p.temperature = 0.0;
    p.repetition_penalty = 2.0;
    p.repeat_last_n = 8;
    p.presence_penalty = 1.5;
    p.frequency_penalty = 0.5;
    sampler.begin_request({50, 51}, p);
    sampler.observe_token(52, -1);
    std::vector<float> lg(V, 8.0f);
    sampler.sample(lg, p, rng);
    CHECK(lg[1] == 8.0f);
    CHECK(lg[10] == 8.0f);
    CHECK(lg[20] == 8.0f);
    CHECK(lg[50] == 4.0f);
    CHECK(lg[51] == 4.0f);
    CHECK(lg[52] == 4.0f - (0.5f + 1.5f));
  }

  // Request 4: empty prompt -> zero stale state.
  {
    server::GenParams p;
    p.temperature = 0.0;
    p.repetition_penalty = 2.0;
    p.repeat_last_n = 4;
    p.presence_penalty = 1.0;
    sampler.begin_request({}, p);
    std::vector<float> lg(V, 6.0f);
    sampler.sample(lg, p, rng);
    for (int i = 0; i < V; i++) CHECK(lg[i] == 6.0f);
  }
}

void test_edge_cases() {
  const int V = 128;

  // 1. Out-of-range token IDs in prompt, observe_token, logit_bias, and eog.
  {
    sample::CpuSampler sampler(V, {-1, 0, V, V + 10});
    server::GenParams p;
    p.temperature = 0.8;
    p.top_p = 0.9;
    p.ignore_eos = true;
    p.repetition_penalty = 1.2;
    p.repeat_last_n = 4;
    p.presence_penalty = 0.5;
    p.frequency_penalty = 0.2;
    p.logit_bias = {{-3, 5.0f}, {V, 5.0f}, {5, 1.0f}};

    std::vector<int32_t> hist = {-1, V, 10, V + 5};
    sampler.begin_request(hist, p);
    sampler.observe_token(-2, -1);
    sampler.observe_token(V + 1, V);
    sampler.observe_token(12, 10);

    std::vector<float> lg_ref(V, 2.0f);
    std::vector<float> lg_got = lg_ref;
    hist.push_back(-2);
    hist.push_back(V + 1);
    hist.push_back(12);
    std::vector<int32_t> gen = {-2, V + 1, 12};
    std::mt19937_64 r1(77), r2(77);
    int32_t t_ref = ref_sample(lg_ref, p, hist, gen, {-1, 0, V, V + 10}, r1);
    int32_t t_got = sampler.sample(lg_got, p, r2);
    CHECK(logits_equal_exact(lg_got, lg_ref));
    CHECK(t_got == t_ref);
  }

  // 2. All -INFINITY or NaN logits: must not crash and must return best (0).
  {
    sample::CpuSampler sampler(V, {});
    server::GenParams p;
    p.temperature = 0.8;
    p.top_p = 0.9;
    p.min_p = 0.05;
    sampler.begin_request({}, p);
    std::mt19937_64 rng(12);

    std::vector<float> all_ninf(V, -INFINITY);
    CHECK(sampler.sample(all_ninf, p, rng) == 0);

    std::vector<float> all_nan(V, NAN);
    CHECK(sampler.sample(all_nan, p, rng) == 0);

    std::vector<float> all_pinf(V, INFINITY);
    CHECK(sampler.sample(all_pinf, p, rng) == 0);
  }

  // 3. min_p > 1.0 triggers pre-filter empty fallback to all finite logits.
  {
    sample::CpuSampler sampler(V, {});
    server::GenParams p;
    p.temperature = 0.8;
    p.top_p = 1.0;
    p.min_p = 1.5;
    sampler.begin_request({}, p);

    std::mt19937_64 r1(33), r2(33), lg_rng(44);
    std::vector<float> lg_ref = make_logits(V, lg_rng);
    std::vector<float> lg_got = lg_ref;
    int32_t t_ref = ref_sample(lg_ref, p, {}, {}, {}, r1);
    int32_t t_got = sampler.sample(lg_got, p, r2);
    CHECK(t_got == t_ref);
  }

  // 4. Tied logits: deterministic tie-breaker on lower token ID.
  {
    sample::CpuSampler sampler(V, {});
    server::GenParams p;
    p.temperature = 0.8;
    p.top_k = 16;
    sampler.begin_request({}, p);
    std::vector<float> lg_ref(V, 1.5f);
    std::vector<float> lg_got = lg_ref;
    std::mt19937_64 r1(55), r2(55);
    int32_t t_ref = ref_sample(lg_ref, p, {}, {}, {}, r1);
    int32_t t_got = sampler.sample(lg_got, p, r2);
    CHECK(t_got == t_ref);
    CHECK(t_got >= 0 && t_got < 16);
  }

  // 5. Extreme repetition_penalty (underflows to 0.0f or overflows to +INFINITY) with ignore_eos:
  //    must not produce NaN or +INFINITY logits, and must keep EOG logits at -INFINITY.
  for (double extreme_rp : {1e-50, 1e39}) {
    sample::CpuSampler sampler(V, {0});
    server::GenParams p;
    p.temperature = 0.0;
    p.ignore_eos = true;
    p.repetition_penalty = extreme_rp;
    p.repeat_last_n = 16;
    sampler.begin_request({0, 1, 2, 3}, p);

    std::vector<float> lg(V, -1.0f);
    lg[0] = 5.0f;   // EOG token -> ignore_eos sets to -INFINITY
    lg[1] = 2.0f;   // positive seen token
    lg[2] = 0.0f;   // zero seen token
    lg[3] = -2.0f;  // negative seen token
    lg[4] = 3.0f;   // unseen highest token

    std::mt19937_64 rng(66);
    int32_t tok = sampler.sample(lg, p, rng);
    CHECK(std::isinf(lg[0]) && lg[0] < 0.0f);
    CHECK(std::isfinite(lg[1]) && lg[1] == 2.0f);
    CHECK(std::isfinite(lg[2]) && lg[2] == 0.0f);
    CHECK(std::isfinite(lg[3]) && lg[3] == -2.0f);
    CHECK(tok == 4);
  }

  // 6. Normal repetition_penalty with ignore_eos and EOG in rep_active_: EOG must stay -INFINITY.
  {
    sample::CpuSampler sampler(V, {0});
    server::GenParams p;
    p.temperature = 0.0;
    p.ignore_eos = true;
    p.repetition_penalty = 1.5;
    p.repeat_last_n = 16;
    sampler.begin_request({0, 1}, p);

    std::vector<float> lg(V, -1.0f);
    lg[0] = 5.0f;
    lg[1] = 3.0f;
    lg[2] = 2.5f;

    std::mt19937_64 rng(67);
    int32_t tok = sampler.sample(lg, p, rng);
    CHECK(std::isinf(lg[0]) && lg[0] < 0.0f);
    CHECK(lg[1] == 2.0f);
    CHECK(tok == 2);
  }

  // 7. sample_logits_cpu when lg[0] is NaN: must select max non-NaN logit instead of locking to token 0.
  {
    std::vector<float> lg(V, -2.0f);
    lg[0] = NAN;
    lg[1] = -INFINITY;
    lg[5] = 4.25f;
    lg[9] = NAN;

    std::vector<std::pair<float, int32_t>> cand;
    std::vector<float> probs;
    std::mt19937_64 rng(68);

    // Greedy
    server::GenParams p_greedy;
    p_greedy.temperature = 0.0;
    CHECK(sample::sample_logits_cpu(lg.data(), V, p_greedy, rng, cand, probs) == 5);

    // Stochastic (untruncated and truncated)
    server::GenParams p_stoch;
    p_stoch.temperature = 0.8;
    p_stoch.top_p = 1.0;
    p_stoch.top_k = 0;
    for (int i = 0; i < 16; i++) {
      int32_t tok = sample::sample_logits_cpu(lg.data(), V, p_stoch, rng, cand, probs);
      CHECK(tok != 0 && tok != 1 && tok != 9);
    }

    p_stoch.top_k = 4;
    p_stoch.top_p = 0.9;
    for (int i = 0; i < 16; i++) {
      int32_t tok = sample::sample_logits_cpu(lg.data(), V, p_stoch, rng, cand, probs);
      CHECK(tok != 0 && tok != 1 && tok != 9);
    }
  }
}

void test_full_vocab_exact_expansion_with_penalties() {
  // Verify CpuSampler preserves exact full-vocab Z_full normalization and rank > 4096 expansion
  // (no legacy K = min(4096, V) cap and no mx - 20*T floor approximation).
  {
    const int V = 10000;
    sample::CpuSampler sampler(V, {});
    server::GenParams p;
    p.temperature = 1.0;
    p.top_p = 0.9;
    p.top_k = 0;
    p.repetition_penalty = 1.2;
    p.repeat_last_n = 32;
    p.presence_penalty = 0.3;
    p.frequency_penalty = 0.1;

    std::vector<int32_t> hist = {0, 1, 2, 3, 4};
    std::vector<int32_t> gen;
    sampler.begin_request(hist, p);

    std::mt19937_64 r_ref(2026), r_got(2026);
    int past_4096 = 0;
    for (int s = 0; s < 200; s++) {
      std::vector<float> lg_ref(V, 0.0f);
      std::vector<float> lg_got = lg_ref;
      const int32_t t_ref = ref_sample(lg_ref, p, hist, gen, {}, r_ref);
      const int32_t t_got = sampler.sample(lg_got, p, r_got);
      CHECK(logits_equal_exact(lg_got, lg_ref));
      CHECK(t_got == t_ref);
      if (t_got >= 4096) past_4096++;

      int32_t evicted = (hist.size() >= (size_t)p.repeat_last_n)
                            ? hist[hist.size() - (size_t)p.repeat_last_n]
                            : -1;
      hist.push_back(t_got);
      gen.push_back(t_got);
      sampler.observe_token(t_got, evicted);
    }
    CHECK(past_4096 > 60);
  }

  // Tail-heavy plateau of 5000 tokens with min_p = 0.5 and active penalties: must expand past 4096.
  {
    const int V = 12000;
    sample::CpuSampler sampler(V, {});
    server::GenParams p;
    p.temperature = 1.0;
    p.min_p = 0.5;
    p.top_p = 1.0;
    p.top_k = 0;
    p.repetition_penalty = 1.1;
    p.repeat_last_n = -1;

    std::vector<int32_t> hist = {10, 20, 30};
    sampler.begin_request(hist, p);
    std::mt19937_64 r_ref(3030), r_got(3030);
    int past_4096 = 0;
    int tail_hits = 0;
    for (int s = 0; s < 300; s++) {
      std::vector<float> lg_ref(V, -10.0f);
      for (int i = 0; i < 5000; i++) lg_ref[i] = 2.0f;
      std::vector<float> lg_got = lg_ref;
      const int32_t t_ref = ref_sample(lg_ref, p, hist, {}, {}, r_ref);
      const int32_t t_got = sampler.sample(lg_got, p, r_got);
      CHECK(logits_equal_exact(lg_got, lg_ref));
      CHECK(t_got == t_ref);
      if (t_got >= 4096 && t_got < 5000) past_4096++;
      if (t_got >= 5000) tail_hits++;
    }
    CHECK(past_4096 > 20 && tail_hits == 0);
  }
}

// Independent unoptimized full-vocabulary reference sampler (no logit-space pre-filtering, always computes z_full).
int32_t ref_sample_logits_unopt(const float* lg, int vocab, const server::GenParams& p, std::mt19937_64& rng) {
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

void test_unoptimized_reference_parity() {
  struct Combo {
    int top_k;
    double top_p;
    double min_p;
  };
  const Combo combos[] = {
      {40, 0.95, 0.00},
      {40, 0.95, 0.05},
      {0, 1.00, 0.05},
      {0, 0.95, 0.05},
  };

  // Reuse a single CpuSampler across different sizes/modes to exercise pr_ scratch reuse.
  const int V = 6000;
  sample::CpuSampler sampler(V, {0, 1});
  std::mt19937_64 lg_rng(0xC0FFEEull);
  const std::vector<float> base_lg = make_logits(V, lg_rng);

  for (const auto& c : combos) {
    server::GenParams p;
    p.temperature = 0.8;
    p.top_k = c.top_k;
    p.top_p = c.top_p;
    p.min_p = c.min_p;
    sampler.begin_request({10, 20, 30}, p);

    for (uint64_t s = 0; s < 50; s++) {
      std::mt19937_64 r_ref(7000 + s), r_got(7000 + s);
      const int32_t t_ref = ref_sample_logits_unopt(base_lg.data(), V, p, r_ref);
      const int32_t t_got = sampler.sample_logits(base_lg.data(), V, p, r_got);
      CHECK(t_got == t_ref);
    }
  }

  // Test rank > 4096 expansion followed by small top_k on the same CpuSampler instance (pr_ shrink/reuse).
  {
    std::vector<float> plateau(V, -25.0f);
    for (int i = 0; i < 4500; i++) plateau[i] = 4.0f;

    server::GenParams p_big;
    p_big.temperature = 0.8;
    p_big.top_k = 0;
    p_big.top_p = 1.0;
    p_big.min_p = 0.05;
    for (uint64_t s = 0; s < 20; s++) {
      std::mt19937_64 r_ref(8000 + s), r_got(8000 + s);
      CHECK(sampler.sample_logits(plateau.data(), V, p_big, r_got) ==
            ref_sample_logits_unopt(plateau.data(), V, p_big, r_ref));
    }

    server::GenParams p_small;
    p_small.temperature = 0.8;
    p_small.top_k = 16;
    p_small.top_p = 0.95;
    p_small.min_p = 0.05;
    for (uint64_t s = 0; s < 20; s++) {
      std::mt19937_64 r_ref(8100 + s), r_got(8100 + s);
      CHECK(sampler.sample_logits(base_lg.data(), V, p_small, r_got) ==
            ref_sample_logits_unopt(base_lg.data(), V, p_small, r_ref));
    }
  }

  // Test min_p boundary + large |mx| + non-finite logits through CpuSampler::sample with penalties.
  {
    server::GenParams p;
    p.temperature = 0.8;
    p.top_k = 0;
    p.top_p = 0.95;
    p.min_p = 0.05;
    p.repetition_penalty = 1.1;
    p.repeat_last_n = 16;
    p.ignore_eos = true;
    sampler.begin_request({5, 6, 7}, p);

    const float mx = 5e4f;
    const double cut = (double)mx + p.temperature * std::log(p.min_p);
    std::vector<float> lg(V, mx - 40.0f);
    lg[0] = mx + 10.0f;  // EOG token -> becomes -INFINITY after apply_penalties
    lg[2] = mx;
    lg[3] = (float)(cut + 1e-4);
    lg[4] = (float)(cut - 1e-4);
    lg[8] = NAN;
    lg[9] = -INFINITY;

    std::vector<float> lg_pen = lg;
    sampler.apply_penalties(lg_pen.data(), V, p);
    for (uint64_t s = 0; s < 25; s++) {
      std::vector<float> lg_copy = lg;
      std::mt19937_64 r_ref(9000 + s), r_got(9000 + s);
      const int32_t t_ref = ref_sample_logits_unopt(lg_pen.data(), V, p, r_ref);
      const int32_t t_got = sampler.sample(lg_copy, p, r_got);
      CHECK(t_got == t_ref);
      CHECK(t_got != 0);
    }
  }
}

}  // namespace

int main() {
  test_penalties_and_sampling_modes();
  test_sliding_window_eviction();
  test_multi_request_reuse();
  test_edge_cases();
  test_full_vocab_exact_expansion_with_penalties();
  test_unoptimized_reference_parity();
  printf("test_cpu_sampler: all checks OK\n");
  return 0;
}
