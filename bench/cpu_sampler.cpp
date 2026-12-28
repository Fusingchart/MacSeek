// Microbenchmark comparing the baseline ModelBackend::sample path against ms::sample::CpuSampler
// at DeepSeek-V4.1-Flash vocabulary size (V = 129280) across 1K..128K history lengths and a 2048-token decode run.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <unordered_map>
#include <vector>

#include "core/timer.hpp"
#include "model/config.hpp"
#include "sample/cpu_sampler.hpp"

using namespace ms;

namespace {

struct BaselineSampler {
  std::vector<int32_t> eog;
  std::vector<std::pair<float, int32_t>> cand;
  std::vector<float> probs;

  int32_t sample(std::vector<float>& lg, const server::GenParams& p, const std::vector<int32_t>& hist,
                 const std::vector<int32_t>& gen, std::mt19937_64& rng) {
    const int V = (int)lg.size();
    for (const auto& [id, b] : p.logit_bias) if (id >= 0 && id < V) lg[id] += b;
    if (p.ignore_eos) for (int32_t e : eog) if (e >= 0 && e < V) lg[e] = -INFINITY;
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
    int best = 0;
    for (int i = 1; i < V; i++) if (lg[i] > lg[best]) best = i;
    if (p.temperature <= 0.0 || p.top_k == 1) return best;
    const float inv_t = 1.0f / (float)p.temperature;
    const float mx = lg[best];
    const bool truncate = p.top_k > 0 || p.top_p < 1.0 || p.min_p > 0.0;
    cand.clear();
    if (!truncate) {
      probs.resize(V);
      double z = 0;
      for (int i = 0; i < V; i++) { probs[i] = std::exp((lg[i] - mx) * inv_t); z += probs[i]; }
      double r = std::uniform_real_distribution<double>(0, z)(rng), acc = 0;
      for (int i = 0; i < V; i++) { acc += probs[i]; if (acc >= r) return i; }
      return best;
    }
    int K = p.top_k > 0 ? std::min(p.top_k, V) : std::min(4096, V);
    cand.reserve(V);
    for (int i = 0; i < V; i++) if (std::isfinite(lg[i])) cand.push_back({lg[i], i});
    K = std::min<int>(K, (int)cand.size());
    if (K <= 0) return best;
    std::partial_sort(cand.begin(), cand.begin() + K, cand.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    cand.resize(K);
    std::vector<double> pr(K);
    double z = 0;
    for (int i = 0; i < K; i++) { pr[i] = std::exp((cand[i].first - mx) * inv_t); z += pr[i]; }
    for (auto& x : pr) x /= z;
    int keep = K;
    if (p.min_p > 0.0) {
      const double th = p.min_p * pr[0];
      for (int i = 1; i < keep; i++) if (pr[i] < th) { keep = i; break; }
    }
    if (p.top_p < 1.0) {
      double acc = 0;
      for (int i = 0; i < keep; i++) { acc += pr[i]; if (acc >= p.top_p) { keep = i + 1; break; } }
    }
    double tot = 0;
    for (int i = 0; i < keep; i++) tot += pr[i];
    double r = std::uniform_real_distribution<double>(0, tot)(rng), acc = 0;
    for (int i = 0; i < keep; i++) { acc += pr[i]; if (acc >= r) return cand[i].second; }
    return cand[0].second;
  }
};

std::vector<float> make_synth_logits(int V, uint64_t seed) {
  std::mt19937_64 g(seed);
  std::normal_distribution<float> dist(-3.0f, 2.5f);
  std::vector<float> lg(V);
  for (int i = 0; i < V; i++) lg[i] = dist(g);
  for (int k = 0; k < 32; k++) {
    int id = (int)(g() % (uint64_t)V);
    lg[id] = 8.0f + 0.3f * (float)(32 - k);
  }
  return lg;
}

std::vector<int32_t> make_synth_history(int V, size_t n, uint64_t seed) {
  std::mt19937_64 g(seed);
  std::vector<int32_t> h(n);
  // Zipf-like skew: ~80% of tokens from a 4096-token working set, ~20% uniform over V.
  for (size_t i = 0; i < n; i++) {
    h[i] = (g() % 5 != 0) ? (int32_t)(g() % 4096) : (int32_t)(g() % (uint64_t)V);
  }
  return h;
}

}  // namespace

int main() {
  const ds41::Config cfg;
  const int V = cfg.vocab;
  const std::vector<float> base_logits = make_synth_logits(V, 0x12345678ull);
  const std::vector<int32_t> eog = {0, 1, 2};

  server::GenParams p;
  p.temperature = 0.8;
  p.top_p = 0.95;
  p.min_p = 0.05;
  p.repetition_penalty = 1.1;
  p.repeat_last_n = -1;
  p.presence_penalty = 0.2;
  p.frequency_penalty = 0.2;

  printf("CPU sampler benchmark (V = %d, temp=%.2f, top_p=%.2f, min_p=%.2f, rep=%.2f, pres=%.2f, freq=%.2f)\n\n",
         V, p.temperature, p.top_p, p.min_p, p.repetition_penalty, p.presence_penalty, p.frequency_penalty);

  printf("%-10s %-14s %-14s %-14s %-10s\n", "history", "repeat_last_n", "baseline (ms)", "CpuSampler (ms)", "speedup");
  printf("------------------------------------------------------------------\n");

  BaselineSampler base{eog, {}, {}};
  sample::CpuSampler opt(V, eog);

  const int iters = 64;
  volatile int64_t sink = 0;

  for (size_t hlen : {size_t(1024), size_t(8192), size_t(32768), size_t(65536), size_t(131072)}) {
    auto hist = make_synth_history(V, hlen, 0xBEEFull + hlen);
    auto gen = make_synth_history(V, 512, 0xCAFEull + hlen);

    std::vector<float> lg(V);
    std::mt19937_64 rng1(7), rng2(7);

    // Warmup
    lg = base_logits;
    sink += base.sample(lg, p, hist, gen, rng1);
    opt.begin_request(hist, p);
    for (int32_t t : gen) opt.observe_token(t, -1);
    lg = base_logits;
    sink += opt.sample(lg, p, rng2);

    Timer tb;
    for (int i = 0; i < iters; i++) {
      lg = base_logits;
      sink += base.sample(lg, p, hist, gen, rng1);
    }
    const double base_ms = tb.ms() / iters;

    Timer to;
    for (int i = 0; i < iters; i++) {
      lg = base_logits;
      sink += opt.sample(lg, p, rng2);
    }
    const double opt_ms = to.ms() / iters;

    printf("%-10zu %-14d %-14.3f %-14.3f %.2fx\n", hlen, p.repeat_last_n, base_ms, opt_ms, base_ms / opt_ms);
  }

  // Also test repeat_last_n = 64 at 64K history
  {
    server::GenParams p64 = p;
    p64.repeat_last_n = 64;
    const size_t hlen = 65536;
    auto hist = make_synth_history(V, hlen, 0x1111ull);
    auto gen = make_synth_history(V, 512, 0x2222ull);
    std::vector<float> lg(V);
    std::mt19937_64 rng1(9), rng2(9);

    opt.begin_request(hist, p64);
    for (int32_t t : gen) opt.observe_token(t, -1);

    Timer tb;
    for (int i = 0; i < iters; i++) {
      lg = base_logits;
      sink += base.sample(lg, p64, hist, gen, rng1);
    }
    const double base_ms = tb.ms() / iters;

    Timer to;
    for (int i = 0; i < iters; i++) {
      lg = base_logits;
      sink += opt.sample(lg, p64, rng2);
    }
    const double opt_ms = to.ms() / iters;

    printf("%-10zu %-14d %-14.3f %-14.3f %.2fx\n", hlen, p64.repeat_last_n, base_ms, opt_ms, base_ms / opt_ms);
  }

  // 2048-token cumulative decode run at 64K prompt (includes begin_request + 2048 sample + observe_token calls)
  {
    const size_t prompt_len = 65536;
    const int decode_tokens = 2048;
    const auto prompt = make_synth_history(V, prompt_len, 0x9999ull);
    std::vector<float> lg(V);

    std::vector<int32_t> hist_b = prompt;
    std::vector<int32_t> gen_b;
    gen_b.reserve(decode_tokens);
    std::mt19937_64 rng_b(12345);
    Timer tb;
    for (int s = 0; s < decode_tokens; s++) {
      lg = base_logits;
      const int base_off = (s * 97) % (V - 32);
      for (int k = 0; k < 32; k++) lg[base_off + k] = 10.0f + 0.35f * (float)(32 - k);
      int32_t t = base.sample(lg, p, hist_b, gen_b, rng_b);
      hist_b.push_back(t);
      gen_b.push_back(t);
      sink += t;
    }
    const double base_total_ms = tb.ms();

    std::vector<int32_t> hist_o = prompt;
    std::mt19937_64 rng_o(12345);
    Timer to;
    opt.begin_request(hist_o, p);
    for (int s = 0; s < decode_tokens; s++) {
      lg = base_logits;
      const int base_off = (s * 97) % (V - 32);
      for (int k = 0; k < 32; k++) lg[base_off + k] = 10.0f + 0.35f * (float)(32 - k);
      int32_t t = opt.sample(lg, p, rng_o);
      int32_t evicted = (p.repeat_last_n > 0 && hist_o.size() >= (size_t)p.repeat_last_n)
                            ? hist_o[hist_o.size() - (size_t)p.repeat_last_n]
                            : -1;
      hist_o.push_back(t);
      opt.observe_token(t, evicted);
      sink += t;
    }
    const double opt_total_ms = to.ms();

    printf("\n2048-token cumulative decode at 64K prompt (repeat_last_n=-1, includes begin_request):\n");
    printf("  baseline:   %8.2f ms (%.3f ms/tok)\n", base_total_ms, base_total_ms / decode_tokens);
    printf("  CpuSampler: %8.2f ms (%.3f ms/tok)\n", opt_total_ms, opt_total_ms / decode_tokens);
    printf("  speedup:    %.2fx\n", base_total_ms / opt_total_ms);
  }

  (void)sink;
  return 0;
}
