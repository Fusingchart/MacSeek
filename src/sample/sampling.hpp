#pragma once
// Sampling routing, GPU top-64 exactness verification, adaptive full-vocabulary CPU fallback,
// and CpuSampler with O(1) incremental penalty tracking.
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "model/ds41.hpp"
#include "server/http.hpp"

namespace ms::sample {

enum class SamplingMode {
  CpuLogits,  // Full CPU sampling (penalties, top_k > 64, or MACSEEK_GPU_SAMPLING=0 for non-greedy)
  GpuGreedy,  // Greedy argmax / speculative decoding
  GpuGumbel,  // Full-vocab GPU Gumbel-max (temperature > 0, no top_k/top_p/min_p)
  GpuTopK,    // GPU top-k (k <= 64) with exactness check and unified-memory logits fallback
};

struct SamplingPlan {
  SamplingMode mode = SamplingMode::CpuLogits;
  int gpu_k = 0;  // 1..64 when mode == GpuTopK
};

// Choose the sampling execution path for a request given GenParams and MACSEEK_GPU_SAMPLING.
// Penalty-free greedy requests always stay on GpuGreedy so MACSEEK_SPEC=8 remains unchanged.
SamplingPlan plan_sampling(const server::GenParams& p, bool gpu_sampling_enabled);

// Returns true iff `tk` (sorted descending by logit, with exact full-vocab `tk.lse`) provably holds
// the complete surviving candidate set for `p` over a vocabulary of size `vocab`.
bool topk_is_exact(const ds41::TopKOut& tk, int vocab, const server::GenParams& p);

// Samples a token from `tk` when top-K is provably exact; writes to `*out_tok` and returns true.
// Returns false without advancing `rng` when top-K overflows and full-vocab fallback is required.
bool try_sample_from_topk(const ds41::TopKOut& tk, int vocab, const server::GenParams& p,
                          std::mt19937_64& rng, int32_t* out_tok);

// Exact CPU sampling from read-only logits[0..vocab) (caller applies any penalties beforehand).
// When top_k <= 0, expands past 4096 candidates whenever cumulative probability mass falls short
// of top_p and tail probabilities remain >= min_p * p_max.
int32_t sample_logits_cpu(const float* lg, int vocab, const server::GenParams& p,
                          std::mt19937_64& rng,
                          std::vector<std::pair<float, int32_t>>& cand,
                          std::vector<float>& probs,
                          std::vector<double>* pr_scratch = nullptr);

// Stateful CPU token sampler with O(1) incremental repetition/presence/frequency penalty tracking
// backed by exact full-vocabulary sample_logits_cpu().
class CpuSampler {
 public:
  CpuSampler() = default;
  CpuSampler(int vocab, std::vector<int32_t> eog);

  // Reset active penalty state from any previous request in O(|rep_active_| + |gen_active_|)
  // and seed the repetition_penalty sliding window from `hist` once per request.
  void begin_request(const std::vector<int32_t>& hist, const server::GenParams& p);

  // Update generated-token and repetition-window counts in O(1) after emitting `tok`.
  // Pass `evicted_rep_tok >= 0` when a positive `repeat_last_n` window evicts an old token.
  void observe_token(int32_t tok, int32_t evicted_rep_tok = -1);

  // Apply logit_bias, ignore_eos, and tracked repetition/presence/frequency penalties in-place on `lg[0..vocab)`.
  void apply_penalties(float* lg, int vocab, const server::GenParams& p) const;

  // Apply penalties in-place on `lg`, then sample via exact full-vocabulary sample_logits_cpu().
  int32_t sample(std::vector<float>& lg, const server::GenParams& p, std::mt19937_64& rng);

  // Sample directly from read-only `lg[0..vocab)` without mutating logits (reuses internal scratch buffers).
  int32_t sample_logits(const float* lg, int vocab, const server::GenParams& p, std::mt19937_64& rng);

  int vocab() const { return vocab_; }

 private:
  int vocab_ = 0;
  std::vector<int32_t> eog_;

  // Reusable scratch buffers to avoid per-token heap allocations.
  std::vector<std::pair<float, int32_t>> cand_;
  std::vector<float> probs_;
  std::vector<double> pr_;

  // Incremental repetition-penalty window tracking (flat vocab-sized arrays + dense active list).
  std::vector<uint32_t> rep_cnt_;
  std::vector<int32_t> rep_pos_;
  std::vector<int32_t> rep_active_;
  bool track_rep_ = false;

  // Incremental generated-token tracking for presence / frequency penalties.
  std::vector<uint32_t> gen_cnt_;
  std::vector<int32_t> gen_active_;
  bool track_gen_ = false;
};

}  // namespace ms::sample
