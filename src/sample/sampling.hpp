#pragma once
// Sampling routing, GPU top-64 exactness verification, and adaptive full-vocabulary CPU fallback.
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
                          std::vector<float>& probs);

}  // namespace ms::sample
