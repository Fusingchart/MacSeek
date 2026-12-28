#pragma once
// CPU token sampler with O(1) incremental penalty tracking and pre-filtered linear candidate selection.
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "server/http.hpp"

namespace ms::sample {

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

  // Apply logit_bias, ignore_eos, repetition/presence/frequency penalties in-place on `lg`,
  // then sample the next token ID using `rng`.
  int32_t sample(std::vector<float>& lg, const server::GenParams& p, std::mt19937_64& rng);

  int vocab() const { return vocab_; }

 private:
  int vocab_ = 0;
  std::vector<int32_t> eog_;

  // Reusable scratch buffers to avoid per-token heap allocations.
  std::vector<std::pair<float, int32_t>> cand_;
  std::vector<double> pr_;
  std::vector<float> probs_;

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
