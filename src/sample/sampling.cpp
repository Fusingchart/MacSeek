#include "sample/sampling.hpp"

#include <algorithm>
#include <cmath>

namespace ms::sample {

SamplingPlan plan_sampling(const server::GenParams& p, bool gpu_sampling_enabled) {
  const bool has_cpu_penalties = !p.logit_bias.empty() || p.ignore_eos ||
                                 (std::isfinite(p.repetition_penalty) && p.repetition_penalty > 0.0 &&
                                  p.repetition_penalty != 1.0 && (p.repeat_last_n > 0 || p.repeat_last_n == -1)) ||
                                 (std::isfinite(p.presence_penalty) && p.presence_penalty != 0.0) ||
                                 (std::isfinite(p.frequency_penalty) && p.frequency_penalty != 0.0);
  const bool is_greedy = !std::isfinite(p.temperature) || p.temperature < 1e-5 || p.top_k == 1;
  if (has_cpu_penalties) return SamplingPlan{SamplingMode::CpuLogits, 0};
  if (is_greedy) return SamplingPlan{SamplingMode::GpuGreedy, 0};
  if (!gpu_sampling_enabled || p.top_k > 64) return SamplingPlan{SamplingMode::CpuLogits, 0};
  if (p.top_k <= 0 && p.top_p >= 1.0 && p.min_p <= 0.0) return SamplingPlan{SamplingMode::GpuGumbel, 0};
  const int gpu_k = p.top_k > 0 ? std::min(p.top_k, 64) : 64;
  return SamplingPlan{SamplingMode::GpuTopK, gpu_k};
}

namespace {

struct TopKPrepared {
  bool exact = false;
  int keep = 0;
  double pr[64] = {};
  double tot = 0.0;
};

TopKPrepared prepare_topk(const ds41::TopKOut& tk, int vocab, const server::GenParams& p) {
  TopKPrepared out;
  const int K = tk.k;
  if (K <= 0 || K > 64 || vocab <= 0) return out;
  if (K == 1 || !std::isfinite(p.temperature) || p.temperature < 1e-5) {
    out.exact = true;
    out.keep = 1;
    out.pr[0] = 1.0;
    out.tot = 1.0;
    return out;
  }
  if (!std::isfinite(tk.lse)) return out;
  const double inv_t = 1.0 / p.temperature;
  for (int i = 0; i < K; i++) {
    if (!std::isfinite(tk.vals[i])) return out;
    out.pr[i] = std::exp((double)tk.vals[i] * inv_t - (double)tk.lse);
    if (!std::isfinite(out.pr[i])) return out;
  }

  if (p.top_k > 0) {
    if (K < std::min(p.top_k, vocab)) return out;
    double z = 0.0;
    for (int i = 0; i < K; i++) z += out.pr[i];
    if (!(z > 0.0) || !std::isfinite(z)) return out;
    for (int i = 0; i < K; i++) out.pr[i] /= z;
    int keep = K;
    if (p.min_p > 0.0) {
      const double th = p.min_p * out.pr[0];
      for (int i = 1; i < keep; i++) {
        if (out.pr[i] < th) { keep = i; break; }
      }
    }
    if (p.top_p < 1.0) {
      double acc = 0.0;
      for (int i = 0; i < keep; i++) {
        acc += out.pr[i];
        if (acc >= p.top_p) { keep = i + 1; break; }
      }
    }
    double tot = 0.0;
    for (int i = 0; i < keep; i++) tot += out.pr[i];
    if (!(tot > 0.0) || !std::isfinite(tot)) return out;
    out.exact = true;
    out.keep = keep;
    out.tot = tot;
    return out;
  }

  // p.top_k <= 0: exact only if min_p cuts off before rank K (pr[K-1] < min_p * pr[0]),
  // or cumulative full-vocab mass inside top-K reaches top_p, or K covers the whole vocab.
  int keep = K;
  bool min_p_cut = false;
  if (p.min_p > 0.0) {
    const double th = p.min_p * out.pr[0];
    for (int i = 1; i < keep; i++) {
      if (out.pr[i] < th) {
        keep = i;
        min_p_cut = true;
        break;
      }
    }
  }
  bool top_p_reached = false;
  if (p.top_p < 1.0) {
    double acc = 0.0;
    for (int i = 0; i < keep; i++) {
      acc += out.pr[i];
      if (acc >= p.top_p) {
        keep = i + 1;
        top_p_reached = true;
        break;
      }
    }
  }
  if (K < vocab && !min_p_cut && !top_p_reached) return out;

  double tot = 0.0;
  for (int i = 0; i < keep; i++) tot += out.pr[i];
  if (!(tot > 0.0) || !std::isfinite(tot)) return out;
  out.exact = true;
  out.keep = keep;
  out.tot = tot;
  return out;
}

}  // namespace

bool topk_is_exact(const ds41::TopKOut& tk, int vocab, const server::GenParams& p) {
  return prepare_topk(tk, vocab, p).exact;
}

bool try_sample_from_topk(const ds41::TopKOut& tk, int vocab, const server::GenParams& p,
                          std::mt19937_64& rng, int32_t* out_tok) {
  const TopKPrepared prep = prepare_topk(tk, vocab, p);
  if (!prep.exact) return false;
  if (prep.keep <= 1 || !std::isfinite(p.temperature) || p.temperature < 1e-5) {
    *out_tok = (int32_t)tk.ids[0];
    return true;
  }
  double r = std::uniform_real_distribution<double>(0.0, prep.tot)(rng);
  double acc = 0.0;
  for (int i = 0; i < prep.keep; i++) {
    acc += prep.pr[i];
    if (acc >= r) {
      *out_tok = (int32_t)tk.ids[i];
      return true;
    }
  }
  *out_tok = (int32_t)tk.ids[prep.keep - 1];
  return true;
}

int32_t sample_logits_cpu(const float* lg, int vocab, const server::GenParams& p,
                          std::mt19937_64& rng,
                          std::vector<std::pair<float, int32_t>>& cand,
                          std::vector<float>& probs,
                          std::vector<double>* pr_scratch) {
  if (vocab <= 0) return 0;
  int best = 0;
  for (int i = 1; i < vocab; i++) {
    if (lg[i] > lg[best]) best = i;
  }
  if (std::isnan(lg[best])) {
    int found = -1;
    for (int i = 0; i < vocab; i++) {
      if (!std::isnan(lg[i]) && (found < 0 || lg[i] > lg[found])) found = i;
    }
    if (found >= 0) best = found;
  }
  if (!std::isfinite(p.temperature) || p.temperature < 1e-5 || p.top_k == 1 || !std::isfinite(lg[best])) return best;

  const double inv_t = 1.0 / p.temperature;
  const float mx = lg[best];
  const bool truncate = p.top_k > 0 || p.top_p < 1.0 || p.min_p > 0.0;
  cand.clear();
  if (!truncate) {
    probs.resize(vocab);
    double z = 0.0;
    for (int i = 0; i < vocab; i++) {
      const float w = std::isfinite(lg[i]) ? (float)std::exp(((double)lg[i] - (double)mx) * inv_t) : 0.0f;
      probs[i] = w;
      z += (double)w;
    }
    if (!(z > 0.0) || !std::isfinite(z)) return best;
    double r = std::uniform_real_distribution<double>(0.0, z)(rng), acc = 0.0;
    for (int i = 0; i < vocab; i++) {
      acc += (double)probs[i];
      if (acc >= r) return i;
    }
    return best;
  }

  auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  };

  std::vector<double> pr_local;
  std::vector<double>& pr = pr_scratch ? *pr_scratch : pr_local;

  if (p.top_k > 0) {
    cand.reserve(vocab);
    for (int i = 0; i < vocab; i++) {
      if (std::isfinite(lg[i])) {
        cand.push_back({lg[i], i});
      }
    }
    const int N = (int)cand.size();
    if (N <= 0) return best;
    const int K = std::min(p.top_k, N);
    if (K < N) {
      if (K > 256) {
        std::nth_element(cand.begin(), cand.begin() + K, cand.end(), cmp);
        std::sort(cand.begin(), cand.begin() + K, cmp);
      } else {
        std::partial_sort(cand.begin(), cand.begin() + K, cand.end(), cmp);
      }
    } else {
      std::sort(cand.begin(), cand.end(), cmp);
    }
    cand.resize(K);
    pr.resize(K);
    double z = 0.0;
    for (int i = 0; i < K; i++) {
      pr[i] = std::exp(((double)cand[i].first - (double)mx) * inv_t);
      z += pr[i];
    }
    if (!(z > 0.0) || !std::isfinite(z)) return cand[0].second;
    for (int i = 0; i < K; i++) pr[i] /= z;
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

  // p.top_k <= 0: compute z_full only when top_p < 1.0, pre-filter candidates in logit space when
  // min_p > 0.0 using a conservative double margin, then expand from top 4096 until min_p cuts off,
  // cumulative mass reaches top_p, or all surviving candidates are included.
  const bool need_z_full = (p.top_p < 1.0);
  const bool has_min_p = (p.min_p > 0.0);
  const double margin = 1e-4 * std::max(1.0, std::fabs((double)mx));
  const double min_p_logit_cut =
      has_min_p ? ((double)mx + p.temperature * std::log(std::min(p.min_p, 1.0)) - margin)
                : -INFINITY;

  double z_full = 0.0;
  if (need_z_full) {
    if (has_min_p) {
      for (int i = 0; i < vocab; i++) {
        const float v = lg[i];
        if (std::isfinite(v)) {
          z_full += std::exp(((double)v - (double)mx) * inv_t);
          if ((double)v >= min_p_logit_cut) {
            cand.push_back({v, i});
          }
        }
      }
    } else {
      cand.reserve(vocab);
      for (int i = 0; i < vocab; i++) {
        const float v = lg[i];
        if (std::isfinite(v)) {
          z_full += std::exp(((double)v - (double)mx) * inv_t);
          cand.push_back({v, i});
        }
      }
    }
  } else {
    for (int i = 0; i < vocab; i++) {
      const float v = lg[i];
      if (std::isfinite(v) && (double)v >= min_p_logit_cut) {
        cand.push_back({v, i});
      }
    }
  }

  const int N = (int)cand.size();
  if (N <= 0) return best;
  if (need_z_full && (!(z_full > 0.0) || !std::isfinite(z_full))) return best;

  const double inv_z = need_z_full ? (1.0 / z_full) : 1.0;
  const double p0 = inv_z;  // cand[0].first == mx -> exp(0) * inv_z
  const double min_p_th = p.min_p * p0;

  int prev_k = 0;
  int K = std::min(4096, N);
  int keep = 0;
  double acc_top_p = 0.0;
  bool done = false;

  while (true) {
    if (K < N) {
      if (K - prev_k > 256) {
        std::nth_element(cand.begin() + prev_k, cand.begin() + K, cand.end(), cmp);
        std::sort(cand.begin() + prev_k, cand.begin() + K, cmp);
      } else {
        std::partial_sort(cand.begin() + prev_k, cand.begin() + K, cand.end(), cmp);
      }
    } else {
      std::sort(cand.begin() + prev_k, cand.end(), cmp);
    }
    pr.resize(K);
    for (int i = prev_k; i < K; i++) {
      pr[i] = std::exp(((double)cand[i].first - (double)mx) * inv_t) * inv_z;
    }
    for (int i = prev_k; i < K; i++) {
      if (has_min_p && i > 0 && pr[i] < min_p_th) {
        keep = i;
        done = true;
        break;
      }
      keep = i + 1;
      if (need_z_full) {
        acc_top_p += pr[i];
        if (acc_top_p >= p.top_p) {
          done = true;
          break;
        }
      }
    }
    if (done || K >= N) break;
    prev_k = K;
    K = std::min(N, K * 4);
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

CpuSampler::CpuSampler(int vocab, std::vector<int32_t> eog)
    : vocab_(std::max(0, vocab)),
      eog_(std::move(eog)),
      rep_cnt_(vocab_, 0),
      rep_pos_(vocab_, -1),
      gen_cnt_(vocab_, 0) {
  cand_.reserve(vocab_);
  pr_.reserve(std::min(vocab_, 4096));
}

void CpuSampler::begin_request(const std::vector<int32_t>& hist, const server::GenParams& p) {
  for (int32_t id : rep_active_) {
    rep_cnt_[id] = 0;
    rep_pos_[id] = -1;
  }
  rep_active_.clear();
  for (int32_t id : gen_active_) {
    gen_cnt_[id] = 0;
  }
  gen_active_.clear();

  track_rep_ = std::isfinite(p.repetition_penalty) && p.repetition_penalty > 0.0 &&
               p.repetition_penalty != 1.0 && (p.repeat_last_n > 0 || p.repeat_last_n == -1);
  const double pres = std::isfinite(p.presence_penalty) ? p.presence_penalty : 0.0;
  const double freq = std::isfinite(p.frequency_penalty) ? p.frequency_penalty : 0.0;
  track_gen_ = (pres != 0.0 || freq != 0.0);

  if (track_rep_ && !hist.empty()) {
    const size_t n = p.repeat_last_n == -1 ? hist.size() : std::min(hist.size(), (size_t)p.repeat_last_n);
    const size_t start = hist.size() - n;
    for (size_t i = start; i < hist.size(); i++) {
      const int32_t id = hist[i];
      if (id >= 0 && id < vocab_) {
        if (rep_cnt_[id]++ == 0) {
          rep_pos_[id] = (int32_t)rep_active_.size();
          rep_active_.push_back(id);
        }
      }
    }
  }
}

void CpuSampler::observe_token(int32_t tok, int32_t evicted_rep_tok) {
  if (track_gen_ && tok >= 0 && tok < vocab_) {
    if (gen_cnt_[tok]++ == 0) {
      gen_active_.push_back(tok);
    }
  }
  if (!track_rep_) return;

  if (evicted_rep_tok != tok) {
    if (evicted_rep_tok >= 0 && evicted_rep_tok < vocab_ && rep_cnt_[evicted_rep_tok] > 0) {
      if (--rep_cnt_[evicted_rep_tok] == 0) {
        const int32_t pos = rep_pos_[evicted_rep_tok];
        const int32_t last = rep_active_.back();
        rep_active_[pos] = last;
        rep_pos_[last] = pos;
        rep_active_.pop_back();
        rep_pos_[evicted_rep_tok] = -1;
      }
    }
    if (tok >= 0 && tok < vocab_) {
      if (rep_cnt_[tok]++ == 0) {
        rep_pos_[tok] = (int32_t)rep_active_.size();
        rep_active_.push_back(tok);
      }
    }
  } else if (tok >= 0 && tok < vocab_ && rep_cnt_[tok] == 0) {
    rep_cnt_[tok] = 1;
    rep_pos_[tok] = (int32_t)rep_active_.size();
    rep_active_.push_back(tok);
  }
}

void CpuSampler::apply_penalties(float* lg, int vocab, const server::GenParams& p) const {
  if (vocab <= 0) return;

  for (const auto& [id, b] : p.logit_bias) {
    if (id >= 0 && id < vocab) lg[id] += b;
  }
  if (p.ignore_eos) {
    for (int32_t e : eog_) {
      if (e >= 0 && e < vocab) lg[e] = -INFINITY;
    }
  }
  // repetition penalty (llama.cpp): over the last repeat_last_n tokens of the sequence (prompt + generated)
  if (std::isfinite(p.repetition_penalty) && p.repetition_penalty > 0.0 &&
      p.repetition_penalty != 1.0 && (p.repeat_last_n > 0 || p.repeat_last_n == -1)) {
    const float rp = (float)p.repetition_penalty;
    if (std::isfinite(rp) && rp > 0.0f && rp != 1.0f) {
      for (int32_t id : rep_active_) {
        if (id >= 0 && id < vocab && std::isfinite(lg[id])) {
          lg[id] = lg[id] > 0 ? lg[id] / rp : lg[id] * rp;
        }
      }
    }
  }
  // presence / frequency penalties (OpenAI): over the tokens generated in this request
  const double pres = std::isfinite(p.presence_penalty) ? p.presence_penalty : 0.0;
  const double freq = std::isfinite(p.frequency_penalty) ? p.frequency_penalty : 0.0;
  if (pres != 0.0 || freq != 0.0) {
    for (int32_t id : gen_active_) {
      if (id >= 0 && id < vocab) {
        const uint32_t c = gen_cnt_[id];
        lg[id] -= (float)(freq * c + pres);
      }
    }
  }
}

int32_t CpuSampler::sample(std::vector<float>& lg, const server::GenParams& p, std::mt19937_64& rng) {
  const int V = (int)lg.size();
  if (V <= 0) return 0;
  apply_penalties(lg.data(), V, p);
  return sample_logits_cpu(lg.data(), V, p, rng, cand_, probs_, &pr_);
}

int32_t CpuSampler::sample_logits(const float* lg, int vocab, const server::GenParams& p, std::mt19937_64& rng) {
  return sample_logits_cpu(lg, vocab, p, rng, cand_, probs_, &pr_);
}

}  // namespace ms::sample
