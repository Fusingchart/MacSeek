#include "sample/cpu_sampler.hpp"

#include <algorithm>
#include <cmath>

namespace ms::sample {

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

  track_rep_ = (p.repetition_penalty != 1.0 && p.repeat_last_n != 0);
  track_gen_ = (p.presence_penalty != 0.0 || p.frequency_penalty != 0.0);

  if (track_rep_ && !hist.empty()) {
    const size_t n = p.repeat_last_n < 0 ? hist.size() : std::min(hist.size(), (size_t)p.repeat_last_n);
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

int32_t CpuSampler::sample(std::vector<float>& lg, const server::GenParams& p, std::mt19937_64& rng) {
  const int V = (int)lg.size();
  if (V <= 0) return 0;

  for (const auto& [id, b] : p.logit_bias) {
    if (id >= 0 && id < V) lg[id] += b;
  }
  if (p.ignore_eos) {
    for (int32_t e : eog_) {
      if (e >= 0 && e < V) lg[e] = -INFINITY;
    }
  }
  // repetition penalty (llama.cpp): over the last repeat_last_n tokens of the sequence (prompt + generated)
  if (p.repetition_penalty != 1.0 && p.repeat_last_n != 0) {
    const float rp = (float)p.repetition_penalty;
    for (int32_t id : rep_active_) {
      if (id >= 0 && id < V) {
        lg[id] = lg[id] > 0 ? lg[id] / rp : lg[id] * rp;
      }
    }
  }
  // presence / frequency penalties (OpenAI): over the tokens generated in this request
  if (p.presence_penalty != 0.0 || p.frequency_penalty != 0.0) {
    for (int32_t id : gen_active_) {
      if (id >= 0 && id < V) {
        const uint32_t c = gen_cnt_[id];
        lg[id] -= (float)(p.frequency_penalty * c + p.presence_penalty);
      }
    }
  }

  int best = 0;
  for (int i = 1; i < V; i++) {
    if (lg[i] > lg[best]) best = i;
  }
  if (p.temperature <= 0.0 || p.top_k == 1) return best;

  const float inv_t = 1.0f / (float)p.temperature;
  const float mx = lg[best];
  const bool truncate = p.top_k > 0 || p.top_p < 1.0 || p.min_p > 0.0;
  if (!truncate) {
    probs_.resize(V);
    double z = 0;
    for (int i = 0; i < V; i++) {
      probs_[i] = std::exp((lg[i] - mx) * inv_t);
      z += probs_[i];
    }
    double r = std::uniform_real_distribution<double>(0, z)(rng), acc = 0;
    for (int i = 0; i < V; i++) {
      acc += probs_[i];
      if (acc >= r) return i;
    }
    return best;
  }

  int K = p.top_k > 0 ? std::min(p.top_k, V) : std::min(4096, V);
  cand_.clear();
  if (cand_.capacity() < (size_t)V) cand_.reserve(V);

  const bool use_min_p_floor = std::isfinite(mx) && p.min_p > 0.0 && p.top_p >= 1.0;
  const bool use_top_p_floor = !use_min_p_floor && std::isfinite(mx) && p.top_k == 0 && p.top_p < 1.0;
  if (use_min_p_floor || use_top_p_floor) {
    const float floor = use_min_p_floor
                            ? (mx + (float)(p.temperature * std::log(p.min_p)) - 1e-5f)
                            : (mx - 20.0f * (float)p.temperature);
    for (int i = 0; i < V; i++) {
      const float v = lg[i];
      if (v >= floor && std::isfinite(v)) cand_.push_back({v, i});
    }
  }
  if (cand_.empty()) {
    for (int i = 0; i < V; i++) {
      if (std::isfinite(lg[i])) cand_.push_back({lg[i], i});
    }
  }

  K = std::min<int>(K, (int)cand_.size());
  if (K <= 0) return best;

  auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
  };
  if (K < (int)cand_.size()) {
    if (K > 256) {
      std::nth_element(cand_.begin(), cand_.begin() + K, cand_.end(), cmp);
      std::sort(cand_.begin(), cand_.begin() + K, cmp);
    } else {
      std::partial_sort(cand_.begin(), cand_.begin() + K, cand_.end(), cmp);
    }
    cand_.resize(K);
  } else {
    std::sort(cand_.begin(), cand_.end(), cmp);
  }

  pr_.resize(K);
  double z = 0;
  for (int i = 0; i < K; i++) {
    pr_[i] = std::exp((cand_[i].first - mx) * inv_t);
    z += pr_[i];
  }
  for (int i = 0; i < K; i++) pr_[i] /= z;

  int keep = K;
  if (p.min_p > 0.0) {
    const double th = p.min_p * pr_[0];
    for (int i = 1; i < keep; i++) {
      if (pr_[i] < th) { keep = i; break; }
    }
  }
  if (p.top_p < 1.0) {
    double acc = 0;
    for (int i = 0; i < keep; i++) {
      acc += pr_[i];
      if (acc >= p.top_p) { keep = i + 1; break; }
    }
  }

  double tot = 0;
  for (int i = 0; i < keep; i++) tot += pr_[i];
  double r = std::uniform_real_distribution<double>(0, tot)(rng), acc = 0;
  for (int i = 0; i < keep; i++) {
    acc += pr_[i];
    if (acc >= r) return cand_[i].second;
  }
  return cand_[0].second;
}

}  // namespace ms::sample
