// bench_vision_resize: standalone CPU bicubic resize microbenchmark comparing the scalar
// column-major baseline against ms::ds41::resize_rgb_bicubic (row-major SIMD + GCD).
// Usage: bench_vision_resize [iters=7] [--no-check]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/timer.hpp"
#include "model/vision.hpp"

namespace {

inline double ref_bicubic_weight(double x) {
  x = std::fabs(x);
  if (x < 1.0) return ((1.5 * x - 2.5) * x) * x + 1.0;
  if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
  return 0.0;
}

struct RefCoeffs {
  int ksize = 0;
  std::vector<int> bounds;
  std::vector<float> kk;
};

RefCoeffs ref_make_bicubic_coeffs(int in_size, int out_size) {
  RefCoeffs c;
  const double scale = (double)in_size / (double)out_size;
  const double filterscale = std::max(1.0, scale);
  const double support = 2.0 * filterscale;
  c.ksize = (int)std::ceil(support) * 2 + 1;
  c.bounds.resize((size_t)out_size * 2);
  c.kk.assign((size_t)out_size * c.ksize, 0.f);
  const double ss = 1.0 / filterscale;
  for (int xx = 0; xx < out_size; xx++) {
    double center = (xx + 0.5) * scale;
    int xmin = std::max(0, (int)(center - support + 0.5));
    int xmax = std::min(in_size, (int)(center + support + 0.5));
    int cnt = std::max(0, xmax - xmin);
    double wsum = 0.0;
    float* k = c.kk.data() + (size_t)xx * c.ksize;
    for (int x = 0; x < cnt; x++) {
      double w = ref_bicubic_weight((x + xmin - center + 0.5) * ss);
      k[x] = (float)w;
      wsum += w;
    }
    if (wsum != 0.0) {
      for (int x = 0; x < cnt; x++) k[x] = (float)(k[x] / wsum);
    }
    c.bounds[xx * 2 + 0] = xmin;
    c.bounds[xx * 2 + 1] = cnt;
  }
  return c;
}

void resize_rgb_bicubic_scalar(const uint8_t* src, int in_w, int in_h, uint8_t* dst, int out_w, int out_h) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (in_w == out_w && in_h == out_h) {
    memcpy(dst, src, (size_t)in_w * (size_t)in_h * 3);
    return;
  }
  RefCoeffs cx = ref_make_bicubic_coeffs(in_w, out_w);
  RefCoeffs cy = ref_make_bicubic_coeffs(in_h, out_h);
  std::vector<uint8_t> horiz((size_t)in_h * (size_t)out_w * 3);
  for (int y = 0; y < in_h; y++) {
    const uint8_t* srow = src + (size_t)y * (size_t)in_w * 3;
    uint8_t* drow = horiz.data() + (size_t)y * (size_t)out_w * 3;
    for (int xx = 0; xx < out_w; xx++) {
      const int xmin = cx.bounds[xx * 2 + 0];
      const int cnt = cx.bounds[xx * 2 + 1];
      const float* k = cx.kk.data() + (size_t)xx * cx.ksize;
      float r = 0.f, g = 0.f, b = 0.f;
      for (int i = 0; i < cnt; i++) {
        const uint8_t* p = srow + (size_t)(xmin + i) * 3;
        const float w = k[i];
        r += w * (float)p[0];
        g += w * (float)p[1];
        b += w * (float)p[2];
      }
      drow[xx * 3 + 0] = (uint8_t)std::clamp((int)std::floor(r + 0.5f), 0, 255);
      drow[xx * 3 + 1] = (uint8_t)std::clamp((int)std::floor(g + 0.5f), 0, 255);
      drow[xx * 3 + 2] = (uint8_t)std::clamp((int)std::floor(b + 0.5f), 0, 255);
    }
  }
  for (int yy = 0; yy < out_h; yy++) {
    const int ymin = cy.bounds[yy * 2 + 0];
    const int cnt = cy.bounds[yy * 2 + 1];
    const float* k = cy.kk.data() + (size_t)yy * cy.ksize;
    uint8_t* drow = dst + (size_t)yy * (size_t)out_w * 3;
    for (int xx = 0; xx < out_w * 3; xx++) {
      float acc = 0.f;
      for (int i = 0; i < cnt; i++) {
        acc += k[i] * (float)horiz[((size_t)(ymin + i) * (size_t)out_w * 3) + (size_t)xx];
      }
      drow[xx] = (uint8_t)std::clamp((int)std::floor(acc + 0.5f), 0, 255);
    }
  }
}

// Compute DeepSeek-V4.1-Flash VisionEncoder::plan_grid + letterbox resize target dimensions.
void compute_target_dims(int orig_w, int orig_h, int& out_w, int& out_h) {
  constexpr int p = 14, r = 3, min_pixels = 295936, max_n_token = 1024;
  int w = orig_w, h = orig_h;
  if ((int64_t)w * (int64_t)h < (int64_t)min_pixels) {
    const double ratio = std::sqrt((double)min_pixels / ((double)w * (double)h));
    w = (int)(w * ratio);
    h = (int)(h * ratio);
  }
  int best_w = ((w + p - 1) / p) * p;
  int best_h = ((h + p - 1) / p) * p;
  auto llm_grid = [&](int bh, int bw, int& lh, int& lw) {
    lh = ((bh / p) + r - 1) / r;
    lw = ((bw / p) + r - 1) / r;
  };
  int lh = 0, lw = 0;
  llm_grid(best_h, best_w, lh, lw);
  if (lh * (lw + 1) + 2 > max_n_token) {
    const double asp = (double)h / (double)w;
    const double max_w_f = std::sqrt((double)(max_n_token - 2) / asp + 0.25) - 0.5;
    const double max_h_f = max_w_f * asp;
    const int cell = p * r;
    if (max_w_f < 1.0) {
      best_h = ((max_n_token - 2) / 2) * cell;
      best_w = cell;
    } else if (max_h_f < 1.0) {
      best_h = cell;
      best_w = (max_n_token - 3) * cell;
    } else {
      const double beta = std::min(std::floor(max_w_f) * cell / (double)w, std::floor(max_h_f) * cell / (double)h);
      best_h = (int)std::floor((double)h * beta / p) * p;
      best_w = (int)std::floor((double)w * beta / p) * p;
    }
  }
  const double im_ratio = (double)orig_w / (double)orig_h;
  const double dst_ratio = (double)best_w / (double)best_h;
  out_w = best_w;
  out_h = best_h;
  if (im_ratio != dst_ratio) {
    if (im_ratio > dst_ratio) out_h = std::max(1, (int)std::lround((double)orig_h / (double)orig_w * (double)best_w));
    else out_w = std::max(1, (int)std::lround((double)orig_w / (double)orig_h * (double)best_h));
  }
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  int iters = 7;
  bool check_regression = true;
  for (int i = 1; i < argc; i++) {
    if (std::string(argv[i]) == "--no-check") check_regression = false;
    else iters = std::max(1, atoi(argv[i]));
  }

  struct BenchCase {
    const char* label;
    int in_w, in_h;
  };
  const BenchCase cases[] = {
      {"1080p", 1920, 1080},
      {"4K", 3840, 2160},
      {"12MP", 4000, 3000},
      {"8K", 7680, 4320},
  };

  printf("bench_vision_resize (%d iters, median ms):\n", iters);
  printf("  %-8s %-24s %10s %10s %9s %9s\n", "case", "dims", "scalar_ms", "opt_ms", "speedup", "max_diff");

  bool ok = true;
  for (const auto& c : cases) {
    int out_w = 0, out_h = 0;
    compute_target_dims(c.in_w, c.in_h, out_w, out_h);
    const size_t in_bytes = (size_t)c.in_w * (size_t)c.in_h * 3;
    const size_t out_bytes = (size_t)out_w * (size_t)out_h * 3;
    std::vector<uint8_t> src(in_bytes);
    uint64_t s = 0xD1B54A32D192ED03ull ^ ((uint64_t)c.in_w << 16) ^ (uint64_t)c.in_h;
    for (size_t i = 0; i < in_bytes; i++) {
      s = s * 6364136223846793005ull + 1442695040888963407ull;
      src[i] = (uint8_t)(s >> 56);
    }
    std::vector<uint8_t> ref(out_bytes), opt(out_bytes);

    // Warmup + exact parity check
    resize_rgb_bicubic_scalar(src.data(), c.in_w, c.in_h, ref.data(), out_w, out_h);
    ms::ds41::resize_rgb_bicubic(src.data(), c.in_w, c.in_h, opt.data(), out_w, out_h);
    int max_diff = 0;
    for (size_t i = 0; i < out_bytes; i++) {
      int d = std::abs((int)ref[i] - (int)opt[i]);
      if (d > max_diff) max_diff = d;
    }

    std::vector<double> t_scalar, t_opt;
    t_scalar.reserve((size_t)iters);
    t_opt.reserve((size_t)iters);
    for (int i = 0; i < iters; i++) {
      ms::Timer t;
      resize_rgb_bicubic_scalar(src.data(), c.in_w, c.in_h, ref.data(), out_w, out_h);
      t_scalar.push_back(t.ms());
    }
    for (int i = 0; i < iters; i++) {
      ms::Timer t;
      ms::ds41::resize_rgb_bicubic(src.data(), c.in_w, c.in_h, opt.data(), out_w, out_h);
      t_opt.push_back(t.ms());
    }
    const double ms_scalar = median(t_scalar);
    const double ms_opt = median(t_opt);
    const double speedup = ms_scalar / std::max(1e-6, ms_opt);

    char dims[32];
    snprintf(dims, sizeof dims, "%dx%d -> %dx%d", c.in_w, c.in_h, out_w, out_h);
    printf("  %-8s %-24s %10.2f %10.2f %8.2fx %9d\n", c.label, dims, ms_scalar, ms_opt, speedup, max_diff);

    if (max_diff != 0) {
      fprintf(stderr, "FAIL: %s parity mismatch (max_diff=%d)\n", c.label, max_diff);
      ok = false;
    }
    if (check_regression && speedup < 1.15) {
      fprintf(stderr, "FAIL: %s speedup regression (%.2fx < 1.15x)\n", c.label, speedup);
      ok = false;
    }
  }
  return ok ? 0 : 1;
}
