// Prefill matmul (tensor API) vs CPU reference. Two references per case:
//  (a) "half-exact": weights and activations rounded to half (the kernel's defined numerics), double accumulation
//  (b) full F32 dequant reference: documents the error the half staging adds vs the F32 decode path.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "quant_test_util.hpp"

using namespace qt;
using ms::q::QType;

static float r16(float v) { return (float)(_Float16)v; }

struct Case { QType t; int rows, cols, n; bool acc; const char* what; };

static int test_matmul_h_batch(ms::Device& dev) {
  int fails = 0;
  const bool check_barriers = getenv("MACSEEK_MM_PREDEQ_N") == nullptr;

  struct BatchSpec { QType t; int rows, cols; bool acc; };
  auto run_shared_x = [&](const char* label, int n, int cols, const std::vector<BatchSpec>& specs,
                          uint64_t exp_seq_b, uint64_t exp_bat_b) {
    auto X = randvec((size_t)n * cols, 101 + n);
    Buffer bx = upload(X.data(), X.size() * 4);
    Buffer bx16 = dev.alloc((size_t)n * cols * 2);
    { ms::Enc e; ms::q::encode_f32_to_f16(e, bx, bx16, (size_t)n * cols); e.wait(); }
    const int k = (int)specs.size();
    std::vector<Buffer> bw(k), by_seq(k), by_bat(k);
    std::vector<ms::q::MatmulHItem> items(k);
    for (int i = 0; i < k; i++) {
      const auto& s = specs[i];
      auto W = ref::random_blocks(s.t, (int64_t)s.rows * s.cols, 200 + i * 17 + s.rows);
      auto Y0 = randvec((size_t)n * s.rows, 300 + i * 13);
      bw[i] = upload(W.data(), W.size());
      by_seq[i] = upload(Y0.data(), Y0.size() * 4);
      by_bat[i] = upload(Y0.data(), Y0.size() * 4);
      items[i] = {s.t, bw[i], s.rows, s.cols, bx16, by_bat[i], s.acc, 0};
    }
    ms::enc_stats() = {};
    {
      ms::Enc e;
      for (int i = 0; i < k; i++)
        ms::q::encode_matmul_h(e, specs[i].t, bw[i], specs[i].rows, specs[i].cols, bx16, by_seq[i], n, specs[i].acc);
      e.wait();
    }
    const uint64_t seq_b = ms::enc_stats().barriers;
    ms::enc_stats() = {};
    {
      ms::Enc e;
      ms::q::encode_matmul_h_batch(e, items.data(), k, n);
      e.wait();
    }
    const uint64_t bat_b = ms::enc_stats().barriers;
    bool bit_ok = true;
    for (int i = 0; i < k; i++)
      if (memcmp(by_seq[i].cpu(), by_bat[i].cpu(), (size_t)n * specs[i].rows * 4) != 0) bit_ok = false;
    bool bar_ok = !check_barriers || (seq_b == exp_seq_b && bat_b == exp_bat_b);
    bool ok = bit_ok && bar_ok;
    printf("  batch %-24s n=%-4d bit-exact=%s  barriers %llu->%llu (exp %llu->%llu)  %s\n",
           label, n, bit_ok ? "yes" : "NO", (unsigned long long)seq_b, (unsigned long long)bat_b,
           (unsigned long long)exp_seq_b, (unsigned long long)exp_bat_b, ok ? "ok" : "FAIL");
    fails += !ok;
    for (int i = 0; i < k; i++) { dev.release(bw[i]); dev.release(by_seq[i]); dev.release(by_bat[i]); }
    dev.release(bx); dev.release(bx16);
  };

  // Group A (Q6_K): 2 quantized projections -> 4 seq barriers vs 2 batched
  run_shared_x("groupA Q6_K", 512, 5120,
               {{QType::Q6_K, 1280, 5120, false}, {QType::Q6_K, 512, 5120, true}}, 4, 2);
  // Q5_K batch
  run_shared_x("Q5_K pair", 512, 2048,
               {{QType::Q5_K, 1024, 2048, false}, {QType::Q5_K, 512, 2048, true}}, 4, 2);
  // Q8_0 batch
  run_shared_x("Q8_0 pair", 512, 2048,
               {{QType::Q8_0, 1024, 2048, false}, {QType::Q8_0, 512, 2048, true}}, 4, 2);
  // Mixed quantized + BF16 (Group A with compressor/indexer weights): BF16 adds 0 barriers
  run_shared_x("mixed Q6_K/Q5_K/BF16", 512, 5120,
               {{QType::Q6_K, 1280, 5120, false}, {QType::Q5_K, 512, 5120, false},
                {QType::BF16, 512, 5120, false}, {QType::BF16, 32, 5120, true}}, 4, 2);
  // Dense-only BF16 batch: 0 barriers
  run_shared_x("dense BF16", 512, 2048,
               {{QType::BF16, 512, 2048, false}, {QType::BF16, 256, 2048, true}}, 0, 0);
  // Below predeq_min_n (n=64): 0 barriers, bit-identical fused tiles
  run_shared_x("non-predeq n=64", 64, 2048,
               {{QType::Q6_K, 512, 2048, false}, {QType::BF16, 256, 2048, false}}, 0, 0);

  // Group C: 8-group 1024x4096 Q6_K L.o_a with x_stride=32768 -> 16 seq barriers vs 2 batched
  {
    const int n = 512, groups = 8, rows = 1024, cols = 4096, x_stride = groups * cols;
    auto X = randvec((size_t)n * x_stride, 401);
    Buffer bx = upload(X.data(), X.size() * 4);
    Buffer bx16 = dev.alloc((size_t)n * x_stride * 2);
    { ms::Enc e; ms::q::encode_f32_to_f16(e, bx, bx16, (size_t)n * x_stride); e.wait(); }
    const size_t rb = ms::q::row_bytes(QType::Q6_K, cols);
    auto W = ref::random_blocks(QType::Q6_K, (int64_t)groups * rows * cols, 402);
    Buffer bw = upload(W.data(), W.size());
    auto Y0 = randvec((size_t)groups * n * rows, 403);
    Buffer by_seq = upload(Y0.data(), Y0.size() * 4);
    Buffer by_bat = upload(Y0.data(), Y0.size() * 4);
    ms::q::MatmulHItem items[groups];
    for (int g = 0; g < groups; g++) {
      items[g] = {QType::Q6_K,
                  bw.sub((size_t)g * rows * rb, (size_t)rows * rb),
                  rows, cols,
                  bx16.sub((size_t)g * cols * 2, (size_t)n * x_stride * 2 - (size_t)g * cols * 2),
                  by_bat.sub((size_t)g * n * rows * 4, (size_t)n * rows * 4),
                  false, x_stride};
    }
    ms::enc_stats() = {};
    {
      ms::Enc e;
      for (int g = 0; g < groups; g++)
        ms::q::encode_matmul_h(e, QType::Q6_K,
                               bw.sub((size_t)g * rows * rb, (size_t)rows * rb),
                               rows, cols,
                               bx16.sub((size_t)g * cols * 2, (size_t)n * x_stride * 2 - (size_t)g * cols * 2),
                               by_seq.sub((size_t)g * n * rows * 4, (size_t)n * rows * 4),
                               n, false, x_stride);
      e.wait();
    }
    const uint64_t seq_b = ms::enc_stats().barriers;
    ms::enc_stats() = {};
    {
      ms::Enc e;
      ms::q::encode_matmul_h_batch(e, items, groups, n);
      e.wait();
    }
    const uint64_t bat_b = ms::enc_stats().barriers;
    const bool bit_ok = memcmp(by_seq.cpu(), by_bat.cpu(), Y0.size() * 4) == 0;
    const bool bar_ok = !check_barriers || (seq_b == 16 && bat_b == 2);
    const bool ok = bit_ok && bar_ok;
    printf("  batch %-24s n=%-4d bit-exact=%s  barriers %llu->%llu (exp 16->2)  %s\n",
           "groupC 8x L.o_a Q6_K", n, bit_ok ? "yes" : "NO",
           (unsigned long long)seq_b, (unsigned long long)bat_b, ok ? "ok" : "FAIL");
    fails += !ok;
    dev.release(bw); dev.release(bx); dev.release(bx16); dev.release(by_seq); dev.release(by_bat);
  }

  // Mid-command-buffer deq_scratch growth (>80 MiB): encode a small batch then a >80 MiB batch in the same Enc.
  // Verifies both pre-resize and post-resize dispatches stay valid until completion (no UAF) and match sequential.
  {
    const int n = 512, cols = 1280, r_small = 1024, r_big = 24576;  // 2 * 24576 * 1280 * 2 = 120 MiB > 80 MiB
    auto X = randvec((size_t)n * cols, 501);
    Buffer bx = upload(X.data(), X.size() * 4);
    Buffer bx16 = dev.alloc((size_t)n * cols * 2);
    { ms::Enc e; ms::q::encode_f32_to_f16(e, bx, bx16, (size_t)n * cols); e.wait(); }
    auto Ws = ref::random_blocks(QType::Q8_0, (int64_t)r_small * cols, 502);
    auto Wb = ref::random_blocks(QType::Q8_0, (int64_t)r_big * cols, 503);
    Buffer bws = upload(Ws.data(), Ws.size()), bwb = upload(Wb.data(), Wb.size());
    Buffer ys_seq = dev.alloc((size_t)n * r_small * 4), ys_bat = dev.alloc((size_t)n * r_small * 4);
    Buffer yb0_seq = dev.alloc((size_t)n * r_big * 4), yb0_bat = dev.alloc((size_t)n * r_big * 4);
    Buffer yb1_seq = dev.alloc((size_t)n * r_big * 4), yb1_bat = dev.alloc((size_t)n * r_big * 4);
    {
      ms::Enc e;
      ms::q::encode_matmul_h(e, QType::Q8_0, bws, r_small, cols, bx16, ys_seq, n);
      ms::q::encode_matmul_h(e, QType::Q8_0, bwb, r_big, cols, bx16, yb0_seq, n);
      ms::q::encode_matmul_h(e, QType::Q8_0, bwb, r_big, cols, bx16, yb1_seq, n);
      e.wait();
    }
    ms::q::MatmulHItem small_it = {QType::Q8_0, bws, r_small, cols, bx16, ys_bat, false, 0};
    ms::q::MatmulHItem big_it[2] = {
        {QType::Q8_0, bwb, r_big, cols, bx16, yb0_bat, false, 0},
        {QType::Q8_0, bwb, r_big, cols, bx16, yb1_bat, false, 0},
    };
    {
      ms::Enc e;
      ms::q::encode_matmul_h_batch(e, &small_it, 1, n);
      ms::q::encode_matmul_h_batch(e, big_it, 2, n);
      e.wait();
    }
    const bool ok = memcmp(ys_seq.cpu(), ys_bat.cpu(), (size_t)n * r_small * 4) == 0 &&
                    memcmp(yb0_seq.cpu(), yb0_bat.cpu(), (size_t)n * r_big * 4) == 0 &&
                    memcmp(yb1_seq.cpu(), yb1_bat.cpu(), (size_t)n * r_big * 4) == 0;
    printf("  batch %-24s n=%-4d bit-exact=%s  %s\n", "mid-cb growth >80 MiB", n, ok ? "yes" : "NO", ok ? "ok" : "FAIL");
    fails += !ok;
    dev.release(bws); dev.release(bwb); dev.release(bx); dev.release(bx16);
    dev.release(ys_seq); dev.release(ys_bat);
    dev.release(yb0_seq); dev.release(yb0_bat); dev.release(yb1_seq); dev.release(yb1_bat);
  }
  return fails;
}

int main() {
  const Case cases[] = {
      {QType::Q6_K, 1280, 5120, 77, false, "attn_q_a"},   {QType::Q5_K, 1024, 1280, 160, true, "attn_q_b part"},
      {QType::Q6_K, 512, 5120, 64, false, "attn_kv"},     {QType::Q8_0, 2304, 5120, 33, false, "shexp gate"},
      {QType::Q6_K, 640, 8192, 40, false, "attn_out_b"},  {QType::IQ1_S, 2304, 5120, 50, false, "exp gate"},
      {QType::IQ2_XXS, 5120, 2304, 37, true, "exp down"}, {QType::IQ1_S, 300, 2304, 129, false, "odd rows"},
      {QType::IQ1_M, 2304, 5120, 64, false, "iq1m gate"}, {QType::IQ2_XS, 5120, 2304, 48, true, "iq2xs down"},
      {QType::IQ2_S, 2304, 5120, 64, false, "iq2s gate"}, {QType::IQ2_S, 5120, 2304, 48, true, "iq2s down"},
      {QType::IQ3_XXS, 2304, 5120, 64, false, "iq3xxs gate"}, {QType::IQ3_XXS, 5120, 2304, 48, true, "iq3xxs down"},
      {QType::IQ3_S, 2304, 5120, 64, false, "iq3s gate"}, {QType::IQ3_S, 5120, 2304, 48, true, "iq3s down"},
      {QType::Q1_0, 2304, 5120, 64, false, "q1_0 gate"}, {QType::Q1_0, 5120, 2304, 48, true, "q1_0 down"},
      {QType::Q2_K, 2304, 5120, 64, false, "q2k gate"},   {QType::Q3_K, 5120, 2304, 48, true, "q3k down"},
      {QType::Q4_K, 5120, 2304, 77, false, "q4k down"},
      {QType::MXFP4, 2304, 5120, 64, false, "mxfp4 gate"}, {QType::MXFP4, 5120, 2304, 77, true, "mxfp4 down"},
      {QType::BF16, 512, 5120, 48, false, "compressor"},  {QType::F16, 256, 1280, 70, false, "f16"},
      {QType::F32, 384, 5120, 36, false, "router f32"},
  };
  int fails = 0;
  auto& dev = ms::Device::get();
  for (const Case& c : cases) {
    auto W = ref::random_blocks(c.t, (int64_t)c.rows * c.cols, 3 + c.rows);
    auto X = randvec((size_t)c.n * c.cols, 11 + c.n);
    auto Y0 = randvec((size_t)c.n * c.rows, 12);
    std::vector<float> wd((size_t)c.rows * c.cols);
    const size_t rb = ms::q::row_bytes(c.t, c.cols);
    for (int r = 0; r < c.rows; r++) ref::dequant_row(c.t, W.data() + rb * r, wd.data() + (size_t)r * c.cols, c.cols);
    Buffer bw = upload(W.data(), W.size()), bx = upload(X.data(), X.size() * 4), by = upload(Y0.data(), Y0.size() * 4);
    { ms::Enc e; ms::q::encode_matmul(e, c.t, bw, c.rows, c.cols, bx, by, c.n, c.acc); e.wait(); }
    const float* got = (const float*)by.cpu();
    double err_h = 0, err_f = 0;
    for (int t = 0; t < c.n; t++)
      for (int r = 0; r < c.rows; r++) {
        const float* w = wd.data() + (size_t)r * c.cols;
        const float* x = X.data() + (size_t)t * c.cols;
        double sh = 0, sf = 0, mag = 0;
        for (int k = 0; k < c.cols; k++) {
          sh += (double)(c.t == QType::F32 ? w[k] : r16(w[k])) * r16(x[k]);
          sf += (double)w[k] * x[k];
          mag += std::fabs((double)w[k] * x[k]);
        }
        double base = c.acc ? Y0[(size_t)t * c.rows + r] : 0;
        if (c.acc) mag += std::fabs(base);
        double g = got[(size_t)t * c.rows + r];
        err_h = std::max(err_h, std::fabs(g - (sh + base)) / (mag + 1e-12));
        err_f = std::max(err_f, std::fabs(g - (sf + base)) / (mag + 1e-12));
      }
    bool ok = err_h <= 1e-5 && err_f <= 2e-3;
    printf("  %-8s %-14s [%5d -> %5d] n=%-4d err(half-exact) %.2e  err(vs F32) %.2e  %s\n", ms::q::type_name(c.t),
           c.what, c.cols, c.rows, c.n, err_h, err_f, ok ? "ok" : "FAIL");
    fails += !ok;
    dev.release(bw); dev.release(bx); dev.release(by);
  }
  fails += test_matmul_h_batch(dev);
  printf(fails ? "FAILED (%d)\n" : "all OK\n", fails);
  return fails ? 1 : 0;
}
