// Verify indexer parity tests:
//   1. attn_idx_hist_u unit tests across mode=0/1/2 with -INFINITY holes, 0.0f/-0.0f, +INFINITY, ties, len < 512.
//   2. encode_index_verify (MACSEEK_VERIFY_IDX_OPT=0 vs 1 vs sequential encode_index_decode vs CPU attnref):
//      0-ULP bit-exact dec_scores, dec_bscores, dec_hist, topk, and cand_list parity across n = 1..8 (incl. odd
//      n = 3, 5, 7), full-scan layers (L2 ratio-2, L20 ratio-1 cand_src with last-block pinning), candidate-list
//      layers (L24 union creation, L28 union reuse), len < 512, crossing len = 512, ties, and -INFINITY holes.
#include "attn_test_util.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace at;

namespace {

struct HistUArgs { int per_tg, sc_stride, start, ratio, mode; };

inline uint32_t cpu_fkey(float f) {
  if (f == -INFINITY || std::isnan(f)) return 0u;
  uint32_t u = 0;
  memcpy(&u, &f, 4);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static std::vector<uint32_t> cpu_hist(const float* sc, int nn) {
  std::vector<uint32_t> h(4096, 0u);
  for (int i = 0; i < nn; i++) {
    uint32_t kk = cpu_fkey(sc[i]);
    if (kk != 0u) h[kk >> 20]++;
  }
  return h;
}

static bool bits_equal_f32(const float* a, const float* b, int n, int* first_idx = nullptr) {
  for (int i = 0; i < n; i++) {
    if (memcmp(&a[i], &b[i], 4) != 0) {
      if (first_idx) *first_idx = i;
      return false;
    }
  }
  return true;
}

static void zero_hist(A::State& st) {
  memset(st.dec_hist.cpu(), 0, st.dec_hist.size);
}

static bool hist_is_zero(const A::State& st, int n, bool cs) {
  const uint32_t* h = (const uint32_t*)st.dec_hist.cpu();
  for (int q = 0; q < n; q++) {
    for (int b = 0; b < 4096; b++) {
      if (h[(size_t)q * 8192 + b] != 0u) return false;
      if (cs && h[(size_t)q * 8192 + 4096 + b] != 0u) return false;
    }
  }
  return true;
}

// ---- 1. Direct unit test of attn_idx_hist_u across mode = 0, 1, 2 ----
static void test_hist_u_unit() {
  printf("attn_idx_hist_u unit tests (mode=0/1/2, -inf holes, 0.0f, +inf, ties, len < 512)\n");
  A::Options o;
  o.max_pos = 16384;
  o.max_chunk = 64;
  A::State st;
  A::init(st, o);
  const int sc_stride = o.max_pos + A::kRowPad;
  const int max_blocks = (o.max_pos + A::kCandBS - 1) / A::kCandBS;
  const int bsc_stride = max_blocks + A::kRowPad;
  const int per_tg = 4096;
  Rng r(101);

  for (int n : {1, 2, 3, 5, 7, 8}) {
    // mode = 1 (full-scan keys) & mode = 2 (Layer 20 blocks)
    for (int start : {10, 508, 6000}) {
      const int ratio = 1;
      const int nvirt_max = (start + n) / ratio;
      const int nblocks_max = (nvirt_max + A::kCandBS - 1) / A::kCandBS;
      float* sc_buf = (float*)st.dec_scores.cpu();
      float* bsc_buf = (float*)st.dec_bscores.cpu();
      for (int q = 0; q < n; q++) {
        const int len_q = (start + q + 1) / ratio;
        const int nb_q = (len_q + 7) / 8;
        float* sc_q = sc_buf + (size_t)q * sc_stride;
        float* bsc_q = bsc_buf + (size_t)q * bsc_stride;
        for (int i = 0; i < len_q; i++) {
          int kind = i % 7;
          if (kind == 0) sc_q[i] = -INFINITY;
          else if (kind == 1) sc_q[i] = 0.0f;
          else if (kind == 2) sc_q[i] = -0.0f;
          else if (kind == 3) sc_q[i] = 2.5f;  // ties
          else sc_q[i] = r.normal(2.0f);
        }
        for (int b = 0; b < nb_q; b++) {
          float bm = -INFINITY;
          for (int j = 0; j < 8 && b * 8 + j < len_q; j++) bm = std::max(bm, sc_q[b * 8 + j]);
          if (len_q > 0 && b == (len_q - 1) / 8) bm = INFINITY;
          bsc_q[b] = bm;
        }
      }
      zero_hist(st);
      {
        Enc e;
        HistUArgs hu1{per_tg, sc_stride, start, ratio, 1};
        e.set_pipeline("attn_idx_hist_u");
        e.set_buffer(0, st.dec_scores); e.set_buffer(1, st.dec_hist);
        e.set_buffer(2, st.ucount); e.set_value(3, hu1);
        e.dispatch_groups((nvirt_max + per_tg - 1) / per_tg, n, 1, 256);
        HistUArgs hu2{per_tg, bsc_stride, start, ratio, 2};
        e.set_buffer(0, st.dec_bscores); e.set_value(3, hu2);
        e.dispatch_groups((nblocks_max + per_tg - 1) / per_tg, n, 1, 256);
        e.wait();
      }
      bool ok = true;
      const uint32_t* h_gpu = (const uint32_t*)st.dec_hist.cpu();
      for (int q = 0; q < n; q++) {
        const int len_q = (start + q + 1) / ratio;
        const int nb_q = (len_q + 7) / 8;
        auto ref1 = cpu_hist(sc_buf + (size_t)q * sc_stride, len_q);
        auto ref2 = cpu_hist(bsc_buf + (size_t)q * bsc_stride, nb_q);
        if (memcmp(h_gpu + (size_t)q * 8192, ref1.data(), 4096 * 4) != 0) ok = false;
        if (memcmp(h_gpu + (size_t)q * 8192 + 4096, ref2.data(), 4096 * 4) != 0) ok = false;
      }
      char msg[128];
      snprintf(msg, sizeof msg, "attn_idx_hist_u mode=1/2 n=%d start=%d", n, start);
      check(ok, msg);
    }

    // mode = 0 (union list, indirect dispatch via ucount at offset 32)
    {
      const int uc = 620;  // nvirt = 4960 (> 4096 -> 2 TGs along x)
      const int nvirt = uc * 8;
      int* ucnt = (int*)st.ucount.cpu();
      ucnt[0] = uc;
      ucnt[8] = (nvirt + per_tg - 1) / per_tg;
      ucnt[9] = n;
      ucnt[10] = 1;
      float* sc_buf = (float*)st.dec_scores.cpu();
      for (int q = 0; q < n; q++) {
        float* sc_q = sc_buf + (size_t)q * sc_stride;
        for (int i = 0; i < nvirt; i++) {
          if ((i % 5) == (q % 5)) sc_q[i] = -INFINITY;
          else if ((i % 11) == 0) sc_q[i] = 0.0f;
          else sc_q[i] = r.normal(1.5f);
        }
      }
      zero_hist(st);
      {
        Enc e;
        HistUArgs hu0{per_tg, sc_stride, 6000, 1, 0};
        e.set_pipeline("attn_idx_hist_u");
        e.set_buffer(0, st.dec_scores); e.set_buffer(1, st.dec_hist);
        e.set_buffer(2, st.ucount); e.set_value(3, hu0);
        e.dispatch_indirect(st.ucount, 32, 256);
        e.wait();
      }
      bool ok = true;
      const uint32_t* h_gpu = (const uint32_t*)st.dec_hist.cpu();
      for (int q = 0; q < n; q++) {
        auto ref0 = cpu_hist(sc_buf + (size_t)q * sc_stride, nvirt);
        if (memcmp(h_gpu + (size_t)q * 8192, ref0.data(), 4096 * 4) != 0) ok = false;
      }
      char msg[128];
      snprintf(msg, sizeof msg, "attn_idx_hist_u mode=0 indirect n=%d nvirt=%d", n, nvirt);
      check(ok, msg);
    }
  }
}

struct VerifySnap {
  std::vector<std::vector<float>> scores;
  std::vector<std::vector<float>> bscores;
  std::vector<std::vector<uint32_t>> hist0;
  std::vector<std::vector<uint32_t>> hist1;
  std::vector<std::vector<int>> topk;
  std::vector<std::vector<int>> cand;
  bool hist_zeroed = false;
};

static VerifySnap run_verify_once(A::State& st, int L, const Buffer& iq, const Buffer& iw, int start, int n, int opt_val) {
  char env_buf[4];
  snprintf(env_buf, sizeof env_buf, "%d", opt_val);
  setenv("MACSEEK_VERIFY_IDX_OPT", env_buf, 1);

  const int r = A::ratio_of(L);
  const bool lm = A::uses_cand(L), cs = A::is_cand_source(L);
  const int sc_stride = st.opt.max_pos + A::kRowPad;
  const int max_blocks = (st.opt.max_pos + A::kCandBS - 1) / A::kCandBS;
  const int bsc_stride = max_blocks + A::kRowPad;
  const int per_tg = 4096;

  zero_hist(st);
  {
    Enc e;
    A::encode_index_verify(e, st, L, iq, iw, start, n);
    e.wait();
  }

  VerifySnap snap;
  snap.hist_zeroed = hist_is_zero(st, n, cs);
  snap.scores.resize(n);
  snap.bscores.resize(n);
  snap.hist0.resize(n);
  snap.hist1.resize(n);
  snap.topk.resize(n);
  snap.cand.resize(n);

  const int nvirt_u = lm ? (((const int*)st.ucount.cpu())[0] * 8) : 0;
  const int nvirt_max = (start + n) / r;
  const int nblocks_max = (nvirt_max + A::kCandBS - 1) / A::kCandBS;

  for (int q = 0; q < n; q++) {
    const int len_q = (start + q + 1) / r;
    const int nb_q = (len_q + A::kCandBS - 1) / A::kCandBS;
    const int nn = lm ? (n >= 2 ? nvirt_u : std::min(nb_q, A::kCandBlocks) * A::kCandBS) : len_q;
    const float* sc_q = (const float*)st.dec_scores.cpu() + (size_t)q * sc_stride;
    snap.scores[q].assign(sc_q, sc_q + nn);
    if (cs) {
      const float* bsc_q = (const float*)st.dec_bscores.cpu() + (size_t)q * bsc_stride;
      snap.bscores[q].assign(bsc_q, bsc_q + nb_q);
    }
    const int* tk_q = (const int*)st.topk.cpu() + (size_t)q * A::kTopk;
    snap.topk[q].assign(tk_q, tk_q + A::kTopk);
    if (cs) {
      const int* cl_q = (const int*)st.cand_list.cpu() + (size_t)q * A::kCandBlocks;
      snap.cand[q].assign(cl_q, cl_q + A::kCandBlocks);
    }
  }

  // Run attn_idx_hist_u on the produced scores/bscores to inspect dec_hist directly
  if (n >= 2 || !lm) {
    zero_hist(st);
    {
      Enc e;
      e.set_pipeline("attn_idx_hist_u");
      e.set_buffer(1, st.dec_hist);
      e.set_buffer(2, st.ucount);
      if (lm) {
        HistUArgs hu0{per_tg, sc_stride, start, r, 0};
        e.set_buffer(0, st.dec_scores); e.set_value(3, hu0);
        e.dispatch_indirect(st.ucount, 32, 256);
      } else {
        HistUArgs hu1{per_tg, sc_stride, start, r, 1};
        e.set_buffer(0, st.dec_scores); e.set_value(3, hu1);
        e.dispatch_groups((nvirt_max + per_tg - 1) / per_tg, n, 1, 256);
        if (cs) {
          HistUArgs hu2{per_tg, bsc_stride, start, r, 2};
          e.set_buffer(0, st.dec_bscores); e.set_value(3, hu2);
          e.dispatch_groups((nblocks_max + per_tg - 1) / per_tg, n, 1, 256);
        }
      }
      e.wait();
    }
    const uint32_t* h_gpu = (const uint32_t*)st.dec_hist.cpu();
    for (int q = 0; q < n; q++) {
      snap.hist0[q].assign(h_gpu + (size_t)q * 8192, h_gpu + (size_t)q * 8192 + 4096);
      if (cs) snap.hist1[q].assign(h_gpu + (size_t)q * 8192 + 4096, h_gpu + (size_t)q * 8192 + 8192);
    }
    zero_hist(st);
  }
  return snap;
}

static void fill_ikey(A::State& st, int slot, int rows, uint64_t seed, int mode) {
  // mode: 0 = random fp4-quantized halfs, 1 = all identical keys (ties), 2 = few discrete levels
  Rng r(seed);
  uint16_t* dst = (uint16_t*)st.ikey[slot].cpu();
  float base[128];
  if (mode == 1) {
    for (int i = 0; i < 128; i++) base[i] = r.normal(1.0f);
    R::fp4_sim_e8m0(base, 128);
  }
  for (int j = 0; j < rows; j++) {
    float k[128];
    if (mode == 1) {
      memcpy(k, base, sizeof k);
    } else if (mode == 2) {
      float lv = (float)(j % 5) - 2.0f;
      for (int i = 0; i < 128; i++) k[i] = lv;
    } else {
      for (int i = 0; i < 128; i++) k[i] = r.normal(1.0f);
      R::fp4_sim_e8m0(k, 128);
    }
    for (int i = 0; i < 128; i++) dst[(size_t)j * 128 + i] = R::f32_to_f16(k[i]);
  }
}

static void fill_q(const Buffer& iq, const Buffer& iw, int n, uint64_t seed, bool zero_w = false) {
  Rng r(seed);
  float* qp = (float*)iq.cpu();
  float* wp = (float*)iw.cpu();
  for (int q = 0; q < n; q++) {
    for (int i = 0; i < 32 * 128; i++) qp[(size_t)q * 32 * 128 + i] = r.normal(1.0f);
    for (int h = 0; h < 32; h++) wp[(size_t)q * 32 + h] = zero_w ? 0.0f : r.normal(1.0f);
  }
}

static void verify_against_ref(const A::State& st, int L, const Buffer& iq, const Buffer& iw,
                               const std::vector<float>& tab_yarn, int start, int n,
                               const std::vector<std::vector<int>>& cand_in,
                               const VerifySnap& s1, const VerifySnap& s0, const char* label) {
  const int r = A::ratio_of(L), sl = A::src_slot(A::kv_source_of(L));
  const bool lm = A::uses_cand(L), cs = A::is_cand_source(L);
  const int len_max = (start + n) / r;
  std::vector<float> keys_f32((size_t)len_max * R::ID);
  const uint16_t* ik = (const uint16_t*)st.ikey[sl].cpu();
  for (size_t i = 0; i < keys_f32.size(); i++) keys_f32[i] = h2f(ik[i]);

  bool ok_bits = s1.hist_zeroed && s0.hist_zeroed;
  bool ok_hist = true;
  bool ok_ref_tk = true;
  bool ok_ref_cb = true;
  double max_sc_err = 0.0;

  for (int q = 0; q < n; q++) {
    // 0-ULP bit-exact parity: OPT=1 vs OPT=0
    if (s1.scores[q].size() != s0.scores[q].size() ||
        !bits_equal_f32(s1.scores[q].data(), s0.scores[q].data(), (int)s1.scores[q].size())) ok_bits = false;
    if (cs && (s1.bscores[q].size() != s0.bscores[q].size() ||
               !bits_equal_f32(s1.bscores[q].data(), s0.bscores[q].data(), (int)s1.bscores[q].size()))) ok_bits = false;
    if (s1.topk[q] != s0.topk[q]) ok_bits = false;
    if (cs && s1.cand[q] != s0.cand[q]) ok_bits = false;

    // Histogram bit-exactness vs CPU
    if (!s1.hist0[q].empty()) {
      auto ref_h0 = cpu_hist(s1.scores[q].data(), (int)s1.scores[q].size());
      if (s1.hist0[q] != ref_h0 || s1.hist0[q] != s0.hist0[q]) ok_hist = false;
    }
    if (cs && !s1.hist1[q].empty()) {
      auto ref_h1 = cpu_hist(s1.bscores[q].data(), (int)s1.bscores[q].size());
      if (s1.hist1[q] != ref_h1 || s1.hist1[q] != s0.hist1[q]) ok_hist = false;
    }

    // CPU reference parity (attnref::index_scores, topk_sorted, candidate_blocks)
    const int pos = start + q;
    const int len_q = (pos + 1) / r;
    const float* cs_q = &tab_yarn[(size_t)pos * 64];
    const float* iq_q = (const float*)iq.cpu() + (size_t)q * 32 * 128;
    const float* iw_q = (const float*)iw.cpu() + (size_t)q * 32;
    float qq[32 * 128], ww[32];
    R::index_q(iq_q, iw_q, cs_q, st.opt.actq, qq, ww);
    // Round qq to half so CPU reference matches GPU half Qi input precision
    for (int i = 0; i < 32 * 128; i++) qq[i] = h2f(R::f32_to_f16(qq[i]));
    std::vector<float> ref_sc;
    R::index_scores(qq, ww, keys_f32.data(), len_q, ref_sc);

    if (lm) {
      std::vector<char> keep(len_q, 0);
      for (int b : cand_in[q]) {
        if (b < 0) continue;
        for (int i = b * 8; i < std::min(len_q, b * 8 + 8); i++) keep[i] = 1;
      }
      for (int i = 0; i < len_q; i++) if (!keep[i]) ref_sc[i] = -INFINITY;
    } else {
      for (int i = 0; i < len_q; i++) {
        max_sc_err = std::max(max_sc_err, (double)std::fabs(s1.scores[q][i] - ref_sc[i]));
      }
      if (cs && len_q > 0) {
        const int pin_b = (len_q - 1) / 8;
        if (!std::isinf(s1.bscores[q][pin_b]) || s1.bscores[q][pin_b] < 0) ok_ref_cb = false;
      }
    }

    auto ref_tk = R::topk_sorted(ref_sc, R::TOPK);
    ref_tk.resize(A::kTopk, -1);
    if (s1.topk[q] != ref_tk) ok_ref_tk = false;

    if (cs) {
      auto ref_cb = R::candidate_blocks(ref_sc, len_q);
      ref_cb.resize(A::kCandBlocks, -1);
      if (s1.cand[q] != ref_cb) ok_ref_cb = false;
    }
  }

  char msg[256];
  snprintf(msg, sizeof msg, "%s: 0-ULP OPT1==OPT0 (%d), hist (%d), ref topk (%d), ref cand (%d), max_sc_err %.2e",
           label, (int)ok_bits, (int)ok_hist, (int)ok_ref_tk, (int)ok_ref_cb, max_sc_err);
  check(ok_bits && ok_hist && ok_ref_tk && ok_ref_cb && max_sc_err < 1e-3, msg);
}

// ---- 2. Parity across n = 1..8, layers {2, 20, 24, 28}, len < 512, crossing 512, and deep ----
static void test_verify_layers_n1_to_8() {
  printf("encode_index_verify OPT=1 vs OPT=0 vs CPU attnref across n = 1..8\n");
  A::Options o;
  o.max_pos = 8192;
  o.max_chunk = 64;
  o.actq = true;
  A::State st;
  A::init(st, o);
  auto tab_yarn = R::rope_table(o.max_pos, true);
  auto& d = Device::get();
  Buffer iq = d.alloc(8 * 32 * 128 * 4);
  Buffer iw = d.alloc(8 * 32 * 4);

  fill_ikey(st, 0, o.max_pos / 2, 17, 0);  // L2 (ratio 2)
  fill_ikey(st, 3, o.max_pos, 29, 0);      // L20/L24/L28 (ratio 1)

  const int starts[] = {10, 508, 5000};
  for (int start : starts) {
    for (int n = 1; n <= 8; n++) {
      fill_q(iq, iw, n, (uint64_t)start * 31 + (uint64_t)n * 7);
      std::vector<std::vector<int>> cand_l20(n);

      for (int L : {2, 20, 24, 28}) {
        auto s0 = run_verify_once(st, L, iq, iw, start, n, 0);
        auto s1 = run_verify_once(st, L, iq, iw, start, n, 1);
        if (L == 20) cand_l20 = s1.cand;
        char lbl[96];
        snprintf(lbl, sizeof lbl, "L%d start=%d n=%d", L, start, n);
        verify_against_ref(st, L, iq, iw, tab_yarn, start, n, cand_l20, s1, s0, lbl);
      }

      // Check K=1 sequential encode_index_decode parity on L20 for n=3 and n=8
      if (n == 3 || n == 8) {
        auto s1 = run_verify_once(st, 20, iq, iw, start, n, 1);
        bool seq_ok = true;
        for (int q = 0; q < n; q++) {
          Buffer iq_q = iq.sub((size_t)q * 32 * 128 * 4, 32 * 128 * 4);
          Buffer iw_q = iw.sub((size_t)q * 32 * 4, 32 * 4);
          { Enc e; A::encode_index_decode(e, st, 20, iq_q, iw_q, start + q); e.wait(); }
          std::vector<int> tk((int*)st.topk.cpu(), (int*)st.topk.cpu() + A::kTopk);
          std::vector<int> cl((int*)st.cand_list.cpu(), (int*)st.cand_list.cpu() + A::kCandBlocks);
          if (tk != s1.topk[q] || cl != s1.cand[q]) seq_ok = false;
        }
        char msg[128];
        snprintf(msg, sizeof msg, "L20 start=%d n=%d OPT=1 == sequential K=1 encode_index_decode", start, n);
        check(seq_ok, msg);
      }
    }
  }
}

// ---- 3. Ties, all-zero scores, and disjoint candidate-list -INFINITY holes ----
static void test_verify_ties_and_holes() {
  printf("encode_index_verify ties, zero scores, and candidate-list -INFINITY holes\n");
  A::Options o;
  o.max_pos = 8192;
  o.max_chunk = 64;
  o.actq = true;
  A::State st;
  A::init(st, o);
  auto tab_yarn = R::rope_table(o.max_pos, true);
  auto& d = Device::get();
  Buffer iq = d.alloc(8 * 32 * 128 * 4);
  Buffer iw = d.alloc(8 * 32 * 4);

  // Case A: all keys identical -> exact ties across all positions (tests lowest-index tie-break)
  fill_ikey(st, 3, o.max_pos, 41, 1);
  for (int n : {3, 5, 8}) {
    fill_q(iq, iw, n, 700 + n);
    auto s0 = run_verify_once(st, 20, iq, iw, 2000, n, 0);
    auto s1 = run_verify_once(st, 20, iq, iw, 2000, n, 1);
    char lbl[96];
    snprintf(lbl, sizeof lbl, "ties(all-equal) L20 n=%d", n);
    verify_against_ref(st, 20, iq, iw, tab_yarn, 2000, n, {}, s1, s0, lbl);
  }

  // Case B: all-zero weights -> all valid scores == 0.0f (must NOT be skipped by attn_fkey(sc) == 0u)
  fill_ikey(st, 3, o.max_pos, 53, 0);
  for (int n : {3, 8}) {
    fill_q(iq, iw, n, 800 + n, true);
    auto s0 = run_verify_once(st, 20, iq, iw, 1200, n, 0);
    auto s1 = run_verify_once(st, 20, iq, iw, 1200, n, 1);
    char lbl[96];
    snprintf(lbl, sizeof lbl, "zero-scores L20 n=%d", n);
    verify_against_ref(st, 20, iq, iw, tab_yarn, 1200, n, {}, s1, s0, lbl);
  }

  // Case C: disjoint per-token cand_list on L24 -> -INFINITY holes & pair_mask == 0u sub-tile skips
  fill_ikey(st, 3, o.max_pos, 67, 2);
  for (int n : {3, 5, 8}) {
    fill_q(iq, iw, n, 900 + n);
    std::vector<std::vector<int>> cand_in(n, std::vector<int>(A::kCandBlocks, -1));
    int* cl_buf = (int*)st.cand_list.cpu();
    for (int q = 0; q < n; q++) {
      // Give each token a distinct stripe of blocks so many 32-key sub-tiles have pair_mask == 0u
      int cnt = 0;
      for (int b = q * 40; b < q * 40 + 32 && cnt < A::kCandBlocks; b++) cand_in[q][cnt++] = b;
      memcpy(cl_buf + (size_t)q * A::kCandBlocks, cand_in[q].data(), (size_t)A::kCandBlocks * 4);
    }
    auto s0 = run_verify_once(st, 24, iq, iw, 4000, n, 0);
    auto s1 = run_verify_once(st, 24, iq, iw, 4000, n, 1);
    char lbl[96];
    snprintf(lbl, sizeof lbl, "disjoint-cand-holes L24 n=%d", n);
    verify_against_ref(st, 24, iq, iw, tab_yarn, 4000, n, cand_in, s1, s0, lbl);
  }
}

}  // namespace

int main() {
  test_hist_u_unit();
  test_verify_layers_n1_to_8();
  test_verify_ties_and_holes();
  printf("\n%s (%d failures)\n", g_fail ? "FAILED" : "ALL OK", g_fail);
  return g_fail ? 1 : 0;
}
