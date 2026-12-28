// CPU-only ctest simulating q_moe_down_t_r_b and q_moe_down_t_r_dedup for MXFP4 and IQ1_S (plus IQ2_XXS, Q3_K,
// Q4_K) with shared experts across n = 2..8. Asserts 0-ULP bitwise identity between both kernels (including odd nb
// lane transposition, 4-token MXFP4 chunking, and both ind_buf-partitioned and flat UniqueGuDesc tables) and
// numerical parity against double-precision reference matvec using ref::dequant_row.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "kernels/quant.hpp"
#include "kernels/quant_grids.h"
#include "ref/dequant.hpp"

using ms::q::QType;
namespace mq = ms::q;

static_assert(sizeof(mq::UniqueGuDesc) == 64, "UniqueGuDesc must be 64 bytes to match QDecUniqueGu");
static_assert(112 * sizeof(mq::UniqueGuDesc) <= 8192, "112 UniqueGuDesc entries must fit in 8192 B uniq_tbl");

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
      std::abort();                                                                      \
    }                                                                                    \
  } while (0)

namespace {

const uint64_t kIQ1SGrid[2048] = {Q_IQ1S_GRID_VALUES};

inline uint16_t rd16(const uint8_t* p) {
  uint16_t v;
  memcpy(&v, p, 2);
  return v;
}

inline uint32_t f32_bits(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return u;
}

inline float dot4(const float a[4], const float b[4]) {
  return ((a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]) + a[3] * b[3];
}

// Deterministic 32-lane simd_sum reduction model (same tree used by both kernels).
inline float simd_sum_32(const float lane_val[32]) {
  float v[32];
  for (int i = 0; i < 32; i++) v[i] = lane_val[i];
  for (int stride = 16; stride >= 1; stride >>= 1) {
    for (int i = 0; i < stride; i++) v[i] = v[i] + v[i + stride];
  }
  return v[0];
}

// ---- Exact CPU mirrors of QB_MXFP4 and QB_IQ1S_T<16> lane block dots ----
inline float mxfp4_e8m0_half(uint8_t x) {
  const uint32_t bits = x < 2u ? (0x00200000u << uint32_t(x)) : ((uint32_t(x) - 1u) << 23);
  float f;
  memcpy(&f, &bits, 4);
  return f;
}

inline float mxfp4_fp4_val(uint32_t nib) {
  const int v = int((0xC8643210u >> ((nib & 7u) * 4u)) & 0xFu);
  return float((nib & 8u) ? -v : v);
}

struct Mxfp4Block {
  float q0[4], q1[4];
  float d;
};

Mxfp4Block unpack_mxfp4(const uint8_t* b, int sub) {
  const uint8_t* p = b + 1 + 4 * sub;
  Mxfp4Block u;
  for (int i = 0; i < 4; i++) {
    u.q0[i] = mxfp4_fp4_val(p[i] & 15u);
    u.q1[i] = mxfp4_fp4_val(p[i] >> 4);
  }
  u.d = mxfp4_e8m0_half(b[0]);
  return u;
}

float dot_mxfp4_block(const Mxfp4Block& u, const float* xb, int sub) {
  const float* x0 = xb + 4 * sub;
  const float* x1 = xb + 16 + 4 * sub;
  return u.d * (dot4(u.q0, x0) + dot4(u.q1, x1));
}

float dot_mxfp4_direct(const uint8_t* b, int sub, const float* xb) {
  return dot_mxfp4_block(unpack_mxfp4(b, sub), xb, sub);
}

struct Iq1sRawHdr {
  uint16_t d_bits;
  uint16_t qh;
  uint32_t qs;
};

Iq1sRawHdr load_raw_iq1s(const uint8_t* b, int sub) {
  // QB_IQ1S_T<16>: EPL = 16, G = 2
  const int ib = (16 * sub) >> 5;
  const int l0 = ((16 * sub) & 31) >> 3;
  return Iq1sRawHdr{rd16(b), rd16(b + 34 + 2 * ib), uint32_t(rd16(b + 2 + 4 * ib + l0))};
}

float dot_raw_iq1s(const Iq1sRawHdr& h, int sub, const float* xb) {
  const int l0 = ((16 * sub) & 31) >> 3;
  const float* xp = xb + 16 * sub;
  float xsum = 0.f;
  for (int k = 0; k < 4; k++) {
    xsum += xp[4 * k + 0] + xp[4 * k + 1] + xp[4 * k + 2] + xp[4 * k + 3];
  }
  float s = 0.f;
  for (int g = 0; g < 2; g++) {
    const uint32_t idx = ((h.qs >> (8 * g)) & 0xFFu) | (((uint32_t(h.qh) >> (3 * (l0 + g))) & 7u) << 8);
    const int8_t* gv = reinterpret_cast<const int8_t*>(&kIQ1SGrid[idx]);
    float w0[4] = {(float)gv[0], (float)gv[1], (float)gv[2], (float)gv[3]};
    float w1[4] = {(float)gv[4], (float)gv[5], (float)gv[6], (float)gv[7]};
    s += dot4(w0, xp + 8 * g) + dot4(w1, xp + 8 * g + 4);
  }
  const float dl = ref::fp16_to_f32(h.d_bits) * float(2 * ((h.qh >> 12) & 7) + 1);
  const float delta = (h.qh & 0x8000u) ? -0.125f : 0.125f;
  return dl * (s + delta * xsum);
}

// Generic dequant-based block-lane dot for IQ2_XXS, Q3_K, Q4_K (QK=256, LPB=16, EPL=16).
float dot_deq_block_lane(QType qt, const uint8_t* b, int sub, const float* xb) {
  float w[256];
  ref::dequant_row(qt, b, w, 256);
  const float* wp = w + 16 * sub;
  const float* xp = xb + 16 * sub;
  return (dot4(wp + 0, xp + 0) + dot4(wp + 4, xp + 4)) + (dot4(wp + 8, xp + 8) + dot4(wp + 12, xp + 12));
}

struct TypeParams {
  QType qt;
  int qk;
  int bb;
  int lpb;
  int max_t;
};

TypeParams params_for(QType qt) {
  switch (qt) {
    case QType::MXFP4:   return {qt, 32, 17, 4, 4};
    case QType::IQ1_S:   return {qt, 256, 50, 16, 8};
    case QType::IQ2_XXS: return {qt, 256, 66, 16, 8};
    case QType::Q3_K:    return {qt, 256, 110, 16, 8};
    case QType::Q4_K:    return {qt, 256, 144, 16, 8};
    default: CHECK(false && "unsupported type"); return {};
  }
}

void fill_rand(std::vector<float>& v, uint64_t seed) {
  for (float& x : v) {
    seed = seed * 6364136223846793005ull + 1442695040888963407ull;
    x = ((float)(int32_t)(seed >> 33) / 1073741824.f) * 0.5f;
  }
}

void test_case(QType qt, int n, bool use_ind) {
  const TypeParams tp = params_for(qt);
  const int rows = 16;  // representative subset of kExpertDim=5120 rows
  const int inter = mq::kExpertInter;  // 2304
  const int n_routed = mq::kMaxRouted;  // 6
  const int nb = inter / tp.qk;
  const int bpi = 32 / tp.lpb;
  const int nu = nb * n_routed;
  const size_t rb = mq::row_bytes(qt, inter);
  CHECK(rb == (size_t)nb * tp.bb);

  // Verify threadgroup memory budget for this (qt, n)
  const int chunk_t = std::min(n, tp.max_t);
  const size_t tg_bytes = (size_t)chunk_t * n_routed * nb * tp.lpb * sizeof(float);
  CHECK(tg_bytes % 16 == 0);
  CHECK(tg_bytes <= 30720);

  // Build NU unique experts with shared routing across tokens (mix of n_uses = 1, 2, >= 3).
  const int NU = 11;
  std::vector<std::vector<uint8_t>> down_mats(NU);
  for (int u = 0; u < NU; u++) {
    down_mats[u] = ref::random_blocks(qt, (int64_t)rows * inter, 500u + (uint32_t)qt * 31u + (uint32_t)u * 7u);
  }

  // Assign 6 distinct experts per token with deliberate sharing across tokens.
  std::vector<int> slot_exp((size_t)n * n_routed);
  std::vector<mq::UniqueGuDesc> tmp_u(NU);
  for (int u = 0; u < NU; u++) {
    tmp_u[u] = {};
    tmp_u[u].d = (uint64_t)u;  // store expert index in .d for CPU simulation
  }
  for (int t = 0; t < n; t++) {
    for (int k = 0; k < n_routed; k++) {
      // Shift by (t / 2 + k) so adjacent tokens share many experts and some experts have n_uses == 1, 2, or >= 3.
      int u = (t + k + (t % 3 == 0 ? 0 : 1)) % NU;
      // Ensure distinct experts within the same token.
      bool dup = true;
      while (dup) {
        dup = false;
        for (int pk = 0; pk < k; pk++) {
          if (slot_exp[(size_t)t * n_routed + pk] == u) {
            u = (u + 1) % NU;
            dup = true;
            break;
          }
        }
      }
      slot_exp[(size_t)t * n_routed + k] = u;
      tmp_u[u].tk[tmp_u[u].n_uses++] = (uint32_t)((t << 4) | k);
    }
  }

  // Populate uniq_tbl either partitioned (with stale garbage in unused tail slots!) or flat.
  std::vector<mq::UniqueGuDesc> utbl(112);
  // Pre-fill with stale garbage to verify ind_buf bounds prevent stale reads.
  for (auto& d : utbl) {
    d.g = 0xDEADBEEFull;
    d.u = 0xDEADBEEFull;
    d.d = 999999ull;
    d.n_uses = 7u;
    for (int j = 0; j < 8; j++) d.tk[j] = 0xFFFFFFFFu;
  }
  uint32_t ind[16] = {};
  const uint32_t kGuTiles = (inter + 7u) / 8u;
  if (use_ind) {
    uint32_t nu1 = 0, nuM = 0;
    for (int u = 0; u < NU; u++) {
      if (tmp_u[u].n_uses == 1u) utbl[nu1++] = tmp_u[u];
      else if (tmp_u[u].n_uses >= 2u) utbl[48u + nuM++] = tmp_u[u];
    }
    ind[0] = kGuTiles * nu1;
    ind[3] = kGuTiles * nuM;
  } else {
    uint32_t nu_all = 0;
    for (int u = 0; u < NU; u++) {
      if (tmp_u[u].n_uses > 0u) utbl[nu_all++] = tmp_u[u];
    }
    for (uint32_t u = nu_all; u < (uint32_t)(n * n_routed); u++) utbl[u].n_uses = 0u;
  }

  std::vector<float> h((size_t)n * n_routed * inter);
  std::vector<float> y0((size_t)n * rows);
  fill_rand(h, 1001u + (uint64_t)n * 17u);
  fill_rand(y0, 2002u + (uint64_t)n * 19u);

  std::vector<float> y_b = y0;
  std::vector<float> y_dedup = y0;

  // 1) Simulate q_moe_down_t_r_b (ks = 1)
  for (int t = 0; t < n; t++) {
    const float* ht = h.data() + (size_t)t * n_routed * inter;
    for (int row = 0; row < rows; row++) {
      float lane_acc[32] = {};
      for (int lane = 0; lane < 32; lane++) {
        const int sub = lane % tp.lpb;
        const int slot = lane / tp.lpb;
        float acc = 0.f;
        for (int u = slot; u < nu; u += bpi) {
          const int e = u / nb;
          const int ib = u - e * nb;
          const int exp_id = slot_exp[(size_t)t * n_routed + e];
          const uint8_t* D0 = down_mats[exp_id].data() + (size_t)row * rb + (size_t)ib * tp.bb;
          const float* xb = ht + (size_t)e * inter + (size_t)ib * tp.qk;
          float val = 0.f;
          if (qt == QType::MXFP4) val = dot_mxfp4_direct(D0, sub, xb);
          else if (qt == QType::IQ1_S) val = dot_raw_iq1s(load_raw_iq1s(D0, sub), sub, xb);
          else val = dot_deq_block_lane(qt, D0, sub, xb);
          acc += val;
        }
        lane_acc[lane] = acc;
      }
      y_b[(size_t)t * rows + row] += simd_sum_32(lane_acc);
    }
  }

  // 2) Simulate q_moe_down_t_r_dedup (exact replay in threadgroup memory)
  std::vector<float> tg_buf((size_t)chunk_t * n_routed * nb * tp.lpb, 0.f);
  const uint32_t n_u1 = use_ind ? (ind[0] / kGuTiles) : (uint32_t)(n * n_routed);
  const uint32_t n_uM = use_ind ? (ind[3] / kGuTiles) : 0u;
  const uint32_t total_u = n_u1 + n_uM;
  for (int row = 0; row < rows; row++) {
    for (int t0 = 0; t0 < n; t0 += tp.max_t) {
      const int nt = std::min(tp.max_t, n - t0);
      // Stage phase
      for (uint32_t ui = 0; ui < total_u; ui++) {
        const uint32_t u_idx = (use_ind && ui >= n_u1) ? (48u + (ui - n_u1)) : ui;
        const uint32_t n_uses = utbl[u_idx].n_uses;
        if (n_uses == 0u) {
          if (!use_ind) break;
          continue;
        }
        int active_tk[8], active_s[8], n_act = 0;
        for (uint32_t j = 0; j < n_uses; j++) {
          const uint32_t pk = utbl[u_idx].tk[j];
          const int t = (int)(pk >> 4);
          if (t >= t0 && t < t0 + nt) {
            const int k = (int)(pk & 15u);
            active_tk[n_act] = t * n_routed + k;
            active_s[n_act] = (t - t0) * n_routed + k;
            n_act++;
          }
        }
        if (n_act == 0) continue;
        const int exp_id = (int)utbl[u_idx].d;
        CHECK(exp_id >= 0 && exp_id < NU);
        const uint8_t* Drow = down_mats[exp_id].data() + (size_t)row * rb;
        for (int lane = 0; lane < 32; lane++) {
          const int sub = lane % tp.lpb;
          const int slot = lane / tp.lpb;
          for (int ib = slot; ib < nb; ib += bpi) {
            const uint8_t* D0 = Drow + (size_t)ib * tp.bb;
            if (qt == QType::MXFP4) {
              const Mxfp4Block blk = unpack_mxfp4(D0, sub);
              for (int j = 0; j < n_act; j++) {
                const float* xb = h.data() + (size_t)active_tk[j] * inter + (size_t)ib * tp.qk;
                tg_buf[((size_t)active_s[j] * nb + ib) * tp.lpb + sub] = dot_mxfp4_block(blk, xb, sub);
              }
            } else if (qt == QType::IQ1_S) {
              const Iq1sRawHdr rh = load_raw_iq1s(D0, sub);
              for (int j = 0; j < n_act; j++) {
                const float* xb = h.data() + (size_t)active_tk[j] * inter + (size_t)ib * tp.qk;
                tg_buf[((size_t)active_s[j] * nb + ib) * tp.lpb + sub] = dot_raw_iq1s(rh, sub, xb);
              }
            } else {
              for (int j = 0; j < n_act; j++) {
                const float* xb = h.data() + (size_t)active_tk[j] * inter + (size_t)ib * tp.qk;
                tg_buf[((size_t)active_s[j] * nb + ib) * tp.lpb + sub] = dot_deq_block_lane(qt, D0, sub, xb);
              }
            }
          }
        }
      }
      // Replay phase
      for (int lt = 0; lt < nt; lt++) {
        float lane_acc[32] = {};
        const int base = lt * nu;
        for (int lane = 0; lane < 32; lane++) {
          const int sub = lane % tp.lpb;
          const int slot = lane / tp.lpb;
          float acc = 0.f;
          for (int u = slot; u < nu; u += bpi) {
            acc += tg_buf[((size_t)(base + u)) * tp.lpb + sub];
          }
          lane_acc[lane] = acc;
        }
        y_dedup[(size_t)(t0 + lt) * rows + row] += simd_sum_32(lane_acc);
      }
    }
  }

  // 3) Assert 0-ULP bitwise identity between q_moe_down_t_r_b and q_moe_down_t_r_dedup
  int diff_bits = 0;
  for (size_t i = 0; i < y_b.size(); i++) {
    if (f32_bits(y_b[i]) != f32_bits(y_dedup[i])) diff_bits++;
  }
  CHECK(diff_bits == 0);

  // 4) Double-precision reference matvec via ref::dequant_row
  std::vector<float> w_deq(inter);
  double max_norm_err = 0.0;
  for (int t = 0; t < n; t++) {
    for (int row = 0; row < rows; row++) {
      double ref_sum = (double)y0[(size_t)t * rows + row];
      double ref_mag = std::fabs(ref_sum);
      for (int k = 0; k < n_routed; k++) {
        const int exp_id = slot_exp[(size_t)t * n_routed + k];
        ref::dequant_row(qt, down_mats[exp_id].data() + (size_t)row * rb, w_deq.data(), inter);
        const float* hk = h.data() + ((size_t)t * n_routed + k) * inter;
        for (int c = 0; c < inter; c++) {
          const double p = (double)w_deq[c] * (double)hk[c];
          ref_sum += p;
          ref_mag += std::fabs(p);
        }
      }
      const double err = std::fabs((double)y_dedup[(size_t)t * rows + row] - ref_sum) / (ref_mag + 1e-12);
      max_norm_err = std::max(max_norm_err, err);
    }
  }
  CHECK(max_norm_err <= 5e-5);
  printf("  cpu moe_down_dedup %-7s n=%d ind=%d tg=%5zu B  diff_bits=%d  ref_err=%.2e  OK\n",
         mq::type_name(qt), n, use_ind ? 1 : 0, tg_bytes, diff_bits, max_norm_err);
}

}  // namespace

int main() {
  for (QType qt : {QType::MXFP4, QType::IQ1_S, QType::IQ2_XXS, QType::Q3_K, QType::Q4_K}) {
    for (int n = 2; n <= 8; n++) {
      test_case(qt, n, true);
      test_case(qt, n, false);
    }
  }
  printf("test_moe_down_dedup_cpu: all checks OK\n");
  return 0;
}
