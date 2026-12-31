#pragma once
// Runtime switches for chunked-prefill (n > mvn_max) kernel fusions.
// Master switch MACSEEK_PF_FUSE defaults to 1 (verified bit-exact on Apple Silicon Metal 4; set 0 to roll back).
// Individual stage flags override the master switch when set and non-empty.
#include "core/env.hpp"

namespace ms {

struct PrefillFuseOpts {
  bool woa = true;             // MACSEEK_PF_FUSE_WOA: strided FP16 wo_a -> oa_use, skip P.otmp / m_ungroup / L.o_b f32->f16
  bool hc_norm = true;         // MACSEEK_PF_FUSE_HC_NORM: FP16 output from arch_hc_post_pre_n & q_a_norm arch_rmsnorm
  bool router = true;          // MACSEEK_PF_FUSE_ROUTER: single FP16 conversion of P.x shared by L.gate_inp & L[l+1].gate_inp
  bool moe_overwrite = true;   // MACSEEK_PF_FUSE_MOE_OVERWRITE: overwrite=1 on MoE group 0, skip fill(P.sub)

  static PrefillFuseOpts from_env() {
    const long master = env_int("MACSEEK_PF_FUSE", 1) != 0 ? 1 : 0;
    PrefillFuseOpts o;
    o.woa = env_int("MACSEEK_PF_FUSE_WOA", master) != 0;
    o.hc_norm = env_int("MACSEEK_PF_FUSE_HC_NORM", master) != 0;
    o.router = env_int("MACSEEK_PF_FUSE_ROUTER", master) != 0;
    o.moe_overwrite = env_int("MACSEEK_PF_FUSE_MOE_OVERWRITE", master) != 0;
    return o;
  }
};

}  // namespace ms
