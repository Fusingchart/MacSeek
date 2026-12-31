// Portable GGUF tensor quantization validation for DeepSeek-V4.1-Flash.
#include "model/ds41.hpp"

#include <cstdio>
#include <string>

#include "gguf/gguf.hpp"
#include "kernels/arch.hpp"
#include "kernels/quant.hpp"

namespace ms::ds41 {

using q::QType;

static std::string ln(int l, const char* s) { char b[128]; snprintf(b, sizeof b, "blk.%d.%s", l, s); return b; }

bool validate_gguf_types(const Gguf& g, int n_layers, std::string* err, const Gguf* engram_g) {
  if (err) err->clear();
  auto fail = [&](const std::string& msg) -> bool {
    if (err) *err = msg;
    return false;
  };
  auto fmt_type = [](GType gt) -> std::string {
    char buf[64];
    snprintf(buf, sizeof buf, "%s (%u)", type_name(gt), (unsigned)gt);
    return buf;
  };
  auto check_linear = [&](const TensorInfo* t) -> bool {
    const QType qt = (QType)(int)t->type;
    if (!q::matvec_supported(qt) || !q::matvec_exact_supported(qt) || !q::matmul_supported(qt)) {
      return fail("unsupported linear tensor type for '" + t->name + "': " + fmt_type(t->type));
    }
    return true;
  };
  auto check_f32 = [&](const TensorInfo* t) -> bool {
    if (t->type != GType::F32) {
      return fail("unsupported F32 tensor type for '" + t->name + "': " + fmt_type(t->type) + " (expected: F32)");
    }
    return true;
  };
  auto check_router = [&](const TensorInfo* t) -> bool {
    if (t->type != GType::F32 && t->type != GType::BF16) {
      return fail("unsupported router tensor type for '" + t->name + "': " + fmt_type(t->type) +
                  " (supported: F32, BF16)");
    }
    if (t->n_dims != 2 || t->ne[0] != 5120 || t->ne[1] != 384) {
      return fail("invalid router tensor shape for '" + t->name + "': expected [5120, 384], got " +
                  std::to_string(t->n_dims) + "D [" + std::to_string(t->ne[0]) + ", " +
                  std::to_string(t->ne[1]) + "]");
    }
    return true;
  };
  auto check_bias = [&](const TensorInfo* t) -> bool {
    if (!check_f32(t)) return false;
    if (t->nelements() < 384) {
      return fail("invalid router bias shape for '" + t->name + "': got " + std::to_string(t->nelements()) +
                  " elements (expected >= 384)");
    }
    return true;
  };
  auto check_idx_k = [&](const TensorInfo* t) -> bool {
    if (t->type != GType::BF16 && t->type != GType::Q8_0 && t->type != GType::F16 && t->type != GType::F32) {
      return fail("unsupported indexer.attn_k tensor type for '" + t->name + "': " + fmt_type(t->type) +
                  " (supported: BF16, Q8_0, F16, F32)");
    }
    return true;
  };
  auto req = [&](const std::string& name) -> const TensorInfo* {
    const TensorInfo* t = g.find(name);
    if (!t) fail("missing required tensor '" + name + "'");
    return t;
  };
  auto check_role = [&](const std::string& name, bool required, auto&& check_fn) -> bool {
    const TensorInfo* t = required ? req(name) : g.find(name);
    if (!t) return !required;
    return check_fn(t);
  };

  if (n_layers <= 0) return fail("invalid layer count " + std::to_string(n_layers));

  if (const TensorInfo* t = req("token_embd.weight"); !t) return false;
  else if (!arch::embed_supported((int)t->type)) {
    return fail("unsupported token_embd tensor type for '" + t->name + "': " + fmt_type(t->type) +
                " (supported: Q6_K, Q5_K, Q8_0, BF16, F16)");
  }
  const TensorInfo* engram_t = g.find("per_layer_token_embd.weight");
  if (!engram_t && engram_g) engram_t = engram_g->find("per_layer_token_embd.weight");
  if (!engram_t) return fail("missing required tensor 'per_layer_token_embd.weight'");
  if (!arch::engram_row_supported((int)engram_t->type)) {
    return fail("unsupported engram tensor type for '" + engram_t->name + "': " + fmt_type(engram_t->type) +
                " (supported: IQ4_NL, Q4_K, Q3_K, Q2_K, Q5_K, Q6_K, Q8_0, BF16, F8_E4M3)");
  }
  if (!check_role("output.weight", true, check_linear)) return false;
  if (!check_role("output_norm.weight", true, check_f32)) return false;

  static constexpr const char* kReqLinear[] = {
      "attn_q_a.weight", "attn_q_b.weight", "attn_kv.weight", "attn_output_a.weight", "attn_output_b.weight",
  };
  static constexpr const char* kReqF32[] = {
      "attn_norm.weight",      "ffn_norm.weight",      "attn_q_a_norm.weight", "attn_kv_a_norm.weight",
      "attn_sinks.weight",     "hc_attn_fn.weight",    "hc_attn_scale.weight", "hc_attn_base.weight",
      "hc_ffn_fn.weight",      "hc_ffn_scale.weight",  "hc_ffn_base.weight",
  };

  const Config cfg;
  for (int l = 0; l < n_layers; l++) {
    for (const char* s : kReqLinear) {
      if (!check_role(ln(l, s), true, check_linear)) return false;
    }
    for (const char* s : kReqF32) {
      if (!check_role(ln(l, s), true, check_f32)) return false;
    }
    if (!check_role(ln(l, "ffn_gate_inp.weight"), true, check_router)) return false;
    if (!check_role(ln(l, "exp_probs_b.bias"), true, check_bias)) return false;
    if (!check_role(ln(l, "exp_probs_b_vl.bias"), false, check_bias)) return false;

    const bool kvsrc = cfg.is_kv_source(l);
    const bool idxsrc = cfg.is_index_source(l);
    const bool engram = cfg.is_engram(l);
    // Compressor gate is only used (and present in GGUFs) on ratio>1 KV-source layers; layer 20 has ratio 1.
    const bool cgate_req = kvsrc && l < (int)cfg.compress_ratio.size() && cfg.compress_ratio[l] > 1;

    if (!check_role(ln(l, "attn_compressor_kv.weight"), kvsrc, check_linear)) return false;
    if (!check_role(ln(l, "attn_compressor_gate.weight"), cgate_req, check_linear)) return false;
    if (!check_role(ln(l, "attn_compressor_norm.weight"), kvsrc, check_f32)) return false;
    if (!check_role(ln(l, "indexer.attn_k.weight"), kvsrc, check_idx_k)) return false;
    if (!check_role(ln(l, "indexer.k_norm.weight"), kvsrc, check_f32)) return false;
    if (!check_role(ln(l, "indexer.attn_q_b.weight"), idxsrc, check_linear)) return false;
    if (!check_role(ln(l, "indexer.proj.weight"), idxsrc, check_linear)) return false;
    if (!check_role(ln(l, "engram_kv.weight"), engram, check_linear)) return false;
    if (!check_role(ln(l, "engram_gate.weight"), engram, check_f32)) return false;

    const TensorInfo* sg = req(ln(l, "ffn_gate_shexp.weight"));
    const TensorInfo* su = sg ? req(ln(l, "ffn_up_shexp.weight")) : nullptr;
    const TensorInfo* sd = su ? req(ln(l, "ffn_down_shexp.weight")) : nullptr;
    if (!sg || !su || !sd) return false;
    for (const TensorInfo* t : {sg, su, sd}) {
      if (!q::moe_shared_supported((QType)(int)t->type)) {
        return fail("unsupported shared-expert tensor type for '" + t->name + "': " + fmt_type(t->type));
      }
    }
    if (su->type != sg->type) {
      return fail("shared-expert type mismatch on layer " + std::to_string(l) + ": '" + sg->name + "' is " +
                  fmt_type(sg->type) + " but '" + su->name + "' is " + fmt_type(su->type));
    }
    if (sd->type != sg->type) {
      return fail("shared-expert type mismatch on layer " + std::to_string(l) + ": '" + sg->name + "' is " +
                  fmt_type(sg->type) + " but '" + sd->name + "' is " + fmt_type(sd->type));
    }

    const TensorInfo* rg = req(ln(l, "ffn_gate_exps.weight"));
    const TensorInfo* ru = rg ? req(ln(l, "ffn_up_exps.weight")) : nullptr;
    const TensorInfo* rd = ru ? req(ln(l, "ffn_down_exps.weight")) : nullptr;
    if (!rg || !ru || !rd) return false;
    for (const TensorInfo* t : {rg, ru, rd}) {
      if (!q::moe_routed_supported((QType)(int)t->type)) {
        return fail("unsupported routed-expert tensor type for '" + t->name + "': " + fmt_type(t->type));
      }
    }
    if (ru->type != rg->type) {
      return fail("routed-expert gate/up type mismatch on layer " + std::to_string(l) + ": '" + rg->name + "' is " +
                  fmt_type(rg->type) + " but '" + ru->name + "' is " + fmt_type(ru->type));
    }
  }
  return true;
}

}  // namespace ms::ds41
