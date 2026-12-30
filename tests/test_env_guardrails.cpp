// CPU guardrail tests for src/core/env.hpp and core roofline MACSEEK_* flags with scoped env restoration.
#include "core/env.hpp"
#include "store/engram.hpp"
#include "store/memguard.hpp"
#include "store/prefetch_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

static int g_fails = 0;
#define CHECK(cond, ...)                                                                        \
  do {                                                                                          \
    if (!(cond)) {                                                                              \
      g_fails++;                                                                                \
      fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                      \
      fprintf(stderr, __VA_ARGS__);                                                             \
      fprintf(stderr, "\n");                                                                    \
    }                                                                                           \
  } while (0)

namespace {

// RAII guard that saves the current value (or unset state) of an env var and restores it on scope exit.
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* val) : name_(name) {
    if (const char* cur = getenv(name)) prev_ = std::string(cur);
    if (val) setenv(name, val, 1);
    else unsetenv(name);
  }
  ~ScopedEnv() {
    if (prev_) setenv(name_.c_str(), prev_->c_str(), 1);
    else unsetenv(name_.c_str());
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  std::string name_;
  std::optional<std::string> prev_;
};

void test_env_primitives() {
  const char* kInt = "MACSEEK_TEST_ENV_INT";
  const char* kFlt = "MACSEEK_TEST_ENV_FLT";
  const char* kStr = "MACSEEK_TEST_ENV_STR";

  // Unset returns default
  {
    ScopedEnv g1(kInt, nullptr), g2(kFlt, nullptr), g3(kStr, nullptr);
    CHECK(ms::env_int(kInt, 42) == 42, "unset env_int default");
    CHECK(ms::env_f(kFlt, 3.25) == 3.25, "unset env_f default");
    CHECK(ms::env_str(kStr, "fallback") == "fallback", "unset env_str default");
  }

  // Empty string: env_int / env_f return default; env_str returns ""
  {
    ScopedEnv g1(kInt, ""), g2(kFlt, ""), g3(kStr, "");
    CHECK(ms::env_int(kInt, 7) == 7, "empty env_int returns default");
    CHECK(ms::env_f(kFlt, 1.5) == 1.5, "empty env_f returns default");
    CHECK(ms::env_str(kStr, "fallback").empty(), "empty env_str returns empty string");
  }

  // Valid values + negative + fractional + restoration on scope exit
  {
    ScopedEnv base(kInt, "10");
    CHECK(ms::env_int(kInt, 0) == 10, "outer env_int");
    {
      ScopedEnv inner(kInt, "-99");
      CHECK(ms::env_int(kInt, 0) == -99, "inner negative env_int");
    }
    CHECK(ms::env_int(kInt, 0) == 10, "restored outer env_int");
  }
  CHECK(getenv(kInt) == nullptr, "restored unset state after ScopedEnv");

  {
    ScopedEnv g1(kFlt, "45.5"), g2(kStr, "static");
    CHECK(std::fabs(ms::env_f(kFlt, 0.0) - 45.5) < 1e-12, "env_f parses 45.5");
    CHECK(ms::env_str(kStr, "lfu") == "static", "env_str parses static");
  }
}

void test_core_roofline_flags() {
  // MACSEEK_SPEC* (model_backend.mm: clamp [0, 8], default 8)
  {
    ScopedEnv g1("MACSEEK_SPEC", nullptr);
    ScopedEnv g2("MACSEEK_SPEC_ADAPTIVE", nullptr);
    int spec_def = std::clamp<int>((int)ms::env_int("MACSEEK_SPEC", 8), 0, 8);
    CHECK(spec_def == 8, "MACSEEK_SPEC default 8");
    CHECK(ms::env_int("MACSEEK_SPEC_ADAPTIVE", 1) == 1, "MACSEEK_SPEC_ADAPTIVE default 1");

    ScopedEnv g3("MACSEEK_SPEC", "0");
    CHECK(std::clamp<int>((int)ms::env_int("MACSEEK_SPEC", 8), 0, 8) == 0, "MACSEEK_SPEC=0 disables drafting");

    ScopedEnv g4("MACSEEK_SPEC", "12");
    CHECK(std::clamp<int>((int)ms::env_int("MACSEEK_SPEC", 8), 0, 8) == 8, "MACSEEK_SPEC clamped to 8");

    ScopedEnv g5("MACSEEK_SPEC", "-3");
    CHECK(std::clamp<int>((int)ms::env_int("MACSEEK_SPEC", 8), 0, 8) == 0, "MACSEEK_SPEC clamped to 0");
  }

  // MACSEEK_ARENA_*, MACSEEK_GPU_BUDGET_GB, MACSEEK_HEADROOM_GB, MACSEEK_PLANNED_GB
  {
    ScopedEnv g_gb("MACSEEK_ARENA_GB", nullptr);
    ScopedEnv g_cap("MACSEEK_ARENA_CAP_GB", nullptr);
    ScopedEnv g_pf("MACSEEK_ARENA_PREFAULT", nullptr);
    ScopedEnv g_ml("MACSEEK_ARENA_MLOCK", nullptr);
    ScopedEnv g_gpu("MACSEEK_GPU_BUDGET_GB", nullptr);
    ScopedEnv g_hr("MACSEEK_HEADROOM_GB", nullptr);
    ScopedEnv g_pl("MACSEEK_PLANNED_GB", nullptr);

    // Defaults match ds41.mm + experts.mm
    CHECK(ms::env_f("MACSEEK_ARENA_GB", 0.0) == 0.0, "MACSEEK_ARENA_GB default 0");
    CHECK(ms::env_f("MACSEEK_ARENA_CAP_GB", 45.5) == 45.5, "MACSEEK_ARENA_CAP_GB default 45.5");
    CHECK(ms::env_int("MACSEEK_ARENA_PREFAULT", 1) != 0, "MACSEEK_ARENA_PREFAULT default 1");
    CHECK(ms::env_int("MACSEEK_ARENA_MLOCK", 0) == 0, "MACSEEK_ARENA_MLOCK default 0");
    CHECK(ms::env_f("MACSEEK_GPU_BUDGET_GB", 60.0) == 60.0, "MACSEEK_GPU_BUDGET_GB default 60.0");
    CHECK(ms::env_f("MACSEEK_HEADROOM_GB", 3.0) == 3.0, "MACSEEK_HEADROOM_GB default 3.0");
    CHECK(ms::env_f("MACSEEK_PLANNED_GB", 2.0) == 2.0, "MACSEEK_PLANNED_GB default 2.0");

    // Overrides drive recommend_arena_bytes_for deterministically for a 128 GiB profile
    ScopedEnv o_cap("MACSEEK_ARENA_CAP_GB", "96.0");
    ScopedEnv o_gpu("MACSEEK_GPU_BUDGET_GB", "112.0");
    ScopedEnv o_hr("MACSEEK_HEADROOM_GB", "4.0");
    ScopedEnv o_pl("MACSEEK_PLANNED_GB", "3.0");
    ScopedEnv o_pf("MACSEEK_ARENA_PREFAULT", "0");
    ScopedEnv o_ml("MACSEEK_ARENA_MLOCK", "1");

    ms::MemStatus m128;
    m128.total = 128ull << 30;
    m128.available = 110ull << 30;
    m128.self_footprint = 12ull << 30;
    const uint64_t planned = (uint64_t)(ms::env_f("MACSEEK_PLANNED_GB", 2.0) * 1073741824.0);
    const uint64_t headroom = (uint64_t)(ms::env_f("MACSEEK_HEADROOM_GB", 3.0) * 1073741824.0);
    const uint64_t cap = (uint64_t)(ms::env_f("MACSEEK_ARENA_CAP_GB", 45.5) * 1073741824.0);
    const uint64_t gpu_budget = (uint64_t)(ms::env_f("MACSEEK_GPU_BUDGET_GB", 60.0) * 1073741824.0);
    // avail-hr-pl = 103 GiB; gpu_budget-self-pl = 97 GiB; cap = 96 GiB -> min = 96 GiB
    uint64_t arena = ms::recommend_arena_bytes_for(m128, planned, headroom, cap, gpu_budget);
    CHECK(arena == (96ull << 30), "env-driven 128 GiB arena: got %.2f GiB, expected 96.00 GiB", arena / 1073741824.0);
    CHECK(ms::env_int("MACSEEK_ARENA_PREFAULT", 1) == 0, "MACSEEK_ARENA_PREFAULT=0");
    CHECK(ms::env_int("MACSEEK_ARENA_MLOCK", 0) == 1, "MACSEEK_ARENA_MLOCK=1");
  }

  // MACSEEK_POLICY (lru | lfu | static)
  {
    ScopedEnv g("MACSEEK_POLICY", nullptr);
    CHECK(ms::env_str("MACSEEK_POLICY", "lfu") == "lfu", "MACSEEK_POLICY default lfu");
    for (const char* mode : {"lru", "lfu", "static"}) {
      ScopedEnv o("MACSEEK_POLICY", mode);
      CHECK(ms::env_str("MACSEEK_POLICY", "lfu") == mode, "MACSEEK_POLICY=%s", mode);
    }
  }

  // MACSEEK_SHADER_CACHE (metal.mm: default enabled unless "0")
  {
    ScopedEnv g("MACSEEK_SHADER_CACHE", nullptr);
    const char* v0 = getenv("MACSEEK_SHADER_CACHE");
    CHECK(v0 == nullptr, "MACSEEK_SHADER_CACHE unset by default");
    CHECK(ms::env_int("MACSEEK_SHADER_CACHE", 1) == 1, "MACSEEK_SHADER_CACHE default enabled");

    ScopedEnv o("MACSEEK_SHADER_CACHE", "0");
    CHECK(ms::env_int("MACSEEK_SHADER_CACHE", 1) == 0, "MACSEEK_SHADER_CACHE=0 disables cache");
  }

  // MACSEEK_EMBD_RESIDENT and MACSEEK_WEIGHTS_* (weights.cpp defaults: embd=0, threads=8, mlock=1, prefault=0)
  {
    ScopedEnv g1("MACSEEK_EMBD_RESIDENT", nullptr);
    ScopedEnv g2("MACSEEK_WEIGHTS_THREADS", nullptr);
    ScopedEnv g3("MACSEEK_WEIGHTS_MLOCK", nullptr);
    ScopedEnv g4("MACSEEK_WEIGHTS_PREFAULT", nullptr);

    CHECK(ms::env_int("MACSEEK_EMBD_RESIDENT", 0) == 0, "MACSEEK_EMBD_RESIDENT default 0");
    CHECK(ms::env_int("MACSEEK_WEIGHTS_THREADS", 8) == 8, "MACSEEK_WEIGHTS_THREADS default 8");
    CHECK(ms::env_int("MACSEEK_WEIGHTS_MLOCK", 1) == 1, "MACSEEK_WEIGHTS_MLOCK default 1");
    CHECK(ms::env_int("MACSEEK_WEIGHTS_PREFAULT", 0) == 0, "MACSEEK_WEIGHTS_PREFAULT default 0");

    ScopedEnv o1("MACSEEK_EMBD_RESIDENT", "1");
    ScopedEnv o2("MACSEEK_WEIGHTS_THREADS", "12");
    ScopedEnv o3("MACSEEK_WEIGHTS_MLOCK", "0");
    ScopedEnv o4("MACSEEK_WEIGHTS_PREFAULT", "1");

    CHECK(ms::env_int("MACSEEK_EMBD_RESIDENT", 0) != 0, "MACSEEK_EMBD_RESIDENT=1");
    CHECK(ms::env_int("MACSEEK_WEIGHTS_THREADS", 8) == 12, "MACSEEK_WEIGHTS_THREADS=12");
    CHECK(ms::env_int("MACSEEK_WEIGHTS_MLOCK", 1) == 0, "MACSEEK_WEIGHTS_MLOCK=0");
    CHECK(ms::env_int("MACSEEK_WEIGHTS_PREFAULT", 0) != 0, "MACSEEK_WEIGHTS_PREFAULT=1");
  }

  // EngramOptions::from_env() (live macseek_core parser)
  {
    ScopedEnv g1("MACSEEK_ENGRAM_THREADS", nullptr);
    ScopedEnv g2("MACSEEK_ENGRAM_MODE", nullptr);
    ScopedEnv g3("MACSEEK_ENGRAM_CACHE_MB", nullptr);

    auto def = ms::EngramOptions::from_env();
    CHECK(def.mode == ms::EngramReadMode::Exact, "EngramOptions default mode Exact");

    ScopedEnv o1("MACSEEK_ENGRAM_THREADS", "6");
    ScopedEnv o2("MACSEEK_ENGRAM_MODE", "4k");
    ScopedEnv o3("MACSEEK_ENGRAM_CACHE_MB", "32");
    auto ov = ms::EngramOptions::from_env();
    CHECK(ov.threads == 6, "MACSEEK_ENGRAM_THREADS=6");
    CHECK(ov.mode == ms::EngramReadMode::Page4K, "MACSEEK_ENGRAM_MODE=4k");
    CHECK(ov.cache_bytes == (32ull << 20), "MACSEEK_ENGRAM_CACHE_MB=32");

    ScopedEnv o4("MACSEEK_ENGRAM_MODE", "16k");
    CHECK(ms::EngramOptions::from_env().mode == ms::EngramReadMode::Page16K, "MACSEEK_ENGRAM_MODE=16k");
  }

  // MACSEEK_AUTO_ARENA (default 1), MACSEEK_PF_SLOT_AUTO (default 1), MACSEEK_ARENA_REMAINDER (default 1),
  // MACSEEK_PF_COUNT_INFLIGHT (default 1), explicit =0 rollbacks, and explicit MACSEEK_ARENA_GB / GPU_BUDGET overrides.
  {
    ScopedEnv g_auto("MACSEEK_AUTO_ARENA", nullptr);
    ScopedEnv g_gb("MACSEEK_ARENA_GB", nullptr);
    ScopedEnv g_cap("MACSEEK_ARENA_CAP_GB", nullptr);
    ScopedEnv g_gpu("MACSEEK_GPU_BUDGET_GB", nullptr);
    ScopedEnv g_hr("MACSEEK_HEADROOM_GB", nullptr);
    ScopedEnv g_pl("MACSEEK_PLANNED_GB", nullptr);
    ScopedEnv g_gm("MACSEEK_GPU_MARGIN_GB", nullptr);
    ScopedEnv g_rem("MACSEEK_ARENA_REMAINDER", nullptr);
    ScopedEnv g_pfa("MACSEEK_PF_SLOT_AUTO", nullptr);
    ScopedEnv g_pfi("MACSEEK_PF_COUNT_INFLIGHT", nullptr);

    CHECK(ms::env_int("MACSEEK_ARENA_REMAINDER", 1) == 1, "MACSEEK_ARENA_REMAINDER default 1");
    {
      ScopedEnv o_rem("MACSEEK_ARENA_REMAINDER", "0");
      CHECK(ms::env_int("MACSEEK_ARENA_REMAINDER", 1) == 0, "MACSEEK_ARENA_REMAINDER=0 rollback");
    }

    auto pf_def = ms::PrefetchEnvConfig::from_env();
    CHECK(pf_def.slot_auto, "MACSEEK_PF_SLOT_AUTO default 1");
    CHECK(pf_def.count_inflight, "MACSEEK_PF_COUNT_INFLIGHT default 1");
    {
      ScopedEnv o_pfa("MACSEEK_PF_SLOT_AUTO", "0");
      ScopedEnv o_pfi("MACSEEK_PF_COUNT_INFLIGHT", "0");
      auto pf_off = ms::PrefetchEnvConfig::from_env();
      CHECK(!pf_off.slot_auto, "MACSEEK_PF_SLOT_AUTO=0 rollback");
      CHECK(!pf_off.count_inflight, "MACSEEK_PF_COUNT_INFLIGHT=0 rollback");
    }

    const uint64_t mxfp4_ws = (uint64_t)(269.30 * 1073741824.0);
    // Stock 64 GB Mac: default MACSEEK_AUTO_ARENA=1 respects 48 GiB Metal working set -> 36 GiB arena
    ms::MemStatus m64;
    m64.total = 64ull << 30;
    m64.available = 50ull << 30;
    m64.self_footprint = 9ull << 30;
    auto req64 = ms::arena_budget_request_from_env(m64, 48ull << 30, mxfp4_ws);
    CHECK(req64.auto_arena, "MACSEEK_AUTO_ARENA default must be true");
    CHECK(req64.explicit_cap == 0 && req64.explicit_gpu_budget == 0, "auto mode leaves cap/gpu_budget automatic");
    auto res64 = ms::compute_arena_budget(req64);
    CHECK(res64.arena_bytes == (36ull << 30), "stock 64 GB auto arena expected 36 GiB, got %.2f GiB",
          res64.arena_bytes / 1073741824.0);

    // Stock 128 GB Mac: default MACSEEK_AUTO_ARENA=1 scales above 45.5 GiB -> 84 GiB arena
    ms::MemStatus m128;
    m128.total = 128ull << 30;
    m128.available = 110ull << 30;
    m128.self_footprint = 9ull << 30;
    auto req128 = ms::arena_budget_request_from_env(m128, 96ull << 30, mxfp4_ws);
    auto res128 = ms::compute_arena_budget(req128);
    CHECK(res128.arena_bytes == (84ull << 30), "stock 128 GB auto arena expected 84 GiB, got %.2f GiB",
          res128.arena_bytes / 1073741824.0);

    // Explicit MACSEEK_AUTO_ARENA=0 rollback restores legacy 45.5 GiB cap and 60.0 GiB GPU budget
    {
      ScopedEnv o_auto("MACSEEK_AUTO_ARENA", "0");
      auto req_leg = ms::arena_budget_request_from_env(m128, 96ull << 30, mxfp4_ws);
      CHECK(!req_leg.auto_arena, "MACSEEK_AUTO_ARENA=0 rollback");
      auto res_leg = ms::compute_arena_budget(req_leg);
      CHECK(res_leg.arena_bytes == ms::kLegacyArenaCapBytes, "legacy rollback expected 45.5 GiB");
      CHECK(res_leg.gpu_budget == ms::kLegacyGpuBudgetBytes, "legacy rollback expected 60.0 GiB GPU budget");
    }

    // Explicit MACSEEK_GPU_BUDGET_GB override in default auto mode
    {
      ScopedEnv o_gpu("MACSEEK_GPU_BUDGET_GB", "75.0");
      auto req_gpu = ms::arena_budget_request_from_env(m128, 96ull << 30, mxfp4_ws);
      auto res_gpu = ms::compute_arena_budget(req_gpu);
      CHECK(res_gpu.gpu_budget == (75ull << 30), "explicit GPU budget override expected 75 GiB");
      CHECK(res_gpu.arena_bytes == (64ull << 30), "explicit GPU budget arena expected 64 GiB");
    }

    // Explicit MACSEEK_ARENA_GB override in default auto mode
    {
      ScopedEnv o_gb("MACSEEK_ARENA_GB", "30.0");
      auto req_ov = ms::arena_budget_request_from_env(m64, 48ull << 30, mxfp4_ws);
      auto res_ov = ms::compute_arena_budget(req_ov);
      CHECK(res_ov.explicit_override, "MACSEEK_ARENA_GB must set explicit_override");
      CHECK(res_ov.arena_bytes == (30ull << 30), "MACSEEK_ARENA_GB=30 expected 30 GiB");
    }
  }
}

}  // namespace

int main() {
  test_env_primitives();
  test_core_roofline_flags();
  printf("test_env_guardrails: %s\n", g_fails ? "FAILED" : "all checks OK");
  return g_fails ? 1 : 0;
}
