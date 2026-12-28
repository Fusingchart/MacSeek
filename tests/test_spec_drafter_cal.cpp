// CPU-runnable unit tests for SpecDrafter raw-probability calibration, convergence, env flag, and prompt replays.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "model/spec_drafter.hpp"

using namespace ms::ds41;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (cond) {                                                                          \
      g_pass++;                                                                          \
    } else {                                                                             \
      g_fail++;                                                                          \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                    \
    }                                                                                    \
  } while (0)

namespace {

// Warm M5 Pro per-step timing curves matching SpecDrafter::reset_stats() (ms/step).
constexpr double kWarmHitMs[9]  = {0.0, 39.0, 50.5, 62.0, 74.0, 90.0, 107.0, 125.0, 143.0};
constexpr double kWarmMissMs[9] = {0.0, 39.0, 58.0, 71.0, 85.0, 102.0, 120.0, 138.0, 156.0};

std::string repo_root() {
  std::string f = __FILE__;
  auto pos = f.rfind("/tests/");
  return pos != std::string::npos ? f.substr(0, pos) : ".";
}

std::vector<int32_t> load_ids(const std::string& rel_path) {
  std::string path = repo_root() + "/" + rel_path;
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    fprintf(stderr, "ERROR: failed to open %s\n", path.c_str());
    return {};
  }
  std::streamsize sz = in.tellg();
  in.seekg(0, std::ios::beg);
  std::vector<int32_t> ids((size_t)(sz / (std::streamsize)sizeof(int32_t)));
  if (sz > 0) in.read(reinterpret_cast<char*>(ids.data()), (std::streamsize)(ids.size() * sizeof(int32_t)));
  return ids;
}

// Build a SpecDrafter isolated to Tier 3 (Trigram) with deterministic raw_p = 0.75f
// for context (kTokA, kTokB) -> kTokC (cnt=3, total=3, forced=0, ambig=0 => 3/(3+1) = 0.75).
constexpr int32_t kTokA = 1001;
constexpr int32_t kTokB = 1002;
constexpr int32_t kTokC = 1003;
constexpr int32_t kTokSep = 2000;

SpecDrafter make_trigram_drafter(bool raw_prob_cal) {
  SpecDrafter::Options o;
  o.max_k = 2;
  o.min_suffix = 99;  // disable Tier 1/2 suffix matching so only Tier 3 fires
  o.use_trigram = true;
  o.use_bigram = false;
  o.use_resync = false;
  o.use_byte = false;
  o.use_rare = false;
  o.use_indent = false;
  o.adaptive = true;
  o.raw_prob_cal = raw_prob_cal;
  SpecDrafter d(o, nullptr);
  for (int i = 0; i < 3; i++) {
    d.observe_one(kTokSep + i, false, -1.0f);
    d.observe_one(kTokA, false, -1.0f);
    d.observe_one(kTokB, false, -1.0f);
    d.observe_one(kTokC, false, -1.0f);
  }
  d.observe_one(kTokSep + 100, false, -1.0f);
  d.observe_one(kTokA, false, -1.0f);
  d.observe_one(kTokB, false, -1.0f);
  d.mark_prompt_end();
  return d;
}

struct ConvResult {
  bool shut_off = false;
  int shut_off_step = -1;
  float last_out_p = 0.0f;
  int active_steps = 0;
};

ConvResult run_convergence(float true_h, bool raw_prob_cal, int steps = 200) {
  SpecDrafter d = make_trigram_drafter(raw_prob_cal);
  ConvResult res;
  float acc = 0.0f;
  for (int s = 0; s < steps; s++) {
    int32_t out_toks[8] = {};
    float pred_p[8] = {};
    int tier = 0;
    int k = d.propose(kTokB, out_toks, tier, pred_p);
    if (k == 1) {
      res.shut_off = true;
      res.shut_off_step = s;
      break;
    }
    res.active_steps++;
    res.last_out_p = pred_p[1];
    acc += true_h;
    bool hit = (acc >= 1.0f - 1e-6f);
    if (hit) acc -= 1.0f;
    int keep = hit ? 2 : 1;
    d.record_step(k, keep, hit ? kWarmHitMs[2] : kWarmMissMs[2], tier, pred_p);
  }
  return res;
}

void test_ema_convergence() {
  const float hit_rates[] = {0.00f, 0.25f, 0.35f, 0.40f, 0.50f, 0.85f};
  for (float h : hit_rates) {
    ConvResult raw = run_convergence(h, /*raw_prob_cal=*/true);
    ConvResult leg = run_convergence(h, /*raw_prob_cal=*/false);
    fprintf(stderr,
            "  conv h=%.2f | raw: shut_off=%d(step=%d) last_p=%.3f | legacy: shut_off=%d(step=%d) last_p=%.3f\n",
            h, (int)raw.shut_off, raw.shut_off_step, raw.last_out_p,
            (int)leg.shut_off, leg.shut_off_step, leg.last_out_p);

    if (h < 0.438f) {
      // Sub-breakeven tiers (0.00, 0.25, 0.35, 0.40) must drop below 0.438 and shut off cleanly.
      CHECK(raw.shut_off);
      CHECK(raw.shut_off_step >= 0 && raw.shut_off_step < 120);
    } else {
      // Profitable tiers (0.50, 0.85) must stay active and converge near true_h.
      CHECK(!raw.shut_off);
      CHECK(std::fabs(raw.last_out_p - h) < 0.05f);
    }

    // Legacy self-referential calibration fails to shut off 0.35 and 0.40 tiers (sqrt fixed point > 0.438).
    if (h == 0.35f || h == 0.40f) {
      CHECK(!leg.shut_off);
      CHECK(leg.last_out_p > 0.438f);
    }
  }
}

void test_out_p_calibrated_and_fallback() {
  // 1) Verify out_p[1] delivers calibrated probabilities (for Model::verify_step prefetch gating), not raw_p.
  SpecDrafter d = make_trigram_drafter(/*raw_prob_cal=*/true);
  int32_t out_toks[8] = {};
  float pred_p0[8] = {};
  int tier = 0;
  int k0 = d.propose(kTokB, out_toks, tier, pred_p0);
  CHECK(k0 == 2);
  CHECK(tier == 3);
  // Initial Tier 3 prior is h_sum=4.2 / p_sum=5.0 = 0.84; raw_p=0.75 => calibrated ~0.63.
  CHECK(std::fabs(pred_p0[1] - 0.75f * (4.2f / 5.0f)) < 1e-3f);

  // Feed 3 consecutive misses; calibrated out_p[1] must drop noticeably below initial value.
  for (int i = 0; i < 3; i++) {
    int k = d.propose(kTokB, out_toks, tier, pred_p0);
    if (k == 2) d.record_step(2, 1, kWarmMissMs[2], tier, pred_p0);
  }
  float pred_p1[8] = {};
  int k1 = d.propose(kTokB, out_toks, tier, pred_p1);
  if (k1 == 2) {
    CHECK(pred_p1[1] < 0.55f);
  }

  // 2) Verify calibration works identically when out_p == nullptr (last_raw_p_ is still populated).
  SpecDrafter d_null = make_trigram_drafter(/*raw_prob_cal=*/true);
  int shut_step_null = -1;
  for (int s = 0; s < 20; s++) {
    int k = d_null.propose(kTokB, out_toks, tier, nullptr);
    if (k == 1) { shut_step_null = s; break; }
    d_null.record_step(k, 1, kWarmMissMs[2], tier, nullptr);
  }
  CHECK(shut_step_null >= 0 && shut_step_null <= 5);

  // 3) Edge case: record_step() called without prior propose() (after reset()) falls back safely without distortion.
  d.reset();
  float bogus_pred[8] = {1.0f, 0.60f, 0.50f, 0.40f, 0.30f, 0.20f, 0.10f, 0.05f};
  d.record_step(2, 1, kWarmMissMs[2], 3, bogus_pred);
  d.record_step(2, 2, kWarmHitMs[2], 3, nullptr);
  CHECK(d.tier_props(3) == 2);
  CHECK(d.tier_hits(3) == 1);
  CHECK(std::isfinite(d.cost_ms(2)));
  CHECK(std::isfinite(d.cost_miss_ms(2)));
}

void test_env_flag() {
  unsetenv("MACSEEK_SPEC_RAW_CAL");
  {
    SpecDrafter::Options o;
    CHECK(o.raw_prob_cal == true);
  }
  setenv("MACSEEK_SPEC_RAW_CAL", "1", 1);
  {
    SpecDrafter::Options o;
    CHECK(o.raw_prob_cal == true);
  }
  setenv("MACSEEK_SPEC_RAW_CAL", "0", 1);
  {
    SpecDrafter::Options o;
    CHECK(o.raw_prob_cal == false);
  }
  unsetenv("MACSEEK_SPEC_RAW_CAL");
}

struct ReplayStats {
  int steps = 0;
  int spec_steps = 0;
  int k1_steps = 0;
  int miss_steps = 0;
  long drafts_prop = 0;
  long drafts_acc = 0;
  double total_ms = 0.0;
  double wasted_miss_ms = 0.0;

  bool operator==(const ReplayStats& o) const {
    return steps == o.steps && spec_steps == o.spec_steps && k1_steps == o.k1_steps &&
           miss_steps == o.miss_steps && drafts_prop == o.drafts_prop && drafts_acc == o.drafts_acc;
  }
};

ReplayStats replay_tokens(const std::vector<int32_t>& ids, int prompt_len, SpecDrafter::Options opt) {
  SpecDrafter d(opt, nullptr);
  ReplayStats st;
  const int N = (int)ids.size();
  if (N < prompt_len + 2) return st;

  if (prompt_len > 0) {
    d.observe(ids.data(), prompt_len, false);
    d.mark_prompt_end();
  }

  int pos = prompt_len;
  while (pos + 1 < N) {
    int32_t cur = ids[pos];
    d.observe_one(cur, true, -1.0f);
    int32_t in_buf[8] = {};
    float pred_p[8] = {};
    int tier = 0;
    int k = d.propose(cur, in_buf, tier, pred_p);
    int rem = N - pos;
    if (k > rem) k = rem;

    int keep = 1;
    if (k > 1) {
      st.spec_steps++;
      st.drafts_prop += (k - 1);
      for (int j = 1; j < k; j++) {
        if (pos + j < N && in_buf[j] == ids[pos + j]) {
          keep++;
        } else {
          break;
        }
      }
      st.drafts_acc += (keep - 1);
      if (keep == 1) {
        st.miss_steps++;
        st.wasted_miss_ms += (kWarmMissMs[k] - kWarmHitMs[1]);
      }
    } else {
      st.k1_steps++;
    }

    double step_ms = (k == 1) ? kWarmHitMs[1] : ((keep == k) ? kWarmHitMs[k] : kWarmMissMs[k]);
    st.total_ms += step_ms;
    d.record_step(k, keep, step_ms, tier, pred_p);

    for (int j = 1; j < keep && pos + j < N; j++) {
      d.observe_one(ids[pos + j], true, -1.0f);
    }
    pos += keep;
    st.steps++;
  }
  return st;
}

void test_prompt_replays() {
  struct Case {
    const char* name;
    const char* path;
    int prompt_len;
  };
  const Case cases[] = {
      {"code_python", "tools/prompts/code_python.ids", 64},
      {"json", "tools/prompts/json.ids", 64},
      {"en_prose", "tools/prompts/en_prose.ids", 32},
      {"long_needle_d50", "tools/prompts/long_needle_d50.ids", 0},
  };

  int total_raw_misses = 0;
  int total_leg_misses = 0;

  for (const auto& c : cases) {
    auto ids = load_ids(c.path);
    CHECK(!ids.empty());
    if (ids.empty()) continue;

    // For long_needle_d50 (199K tokens), seed the prompt prefix and replay the final 4096 tokens.
    int plen = c.prompt_len;
    if (plen == 0 && ids.size() > 4096) plen = (int)ids.size() - 4096;

    unsetenv("MACSEEK_SPEC_RAW_CAL");
    SpecDrafter::Options opt_raw;
    CHECK(opt_raw.raw_prob_cal == true);
    ReplayStats st_raw = replay_tokens(ids, plen, opt_raw);

    SpecDrafter::Options opt_leg;
    opt_leg.raw_prob_cal = false;
    ReplayStats st_leg = replay_tokens(ids, plen, opt_leg);

    // Verify MACSEEK_SPEC_RAW_CAL=0 matches legacy behavior bit-for-bit.
    setenv("MACSEEK_SPEC_RAW_CAL", "0", 1);
    SpecDrafter::Options opt_env0;
    CHECK(opt_env0.raw_prob_cal == false);
    ReplayStats st_env0 = replay_tokens(ids, plen, opt_env0);
    unsetenv("MACSEEK_SPEC_RAW_CAL");

    CHECK(st_env0 == st_leg);

    fprintf(stderr,
            "  replay %-16s | raw: spec=%d miss=%d k1=%d acc=%ld/%ld waste=%.1fms | "
            "leg: spec=%d miss=%d k1=%d acc=%ld/%ld waste=%.1fms\n",
            c.name, st_raw.spec_steps, st_raw.miss_steps, st_raw.k1_steps, st_raw.drafts_acc, st_raw.drafts_prop,
            st_raw.wasted_miss_ms, st_leg.spec_steps, st_leg.miss_steps, st_leg.k1_steps, st_leg.drafts_acc,
            st_leg.drafts_prop, st_leg.wasted_miss_ms);

    // Raw probability calibration must reduce miss steps and wasted miss time on all four prompts.
    CHECK(st_raw.miss_steps < st_leg.miss_steps);
    CHECK(st_raw.wasted_miss_ms < st_leg.wasted_miss_ms);
    if (std::string(c.name) == "en_prose") {
      // On novel English prose, raw calibration must produce stronger K=1 fallback.
      CHECK(st_raw.k1_steps > st_leg.k1_steps);
    }

    total_raw_misses += st_raw.miss_steps;
    total_leg_misses += st_leg.miss_steps;
  }

  CHECK(total_raw_misses <= total_leg_misses);
}

}  // namespace

int main() {
  test_ema_convergence();
  test_out_p_calibrated_and_fallback();
  test_env_flag();
  test_prompt_replays();
  fprintf(stderr, "test_spec_drafter_cal: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
