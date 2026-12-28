// CPU unit test for SpecDrafter: deterministic propose(), record_step(), reset_stats(), and reset() across
// suffix (S4+/S3), trigram, bigram, and resync tiers. Needs no model files or GPU.
#include "model/spec_drafter.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

using ms::ds41::SpecDrafter;

static void test_suffix_s4_and_s3() {
  SpecDrafter::Options opt;
  opt.max_k = 8;
  opt.use_trigram = false;
  opt.use_bigram = false;
  opt.use_resync = false;
  opt.use_byte = false;
  opt.use_rare = false;
  opt.use_indent = false;

  SpecDrafter d(opt);
  // Seed a repeating 10-token span in the prompt, then mark prompt end.
  const std::vector<int32_t> span = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
  d.observe(span.data(), (int)span.size(), false);
  // Add a second occurrence so consensus voting has walked >= 2.
  const std::vector<int32_t> sep = {999, 998};
  d.observe(sep.data(), (int)sep.size(), false);
  d.observe(span.data(), (int)span.size(), false);
  d.mark_prompt_end();

  // Feed 6-token prefix [10..60] online -> should trigger Tier 1 (S4+, L=6) predicting [70, 80, 90, 100].
  for (int i = 0; i < 6; i++) d.observe_one(span[i], true, 2.0f);

  int32_t out[8] = {};
  float p[8] = {};
  int tier = -1;
  int k = d.propose(60, out, tier, p);
  CHECK(tier == 1, "expected S4+ tier=1, got %d", tier);
  CHECK(k == 5, "expected S4+ L=6 k=5, got %d", k);
  CHECK(out[0] == 60, "expected out[0]=60, got %d", out[0]);
  for (int i = 1; i < k; i++) {
    CHECK(out[i] == span[5 + i], "S4+ out[%d]=%d, expected %d", i, out[i], span[5 + i]);
    CHECK(p[i] > 0.f && p[i] <= 1.f, "S4+ p[%d]=%f out of range", i, p[i]);
  }

  // Test Tier 2 (S3) with a 3-token match appearing twice online (so best_L == 3 and walked >= 2).
  d.reset();
  const std::vector<int32_t> s3_hist = {
      101, 201, 202, 203, 204, 205, 206,
      102, 201, 202, 203, 204, 205, 206,
      103, 201, 202, 203};
  d.mark_prompt_end();
  d.observe(s3_hist.data(), (int)s3_hist.size(), true);

  tier = -1;
  k = d.propose(203, out, tier, p);
  CHECK(tier == 2, "expected S3 tier=2, got %d", tier);
  CHECK(k >= 2 && k <= 4, "expected S3 k in [2,4], got %d", k);
  CHECK(out[0] == 203 && out[1] == 204, "expected S3 continuation 204, got %d", out[1]);

  // Consensus voting tie-breaking: two competing continuations after [301, 302, 303].
  // Continuation 401 appears twice (higher total weight), 402 appears once.
  d.reset();
  const std::vector<int32_t> vote_hist = {
      1, 301, 302, 303, 401, 501,
      2, 301, 302, 303, 401, 501,
      3, 301, 302, 303, 402, 502,
      4, 301, 302, 303};
  d.mark_prompt_end();
  d.observe(vote_hist.data(), (int)vote_hist.size(), true);

  // Add a third occurrence of 401 so share >= 0.78 (strong_s3).
  d.reset();
  const std::vector<int32_t> vote_strong = {
      1, 301, 302, 303, 401, 501,
      2, 301, 302, 303, 401, 501,
      3, 301, 302, 303, 401, 501,
      4, 301, 302, 303, 401, 501,
      5, 301, 302, 303, 402, 502,
      6, 301, 302, 303};
  d.mark_prompt_end();
  d.observe(vote_strong.data(), (int)vote_strong.size(), true);
  tier = -1;
  k = d.propose(303, out, tier, p);
  CHECK(tier == 2, "expected consensus S3 tier=2, got %d", tier);
  CHECK(k >= 2 && out[1] == 401, "expected majority winner 401, got k=%d out[1]=%d", k, out[1]);
}

static void test_trigram_tier() {
  SpecDrafter::Options opt;
  opt.max_k = 6;
  opt.min_suffix = 4;  // disable 3-gram suffix matcher so trigram table is exercised directly
  opt.use_trigram = true;
  opt.use_bigram = false;
  opt.use_resync = false;
  opt.use_byte = false;
  opt.use_rare = false;
  opt.use_indent = false;

  SpecDrafter d(opt);
  d.mark_prompt_end();
  // Train a forced trigram chain: (10,11)->12, (11,12)->13, (12,13)->14.
  for (int rep = 0; rep < 4; rep++) {
    d.observe_one(1000 + rep, true, 2.5f);
    d.observe_one(10, true, 2.5f);
    d.observe_one(11, true, 2.5f);
    d.observe_one(12, true, 2.5f);
    d.observe_one(13, true, 2.5f);
    d.observe_one(14, true, 2.5f);
  }
  d.observe_one(2000, true, 2.5f);
  d.observe_one(10, true, 2.5f);
  d.observe_one(11, true, 2.5f);

  int32_t out[8] = {};
  float p[8] = {};
  int tier = -1;
  int k = d.propose(11, out, tier, p);
  CHECK(tier == 3, "expected trigram tier=3, got %d", tier);
  CHECK(k >= 3, "expected trigram chain k>=3, got %d", k);
  CHECK(out[0] == 11 && out[1] == 12 && out[2] == 13, "unexpected trigram chain [%d,%d,%d]", out[0], out[1], out[2]);
}

static void test_bigram_tier() {
  SpecDrafter::Options opt;
  opt.max_k = 4;
  opt.min_suffix = 4;
  opt.use_trigram = false;
  opt.use_bigram = true;
  opt.use_resync = false;
  opt.use_byte = false;
  opt.use_rare = false;
  opt.use_indent = false;

  SpecDrafter d(opt);
  d.mark_prompt_end();
  // Train a forced bigram chain: 500 -> 501 -> 502 (each with forced margin >= 1.6 and count >= 4).
  for (int rep = 0; rep < 4; rep++) {
    d.observe_one(3000 + rep, true, 2.5f);
    d.observe_one(500, true, 2.5f);
    d.observe_one(501, true, 2.5f);
    d.observe_one(502, true, 2.5f);
  }
  d.observe_one(4000, true, 2.5f);
  d.observe_one(500, true, 2.5f);

  int32_t out[8] = {};
  float p[8] = {};
  int tier = -1;
  int k = d.propose(500, out, tier, p);
  CHECK(tier == 4, "expected bigram tier=4, got %d", tier);
  CHECK(k >= 2, "expected bigram k>=2, got %d", k);
  CHECK(out[0] == 500 && out[1] == 501, "unexpected bigram proposal [%d,%d]", out[0], out[1]);
}

static void test_record_step_and_reset_stats() {
  SpecDrafter::Options opt;
  opt.max_k = 8;
  opt.use_byte = false;
  opt.use_indent = false;

  SpecDrafter d(opt);
  const float init_c1 = d.cost_ms(1);
  const float init_c4 = d.cost_ms(4);
  CHECK(init_c1 > 0.f && init_c4 > init_c1, "unexpected initial costs c1=%f c4=%f", init_c1, init_c4);
  CHECK(d.cost_ms(0) == 0.f && d.cost_ms(9) == 0.f, "out-of-range cost_ms should be 0");
  CHECK(d.tier_props(0) == 0 && d.tier_hits(0) == 0, "out-of-range tier stats should be 0");

  // Trigger an S4+ proposal (L=6), record a step, and verify stats + cost EMA updates.
  const std::vector<int32_t> span = {11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
  d.observe(span.data(), (int)span.size(), false);
  d.mark_prompt_end();
  for (int i = 0; i < 6; i++) d.observe_one(span[i], true, 2.0f);

  int32_t out[8] = {};
  float p[8] = {};
  int tier = 0;
  int k = d.propose(16, out, tier, p);
  CHECK(tier == 1 && k >= 4, "expected S4+ k>=4, got tier=%d k=%d", tier, k);

  // Record a K=1 timing update and an all-hit verify step.
  d.record_step(1, 1, 50.0, 0, nullptr);
  CHECK(d.cost_ms(1) > init_c1, "expected cost_ms(1) to move toward 50.0, got %f (was %f)", d.cost_ms(1), init_c1);

  const float before_ck = d.cost_ms(k);
  d.record_step(k, k, before_ck + 10.0, tier, p);
  CHECK(d.tier_props(1) == k - 1, "expected tier_props(1)=%d, got %ld", k - 1, d.tier_props(1));
  CHECK(d.tier_hits(1) == k - 1, "expected tier_hits(1)=%d, got %ld", k - 1, d.tier_hits(1));
  CHECK(d.cost_ms(k) > before_ck, "expected cost_ms(%d) to increase from %f, got %f", k, before_ck, d.cost_ms(k));

  // reset_stats() must zero tier counters and restore baseline cost curves without clearing history.
  d.reset_stats();
  for (int t = 1; t <= 8; t++) {
    CHECK(d.tier_props(t) == 0 && d.tier_hits(t) == 0, "tier %d stats not cleared after reset_stats()", t);
  }
  CHECK(std::fabs(d.cost_ms(1) - init_c1) < 1e-6f, "cost_ms(1) not restored: %f vs %f", d.cost_ms(1), init_c1);
  CHECK(std::fabs(d.cost_ms(4) - init_c4) < 1e-6f, "cost_ms(4) not restored: %f vs %f", d.cost_ms(4), init_c4);

  // History should still be intact after reset_stats().
  int32_t out2[8] = {};
  int tier2 = 0;
  int k2 = d.propose(16, out2, tier2);
  CHECK(tier2 == 1 && k2 == k, "history lost after reset_stats(): tier=%d k=%d", tier2, k2);
}

static void test_determinism() {
  SpecDrafter::Options opt;
  opt.max_k = 8;
  opt.use_byte = false;
  opt.use_indent = false;

  SpecDrafter a(opt), b(opt);
  std::vector<int32_t> seq;
  for (int rep = 0; rep < 6; rep++) {
    for (int i = 0; i < 12; i++) seq.push_back(100 + i);
    seq.push_back(500 + rep);  // periodic single-token divergence to exercise resync cursor
    for (int i = 0; i < 6; i++) seq.push_back(200 + (i % 3));
  }

  for (size_t i = 0; i < seq.size(); i++) {
    const float margin = (i % 3 == 0) ? 2.2f : (i % 3 == 1) ? 1.2f : 0.4f;
    a.observe_one(seq[i], true, margin);
    b.observe_one(seq[i], true, margin);
    if (i == 24) {
      a.mark_prompt_end();
      b.mark_prompt_end();
    }
    int32_t oa[8] = {}, ob[8] = {};
    float pa[8] = {}, pb[8] = {};
    int ta = -1, tb = -1;
    int ka = a.propose(seq[i], oa, ta, pa);
    int kb = b.propose(seq[i], ob, tb, pb);
    CHECK(ka == kb && ta == tb, "step %zu mismatch: k=%d/%d tier=%d/%d", i, ka, kb, ta, tb);
    for (int j = 0; j < ka && j < kb; j++) {
      CHECK(oa[j] == ob[j], "step %zu tok[%d] mismatch: %d vs %d", i, j, oa[j], ob[j]);
      CHECK(pa[j] == pb[j], "step %zu p[%d] mismatch: %f vs %f", i, j, pa[j], pb[j]);
    }
    const int keep = (ka > 1 && i + 1 < seq.size() && oa[1] == seq[i + 1]) ? 2 : 1;
    a.record_step(ka, keep, 42.5 + ka * 10.0, ta, pa);
    b.record_step(kb, keep, 42.5 + kb * 10.0, tb, pb);
  }
}

int main() {
  test_suffix_s4_and_s3();
  test_trigram_tier();
  test_bigram_tier();
  test_record_step_and_reset_stats();
  test_determinism();
  printf("test_spec_drafter: %s\n", fails ? "FAILED" : "OK");
  return fails ? 1 : 0;
}
