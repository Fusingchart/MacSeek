// Pure-CPU unit tests for ms::ds41::SpecDrafter (no Metal, no GGUF model files).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "model/spec_drafter.hpp"
#include "tok/tokenizer.hpp"

using namespace ms;
using ms::ds41::SpecDrafter;

static int g_fail = 0, g_pass = 0;
#define CHECK(c)                                                                       \
  do {                                                                                 \
    if (c) g_pass++;                                                                   \
    else {                                                                             \
      g_fail++;                                                                        \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);                     \
    }                                                                                  \
  } while (0)
#define CHECK_EQ(a, b)                                                                 \
  do {                                                                                 \
    auto _a = (a);                                                                     \
    auto _b = (b);                                                                     \
    if (_a == _b) g_pass++;                                                            \
    else {                                                                             \
      g_fail++;                                                                        \
      fprintf(stderr, "FAIL %s:%d: %s == %s\n", __FILE__, __LINE__, #a, #b);           \
    }                                                                                  \
  } while (0)
#define CHECK_NEAR(a, b, eps)                                                          \
  do {                                                                                 \
    double _a = (double)(a);                                                           \
    double _b = (double)(b);                                                           \
    if (std::fabs(_a - _b) <= (double)(eps)) g_pass++;                                 \
    else {                                                                             \
      g_fail++;                                                                        \
      fprintf(stderr, "FAIL %s:%d: |%s (%.6f) - %s (%.6f)| <= %.6f\n",                 \
              __FILE__, __LINE__, #a, _a, #b, _b, (double)(eps));                      \
    }                                                                                  \
  } while (0)

namespace {

// ---------------------------------------------------------------------------------------------------------------
// Synthetic GPT-2 byte-level BPE tokenizer helper (no GGUF required)
// ---------------------------------------------------------------------------------------------------------------
struct SynthTok {
  tok::Tokenizer tk;
  int32_t tok_nl = -1;
  int32_t tok_sp2 = -1;
  int32_t tok_sp3 = -1;
  int32_t tok_sp4 = -1;
  int32_t tok_sp7 = -1;
  int32_t tok_sp8 = -1;
  int32_t tok_return = -1;
  int32_t tok_sp_return = -1;
  int32_t tok_break = -1;
  int32_t tok_postal = -1;
  int32_t tok__code = -1;
  int32_t tok_Alpha = -1;
  int32_t tok_alpha = -1;
  int32_t tok__block = -1;
  int32_t tok__end = -1;
  int32_t tok_colon = -1;
  int32_t tok_rbrace = -1;
  int32_t tok_space = -1;
};

static std::string gpt2_byte_str(uint8_t b, const uint32_t b2u[256]) {
  uint32_t cp = b2u[b];
  std::string s;
  if (cp < 0x80) {
    s += (char)cp;
  } else {
    s += (char)(0xC0 | (cp >> 6));
    s += (char)(0x80 | (cp & 63));
  }
  return s;
}

static void init_synth_tokenizer(SynthTok& out) {
  uint32_t b2u[256];
  for (int x = 0, n = 0; x < 256; x++) {
    bool direct = (x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255);
    b2u[x] = direct ? (uint32_t)x : (uint32_t)(256 + n++);
  }

  tok::VocabData vd;
  vd.model = "gpt2";
  vd.pre = "joyai-llm";

  std::unordered_map<std::string, int32_t> idx;
  auto add_tok = [&](const std::string& t) -> int32_t {
    auto it = idx.find(t);
    if (it != idx.end()) return it->second;
    int32_t id = (int32_t)vd.tokens.size();
    vd.tokens.push_back(t);
    vd.types.push_back(tok::kTokNormal);
    idx.emplace(t, id);
    return id;
  };

  // All 256 GPT-2 byte tokens required by Tokenizer::init().
  for (int b = 0; b < 256; b++) add_tok(gpt2_byte_str((uint8_t)b, b2u));

  // Build multi-byte tokens via incremental left-to-right BPE merges.
  auto add_word = [&](const std::string& raw) -> int32_t {
    std::string cur = gpt2_byte_str((uint8_t)raw[0], b2u);
    for (size_t i = 1; i < raw.size(); i++) {
      std::string nxt = gpt2_byte_str((uint8_t)raw[i], b2u);
      std::string combined = cur + nxt;
      if (idx.find(combined) == idx.end()) {
        add_tok(combined);
        vd.merges.push_back(cur + " " + nxt);
      }
      cur = std::move(combined);
    }
    return idx[cur];
  };

  // Indentation runs (2, 3, 4, 7, 8 spaces) using proper BPE pair merges
  // so repeated spaces merge into single tokens during encode().
  auto add_pair_merge = [&](const std::string& raw_a, const std::string& raw_b) {
    std::string a, b;
    for (unsigned char c : raw_a) a += gpt2_byte_str(c, b2u);
    for (unsigned char c : raw_b) b += gpt2_byte_str(c, b2u);
    std::string ab = a + b;
    if (idx.find(ab) == idx.end()) {
      add_tok(ab);
      vd.merges.push_back(a + " " + b);
    }
  };
  add_pair_merge(" ", " ");        // "  "
  add_pair_merge("  ", "  ");      // "    "
  add_pair_merge("  ", " ");       // "   "
  add_pair_merge("    ", "   ");   // "       "
  add_pair_merge("    ", "    ");  // "        "

  // Keywords and identifiers
  add_word("return");
  add_word(" return");
  add_word("break");
  add_word("postal");
  add_word("_code");
  add_word("Alpha");
  add_word("alpha");
  add_word("_block");
  add_word("_end");

  std::string err;
  bool ok = out.tk.init(std::move(vd), &err);
  if (!ok) fprintf(stderr, "Tokenizer::init failed: %s\n", err.c_str());
  CHECK(ok);

  auto find_raw = [&](const std::string& raw) -> int32_t {
    std::string enc;
    for (unsigned char c : raw) enc += gpt2_byte_str(c, b2u);
    return out.tk.find_token(enc);
  };

  out.tok_nl = find_raw("\n");
  out.tok_space = find_raw(" ");
  out.tok_sp2 = find_raw("  ");
  out.tok_sp3 = find_raw("   ");
  out.tok_sp4 = find_raw("    ");
  out.tok_sp7 = find_raw("       ");
  out.tok_sp8 = find_raw("        ");
  out.tok_return = find_raw("return");
  out.tok_sp_return = find_raw(" return");
  out.tok_break = find_raw("break");
  out.tok_postal = find_raw("postal");
  out.tok__code = find_raw("_code");
  out.tok_Alpha = find_raw("Alpha");
  out.tok_alpha = find_raw("alpha");
  out.tok__block = find_raw("_block");
  out.tok__end = find_raw("_end");
  out.tok_colon = find_raw(":");
  out.tok_rbrace = find_raw("}");

  CHECK(out.tok_nl >= 0 && out.tok_sp4 >= 0 && out.tok_sp8 >= 0);
  CHECK(out.tok_return >= 0 && out.tok_postal >= 0 && out.tok__code >= 0);
  CHECK_EQ(out.tk.piece(out.tok_sp4, false), std::string_view("    "));
  CHECK_EQ(out.tk.piece(out.tok_sp8, false), std::string_view("        "));
  CHECK_EQ(out.tk.piece(out.tok_return, false), std::string_view("return"));
  CHECK_EQ(out.tk.piece(out.tok_postal, false), std::string_view("postal"));
  CHECK_EQ(out.tk.piece(out.tok__code, false), std::string_view("_code"));
}

// ---------------------------------------------------------------------------------------------------------------
// 1. Constructor guards, N < 2 early return, has_cur == false, reset(), reset_stats()
// ---------------------------------------------------------------------------------------------------------------
static void test_guards_and_resets() {
  // max_k clamping: < 2 clamps to 2, > 8 clamps to 8 (adaptive=false isolates the clamp from DP cost curves)
  {
    SpecDrafter::Options o_lo;
    o_lo.max_k = 0;
    o_lo.adaptive = false;
    SpecDrafter d_lo(o_lo, nullptr);

    SpecDrafter::Options o_hi;
    o_hi.max_k = 32;
    o_hi.adaptive = false;
    SpecDrafter d_hi(o_hi, nullptr);

    const std::vector<int32_t> seq = {
        10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        99,
        10, 11, 12, 13, 14, 15, 16, 17
    };
    d_lo.observe(seq.data(), (int)seq.size(), false);
    d_hi.observe(seq.data(), (int)seq.size(), false);

    int32_t out[8] = {};
    float probs[8] = {};
    int tier = -1;
    int k_lo = d_lo.propose(17, out, tier, probs);
    CHECK_EQ(k_lo, 2);
    CHECK_EQ(tier, 1);
    CHECK_EQ(out[0], 17);
    CHECK_EQ(out[1], 18);

    int k_hi = d_hi.propose(17, out, tier, probs);
    CHECK_EQ(k_hi, 8);
    CHECK_EQ(tier, 1);
    for (int i = 0; i < 8; i++) CHECK_EQ(out[i], 17 + i);
  }

  // N < 2 early returns
  {
    SpecDrafter d;
    int32_t out[8] = {};
    float probs[8] = {};
    int tier = 7;

    // N == 0
    int k0 = d.propose(42, out, tier, probs);
    CHECK_EQ(k0, 1);
    CHECK_EQ(tier, 0);
    CHECK_EQ(out[0], 42);
    CHECK_NEAR(probs[0], 1.0f, 1e-6f);

    // N == 1
    d.observe_one(42, true);
    tier = 7;
    int k1 = d.propose(42, out, tier, probs);
    CHECK_EQ(k1, 1);
    CHECK_EQ(tier, 0);
    CHECK_EQ(out[0], 42);
  }

  // has_cur == false (cur_tok not yet appended to hist_)
  {
    SpecDrafter d;
    const std::vector<int32_t> seq = {
        100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110,
        555,
        100, 101, 102, 103, 104  // 105 not yet observed (L=6 match with cur_tok=105)
    };
    d.observe(seq.data(), (int)seq.size(), false);

    int32_t out[8] = {};
    int tier = 0;
    int k = d.propose(105, out, tier);
    CHECK(k >= 4);
    CHECK_EQ(tier, 1);
    CHECK_EQ(out[0], 105);
    CHECK_EQ(out[1], 106);
    CHECK_EQ(out[2], 107);
  }

  // reset_stats() vs reset()
  {
    SpecDrafter d;
    const std::vector<int32_t> seq = {
        10, 11, 12, 13, 200, 201, 202,
        99,
        10, 11, 12, 13, 300, 301, 302,
        88,
        10, 11, 12, 13
    };
    d.observe(seq.data(), (int)seq.size(), false);

    int32_t out[8] = {};
    float probs[8] = {};
    int tier = 0;
    int k = d.propose(13, out, tier, probs);
    CHECK(k >= 2);
    d.record_step(k, k, 60.0, tier, probs);
    d.record_c2_check(out[1] == 200 ? 300 : 200);
    CHECK(d.tier_props(tier) > 0);
    CHECK(d.tier_hits(tier) > 0);
    CHECK_EQ(d.c2_checks(), 1L);
    CHECK_EQ(d.c2_hits(), 1L);
    CHECK(d.cost_ms(k) != 50.5f || k != 2);

    // reset_stats() clears stats/costs/c2, but preserves history & tables
    d.reset_stats();
    CHECK_EQ(d.tier_props(tier), 0L);
    CHECK_EQ(d.tier_hits(tier), 0L);
    CHECK_EQ(d.c2_checks(), 0L);
    CHECK_EQ(d.c2_hits(), 0L);
    CHECK_NEAR(d.cost_ms(1), 39.0f, 1e-5f);
    CHECK_NEAR(d.cost_ms(2), 50.5f, 1e-5f);
    CHECK_NEAR(d.cost_miss_ms(2), 58.0f, 1e-5f);

    int tier2 = 0;
    int k2 = d.propose(13, out, tier2);
    CHECK(k2 >= 2);
    CHECK_EQ(tier2, 1);

    // reset() clears history, tables, and stats
    d.reset();
    int tier3 = 9;
    int k3 = d.propose(13, out, tier3);
    CHECK_EQ(k3, 1);
    CHECK_EQ(tier3, 0);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// 2. Token-only tiers: Tier 1 (S4+), Tier 2 (S3+), Tier 3 (Tri), Tier 4 (Bi), Tier 7 (Rare-IDF)
// ---------------------------------------------------------------------------------------------------------------
static void test_token_only_tiers() {
  // Tier 1 (S4+) with mark_prompt_end() 2.5x online weighting & c2 runner-up tracking
  {
    SpecDrafter d;
    // Prompt occurrence: [10..15] -> [100, 101, 102, 103]
    const std::vector<int32_t> prompt = {10, 11, 12, 13, 14, 15, 100, 101, 102, 103, 777};
    d.observe(prompt.data(), (int)prompt.size(), false);
    d.mark_prompt_end();
    // Online occurrence: [10..15] -> [200, 201, 202, 203] (2.5x weight)
    const std::vector<int32_t> online = {10, 11, 12, 13, 14, 15, 200, 201, 202, 203, 888, 10, 11, 12, 13, 14, 15};
    d.observe(online.data(), (int)online.size(), true);

    int32_t out[8] = {};
    int tier = 0;
    int k = d.propose(15, out, tier);
    CHECK(k >= 3);
    CHECK_EQ(tier, 1);
    CHECK_EQ(out[1], 200);
    CHECK_EQ(out[2], 201);
    if (k >= 4) CHECK_EQ(out[3], 202);

    // Runner-up c2_cand_ should be 100 (from prompt)
    d.record_c2_check(999);  // miss
    CHECK_EQ(d.c2_checks(), 1L);
    CHECK_EQ(d.c2_hits(), 0L);
    d.record_c2_check(100);  // hit
    CHECK_EQ(d.c2_checks(), 2L);
    CHECK_EQ(d.c2_hits(), 1L);
  }

  // Tier 2 (S3+): weak single prompt-only 3-gram rejected; online or consensus 3-gram accepted with cap_k <= 4
  {
    SpecDrafter::Options o;
    o.use_trigram = false;
    o.use_bigram = false;
    o.use_resync = false;
    o.use_rare = false;
    SpecDrafter d(o, nullptr);

    // Single prompt-only L=3 match (different 4th-back token 1 vs 2)
    const std::vector<int32_t> p1 = {1, 20, 21, 22, 30, 31, 32, 33, 34, 2, 20, 21, 22};
    d.observe(p1.data(), (int)p1.size(), false);
    d.mark_prompt_end();

    int32_t out[8] = {};
    int tier = 0;
    // Prompt-only single occurrence: strong_s3 == false -> len_prior = 0.30 < 0.44 -> rejected
    int k_weak = d.propose(22, out, tier);
    CHECK_EQ(k_weak, 1);
    CHECK_EQ(tier, 0);

    // Now add an online L=3 occurrence after prompt_end_
    const std::vector<int32_t> gen = {3, 40, 41, 42, 50, 51, 52, 53, 54, 4, 40, 41, 42};
    d.observe(gen.data(), (int)gen.size(), true);
    int k_s3 = d.propose(42, out, tier);
    CHECK(k_s3 >= 2 && k_s3 <= 4);  // cap_k = min(max_k, 4)
    CHECK_EQ(tier, 2);
    CHECK_EQ(out[1], 50);
  }

  // Tier 3: Margin-tagged trigrams (forced > neutral > ambiguous) + trigram c2 runner-up
  {
    auto run_trigram = [](float margin, int32_t& out_next, float& out_p1, int& out_tier, long& c2_hit) {
      SpecDrafter::Options o;
      o.min_suffix = 4;
      o.use_bigram = false;
      o.use_resync = false;
      o.use_rare = false;
      o.adaptive = false;  // inspect raw margin-tagged probabilities directly
      SpecDrafter d(o, nullptr);

      // Observe (A=500, B=501) -> C=502 4 times with distinct preceding tokens so no S4 match
      // (for ambig margin, w=1 -> cnt=4 < 6 so ambiguous penalty *0.62 still applies while reach >= 0.40)
      for (int rep = 0; rep < 4; rep++) {
        d.observe_one(10 + rep, true, -1.f);
        d.observe_one(500, true, -1.f);
        d.observe_one(501, true, -1.f);
        d.observe_one(502, true, margin);
      }

      // Add a runner-up continuation 503 with lower weight (offline w=1) so c2_cand_ == 503
      d.observe_one(30, false, -1.f);
      d.observe_one(500, false, -1.f);
      d.observe_one(501, false, -1.f);
      d.observe_one(503, false, -1.f);

      // Query (500, 501)
      d.observe_one(40, true, -1.f);
      d.observe_one(500, true, -1.f);
      d.observe_one(501, true, -1.f);

      int32_t out[8] = {};
      float probs[8] = {};
      int k = d.propose(501, out, out_tier, probs);
      CHECK(k >= 2);
      out_next = out[1];
      out_p1 = probs[1];
      d.record_c2_check(503);
      c2_hit = d.c2_hits();
    };

    int32_t n_f = 0, n_n = 0, n_a = 0;
    float p_f = 0.f, p_n = 0.f, p_a = 0.f;
    int t_f = 0, t_n = 0, t_a = 0;
    long c2_f = 0, c2_n = 0, c2_a = 0;

    run_trigram(2.0f, n_f, p_f, t_f, c2_f);   // forced (>= 1.6)
    run_trigram(1.2f, n_n, p_n, t_n, c2_n);   // neutral [0.9, 1.6)
    run_trigram(0.3f, n_a, p_a, t_a, c2_a);   // ambiguous (< 0.9, cnt < 6)

    CHECK_EQ(t_f, 3);
    CHECK_EQ(t_n, 3);
    CHECK_EQ(t_a, 3);
    CHECK_EQ(n_f, 502);
    CHECK_EQ(n_n, 502);
    CHECK_EQ(n_a, 502);
    CHECK(p_f > p_n);
    CHECK(p_n > p_a);
    CHECK_EQ(c2_f, 1L);
    CHECK_EQ(c2_n, 1L);
    CHECK_EQ(c2_a, 1L);
  }

  // Tier 4: Forced bigrams vs ambiguous bigrams
  {
    SpecDrafter::Options o;
    o.min_suffix = 4;
    o.use_trigram = false;
    o.use_resync = false;
    o.use_rare = false;
    SpecDrafter d(o, nullptr);

    // Forced bigram: 600 -> 601 (online + margin 2.0 -> w=4, fw=4 on a single step; do 2 steps -> cnt=8, fw=8)
    for (int i = 0; i < 2; i++) {
      d.observe_one(10 + i, true, -1.f);
      d.observe_one(600, true, -1.f);
      d.observe_one(601, true, 2.0f);
    }
    // Ambiguous bigram: 700 -> 701 (online + margin 0.2 -> w=1, aw=1; 5 times -> cnt=5, forced=0, ambig=5)
    for (int i = 0; i < 5; i++) {
      d.observe_one(30 + i, true, -1.f);
      d.observe_one(700, true, -1.f);
      d.observe_one(701, true, 0.2f);
    }

    int32_t out[8] = {};
    int tier = 0;
    d.observe_one(99, true, -1.f);
    d.observe_one(600, true, -1.f);
    int k_f = d.propose(600, out, tier);
    CHECK(k_f >= 2);
    CHECK_EQ(tier, 4);
    CHECK_EQ(out[1], 601);

    d.observe_one(98, true, -1.f);
    d.observe_one(700, true, -1.f);
    int k_a = d.propose(700, out, tier);
    CHECK_EQ(k_a, 1);
    CHECK_EQ(tier, 0);
  }

  // Tier 7: Rare-IDF trigram and Rare-IDF bigram fallbacks (tok == nullptr)
  {
    // Rare-IDF trigram: unique 1-occurrence (cnt == 1 == total, ambig == 0) after rare token (u1 <= 5)
    SpecDrafter::Options o;
    o.min_suffix = 4;
    o.use_bigram = false;
    o.use_resync = false;
    SpecDrafter d_tri(o, nullptr);

    d_tri.observe_one(1, false, -1.f);
    d_tri.observe_one(800, false, -1.f);
    d_tri.observe_one(801, false, -1.f);
    d_tri.observe_one(802, false, -1.f);
    // Query with different preceding token so S4 doesn't match; u1(801) == 2 <= 5
    d_tri.observe_one(2, false, -1.f);
    d_tri.observe_one(800, false, -1.f);
    d_tri.observe_one(801, false, -1.f);

    int32_t out[8] = {};
    int tier = 0;
    int k = d_tri.propose(801, out, tier);
    CHECK(k >= 2);
    CHECK_EQ(tier, 7);
    CHECK_EQ(out[1], 802);

    // Rare-IDF bigram: tok == nullptr -> plen = 4; needs u1 in [1..4], cnt == total >= 2, ambig == 0, cnt < 4
    SpecDrafter::Options o2;
    o2.min_suffix = 4;
    o2.use_trigram = false;
    o2.use_resync = false;
    SpecDrafter d_bi(o2, nullptr);

    d_bi.observe_one(10, true, -1.f);
    d_bi.observe_one(900, true, -1.f);
    d_bi.observe_one(901, true, -1.f);  // online neutral -> w=2, total=2, cnt=2 (< 4 so Tier 4 won't fire)
    d_bi.observe_one(11, true, -1.f);
    d_bi.observe_one(900, true, -1.f);  // u1(900) == 2 <= 4

    int k2 = d_bi.propose(900, out, tier);
    CHECK(k2 >= 2);
    CHECK_EQ(tier, 7);
    CHECK_EQ(out[1], 901);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// 3. Tier 5: 2-token resync cursor advancement, staleness <= 18, and expiry > 38
// ---------------------------------------------------------------------------------------------------------------
static void test_resync_cursor() {
  SpecDrafter::Options o;
  o.use_trigram = false;
  o.use_bigram = false;
  o.use_rare = false;
  SpecDrafter d(o, nullptr);

  // Build a long template in history:
  // [1000..1005] followed by a divergence point (2000), then resync anchor (1010, 1011) -> 1012, 1013, 1014,
  // and later anchors every few tokens so we can test staleness at 18 and 19.
  std::vector<int32_t> tmpl;
  for (int i = 0; i < 60; i++) tmpl.push_back(1000 + i);
  d.observe(tmpl.data(), (int)tmpl.size(), false);
  d.mark_prompt_end();

  // Trigger Tier 1 (S4+) on [1000..1005] (L=6 -> strong DP acceptance)
  const int32_t prefix[6] = {1000, 1001, 1002, 1003, 1004, 1005};
  d.observe(prefix, 6, true);

  int32_t out[8] = {};
  float probs[8] = {};
  int tier = 0;
  int k = d.propose(1005, out, tier, probs);
  CHECK(k >= 4);
  CHECK_EQ(tier, 1);
  CHECK_EQ(out[1], 1006);

  // Accept 2 tokens (keep = 2): cursor_pos_ = last_prop_pos_ + 1 = 7 (index of 1007), cursor_stale_ = 0
  d.record_step(k, 2, 45.0, tier, probs);
  d.observe_one(1006, true);

  // Now diverge with 9999, then emit 2-token anchor (1008, 1009) which is within cursor_pos_ + [0..16]
  d.observe_one(9999, true);
  d.observe_one(1008, true);
  d.observe_one(1009, true);

  int k_rs = d.propose(1009, out, tier, probs);
  CHECK(k_rs >= 2 && k_rs <= 5);
  CHECK_EQ(tier, 5);
  CHECK_EQ(out[1], 1010);
  if (k_rs >= 3) CHECK_EQ(out[2], 1011);

  // Re-lock cursor at index of 1011 (last_prop_pos_ = 10, keep = 2 -> cursor_pos_ = 11, cursor_stale_ = 0)
  d.record_step(k_rs, 2, 45.0, tier, probs);
  d.observe_one(1010, true);

  // Advance cursor_stale_ to exactly 18 via 18 non-matching steps (each does cursor_pos_ += 1, cursor_stale_ += 1)
  // cursor_pos_ moves from 11 to 29, cursor_stale_ = 18 (still <= 18 -> Tier 5 must still fire!).
  for (int s = 0; s < 18; s++) {
    d.observe_one(5000 + s, true);
    d.record_step(1, 1, 40.0, 0);
  }
  // Anchor (1031, 1032) is at index 31..32, within cursor_pos_(29) + [0..16]
  d.observe_one(1031, true);
  d.observe_one(1032, true);
  int k_18 = d.propose(1032, out, tier, probs);
  CHECK(k_18 >= 2);
  CHECK_EQ(tier, 5);
  CHECK_EQ(out[1], 1033);

  // Re-lock cursor via keep = 2, then advance cursor_stale_ to 19 (> 18 -> Tier 5 must NOT fire!)
  d.record_step(k_18, 2, 45.0, tier, probs);  // cursor_pos_ = 34, cursor_stale_ = 0
  d.observe_one(1033, true);
  for (int s = 0; s < 19; s++) {
    d.observe_one(6000 + s, true);
    d.record_step(1, 1, 40.0, 0);
  }
  // cursor_pos_ = 53, cursor_stale_ = 19 (> 18)
  d.observe_one(1054, true);
  d.observe_one(1055, true);
  int k_19 = d.propose(1055, out, tier, probs);
  CHECK_EQ(k_19, 1);
  CHECK_EQ(tier, 0);

  // Continue advancing cursor_stale_ past 38 (to 40) so record_step() expires cursor_pos_ = -1 cleanly
  for (int s = 0; s < 21; s++) {
    d.observe_one(7000 + s, true);
    d.record_step(1, 1, 40.0, 0);
  }
  int k_exp = d.propose(7020, out, tier, probs);
  CHECK_EQ(k_exp, 1);
  CHECK_EQ(tier, 0);
}

// ---------------------------------------------------------------------------------------------------------------
// 4. Tokenizer-backed tiers: Tier 6 (Byte/Indent translation), Tier 7b (Ident -2 sentinel), Tier 8 (Indent)
// ---------------------------------------------------------------------------------------------------------------
static void test_tokenizer_tiers(const SynthTok& st) {
  // Tier 6: 6-byte case-insensitive suffix matching with indentation translation (4 -> 8 spaces) & re-tokenization.
  // Verify BOTH constructor injection AND late set_tokenizer() before observe().
  auto run_tier6 = [&](bool use_setter) {
    SpecDrafter::Options o;
    o.min_suffix = 3;
    o.use_trigram = false;
    o.use_bigram = false;
    o.use_resync = false;
    o.use_rare = false;
    o.use_indent = false;
    o.adaptive = false;  // verify full translated multi-token re-tokenization (reach >= 0.40)

    SpecDrafter d(o, use_setter ? nullptr : &st.tk);
    if (use_setter) d.set_tokenizer(&st.tk);

    // Block 1 at 4-space indent: "\n    Alpha_block_end\n    return\n"
    // Note: "Alpha_block_end" is 15 bytes; next line has 4 spaces -> "\n   " + " return" in joyai-llm pre-tokenizer.
    const std::vector<int32_t> block1 = {
        st.tok_nl, st.tok_sp4, st.tok_Alpha, st.tok__block, st.tok__end,
        st.tok_nl, st.tok_sp3, st.tok_sp_return, st.tok_nl
    };
    d.observe(block1.data(), (int)block1.size(), false);
    d.mark_prompt_end();

    // Block 2 at 8-space indent with lowercase "alpha": "\n        alpha_block_end"
    // Token suffix only matches 2 tokens (_block, _end), so Tier 1/2 do not fire.
    // Byte suffix matches 15 bytes case-insensitively ("alpha_block_end" vs "Alpha_block_end"), exact_tail = 6 >= 5.
    // cur_ind = 8, old_ind = 4 -> delta = +4 spaces -> "\n    return\n" translates to "\n        return\n".
    // joyai-llm encodes "\n        return\n" as [tok_nl, tok_sp7, tok_sp_return, tok_nl].
    const std::vector<int32_t> block2 = {
        st.tok_nl, st.tok_sp8, st.tok_alpha, st.tok__block, st.tok__end
    };
    d.observe(block2.data(), (int)block2.size(), true);

    int32_t out[8] = {};
    int tier = 0;
    int k = d.propose(st.tok__end, out, tier);
    CHECK(k >= 3);
    CHECK_EQ(tier, 6);
    CHECK_EQ(out[0], st.tok__end);
    CHECK_EQ(out[1], st.tok_nl);
    CHECK_EQ(out[2], st.tok_sp7);
    if (k >= 4) CHECK_EQ(out[3], st.tok_sp_return);
  };

  run_tier6(false);  // constructor injection
  run_tier6(true);   // late set_tokenizer() allocates head_b6_

  // Tier 7b: Mid-word subword identifier completion + "-2" word-end sentinel suppression
  {
    SpecDrafter::Options o;
    o.min_suffix = 4;
    o.use_trigram = false;
    o.use_bigram = false;
    o.use_resync = false;
    o.use_byte = false;
    o.use_indent = false;
    SpecDrafter d(o, &st.tk);

    // Observe "postal" -> "_code" twice (online neutral -> cnt=4, total=4)
    d.observe_one(st.tok_nl, true, -1.f);
    d.observe_one(st.tok_postal, true, -1.f);
    d.observe_one(st.tok__code, true, -1.f);
    d.observe_one(st.tok_space, true, -1.f);
    d.observe_one(st.tok_postal, true, -1.f);
    d.observe_one(st.tok__code, true, -1.f);

    // Query after "postal"
    d.observe_one(st.tok_nl, true, -1.f);
    d.observe_one(st.tok_postal, true, -1.f);

    int32_t out[8] = {};
    int tier = 0;
    int k = d.propose(st.tok_postal, out, tier);
    CHECK(k >= 2);
    CHECK_EQ(tier, 7);
    CHECK_EQ(out[1], st.tok__code);

    // Now observe "postal" followed by " " (non-ident-cont -> records -2 word-end sentinel) 3 times
    // Total becomes 4 + 6 = 10, sentinel count = 6 > 4 -> best_slot has next == -2 < 0 -> suppressed!
    for (int i = 0; i < 3; i++) {
      d.observe_one(st.tok_nl, true, -1.f);
      d.observe_one(st.tok_postal, true, -1.f);
      d.observe_one(st.tok_space, true, -1.f);
    }
    d.observe_one(st.tok_nl, true, -1.f);
    d.observe_one(st.tok_postal, true, -1.f);

    int k_sup = d.propose(st.tok_postal, out, tier);
    CHECK_EQ(k_sup, 1);
    CHECK_EQ(tier, 0);
  }

  // Tier 8: Line-indentation carry-over (regular line, opener ':', dedent 'return', closing '}')
  {
    SpecDrafter::Options o;
    o.min_suffix = 4;
    o.use_trigram = false;
    o.use_bigram = false;
    o.use_resync = false;
    o.use_byte = false;
    o.use_rare = false;
    SpecDrafter d(o, &st.tk);

    // Line 1: ends with opener ':' -> '\n' -> 8-space indent (records last_open_indent_tok_ = tok_sp8)
    d.observe_one(st.tok_alpha, true);
    d.observe_one(st.tok_colon, true);
    d.observe_one(st.tok_nl, true);
    d.observe_one(st.tok_sp8, true);
    d.observe_one(st.tok_postal, true);
    d.observe_one(st.tok_nl, true);

    // Line 2: regular 4-space indent (records last_indent_tok_ = tok_sp4)
    d.observe_one(st.tok_sp4, true);
    d.observe_one(st.tok_alpha, true);
    d.observe_one(st.tok_nl, true);

    int32_t out[8] = {};
    int tier = 0;

    // After regular line ending with '\n': carries over last_indent_tok_ (tok_sp4)
    int k_reg = d.propose(st.tok_nl, out, tier);
    CHECK_EQ(k_reg, 2);
    CHECK_EQ(tier, 8);
    CHECK_EQ(out[1], st.tok_sp4);

    // After opener ':' + '\n': carries over last_open_indent_tok_ (tok_sp8)
    d.observe_one(st.tok_sp4, true);
    d.observe_one(st.tok_postal, true);
    d.observe_one(st.tok_colon, true);
    d.observe_one(st.tok_nl, true);
    int k_open = d.propose(st.tok_nl, out, tier);
    CHECK_EQ(k_open, 2);
    CHECK_EQ(tier, 8);
    CHECK_EQ(out[1], st.tok_sp8);

    // After dedent keyword 'return' + '\n': suppressed
    d.observe_one(st.tok_sp8, true);
    d.observe_one(st.tok_return, true);
    d.observe_one(st.tok_nl, true);
    int k_ded = d.propose(st.tok_nl, out, tier);
    CHECK_EQ(k_ded, 1);
    CHECK_EQ(tier, 0);

    // After closing brace '}' + '\n': suppressed (last_non_ws_ == '}')
    d.observe_one(st.tok_sp4, true);
    d.observe_one(st.tok_rbrace, true);
    d.observe_one(st.tok_nl, true);
    int k_rb = d.propose(st.tok_nl, out, tier);
    CHECK_EQ(k_rb, 1);
    CHECK_EQ(tier, 0);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// 5. Top4Entry overflow halving, adaptive vs non-adaptive DP, EMA spike clamping, cal_factor() bounds
// ---------------------------------------------------------------------------------------------------------------
static void test_overflow_dp_and_calibration() {
  // Top4Entry overflow halving at total > 30000
  {
    SpecDrafter::Options o;
    o.min_suffix = 4;
    o.use_trigram = false;
    o.use_resync = false;
    o.use_rare = false;
    SpecDrafter d(o, nullptr);

    // Observe bigram (42 -> 43) 8000 times with online=true, margin=2.0 (w=4, fw=4 -> total reaches 32000 > 30000)
    // Interleave distinct tokens so suffix table does not interfere.
    for (int i = 0; i < 8000; i++) {
      d.observe_one(10000 + i, true, -1.f);
      d.observe_one(42, true, -1.f);
      d.observe_one(43, true, 2.0f);
    }
    d.observe_one(99999, true, -1.f);
    d.observe_one(42, true, -1.f);

    int32_t out[8] = {};
    int tier = 0;
    int k = d.propose(42, out, tier);
    CHECK(k >= 2);
    CHECK_EQ(tier, 4);
    CHECK_EQ(out[1], 43);
  }

  // Adaptive vs non-adaptive cost-model DP selection on a borderline probability (~0.42)
  {
    auto setup_borderline = [](bool adaptive) -> int {
      SpecDrafter::Options o;
      o.min_suffix = 4;
      o.use_bigram = false;
      o.use_resync = false;
      o.use_rare = false;
      o.adaptive = adaptive;
      SpecDrafter d(o, nullptr);

      // Build trigram (50, 51) -> 52 with ambiguous margin (<0.9) and cnt=2, total=2:
      // base_p = 2 / 3 = 0.6667; ambig penalty (*0.62) -> p_raw = 0.4133.
      // With adaptive=false: reach = 0.4133 >= 0.40 -> selects k=2.
      // With adaptive=true: cal_factor(3) = 4.2/5.0 = 0.84 -> cp[1] = 0.3472 -> rate < base_rate * 1.025 -> k=1.
      d.observe_one(1, true, -1.f);
      d.observe_one(50, true, -1.f);
      d.observe_one(51, true, -1.f);
      d.observe_one(52, true, 0.2f);  // w=1, aw=1
      d.observe_one(2, true, -1.f);
      d.observe_one(50, true, -1.f);
      d.observe_one(51, true, -1.f);
      d.observe_one(52, true, 0.2f);  // cnt=2, total=2, aw=2

      d.observe_one(3, true, -1.f);
      d.observe_one(50, true, -1.f);
      d.observe_one(51, true, -1.f);

      int32_t out[8] = {};
      int tier = 0;
      return d.propose(51, out, tier);
    };

    CHECK_EQ(setup_borderline(false), 2);
    CHECK_EQ(setup_borderline(true), 1);
  }

  // record_step() out-of-range step_ms ignored & EMA spike clamping (1.50x for k=1, 1.45x for k>=2)
  {
    SpecDrafter::Options o;
    o.norm_curve = 0;  // test unscaled EMA clamping on k=2 independently of k=1 ratio rescaling
    SpecDrafter d(o, nullptr);
    CHECK_NEAR(d.cost_ms(1), 39.0f, 1e-5f);
    CHECK_NEAR(d.cost_ms(2), 50.5f, 1e-5f);
    CHECK_NEAR(d.cost_miss_ms(2), 58.0f, 1e-5f);

    // Out-of-range step_ms (<= 5.0 or >= 1000.0) must be ignored
    d.record_step(1, 1, 5.0, 0);
    d.record_step(1, 1, 0.1, 0);
    d.record_step(1, 1, 1000.0, 0);
    d.record_step(1, 1, 5000.0, 0);
    d.record_step(2, 2, 5.0, 1);
    d.record_step(2, 1, 1000.0, 1);
    CHECK_NEAR(d.cost_ms(1), 39.0f, 1e-5f);
    CHECK_NEAR(d.cost_ms(2), 50.5f, 1e-5f);
    CHECK_NEAR(d.cost_miss_ms(2), 58.0f, 1e-5f);

    // k=1 spike clamping: alpha = 1/(0+2) = 0.5, clamped = min(500, 39*1.50) = 58.5 -> 0.5*39 + 0.5*58.5 = 48.75
    d.record_step(1, 1, 500.0, 0);
    CHECK_NEAR(d.cost_ms(1), 48.75f, 1e-4f);
    CHECK_NEAR(d.cost_miss_ms(1), 48.75f, 1e-4f);

    // k=2 hit (keep == k) spike clamping: clamped = 50.5*1.45 = 73.225 -> 0.88*50.5 + 0.12*73.225 = 53.227
    d.record_step(2, 2, 500.0, 1);
    CHECK_NEAR(d.cost_ms(2), 53.227f, 1e-3f);
    CHECK_NEAR(d.cost_miss_ms(2), 58.0f, 1e-5f);  // miss curve untouched

    // k=2 miss (keep < k) spike clamping: clamped = 58.0*1.45 = 84.1 -> 0.88*58.0 + 0.12*84.1 = 61.132
    d.record_step(2, 1, 500.0, 1);
    CHECK_NEAR(d.cost_miss_ms(2), 61.132f, 1e-3f);
    CHECK_NEAR(d.cost_ms(2), 53.227f, 1e-3f);  // hit curve untouched
  }

  // cal_factor() lower bound [0.35] and upper bound [1.35]
  {
    // Lower bound 0.35f on Tier 1 (S4+ with L >= 8 -> best_p1 = 0.98f -> expected cp[1] = 0.98f * 0.35f = 0.343f)
    SpecDrafter d_lo;
    const std::vector<int32_t> s8 = {
        10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
        99,
        10, 11, 12, 13, 14, 15, 16, 17
    };
    d_lo.observe(s8.data(), (int)s8.size(), false);
    // Raise cost_hit_[1] so DP still accepts k>=2 even when cp[1] = 0.343f
    for (int i = 0; i < 30; i++) d_lo.record_step(1, 1, 200.0, 0);
    // Drive 150 consecutive Tier 1 misses so tier_hit_sum_[1] / tier_pred_sum_[1] -> 0, clamped at 0.35f
    const float high_p[2] = {1.0f, 0.95f};
    for (int i = 0; i < 150; i++) d_lo.record_step(2, 1, 40.0, 1, high_p);

    int32_t out[8] = {};
    float probs[8] = {};
    int tier = 0;
    int k_lo = d_lo.propose(17, out, tier, probs);
    CHECK(k_lo >= 2);
    CHECK_EQ(tier, 1);
    CHECK_NEAR(probs[1], 0.98f * 0.35f, 1e-3f);

    // Upper bound 1.35f on Tier 3 (p_raw = 2/3 = 0.6667 -> expected cp[1] = (2/3) * 1.35f = 0.90f < 0.94f)
    SpecDrafter::Options o_hi;
    o_hi.min_suffix = 4;
    o_hi.use_bigram = false;
    o_hi.use_resync = false;
    o_hi.use_rare = false;
    SpecDrafter d_hi(o_hi, nullptr);

    d_hi.observe_one(1, true, -1.f);
    d_hi.observe_one(200, true, -1.f);
    d_hi.observe_one(201, true, -1.f);
    d_hi.observe_one(202, true, -1.f);  // online neutral: cnt=2, total=2 -> p_raw = 2/3
    d_hi.observe_one(2, true, -1.f);
    d_hi.observe_one(200, true, -1.f);
    d_hi.observe_one(201, true, -1.f);

    // Drive 150 consecutive Tier 3 hits with low predicted p=0.10 so ratio -> 10.0, clamped at 1.35f
    const float low_p[2] = {1.0f, 0.10f};
    for (int i = 0; i < 150; i++) d_hi.record_step(2, 2, 40.0, 3, low_p);

    int k_hi = d_hi.propose(201, out, tier, probs);
    CHECK(k_hi >= 2);
    CHECK_EQ(tier, 3);
    CHECK_NEAR(probs[1], (2.0f / 3.0f) * 1.35f, 1e-3f);
  }
}

}  // namespace


// ---------------------------------------------------------------------------------------------------------------
// Prefix reuse, checkpoint/undo-log rollback, memory-cap fallback, cursor reset, and ModelBackend::generate tests
// ---------------------------------------------------------------------------------------------------------------
namespace rollback_tests {

void utf8_append(std::string& s, uint32_t cp) {
  if (cp < 0x80) s += (char)cp;
  else if (cp < 0x800) { s += (char)(0xC0 | (cp >> 6)); s += (char)(0x80 | (cp & 63)); }
  else { s += (char)(0xE0 | (cp >> 12)); s += (char)(0x80 | ((cp >> 6) & 63)); s += (char)(0x80 | (cp & 63)); }
}

std::string to_gpt2_bytes(std::string_view raw) {
  static uint32_t b2cp[256] = {};
  static bool init = false;
  if (!init) {
    int n = 0;
    for (int b = 0; b < 256; b++) {
      bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
      b2cp[b] = direct ? (uint32_t)b : (uint32_t)(256 + n++);
    }
    init = true;
  }
  std::string out;
  for (unsigned char c : raw) utf8_append(out, b2cp[c]);
  return out;
}

struct TestVocab {
  tok::Tokenizer tok;
  int32_t assistant_id = -1;
  int32_t think_open_id = -1;
  int32_t think_close_id = -1;
  int32_t user_id = -1;
  int32_t eos_id = -1;
  std::vector<int32_t> word_ids;

  TestVocab() {
    tok::VocabData vd;
    vd.model = "gpt2";
    vd.pre = "joyai-llm";
    for (int b = 0; b < 256; b++) {
      char ch = (char)b;
      vd.tokens.push_back(to_gpt2_bytes(std::string_view(&ch, 1)));
      vd.types.push_back(tok::kTokNormal);
    }
    auto add_norm = [&](std::string_view raw) -> int32_t {
      int32_t id = (int32_t)vd.tokens.size();
      vd.tokens.push_back(to_gpt2_bytes(raw));
      vd.types.push_back(tok::kTokNormal);
      word_ids.push_back(id);
      return id;
    };
    auto add_ctrl = [&](std::string_view text) -> int32_t {
      int32_t id = (int32_t)vd.tokens.size();
      vd.tokens.push_back(std::string(text));
      vd.types.push_back(tok::kTokControl);
      return id;
    };
    auto add_user = [&](std::string_view text) -> int32_t {
      int32_t id = (int32_t)vd.tokens.size();
      vd.tokens.push_back(std::string(text));
      vd.types.push_back(tok::kTokUserDefined);
      return id;
    };

    // Rich set of code/chat/indent/identifier pieces to exercise every SpecDrafter tier.
    const char* pieces[] = {
        "def", " compute", "postal", "_code", "child", "pos", "return", " value", "    ", "        ",
        "\n", ":", "{", "}", "(", ")", " = ", " + ", "if ", "else", "break", "continue", "pass",
        "Halv", "orsen", "alpha", "beta", "gamma", "delta", "epsilon", "theta", "lambda", "sigma",
        " the", " quick", " brown", " fox", " jumps", " over", " lazy", " dog", "Hello", " world",
        "!", "?", ".", ",", ";", "item", "_count", "total", "_sum", "result", "_val", "index",
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    };
    for (const char* p : pieces) add_norm(p);

    assistant_id = add_ctrl("<｜Assistant｜>");
    user_id = add_ctrl("<｜User｜>");
    eos_id = add_ctrl("<｜end▁of▁sentence｜>");
    think_open_id = add_user("<think>");
    think_close_id = add_user("</think>");
    vd.eos = eos_id;

    std::string err;
    bool ok = tok.init(std::move(vd), &err);
    if (!ok) {
      fprintf(stderr, "TestVocab init failed: %s\n", err.c_str());
      std::abort();
    }
  }
};

std::vector<int32_t> make_seq(const TestVocab& v, size_t len, uint32_t seed) {
  std::vector<int32_t> out;
  out.reserve(len);
  uint32_t x = seed ? seed : 1u;
  for (size_t i = 0; i < len; i++) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    out.push_back(v.word_ids[x % v.word_ids.size()]);
  }
  return out;
}

void assert_proposals_equal(const SpecDrafter& a, const SpecDrafter& b, const std::vector<int32_t>& queries) {
  for (int32_t q : queries) {
    int32_t out_a[8] = {}, out_b[8] = {};
    float pa[8] = {}, pb[8] = {};
    int ta = -1, tb = -1;
    int ka = a.propose(q, out_a, ta, pa);
    int kb = b.propose(q, out_b, tb, pb);
    CHECK_EQ(ka, kb);
    CHECK_EQ(ta, tb);
    for (int i = 0; i < ka && i < kb; i++) {
      CHECK_EQ(out_a[i], out_b[i]);
      CHECK_EQ(pa[i], pb[i]);
    }
  }
}

void test_rollback_bit_exact(const TestVocab& v) {
  SpecDrafter::Options opt;
  opt.max_k = 8;

  // Prefix with rich patterns (indentation, openers, dedents, identifiers, repeated n-grams).
  std::vector<int32_t> prefix = make_seq(v, 320, 42);
  prefix.push_back(v.assistant_id);

  // Suffix A (e.g. <think> + generated reasoning + answer with online weights and margins).
  std::vector<int32_t> suffix_a = {v.think_open_id};
  auto extra_a = make_seq(v, 180, 1337);
  suffix_a.insert(suffix_a.end(), extra_a.begin(), extra_a.end());

  // Suffix B (Turn 2 stripped reply + new user turn + <｜Assistant｜><think>).
  std::vector<int32_t> suffix_b = make_seq(v, 96, 9999);
  suffix_b.push_back(v.user_id);
  auto extra_b = make_seq(v, 48, 2025);
  suffix_b.insert(suffix_b.end(), extra_b.begin(), extra_b.end());
  suffix_b.push_back(v.assistant_id);
  suffix_b.push_back(v.think_open_id);

  // Build drafter with checkpoint at prefix.size(), observe suffix_a (both offline + online with margins),
  // roll back to prefix.size(), then observe suffix_b.
  SpecDrafter d(opt, &v.tok);
  d.observe(prefix.data(), (int)prefix.size(), false);
  d.set_checkpoint();
  CHECK(d.has_checkpoint());
  CHECK_EQ(d.checkpoint_len(), prefix.size());

  // Observe first 20 tokens offline, rest online with varied margins (forced, neutral, ambiguous).
  d.observe(suffix_a.data(), 20, false);
  for (size_t i = 20; i < suffix_a.size(); i++) {
    float margin = (i % 3 == 0) ? 2.1f : (i % 3 == 1) ? 1.2f : 0.4f;
    d.observe_one(suffix_a[i], true, margin);
  }
  d.mark_prompt_end();

  // Roll back to checkpoint and observe suffix_b.
  CHECK(d.rollback_to(prefix.size()));
  CHECK_EQ(d.hist_size(), prefix.size());
  d.observe(suffix_b.data(), (int)suffix_b.size(), false);
  d.mark_prompt_end();

  // Reference drafter: fresh reset + full observe(prefix + suffix_b).
  std::vector<int32_t> full_b = prefix;
  full_b.insert(full_b.end(), suffix_b.begin(), suffix_b.end());
  SpecDrafter ref(opt, &v.tok);
  ref.reset();
  ref.observe(full_b.data(), (int)full_b.size(), false);
  ref.mark_prompt_end();

  CHECK(d.state_equals(ref));

  // Verify identical proposals across several query tokens (including last token and interior tokens).
  std::vector<int32_t> queries = {
      full_b.back(),
      prefix[10],
      prefix[100],
      suffix_b[5],
      v.word_ids[0],
      v.word_ids[10],
  };
  assert_proposals_equal(d, ref, queries);
}

void test_edge_cases(const TestVocab& v) {
  SpecDrafter::Options opt;
  opt.max_k = 8;

  // 1) Rollback to target_len == 0 (checkpoint at empty state).
  {
    SpecDrafter d(opt, &v.tok);
    d.set_checkpoint();
    auto seq = make_seq(v, 40, 7);
    d.observe(seq.data(), (int)seq.size(), false);
    CHECK(d.rollback_to(0));
    SpecDrafter ref(opt, &v.tok);
    CHECK(d.state_equals(ref));
  }

  // 2) Checkpoint when bytes_.size() < 6 (tests 6-byte window unwinding starting at index 0).
  {
    SpecDrafter d(opt, &v.tok);
    int32_t short_toks[2] = {(int32_t)'a', (int32_t)'b'};
    d.observe(short_toks, 2, false);
    d.set_checkpoint();
    auto tail = make_seq(v, 25, 19);
    d.observe(tail.data(), (int)tail.size(), false);
    CHECK(d.rollback_to(2));

    SpecDrafter ref(opt, &v.tok);
    ref.observe(short_toks, 2, false);
    CHECK(d.state_equals(ref));
  }

  // 3) uni_cnt_ saturation at 65,000 before checkpoint remains 65,000 after rollback.
  {
    SpecDrafter d(opt, &v.tok);
    const int32_t hot = v.word_ids[0];
    std::vector<int32_t> sat(65005, hot);
    d.observe(sat.data(), (int)sat.size(), false);
    d.set_checkpoint();
    for (int i = 0; i < 50; i++) d.observe_one(hot, true, 2.0f);
    CHECK(d.rollback_to(sat.size()));

    SpecDrafter ref(opt, &v.tok);
    ref.observe(sat.data(), (int)sat.size(), false);
    CHECK(d.state_equals(ref));
  }

  // 4) No-tokenizer mode (tok_ == nullptr) and use_byte == false.
  {
    SpecDrafter::Options no_byte = opt;
    no_byte.use_byte = false;
    SpecDrafter d(no_byte, nullptr);
    auto p = make_seq(v, 50, 101);
    auto a = make_seq(v, 30, 102);
    auto b = make_seq(v, 30, 103);
    d.observe(p.data(), (int)p.size(), false);
    d.set_checkpoint();
    d.observe(a.data(), (int)a.size(), true);
    CHECK(d.rollback_to(p.size()));
    d.observe(b.data(), (int)b.size(), false);
    d.mark_prompt_end();

    SpecDrafter ref(no_byte, nullptr);
    ref.observe(p.data(), (int)p.size(), false);
    ref.observe(b.data(), (int)b.size(), false);
    ref.mark_prompt_end();
    CHECK(d.state_equals(ref));
  }

  // 5) Repeated rollbacks to the same checkpoint + invalid target_len returns false.
  {
    SpecDrafter d(opt, &v.tok);
    auto p = make_seq(v, 40, 201);
    auto a = make_seq(v, 20, 202);
    auto b = make_seq(v, 25, 203);
    d.observe(p.data(), (int)p.size(), false);
    d.set_checkpoint();
    d.observe(a.data(), (int)a.size(), true);
    CHECK(!d.rollback_to(10));
    CHECK(!d.rollback_to(p.size() + 5));
    CHECK(d.rollback_to(d.hist_size()));
    CHECK(d.rollback_to(p.size()));
    d.observe(b.data(), (int)b.size(), true);
    CHECK(d.rollback_to(p.size()));

    SpecDrafter ref(opt, &v.tok);
    ref.observe(p.data(), (int)p.size(), false);
    CHECK(d.state_equals(ref));
  }
}

void test_sync_prompt_scenarios(const TestVocab& v) {
  SpecDrafter::Options opt;
  opt.max_k = 8;
  opt.max_undo_tokens = 128;  // small cap for fast overflow testing

  SpecDrafter d(opt, &v.tok);

  // Turn 1: prompt ends with <｜Assistant｜><think>
  std::vector<int32_t> p1 = make_seq(v, 100, 301);
  p1.push_back(v.assistant_id);
  const size_t cut1 = p1.size();
  p1.push_back(v.think_open_id);

  auto m1 = d.sync_prompt(p1.data(), p1.size(), cut1);
  CHECK(m1 == SpecDrafter::SyncMode::Incremental);
  CHECK_EQ(d.hist_size(), p1.size());
  CHECK(d.has_checkpoint());
  CHECK_EQ(d.checkpoint_len(), cut1);

  // Simulate decode generating 10 tokens + advancing resync cursor.
  auto gen1 = make_seq(v, 10, 302);
  for (int32_t t : gen1) d.observe_one(t, true, 1.8f);
  int32_t out_toks[8];
  int tier = 0;
  d.propose(gen1.back(), out_toks, tier);
  d.record_step(4, 3, 50.0, 1);

  // Turn 2a: exact continuation (lcp == drafter_.hist_size()) -> Incremental, no reset, cursor reset!
  std::vector<int32_t> p2_exact = p1;
  p2_exact.insert(p2_exact.end(), gen1.begin(), gen1.end());
  auto u2 = make_seq(v, 20, 303);
  p2_exact.insert(p2_exact.end(), u2.begin(), u2.end());
  p2_exact.push_back(v.assistant_id);
  const size_t cut2 = p2_exact.size();
  p2_exact.push_back(v.think_open_id);

  auto m2a = d.sync_prompt(p2_exact.data(), p2_exact.size(), cut2);
  CHECK(m2a == SpecDrafter::SyncMode::Incremental);
  CHECK_EQ(d.hist_size(), p2_exact.size());
  CHECK_EQ(d.checkpoint_len(), cut2);
  CHECK_EQ(d.cursor_pos(), -1);
  CHECK_EQ(d.cursor_stale(), 0);
  CHECK_EQ(d.last_prop_pos(), -1);

  // Simulate Turn 2a decode generating 15 tokens.
  auto gen2 = make_seq(v, 15, 304);
  for (int32_t t : gen2) d.observe_one(t, true, 1.5f);

  // Turn 3: chat template strips <think> from Turn 2a reply -> lcp == cut2 -> RolledBack!
  std::vector<int32_t> p3_stripped(p2_exact.begin(), p2_exact.begin() + (ptrdiff_t)cut2);
  auto reply2_clean = make_seq(v, 12, 305);
  p3_stripped.insert(p3_stripped.end(), reply2_clean.begin(), reply2_clean.end());
  p3_stripped.push_back(v.user_id);
  auto u3 = make_seq(v, 16, 306);
  p3_stripped.insert(p3_stripped.end(), u3.begin(), u3.end());
  p3_stripped.push_back(v.assistant_id);
  const size_t cut3 = p3_stripped.size();
  p3_stripped.push_back(v.think_open_id);

  auto m3 = d.sync_prompt(p3_stripped.data(), p3_stripped.size(), cut3);
  CHECK(m3 == SpecDrafter::SyncMode::RolledBack);
  CHECK_EQ(d.hist_size(), p3_stripped.size());
  CHECK_EQ(d.checkpoint_len(), cut3);
  CHECK_EQ(d.cursor_pos(), -1);
  CHECK_EQ(d.cursor_stale(), 0);
  CHECK_EQ(d.last_prop_pos(), -1);

  // Turn 4: early cancellation mid-decode, followed by retry of same prompt -> RolledBack to cut3!
  d.observe_one(v.word_ids[3], true, 1.1f);
  d.observe_one(v.word_ids[4], true, 1.1f);
  auto m4 = d.sync_prompt(p3_stripped.data(), p3_stripped.size(), cut3);
  CHECK(m4 == SpecDrafter::SyncMode::RolledBack);
  CHECK_EQ(d.hist_size(), p3_stripped.size());

  // Turn 5: intervening non-greedy request (use_spec == false -> clear_checkpoint())
  // followed by a diverged greedy request -> FullReset!
  d.observe_one(v.word_ids[5], true, 1.1f);
  d.clear_checkpoint();
  CHECK(!d.has_checkpoint());
  auto m5 = d.sync_prompt(p3_stripped.data(), p3_stripped.size(), cut3);
  CHECK(m5 == SpecDrafter::SyncMode::FullReset);
  CHECK_EQ(d.hist_size(), p3_stripped.size());
  CHECK(d.has_checkpoint());
  CHECK_EQ(d.checkpoint_len(), cut3);

  // Turn 6: earlier-turn edit (lcp < cut3) -> FullReset!
  std::vector<int32_t> p6_edited = p3_stripped;
  p6_edited[5] = (p6_edited[5] == v.word_ids[0]) ? v.word_ids[1] : v.word_ids[0];
  auto m6 = d.sync_prompt(p6_edited.data(), p6_edited.size(), cut3);
  CHECK(m6 == SpecDrafter::SyncMode::FullReset);
  CHECK_EQ(d.hist_size(), p6_edited.size());

  // Turn 7: undo-log memory cap exceeded (> 128 post-checkpoint tokens) -> overflow disables rollback -> FullReset!
  auto long_gen = make_seq(v, 140, 307);
  for (int32_t t : long_gen) d.observe_one(t, true, 1.0f);
  CHECK(d.checkpoint_overflowed());
  CHECK(!d.has_checkpoint());
  CHECK(!d.rollback_to(cut3));
  auto m7 = d.sync_prompt(p6_edited.data(), p6_edited.size(), cut3);
  CHECK(m7 == SpecDrafter::SyncMode::FullReset);
  CHECK(!d.checkpoint_overflowed());
  CHECK(d.has_checkpoint());
}

void test_model_backend_regression() {
  std::string path = __FILE__;
  size_t slash = path.rfind('/');
  std::string repo_root = (slash == std::string::npos) ? "." : path.substr(0, slash) + "/..";
  std::string mb_path = repo_root + "/src/app/model_backend.mm";
  std::ifstream in(mb_path);
  CHECK(in.good());
  if (!in) return;
  std::stringstream ss;
  ss << in.rdbuf();
  std::string src = ss.str();

  // Regression guard: ModelBackend::generate must not unconditionally call drafter_->reset() on cached prefixes.
  CHECK(src.find("drafter_->reset()") == std::string::npos);
  size_t sync_pos = src.find("drafter_->sync_prompt(");
  CHECK(sync_pos != std::string::npos);
  CHECK(src.find("drafter_->clear_checkpoint()") != std::string::npos);

  // Timer td must start after drafter synchronization finishes.
  size_t td_pos = src.find("Timer td;");
  CHECK(td_pos != std::string::npos);
  CHECK(td_pos > sync_pos);
}

void run_all() {
  TestVocab v;
  test_rollback_bit_exact(v);
  test_edge_cases(v);
  test_sync_prompt_scenarios(v);
  test_model_backend_regression();
}
}  // namespace rollback_tests

int main() {
  SynthTok st;
  init_synth_tokenizer(st);
  test_guards_and_resets();
  test_token_only_tiers();
  test_resync_cursor();
  test_tokenizer_tiers(st);
  test_overflow_dp_and_calibration();
  rollback_tests::run_all();
  fprintf(stderr, "test_spec_drafter: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
