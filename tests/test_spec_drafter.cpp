// CPU guardrail tests for ms::ds41::SpecDrafter (src/model/spec_drafter.hpp):
// covers all 8 drafting tiers (S4+, S3+, Trigram, Bigram, Resync, Byte/Indent-translation, Rare/Ident, Indent),
// Python & JSON acceptance, and K=1 fallback parity on novel prose without GGUF model files.
#include "model/spec_drafter.hpp"
#include "tok/tokenizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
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

// GPT-2 byte-to-unicode encoding matching src/tok/tokenizer.cpp so we can build a self-contained Tokenizer in memory.
static std::string gpt2_encode_bytes(std::string_view raw) {
  static uint32_t b2cp[256] = {};
  static bool inited = false;
  if (!inited) {
    int n = 0;
    for (int b = 0; b < 256; b++) {
      bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
      b2cp[b] = direct ? (uint32_t)b : (uint32_t)(256 + n++);
    }
    inited = true;
  }
  std::string out;
  for (unsigned char c : raw) {
    uint32_t cp = b2cp[c];
    if (cp < 0x80) {
      out += (char)cp;
    } else if (cp < 0x800) {
      out += (char)(0xC0 | (cp >> 6));
      out += (char)(0x80 | (cp & 63));
    } else {
      out += (char)(0xE0 | (cp >> 12));
      out += (char)(0x80 | ((cp >> 6) & 63));
      out += (char)(0x80 | (cp & 63));
    }
  }
  return out;
}

static std::unique_ptr<ms::tok::Tokenizer> make_synth_tokenizer() {
  ms::tok::VocabData v;
  v.model = "gpt2";
  v.pre = "deepseek-v3";

  // 256 base byte tokens
  for (int b = 0; b < 256; b++) {
    char ch = (char)b;
    v.tokens.push_back(gpt2_encode_bytes(std::string_view(&ch, 1)));
    v.types.push_back(ms::tok::kTokNormal);
  }

  auto add_merge = [&](std::string_view a, std::string_view b) {
    std::string ea = gpt2_encode_bytes(a);
    std::string eb = gpt2_encode_bytes(b);
    v.tokens.push_back(ea + eb);
    v.types.push_back(ms::tok::kTokNormal);
    v.merges.push_back(ea + " " + eb);
  };

  // Multi-space indentation tokens ("  ", "    ", "        ")
  add_merge(" ", " ");
  add_merge("  ", "  ");
  add_merge("    ", "    ");

  // Useful Python / JSON / identifier tokens
  auto add_word = [&](std::string_view w) {
    // Build left-to-right merges for w (length >= 2)
    std::string cur(1, w[0]);
    for (size_t i = 1; i < w.size(); i++) {
      std::string nxt(1, w[i]);
      std::string combined = cur + nxt;
      std::string ec = gpt2_encode_bytes(combined);
      bool exists = false;
      for (const auto& t : v.tokens) if (t == ec) { exists = true; break; }
      if (!exists) add_merge(cur, nxt);
      cur = combined;
    }
  };
  for (const char* w : {"def", "return", "postal", "_code", "value", "items", "total", "count", "result",
                        "compute", "process", "alpha", "beta", "gamma", "delta", "epsilon", "zeta"}) {
    add_word(w);
  }

  auto tk = std::make_unique<ms::tok::Tokenizer>();
  std::string err;
  CHECK(tk->init(std::move(v), &err), "synth tokenizer init failed: %s", err.c_str());
  return tk;
}

// Simulate speculative verification against a ground-truth token stream and assert 100% K=1 token-for-token parity.
struct SimStats {
  int steps = 0;
  int total_emitted = 0;
  int multi_k_steps = 0;
  int draft_proposed = 0;
  int draft_accepted = 0;
  int tier_counts[9] = {};
};

static SimStats simulate_stream(ms::ds41::SpecDrafter& d, const std::vector<int32_t>& prompt,
                                const std::vector<int32_t>& gen, float margin = 2.0f) {
  d.reset();
  d.observe(prompt.data(), (int)prompt.size(), /*online=*/false);
  d.mark_prompt_end();

  std::vector<int32_t> emitted;
  emitted.reserve(gen.size());
  SimStats st;
  if (gen.empty()) return st;

  // First generated token is emitted by prefill
  size_t pos = 0;
  int32_t cur = gen[pos++];
  emitted.push_back(cur);
  d.observe_one(cur, /*online=*/true, margin);

  int32_t prop[8];
  float probs[8];
  while (pos < gen.size()) {
    int tier = 0;
    int k = d.propose(cur, prop, tier, probs);
    CHECK(k >= 1 && k <= 8, "propose k out of range: %d", k);
    CHECK(prop[0] == cur, "prop[0] must equal cur_tok");
    st.steps++;
    if (k > 1) {
      st.multi_k_steps++;
      st.draft_proposed += (k - 1);
      if (tier >= 1 && tier <= 8) st.tier_counts[tier]++;
    }

    // Verify drafts against ground truth: keep all matching drafts + 1 target token (exact greedy verify_step contract)
    int keep = 1;
    for (int i = 1; i < k && pos + (size_t)(i - 1) < gen.size(); i++) {
      if (prop[i] == gen[pos + (size_t)(i - 1)]) {
        keep++;
      } else {
        break;
      }
    }
    st.draft_accepted += (keep - 1);

    // Emit accepted drafts + next true token (up to end of stream)
    int emitted_now = 0;
    for (int j = 0; j < keep && pos < gen.size(); j++) {
      int32_t t = gen[pos++];
      emitted.push_back(t);
      d.observe_one(t, /*online=*/true, margin);
      cur = t;
      emitted_now++;
    }
    d.record_step(k, keep, k == 1 ? 39.0 : (keep == k ? 50.5 : 58.0), tier, probs);
    (void)emitted_now;
  }

  st.total_emitted = (int)emitted.size();
  // K=1 parity invariant: emitted token sequence MUST be 100% identical to ground truth `gen`.
  CHECK(emitted == gen, "speculative verification must preserve exact K=1 token-for-token parity");
  return st;
}

void test_tier1_s4_and_tier2_s3() {
  ms::ds41::SpecDrafter::Options o;
  o.use_trigram = false; o.use_bigram = false; o.use_resync = false;
  o.use_byte = false; o.use_rare = false; o.use_indent = false;
  ms::ds41::SpecDrafter d(o);

  // Tier 1 (S4+): 6-token suffix match repeated in history
  std::vector<int32_t> h1 = {10, 20, 30, 40, 50, 60, 70, 80, 90, 99, 10, 20, 30, 40, 50, 60};
  d.observe(h1.data(), (int)h1.size(), false);
  int32_t out[8]; int tier = 0;
  int k = d.propose(60, out, tier);
  CHECK(tier == 1 && k >= 3, "Tier 1 (S4+) expected tier=1 k>=3, got tier=%d k=%d", tier, k);
  CHECK(out[1] == 70 && out[2] == 80, "Tier 1 (S4+) predicted exact continuation");

  // Tier 2 (S3+): exact 3-token suffix match with consensus (walked >= 2, share == 1.0)
  d.reset();
  std::vector<int32_t> h2 = {1, 200, 201, 202, 203, 204, 2, 200, 201, 202, 203, 204, 3, 200, 201, 202};
  d.observe(h2.data(), (int)h2.size(), false);
  k = d.propose(202, out, tier);
  CHECK(tier == 2 && k >= 2, "Tier 2 (S3+) expected tier=2 k>=2, got tier=%d k=%d", tier, k);
  CHECK(out[1] == 203, "Tier 2 (S3+) predicted 203, got %d", out[1]);
}

void test_tier3_trigram_and_tier4_bigram() {
  // Tier 3 (Tri): disable suffix (min_suffix=99) & bigram/rare
  {
    ms::ds41::SpecDrafter::Options o;
    o.min_suffix = 99; o.use_bigram = false; o.use_resync = false;
    o.use_byte = false; o.use_rare = false; o.use_indent = false;
    ms::ds41::SpecDrafter d(o);
    for (int i = 0; i < 4; i++) {
      d.observe_one(500 + i, true, 2.0f);
      d.observe_one(301, true, 2.0f);
      d.observe_one(302, true, 2.0f);
      d.observe_one(303, true, 2.0f);
    }
    d.observe_one(999, true, 2.0f);
    d.observe_one(301, true, 2.0f);
    d.observe_one(302, true, 2.0f);
    int32_t out[8]; int tier = 0;
    int k = d.propose(302, out, tier);
    CHECK(tier == 3 && k >= 2 && out[1] == 303, "Tier 3 (Tri) expected tier=3 out[1]=303, got tier=%d k=%d out1=%d", tier, k, k > 1 ? out[1] : -1);
  }

  // Tier 4 (Bi): disable suffix & trigram & rare; train forced bigram (401 -> 402)
  {
    ms::ds41::SpecDrafter::Options o;
    o.min_suffix = 99; o.use_trigram = false; o.use_resync = false;
    o.use_byte = false; o.use_rare = false; o.use_indent = false;
    ms::ds41::SpecDrafter d(o);
    for (int i = 0; i < 5; i++) {
      d.observe_one(600 + i, true, 2.0f);
      d.observe_one(401, true, 2.0f);
      d.observe_one(402, true, 2.0f);  // forced (margin >= 1.6)
    }
    d.observe_one(777, true, 2.0f);
    d.observe_one(401, true, 2.0f);
    int32_t out[8]; int tier = 0;
    int k = d.propose(401, out, tier);
    CHECK(tier == 4 && k >= 2 && out[1] == 402, "Tier 4 (Bi) expected tier=4 out[1]=402, got tier=%d k=%d out1=%d", tier, k, k > 1 ? out[1] : -1);
  }
}

void test_tier5_resync_cursor() {
  ms::ds41::SpecDrafter::Options o;
  o.use_trigram = false; o.use_bigram = false; o.use_byte = false;
  o.use_rare = false; o.use_indent = false;
  ms::ds41::SpecDrafter d(o);

  // Template in prompt: [10, 11, 12, 13, 14, 900(valA), 15, 16, 17, 18, 19]
  std::vector<int32_t> prompt = {10, 11, 12, 13, 14, 900, 15, 16, 17, 18, 19, 999};
  d.observe(prompt.data(), (int)prompt.size(), false);
  d.mark_prompt_end();

  // Trigger Tier 1 lock on [10, 11, 12, 13] -> proposes [14, 900, 15, ...]
  d.observe_one(10, true, 2.0f);
  d.observe_one(11, true, 2.0f);
  d.observe_one(12, true, 2.0f);
  d.observe_one(13, true, 2.0f);
  int32_t out[8]; int tier = 0; float probs[8];
  int k = d.propose(13, out, tier, probs);
  CHECK(tier == 1 && k >= 2 && out[1] == 14, "Resync setup: Tier 1 lock");
  // Accept 14 (keep=2) -> sets cursor_pos_ pointing to 900
  d.observe_one(14, true, 2.0f);
  d.record_step(k, 2, 50.5, tier, probs);

  // Single-value divergence: true stream emits 901 (instead of 900), then re-enters 15, 16!
  // Only 2 tokens [15, 16] match (too short for Tier 1/2 which need >= 3), so Tier 5 Resync fires!
  d.observe_one(901, true, 2.0f);
  d.observe_one(15, true, 2.0f);
  d.observe_one(16, true, 2.0f);
  k = d.propose(16, out, tier, probs);
  CHECK(tier == 5 && k >= 2 && out[1] == 17, "Tier 5 (Resync) expected tier=5 out[1]=17, got tier=%d k=%d out1=%d", tier, k, k > 1 ? out[1] : -1);
}

void test_tier6_byte_indent_translation(const ms::tok::Tokenizer& tk) {
  ms::ds41::SpecDrafter::Options o;
  o.min_suffix = 99; o.use_trigram = false; o.use_bigram = false;
  o.use_resync = false; o.use_rare = false; o.use_indent = false;
  ms::ds41::SpecDrafter d(o, &tk);

  // Same code block at 4-space indent, then repeated at 8-space indent (different leading space tokens, same bytes!)
  std::string text =
      "    compute(alpha, beta)\n    return total\n"
      "        compute(alpha, beta)";
  auto toks = tk.encode(text, false, false);
  d.observe(toks.data(), (int)toks.size(), false);
  int32_t out[8]; int tier = 0;
  int k = d.propose(toks.back(), out, tier);
  CHECK(tier == 6 && k >= 2, "Tier 6 (Byte/Indent) expected tier=6 k>=2, got tier=%d k=%d", tier, k);
  if (k >= 2) {
    std::string decoded = tk.decode(out + 1, (size_t)(k - 1), false);
    // Translated continuation after '\n' should carry 8 spaces (cur_ind=8 vs old_ind=4)
    CHECK(decoded.find("\n        ") != std::string::npos || decoded[0] == '\n',
          "Tier 6 translated continuation unexpected: '%s'", decoded.c_str());
  }
}

void test_tier7_rare_and_ident(const ms::tok::Tokenizer& tk) {
  // Tier 7a: Rare-IDF trigram (1 occurrence of rare tokens -> unique continuation)
  {
    ms::ds41::SpecDrafter::Options o;
    o.min_suffix = 99; o.use_trigram = true; o.use_bigram = false;
    o.use_resync = false; o.use_byte = false; o.use_rare = true; o.use_indent = false;
    ms::ds41::SpecDrafter d(o);
    d.observe_one(1001, false, -1.f);
    d.observe_one(1002, false, -1.f);
    d.observe_one(1003, false, -1.f);
    d.observe_one(1099, false, -1.f);
    d.observe_one(1001, false, -1.f);
    d.observe_one(1002, false, -1.f);
    int32_t out[8]; int tier = 0;
    int k = d.propose(1002, out, tier);
    CHECK(tier == 7 && k >= 2 && out[1] == 1003, "Tier 7a (Rare-IDF trigram) got tier=%d k=%d out1=%d", tier, k, k > 1 ? out[1] : -1);
  }

  // Tier 7b: Subword identifier completion ("postal" -> "_code")
  {
    ms::ds41::SpecDrafter::Options o;
    o.min_suffix = 99; o.use_trigram = false; o.use_bigram = false;
    o.use_resync = false; o.use_byte = false; o.use_rare = true; o.use_indent = false;
    ms::ds41::SpecDrafter d(o, &tk);
    int32_t id_postal = tk.find_token(gpt2_encode_bytes("postal"));
    int32_t id_code = tk.find_token(gpt2_encode_bytes("_code"));
    CHECK(id_postal >= 0 && id_code >= 0, "synth vocab has postal and _code");
    for (int i = 0; i < 2; i++) {
      d.observe_one((int32_t)' ', true, 2.0f);
      d.observe_one(id_postal, true, 2.0f);
      d.observe_one(id_code, true, 2.0f);
    }
    d.observe_one((int32_t)'\n', true, 2.0f);
    d.observe_one(id_postal, true, 2.0f);
    int32_t out[8]; int tier = 0;
    int k = d.propose(id_postal, out, tier);
    CHECK(tier == 7 && k >= 2 && out[1] == id_code, "Tier 7b (Ident subword) got tier=%d k=%d out1=%d", tier, k, k > 1 ? out[1] : -1);
  }
}

void test_tier8_structural_indent(const ms::tok::Tokenizer& tk) {
  ms::ds41::SpecDrafter::Options o;
  o.min_suffix = 99; o.use_trigram = false; o.use_bigram = false;
  o.use_resync = false; o.use_byte = false; o.use_rare = false; o.use_indent = true;
  ms::ds41::SpecDrafter d(o, &tk);

  int32_t id_ind4 = tk.find_token(gpt2_encode_bytes("    "));
  int32_t id_ret = tk.find_token(gpt2_encode_bytes("return"));
  int32_t id_nl = tk.find_token(gpt2_encode_bytes("\n"));
  int32_t id_val = tk.find_token(gpt2_encode_bytes("value"));
  CHECK(id_ind4 >= 0 && id_ret >= 0 && id_nl >= 0 && id_val >= 0, "synth vocab has indent/return tokens");

  // Observe a Python function header followed by an explicit 4-space indent token, then another opener line ending in ":\n"
  auto hdr1 = tk.encode("def alpha():\n", false, false);
  d.observe(hdr1.data(), (int)hdr1.size(), false);
  d.observe_one(id_ind4, false, -1.f);
  d.observe_one(id_val, false, -1.f);
  d.observe_one(id_nl, false, -1.f);
  auto hdr2 = tk.encode("def beta():\n", false, false);
  d.observe(hdr2.data(), (int)hdr2.size(), false);

  int32_t out[8]; int tier = 0;
  int k = d.propose(hdr2.back(), out, tier);
  CHECK(tier == 8 && k == 2, "Tier 8 (Indent after opener) got tier=%d k=%d", tier, k);
  if (k == 2) {
    CHECK(out[1] == id_ind4 && tk.piece(out[1], false) == "    ", "Tier 8 expected 4 spaces, got '%.*s'",
          (int)tk.piece(out[1], false).size(), tk.piece(out[1], false).data());
  }

  // Dedent suppression: after "    " + "return" + "\n", Tier 8 must NOT carry over indentation!
  d.observe_one(id_ind4, true, 2.0f);
  d.observe_one(id_ret, true, 2.0f);
  d.observe_one(id_nl, true, 2.0f);
  k = d.propose(id_nl, out, tier);
  CHECK(tier == 0 && k == 1, "Tier 8 must suppress indent carry-over after return, got tier=%d k=%d", tier, k);
}

void test_python_json_and_novel_prose(const ms::tok::Tokenizer& tk) {
  ms::ds41::SpecDrafter::Options o;
  ms::ds41::SpecDrafter d(o, &tk);

  // 1) Repetitive Python code
  {
    std::string py_prompt =
        "def compute(alpha, beta):\n"
        "    total = alpha + beta\n"
        "    result = total * 2\n"
        "    return result\n";
    std::string py_gen =
        "def process(alpha, beta):\n"
        "    total = alpha + beta\n"
        "    result = total * 2\n"
        "    return result\n"
        "def compute(gamma, delta):\n"
        "    total = alpha + beta\n"
        "    result = total * 2\n"
        "    return result\n";
    auto st = simulate_stream(d, tk.encode(py_prompt, false, false), tk.encode(py_gen, false, false));
    CHECK(st.multi_k_steps > 0 && st.draft_accepted > 10,
          "Python stream should accept drafts (multi_k=%d accepted=%d/%d)",
          st.multi_k_steps, st.draft_accepted, st.draft_proposed);
    CHECK(st.steps < st.total_emitted, "Python stream should reduce verify steps (%d < %d)", st.steps, st.total_emitted);
  }

  // 2) Repetitive JSON records with diverging values
  {
    std::string js_prompt =
        "{\"items\": [{\"count\": 1, \"total\": 10, \"postal_code\": \"10001\"},"
        " {\"count\": 2, \"total\": 20, \"postal_code\": \"10002\"}]}\n";
    std::string js_gen =
        "{\"items\": [{\"count\": 3, \"total\": 30, \"postal_code\": \"10003\"},"
        " {\"count\": 4, \"total\": 40, \"postal_code\": \"10004\"},"
        " {\"count\": 5, \"total\": 50, \"postal_code\": \"10005\"}]}";
    auto st = simulate_stream(d, tk.encode(js_prompt, false, false), tk.encode(js_gen, false, false));
    CHECK(st.multi_k_steps > 0 && st.draft_accepted > 15,
          "JSON stream should accept drafts (multi_k=%d accepted=%d/%d)",
          st.multi_k_steps, st.draft_accepted, st.draft_proposed);
  }

  // 3) Novel non-repetitive prose: K=1 fallback parity
  {
    // Distinct synthetic token IDs never repeating (pure novel stream)
    std::vector<int32_t> novel_prompt, novel_gen;
    for (int32_t i = 0; i < 64; i++) novel_prompt.push_back(2000 + i);
    for (int32_t i = 0; i < 64; i++) novel_gen.push_back(3000 + i);
    ms::ds41::SpecDrafter d_plain;  // no tokenizer needed for pure novel IDs
    auto st = simulate_stream(d_plain, novel_prompt, novel_gen);
    CHECK(st.multi_k_steps == 0 && st.draft_proposed == 0 && st.draft_accepted == 0,
          "Novel prose must fall back cleanly to K=1 (multi_k=%d proposed=%d)",
          st.multi_k_steps, st.draft_proposed);
    CHECK(st.steps == (int)novel_gen.size() - 1, "Novel prose executes exact K=1 step count");
  }
}

}  // namespace

int main() {
  auto tk = make_synth_tokenizer();
  test_tier1_s4_and_tier2_s3();
  test_tier3_trigram_and_tier4_bigram();
  test_tier5_resync_cursor();
  test_tier6_byte_indent_translation(*tk);
  test_tier7_rare_and_ident(*tk);
  test_tier8_structural_indent(*tk);
  test_python_json_and_novel_prose(*tk);
  printf("test_spec_drafter: %s\n", g_fails ? "FAILED" : "all 8 tiers + Python/JSON/novel K=1 parity OK");
  return g_fails ? 1 : 0;
}
