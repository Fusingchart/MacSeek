// Unit and regression tests for SpecDrafter prefix reuse, checkpoint/undo-log rollback,
// memory-cap fallback, cursor reset, and ModelBackend::generate integration.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "model/spec_drafter.hpp"
#include "tok/tokenizer.hpp"

using namespace ms;
using ms::ds41::SpecDrafter;

static int g_pass = 0, g_fail = 0;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (cond) {                                                                          \
      g_pass++;                                                                          \
    } else {                                                                             \
      g_fail++;                                                                          \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                    \
    }                                                                                    \
  } while (0)

#define CHECK_EQ(a, b)                                                                   \
  do {                                                                                   \
    auto _a = (a);                                                                       \
    auto _b = (b);                                                                       \
    if (_a == _b) {                                                                      \
      g_pass++;                                                                          \
    } else {                                                                             \
      g_fail++;                                                                          \
      fprintf(stderr, "FAIL %s:%d: %s == %s\n", __FILE__, __LINE__, #a, #b);             \
    }                                                                                    \
  } while (0)

namespace {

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

}  // namespace

int main() {
  TestVocab v;
  test_rollback_bit_exact(v);
  test_edge_cases(v);
  test_sync_prompt_scenarios(v);
  test_model_backend_regression();
  printf("test_spec_drafter: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
