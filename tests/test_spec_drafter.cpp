// CPU regression tests for SpecDrafter Tier 8 block-depth tracking and Tier 6 byte-entropy gating.
// Replays DeepSeek-V4.1-Flash prompt token IDs against reference/tokenizer.json with no GPU/Metal dependency.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "core/env.hpp"
#include "model/spec_drafter.hpp"
#include "tok/json.hpp"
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

static std::string repo_root() {
  std::string f = __FILE__;
  size_t pos = f.rfind("/tests/");
  if (pos != std::string::npos) return f.substr(0, pos);
  return ".";
}

static bool read_file_str(const std::string& path, std::string& out) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  std::ostringstream ss;
  ss << in.rdbuf();
  out = ss.str();
  return true;
}

static std::vector<int32_t> read_ids(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return {};
  size_t n = (size_t)f.tellg() / 4;
  f.seekg(0);
  std::vector<int32_t> v(n);
  f.read((char*)v.data(), (std::streamsize)(n * 4));
  return v;
}

static std::unique_ptr<tok::Tokenizer> load_reference_tokenizer(const std::string& json_path, std::string* err) {
  std::string raw;
  if (!read_file_str(json_path, raw)) {
    if (err) *err = "cannot read " + json_path;
    return nullptr;
  }
  json::Value root;
  if (!json::parse(raw, root, err)) return nullptr;

  const auto& model = root["model"];
  const auto& vocab = model["vocab"];
  const auto& merges = model["merges"];
  const auto& added = root["added_tokens"];
  if (!vocab.is_object() || !merges.is_array()) {
    if (err) *err = "invalid tokenizer.json structure";
    return nullptr;
  }

  int32_t max_id = -1;
  for (const auto& [k, v] : vocab.obj()) {
    int32_t id = (int32_t)v.as_int(-1);
    if (id > max_id) max_id = id;
  }
  if (added.is_array()) {
    for (const auto& a : added.arr()) {
      int32_t id = (int32_t)a["id"].as_int(-1);
      if (id > max_id) max_id = id;
    }
  }
  if (max_id < 0) {
    if (err) *err = "empty vocab";
    return nullptr;
  }

  tok::VocabData vd;
  vd.model = "gpt2";
  vd.pre = "deepseek-v3";
  vd.bos = 0;
  vd.eos = 1;
  vd.pad = 2;
  vd.tokens.resize((size_t)max_id + 1);
  vd.types.assign((size_t)max_id + 1, tok::kTokUnused);

  for (const auto& [k, v] : vocab.obj()) {
    int32_t id = (int32_t)v.as_int(-1);
    if (id >= 0 && id <= max_id) {
      vd.tokens[(size_t)id] = k;
      vd.types[(size_t)id] = tok::kTokNormal;
    }
  }
  if (added.is_array()) {
    for (const auto& a : added.arr()) {
      int32_t id = (int32_t)a["id"].as_int(-1);
      if (id >= 0 && id <= max_id) {
        vd.tokens[(size_t)id] = a["content"].as_string();
        vd.types[(size_t)id] = a["special"].as_bool(false) ? tok::kTokControl : tok::kTokUserDefined;
      }
    }
  }
  vd.merges.reserve(merges.size());
  for (const auto& m : merges.arr()) {
    if (m.is_string()) {
      vd.merges.push_back(m.str());
    } else if (m.is_array() && m.size() == 2) {
      vd.merges.push_back(m[0].as_string() + " " + m[1].as_string());
    }
  }

  auto tk = std::make_unique<tok::Tokenizer>();
  if (!tk->init(std::move(vd), err)) return nullptr;
  return tk;
}

struct ReplayStats {
  long steps = 0;
  long k1_steps = 0;
  long spec_steps = 0;
  long drafts_prop = 0;
  long drafts_acc = 0;
  long tier_props[9] = {};
  long tier_hits[9] = {};
  long tier_misses[9] = {};
  long dash_t6_misses = 0;
  uint64_t trace_hash = 1469598103934665603ull;
};

static bool is_dash_run(std::string_view s) {
  int dashes = 0;
  for (char c : s) if (c == '-') dashes++;
  return dashes >= 3;
}

static ReplayStats replay_prompt(const tok::Tokenizer& tk, const std::vector<int32_t>& ids,
                                 SpecDrafter::Options opt, int eval_start = 1) {
  ReplayStats st;
  if (ids.size() < 2) return st;
  SpecDrafter drafter(opt, &tk);
  const int n = (int)ids.size();
  const int start = std::clamp(eval_start, 1, n - 1);
  if (start > 1) {
    drafter.observe(ids.data(), start - 1, false);
    drafter.mark_prompt_end();
  }
  int i = start - 1;
  drafter.observe_one(ids[i], true, -1.f);
  while (i + 1 < n) {
    int32_t in_buf[8];
    float pred_p[8];
    int tier = 0;
    int k = drafter.propose(ids[i], in_buf, tier, pred_p);
    int rem = n - i;
    if (k > rem) k = rem;

    st.trace_hash = (st.trace_hash ^ (uint32_t)k) * 1099511628211ull;
    st.trace_hash = (st.trace_hash ^ (uint32_t)tier) * 1099511628211ull;
    for (int j = 1; j < k; j++) {
      st.trace_hash = (st.trace_hash ^ (uint32_t)in_buf[j]) * 1099511628211ull;
    }

    int keep = 1;
    if (k > 1) {
      for (int j = 1; j < k; j++) {
        if (in_buf[j] == ids[i + j]) keep++;
        else break;
      }
      st.spec_steps++;
      st.drafts_prop += (k - 1);
      st.drafts_acc += (keep - 1);
      if (tier == 6 && keep < k) {
        std::string_view cur_pc = tk.piece(ids[i], false);
        std::string_view prop_pc = tk.piece(in_buf[keep], false);
        if (is_dash_run(cur_pc) || is_dash_run(prop_pc)) st.dash_t6_misses++;
      }
    } else {
      st.k1_steps++;
    }
    st.steps++;
    double step_ms = (k == 1) ? drafter.cost_ms(1) : (keep == k ? drafter.cost_ms(k) : drafter.cost_miss_ms(k));
    drafter.record_step(k, keep, step_ms, tier, pred_p);
    for (int j = 1; j <= keep && i + j < n; j++) {
      drafter.observe_one(ids[i + j], true, -1.f);
    }
    i += keep;
  }
  for (int t = 1; t < 9; t++) {
    st.tier_props[t] = drafter.tier_props(t);
    st.tier_hits[t] = drafter.tier_hits(t);
    st.tier_misses[t] = st.tier_props[t] - st.tier_hits[t];
  }
  return st;
}

static void print_stats(const char* name, const ReplayStats& v62, const ReplayStats& cur) {
  auto rate = [](long h, long p) { return p ? 100.0 * (double)h / (double)p : 0.0; };
  fprintf(stderr,
          "  %-22s | T8: %ld/%ld (%.1f%%) -> %ld/%ld (%.1f%%) | T6: %ld/%ld (miss %ld) -> %ld/%ld (miss %ld) | K=1: %ld -> %ld\n",
          name,
          v62.tier_hits[8], v62.tier_props[8], rate(v62.tier_hits[8], v62.tier_props[8]),
          cur.tier_hits[8], cur.tier_props[8], rate(cur.tier_hits[8], cur.tier_props[8]),
          v62.tier_hits[6], v62.tier_props[6], v62.tier_misses[6],
          cur.tier_hits[6], cur.tier_props[6], cur.tier_misses[6],
          v62.k1_steps, cur.k1_steps);
}

static void test_unit_edge_cases(const tok::Tokenizer& tk) {
  // 1) Stack overflow (> 32 nested openers) resets cleanly without UB, and reset() clears all state.
  SpecDrafter::Options opt;
  opt.max_k = 8;
  SpecDrafter d(opt, &tk);
  std::string deep;
  for (int i = 0; i < 40; i++) {
    deep.append((size_t)(i % 4) * 2, ' ');
    deep += "{\n";
  }
  auto deep_ids = tk.encode(deep, false, false);
  CHECK(!deep_ids.empty());
  d.observe(deep_ids.data(), (int)deep_ids.size(), true);
  int32_t out[8];
  int tier = 0;
  int k = d.propose(deep_ids.back(), out, tier);
  CHECK(k >= 1 && k <= 8);

  // 2) reset() restores identical behavior to a fresh drafter.
  d.reset();
  SpecDrafter fresh(opt, &tk);
  auto sample = tk.encode("def f(x):\n    if x:\n        return x\n    return 0\n", false, false);
  for (int i = 0; i + 1 < (int)sample.size(); i++) {
    d.observe_one(sample[i], true, -1.f);
    fresh.observe_one(sample[i], true, -1.f);
    int32_t o1[8], o2[8];
    int t1 = 0, t2 = 0;
    int k1 = d.propose(sample[i], o1, t1);
    int k2 = fresh.propose(sample[i], o2, t2);
    CHECK(k1 == k2 && t1 == t2);
    for (int j = 0; j < k1; j++) CHECK(o1[j] == o2[j]);
  }

  // 3) Env flag defaults and overrides via ms::env_int.
  unsetenv("MACSEEK_SPEC_INDENT_DEPTH");
  unsetenv("MACSEEK_SPEC_BYTE_ENTROPY");
  CHECK(ms::env_int("MACSEEK_SPEC_INDENT_DEPTH", 1) == 1);
  CHECK(ms::env_int("MACSEEK_SPEC_BYTE_ENTROPY", 1) == 1);
  setenv("MACSEEK_SPEC_INDENT_DEPTH", "0", 1);
  setenv("MACSEEK_SPEC_BYTE_ENTROPY", "0", 1);
  CHECK(ms::env_int("MACSEEK_SPEC_INDENT_DEPTH", 1) == 0);
  CHECK(ms::env_int("MACSEEK_SPEC_BYTE_ENTROPY", 1) == 0);
  unsetenv("MACSEEK_SPEC_INDENT_DEPTH");
  unsetenv("MACSEEK_SPEC_BYTE_ENTROPY");
}

int main() {
  const std::string root = repo_root();
  std::string err;
  auto tk = load_reference_tokenizer(root + "/reference/tokenizer.json", &err);
  if (!tk) {
    fprintf(stderr, "FAIL: could not load reference/tokenizer.json: %s\n", err.c_str());
    return 1;
  }

  SpecDrafter::Options opt_v62;
  opt_v62.max_k = 8;
  opt_v62.use_indent_depth = false;
  opt_v62.use_byte_entropy = false;

  SpecDrafter::Options opt_new;
  opt_new.max_k = 8;
  opt_new.use_indent_depth = true;
  opt_new.use_byte_entropy = true;

  auto load_prompt = [&](const char* rel) {
    auto ids = read_ids(root + "/tools/prompts/" + rel);
    CHECK(!ids.empty());
    return ids;
  };

  auto py_ids = load_prompt("code_python.ids");
  auto json_ids = load_prompt("json.ids");
  auto cpp_ids = load_prompt("code_cpp.ids");
  auto prose_ids = load_prompt("en_prose.ids");
  auto needle32_ids = load_prompt("long_needle_d50_32k.ids");
  auto needle199_ids = load_prompt("long_needle_d50.ids");

  auto py_v62 = replay_prompt(*tk, py_ids, opt_v62);
  auto py_new = replay_prompt(*tk, py_ids, opt_new);
  print_stats("code_python.ids", py_v62, py_new);

  auto json_v62 = replay_prompt(*tk, json_ids, opt_v62);
  auto json_new = replay_prompt(*tk, json_ids, opt_new);
  print_stats("json.ids", json_v62, json_new);

  auto cpp_v62 = replay_prompt(*tk, cpp_ids, opt_v62);
  auto cpp_new = replay_prompt(*tk, cpp_ids, opt_new);
  print_stats("code_cpp.ids", cpp_v62, cpp_new);

  auto prose_v62 = replay_prompt(*tk, prose_ids, opt_v62);
  auto prose_new = replay_prompt(*tk, prose_ids, opt_new);
  print_stats("en_prose.ids", prose_v62, prose_new);

  // Replay last 512 tokens of 32K and 199K needle prompts after observing the prompt prefix.
  const int n32_start = std::max(1, (int)needle32_ids.size() - 512);
  auto n32_v62 = replay_prompt(*tk, needle32_ids, opt_v62, n32_start);
  auto n32_new = replay_prompt(*tk, needle32_ids, opt_new, n32_start);
  print_stats("long_needle_d50_32k", n32_v62, n32_new);

  const int n199_start = std::max(1, (int)needle199_ids.size() - 512);
  auto n199_v62 = replay_prompt(*tk, needle199_ids, opt_v62, n199_start);
  auto n199_new = replay_prompt(*tk, needle199_ids, opt_new, n199_start);
  print_stats("long_needle_d50_199k", n199_v62, n199_new);

  // 1) Higher Tier 8 hit rate on code_python.ids and json.ids.
  auto hit_rate = [](long h, long p) { return p > 0 ? (double)h / (double)p : 0.0; };
  CHECK(py_new.tier_props[8] > 0);
  CHECK(hit_rate(py_new.tier_hits[8], py_new.tier_props[8]) > hit_rate(py_v62.tier_hits[8], py_v62.tier_props[8]));
  CHECK(py_new.tier_misses[8] < py_v62.tier_misses[8]);

  CHECK(json_new.tier_props[8] > 0);
  CHECK(hit_rate(json_new.tier_hits[8], json_new.tier_props[8]) > hit_rate(json_v62.tier_hits[8], json_v62.tier_props[8]));
  CHECK(json_new.tier_misses[8] < json_v62.tier_misses[8]);

  // 2) No Tier 8 regression on code_cpp.ids (C++ ';' lines stay exempt from JSON dedent rule).
  CHECK(cpp_new.tier_hits[8] >= cpp_v62.tier_hits[8]);
  CHECK(cpp_new.tier_misses[8] <= cpp_v62.tier_misses[8]);

  // 3) Zero Tier 6 misses on repeated dashes in long_needle_d50_32k.ids.
  CHECK(n32_new.dash_t6_misses == 0);
  CHECK(n32_new.tier_misses[6] <= n32_v62.tier_misses[6]);

  // 4) Fewer Tier 6 misses on long_needle_d50.ids.
  CHECK(n199_new.tier_misses[6] < n199_v62.tier_misses[6]);

  // 5) Unchanged K=1 fallback parity on en_prose.ids (no extra speculative steps; Tier 8 never fires on prose).
  CHECK(prose_new.tier_props[8] == 0);
  CHECK(prose_new.k1_steps >= prose_v62.k1_steps);
  CHECK(prose_new.spec_steps <= prose_v62.spec_steps);
  CHECK(prose_new.tier_misses[6] <= prose_v62.tier_misses[6]);
  SpecDrafter::Options opt_depth_only = opt_v62;
  opt_depth_only.use_indent_depth = true;
  auto prose_depth_only = replay_prompt(*tk, prose_ids, opt_depth_only);
  CHECK(prose_depth_only.k1_steps == prose_v62.k1_steps);
  CHECK(prose_depth_only.trace_hash == prose_v62.trace_hash);

  // 6) Exact v6.2 behavior when both MACSEEK_* flags are set to 0.
  setenv("MACSEEK_SPEC_INDENT_DEPTH", "0", 1);
  setenv("MACSEEK_SPEC_BYTE_ENTROPY", "0", 1);
  SpecDrafter::Options opt_env_off;
  opt_env_off.max_k = 8;
  opt_env_off.use_indent_depth = ms::env_int("MACSEEK_SPEC_INDENT_DEPTH", 1) != 0;
  opt_env_off.use_byte_entropy = ms::env_int("MACSEEK_SPEC_BYTE_ENTROPY", 1) != 0;
  unsetenv("MACSEEK_SPEC_INDENT_DEPTH");
  unsetenv("MACSEEK_SPEC_BYTE_ENTROPY");
  CHECK(!opt_env_off.use_indent_depth && !opt_env_off.use_byte_entropy);
  auto py_env_off = replay_prompt(*tk, py_ids, opt_env_off);
  auto json_env_off = replay_prompt(*tk, json_ids, opt_env_off);
  auto n32_env_off = replay_prompt(*tk, needle32_ids, opt_env_off, n32_start);
  auto n199_env_off = replay_prompt(*tk, needle199_ids, opt_env_off, n199_start);
  CHECK(py_env_off.trace_hash == py_v62.trace_hash);
  CHECK(json_env_off.trace_hash == json_v62.trace_hash);
  CHECK(n32_env_off.trace_hash == n32_v62.trace_hash);
  CHECK(n199_env_off.trace_hash == n199_v62.trace_hash);
  // Pin exact v6.2 baseline counts when both flags are off.
  CHECK(py_env_off.tier_hits[8] == 17 && py_env_off.tier_props[8] == 24);
  CHECK(json_env_off.tier_hits[8] == 32 && json_env_off.tier_props[8] == 42);
  CHECK(n32_env_off.tier_hits[6] == 0 && n32_env_off.tier_props[6] == 4);
  CHECK(n199_env_off.tier_hits[8] == 17 && n199_env_off.tier_props[8] == 29);
  CHECK(n199_env_off.tier_hits[6] == 10 && n199_env_off.tier_props[6] == 25);

  // 7) Edge-case unit tests.
  test_unit_edge_cases(*tk);

  fprintf(stderr, "test_spec_drafter: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
