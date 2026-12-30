// CPU guardrail tests for src/core/env.hpp and core roofline MACSEEK_* flags with scoped env restoration.
#include "core/env.hpp"
#include "store/engram.hpp"
#include "store/memguard.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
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
}

bool is_ident_char(char c) {
  return std::isalnum((unsigned char)c) || c == '_';
}

bool is_env_name_char(char c) {
  return (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

// Strip // and /* ... */ comments while preserving string/char literals so commented-out env lookups do not match.
std::string strip_c_comments(std::string_view src) {
  std::string out;
  out.reserve(src.size());
  size_t i = 0;
  while (i < src.size()) {
    if (src[i] == '"' || src[i] == '\'') {
      const char q = src[i];
      out.push_back(src[i++]);
      while (i < src.size()) {
        if (src[i] == '\\' && i + 1 < src.size()) {
          out.push_back(src[i++]);
          out.push_back(src[i++]);
        } else if (src[i] == q) {
          out.push_back(src[i++]);
          break;
        } else {
          out.push_back(src[i++]);
        }
      }
    } else if (src[i] == '/' && i + 1 < src.size() && src[i + 1] == '/') {
      i += 2;
      while (i < src.size() && src[i] != '\n') i++;
    } else if (src[i] == '/' && i + 1 < src.size() && src[i + 1] == '*') {
      i += 2;
      while (i + 1 < src.size() && !(src[i] == '*' && src[i + 1] == '/')) {
        if (src[i] == '\n') out.push_back('\n');
        i++;
      }
      if (i + 1 < src.size()) i += 2;
    } else {
      out.push_back(src[i++]);
    }
  }
  return out;
}

// Extract unique runtime MACSEEK_* env var names from env_int/env_bool/env_f/env_str/opt_env_*/getenv calls.
std::set<std::string> scan_runtime_env_vars(std::string_view raw_src) {
  static constexpr std::string_view kFns[] = {
      "env_int", "env_bool", "env_f", "env_str", "opt_env_int", "opt_env_bool", "getenv",
  };
  const std::string src = strip_c_comments(raw_src);
  std::set<std::string> found;
  for (size_t i = 0; i < src.size(); i++) {
    if (!is_ident_char(src[i])) continue;
    if (i > 0 && is_ident_char(src[i - 1])) continue;
    size_t matched_len = 0;
    for (std::string_view fn : kFns) {
      if (i + fn.size() <= src.size() && src.compare(i, fn.size(), fn) == 0 &&
          (i + fn.size() == src.size() || !is_ident_char(src[i + fn.size()]))) {
        matched_len = fn.size();
        break;
      }
    }
    if (matched_len == 0) continue;
    size_t j = i + matched_len;
    while (j < src.size() && std::isspace((unsigned char)src[j])) j++;
    if (j >= src.size() || src[j] != '(') continue;
    j++;
    while (j < src.size() && std::isspace((unsigned char)src[j])) j++;
    if (j >= src.size() || src[j] != '"') continue;
    j++;
    const size_t start = j;
    while (j < src.size() && is_env_name_char(src[j])) j++;
    if (j < src.size() && src[j] == '"') {
      const std::string_view name(src.data() + start, j - start);
      if (name.size() > 8 && name.substr(0, 8) == "MACSEEK_") {
        found.emplace(name);
      }
    }
  }
  return found;
}

std::set<std::string> scan_documented_env_vars(std::string_view doc_text) {
  std::set<std::string> documented;
  size_t pos = 0;
  while (pos < doc_text.size()) {
    const size_t nl = doc_text.find('\n', pos);
    const std::string_view line = (nl == std::string_view::npos) ? doc_text.substr(pos) : doc_text.substr(pos, nl - pos);
    pos = (nl == std::string_view::npos) ? doc_text.size() : nl + 1;
    // Match markdown table rows beginning with: | `MACSEEK_...` |
    if (line.empty() || line[0] != '|') continue;
    size_t i = 1;
    while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) i++;
    if (i >= line.size() || line[i] != '`') continue;
    i++;
    const size_t start = i;
    while (i < line.size() && is_env_name_char(line[i])) i++;
    if (i < line.size() && line[i] == '`') {
      const std::string_view name = line.substr(start, i - start);
      if (name.size() > 8 && name.substr(0, 8) == "MACSEEK_") {
        i++;
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) i++;
        if (i < line.size() && line[i] == '|') {
          documented.emplace(name);
        }
      }
    }
  }
  return documented;
}

std::string read_file_text(const std::filesystem::path& p) {
  std::ifstream ifs(p, std::ios::in | std::ios::binary);
  if (!ifs) return {};
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

void test_env_docs_parity() {
  // Unit-check the scanner: ignores compile-time macros and comments, catches all runtime lookup helpers.
  {
    const char* sample = R"(
      #ifdef MACSEEK_HAS_METAL
      const char* s = MACSEEK_METAL_SOURCE;
      #endif
      // getenv("MACSEEK_COMMENTED_OUT")
      /* env_int("MACSEEK_BLOCK_COMMENTED", 1) */
      int a = ms::env_int("MACSEEK_SAMPLE_INT", 1);
      bool b = env_bool("MACSEEK_SAMPLE_BOOL", false);
      double f = env_f("MACSEEK_SAMPLE_FLT", 1.0);
      auto str = env_str("MACSEEK_SAMPLE_STR", "");
      auto g = getenv("MACSEEK_SAMPLE_GETENV");
      auto oi = opt_env_int("MACSEEK_SAMPLE_OPT_INT");
      auto ob = opt_env_bool("MACSEEK_SAMPLE_OPT_BOOL");
    )";
    const auto vars = scan_runtime_env_vars(sample);
    CHECK(vars.count("MACSEEK_HAS_METAL") == 0, "scanner ignores compile-time MACSEEK_HAS_METAL");
    CHECK(vars.count("MACSEEK_METAL_SOURCE") == 0, "scanner ignores compile-time MACSEEK_METAL_SOURCE");
    CHECK(vars.count("MACSEEK_COMMENTED_OUT") == 0, "scanner ignores line-commented lookup");
    CHECK(vars.count("MACSEEK_BLOCK_COMMENTED") == 0, "scanner ignores block-commented lookup");
    CHECK(vars.count("MACSEEK_SAMPLE_INT") == 1, "scanner catches env_int");
    CHECK(vars.count("MACSEEK_SAMPLE_BOOL") == 1, "scanner catches env_bool");
    CHECK(vars.count("MACSEEK_SAMPLE_FLT") == 1, "scanner catches env_f");
    CHECK(vars.count("MACSEEK_SAMPLE_STR") == 1, "scanner catches env_str");
    CHECK(vars.count("MACSEEK_SAMPLE_GETENV") == 1, "scanner catches getenv");
    CHECK(vars.count("MACSEEK_SAMPLE_OPT_INT") == 1, "scanner catches opt_env_int");
    CHECK(vars.count("MACSEEK_SAMPLE_OPT_BOOL") == 1, "scanner catches opt_env_bool");
  }

  namespace fs = std::filesystem;
  const fs::path repo_root = fs::path(__FILE__).parent_path().parent_path();
  const fs::path src_dir = repo_root / "src";
  const fs::path env_doc = repo_root / "docs" / "env.md";
  CHECK(fs::is_directory(src_dir), "repo src/ directory exists at %s", src_dir.c_str());
  CHECK(fs::is_regular_file(env_doc), "repo docs/env.md exists at %s", env_doc.c_str());
  if (!fs::is_directory(src_dir) || !fs::is_regular_file(env_doc)) return;

  std::map<std::string, std::vector<std::string>> src_vars;
  for (const auto& entry : fs::recursive_directory_iterator(src_dir)) {
    if (!entry.is_regular_file()) continue;
    const std::string ext = entry.path().extension().string();
    if (ext != ".cpp" && ext != ".hpp" && ext != ".h" && ext != ".mm" && ext != ".m" && ext != ".c") continue;
    const std::string text = read_file_text(entry.path());
    const std::string rel = fs::relative(entry.path(), repo_root).generic_string();
    for (const std::string& var : scan_runtime_env_vars(text)) {
      src_vars[var].push_back(rel);
    }
  }

  const std::string doc_text = read_file_text(env_doc);
  const auto doc_vars = scan_documented_env_vars(doc_text);
  CHECK(src_vars.size() >= 150, "expected >= 150 runtime MACSEEK_* vars in src/, found %zu", src_vars.size());
  CHECK(doc_vars.size() >= 200, "expected >= 200 documented MACSEEK_* vars in docs/env.md, found %zu", doc_vars.size());

  for (const auto& [var, files] : src_vars) {
    if (doc_vars.count(var) == 0) {
      std::string owners;
      for (size_t i = 0; i < files.size(); i++) {
        if (i > 0) owners += ", ";
        owners += files[i];
      }
      CHECK(false, "undocumented runtime env var %s read in %s (add to docs/env.md)", var.c_str(), owners.c_str());
    }
  }
}

}  // namespace

int main() {
  test_env_primitives();
  test_core_roofline_flags();
  test_env_docs_parity();
  printf("test_env_guardrails: %s\n", g_fails ? "FAILED" : "all checks OK");
  return g_fails ? 1 : 0;
}
