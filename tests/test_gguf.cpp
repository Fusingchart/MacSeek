// GGUF parser test: all 5 splits of the real model vs docs/tensors.txt (all 1043 tensors: name, type, dims, nbytes,
// file, absolute offset) + typed metadata spot checks. Skips (exit 0) if the model files are absent.
#include "gguf/gguf.hpp"
#include "core/timer.hpp"
#include "ref/synth_fixtures.hpp"

#include <csignal>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

static std::string repo_root() { std::string f = __FILE__; return f.substr(0, f.rfind("/tests/")); }

static std::string dims_str(const ms::TensorInfo& t) {
  std::string s = "[";
  for (int d = 0; d < t.n_dims; d++) { if (d) s += ", "; s += std::to_string(t.ne[d]); }
  return s + "]";
}

static bool expect_gguf_abort(const std::string& path) {
  fflush(stdout);
  fflush(stderr);
  pid_t pid = fork();
  if (pid < 0) return false;
  if (pid == 0) {
    // Silence expected parse-error stderr in child before abort()
    freopen("/dev/null", "w", stderr);
    ms::Gguf g(path);
    _exit(0);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) < 0) return false;
  return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
}

static void test_synthetic_gguf() {
  // Valid synthetic GGUF v3 with typed KV metadata and tensor data
  ms::synth::SynthGgufBuilder b;
  b.add_kv_str("general.architecture", "deepseek41");
  b.add_kv_u32("deepseek41.block_count", 4);
  b.add_kv_f32("deepseek41.expert_weights_scale", 1.5f);
  b.add_kv_bool("deepseek41.expert_weights_norm", true);
  b.add_kv_arr_str("tokenizer.ggml.tokens", {"a", "b", "c"});
  b.add_kv_arr_i32("deepseek41.attention.compress_ratios", {0, 2, 1});
  b.add_f32_tensor("blk.0.attn_norm.weight", {4, 2}, 2.25f);
  auto valid_file = b.write_temp_file("test_gguf_valid");
  CHECK(valid_file.valid(), "create valid synthetic gguf");
  {
    ms::Gguf g(valid_file.path());
    CHECK(g.version() == 3, "synth version");
    CHECK(g.alignment() == 32, "synth align");
    CHECK(g.get_str("general.architecture") == "deepseek41", "synth arch");
    CHECK(g.get_i64("deepseek41.block_count") == 4, "synth block_count");
    CHECK(g.get_f64("deepseek41.expert_weights_scale") == 1.5, "synth f32");
    CHECK(g.kv("deepseek41.expert_weights_norm") && g.kv("deepseek41.expert_weights_norm")->u == 1, "synth bool");
    CHECK(g.get_arr_str("tokenizer.ggml.tokens").size() == 3, "synth arr str");
    CHECK(g.get_arr_i64("deepseek41.attention.compress_ratios").size() == 3, "synth arr i64");
    const ms::TensorInfo* ti = g.find("blk.0.attn_norm.weight");
    CHECK(ti && ti->n_dims == 2 && ti->ne[0] == 4 && ti->ne[1] == 2 && ti->nbytes == 32, "synth tensor info");
    if (ti) {
      float vals[8] = {};
      CHECK(ms::pread_full(g.fd(ti->split), vals, sizeof(vals), ti->offset) == (long long)sizeof(vals), "synth pread");
      CHECK(vals[0] == 2.25f && vals[7] == 2.25f, "synth tensor payload");
    }
  }

  // Malformed synthetic GGUF cases isolated via fork()+waitpid()
  {
    ms::synth::GgufFaults f; f.bad_magic = true;
    auto tf = b.write_temp_file("test_gguf_bad_magic", f);
    CHECK(tf.valid() && expect_gguf_abort(tf.path()), "bad magic rejected");
  }
  {
    ms::synth::GgufFaults f; f.version = 1;
    auto tf = b.write_temp_file("test_gguf_bad_ver", f);
    CHECK(tf.valid() && expect_gguf_abort(tf.path()), "bad version rejected");
  }
  {
    ms::synth::GgufFaults f; f.truncate_bytes = 12;
    auto tf = b.write_temp_file("test_gguf_trunc", f);
    CHECK(tf.valid() && expect_gguf_abort(tf.path()), "truncated header rejected");
  }
  {
    ms::synth::GgufFaults f; f.append_bad_kv_type = true;
    auto tf = b.write_temp_file("test_gguf_bad_kv", f);
    CHECK(tf.valid() && expect_gguf_abort(tf.path()), "invalid kv type rejected");
  }
  {
    ms::synth::SynthGgufBuilder b_off;
    ms::synth::GgufTensorSpec ts;
    ts.name = "bad_off";
    ts.ne = {4};
    ts.gtype = 0;
    ts.data.resize(16, 0);
    ts.offset_override = UINT64_MAX - 8;
    b_off.add_tensor(std::move(ts));
    auto tf = b_off.write_temp_file("test_gguf_off_ovf");
    CHECK(tf.valid() && expect_gguf_abort(tf.path()), "tensor offset overflow rejected");
  }
}

int main() {
  // type table sanity
  CHECK(ms::type_bytes(ms::GType::IQ1_S, 256) == 50, "IQ1_S size");
  CHECK(ms::type_bytes(ms::GType::IQ2_XXS, 256) == 66, "IQ2_XXS size");
  CHECK(ms::type_bytes(ms::GType::IQ4_NL, 256) == 144, "IQ4_NL size");
  CHECK(ms::type_bytes(ms::GType::Q6_K, 5120) == 4200, "Q6_K size");
  CHECK(ms::Gguf::expand_splits("/a/b-00002-of-00005.gguf").size() == 5, "expand");
  CHECK(ms::Gguf::expand_splits("/a/b.gguf").size() == 1, "expand single");

  test_synthetic_gguf();

  std::string path = ms::Gguf::default_model_path();
  if (!ms::Gguf::exists(path)) {
    printf("test_gguf: synthetic checks %s; real model not found (%s), SKIP real-model check\n",
           fails ? "FAILED" : "OK", path.c_str());
    return fails ? 1 : 0;
  }
  ms::Timer t;
  ms::Gguf g(path);
  double ms_parse = t.ms();
  CHECK(g.n_splits() >= 1 && g.n_splits() == g.get_i64("split.count", g.n_splits()), "splits %d", g.n_splits());
  CHECK(g.tensors().size() == 1043, "tensors %zu", g.tensors().size());
  CHECK(g.alignment() == 32, "align");

  // tensor table vs docs/tensors.txt (exact types/offsets for 1017 UD-IQ1_S; exact names & shapes for all DS4.1 builds)
  const bool is_1017_ud = path.find("1017") != std::string::npos && path.find("UD-IQ1_S") != std::string::npos;
  std::ifstream in(repo_root() + "/docs/tensors.txt");
  CHECK(in.good(), "docs/tensors.txt missing");
  std::string line; size_t n = 0, ok = 0;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::vector<std::string> col; std::stringstream ss(line); std::string c;
    while (std::getline(ss, c, '\t')) col.push_back(c);
    CHECK(col.size() == 6, "bad line %s", line.c_str());
    if (col.size() != 6) continue;
    n++;
    const ms::TensorInfo* ti = g.find(col[0]);
    CHECK(ti, "missing tensor %s", col[0].c_str());
    if (!ti) continue;
    bool good = true;
    good &= dims_str(*ti) == col[2];
    good &= ti->nbytes == ms::type_bytes(ti->type, (uint64_t)ti->nelements());
    if (is_1017_ud) {
      good &= std::string(ms::type_name(ti->type)) == col[1];
      good &= std::to_string(ti->nbytes) == col[3];
      good &= g.basename(ti->split) == col[4];
      good &= std::to_string(ti->offset) == col[5];
    }
    CHECK(good, "mismatch %s: got %s %s %llu %s %llu", col[0].c_str(), ms::type_name(ti->type), dims_str(*ti).c_str(),
          (unsigned long long)ti->nbytes, g.basename(ti->split).c_str(), (unsigned long long)ti->offset);
    ok += good;
  }
  CHECK(n == 1043, "docs lines %zu", n);

  // metadata: typed scalars and arrays
  CHECK(g.get_str("general.architecture") == "deepseek41", "arch");
  CHECK(g.get_i64("deepseek41.block_count") == 40, "block_count");
  CHECK(g.get_i64("deepseek41.expert_count") == 384, "experts");
  CHECK(g.kv("deepseek41.expert_weights_norm") && g.kv("deepseek41.expert_weights_norm")->type == ms::KvType::BOOL &&
        g.kv("deepseek41.expert_weights_norm")->u == 1, "bool");
  CHECK(g.get_f64("deepseek41.expert_weights_scale") == 1.5, "f32 scalar");
  CHECK(g.get_arr_str("tokenizer.ggml.tokens").size() == 129280, "tokens %zu", g.get_arr_str("tokenizer.ggml.tokens").size());
  CHECK(g.get_arr_str("tokenizer.ggml.merges").size() == 127741, "merges");
  CHECK(g.get_arr_i64("tokenizer.ggml.token_type").size() == 129280, "token_type");
  auto tm = g.get_arr_i64("deepseek41.engram.token_map");
  CHECK(tm.size() == 129280 && tm[7] == 7, "token_map");
  auto mult = g.get_arr_i64("deepseek41.ple.layer_multipliers");
  CHECK(mult.size() == 8 && mult[0] == 76632096046245LL && mult[7] == 82619226485591LL, "multipliers");
  auto ho = g.get_arr_i64("deepseek41.ple.head_offsets");
  CHECK(ho.size() == 48 && ho[1] == 16000057, "head_offsets");
  auto cr = g.get_arr_i64("deepseek41.attention.compress_ratios");
  CHECK(cr.size() == 43 && cr[0] == 0 && cr[2] == 2 && cr[39] == 1, "compress_ratios");
  auto clamp = g.get_arr_f32("deepseek41.swiglu_clamp_exp");
  CHECK(clamp.size() == 40 && clamp[0] == 10.0f, "f32 array");
  CHECK(g.get_i64("split.count") == g.n_splits(), "split.count");
  CHECK(g.get_str("tokenizer.chat_template").size() > 1000, "chat template");
  const auto* pe = g.find("per_layer_token_embd.weight");
  CHECK(pe && pe->row_bytes() == ms::type_bytes(pe->type, 256) && pe->ne[1] == 768022850, "engram table");

  printf("test_gguf: parsed %d splits, %zu tensors, %zu kv in %.1f ms; %zu/%zu tensor rows match docs/tensors.txt; %s\n",
         g.n_splits(), g.tensors().size(), g.keys().size(), ms_parse, ok, n, fails ? "FAILED" : "OK");
  return fails ? 1 : 0;
}
