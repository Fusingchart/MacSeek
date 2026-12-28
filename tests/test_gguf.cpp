// GGUF parser test: all 5 splits of the real model vs docs/tensors.txt (all 1043 tensors: name, type, dims, nbytes,
// file, absolute offset) + typed metadata spot checks. Skips (exit 0) if the model files are absent.
#include "gguf/gguf.hpp"
#include "core/timer.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

static std::string repo_root() { std::string f = __FILE__; return f.substr(0, f.rfind("/tests/")); }

static std::string dims_str(const ms::TensorInfo& t) {
  std::string s = "[";
  for (int d = 0; d < t.n_dims; d++) { if (d) s += ", "; s += std::to_string(t.ne[d]); }
  return s + "]";
}

namespace {

struct TempFile {
  std::string path;
  explicit TempFile(const std::string& name) {
    const char* tmp = getenv("TMPDIR");
    path = std::string(tmp ? tmp : "/tmp") + "/ms_test_gguf_" + std::to_string((long long)getpid()) + "_" + name;
  }
  ~TempFile() { if (!path.empty()) unlink(path.c_str()); }
};

struct Buf {
  std::vector<uint8_t> b;
  void raw(const void* p, size_t n) { const auto* s = (const uint8_t*)p; b.insert(b.end(), s, s + n); }
  void u8(uint8_t v) { b.push_back(v); }
  void u32(uint32_t v) { raw(&v, 4); }
  void u64(uint64_t v) { raw(&v, 8); }
  void str(const std::string& s) { u64(s.size()); raw(s.data(), s.size()); }
  void header(uint64_t nt, uint64_t nkv, uint32_t ver = 3) { raw("GGUF", 4); u32(ver); u64(nt); u64(nkv); }
  bool write(const std::string& path) const {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    if (!b.empty()) out.write((const char*)b.data(), (std::streamsize)b.size());
    return out.good();
  }
};

template <class Fn>
void check_throws(Fn&& fn, const char* what) {
  bool threw = false;
  try {
    fn();
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw, "expected std::runtime_error: %s", what);
}

void test_malformed_and_bounds() {
  // type_bytes divisibility and overflow
  check_throws([] { (void)ms::type_bytes(ms::GType::IQ1_S, 100); }, "type_bytes non-divisible");
  check_throws([] { (void)ms::type_bytes(ms::GType::F32, std::numeric_limits<uint64_t>::max() - 3); }, "type_bytes F32 overflow");
  check_throws([] {
    uint64_t blocks = std::numeric_limits<uint64_t>::max() / 292 + 1;
    (void)ms::type_bytes(ms::GType::Q8_K, blocks * 256);
  }, "type_bytes Q8_K overflow");

  // TensorInfo::nelements() validation and overflow
  check_throws([] { ms::TensorInfo ti; ti.ne[0] = 0; (void)ti.nelements(); }, "nelements zero dim");
  check_throws([] { ms::TensorInfo ti; ti.ne[0] = -4; (void)ti.nelements(); }, "nelements negative dim");
  check_throws([] { ms::TensorInfo ti; ti.ne[0] = 1LL << 32; ti.ne[1] = 1LL << 32; (void)ti.nelements(); }, "nelements overflow");

  // Missing file and empty file
  check_throws([] { ms::Gguf g(std::vector<std::string>{"/tmp/ms_nonexistent_file_999999.gguf"}); }, "missing file");
  {
    TempFile tf("empty.gguf");
    Buf b; CHECK(b.write(tf.path), "write empty");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "empty file");
  }

  // Truncated scalar KV
  {
    TempFile tf("trunc_scalar.gguf");
    Buf b; b.header(0, 1); b.str("k"); b.u32((uint32_t)ms::KvType::U64); b.u32(123);  // only 4 of 8 bytes
    CHECK(b.write(tf.path), "write trunc_scalar");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "truncated scalar");
  }

  // String length > remaining file size
  {
    TempFile tf("huge_str.gguf");
    Buf b; b.header(0, 1); b.u64(1ull << 28);
    CHECK(b.write(tf.path), "write huge_str");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "string past EOF");
  }

  // Huge array counts > remaining file size
  {
    TempFile tf("huge_arr_u32.gguf");
    Buf b; b.header(0, 1); b.str("a"); b.u32((uint32_t)ms::KvType::ARR);
    b.u32((uint32_t)ms::KvType::U32); b.u64(1ull << 30);
    CHECK(b.write(tf.path), "write huge_arr_u32");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "huge u32 array");
  }
  {
    TempFile tf("huge_arr_str.gguf");
    Buf b; b.header(0, 1); b.str("a"); b.u32((uint32_t)ms::KvType::ARR);
    b.u32((uint32_t)ms::KvType::STR); b.u64(1ull << 28);
    CHECK(b.write(tf.path), "write huge_arr_str");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "huge str array");
  }

  // Deeply nested arrays (> 16 levels) rejected; shallow nested arrays accepted
  {
    TempFile tf("deep_arr.gguf");
    Buf b; b.header(0, 1); b.str("nested"); b.u32((uint32_t)ms::KvType::ARR);
    for (int d = 0; d < 17; d++) { b.u32((uint32_t)ms::KvType::ARR); b.u64(1); }
    b.u32((uint32_t)ms::KvType::U32); b.u64(1); b.u32(7);
    CHECK(b.write(tf.path), "write deep_arr");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "deeply nested array");
  }
  {
    TempFile tf("valid_nested.gguf");
    Buf b; b.header(0, 2);
    b.str("general.alignment"); b.u32((uint32_t)ms::KvType::U32); b.u32(64);
    b.str("nested"); b.u32((uint32_t)ms::KvType::ARR);
    b.u32((uint32_t)ms::KvType::ARR); b.u64(1);
    b.u32((uint32_t)ms::KvType::U32); b.u64(2); b.u32(11); b.u32(22);
    CHECK(b.write(tf.path), "write valid_nested");
    ms::Gguf g(std::vector<std::string>{tf.path});
    CHECK(g.alignment() == 64, "valid alignment 64");
    const auto* v = g.kv("nested");
    CHECK(v && v->type == ms::KvType::ARR && v->aa.size() == 1 && v->aa[0].ai.size() == 2 && v->aa[0].ai[1] == 22, "valid nested arr");
    check_throws([&] { (void)g.at("does_not_exist"); }, "Gguf::at missing tensor");
  }

  // Zero and non-power-of-two general.alignment
  for (uint32_t bad_align : {0u, 3u, 48u}) {
    TempFile tf("align_" + std::to_string(bad_align) + ".gguf");
    Buf b; b.header(0, 1); b.str("general.alignment"); b.u32((uint32_t)ms::KvType::U32); b.u32(bad_align);
    CHECK(b.write(tf.path), "write bad align");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "bad alignment");
  }

  // Tensor dimension overflow, zero dim, block-size mismatch, offset wraparound, and past EOF
  {
    TempFile tf("dim_ovf.gguf");
    Buf b; b.header(1, 0);
    b.str("t"); b.u32(2); b.u64(1ull << 40); b.u64(1ull << 30); b.u32((uint32_t)ms::GType::F32); b.u64(0);
    while (b.b.size() % 32 != 0) b.u8(0);
    CHECK(b.write(tf.path), "write dim_ovf");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "tensor dim overflow");
  }
  {
    TempFile tf("dim_zero.gguf");
    Buf b; b.header(1, 0);
    b.str("t"); b.u32(1); b.u64(0); b.u32((uint32_t)ms::GType::F32); b.u64(0);
    CHECK(b.write(tf.path), "write dim_zero");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "tensor zero dim");
  }
  {
    TempFile tf("bad_blck.gguf");
    Buf b; b.header(1, 0);
    b.str("t"); b.u32(1); b.u64(100); b.u32((uint32_t)ms::GType::IQ1_S); b.u64(0);
    b.b.resize(b.b.size() + 256, 0);
    CHECK(b.write(tf.path), "write bad_blck");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "tensor row not multiple of block size");
  }
  {
    TempFile tf("off_wrap.gguf");
    Buf b; b.header(1, 0);
    b.str("t"); b.u32(1); b.u64(4); b.u32((uint32_t)ms::GType::F32); b.u64(std::numeric_limits<uint64_t>::max() - 16);
    while (b.b.size() % 32 != 0) b.u8(0);
    b.b.resize(b.b.size() + 64, 0);
    CHECK(b.write(tf.path), "write off_wrap");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "tensor offset wraparound");
  }
  {
    TempFile tf("past_eof.gguf");
    Buf b; b.header(1, 0);
    b.str("t"); b.u32(1); b.u64(256); b.u32((uint32_t)ms::GType::F32); b.u64(0);
    while (b.b.size() % 32 != 0) b.u8(0);
    b.b.resize(b.b.size() + 64, 0);  // needs 1024 bytes
    CHECK(b.write(tf.path), "write past_eof");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "tensor data past EOF");
  }

  // Multi-split constructor failure closes earlier split fds
  {
    TempFile s0("split0.gguf"), s1("split1.gguf");
    Buf b0; b0.header(0, 0); CHECK(b0.write(s0.path), "write split0");
    Buf b1; b1.raw("NOPE", 4); CHECK(b1.write(s1.path), "write split1");
    int probe_before = open("/dev/null", O_RDONLY);
    close(probe_before);
    check_throws([&] { ms::Gguf g(std::vector<std::string>{s0.path, s1.path}); }, "second split failure");
    int probe_after = open("/dev/null", O_RDONLY);
    close(probe_after);
    CHECK(probe_before == probe_after, "fd leak on split constructor failure (%d vs %d)", probe_before, probe_after);
  }
}

}  // namespace

int main() {
  // type table sanity
  CHECK(ms::type_bytes(ms::GType::IQ1_S, 256) == 50, "IQ1_S size");
  CHECK(ms::type_bytes(ms::GType::IQ2_XXS, 256) == 66, "IQ2_XXS size");
  CHECK(ms::type_bytes(ms::GType::IQ4_NL, 256) == 144, "IQ4_NL size");
  CHECK(ms::type_bytes(ms::GType::Q6_K, 5120) == 4200, "Q6_K size");
  CHECK(ms::Gguf::expand_splits("/a/b-00002-of-00005.gguf").size() == 5, "expand");
  CHECK(ms::Gguf::expand_splits("/a/b.gguf").size() == 1, "expand single");

  test_malformed_and_bounds();

  std::string path = ms::Gguf::default_model_path();
  if (!ms::Gguf::exists(path)) {
    printf("test_gguf: model not found (%s), SKIP real-model checks; synthetic checks %s\n", path.c_str(),
           fails ? "FAILED" : "OK");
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
