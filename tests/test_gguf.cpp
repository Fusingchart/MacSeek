// GGUF parser test: hermetic synthetic GGUF v2/v3 single-split, multi-split, metadata, alignment, 4 MiB Reader
// boundary, pread_full, and fork() death tests, followed by optional real-model verification against docs/tensors.txt
// when the model files are present.
#include "gguf/gguf.hpp"
#include "core/timer.hpp"

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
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

struct TempFiles {
  std::vector<std::string> paths;
  ~TempFiles() {
    for (const auto& p : paths) unlink(p.c_str());
  }
  std::string track(std::string p) {
    paths.push_back(p);
    return p;
  }
  std::string write_file(const std::string& p, const std::vector<uint8_t>& bytes) {
    track(p);
    std::ofstream out(p, std::ios::binary);
    CHECK(out.good(), "open temp file %s", p.c_str());
    out.write((const char*)bytes.data(), (std::streamsize)bytes.size());
    out.flush();
    CHECK(out.good(), "write temp file %s", p.c_str());
    return p;
  }
  std::string make_temp(const std::vector<uint8_t>& bytes, const char* suffix = ".gguf") {
    char tmpl[] = "/tmp/macseek_test_gguf_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "mkstemp failed");
    if (fd >= 0) close(fd);
    unlink(tmpl);
    return write_file(std::string(tmpl) + suffix, bytes);
  }
};

template <class T>
void put_pod(std::vector<uint8_t>& b, T v) {
  const uint8_t* p = (const uint8_t*)&v;
  b.insert(b.end(), p, p + sizeof(T));
}
void put_u8(std::vector<uint8_t>& b, uint8_t v) { put_pod(b, v); }
void put_i8(std::vector<uint8_t>& b, int8_t v) { put_pod(b, v); }
void put_u16(std::vector<uint8_t>& b, uint16_t v) { put_pod(b, v); }
void put_i16(std::vector<uint8_t>& b, int16_t v) { put_pod(b, v); }
void put_u32(std::vector<uint8_t>& b, uint32_t v) { put_pod(b, v); }
void put_i32(std::vector<uint8_t>& b, int32_t v) { put_pod(b, v); }
void put_u64(std::vector<uint8_t>& b, uint64_t v) { put_pod(b, v); }
void put_i64(std::vector<uint8_t>& b, int64_t v) { put_pod(b, v); }
void put_f32(std::vector<uint8_t>& b, float v) { put_pod(b, v); }
void put_f64(std::vector<uint8_t>& b, double v) { put_pod(b, v); }
void put_str(std::vector<uint8_t>& b, const std::string& s) {
  put_u64(b, s.size());
  b.insert(b.end(), s.begin(), s.end());
}
void put_kv_hdr(std::vector<uint8_t>& b, const std::string& k, ms::KvType t) {
  put_str(b, k);
  put_u32(b, (uint32_t)t);
}

struct SynthTensorDef {
  std::string name;
  std::vector<uint64_t> ne;
  uint32_t gtype;
  std::vector<uint8_t> data;
};

struct GgufBuilder {
  uint32_t version = 3;
  uint32_t align = 32;
  uint64_t nkv = 0;
  std::vector<uint8_t> kvs;
  std::vector<SynthTensorDef> tensors;

  void add_u8(const std::string& k, uint8_t v) { nkv++; put_kv_hdr(kvs, k, ms::KvType::U8); put_u8(kvs, v); }
  void add_i8(const std::string& k, int8_t v) { nkv++; put_kv_hdr(kvs, k, ms::KvType::I8); put_i8(kvs, v); }
  void add_u16(const std::string& k, uint16_t v) { nkv++; put_kv_hdr(kvs, k, ms::KvType::U16); put_u16(kvs, v); }
  void add_i16(const std::string& k, int16_t v) { nkv++; put_kv_hdr(kvs, k, ms::KvType::I16); put_i16(kvs, v); }
  void add_u32(const std::string& k, uint32_t v) { nkv++; put_kv_hdr(kvs, k, ms::KvType::U32); put_u32(kvs, v); }
  void add_i32(const std::string& k, int32_t v) { nkv++; put_kv_hdr(kvs, k, ms::KvType::I32); put_i32(kvs, v); }
  void add_u64(const std::string& k, uint64_t v) { nkv++; put_kv_hdr(kvs, k, ms::KvType::U64); put_u64(kvs, v); }
  void add_i64(const std::string& k, int64_t v) { nkv++; put_kv_hdr(kvs, k, ms::KvType::I64); put_i64(kvs, v); }
  void add_bool(const std::string& k, bool v) { nkv++; put_kv_hdr(kvs, k, ms::KvType::BOOL); put_u8(kvs, v ? 1 : 0); }
  void add_f32(const std::string& k, float v) { nkv++; put_kv_hdr(kvs, k, ms::KvType::F32); put_f32(kvs, v); }
  void add_f64(const std::string& k, double v) { nkv++; put_kv_hdr(kvs, k, ms::KvType::F64); put_f64(kvs, v); }
  void add_str(const std::string& k, const std::string& v) { nkv++; put_kv_hdr(kvs, k, ms::KvType::STR); put_str(kvs, v); }

  void add_arr_i32(const std::string& k, const std::vector<int32_t>& vs) {
    nkv++;
    put_kv_hdr(kvs, k, ms::KvType::ARR);
    put_u32(kvs, (uint32_t)ms::KvType::I32);
    put_u64(kvs, vs.size());
    for (int32_t x : vs) put_i32(kvs, x);
  }
  void add_arr_bool(const std::string& k, const std::vector<uint8_t>& vs) {
    nkv++;
    put_kv_hdr(kvs, k, ms::KvType::ARR);
    put_u32(kvs, (uint32_t)ms::KvType::BOOL);
    put_u64(kvs, vs.size());
    for (uint8_t x : vs) put_u8(kvs, x);
  }
  void add_arr_f32(const std::string& k, const std::vector<float>& vs) {
    nkv++;
    put_kv_hdr(kvs, k, ms::KvType::ARR);
    put_u32(kvs, (uint32_t)ms::KvType::F32);
    put_u64(kvs, vs.size());
    for (float x : vs) put_f32(kvs, x);
  }
  void add_arr_f64(const std::string& k, const std::vector<double>& vs) {
    nkv++;
    put_kv_hdr(kvs, k, ms::KvType::ARR);
    put_u32(kvs, (uint32_t)ms::KvType::F64);
    put_u64(kvs, vs.size());
    for (double x : vs) put_f64(kvs, x);
  }
  void add_arr_str(const std::string& k, const std::vector<std::string>& vs) {
    nkv++;
    put_kv_hdr(kvs, k, ms::KvType::ARR);
    put_u32(kvs, (uint32_t)ms::KvType::STR);
    put_u64(kvs, vs.size());
    for (const auto& s : vs) put_str(kvs, s);
  }
  void add_nested_i32(const std::string& k, const std::vector<std::vector<int32_t>>& rows) {
    nkv++;
    put_kv_hdr(kvs, k, ms::KvType::ARR);
    put_u32(kvs, (uint32_t)ms::KvType::ARR);
    put_u64(kvs, rows.size());
    for (const auto& r : rows) {
      put_u32(kvs, (uint32_t)ms::KvType::I32);
      put_u64(kvs, r.size());
      for (int32_t x : r) put_i32(kvs, x);
    }
  }
  void add_tensor(const std::string& name, std::vector<uint64_t> ne, ms::GType gt, std::vector<uint8_t> data) {
    tensors.push_back(SynthTensorDef{name, std::move(ne), (uint32_t)gt, std::move(data)});
  }

  std::vector<uint8_t> build(bool truncate_payload = false) const {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    put_u32(out, version);
    put_u64(out, tensors.size());
    put_u64(out, nkv);
    out.insert(out.end(), kvs.begin(), kvs.end());

    const uint64_t a = align ? (uint64_t)align : 32ull;
    uint64_t rel = 0;
    std::vector<uint64_t> offs(tensors.size());
    for (size_t i = 0; i < tensors.size(); i++) {
      rel = (rel + a - 1) / a * a;
      offs[i] = rel;
      put_str(out, tensors[i].name);
      put_u32(out, (uint32_t)tensors[i].ne.size());
      for (uint64_t d : tensors[i].ne) put_u64(out, d);
      put_u32(out, tensors[i].gtype);
      put_u64(out, offs[i]);
      rel += tensors[i].data.size();
    }
    const size_t data_base = (size_t)(((uint64_t)out.size() + a - 1) / a * a);
    out.resize(data_base, 0);
    if (!truncate_payload && rel > 0) {
      out.resize(data_base + (size_t)rel, 0);
      for (size_t i = 0; i < tensors.size(); i++) {
        if (!tensors[i].data.empty())
          memcpy(out.data() + data_base + (size_t)offs[i], tensors[i].data.data(), tensors[i].data.size());
      }
    }
    return out;
  }
};

template <class Fn>
void expect_abort(const char* label, Fn&& fn) {
  fflush(stdout);
  fflush(stderr);
  pid_t pid = fork();
  CHECK(pid >= 0, "fork failed for %s", label);
  if (pid < 0) return;
  if (pid == 0) {
    int devnull = open("/dev/null", O_WRONLY);
    if (devnull >= 0) { dup2(devnull, STDERR_FILENO); close(devnull); }
    fn();
    _exit(0);
  }
  int status = 0;
  pid_t w = waitpid(pid, &status, 0);
  CHECK(w == pid, "waitpid failed for %s", label);
  CHECK(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT,
        "death test '%s': expected SIGABRT, got status=0x%x (sig=%d)",
        label, status, WIFSIGNALED(status) ? WTERMSIG(status) : 0);
}

void test_gtypes_and_splits() {
  struct ExpectedType { ms::GType t; const char* name; uint32_t blck; uint32_t bytes; };
  const ExpectedType kAll[] = {
      {ms::GType::F32, "F32", 1, 4},         {ms::GType::F16, "F16", 1, 2},
      {ms::GType::Q4_0, "Q4_0", 32, 18},     {ms::GType::Q4_1, "Q4_1", 32, 20},
      {ms::GType::Q5_0, "Q5_0", 32, 22},     {ms::GType::Q5_1, "Q5_1", 32, 24},
      {ms::GType::Q8_0, "Q8_0", 32, 34},     {ms::GType::Q8_1, "Q8_1", 32, 36},
      {ms::GType::Q2_K, "Q2_K", 256, 84},    {ms::GType::Q3_K, "Q3_K", 256, 110},
      {ms::GType::Q4_K, "Q4_K", 256, 144},   {ms::GType::Q5_K, "Q5_K", 256, 176},
      {ms::GType::Q6_K, "Q6_K", 256, 210},   {ms::GType::Q8_K, "Q8_K", 256, 292},
      {ms::GType::IQ2_XXS, "IQ2_XXS", 256, 66}, {ms::GType::IQ2_XS, "IQ2_XS", 256, 74},
      {ms::GType::IQ3_XXS, "IQ3_XXS", 256, 98}, {ms::GType::IQ1_S, "IQ1_S", 256, 50},
      {ms::GType::IQ4_NL, "IQ4_NL", 32, 18}, {ms::GType::IQ3_S, "IQ3_S", 256, 110},
      {ms::GType::IQ2_S, "IQ2_S", 256, 82},  {ms::GType::IQ4_XS, "IQ4_XS", 256, 136},
      {ms::GType::I8, "I8", 1, 1},           {ms::GType::I16, "I16", 1, 2},
      {ms::GType::I32, "I32", 1, 4},         {ms::GType::I64, "I64", 1, 8},
      {ms::GType::F64, "F64", 1, 8},         {ms::GType::IQ1_M, "IQ1_M", 256, 56},
      {ms::GType::BF16, "BF16", 1, 2},       {ms::GType::TQ1_0, "TQ1_0", 256, 54},
      {ms::GType::TQ2_0, "TQ2_0", 256, 66},  {ms::GType::MXFP4, "MXFP4", 32, 17},
      {ms::GType::Q1_0, "Q1_0", 128, 18},    {ms::GType::F8_E4M3, "F8_E4M3", 1, 1},
  };
  CHECK(sizeof(kAll) / sizeof(kAll[0]) == 34, "expected 34 GType entries");
  for (const auto& e : kAll) {
    const ms::TypeInfo* info = ms::type_info(e.t);
    CHECK(info != nullptr, "type_info(%s) null", e.name);
    if (!info) continue;
    CHECK(std::string(info->name) == e.name, "type_info name %s", e.name);
    CHECK(std::string(ms::type_name(e.t)) == e.name, "type_name %s", e.name);
    CHECK(info->blck == e.blck && info->bytes == e.bytes, "type_info dims %s", e.name);
    CHECK(ms::type_bytes(e.t, e.blck) == e.bytes, "type_bytes 1 blk %s", e.name);
    CHECK(ms::type_bytes(e.t, (uint64_t)e.blck * 3) == (uint64_t)e.bytes * 3, "type_bytes 3 blk %s", e.name);
  }
  CHECK(ms::type_bytes(ms::GType::IQ4_NL, 256) == 144, "IQ4_NL size");
  CHECK(ms::type_bytes(ms::GType::Q6_K, 5120) == 4200, "Q6_K size");
  for (uint32_t bad : {4u, 5u, 42u, 999u}) {
    ms::GType gt = static_cast<ms::GType>(bad);
    CHECK(ms::type_info(gt) == nullptr, "unknown GType %u info", bad);
    CHECK(std::string(ms::type_name(gt)) == "?", "unknown GType %u name", bad);
    CHECK(ms::type_bytes(gt, 256) == 0, "unknown GType %u bytes", bad);
  }

  // expand_splits edge cases
  auto sp5 = ms::Gguf::expand_splits("/a/b-00002-of-00005.gguf");
  CHECK(sp5.size() == 5, "expand 5");
  if (sp5.size() == 5) {
    CHECK(sp5[0] == "/a/b-00001-of-00005.gguf", "split 1");
    CHECK(sp5[4] == "/a/b-00005-of-00005.gguf", "split 5");
  }
  CHECK(ms::Gguf::expand_splits("/a/b.gguf").size() == 1, "expand single");
  CHECK(ms::Gguf::expand_splits("/a/b-0001-of-0005.gguf").size() == 1, "expand 4-digit non-match");
  CHECK(ms::Gguf::expand_splits("/a/b-00001-of-00002.bin").size() == 1, "expand non-gguf suffix");
  CHECK(ms::Gguf::expand_splits("/a/b-00000-of-00000.gguf").empty(), "expand zero total");
}

void test_synthetic_single_and_kv(TempFiles& tmp) {
  GgufBuilder b;
  b.version = 3;
  b.align = 64;
  b.add_u32("general.alignment", 64);
  b.add_u8("kv.u8", 200);
  b.add_i8("kv.i8", -42);
  b.add_u16("kv.u16", 60000);
  b.add_i16("kv.i16", -12345);
  b.add_u32("kv.u32", 3000000000u);
  b.add_i32("kv.i32", -1000000);
  b.add_u64("kv.u64", 9000000000000ull);
  b.add_i64("kv.i64", -9000000000000ll);
  b.add_bool("kv.bool_t", true);
  b.add_bool("kv.bool_f", false);
  b.add_f32("kv.f32", 3.25f);
  b.add_f64("kv.f64", -12.75);
  b.add_str("kv.str", "hello-gguf");
  b.add_arr_i32("kv.arr_i32", {-1, 0, 42});
  b.add_arr_bool("kv.arr_bool", {0, 1, 2});
  b.add_arr_f32("kv.arr_f32", {1.5f, -2.5f});
  b.add_arr_f64("kv.arr_f64", {10.25, 20.75});
  b.add_arr_str("kv.arr_str", {"alpha", "beta"});
  b.add_nested_i32("kv.arr_nested", {{1, 2}, {3, 4, 5}});

  std::vector<uint8_t> t0_data(4 * 4);
  for (int i = 0; i < 4; i++) { float v = (float)(i + 1) * 0.5f; memcpy(t0_data.data() + i * 4, &v, 4); }
  std::vector<uint8_t> t1_data(18, 0x5A);  // 1 block of Q1_0 (128 elems = 18 bytes)
  b.add_tensor("w.f32", {4, 1}, ms::GType::F32, t0_data);
  b.add_tensor("w.q1_0", {128}, ms::GType::Q1_0, t1_data);

  std::string path = tmp.make_temp(b.build());
  CHECK(ms::Gguf::exists(path), "exists true");
  CHECK(!ms::Gguf::exists(path + ".missing"), "exists false");

  ms::Gguf g(path);
  CHECK(g.version() == 3, "version 3");
  CHECK(g.n_splits() == 1, "1 split");
  CHECK(g.alignment() == 64, "align 64");
  CHECK(g.data_offset(0) % 64 == 0, "data_offset aligned 64");
  CHECK(g.path(0) == path, "path(0)");
  CHECK(g.basename(0).find("macseek_test_gguf_") == 0, "basename");
  CHECK(g.file_size(0) >= g.data_offset(0) + 64 + 18, "file_size");

  // Scalar values, KvValue::size(), is_int(), is_float()
  CHECK(g.kv("kv.u8") && g.kv("kv.u8")->u == 200 && g.kv("kv.u8")->i == 200 && g.kv("kv.u8")->size() == 0 &&
        g.kv("kv.u8")->is_int() && !g.kv("kv.u8")->is_float(), "u8");
  CHECK(g.kv("kv.i8") && g.kv("kv.i8")->i == -42 && g.kv("kv.i8")->is_int(), "i8");
  CHECK(g.kv("kv.u16") && g.kv("kv.u16")->u == 60000 && g.kv("kv.u16")->is_int(), "u16");
  CHECK(g.kv("kv.i16") && g.kv("kv.i16")->i == -12345 && g.kv("kv.i16")->is_int(), "i16");
  CHECK(g.kv("kv.u32") && g.kv("kv.u32")->u == 3000000000u && g.kv("kv.u32")->is_int(), "u32");
  CHECK(g.kv("kv.i32") && g.kv("kv.i32")->i == -1000000 && g.kv("kv.i32")->is_int(), "i32");
  CHECK(g.kv("kv.u64") && g.kv("kv.u64")->u == 9000000000000ull && g.kv("kv.u64")->is_int(), "u64");
  CHECK(g.kv("kv.i64") && g.kv("kv.i64")->i == -9000000000000ll && g.kv("kv.i64")->is_int(), "i64");
  CHECK(g.kv("kv.bool_t") && g.kv("kv.bool_t")->u == 1 && g.kv("kv.bool_t")->is_int(), "bool_t");
  CHECK(g.kv("kv.bool_f") && g.kv("kv.bool_f")->u == 0 && g.kv("kv.bool_f")->is_int(), "bool_f");
  CHECK(g.kv("kv.f32") && g.kv("kv.f32")->f == 3.25 && !g.kv("kv.f32")->is_int() && g.kv("kv.f32")->is_float() &&
        g.kv("kv.f32")->size() == 0, "f32");
  CHECK(g.kv("kv.f64") && g.kv("kv.f64")->f == -12.75 && g.kv("kv.f64")->is_float(), "f64");
  CHECK(g.kv("kv.str") && g.kv("kv.str")->s == "hello-gguf" && !g.kv("kv.str")->is_int() && !g.kv("kv.str")->is_float() &&
        g.kv("kv.str")->size() == 0, "str");

  // Array values + nested array
  CHECK(g.kv("kv.arr_i32") && g.kv("kv.arr_i32")->size() == 3 && g.kv("kv.arr_i32")->is_int() && !g.kv("kv.arr_i32")->is_float(), "arr_i32");
  CHECK(g.kv("kv.arr_bool") && g.kv("kv.arr_bool")->size() == 3 && g.kv("kv.arr_bool")->ai == std::vector<int64_t>({0, 1, 1}), "arr_bool");
  CHECK(g.kv("kv.arr_f32") && g.kv("kv.arr_f32")->size() == 2 && g.kv("kv.arr_f32")->is_float() && !g.kv("kv.arr_f32")->is_int(), "arr_f32");
  CHECK(g.kv("kv.arr_f64") && g.kv("kv.arr_f64")->size() == 2 && g.kv("kv.arr_f64")->is_float(), "arr_f64");
  CHECK(g.kv("kv.arr_str") && g.kv("kv.arr_str")->size() == 2 && !g.kv("kv.arr_str")->is_int() && !g.kv("kv.arr_str")->is_float(), "arr_str");
  const ms::KvValue* nested = g.kv("kv.arr_nested");
  CHECK(nested && nested->type == ms::KvType::ARR && nested->arr_type == ms::KvType::ARR && nested->size() == 2 &&
        !nested->is_int() && !nested->is_float(), "arr_nested");
  if (nested && nested->aa.size() == 2) {
    CHECK(nested->aa[0].ai == std::vector<int64_t>({1, 2}), "nested[0]");
    CHECK(nested->aa[1].ai == std::vector<int64_t>({3, 4, 5}), "nested[1]");
  }

  // Cross-type getters & defaults
  CHECK(g.kv("missing") == nullptr, "kv missing");
  CHECK(g.get_i64("kv.i32") == -1000000, "get_i64 int");
  CHECK(g.get_i64("kv.f32") == 3, "get_i64 from f32");
  CHECK(g.get_i64("kv.f64") == -12, "get_i64 from f64");
  CHECK(g.get_i64("missing", 77) == 77, "get_i64 default");
  CHECK(g.get_f64("kv.f64") == -12.75, "get_f64 float");
  CHECK(g.get_f64("kv.i8") == -42.0, "get_f64 from int");
  CHECK(g.get_f64("kv.u64") == (double)9000000000000ull, "get_f64 from u64");
  CHECK(g.get_f64("missing", 2.5) == 2.5, "get_f64 default");
  CHECK(g.get_str("kv.str") == "hello-gguf", "get_str");
  CHECK(g.get_str("kv.i32", "dflt") == "dflt", "get_str non-str fallback");
  CHECK(g.get_str("missing", "dflt") == "dflt", "get_str missing");
  CHECK(g.get_arr_i64("kv.arr_i32") == std::vector<int64_t>({-1, 0, 42}), "get_arr_i64 int");
  CHECK(g.get_arr_i64("kv.arr_f64") == std::vector<int64_t>({10, 20}), "get_arr_i64 from float arr");
  CHECK(g.get_arr_i64("kv.i32").empty() && g.get_arr_i64("missing").empty(), "get_arr_i64 fallback");
  CHECK(g.get_arr_f32("kv.arr_f32") == std::vector<float>({1.5f, -2.5f}), "get_arr_f32 float");
  CHECK(g.get_arr_f32("kv.arr_i32") == std::vector<float>({-1.0f, 0.0f, 42.0f}), "get_arr_f32 from int arr");
  CHECK(g.get_arr_f32("kv.str").empty() && g.get_arr_f32("missing").empty(), "get_arr_f32 fallback");
  CHECK(g.get_arr_str("kv.arr_str") == std::vector<std::string>({"alpha", "beta"}), "get_arr_str");
  CHECK(g.get_arr_str("kv.arr_i32").empty() && g.get_arr_str("missing").empty(), "get_arr_str fallback");

  // Tensor lookup + payload read via fd() and fd_nocache() + pread_full EOF/bad-fd
  CHECK(g.find("w.f32") != nullptr && g.find("nope") == nullptr, "find");
  const ms::TensorInfo& tf = g.at("w.f32");
  CHECK(tf.nelements() == 4 && tf.nbytes == 16 && tf.row_bytes() == 16 && tf.offset == g.data_offset(0), "w.f32 info");
  const ms::TensorInfo& tq = g.at("w.q1_0");
  CHECK(tq.nelements() == 128 && tq.nbytes == 18 && tq.row_bytes() == 18 && tq.offset == g.data_offset(0) + 64, "w.q1_0 aligned");

  std::vector<uint8_t> got(16);
  CHECK(ms::pread_full(g.fd(0), got.data(), got.size(), tf.offset) == 16 && got == t0_data, "pread_full fd");
  std::vector<uint8_t> got_q(18);
  CHECK(ms::pread_full(g.fd_nocache(0), got_q.data(), got_q.size(), tq.offset) == 18 && got_q == t1_data, "pread_full fd_nocache");
  // EOF partial read: request 64 bytes starting 8 bytes before EOF
  std::vector<uint8_t> tail(64);
  CHECK(ms::pread_full(g.fd(0), tail.data(), tail.size(), g.file_size(0) - 8) == 8, "pread_full EOF short read");
  CHECK(ms::pread_full(g.fd(0), tail.data(), tail.size(), g.file_size(0)) == 0, "pread_full at EOF");
  CHECK(ms::pread_full(-1, tail.data(), 4, 0) == -1, "pread_full bad fd");

  // Custom alignment 4096 + GGUF version 2
  GgufBuilder b4k;
  b4k.version = 2;
  b4k.align = 4096;
  b4k.add_u32("general.alignment", 4096);
  b4k.add_tensor("t4k", {4}, ms::GType::F32, t0_data);
  std::string p4k = tmp.make_temp(b4k.build());
  ms::Gguf g4k(p4k);
  CHECK(g4k.version() == 2 && g4k.alignment() == 4096 && g4k.data_offset(0) == 4096, "align 4096 + v2");
  CHECK(g4k.at("t4k").offset == 4096, "t4k offset");
}

void test_synthetic_multisplit_and_4mib(TempFiles& tmp) {
  // Multi-split with auto-expansion and first-wins KV merge
  char tmpl[] = "/tmp/macseek_test_gguf_ms_XXXXXX";
  int fd = mkstemp(tmpl);
  CHECK(fd >= 0, "mkstemp multisplit");
  if (fd >= 0) close(fd);
  unlink(tmpl);
  std::string base(tmpl);
  std::string p1 = base + "-00001-of-00002.gguf";
  std::string p2 = base + "-00002-of-00002.gguf";

  GgufBuilder s1, s2;
  s1.add_str("shared.key", "from_split_0");
  s1.add_i32("only.split0", 11);
  s1.add_tensor("a.weight", {4}, ms::GType::F32, std::vector<uint8_t>(16, 0x11));

  s2.add_str("shared.key", "from_split_1");
  s2.add_i32("only.split1", 22);
  s2.add_tensor("b.weight", {4}, ms::GType::F32, std::vector<uint8_t>(16, 0x22));

  tmp.write_file(p1, s1.build());
  tmp.write_file(p2, s2.build());

  // Open via split 2 path -> expand_splits loads split 1 then split 2
  ms::Gguf gm(p2);
  CHECK(gm.n_splits() == 2, "multisplit count");
  CHECK(gm.get_str("shared.key") == "from_split_0", "first-wins KV merge");
  CHECK(gm.get_i64("only.split0") == 11 && gm.get_i64("only.split1") == 22, "merged unique KVs");
  CHECK(gm.keys() == std::vector<std::string>({"shared.key", "only.split0", "only.split1"}), "kv insertion order");
  CHECK(gm.at("a.weight").split == 0 && gm.at("b.weight").split == 1, "tensor splits");
  std::vector<uint8_t> buf(16);
  CHECK(ms::pread_full(gm.fd(1), buf.data(), 16, gm.at("b.weight").offset) == 16 && buf[0] == 0x22, "split 1 payload");

  // Explicit multi-path constructor in reverse order -> split 1 becomes index 0 and wins
  ms::Gguf grev(std::vector<std::string>{p2, p1});
  CHECK(grev.n_splits() == 2 && grev.get_str("shared.key") == "from_split_1", "explicit multi-path first-wins");
  CHECK(grev.at("b.weight").split == 0 && grev.at("a.weight").split == 1, "explicit multi-path splits");

  // Reader crossing the 4 MiB (4 << 20) buffer boundary
  GgufBuilder big;
  const size_t kBigLen = (4u << 20) + 12345;
  std::string blob(kBigLen, 'x');
  blob[0] = 'A';
  blob[(4u << 20) - 1] = 'B';
  blob[(4u << 20)] = 'C';
  blob[kBigLen - 1] = 'Z';
  big.add_str("pre.key", "before");
  big.add_str("big.blob", blob);
  big.add_i64("post.key", 987654321ll);
  std::vector<uint8_t> tdata(16, 0x7E);
  big.add_tensor("post.tensor", {4}, ms::GType::F32, tdata);

  std::string pbig = tmp.make_temp(big.build());
  ms::Gguf gbig(pbig);
  CHECK(gbig.get_str("pre.key") == "before", "4MiB pre key");
  const std::string got_blob = gbig.get_str("big.blob");
  CHECK(got_blob.size() == kBigLen && got_blob[0] == 'A' && got_blob[(4u << 20) - 1] == 'B' &&
        got_blob[(4u << 20)] == 'C' && got_blob[kBigLen - 1] == 'Z', "4MiB blob boundary");
  CHECK(gbig.get_i64("post.key") == 987654321ll, "4MiB post key");
  const ms::TensorInfo& pt = gbig.at("post.tensor");
  std::vector<uint8_t> pbuf(16);
  CHECK(ms::pread_full(gbig.fd(0), pbuf.data(), 16, pt.offset) == 16 && pbuf == tdata, "4MiB post tensor");
}

void test_synthetic_death_paths(TempFiles& tmp) {
  // 1. bad magic
  {
    std::vector<uint8_t> raw = {'B', 'A', 'D', '!', 3, 0, 0, 0};
    std::string p = tmp.make_temp(raw);
    expect_abort("bad magic", [&] { ms::Gguf g(p); });
  }
  // 2. version < 2
  {
    GgufBuilder b;
    b.version = 1;
    std::string p = tmp.make_temp(b.build());
    expect_abort("version < 2", [&] { ms::Gguf g(p); });
  }
  // 3. general.alignment == 0 (must fail via Reader::fail() -> SIGABRT, not SIGFPE)
  {
    GgufBuilder b;
    b.add_u32("general.alignment", 0);
    std::string p = tmp.make_temp(b.build());
    expect_abort("general.alignment == 0", [&] { ms::Gguf g(p); });
  }
  // 4. bad n_dims (0 and 5)
  {
    GgufBuilder b0;
    b0.tensors.push_back(SynthTensorDef{"t0", {}, (uint32_t)ms::GType::F32, {}});
    std::string p0 = tmp.make_temp(b0.build());
    expect_abort("n_dims == 0", [&] { ms::Gguf g(p0); });

    GgufBuilder b5;
    b5.tensors.push_back(SynthTensorDef{"t5", {1, 1, 1, 1, 1}, (uint32_t)ms::GType::F32, std::vector<uint8_t>(4)});
    std::string p5 = tmp.make_temp(b5.build());
    expect_abort("n_dims == 5", [&] { ms::Gguf g(p5); });
  }
  // 5. unknown GType
  {
    GgufBuilder b;
    b.tensors.push_back(SynthTensorDef{"tunk", {4}, 999u, std::vector<uint8_t>(16)});
    std::string p = tmp.make_temp(b.build());
    expect_abort("unknown GType", [&] { ms::Gguf g(p); });
  }
  // 6. tensor data past EOF
  {
    GgufBuilder b;
    b.add_tensor("teof", {4}, ms::GType::F32, std::vector<uint8_t>(16));
    std::string p = tmp.make_temp(b.build(/*truncate_payload=*/true));
    expect_abort("tensor data past EOF", [&] { ms::Gguf g(p); });
  }
  // 7. missing at()
  {
    GgufBuilder b;
    std::string p = tmp.make_temp(b.build());
    ms::Gguf g(p);
    expect_abort("missing at()", [&] { (void)g.at("does.not.exist"); });
  }
}

}  // namespace

int main() {
  {
    TempFiles tmp;
    test_gtypes_and_splits();
    test_synthetic_single_and_kv(tmp);
    test_synthetic_multisplit_and_4mib(tmp);
    test_synthetic_death_paths(tmp);
  }

  std::string path = ms::Gguf::default_model_path();
  if (!ms::Gguf::exists(path)) {
    printf("test_gguf: synthetic suite %s; optional real-model check skipped (%s not found)\n",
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
