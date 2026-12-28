#include "ref/arch_testutil.hpp"
#include "core/model_path.hpp"
#include "gguf/gguf.hpp"
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace arch_test {

bool close(const char* what, const float* got, const float* ref, size_t n, float atol, float rtol) {
  double worst = 0;
  size_t wi = 0;
  for (size_t i = 0; i < n; i++) {
    double err = std::fabs((double)got[i] - ref[i]);
    double lim = atol + rtol * std::fabs((double)ref[i]);
    double r = err / lim;
    if (!(r <= worst)) { worst = r; wi = i; }
    if (std::isnan(got[i]) != std::isnan(ref[i])) { worst = INFINITY; wi = i; break; }
  }
  bool ok = worst <= 1.0;
  printf("  %-44s %s  worst %.3g of tol at [%zu] got %.8g ref %.8g\n", what, ok ? "ok  " : "FAIL", worst, wi,
         n ? got[wi] : 0.f, n ? ref[wi] : 0.f);
  return ok;
}

static std::string src_root() {
  std::string f = __FILE__;  // .../tests/ref/arch_testutil.cpp
  for (int i = 0; i < 3; i++) f = f.substr(0, f.find_last_of('/'));
  return f;
}

std::string model_dir() {
  std::string d = ms::default_model_dir();
  struct stat st;
  std::string probe = d + "/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00001-of-00005.gguf";
  if (stat(probe.c_str(), &st) != 0) return "";
  return d;
}

bool find_tensor(const std::string& name, TensorInfo& out) {
  std::ifstream f(src_root() + "/docs/tensors.txt");
  std::string line;
  while (std::getline(f, line)) {
    if (line.compare(0, name.size() + 1, name + "\t") != 0) continue;
    std::stringstream ss(line);
    std::string dims;
    std::getline(ss, out.name, '\t');
    std::getline(ss, out.type, '\t');
    std::getline(ss, dims, '\t');
    std::string nb, off;
    std::getline(ss, nb, '\t');
    std::getline(ss, out.file, '\t');
    std::getline(ss, off, '\t');
    out.nbytes = std::stoull(nb);
    out.offset = std::stoull(off);
    out.dims.clear();
    for (char& c : dims) if (c == '[' || c == ']' || c == ',') c = ' ';
    std::stringstream ds(dims);
    uint64_t v;
    while (ds >> v) out.dims.push_back(v);
    return true;
  }
  return false;
}

bool read_tensor_bytes(const TensorInfo& t, uint64_t off, uint64_t nbytes, void* dst) {
  if (nbytes > 100ull << 20) { fprintf(stderr, "refusing read of %llu bytes\n", (unsigned long long)nbytes); return false; }
  std::string d = model_dir();
  if (d.empty()) return false;
  int fd = open((d + "/" + t.file).c_str(), O_RDONLY);
  if (fd < 0) return false;
  ssize_t r = pread(fd, dst, nbytes, (off_t)(t.offset + off));
  ::close(fd);
  return r == (ssize_t)nbytes;
}

bool read_tensor_f32(const std::string& name, std::vector<float>& out) {
  TensorInfo t;
  if (!find_tensor(name, t) || t.type != "F32") return false;
  out.resize(t.nbytes / 4);
  return read_tensor_bytes(t, 0, t.nbytes, out.data());
}

bool read_meta_int_arrays(const std::vector<std::string>& keys, std::map<std::string, std::vector<int64_t>>& out) {
  std::string d = model_dir();
  if (d.empty()) return false;
  std::unordered_set<std::string> want(keys.begin(), keys.end());
  std::unordered_map<std::string, ms::KvValue> kv;
  if (!ms::read_gguf_metadata(d + "/" + ms::kModelSplit1, &want, kv)) return false;
  for (const auto& k : keys) {
    auto it = kv.find(k);
    if (it == kv.end() || !it->second.is_int()) return false;
    if (it->second.type == ms::KvType::ARR) {
      out[k] = std::move(it->second.ai);
    } else {
      out[k] = {it->second.i};
    }
  }
  return true;
}

}  // namespace arch_test
