#include "ref/synth_fixtures.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <thread>

#include "model/state_io.hpp"

namespace ms::synth {

// ------------------------------------------------------------------------------------------------
// ScopedTempFile
// ------------------------------------------------------------------------------------------------
ScopedTempFile::~ScopedTempFile() {
  if (!path_.empty()) ::unlink(path_.c_str());
}

ScopedTempFile& ScopedTempFile::operator=(ScopedTempFile&& o) noexcept {
  if (this != &o) {
    if (!path_.empty()) ::unlink(path_.c_str());
    path_ = std::move(o.path_);
    o.path_.clear();
  }
  return *this;
}

ScopedTempFile ScopedTempFile::create_with_bytes(const std::string& prefix, const std::vector<uint8_t>& bytes) {
  return create_with_bytes(prefix, bytes.data(), bytes.size());
}

ScopedTempFile ScopedTempFile::create_with_bytes(const std::string& prefix, const void* data, size_t len) {
  std::string tmpl = "/tmp/" + prefix + "_XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  int fd = ::mkstemp(buf.data());
  if (fd < 0) return {};
  std::string path(buf.data());
  const uint8_t* p = static_cast<const uint8_t*>(data);
  size_t rem = len;
  while (rem > 0) {
    ssize_t w = ::write(fd, p, rem);
    if (w < 0) {
      if (errno == EINTR) continue;
      ::close(fd);
      ::unlink(path.c_str());
      return {};
    }
    p += (size_t)w;
    rem -= (size_t)w;
  }
  ::close(fd);
  return ScopedTempFile(std::move(path));
}

// ------------------------------------------------------------------------------------------------
// 1. Synthetic tokenizer builder
// ------------------------------------------------------------------------------------------------
tok::VocabData make_synth_vocab_data(bool include_image_token) {
  tok::VocabData vd;
  vd.model = "gpt2";
  vd.pre = "deepseek-v3";
  vd.bos = 0;
  vd.eos = 1;
  const size_t n_vocab = include_image_token ? (size_t)kSynthImageTokenId + 1 : 264;
  vd.tokens.assign(n_vocab, "");
  vd.types.assign(n_vocab, tok::kTokUnused);
  auto set_tok = [&](int32_t id, const std::string& text, tok::TokenType ty) {
    vd.tokens[(size_t)id] = text;
    vd.types[(size_t)id] = ty;
  };
  set_tok(0, "<｜begin▁of▁sentence｜>", tok::kTokControl);
  set_tok(1, "<｜end▁of▁sentence｜>", tok::kTokControl);
  int extra = 0;
  for (int b = 0; b < 256; b++) {
    bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    uint32_t cp = direct ? (uint32_t)b : (uint32_t)(256 + extra++);
    std::string s;
    if (cp < 0x80) s += (char)cp;
    else { s += (char)(0xC0 | (cp >> 6)); s += (char)(0x80 | (cp & 63)); }
    set_tok(2 + b, s, tok::kTokNormal);
  }
  set_tok(258, "<｜System｜>", tok::kTokControl);
  set_tok(259, "<｜User｜>", tok::kTokControl);
  set_tok(260, "<｜Assistant｜>", tok::kTokControl);
  set_tok(261, "<think>", tok::kTokUserDefined);
  set_tok(262, "</think>", tok::kTokUserDefined);
  set_tok(263, "｜DSML｜", tok::kTokUserDefined);
  if (include_image_token) {
    set_tok(kSynthImageTokenId, "<｜deepseek_image｜>", tok::kTokUserDefined);
  }
  return vd;
}

std::unique_ptr<tok::Tokenizer> make_synth_tokenizer(bool include_image_token, std::string* err) {
  auto tk = std::make_unique<tok::Tokenizer>();
  if (!tk->init(make_synth_vocab_data(include_image_token), err)) return nullptr;
  return tk;
}

// ------------------------------------------------------------------------------------------------
// 2. Synthetic GGUF v3 binary builder
// ------------------------------------------------------------------------------------------------
namespace {

void put_u8(std::vector<uint8_t>& b, uint8_t v) { b.push_back(v); }
void put_u32(std::vector<uint8_t>& b, uint32_t v) {
  const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
  b.insert(b.end(), p, p + 4);
}
void put_i32(std::vector<uint8_t>& b, int32_t v) {
  const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
  b.insert(b.end(), p, p + 4);
}
void put_u64(std::vector<uint8_t>& b, uint64_t v) {
  const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
  b.insert(b.end(), p, p + 8);
}
void put_f32(std::vector<uint8_t>& b, float v) {
  const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
  b.insert(b.end(), p, p + 4);
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
  put_u64(b, (uint64_t)s.size());
  b.insert(b.end(), s.begin(), s.end());
}

}  // namespace

void SynthGgufBuilder::add_kv_u32(const std::string& key, uint32_t v) {
  std::vector<uint8_t> p;
  put_u32(p, v);
  kvs_.push_back({key, 4u, std::move(p)});
}
void SynthGgufBuilder::add_kv_i32(const std::string& key, int32_t v) {
  std::vector<uint8_t> p;
  put_i32(p, v);
  kvs_.push_back({key, 5u, std::move(p)});
}
void SynthGgufBuilder::add_kv_u64(const std::string& key, uint64_t v) {
  std::vector<uint8_t> p;
  put_u64(p, v);
  kvs_.push_back({key, 10u, std::move(p)});
}
void SynthGgufBuilder::add_kv_f32(const std::string& key, float v) {
  std::vector<uint8_t> p;
  put_f32(p, v);
  kvs_.push_back({key, 6u, std::move(p)});
}
void SynthGgufBuilder::add_kv_bool(const std::string& key, bool v) {
  std::vector<uint8_t> p;
  put_u8(p, v ? 1u : 0u);
  kvs_.push_back({key, 7u, std::move(p)});
}
void SynthGgufBuilder::add_kv_str(const std::string& key, const std::string& v) {
  std::vector<uint8_t> p;
  put_str(p, v);
  kvs_.push_back({key, 8u, std::move(p)});
}
void SynthGgufBuilder::add_kv_arr_str(const std::string& key, const std::vector<std::string>& vals) {
  std::vector<uint8_t> p;
  put_u32(p, 8u);
  put_u64(p, (uint64_t)vals.size());
  for (const auto& s : vals) put_str(p, s);
  kvs_.push_back({key, 9u, std::move(p)});
}
void SynthGgufBuilder::add_kv_arr_i32(const std::string& key, const std::vector<int32_t>& vals) {
  std::vector<uint8_t> p;
  put_u32(p, 5u);
  put_u64(p, (uint64_t)vals.size());
  for (int32_t v : vals) put_i32(p, v);
  kvs_.push_back({key, 9u, std::move(p)});
}
void SynthGgufBuilder::add_kv_raw(const std::string& key, uint32_t type, std::vector<uint8_t> payload) {
  kvs_.push_back({key, type, std::move(payload)});
}

void SynthGgufBuilder::add_synth_vocab_metadata(const tok::VocabData& vd) {
  add_kv_str("tokenizer.ggml.model", vd.model);
  add_kv_str("tokenizer.ggml.pre", vd.pre);
  add_kv_arr_str("tokenizer.ggml.tokens", vd.tokens);
  add_kv_arr_i32("tokenizer.ggml.token_type", vd.types);
  add_kv_arr_str("tokenizer.ggml.merges", vd.merges);
  if (vd.bos >= 0) add_kv_u32("tokenizer.ggml.bos_token_id", (uint32_t)vd.bos);
  if (vd.eos >= 0) add_kv_u32("tokenizer.ggml.eos_token_id", (uint32_t)vd.eos);
  if (!vd.chat_template.empty()) add_kv_str("tokenizer.chat_template", vd.chat_template);
}

void SynthGgufBuilder::add_tensor(GgufTensorSpec t) { tensors_.push_back(std::move(t)); }

void SynthGgufBuilder::add_f32_tensor(const std::string& name, const std::vector<uint64_t>& ne, float fill_val) {
  size_t nel = 1;
  for (uint64_t d : ne) nel *= (size_t)d;
  GgufTensorSpec t;
  t.name = name;
  t.ne = ne;
  t.gtype = 0;  // F32
  t.data.resize(nel * sizeof(float));
  for (size_t i = 0; i < nel; i++) memcpy(t.data.data() + i * sizeof(float), &fill_val, sizeof(float));
  tensors_.push_back(std::move(t));
}

std::vector<uint8_t> SynthGgufBuilder::build(const GgufFaults& faults) const {
  std::vector<uint8_t> out;
  const char* magic = faults.bad_magic ? "BAD!" : "GGUF";
  out.insert(out.end(), magic, magic + 4);
  put_u32(out, faults.version);

  std::vector<GgufKvSpec> all_kvs = kvs_;
  if (faults.write_alignment_kv) {
    std::vector<uint8_t> p;
    put_u32(p, faults.alignment);
    all_kvs.push_back({"general.alignment", 4u, std::move(p)});
  }
  if (faults.append_bad_kv_type) {
    all_kvs.push_back({"fault.bad_type", 99u, {0, 0, 0, 0}});
  }
  if (faults.append_overflow_string_kv) {
    std::vector<uint8_t> p;
    put_u64(p, 0xFFFFFFFFFFFFFFF0ull);
    all_kvs.push_back({"fault.huge_str", 8u, std::move(p)});
  }
  if (faults.append_overflow_array_kv) {
    std::vector<uint8_t> p;
    put_u32(p, 5u);  // I32 (4 bytes)
    put_u64(p, (1ull << 62));  // 4 * (1<<62) overflows uint64 to 0!
    all_kvs.push_back({"tokenizer.ggml.token_type", 9u, std::move(p)});
  }
  if (faults.append_overflow_str_array_kv) {
    std::vector<uint8_t> p;
    put_u32(p, 8u);  // STR
    put_u64(p, 0x7FFFFFFFFFFFFFFFull);
    all_kvs.push_back({"tokenizer.ggml.tokens", 9u, std::move(p)});
  }

  const uint64_t n_tensors = faults.tensor_count_override.value_or((uint64_t)tensors_.size());
  const uint64_t n_kvs = faults.kv_count_override.value_or((uint64_t)all_kvs.size());
  put_u64(out, n_tensors);
  put_u64(out, n_kvs);

  for (const auto& kv : all_kvs) {
    put_str(out, kv.key);
    put_u32(out, kv.type);
    out.insert(out.end(), kv.payload.begin(), kv.payload.end());
  }

  const uint32_t align = faults.alignment ? faults.alignment : 32;
  uint64_t rel_off = 0;
  std::vector<uint64_t> offsets;
  offsets.reserve(tensors_.size());
  for (const auto& t : tensors_) {
    uint64_t off = t.offset_override.value_or(rel_off);
    offsets.push_back(off);
    put_str(out, t.name);
    put_u32(out, t.n_dims_override.value_or((uint32_t)t.ne.size()));
    for (uint64_t d : t.ne) put_u64(out, d);
    put_u32(out, t.gtype);
    put_u64(out, off);
    rel_off += ((t.data.size() + align - 1) / align) * align;
  }

  // Align data section start
  size_t pad = ((out.size() + align - 1) / align) * align - out.size();
  out.insert(out.end(), pad, 0);

  for (const auto& t : tensors_) {
    out.insert(out.end(), t.data.begin(), t.data.end());
    size_t tpad = ((t.data.size() + align - 1) / align) * align - t.data.size();
    out.insert(out.end(), tpad, 0);
  }

  if (faults.truncate_bytes.has_value() && *faults.truncate_bytes < out.size()) {
    out.resize(*faults.truncate_bytes);
  }
  return out;
}

ScopedTempFile SynthGgufBuilder::write_temp_file(const std::string& prefix, const GgufFaults& faults) const {
  return ScopedTempFile::create_with_bytes(prefix, build(faults));
}

// ------------------------------------------------------------------------------------------------
// 3. Raw TCP loopback HTTP client helper
// ------------------------------------------------------------------------------------------------
static void set_sock_timeout(int fd, int optname, int timeout_ms) {
  if (timeout_ms <= 0) return;
  timeval tv{};
  tv.tv_sec = timeout_ms / 1000;
  tv.tv_usec = (timeout_ms % 1000) * 1000;
  ::setsockopt(fd, SOL_SOCKET, optname, &tv, sizeof(tv));
}

static std::string lower_ascii(std::string s) {
  for (char& c : s) c = (char)std::tolower((unsigned char)c);
  return s;
}

static std::string trim_ascii(const std::string& s) {
  size_t a = s.find_first_not_of(" \t"), b = s.find_last_not_of(" \t\r");
  return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

int connect_loopback(int port, int timeout_ms) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  set_sock_timeout(fd, SO_RCVTIMEO, timeout_ms);
  set_sock_timeout(fd, SO_SNDTIMEO, timeout_ms);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons((uint16_t)port);
  inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

bool send_raw_all(int fd, const void* data, size_t len) {
  const char* p = static_cast<const char*>(data);
#ifdef MSG_NOSIGNAL
  constexpr int kSendFlags = MSG_NOSIGNAL;
#else
  constexpr int kSendFlags = 0;
#endif
  while (len > 0) {
    ssize_t k = ::send(fd, p, len, kSendFlags);
    if (k < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    p += (size_t)k;
    len -= (size_t)k;
  }
  return true;
}

bool send_raw_split(int fd, std::string_view data, size_t chunk_size, int delay_ms) {
  if (chunk_size == 0) chunk_size = 1;
  size_t off = 0;
  while (off < data.size()) {
    size_t take = std::min(chunk_size, data.size() - off);
    if (!send_raw_all(fd, data.data() + off, take)) return false;
    off += take;
    if (off < data.size() && delay_ms > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
    }
  }
  return true;
}

bool read_raw_http_response(int fd, RawHttpResp& out, int timeout_ms) {
  out = RawHttpResp{};
  set_sock_timeout(fd, SO_RCVTIMEO, timeout_ms);
  std::string buf;
  auto fill = [&]() -> bool {
    char tmp[8192];
    ssize_t k;
    do { k = ::recv(fd, tmp, sizeof(tmp), 0); } while (k < 0 && errno == EINTR);
    if (k < 0) {
      if (errno == EAGAIN || errno == EWOULDBLOCK) out.timed_out = true;
      return false;
    }
    if (k == 0) return false;
    buf.append(tmp, (size_t)k);
    return true;
  };
  size_t he = std::string::npos;
  while ((he = buf.find("\r\n\r\n")) == std::string::npos) {
    if (!fill()) return false;
  }
  out.raw_headers = buf.substr(0, he);
  if (out.raw_headers.size() >= 12) out.status = std::atoi(out.raw_headers.c_str() + 9);
  size_t pos = out.raw_headers.find("\r\n");
  if (pos != std::string::npos) pos += 2;
  while (pos < out.raw_headers.size()) {
    size_t e = out.raw_headers.find("\r\n", pos);
    if (e == std::string::npos) e = out.raw_headers.size();
    std::string line = out.raw_headers.substr(pos, e - pos);
    size_t c = line.find(':');
    if (c != std::string::npos) {
      out.headers[lower_ascii(trim_ascii(line.substr(0, c)))] = trim_ascii(line.substr(c + 1));
    }
    pos = e + 2;
  }
  buf.erase(0, he + 4);

  if (lower_ascii(out.header("transfer-encoding")).find("chunked") != std::string::npos) {
    out.body.clear();
    while (true) {
      size_t le;
      while ((le = buf.find("\r\n")) == std::string::npos) {
        if (!fill()) return false;
      }
      size_t n = std::strtoul(buf.c_str(), nullptr, 16);
      while (buf.size() < le + 2 + n + 2) {
        if (!fill()) return false;
      }
      out.body += buf.substr(le + 2, n);
      buf.erase(0, le + 2 + n + 2);
      if (n == 0) break;
    }
  } else {
    size_t cl = 0;
    std::string cl_s = out.header("content-length");
    if (!cl_s.empty()) {
      cl = std::strtoul(cl_s.c_str(), nullptr, 10);
      while (buf.size() < cl) {
        if (!fill()) break;
      }
      out.body = buf.substr(0, std::min(cl, buf.size()));
    } else {
      while (fill()) {}
      out.body = std::move(buf);
    }
  }
  out.got_response = true;
  return true;
}

RawHttpResp http_request(int port, const std::string& method, const std::string& path,
                         const std::string& body,
                         const std::vector<std::pair<std::string, std::string>>& extra_headers,
                         int timeout_ms) {
  RawHttpResp r;
  int fd = connect_loopback(port, timeout_ms);
  if (fd < 0) return r;
  bool has_cl = false;
  bool has_ct = false;
  bool has_conn = false;
  std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n";
  for (const auto& [k, v] : extra_headers) {
    std::string lk = lower_ascii(k);
    if (lk == "content-length") has_cl = true;
    if (lk == "content-type") has_ct = true;
    if (lk == "connection") has_conn = true;
    req += k + ": " + v + "\r\n";
  }
  if (!has_conn) req += "Connection: close\r\n";
  if (!has_ct && !body.empty()) req += "Content-Type: application/json\r\n";
  if (!has_cl) req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
  req += "\r\n" + body;
  if (send_raw_all(fd, req.data(), req.size())) {
    read_raw_http_response(fd, r, timeout_ms);
  }
  ::close(fd);
  return r;
}

// ------------------------------------------------------------------------------------------------
// 4. Synthetic state buffer builder
// ------------------------------------------------------------------------------------------------
std::vector<uint8_t> build_synth_state(int pos, const std::vector<uint8_t>& hasher_bytes,
                                       const std::vector<std::vector<uint8_t>>& spans,
                                       const SynthStateFaults& faults) {
  std::vector<uint8_t> out;
  put_u64(out, faults.magic_override.value_or(ds41::kStateMagic));
  put_u64(out, faults.pos_override.value_or((uint64_t)pos));
  put_u64(out, faults.span_count_override.value_or((uint64_t)spans.size()));
  out.insert(out.end(), hasher_bytes.begin(), hasher_bytes.end());
  for (size_t i = 0; i < spans.size(); i++) {
    uint64_t sz = (uint64_t)spans[i].size();
    if (faults.corrupt_span_index.has_value() && *faults.corrupt_span_index == i &&
        faults.corrupt_span_size_override.has_value()) {
      sz = *faults.corrupt_span_size_override;
    }
    put_u64(out, sz);
    out.insert(out.end(), spans[i].begin(), spans[i].end());
  }
  if (faults.trailing_bytes > 0) {
    out.insert(out.end(), faults.trailing_bytes, 0xAB);
  }
  if (faults.truncate_bytes.has_value() && *faults.truncate_bytes < out.size()) {
    out.resize(*faults.truncate_bytes);
  }
  return out;
}

}  // namespace ms::synth
