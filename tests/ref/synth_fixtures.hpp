#pragma once
// Shared synthetic test fixtures for model-free unit and adversarial ctest targets:
//   1. Synthetic tok::VocabData / tok::Tokenizer builder (unified with test_vision.mm)
//   2. Synthetic GGUF v3 binary builder with fault toggles for malformed/truncated/overflowed files
//   3. Raw TCP loopback HTTP client helper for framing, auth, CORS, and timeout tests
//   4. Synthetic Model state buffer builder with fault toggles
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tok/tokenizer.hpp"

namespace ms::synth {

inline constexpr int32_t kSynthImageTokenId = 129264;  // matches ds41::kImageTokenId

// RAII temporary file that unlinks on destruction (every exit path).
class ScopedTempFile {
 public:
  ScopedTempFile() = default;
  explicit ScopedTempFile(std::string path) : path_(std::move(path)) {}
  ~ScopedTempFile();
  ScopedTempFile(const ScopedTempFile&) = delete;
  ScopedTempFile& operator=(const ScopedTempFile&) = delete;
  ScopedTempFile(ScopedTempFile&& o) noexcept : path_(std::move(o.path_)) { o.path_.clear(); }
  ScopedTempFile& operator=(ScopedTempFile&& o) noexcept;

  const std::string& path() const { return path_; }
  bool valid() const { return !path_.empty(); }

  static ScopedTempFile create_with_bytes(const std::string& prefix, const std::vector<uint8_t>& bytes);
  static ScopedTempFile create_with_bytes(const std::string& prefix, const void* data, size_t len);

 private:
  std::string path_;
};

// ------------------------------------------------------------------------------------------------
// 1. Synthetic tokenizer builder
// ------------------------------------------------------------------------------------------------
tok::VocabData make_synth_vocab_data(bool include_image_token = true);
std::unique_ptr<tok::Tokenizer> make_synth_tokenizer(bool include_image_token = true, std::string* err = nullptr);

// ------------------------------------------------------------------------------------------------
// 2. Synthetic GGUF v3 binary builder
// ------------------------------------------------------------------------------------------------
struct GgufTensorSpec {
  std::string name;
  std::vector<uint64_t> ne;
  uint32_t gtype = 0;  // 0 = F32
  std::vector<uint8_t> data;
  std::optional<uint64_t> offset_override;
  std::optional<uint32_t> n_dims_override;
};

struct GgufKvSpec {
  std::string key;
  uint32_t type = 0;  // GGUF KvType value
  std::vector<uint8_t> payload;
};

struct GgufFaults {
  bool bad_magic = false;
  uint32_t version = 3;
  std::optional<uint64_t> tensor_count_override;
  std::optional<uint64_t> kv_count_override;
  std::optional<size_t> truncate_bytes;
  bool append_bad_kv_type = false;
  bool append_overflow_string_kv = false;
  bool append_overflow_array_kv = false;
  bool append_overflow_str_array_kv = false;
  uint32_t alignment = 32;
  bool write_alignment_kv = false;
};

class SynthGgufBuilder {
 public:
  void add_kv_u32(const std::string& key, uint32_t v);
  void add_kv_i32(const std::string& key, int32_t v);
  void add_kv_u64(const std::string& key, uint64_t v);
  void add_kv_f32(const std::string& key, float v);
  void add_kv_bool(const std::string& key, bool v);
  void add_kv_str(const std::string& key, const std::string& v);
  void add_kv_arr_str(const std::string& key, const std::vector<std::string>& vals);
  void add_kv_arr_i32(const std::string& key, const std::vector<int32_t>& vals);
  void add_kv_raw(const std::string& key, uint32_t type, std::vector<uint8_t> payload);

  // Add standard synthetic tokenizer metadata keys so tok::read_gguf_vocab succeeds on this GGUF.
  void add_synth_vocab_metadata(const tok::VocabData& vd);

  void add_tensor(GgufTensorSpec t);
  void add_f32_tensor(const std::string& name, const std::vector<uint64_t>& ne, float fill_val = 0.5f);

  std::vector<uint8_t> build(const GgufFaults& faults = {}) const;
  ScopedTempFile write_temp_file(const std::string& prefix = "macseek_synth_gguf",
                                 const GgufFaults& faults = {}) const;

 private:
  std::vector<GgufKvSpec> kvs_;
  std::vector<GgufTensorSpec> tensors_;
};

// ------------------------------------------------------------------------------------------------
// 3. Raw TCP loopback HTTP client helper
// ------------------------------------------------------------------------------------------------
struct RawHttpResp {
  int status = 0;
  std::string raw_headers;
  std::map<std::string, std::string> headers;  // lower-case keys
  std::string body;
  bool got_response = false;
  bool timed_out = false;

  std::string header(const std::string& key) const {
    auto it = headers.find(key);
    return it == headers.end() ? "" : it->second;
  }
};

int connect_loopback(int port, int timeout_ms = 2000);
bool send_raw_all(int fd, const void* data, size_t len);
bool send_raw_split(int fd, std::string_view data, size_t chunk_size, int delay_ms = 0);
bool read_raw_http_response(int fd, RawHttpResp& out, int timeout_ms = 2000);

RawHttpResp http_request(int port, const std::string& method, const std::string& path,
                         const std::string& body = "",
                         const std::vector<std::pair<std::string, std::string>>& extra_headers = {},
                         int timeout_ms = 2000);

// ------------------------------------------------------------------------------------------------
// 4. Synthetic state buffer builder
// ------------------------------------------------------------------------------------------------
struct SynthStateFaults {
  std::optional<uint64_t> magic_override;
  std::optional<uint64_t> pos_override;
  std::optional<uint64_t> span_count_override;
  std::optional<size_t> corrupt_span_index;
  std::optional<uint64_t> corrupt_span_size_override;
  std::optional<size_t> truncate_bytes;
  size_t trailing_bytes = 0;
};

std::vector<uint8_t> build_synth_state(int pos, const std::vector<uint8_t>& hasher_bytes,
                                       const std::vector<std::vector<uint8_t>>& spans,
                                       const SynthStateFaults& faults = {});

}  // namespace ms::synth
