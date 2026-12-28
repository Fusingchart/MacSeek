#include "model/state_io.hpp"

#include <cstring>
#include <istream>
#include <ostream>

namespace ms::ds41 {

bool write_state_stream(std::ostream& os, int pos, const void* hasher, size_t hasher_bytes,
                        const std::vector<StateSpanView>& spans, std::string* err) {
  if (pos < 0) {
    if (err) *err = "negative state position";
    return false;
  }
  if (hasher_bytes > 0 && !hasher) {
    if (err) *err = "null hasher buffer";
    return false;
  }
  uint64_t hdr[3] = {kStateMagic, (uint64_t)pos, (uint64_t)spans.size()};
  os.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
  if (hasher_bytes > 0) os.write(reinterpret_cast<const char*>(hasher), (std::streamsize)hasher_bytes);
  for (const auto& s : spans) {
    if (s.bytes > 0 && !s.data) {
      if (err) *err = "null span buffer";
      return false;
    }
    uint64_t b = (uint64_t)s.bytes;
    os.write(reinterpret_cast<const char*>(&b), sizeof(b));
    if (s.bytes > 0) os.write(reinterpret_cast<const char*>(s.data), (std::streamsize)s.bytes);
  }
  if (!os.good()) {
    if (err) *err = "state stream write failed";
    return false;
  }
  return true;
}

bool read_state_header(std::istream& is, int max_pos, StateHeader& out, std::string* err) {
  out = StateHeader{};
  uint64_t hdr[3] = {0, 0, 0};
  is.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
  if (!is || is.gcount() != (std::streamsize)sizeof(hdr)) {
    if (err) *err = "truncated state header";
    return false;
  }
  if (hdr[0] != kStateMagic) {
    if (err) *err = "invalid state magic";
    return false;
  }
  if (max_pos < 0 || hdr[1] > (uint64_t)max_pos) {
    if (err) *err = "state position out of bounds";
    return false;
  }
  out.magic = hdr[0];
  out.pos = hdr[1];
  out.n_spans = hdr[2];
  return true;
}

bool read_state_body(std::istream& is, uint64_t header_n_spans, void* hasher_dst, size_t hasher_bytes,
                     const std::vector<StateSpanMut>& spans, std::string* err) {
  if (header_n_spans != (uint64_t)spans.size()) {
    if (err) *err = "state span count mismatch";
    return false;
  }
  if (hasher_bytes > 0 && !hasher_dst) {
    if (err) *err = "null hasher destination";
    return false;
  }
  std::vector<char> hs_buf(hasher_bytes);
  if (hasher_bytes > 0) {
    is.read(hs_buf.data(), (std::streamsize)hasher_bytes);
    if (!is || is.gcount() != (std::streamsize)hasher_bytes) {
      if (err) *err = "truncated state hasher";
      return false;
    }
  }
  std::vector<std::vector<char>> staged;
  staged.reserve(spans.size());
  for (size_t i = 0; i < spans.size(); i++) {
    if (spans[i].bytes > 0 && !spans[i].data) {
      if (err) *err = "null span destination";
      return false;
    }
    uint64_t b = 0;
    is.read(reinterpret_cast<char*>(&b), sizeof(b));
    if (!is || is.gcount() != (std::streamsize)sizeof(b)) {
      if (err) *err = "truncated span length";
      return false;
    }
    if (b != (uint64_t)spans[i].bytes) {
      if (err) *err = "state span size mismatch";
      return false;
    }
    std::vector<char> buf(spans[i].bytes);
    if (spans[i].bytes > 0) {
      is.read(buf.data(), (std::streamsize)spans[i].bytes);
      if (!is || is.gcount() != (std::streamsize)spans[i].bytes) {
        if (err) *err = "truncated span payload";
        return false;
      }
    }
    staged.push_back(std::move(buf));
  }
  char extra = 0;
  if (is.read(&extra, 1)) {
    if (err) *err = "unexpected trailing bytes in state file";
    return false;
  }
  if (hasher_bytes > 0) memcpy(hasher_dst, hs_buf.data(), hasher_bytes);
  for (size_t i = 0; i < spans.size(); i++) {
    if (spans[i].bytes > 0) memcpy(spans[i].data, staged[i].data(), spans[i].bytes);
  }
  return true;
}

bool validate_mem_state(int pos, int max_pos, size_t hasher_bytes, size_t expected_hasher_bytes,
                        const std::vector<size_t>& span_sizes, const std::vector<size_t>& expected_span_sizes,
                        std::string* err) {
  if (pos < 0 || max_pos < 0 || pos > max_pos) {
    if (err) *err = "mem state position out of bounds";
    return false;
  }
  if (hasher_bytes != expected_hasher_bytes) {
    if (err) *err = "mem state hasher size mismatch";
    return false;
  }
  if (span_sizes.size() != expected_span_sizes.size()) {
    if (err) *err = "mem state span count mismatch";
    return false;
  }
  for (size_t i = 0; i < span_sizes.size(); i++) {
    if (span_sizes[i] != expected_span_sizes[i]) {
      if (err) *err = "mem state span size mismatch";
      return false;
    }
  }
  return true;
}

}  // namespace ms::ds41
