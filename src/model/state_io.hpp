#pragma once
// Pure CPU cold-path serialization and validation helpers for Model sequence state snapshots.
// Kept decoupled from Metal / Objective-C++ so adversarial tests can validate framing and bounds without weights.
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace ms::ds41 {

inline constexpr uint64_t kStateMagic = 0x3134534b5345534dull;  // "MSESKS41"

struct StateHeader {
  uint64_t magic = 0;
  uint64_t pos = 0;
  uint64_t n_spans = 0;
};

struct StateSpanView {
  const void* data = nullptr;
  size_t bytes = 0;
};

struct StateSpanMut {
  void* data = nullptr;
  size_t bytes = 0;
};

// Serialize header, hasher bytes, and span payloads to `os`.
bool write_state_stream(std::ostream& os, int pos, const void* hasher, size_t hasher_bytes,
                        const std::vector<StateSpanView>& spans, std::string* err = nullptr);

// Read and validate the 24-byte state header against magic and [0, max_pos].
bool read_state_header(std::istream& is, int max_pos, StateHeader& out, std::string* err = nullptr);

// Read hasher + span payloads from `is`, validating exact span count/sizes, complete reads, and no trailing bytes.
// Stages data into temporary buffers and commits to `hasher_dst` and `spans` only after full validation succeeds.
bool read_state_body(std::istream& is, uint64_t header_n_spans, void* hasher_dst, size_t hasher_bytes,
                     const std::vector<StateSpanMut>& spans, std::string* err = nullptr);

// Validate in-memory snapshot metadata (pos, hasher size, span count & sizes) before restoring.
bool validate_mem_state(int pos, int max_pos, size_t hasher_bytes, size_t expected_hasher_bytes,
                        const std::vector<size_t>& span_sizes, const std::vector<size_t>& expected_span_sizes,
                        std::string* err = nullptr);

}  // namespace ms::ds41
