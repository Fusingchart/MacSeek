#pragma once
// Read-only telemetry structures and JSON serializers for /props and /v1/stats.
// Pure C++20 (no Objective-C++ / Metal / Mach dependencies) so unit tests can exercise
// mixed-quantization profiles, external Engram metadata, and memory-pressure serialization directly.
#include <cstdint>
#include <string>
#include <vector>

#include "store/engram.hpp"
#include "store/memguard.hpp"
#include "tok/json.hpp"

namespace ms {
class Gguf;
}

namespace ms::ds41 {

struct QuantProfile {
  std::vector<std::string> routed_gate_up;
  std::vector<std::string> routed_down;
  std::vector<std::string> shared;
  std::string token_embd;
  std::string engram;
};

struct EngramPropsInfo {
  bool external = false;
  std::string filename;
  std::string type;
  uint64_t cache_bytes = 0;
  std::string mode;
  int threads = 0;
  bool nocache = true;
  uint32_t row_bytes = 0;
  uint64_t n_rows = 0;
};

struct DenseWeightsInfo {
  uint64_t bytes = 0;
  uint64_t arena_bytes = 0;
  bool locked = false;
  bool token_embd_resident = false;
};

struct VisionStats {
  bool loaded = false;
  int proj_dim = 0;
  int max_image_tokens = 0;
  int last_images = 0;
  int last_tokens = 0;
  double last_encode_ms = 0.0;
  long long total_images = 0;
  double total_encode_ms = 0.0;
};

// Extract the deduplicated startup quantization profile from validated model/engram GGUF metadata.
QuantProfile extract_quant_profile(const Gguf& g, int n_layers, const Gguf* engram_g = nullptr);

// Build additive /props fields: quant_profile, engram (if non-null), dense_weights (if non-null).
json::Value build_props_telemetry(const QuantProfile& qp, const EngramPropsInfo* engram,
                                  const DenseWeightsInfo* dense);

// Build additive /v1/stats "engram" object from a thread-safe EngramStats snapshot.
json::Value build_engram_stats_json(const EngramStats& st);

// Build additive /v1/stats "memory" object from current/baseline MemStatus and model pressure flag.
json::Value build_memory_stats_json(const MemStatus& cur, const MemStatus& base, bool model_pressure);

// Build additive /v1/stats "vision" object from projector capabilities and encode counters.
json::Value build_vision_stats_json(const VisionStats& st);

// Guarded decode throughput (tokens/sec): returns 0.0 until at least 2 tokens and >= 1.0 ms elapsed decode time.
double compute_decode_tok_s(int generated_n, double decode_ms);

}  // namespace ms::ds41
