#pragma once
// Pure C++ startup helpers: metallib path/fallback resolution, parallel dense router transforms,
// and model-aware warmup_verify pipeline selection.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "gguf/gguf.hpp"
#include "store/experts.hpp"

namespace ms {

// Execute fn(i) for i in [0, count) using a bounded worker pool when parallel is true and count > 1.
// max_threads <= 0 chooses min(count, clamp(hardware_concurrency, 1, 8)).
void parallel_for_bounded(size_t count, bool parallel, int max_threads, const std::function<void(size_t)>& fn);

// Result of resolving which Metal library artifact Device::Device() should load.
struct MetallibResolution {
  std::string path;             // primary path to load (.metallib or .metal)
  std::string fallback_source;  // optional .metal source path if binary .metallib load fails at runtime
  bool is_binary = false;       // true -> load via newLibraryWithURL; false -> compile via newLibraryWithSource
};

// Resolve the Metal library path honoring $MACSEEK_METALLIB, MACSEEK_PRECOMPILED_METALLIB, and file existence.
// file_exists defaults to a POSIX stat() check when null.
MetallibResolution resolve_metallib_path(const char* env_path, const std::string& default_metallib,
                                         const std::string& default_source, bool use_precompiled,
                                         const std::function<bool(const std::string&)>& file_exists = nullptr);

// Router BF16 / pred_w quantization helpers (byte-exact with the legacy single-threaded ds41.mm loops).
bool f32_all_bf16_exact(const uint32_t* src, size_t n_el);
bool router_layers_all_bf16_exact(const uint32_t* const* layer_srcs, int n_layers, size_t n_el,
                                  bool parallel = true, int max_threads = 0);

void f32_to_bf16_layer(const uint32_t* src, uint16_t* dst, size_t n_el);
void router_f32_to_bf16(const uint32_t* const* layer_srcs, uint16_t* dst_all, int n_layers, size_t n_el,
                        bool parallel = true, int max_threads = 0);
void bf16_to_f32_layer(const uint16_t* src, uint32_t* dst, size_t n_el);

// IEEE-754 binary32 -> binary16 bit conversion (hardware __fp16 on Apple Silicon, bit-exact RNE fallback elsewhere).
uint16_t f32_to_f16_bits(float v);

// Quantize one [rows x cols] F32 or BF16 router matrix into Q4_0 (18 B / 32 elems) or Q8_0 (34 B / 32 elems) blocks.
void quantize_router_pred_layer(const float* src, uint8_t* dst, int rows, int cols, bool pred_q4);
void quantize_router_pred_layer_bf16(const uint16_t* src, uint8_t* dst, int rows, int cols, bool pred_q4);
void router_quantize_pred(const float* const* layer_srcs, uint8_t* dst_all, int n_layers, int rows, int cols,
                          bool pred_q4, bool parallel = true, int max_threads = 0);
void router_quantize_pred_mixed(const void* const* layer_srcs, const uint8_t* layer_is_bf16, uint8_t* dst_all,
                                int n_layers, int rows, int cols, bool pred_q4, bool parallel = true,
                                int max_threads = 0);
// Single-pass F32 router preparation: checks BF16 exactness, writes BF16 slices to bf16_dst_all (if non-null and
// still BF16-exact), and quantizes pred_w (Q4_0 or Q8_0) to pred_dst_all in one cache-resident pass per layer.
// Returns true iff all layers are BF16-exact (0-ULP byte-exact with the 3-pass sequence).
bool router_prepare_weights(const float* const* layer_srcs, uint16_t* bf16_dst_all, uint8_t* pred_dst_all,
                            int n_layers, int rows, int cols, bool pred_q4, bool parallel = true,
                            int max_threads = 0);

// Map a routed-expert GType to its Metal kernel suffix (e.g. GType::MXFP4 -> "mxfp4"), or nullptr if unsupported.
const char* routed_quant_kernel_name(GType t);

// Collect the deduplicated, deterministically ordered Metal pipeline names required by Model::warmup_verify(max_k)
// for the loaded model's ExpertLayout (derives routed quantization kernels from ExpertLayout without hardcoding).
std::vector<std::string> warmup_verify_pipelines(const ExpertLayout& layout, int max_k);

}  // namespace ms
