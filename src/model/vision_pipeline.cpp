#include "model/vision_pipeline.hpp"

namespace ms::ds41 {

void hash128_bytes(const uint8_t* data, size_t len, uint64_t& out_lo, uint64_t& out_hi) {
  uint64_t h1 = 14695981039346656037ull ^ (uint64_t)len;
  uint64_t h2 = 0x9E3779B97F4A7C15ull ^ ((uint64_t)len * 0xBF58476D1CE4E5B9ull);
  for (size_t i = 0; i < len; i++) {
    h1 = (h1 ^ data[i]) * 1099511628211ull;
    h2 = (h2 ^ ((uint64_t)data[i] + (i & 255u))) * 0x94D049BB133111EBull;
    h2 ^= (h2 >> 29);
  }
  out_lo = h1;
  out_hi = h2;
}

bool VisionPixelBudget::can_fit(uint64_t pixels, std::string* err, bool* over_budget) const {
  if (pixels > remaining_) {
    if (over_budget) *over_budget = true;
    if (err) {
      *err = "total decoded image pixels in request exceed vision budget (" +
             std::to_string(max_pixels_) + " max pixels)";
    }
    return false;
  }
  return true;
}

bool VisionPixelBudget::reserve(uint64_t pixels, std::string* err, bool* over_budget) {
  if (!can_fit(pixels, err, over_budget)) return false;
  remaining_ -= pixels;
  return true;
}

bool VisionPixelBudget::adjust_after_decode(uint64_t reserved_pixels, uint64_t decoded_pixels, std::string* err,
                                            bool* over_budget) {
  if (decoded_pixels <= reserved_pixels) return true;
  const uint64_t extra = decoded_pixels - reserved_pixels;
  if (extra > remaining_) {
    if (over_budget) *over_budget = true;
    if (err) {
      *err = "total decoded image pixels in request exceed vision budget (" +
             std::to_string(max_pixels_) + " max pixels)";
    }
    return false;
  }
  remaining_ -= extra;
  return true;
}

}  // namespace ms::ds41
