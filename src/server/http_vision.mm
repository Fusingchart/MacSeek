#include "server/http.hpp"

#include <algorithm>
#include <string>

#include "model/vision.hpp"

namespace ms::server {

bool prepare_multimodal_images(const ds41::VisionEncoder* ve, int model_dim,
                               const std::vector<json::Value>& image_blocks,
                               const std::vector<int32_t>& raw_ids,
                               std::vector<int32_t>& expanded_ids,
                               std::vector<ImageAttachment>& out_atts,
                               std::string* err,
                               int* http_status) {
  if (http_status) *http_status = 400;
  if (image_blocks.empty()) {
    expanded_ids = raw_ids;
    out_atts.clear();
    return true;
  }
  if (!ve) {
    if (err) *err = "vision projector (mmproj) is not loaded; place mmproj-*.gguf in the model folder or set MACSEEK_MMPROJ";
    return false;
  }
  if (!ve->validate_for_model_dim(model_dim, err)) {
    return false;
  }
  const auto& lim = ve->limits();
  if ((int)image_blocks.size() > lim.max_images_per_request) {
    if (http_status) *http_status = 413;
    if (err) {
      *err = "too many images in request (" + std::to_string(image_blocks.size()) +
             " > max " + std::to_string(lim.max_images_per_request) + ")";
    }
    return false;
  }
  size_t n_ph = 0;
  for (int32_t id : raw_ids) if (id == ds41::kImageTokenId) n_ph++;
  if (n_ph != image_blocks.size()) {
    if (err) {
      *err = "image placeholder count mismatch (" + std::to_string(n_ph) + " placeholders vs " +
             std::to_string(image_blocks.size()) + " image blocks)";
    }
    return false;
  }
  const size_t dim = (size_t)model_dim;
  uint64_t rem_pixels = lim.max_request_pixels;
  expanded_ids.clear();
  out_atts.clear();
  expanded_ids.reserve(raw_ids.size() + image_blocks.size() * 256);
  out_atts.reserve(image_blocks.size());

  auto validate_span = [&](const std::shared_ptr<const ds41::EncodedImageSpan>& sp, std::string& verr) -> bool {
    if (!sp) {
      verr = "vision encoder returned null span";
      return false;
    }
    if (sp->n_tokens <= 0 || sp->proj_dim != model_dim || sp->embeds.size() != (size_t)sp->n_tokens * dim) {
      verr = "encoded image embedding buffer size (" + std::to_string(sp->embeds.size()) +
             ") does not match expected (" + std::to_string((size_t)std::max(0, sp->n_tokens) * dim) + ")";
      return false;
    }
    return true;
  };

  auto append_expanded = [&](const std::vector<std::shared_ptr<const ds41::EncodedImageSpan>>& spans) {
    size_t img_idx = 0;
    for (int32_t id : raw_ids) {
      if (id != ds41::kImageTokenId) {
        expanded_ids.push_back(id);
        continue;
      }
      const auto& sp = spans[img_idx++];
      ImageAttachment att;
      att.hash_lo = sp->hash_lo;
      att.hash_hi = sp->hash_hi;
      att.start = (int)expanded_ids.size();
      att.n_tokens = sp->n_tokens;
      att.embeds = sp->embeds.data();
      att.embeds_len = sp->embeds.size();
      att.owner = sp;
      out_atts.push_back(std::move(att));
      expanded_ids.insert(expanded_ids.end(), (size_t)sp->n_tokens, ds41::kImageTokenId);
    }
  };

  // Single-image fast path: bypass worker thread overhead and match encode_json_block directly.
  if (image_blocks.size() == 1) {
    bool over_budget = false;
    auto sp = ve->encode_json_block(image_blocks[0], /*allow_local_file=*/false, err, &over_budget, &rem_pixels);
    if (!sp) {
      if (over_budget && http_status) *http_status = 413;
      return false;
    }
    std::string verr;
    if (!validate_span(sp, verr)) {
      if (err) *err = std::move(verr);
      return false;
    }
    append_expanded({std::move(sp)});
    return true;
  }

  // Multi-image bounded two-stage pipeline: overlap CPU preparation of image i+1 with Metal 4 GPU encoding of image i.
  // lookahead_depth = 1 bounds in-flight patch buffers to at most 2 (1 active on GPU + 1 queued ahead).
  std::vector<std::shared_ptr<const ds41::EncodedImageSpan>> spans(image_blocks.size());
  bool over_budget = false;
  const bool ok = ds41::run_vision_pipeline<ds41::PreparedImagePatches>(
      image_blocks.size(), /*lookahead_depth=*/1,
      [&](size_t idx, ds41::PreparedImagePatches& prep, std::string& perr, bool& pover) -> bool {
        return ve->prepare_json_block(image_blocks[idx], /*allow_local_file=*/false, prep, &perr, &pover, &rem_pixels);
      },
      [&](size_t idx, ds41::PreparedImagePatches&& prep, std::string& cerr, bool& cover) -> bool {
        cover = false;
        auto sp = ve->finish_prepared_image(prep);
        if (!validate_span(sp, cerr)) return false;
        spans[idx] = std::move(sp);
        return true;
      },
      err, &over_budget);
  if (!ok) {
    if (over_budget && http_status) *http_status = 413;
    return false;
  }
  append_expanded(spans);
  return true;
}

}  // namespace ms::server
