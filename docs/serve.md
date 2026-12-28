# Chat server + web UI

    tools/serve.sh                 # builds if needed, loads the model (~2-3 s warm shader cache), serves http://127.0.0.1:8080
    PORT=9000 HOST=0.0.0.0 tools/serve.sh --max-tokens 2048

- CLI flags (`macseek serve --help`): `-m`/`--model GGUF` (sets `MACSEEK_MODEL` unless `--echo`), `--mmproj GGUF`
  (vision projector, sets `MACSEEK_MMPROJ`), `--engram GGUF` (external standalone Engram table, sets `MACSEEK_ENGRAM`),
  `--spec K` (speculative decode max draft K, default 8, sets `MACSEEK_SPEC`), `--host H` (default `127.0.0.1`),
  `--port P` (default `8080`), `--max-tokens N` (default `1024`), `--ui PATH` (default `web/index.html`),
  `--model-id ID` (default `deepseek-v4.1-flash`), `--api-key KEY` (require `Authorization: Bearer KEY` on API routes;
  or `MACSEEK_API_KEY`), `--cors-origin ORIGIN` (repeatable/comma-separated CORS allowlist; or `MACSEEK_CORS_ORIGINS`),
  `--echo` (run with `EchoBackend` without loading weights).
- Web chat: http://127.0.0.1:8080/ (`web/index.html`, read per request, bounded by `max_ui_bytes`: edit + reload).
- OpenAI-compatible: POST /v1/chat/completions (stream or not, tools / tool_calls, reasoning_content),
  POST /v1/completions, GET /v1/models, /health, /props (supported params), /v1/stats (live engine state).
- Sampling params: temperature, top_p, top_k, min_p, presence_penalty, frequency_penalty, repetition_penalty
  (alias repeat_penalty), repeat_last_n, seed, max_tokens / max_completion_tokens, stop, logit_bias, ignore_eos.
  Penalty-free greedy, full-vocabulary temperature (Gumbel-max on both prefill and decode), and top-k/top-p/min-p
  (k <= 64, falling back to unified-memory full logits when `top_k == 0` mass overflows 64 tokens) run on the GPU.
  Set `MACSEEK_GPU_SAMPLING=0` to force full CPU logit sampling for non-greedy requests.
  Template: reasoning_effort (none|minimal|low|medium|high|xhigh|max|1-100), chat_template_kwargs.thinking_mode (thinking|chat).
- Speculative decoding: penalty-free greedy requests (`temperature == 0`) automatically use 0-ULP bit-exact speculative
  decoding (`MACSEEK_SPEC=8` default; pre-warmed via `warmup_verify()` at startup; pass `MACSEEK_SPEC=0` or `--spec 0`
  to disable). Output is bit-identical to single-token decode.
- Responses carry llama.cpp-style `timings` (prompt_n, cache_n, prompt_per_second, predicted_per_second).
- Prefix reuse: a follow-up turn only prefills the new tokens (snapshot after the last <｜Assistant｜>). For multimodal
  conversations, prefix/snapshot reuse is image-aware (`hist_imgs_` / `snap_imgs_`): cached state is reused only when
  every image span in the prefix matches in start offset, token count, and content hash (and never splits an image span).
- One model process at a time (tools/modellock.sh); stop it with Ctrl+C before running benchmarks.

## Multimodal / vision

- **Loading / disabling `mmproj`:** `macseek serve --mmproj <path|none>` sets `MACSEEK_MMPROJ`. When unset, MacSeek
  auto-discovers `*mmproj*.gguf` in `MACSEEK_MODEL_DIR` or beside the model file (~1.1 GiB GPU memory allocated before
  expert arena sizing). Set `MACSEEK_MMPROJ=none` (or `0`, `off`, `false`) or pass `--mmproj none` to disable vision and
  keep text-only mode.
- **Request format:** `POST /v1/chat/completions` accepts `image_url` and `image` content blocks in message content arrays.
- **Inline-only restriction:** In HTTP server mode (`allow_local_file=false`), only inline base64 payloads and `data:`
  URLs are accepted; local file paths and remote URLs are rejected.
- **HTTP status codes:**
  - `400 Bad Request` — `mmproj` not loaded, invalid JSON or image payload, unsupported URL/source, projector dimension
    mismatch, or image placeholder count mismatch.
  - `413 Payload Too Large` — request exceeds any `MACSEEK_VISION_MAX_*` pre-decode limit (image count, compressed byte
    size, edge dimension, per-image pixels, or cumulative request pixels).
- **Pre-decode vision limits (`src/model/vision.hpp`):**

| Env var | Default | Meaning |
|---|---:|---|
| `MACSEEK_VISION_MAX_IMAGES` | `16` | Max image blocks per request |
| `MACSEEK_VISION_MAX_EDGE` | `16384` | Max width or height of a single image (pixels) |
| `MACSEEK_VISION_MAX_IMAGE_PIXELS` | `36000000` | Max decoded pixels per image |
| `MACSEEK_VISION_MAX_REQUEST_PIXELS` | `72000000` | Max cumulative decoded pixels across all images in a request |
| `MACSEEK_VISION_MAX_IMAGE_BYTES` | `33554432` | Max compressed bytes per image (32 MiB) |

