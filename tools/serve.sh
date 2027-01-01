#!/bin/sh
# Start the MacSeek chat server: OpenAI-compatible API + web UI on http://127.0.0.1:${PORT:-8080}
#   PORT=8080 HOST=127.0.0.1 [MACSEEK_API_KEY=...] [MACSEEK_CORS_ORIGINS=...] tools/serve.sh [extra macseek serve flags]
#   OPEN=1 opens the chat page in your browser once the model is ready.
# Holds the model lock (one model process at a time). Ctrl+C stops it.
set -e
D=$(cd "$(dirname "$0")/.." && pwd)
B=${MACSEEK_BUILD:-$D/build}
if [ -f "$D/local.env" ]; then . "$D/local.env"; fi   # written by tools/setup.sh --model-dir
if [ ! -f "$B/CMakeCache.txt" ]; then
  G="Unix Makefiles"
  if command -v ninja >/dev/null 2>&1; then G=Ninja; fi
  cmake -S "$D" -B "$B" -G "$G" -DCMAKE_BUILD_TYPE=Release >/dev/null
fi
cmake --build "$B" --target macseek --parallel >/dev/null
M=$(python3 "$D/tools/model_path.py" 2>/dev/null || true)
if [ -n "$M" ] && [ ! -f "$M" ]; then
  echo "macseek: model not found at" >&2
  echo "  $M" >&2
  echo "Run tools/setup.sh to download it, or point to where it is:" >&2
  echo "  export HF_HUB_CACHE=/path/to/huggingface/hub        # a Hugging Face cache that has it" >&2
  echo "  export MACSEEK_MODEL_DIR=/path/to/model_dir         # or the folder with the split .gguf files" >&2
  exit 1
fi
HOST_BIND=${HOST:-127.0.0.1}
PORT_BIND=${PORT:-8080}
if [ -n "${MACSEEK_API_KEY:-}" ]; then export MACSEEK_API_KEY; fi
if [ -n "${MACSEEK_CORS_ORIGINS:-}" ]; then export MACSEEK_CORS_ORIGINS; fi
URL="http://${HOST_BIND}:${PORT_BIND}"
if [ -n "${OPEN:-}" ]; then
  ( i=0; while [ $i -lt 120 ]; do curl -sf -m 2 "$URL/health" >/dev/null && { open "$URL"; break; }; i=$((i+1)); sleep 1; done ) &
fi
echo "macseek: loading the model (~2-3 s warm shader cache), then open $URL"
exec "$D/tools/modellock.sh" "$B/macseek" serve --host "$HOST_BIND" --port "$PORT_BIND" "$@"
