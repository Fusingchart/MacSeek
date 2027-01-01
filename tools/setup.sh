#!/usr/bin/env bash
# One-command setup: check this Mac, build MacSeek, download and verify the model (233 GB).
#   tools/setup.sh [--model-dir DIR]
# Then start it with tools/serve.sh, or double-click MacSeek.command in Finder.
set -euo pipefail

D="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR=""
while [ $# -gt 0 ]; do
  case "$1" in
    --model-dir) [ $# -ge 2 ] || { echo "error: --model-dir requires a directory" >&2; exit 2; }; MODEL_DIR="$2"; shift 2 ;;
    -h|--help) sed -n '2,4s/^# *//p' "$0"; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; exit 2 ;;
  esac
done

# A download that already started has used part of the disk, so the free-space and completeness checks no longer apply.
# tools/download.sh resumes it and verifies every file at the end.
if [ -n "$MODEL_DIR" ]; then
  mkdir -p "$MODEL_DIR"
  MODEL_DIR="$(cd "$MODEL_DIR" && pwd)"
  printf 'export MACSEEK_MODEL_DIR=%q\n' "$MODEL_DIR/UD-IQ1_S" > "$D/local.env"
  STARTED="$MODEL_DIR/.cache/huggingface"
  PREFLIGHT=(--model-dir "$MODEL_DIR/UD-IQ1_S")
else
  rm -f "$D/local.env"
  STARTED="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}/models--unsloth--DeepSeek-V4.1-Flash-1214-GGUF"
  PREFLIGHT=()
fi
[ ! -d "$STARTED" ] || PREFLIGHT+=(--skip-model)
"$D/tools/preflight.sh" ${PREFLIGHT[@]+"${PREFLIGHT[@]}"}

G="Unix Makefiles"
command -v ninja >/dev/null 2>&1 && G=Ninja
[ -f "$D/build/CMakeCache.txt" ] || cmake -S "$D" -B "$D/build" -G "$G" -DCMAKE_BUILD_TYPE=Release
cmake --build "$D/build" --target macseek --parallel

if [ -n "$MODEL_DIR" ]; then "$D/tools/download.sh" --model-dir "$MODEL_DIR"; else "$D/tools/download.sh"; fi
echo
echo "Setup finished. Start MacSeek with tools/serve.sh, or double-click MacSeek.command."
