#!/usr/bin/env bash
# Download DeepSeek-V4.1-Flash-1214 UD-IQ1_S (233 GB) and verify every file. Safe to rerun: it resumes.
#   tools/download.sh [--model-dir DIR] [--verify-only]
# Without --model-dir the files go to the Hugging Face cache, where MacSeek finds them automatically.
set -euo pipefail

REPO="unsloth/DeepSeek-V4.1-Flash-1214-GGUF"
REV="d84dcdef7b153330554f89c54070152486b12b8f"
SUB="UD-IQ1_S"
TOOLS="$(cd "$(dirname "$0")" && pwd)"
SUMS="$TOOLS/DeepSeek-V4.1-Flash-1214-UD-IQ1_S.sha256"
DIR=""
VERIFY_ONLY=0

while [ $# -gt 0 ]; do
  case "$1" in
    --model-dir) [ $# -ge 2 ] || { echo "error: --model-dir requires a directory" >&2; exit 2; }; DIR="$2"; shift 2 ;;
    --verify-only) VERIFY_ONLY=1; shift ;;
    -h|--help) sed -n '2,4s/^# *//p' "$0"; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; exit 2 ;;
  esac
done

if [ -n "$DIR" ]; then
  SPLITS="$DIR/$SUB"
else
  HUB="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
  SPLITS="$HUB/models--${REPO/\//--}/snapshots/$REV/$SUB"
fi

if [ "$VERIFY_ONLY" -eq 0 ]; then
  command -v hf >/dev/null 2>&1 || { echo "error: install the Hugging Face CLI first: brew install hf" >&2; exit 1; }
  ARGS=("$REPO" --revision "$REV" --include "$SUB/*.gguf")
  if [ -n "$DIR" ]; then mkdir -p "$DIR"; ARGS+=(--local-dir "$DIR"); fi
  for attempt in 1 2 3 4 5; do
    caffeinate -i hf download "${ARGS[@]}" && break
    [ "$attempt" -lt 5 ] || { echo "error: download failed 5 times; rerun this script to resume" >&2; exit 1; }
    echo "download interrupted, resuming in 30 s (attempt $((attempt + 1)) of 5)" >&2
    sleep 30
  done
fi

[ -d "$SPLITS" ] || { echo "error: no model files in $SPLITS" >&2; exit 1; }
echo "verifying checksums (several minutes)"
(cd "$SPLITS" && shasum -a 256 -c "$SUMS") || { echo "error: a file is missing or damaged; delete it and rerun this script" >&2; exit 1; }
echo "model ready: $SPLITS"
