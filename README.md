<div align="center">

# MacSeek

**Run DeepSeek-V4.1-Flash, a 748-billion-parameter model, on a Mac with 24 GB of RAM.**

MacSeek keeps the parts of the model in use in RAM and streams the rest from the SSD.

[![CPU tests](https://github.com/Fusingchart/MacSeek/actions/workflows/cpu-tests.yml/badge.svg)](https://github.com/Fusingchart/MacSeek/actions/workflows/cpu-tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

</div>

This is a fork of [arnavprabhu/MacSeek](https://github.com/arnavprabhu/MacSeek), which wrote the engine and targets Macs with 64 GB or more. This fork adds support for smaller Macs: automatic memory settings, a fix that makes larger caches pay off when RAM is tight, one-command setup, and measured results on 24 GB.

## Speed on a 24 GB Mac

MacBook Pro, M4 Pro, 24 GB, `UD-IQ1_S` weights, 1,205-token prompt, 1,000-token answer:

| | Expert cache | tok/s |
|---|---:|---:|
| Original MacSeek, hand-tuned to fit | 3 GB | 5.1 |
| This fork, default settings | 7 GB | 8.0 |

Long answers are slower: answers of 17,000 to 47,000 tokens averaged 5.7 to 6.6 tok/s before the latest cache change, which has not been measured at that length yet. At the same prompt settings, the text matches the original build exactly. The method, other cache sizes, and what did not help are in [docs/low-ram.md](docs/low-ram.md). Sizes between 24 GB and 64 GB should work but are untested.

## Requirements

- Apple silicon Mac with 24 GB of RAM or more and macOS 26 or later
- About 245 GB of free space on the internal SSD
- Xcode Command Line Tools, CMake 3.26 or later, and the Hugging Face CLI:

```sh
xcode-select --install
brew install cmake ninja hf
```

## Quick start

```sh
git clone https://github.com/Fusingchart/MacSeek.git && cd MacSeek
tools/setup.sh       # checks your Mac, builds, downloads 233 GB, verifies it
tools/serve.sh       # chat page and OpenAI-compatible API at http://127.0.0.1:8080
```

Or double-click `MacSeek.command` in Finder to start it and open the chat page.

- To keep the model somewhere else, run `tools/setup.sh --model-dir /path/to/folder`.
- If the download stops, rerun `tools/setup.sh`. It continues where it left off.
- If you already have the model, set `MACSEEK_MODEL_DIR` to the folder with the `.gguf` files.
- To leave more memory for other apps, run `MACSEEK_ARENA_GB=6 tools/serve.sh`.

Only one copy of the model can run at a time.

## Speed on 64 GB Macs

Measured by the original project with `UD-IQ1_S` weights. Not re-measured in this fork.

| Metric | Result |
|---|---:|
| Cold startup (warm shader cache) | **1.5–2.6 s** |
| Prefill (16K / 4K @ 199K depth) | **499 / 427 tok/s** *(7.3× vs llama.cpp at 200K)* |
| Decode @ 31K / 199K depth (warm) | **25.5 / 25.7 tok/s** *(11.8× vs llama.cpp at 200K)* |
| Speculative decode (`MACSEEK_SPEC=8`, 0-ULP bit-exact) | **up to 44.9 tok/s** (CJK/C++), **26.9 tok/s** @ 199K |
| 200K needle-in-a-haystack | **Pass**, bit-identical to non-spec |

- **Streams MoE experts from internal SSD** while keeping dense weights + hot expert arena resident on GPU (zero swap growth).
- **Native Metal 4 kernels** across all GGUF quantizations, built-in 0-ULP speculative decoding, external/in-GGUF Engram, optional `mmproj` vision, state snapshots, and an OpenAI-compatible server + web chat UI.

## Docs

- [docs/low-ram.md](docs/low-ram.md) — running on Macs with less than 64 GB of RAM
- [SPEC.md](SPEC.md) — architecture, forward pass, memory plan, correctness gates
- [docs/serve.md](docs/serve.md) — HTTP/SSE API, vision (`--mmproj`), web chat UI, security flags
- [docs/speculative.md](docs/speculative.md) — 0-ULP bit-exact speculative decoding (`MACSEEK_SPEC=8`)
- [docs/env.md](docs/env.md) — complete `MACSEEK_*` environment variable reference
- [docs/integration.md](docs/integration.md) — decode, verify, and prefill schedules
- Modules: [store](docs/modules/store.md) · [quant](docs/modules/quant.md) · [attn](docs/modules/attn.md) · [arch](docs/modules/arch.md) · [dec_gpu](docs/modules/dec_gpu.md) · [dec_sync](docs/modules/dec_sync.md) · [tok](docs/modules/tok.md) · [oracle](docs/modules/oracle.md)
- [CONTRIBUTING.md](CONTRIBUTING.md) · Legacy llama.cpp recipe: [legacy/llama-cpp-recipe](legacy/llama-cpp-recipe/README.md)

## License

[MIT](LICENSE). The engine is by [Arnav Prabhu and the MacSeek contributors](https://github.com/arnavprabhu/MacSeek). Built on [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai), Unsloth's `UD-IQ1_S` quant, and [llama.cpp](https://github.com/ggml-org/llama.cpp) as correctness oracle/baseline.
