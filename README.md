# Mackani

English | [日本語](README.ja.md)

An unofficial Apple Silicon port of [YASAKANI](https://github.com/yasakani-dev/yasakani), written from scratch in Rust (`v0.1.0`).

[Download Mackani for macOS](https://github.com/TKY-27/Mackani/releases/latest)

YASAKANI is an Apache-2.0 local LLM engine targeting Windows and an NVIDIA RTX 5090 that runs Qwen3.8-27B from compressed `.yskn` files. Mackani loads the same published model directory on macOS, running compressed projections on Metal and all remaining stages with NEON and a CPU thread pool. Its engine was implemented from the behaviour specification in [`docs/spec/`](docs/spec/) (derived from upstream commit `758ef28`) without copying upstream engine code.

The model weights and `.yskn` container format are the work of the YASAKANI authors, with thanks for publishing both the weights and upstream engine. Mackani is not affiliated with or endorsed by the YASAKANI authors, the Qwen team, or any other organisation.

> **Verification scope**: Tested on a single machine—a base Apple M5 MacBook (4 performance + 6 efficiency CPU cores, 10-core GPU, 24 GB unified memory, macOS 27)—with the `speed` model only. Runtime feature detection and fallbacks support other Apple Silicon Macs, but neither other chips nor the `quality` model have been tested, tuning tables are calibrated solely for the M5, and no cross-engine benchmarks have been run.

## Requirements

- Apple Silicon Mac running **macOS 26 or later**
- Published YASAKANI model directory (downloaded separately)
- For source builds: Rust and Xcode command line tools (see [BUILDING.md](BUILDING.md))

The default configuration reserves a `32,768`-token context (`Kv5` cache) with the neural draft model enabled, requiring an estimated **19.03 GiB** of physical memory. Startup rejects configurations whose estimate exceeds physical RAM and prints fitting alternatives; `mackani info` reports the estimate without loading weights. By the same formula, `--draft none --ctx 16384` fits a 16 GB Mac (untested; calculated admission size, not measured peak RSS).

## Get the model

Download the verified [`Qwen3.8-27B-YASAKANI-speed`](https://huggingface.co/yasakani-dev/Qwen3.8-27B-YASAKANI-speed) folder (~12 GB total: `10.31 GB` `qwen38_27b_speed.yskn` plus draft weights and metadata):

```sh
hf download yasakani-dev/Qwen3.8-27B-YASAKANI-speed --local-dir ~/models/qwen38-speed
```

Keep the complete folder intact and never modify or truncate files while Mackani is running (`mmap` views are read-only). [`Qwen3.8-27B-YASAKANI-quality`](https://huggingface.co/yasakani-dev/Qwen3.8-27B-YASAKANI-quality) is untested.

## Build and check

```sh
cargo build --release -p mackani
./target/release/mackani info --model-dir ~/models/qwen38-speed
./target/release/mackani selfcheck --model-dir ~/models/qwen38-speed
```

- `info` inspects headers, hardware, and memory admission without loading weights.
- `selfcheck` verifies exact greedy token sequences against upstream's `selfcheck.json` (~30 s).
- Every command other than `info` loads the model (~18 s, occupying most of 24 GB RAM); run one instance at a time.

## Terminal chat

```sh
./target/release/mackani chat --model-dir ~/models/qwen38-speed
```

Thinking is enabled by default (`--no-think` disables it; `--max-tokens` and `--temperature` control generation). Enter `/exit` to quit.

## Local HTTP API

```sh
./target/release/mackani serve --model-dir ~/models/qwen38-speed
```

Binds to `http://127.0.0.1:8765` by default (`--port` overrides the port; non-loopback binds require `--api-key` or `MACKANI_API_KEY`). `GET /health` returns `503` while loading and `200` when ready; `/v1/models` and OpenAI-compatible `/v1/chat/completions` support SSE streaming, token usage, reasoning (`reasoning_content`, disabled via `"enable_thinking": false`), and function tool calls:

```sh
curl -N http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"Explain how a hash table works."}],"stream":true,"stream_options":{"include_usage":true}}'
```

See the [CLI & HTTP reference](crates/mackani-cli/README.md) and [SECURITY.md](SECURITY.md).

## macOS app

Download the release archive from [GitHub Releases](https://github.com/TKY-27/Mackani/releases/latest), move `Mackani.app` to `/Applications`, and select your model directory via **Choose Model Folder** on first launch. The SwiftUI app manages its bundled `mackani serve` child process automatically.

`Mackani.app` is ad-hoc signed and unnotarized; see [`app/README.md#install`](app/README.md#install) if Gatekeeper blocks first launch, or [`BUILDING.md#native-app`](BUILDING.md#native-app) to build from source.

![Mackani in the light appearance](app/docs/screenshot-light.png)

[Dark appearance](app/docs/screenshot-dark.png)

## Benchmark

```sh
./target/release/mackani bench --model-dir ~/models/qwen38-speed
./target/release/mackani bench --model-dir ~/models/qwen38-speed --draft none
```

Measures prose, code, structured output, and thinking (`512` greedy tokens per task by default; `--n` sets token count, `--json FILE` writes metrics). Speculative drafting is lossless and never alters output tokens. All fast kernels match `mackani-ref` bit for bit in tests, `selfcheck` matches upstream's recorded sequences, and `Kv5` perplexity on upstream's fixed evaluation windows reproduces `2.075937` within `0.001` (verifying fidelity to the compressed `.yskn` model, not the uncompressed Qwen base model).

## Measured on the test machine

Single-run `mackani bench` defaults (`512` tokens/task, greedy decoding, short `28–64`-token prefill prompts) on an idle base Apple M5 MacBook (`24 GB`, macOS 27):

| Task | Tokens/s with draft (default) | Tokens/s without draft |
| --- | ---: | ---: |
| Prose | 9.5 | 5.6 |
| Code | 11.2 | 5.8 |
| Structured output | 10.6 | 5.8 |
| Thinking | 10.1 | 5.7 |

| Metric | Default configuration |
| --- | --- |
| Model load time | 18 s |
| Short-prompt prefill | 15 to 21 tokens/s |
| Perplexity on upstream windows (`2.075937` ref) | 2.075687 |

## Known limits

- Tested on one machine (base M5, 24 GB) and one model (`speed`) only.
- Single-concurrency inference; concurrent HTTP requests queue within bounded server limits.
- Text-only inference (no image inputs); forced `tool_choice`, `logprobs`, and `n > 1` are rejected.
- Long-context prefill is compute-heavy and slow.

## Documentation

| Path / Crate | Scope |
| --- | --- |
| [BUILDING.md](BUILDING.md) / [CONTRIBUTING.md](CONTRIBUTING.md) / [SECURITY.md](SECURITY.md) | Build & CI checks, bit-identity contribution rules, and security boundaries |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) / [docs/DESIGN_NOTES.md](docs/DESIGN_NOTES.md) | Execution pipeline, cache accounting, numerical contracts, and verification commands |
| [docs/spec/](docs/spec/) | Clean-room behaviour specification derived from YASAKANI `758ef28` |
| `crates/mackani-format` | `.yskn` container header, descriptor, payload, and sign stream reader |
| `crates/mackani-ref` | Independent scalar reference implementation defining exact output bits |
| `crates/mackani-engine` | Memory-mapped weights, Metal projection shaders, NEON stages, and thread pool |
| `crates/mackani-text` | Tokenizer, Jinja chat templates, streaming reasoning, and tool-call parser |
| [`crates/mackani-cli`](crates/mackani-cli/README.md) / [`app/`](app/README.md) | `mackani` CLI & OpenAI-compatible HTTP server, plus native SwiftUI macOS app |

## Licence

Copyright 2026 [TKY-27](https://github.com/TKY-27). Licensed under the Apache License 2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for software and model attributions.
