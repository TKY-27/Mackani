# Building Mackani

## Prerequisites

- Apple Silicon Mac running **macOS 26 or later**
- Stable Rust via `rustup` ([`rust-toolchain.toml`](rust-toolchain.toml) enables `rustfmt` and `clippy`)
- Xcode command line tools (Metal shader compiler and Swift **6.2** for the native app)

Only a base Apple M5 MacBook (`24 GB`, macOS 27) has been tested; see [README.md](README.md) for model download, memory admission estimates, and untested configurations, or [GitHub Releases](https://github.com/TKY-27/Mackani/releases/latest) for prebuilt binaries.

## Command-line binary

From the repository root:

```sh
cargo build --release -p mackani
```

Produces `target/release/mackani`.

## Native app

After building `target/release/mackani`, run from the repository root:

```sh
./app/build-app.sh
open app/build/Mackani.app
```

`build-app.sh` compiles the Swift package in release mode, embeds the `mackani` binary inside `app/build/Mackani.app`, and applies an ad-hoc signature (unnotarized). See [`app/README.md`](app/README.md) for runtime behaviour and local storage paths.

## Tests

Run the Rust checks enforced by CI (macOS 26 Apple Silicon runner with `CARGO_PROFILE_DEV_DEBUG=0` and `CARGO_PROFILE_TEST_DEBUG=0`; `dev` retains assertions and overflow checks with optimization):

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Run the Swift app tests:

```sh
cd app && swift test
```

Set `MACKANI_MODEL_DIR` to a published model directory to enable real-weight Rust integration checks; without it, model-dependent tests report a skip and do not prove real-model parity.

## Before changing arithmetic

Rebuild in release mode and verify against the published model (keeping model files unmodified while mapped):

```sh
cargo build --release -p mackani
./target/release/mackani info --model-dir ~/models/qwen38-speed
./target/release/mackani selfcheck --model-dir ~/models/qwen38-speed
```

In addition to `selfcheck` and workspace tests, run the bit-for-bit `mackani-ref` comparison and scoring examples documented in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Synthetic fixtures alone do not establish parity on published weights.
