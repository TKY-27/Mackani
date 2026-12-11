# Contributing to Mackani

## Numerical Contract

Every fast execution path must match the independent scalar reference in `mackani-ref` **bit for bit**. Any change that alters output bits is a bug unless required by upstream's specified behaviour in [`docs/spec/`](docs/spec/). Keep `mackani-ref` independent of optimized kernels; performance never justifies diverging output.

- **Behaviour fixes**: Cite the corresponding upstream evidence in [`docs/spec/`](docs/spec/) and add an independent regression test.
- **Fast-path changes**: Verify bit identity against `mackani-ref` across all affected inputs, thread counts, and backends.

## Required Checks and Style

Run `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace` (plus `cd app && swift test` when touching `app/`; see [BUILDING.md](BUILDING.md)). For arithmetic or execution changes, also run real-model `selfcheck` and the verification examples in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), explicitly noting which model-dependent checks ran and which were skipped.

Keep changes minimal and aligned with surrounding Rust or Swift conventions. Document *why* non-obvious invariants exist.

## Reporting Incorrect Output

Open an issue at [`TKY-27/Mackani`](https://github.com/TKY-27/Mackani/issues) with:

- Model repository and file set used
- Exact CLI invocation, flags, input prompt, expected output, and observed output
- Output of `./target/release/mackani info --model-dir <MODEL_DIR>`
- Pass/fail result of `./target/release/mackani selfcheck --model-dir <MODEL_DIR>`

Strip API keys, private prompts, and personal paths before posting. Report security vulnerabilities privately per [SECURITY.md](SECURITY.md). Questions about `.yskn` conversion or upstream weights belong at [YASAKANI upstream](https://github.com/yasakani-dev/yasakani); bugs in Mackani's reader or engine belong here.

All contributions must be licensable under the project's Apache License 2.0 ([LICENSE](LICENSE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
