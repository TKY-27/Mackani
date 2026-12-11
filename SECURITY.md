# Security Policy

## Scope and Server Boundaries

Mackani memory-maps local `.yskn` model files read-only and serves a single-user local HTTP API. Issues in the Rust container reader, inference engine, CLI, HTTP server, or native macOS app are in scope.

- **Bind and authentication**: `mackani serve` binds to `127.0.0.1` by default and refuses non-loopback binds without an API key (`MACKANI_API_KEY` or `--api-key`; `/health` remains unauthenticated). Prefer `MACKANI_API_KEY` over `--api-key` so secrets do not appear in process argument listings.
- **Origin checks**: On loopback binds, the server validates `Host` against the bound local authority and checks `Origin` and `Sec-Fetch-Site` on `POST` requests to block cross-site browser access. Keyed non-loopback binds bypass browser-origin checks and enforce bearer-key authentication instead.
- **Resource bounds**: Request bodies, JSON depth/value counts, rendered prompt sizes, concurrent connections, pending memory, queue wait times, and streaming backpressure are strictly bounded, and only one inference request executes at a time; see [`crates/mackani-cli/README.md#security-and-transport-limits`](crates/mackani-cli/README.md#security-and-transport-limits). If the engine thread panics, the server exits immediately.
- **Native app & file safety**: `Mackani.app` spawns its bundled server on an ephemeral loopback port with a fresh per-launch `MACKANI_API_KEY` and opens only `http`/`https` links from assistant replies. Only load model files from trusted sources, and never modify or replace mapped files while Mackani is running.

## Non-Goals

Mackani targets single-user local operation. Multi-tenant isolation, user accounts, built-in TLS, and direct exposure to the public internet are explicitly out of scope.

## Reporting a Vulnerability

Use GitHub Private Vulnerability Reporting at [`TKY-27/Mackani/security/advisories/new`](https://github.com/TKY-27/Mackani/security/advisories/new). Never post exploit details or credentials in public issues. Include the affected version, model configuration (if relevant), minimal reproduction steps, and impact assessment; acknowledgement and fix timelines are best-effort.
