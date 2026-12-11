# Mackani for Mac

Native SwiftUI macOS chat client for a bundled local `mackani serve` child process (Apple Silicon, **macOS 26+**).

![Mackani in the light appearance](docs/screenshot-light.png)

## Install

Download the ZIP archive from [GitHub Releases](https://github.com/TKY-27/Mackani/releases/latest), move `Mackani.app` to `/Applications`, and click **Choose Model Folder** on first launch to select your [downloaded model directory](../README.md#get-the-model).

`Mackani.app` is ad-hoc signed and unnotarized; if Gatekeeper blocks first launch, follow [Apple's guide for opening unnotarized apps](https://support.apple.com/en-us/102445).

## Build

```sh
cargo build --release -p mackani   # from repository root
cd app
./build-app.sh                     # optional: ./build-app.sh /path/to/mackani
open build/Mackani.app
```

`build-app.sh` runs `swift build -c release`, copies the `mackani` binary (or `MACKANI_SERVER_BINARY`) into `build/Mackani.app/Contents/MacOS/mackani`, and ad-hoc signs the bundle. Open in Xcode via `open Package.swift`; run unit tests with `swift test`.

## Process Lifecycle and Local Storage

- **Bundled server**: Launches `mackani serve --model-dir FOLDER --port PORT --exit-when-stdin-closes` on an ephemeral loopback port with a fresh per-launch `MACKANI_API_KEY` and a parent-owned `stdin` pipe so the server terminates automatically if the app quits or crashes. Switching model folders cleanly stops the active server before spawning a replacement. Model loading takes ~10–40 s; startup failures surface the server's diagnostic tail.
- **Storage**: Conversations are stored as per-chat JSON files under `~/Library/Application Support/Mackani/`; preferences (model folder, thinking toggle) use the `io.github.tky-27.mackani` `UserDefaults` domain.
- **Shortcuts**: `Return` send, `Shift-Return` newline, `⌘N` new chat, `⌘.` stop generation, `⌘,` Settings.
