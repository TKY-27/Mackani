# Mackani

[English](README.md) | 日本語

[YASAKANI](https://github.com/yasakani-dev/yasakani) を Apple Silicon 向けに Rust でフルスクラッチ実装した非公式ポートです（`v0.1.0`）。

[macOS 版をダウンロード](https://github.com/TKY-27/Mackani/releases/latest)

YASAKANI は Windows および NVIDIA RTX 5090 単機向けに設計された Apache-2.0 のローカル LLM 推論エンジンで、圧縮済みの `.yskn` ファイルから Qwen3.8-27B を実行します。Mackani は公開されている同一のモデルディレクトリを macOS 上でそのまま読み込み、圧縮射影演算を Metal、それ以外の全ステージを NEON と CPU スレッドプールで実行します。上流エンジンのソースコードはコピーせず、上流コミット `758ef28` の挙動を記述した [仕様書](docs/spec/) に基づいて実装しています。

モデルファイルおよび `.yskn` コンテナ形式は YASAKANI 開発陣の著作物であり、モデルとエンジンの公開に深く感謝いたします。Mackani は YASAKANI 開発陣、Qwen チーム、その他いかなる組織とも提携関係になく、公認・推奨を受けたものではありません。

> **検証範囲**: 実機検証はベース構成の Apple M5 MacBook 1台（高性能4コア + 高効率6コア CPU、10コア GPU、24 GB ユニファイドメモリ、macOS 27）および `speed` モデルのみで実施しています。他の Apple Silicon 搭載 Mac でも実行時の機能検出とフォールバックで動作する設計ですが、実機未検証であり、チューニング定数も M5 専用です。他エンジンとの性能比較は行っていません。

## 動作要件

- Apple Silicon 搭載 Mac（**macOS 26 以降**）
- 別途取得する YASAKANI 公開モデルディレクトリ
- ソースビルド時: Rust および Xcode Command Line Tools（詳細は [BUILDING.md](BUILDING.md) を参照）

既定構成（コンテキスト長 `32,768` トークン・`Kv5` キャッシュ・ニューラルドラフトモデル有効）の推定必要メモリは **19.03 GiB** です。起動時に物理メモリ容量を超える構成は拒否され、搭載メモリに収まる代替オプションが提示されます。`mackani info` を使えば重みをロードせずに必要メモリ見積もりを確認できます。同計算式上、16 GB 搭載機では `--draft none --ctx 16384` が収まります（16 GB 実機では未検証。計算上のアドミッション見積もりであり、ピーク RSS の実測値ではありません）。

## モデルの取得

検証済みの [`Qwen3.8-27B-YASAKANI-speed`](https://huggingface.co/yasakani-dev/Qwen3.8-27B-YASAKANI-speed)（全体で約 12 GB: 本体 `qwen38_27b_speed.yskn` が `10.31 GB`、残りはドラフトモデルと補助ファイル）をダウンロードします。

```sh
hf download yasakani-dev/Qwen3.8-27B-YASAKANI-speed --local-dir ~/models/qwen38-speed
```

ディレクトリ内の全ファイルを保持してください。実行中は読み取り専用でメモリマップ（`mmap`）するため、ファイルを変更・削除しないでください。[`Qwen3.8-27B-YASAKANI-quality`](https://huggingface.co/yasakani-dev/Qwen3.8-27B-YASAKANI-quality) は未検証です。

## ビルドと動作確認

```sh
cargo build --release -p mackani
./target/release/mackani info --model-dir ~/models/qwen38-speed
./target/release/mackani selfcheck --model-dir ~/models/qwen38-speed
```

- 生成バイナリは `target/release/mackani` です。
- `info` は重みをロードせず、モデル構成・ハードウェア・メモリ見積もりを表示します。
- `selfcheck` は `selfcheck.json` に記録された上流のトークン列との完全一致を検証します（所要約 30 秒）。
- `info` 以外のサブコマンドはモデルをロードします（約 18 秒、24 GB 機のメモリ大半を使用）。複数プロセスの同時実行は避けてください。

## ターミナルチャット

```sh
./target/release/mackani chat --model-dir ~/models/qwen38-speed
```

既定で推論過程（Thinking）が有効です（`--no-think` で無効化、`--max-tokens` で最大出力トークン数、`--temperature` でサンプリング温度を指定）。`/exit` で終了します。

## ローカル HTTP API

```sh
./target/release/mackani serve --model-dir ~/models/qwen38-speed
```

既定で `http://127.0.0.1:8765`（ループバックのみ）で待ち受けます（`--port` で変更可能。ループバック以外へのバインドには `--api-key` または `MACKANI_API_KEY` による Bearer 認証が必須）。`GET /health` はロード中に `503`、準備完了後に `200` を返し、`/v1/models` および OpenAI 互換の `/v1/chat/completions` は SSE ストリーミング・使用トークン数・推論過程（`reasoning_content`、`"enable_thinking": false` で省略可）・関数ツール呼び出しに対応しています。

```sh
curl -N http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"Explain how a hash table works."}],"stream":true,"stream_options":{"include_usage":true}}'
```

全オプションと通信制限の詳細は [CLI・HTTP リファレンス](crates/mackani-cli/README.md) および [SECURITY.md](SECURITY.md) を参照してください。

## macOS ネイティブアプリ

[GitHub Releases](https://github.com/TKY-27/Mackani/releases/latest) から ZIP を取得して展開し、`Mackani.app` を `/Applications` へ配置します。SwiftUI 製のネイティブアプリが同梱サーバープロセスの起動・終了を自動管理します。初回起動時に **Choose Model Folder** からモデルディレクトリを選択してください（後から設定画面で変更可能）。

配布アプリはアドホック署名のみで公証（Notarization）は未実施です。初回起動がブロックされた場合は [Apple サポート手順](https://support.apple.com/ja-jp/102445) を、ソースからビルドする場合は [BUILDING.md](BUILDING.md#native-app) を参照してください。

![Mackani のライト表示](app/docs/screenshot-light.png)

[ダーク表示](app/docs/screenshot-dark.png)

## ベンチマークと数値一致検証

```sh
./target/release/mackani bench --model-dir ~/models/qwen38-speed
./target/release/mackani bench --model-dir ~/models/qwen38-speed --draft none
```

文章生成・コード生成・構造化出力・推論（Thinking）の4タスクを計測します（1つ目は既定のドラフトモデル有効、2つ目はドラフト無効、`--n` で生成トークン数、`--json FILE` で JSON 保存）。ドラフトモデルによる投機的デコーディングはロスレスであり、生成トークン列を一切変化させません。

すべての高速カーネルはテストスイート上でスカラー参照実装（`mackani-ref`）とビット単位で一致します。上流の固定評価テキストに対する既定キャッシュ（`Kv5`）の参照パープレキシティ `2.075937` を誤差 `0.001` 以内で再現し、`selfcheck` の出力トークン列も上流の記録と完全一致します（圧縮済み `.yskn` モデルに対する一致検証であり、圧縮前の元 Qwen モデルとの一致を示すものではありません）。

## 実機測定値

アイドル状態のベース Apple M5 MacBook（`24 GB`、macOS 27）上で `mackani bench` を既定設定（各タスク `512` トークン、greedy デコーディング、短文プロンプト `28〜64` トークンのプリフィル）で単回実行した結果です。

| タスク | ドラフト有効（既定） [tokens/s] | ドラフト無効 [tokens/s] |
| --- | ---: | ---: |
| 文章生成（Prose） | 9.5 | 5.6 |
| コード生成（Code） | 11.2 | 5.8 |
| 構造化出力（Structured output） | 10.6 | 5.8 |
| 推論（Thinking） | 10.1 | 5.7 |

| 指標 | 既定構成での実測値 |
| --- | --- |
| モデルロード時間 | 18 秒 |
| 短文プリフィル速度 | 15〜21 tokens/s |
| 上流固定テキストでのパープレキシティ（参照値 `2.075937`） | 2.075687 |

## 既知の制限事項

- 実機検証はベース M5 MacBook（24 GB）と `speed` モデルの組み合わせのみです。
- 推論の同時実行数は `1` です（並行 HTTP リクエストはサーバーのキュー上限内で待機します）。
- テキスト入力専用であり、画像入力には非対応です。
- `tool_choice` の強制関数指定、`logprobs`、`n > 1` は拒否されます。
- 長大なコンテキストのプリフィルには時間を要します。

## ドキュメントとクレート構成

| パス / クレート | 役割 |
| --- | --- |
| [BUILDING.md](BUILDING.md) / [CONTRIBUTING.md](CONTRIBUTING.md) / [SECURITY.md](SECURITY.md) | ビルド・CI 検証手順、ビット一致ルール、セキュリティ境界 |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) / [docs/DESIGN_NOTES.md](docs/DESIGN_NOTES.md) | 推論パイプライン、キャッシュ計算、数値契約、実モデル検証コマンド |
| [docs/spec/](docs/spec/) | YASAKANI コミット `758ef28` から導出した動作仕様書 |
| `crates/mackani-format` | `.yskn` ヘッダ・テンソル記述子・ペイロード・符号ストリームの検証と読み込み |
| `crates/mackani-ref` | ビット単位の数値仕様を定義する独立スカラー参照実装 |
| `crates/mackani-engine` | `mmap` 重み管理、Metal 圧縮射影シェーダ、NEON 高速ステージ、CPU スレッドプール |
| `crates/mackani-text` | トークナイザ、Jinja チャットテンプレート、推論過程・ツール呼び出しの逐次パーサ |
| [`crates/mackani-cli`](crates/mackani-cli/README.md) / [`app/`](app/README.md) | `mackani` CLI・OpenAI 互換 HTTP サーバーおよび SwiftUI 製 macOS アプリ |

## ライセンス

Copyright 2026 [TKY-27](https://github.com/TKY-27). Apache License 2.0 で提供されます。ソフトウェアおよびモデルの権利帰属については [LICENSE](LICENSE)、[NOTICE](NOTICE)、[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
