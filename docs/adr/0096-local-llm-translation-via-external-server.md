# 0096. ローカル LLM 翻訳の推論は、別プロセスの llama-server に HTTP で任せる

- Status: Accepted
- Date: 2026-12-06
- 効力: 既定
- Related: [spec](../superpowers/specs/2026-12-06-translation-plamo-local-llm-design.md), [0043](0043-obs-websocket-client-in-house.md), [0078](0078-torch-free-device-resolution.md), [0085](0085-gate-runtime-weight-on-outcome.md), [0087](0087-weight-guarded-by-measurement-not-named-bans.md), [0097](0097-translation-backend-dedicated-to-plamo-contract.md)

## Context

翻訳の API 使用料を無くすために、翻訳特化 LLM の PLaMo 3 Translate を手元の GPU で動かす。モデルをどこで推論するかを決める必要がある。

働いている力:

- ランタイムは torch-free であり([0078](0078-torch-free-device-resolution.md))、torch が venv に入ると `ctranslate2` 経由で文字起こしワーカーまで 477MB / 3.2s 重くなる。PLaMo の公式な Python 実行経路は transformers + torch である。
- 重量は計測パスで守られている([0085](0085-gate-runtime-weight-on-outcome.md) / [0087](0087-weight-guarded-by-measurement-not-named-bans.md))。翻訳ワーカーのプロセスにモデル推論を載せれば、その重さは翻訳を使う全パイプラインが払う。
- 配布形式に PFN 公式の GGUF があり、素の llama.cpp の `llama-server` が OpenAI 互換の Chat Completions API で翻訳を返す。
- 翻訳に使う GPU は、翻訳ワーカーと同じマシンにあるとは限らない (GPU の付け替えで構成が変わる)。
- 実行環境は Windows / Python 3.14 のみ。

## Decision

モデル推論は vspeech のプロセスに入れない。利用者が別途立てた `llama-server` に、翻訳ワーカーが HTTP (Chat Completions API) で翻訳を依頼する。クライアントは既にコア依存の `httpx` で書き、依存を追加しない。

サーバーの起動・停止・監視は vspeech の責務にしない。繋がらなければ起動時に fail-loud で止まる ([0038](0038-worker-config-preflight-fail-loud.md) と同じ姿勢)。

## Alternatives rejected

- **transformers + torch でプロセス内推論** — torch が venv に入り、[0078](0078-torch-free-device-resolution.md) / [0080](0080-torch-free-rvc-runtime.md) で外した重量が全ワーカーに戻る。重量ゲートが落ちる。
- **`llama-cpp-python` でプロセス内推論** — 新しい extra とネイティブ依存が増え、cp314 + Windows + CUDA の配布 wheel が当てにできず自前ビルドになりうる。推論の重さが翻訳の計測パスに乗る。翻訳用 GPU が別マシンにある構成を取れない。
- **vspeech が `llama-server` を子プロセスとして起動・管理する** — 子プロセスの寿命・ポート・異常終了の扱いを自前で持つことになる。別マシンのサーバーは管理できないので、結局「外のサーバーに繋ぐ」経路も要る。外部接続の上に後から足せるので、最初からは抱えない。
- **`ctranslate2` (既存のコア依存) で動かす** — PLaMo のアーキテクチャの変換器が無い。

## Consequences

- 追加依存ゼロ。翻訳ワーカーのプロセスにモデルの重さが乗らない。
- サーバーの URL を変えるだけで、同一マシン・別マシンのどちらの GPU も使える。
- OBS・VOICEVOX と同じく「先に外のプロセスを立てておく」運用手順が 1 つ増える。サーバーが落ちている間、翻訳は出ない。
- llama.cpp のビルドとモデルファイルの版は、このリポジトリの lock の外にある。再現性は `config.toml.example` の手順に書いた版で担保するしかない。
- LAN 越しに使う場合、サーバーの待ち受けアドレスとファイアウォールは利用者の設定になる。`llama-server` の API は既定で無認証である。
