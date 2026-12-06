# 0098. 翻訳のバックエンドを `worker_type` で分け、選ばれなかった側のクライアントを import しない

- Status: Accepted
- Date: 2026-12-06
- 効力: 既定
- Related: [spec](../superpowers/specs/2026-12-06-translation-plamo-local-llm-design.md), [0040](0040-subtitle-obs-backend-via-worker-type.md), [0085](0085-gate-runtime-weight-on-outcome.md), [0087](0087-weight-guarded-by-measurement-not-named-bans.md), [0096](0096-local-llm-translation-via-external-server.md)

## Context

翻訳ワーカーは Google Cloud Translate に直結しており、モジュールの先頭で `google.cloud.translate_v3` 一式を import している。文字起こし・TTS・字幕にある `worker_type` の切替が翻訳には無い。

ここに PLaMo バックエンド ([0096](0096-local-llm-translation-via-external-server.md)) を足す。PLaMo を選んだパイプラインは Google のクライアントを一切使わないが、同じモジュールに実装を足すだけでは、使わない Google のクライアントスタックの import 代を払い続ける。重量は計測パスで守る方針であり ([0085](0085-gate-runtime-weight-on-outcome.md) / [0087](0087-weight-guarded-by-measurement-not-named-bans.md))、字幕は同じ理由でバックエンドを別モジュールに分けている ([0040](0040-subtitle-obs-backend-via-worker-type.md))。

## Decision

- `[translation]` に `worker_type` を足す。値は `GCP` と `PLAMO`、既定は `GCP` (既存の設定ファイルは無変更で従来どおり動く)。
- バックエンドは別モジュールに分け、ディスパッチャはどちらもモジュール先頭では import しない。選ばれた側だけが実行時に import される。
- 複数チャンクを待ち合わせて 1 文にまとめる処理はバックエンド共通の 1 箇所に置く。
- 重量ゲートの計測パスは、バックエンドごとに 1 本ずつ持つ。
- 起動時検査は、選ばれたバックエンドの設定だけを見る。`reload` の依存セクションには両方のバックエンドのセクションを並べる。`worker_type` 自体が `reload` で変わりうるため、選ばれていない側のセクションの変更も拾う必要がある。

## Alternatives rejected

- **既存モジュールに PLaMo の分岐を足すだけにする** — PLaMo のパイプラインが Google のクライアントスタックを読み込み続ける。「PLaMo を選べば Google と無関係に動く」が認証情報の面でしか成り立たず、重量の面では嘘になる。
- **待ち合わせ処理をバックエンドごとに複製する** — 同じ挙動を 2 箇所で保守することになり、片方だけ直される。
- **`worker_type` を置かず、`[plamo]` セクションの有無でバックエンドを決める** — 他の 3 ワーカーと切替の作法が揃わず、設定を読んでもどちらが動くか分からない。
- **既定を `PLAMO` にする** — 既存の設定ファイルが、サーバーを立てていない状態で起動に失敗するようになる。

## Consequences

- PLaMo のパイプラインは Google のクライアントを読み込まず、Google のパイプラインは PLaMo のクライアントを読み込まない。それぞれが計測パスで固定される。
- 既存の `translation` 計測パスは Google 側のモジュールを指すように変わり、ベースラインの再記録が要る (差分は読んでから受け入れる)。
- 3 つ目のバックエンドを足す場所が決まる。
- Google 側のコードは移動するので、その履歴は `git log --follow` で追うことになる。
