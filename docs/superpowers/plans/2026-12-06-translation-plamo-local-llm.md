# 翻訳のローカル LLM バックエンド (PLaMo 3 Translate) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development（推奨）
> または superpowers:executing-plans。実行の規律は implementer-led-execution に従う。

ADR: [0096](../../adr/0096-local-llm-translation-via-external-server.md) (Proposed / 既定),
     [0097](../../adr/0097-translation-backend-dedicated-to-plamo-contract.md) (Proposed / 既定),
     [0098](../../adr/0098-translation-backends-split-by-worker-type.md) (Proposed / 既定)

Spec: [2026-12-06-translation-plamo-local-llm-design.md](../specs/2026-12-06-translation-plamo-local-llm-design.md)

**Goal:** 翻訳ワーカーに、外部の `llama-server` 上の PLaMo 3 Translate へ HTTP で依頼するバックエンドを足し、`worker_type` で Google と切り替えられるようにする。

**Architecture:** 翻訳ワーカーを字幕 (ADR-0040) と同じ「ディスパッチャ + バックエンド別モジュール」に分ける。チャンクの待ち合わせはバックエンド共通の 1 箇所に置き、各バックエンドは「まとまったテキストを訳す」部分だけを持つ。PLaMo 側は `httpx` で Chat Completions API を叩く。

**Tech Stack:** Python 3.14 / asyncio / httpx (既存コア依存) / pydantic v2 / pytest (asyncio_mode=auto)

## Global Constraints

- 追加の Python 依存を入れない。`pyproject.toml` の依存表と `uv.lock` は変えない。
- `[translation].worker_type` の値は `GCP` / `PLAMO`、既定は `GCP`。未指定の既存設定は従来どおり動く。
- PLaMo へのリクエストは `POST {base_url}/v1/chat/completions`。本文は `model`、`messages` (原文を入れた `user` 1 件)、`chat_template_kwargs`、`temperature: 0`、`max_tokens`、`stop: ["<|plamo:tag|>", "<|plamo:bos|>"]`。訳文は `choices[0].message.content`。
- `chat_template_kwargs` のキーは `target_lang` / `source_lang` / `form`。値が無いキーは送らない (空文字や null を送らない)。`form` の値は `plain` / `polite`。
- 経路の言語コードは変換せずそのまま渡す。
- サーバーの生存確認は `GET {base_url}/health`。
- `stop` トークンと `temperature` は設定に出さない。
- コメントと docstring は英語、ログ・例外メッセージ・`description=` は日本語 (ADR-0064)。
- import は 1 行 1 つ。pydantic は v2 API のみ。
- テストは `tests/` がパッケージ木の鏡像 (ADR-0088)。テストモジュールは、対象モジュールが import していないものをモジュール先頭で import しない。
- テストは実ネットワークにも実サーバーにも繋がない。
- `tests/runtime_startup_baseline.json` は手で編集しない。再記録は `uv run poe runtime-baseline --update --runs 10` で行い、差分を読んでから受け入れる。
- 開発機は配信中の可能性がある。テストは対象ファイルを `-n0` または `-n 4` で回し、全体実行と baseline 再記録はまとめて終盤に行う。GPU は使わない。

## Implementer Authority

この plan が拘束するのは 3 つだけ: **公開契約**（各 task の「契約」欄の名前・型・方向）、
**Global Constraints の逐語値**、**各 task の受入基準**。

それ以外 — 内部設計、関数・ファイルの分割、命名、アルゴリズム、テストの設計と粒度、
エラー処理の形、依存の使い方 — はすべて実装者が決める。plan に書かれていない実装を
選んだことは逸脱ではない。

この plan が参照する ADR のうち、実装者を拘束するのは **効力: 制約** のものだけ。**既定** と
**便宜** は「なぜ今こうなっているか」の記録であって、守る義務はない。より良い方法があれば
変えてよい。変えたら report の逸脱1行に書く。

plan の記述より良い方法を見つけたら、良い方を採る。plan は使い捨てなので書き換えない。
その選択が adr-writing の基準に当たるならトリガ2 で ADR を起票する。

停止して人間に確認するのは、上の 3 つのいずれかを**変える必要がある**と判断したときだけ。

---

### Task 1: 設定スキーマ

**目的:** バックエンドの選択と PLaMo の接続設定を `Config` に足す。

**範囲:** `vspeech/config.py` (CRLF のファイル。行末を変えない)、`tests/config/`。

**契約**
- Produces:
  - `vspeech.config.TranslationWorkerType` — `Enum`、メンバ `GCP = "GCP"` / `PLAMO = "PLAMO"`。
  - `TranslationConfig.worker_type: TranslationWorkerType`、既定 `GCP`。
  - `vspeech.config.PlamoConfig` と `Config.plamo: PlamoConfig`。フィールド:
    `base_url: str = "http://127.0.0.1:8000"`、`model: str = "plamo-3-translate"`、
    `form: PlamoForm | None = None` (`PlamoForm` は値 `plain` / `polite` の Enum)、
    `request_timeout: float = 10.0`、`max_retry_count: int = 2`、`retry_delay_sec: float = 0.5`、
    `max_tokens: int = 512`。

**受入基準**
- [ ] `[translation]` に `worker_type` が無い設定を読むと `GCP` になる。
- [ ] `worker_type = "PLAMO"` と `[plamo]` の各キーを書いた TOML が読める。`[plamo]` を省くと上の既定値になる。
- [ ] `form` に `plain` / `polite` 以外を書くと検証エラーになる。
- [ ] `request_timeout` と `max_tokens` は 0 以下を、`max_retry_count` と `retry_delay_sec` は負を拒否する。
- [ ] `git diff --stat vspeech/config.py` の変更行数が追加分相当に収まる (全行書き換えになっていない)。

**検証**
`uv run pytest tests/config -n0` が通る。`uv run ty check` が通る。

**コミット単位:** 設定スキーマとそのテストで 1 コミット。

---

### Task 2: ディスパッチャ化と Google バックエンドの分離

**目的:** 挙動を変えずに、翻訳ワーカーを「ディスパッチャ + 共通の待ち合わせ + Google バックエンド」に分ける。

**範囲:** `vspeech/worker/` (翻訳関連)、`tests/worker/`。

**契約**
- Consumes: `TranslationWorkerType`、`TranslationConfig.worker_type` (Task 1)。
- Produces:
  - `vspeech.worker.translation.create_translation_task(tg, context)` — 名前・引数・戻り値は現状のまま (`vspeech/main.py` が呼ぶ)。
  - `vspeech.worker.translation` はモジュール先頭で Google のクライアントも `httpx` も import しない。
  - Google バックエンドは `vspeech.worker.translation_gcp` に置く。
  - バックエンド共通の待ち合わせ: 「同じ翻訳元・翻訳先のチャンクを 1 つにまとめた単位」を各バックエンドへ渡す。Task 3 はこの単位 (原文テキスト・翻訳元コード・翻訳先コード・元の `WorkerInput`) を受け取って訳文を返す形で接続する。受け渡しの具体的な型と名前は本 task の実装者が決め、report に記す。

**受入基準**
- [ ] `worker_type = GCP` での翻訳の挙動 (待ち合わせ、再試行、`BadRequest` は再試行しない、失敗時はログして継続、HTML エンティティの復元、telemetry の `translation` タイマー) が分離前と同じである。
- [ ] 待ち合わせの実装がリポジトリに 1 箇所しか無い。
- [ ] `vspeech.worker.translation` を import しただけのプロセスで、`google.cloud.translate_v3` と `httpx` がロードされていない。
- [ ] `reload` で `translation` セクションが変わると、ワーカーが新しい `worker_type` で作り直される。
- [ ] 既存の `tests/worker/test_translation.py` のテストが、対象モジュールの移動に追随したうえで全て通る。

**検証**
`uv run pytest tests/worker -n 4 -k transl` が通る。`uv run ty check` と `uv run ruff check .` が通る。

**コミット単位:** 分離とテストの追随で 1 コミット (挙動変更なし)。

---

### Task 3: PLaMo バックエンド

**目的:** `worker_type = PLAMO` で、`llama-server` に翻訳を依頼して訳文を後続へ流す。

**範囲:** `vspeech/worker/` (新しいバックエンドモジュール `translation_plamo`)、`tests/worker/`。

**契約**
- Consumes: `PlamoConfig` (Task 1)、Task 2 が定めた待ち合わせ単位とディスパッチャ。
- Produces: `vspeech.worker.translation_plamo` — ディスパッチャが `PLAMO` のときだけ import するモジュール。Google のクライアントを import しない。

**受入基準**
- [ ] 送信するリクエストが Global Constraints の形に一致する (URL、本文の各キー、`stop` の 2 トークン、`temperature` 0)。
- [ ] 経路の `t=` が `target_lang` に、`s=` が `source_lang` にそのまま入る。`s=` が無いとき `source_lang` キーは送られない。`t=` が無いとき `target_lang` キーは送られない。
- [ ] `plamo.form` を設定すると `form` が送られ、未設定なら送られない。
- [ ] 訳文は前後の空白を除いて `WorkerOutput.text` に入り、元の入力の `followings` を引き継ぐ。訳文に `<|plamo:` で始まる制御トークンが残っていたら、その位置以降を捨てる。
- [ ] 訳文が空 (空白のみを含む) のときは後続へ流さず、ログに残す。
- [ ] 起動時に `GET /health` が成功しなければ、`worker_startup("translation")` の中で失敗し、メッセージに `base_url` が含まれる。
- [ ] 起動時に、実際の翻訳リクエストを 1 回空打ちする (初回リクエストの遅さを最初の発話に負わせない)。空打ちの失敗は起動失敗として扱う。
- [ ] タイムアウト・接続エラー・HTTP 5xx は `max_retry_count` 回まで `retry_delay_sec` 間隔で再試行し、再試行のたびに WARNING を 1 行出す。尽きたらその発話を諦めて例外をログに残し、次の発話を処理し続ける。
- [ ] HTTP 4xx は再試行せず、その発話を諦めてログに残し、次の発話を処理し続ける。
- [ ] 1 件ごとに telemetry の `translation` タイマーが `trace_id` 付きで記録される。
- [ ] HTTP クライアントはワーカーの作り直し・終了時に閉じられる。
- [ ] 待ち合わせの挙動は Google バックエンドと同じ共通実装を通る。

**検証**
`uv run pytest tests/worker -n 4 -k transl` が通る。テストは `httpx` のモック用 transport を使い、実ソケットを開かない。`uv run ty check` と `uv run ruff check .` が通る。

**コミット単位:** PLaMo バックエンドとそのテストで 1 コミット。

---

### Task 4: 起動時検査と reload の依存

**目的:** 選ばれたバックエンドに必要な設定だけを起動時に検査し、`reload` が正しいセクションに反応するようにする。

**範囲:** `vspeech/preflight.py`、翻訳ワーカーの登録箇所、`tests/test_preflight.py`、`tests/worker/`。

**契約**
- Consumes: `TranslationWorkerType`、`PlamoConfig` (Task 1)。
- Produces: なし。

**受入基準**
- [ ] `worker_type = PLAMO` で GCP の認証情報が未設定でも、起動時検査は翻訳について問題を報告しない。
- [ ] `worker_type = GCP` の検査結果は変更前と同じである。
- [ ] `worker_type = PLAMO` で `plamo.base_url` が `http://` / `https://` で始まらない、または空のとき、フィールド名 `plamo.base_url` 付きの問題が報告される。`plamo.model` が空のときも同様に `plamo.model` 付きで報告される。
- [ ] 起動時検査はネットワークに触れない (サーバーの生存確認は Task 3 のワーカー起動時に行う)。
- [ ] `reload` で `plamo` セクションだけが変わったとき、翻訳ワーカーに `need_reload` が立つ。`gcp` セクションだけが変わったときも従来どおり立つ。

**検証**
`uv run pytest tests/test_preflight.py tests/worker -n 4 -k "transl or preflight"` が通る。

**コミット単位:** 検査と reload 依存で 1 コミット。

---

### Task 5: 重量ゲートの計測パス

**目的:** 両バックエンドが通るモジュール連鎖を計測対象にし、PLaMo 側が Google を読み込まないことを固定する。

**範囲:** `scripts/runtime_startup_baseline.py`、`tests/runtime_startup_baseline.json` (再記録のみ)、`tests/test_runtime_footprint.py` (必要な場合のみ)。

**契約**
- Consumes: Task 2 / Task 3 のモジュール (`vspeech.worker.translation`、`vspeech.worker.translation_gcp`、`vspeech.worker.translation_plamo`)。
- Produces: なし。

**受入基準**
- [ ] `MEASURED_PATHS` に Google バックエンドの連鎖と PLaMo バックエンドの連鎖が 1 本ずつあり、それぞれの `reaches` がその連鎖の読み込む重い依存 (Google 側は `google` と `grpc`、PLaMo 側は `httpx`) を名指ししている。
- [ ] 記録された PLaMo 側の連鎖のトップレベルモジュール集合に `google` が含まれない。
- [ ] 再記録した baseline の差分が、翻訳の計測パスの追加・付け替えだけで説明できる。それ以外の計測パスに説明のつかない変化があれば、受け入れずに原因を調べる。
- [ ] `uv run pytest tests/test_runtime_footprint.py -n0` が通る。

**検証**
`uv run poe runtime-baseline --update --runs 10` を実行し、`git diff tests/runtime_startup_baseline.json` を読む。その後 `uv run pytest tests/test_runtime_footprint.py -n0`。

**コミット単位:** 計測パスの変更と再記録した baseline で 1 コミット。コミットメッセージに差分の要約を書く。

---

### Task 6: 利用者向けドキュメント

**目的:** バックエンドの選び方とサーバーの立て方を、設定例とリポジトリの案内に書く。

**範囲:** `config.toml.example`、`CLAUDE.md`、`README.md` (翻訳に触れている箇所があれば)。

**契約**
- Consumes: Task 1 の設定名。
- Produces: なし。

**受入基準**
- [ ] `config.toml.example` に `[translation].worker_type` と `[plamo]` の全キーが、既定値と説明付きで載っている。
- [ ] 同ファイルに `llama-server` の起動例 (`--jinja --no-prefill-assistant --alias plamo-3-translate` を含む)、動作確認した llama.cpp の版 (b13024)、モデルの入手元、Ollama / LM Studio では使えないこと、言語コードは PLaMo のものを書くこと、PLaMo Community License への言及と URL がある。
- [ ] `config.toml.example` が `Config` として読める (既存の設定例テストがあれば通る)。
- [ ] `CLAUDE.md` の `worker_type` で分岐するワーカーの記述と Commands の節が、翻訳の `GCP` / `PLAMO` を含む内容に更新されている。

**検証**
`uv run pytest tests/config -n0` が通る。`uv run ruff format --check .` が通る。

**コミット単位:** ドキュメントで 1 コミット。

---

### Task 7: 全体検証と実機計測

**目的:** 全ゲートを通し、翻訳ホスト (`<TRANSLATION_HOST>`) で実際に動かして所要時間を記録する。

**範囲:** リポジトリ全体の検証、翻訳ホスト上での実走、ADR の Status。

**契約**
- Consumes: Task 1〜6 の全成果物。
- Produces: なし。

**受入基準**
- [ ] `uv run pytest` (全体)、`uv run ty check`、`uv run ruff check .`、`uv run ruff format --check .` が全て通る。終了コードをパイプ越しでなく直接確認する。
- [ ] 翻訳ホストで `llama-server` を立て、`worker_type = PLAMO` の設定で `python -m vspeech` を起動し、`vsctl ping` が通る。GCP の認証情報は設定に書かない。
- [ ] 翻訳ホストで `llama-server` を止めた状態では、同じ設定での起動が失敗し、メッセージに接続先が出る。
- [ ] 翻訳ホストへ gRPC で日本語テキストを送り、`t=en` と `t=ru` の訳文がそれぞれの言語で後続へ流れることをログで確認する。
- [ ] 20 件以上の日本語の発話テキストについて、翻訳 1 件あたりの所要時間の p50 / p95 を、2B と 8B のそれぞれで記録する。記録には GPU (その時点で翻訳ホストに付いているもの)、llama.cpp の版、量子化を併記する。
- [ ] 稼働中に `llama-server` を止めて再開し、止まっている間の発話は諦められ、再開後の発話は翻訳されることを確認する。
- [ ] 実装が裏づけた ADR (0096 / 0097 / 0098) の Status を `Accepted` にし、索引も揃える。裏づけられなかったものは昇格させず、理由を報告する。
- [ ] 計測値を ADR-0096 の Consequences ではなく、コミットメッセージと人間への報告に書く (Accepted の本文は書き換えない。Proposed のうちに Consequences へ入れるのは可)。

**検証**
上記コマンドの終了コードと、翻訳ホストのログ・telemetry の出力。

**コミット単位:** ADR の Status 更新で 1 コミット。
