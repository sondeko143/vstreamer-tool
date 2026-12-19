# Architecture Decision Records (ADR)

このディレクトリは VStreamer Tool の**アーキテクチャ決定記録**を保持する。ADR は 3-doc モデルの中央層を担う不変記録で、決定が覆るときは書き換えず、新しい ADR で supersede する。

- **spec**（薄・不変寄り / [`../superpowers/specs/`](../superpowers/specs)）: 問題・ゴール・非ゴール・受入基準の4節だけ。実装で解決すると陳腐化しにくい記述に絞る。
- **ADR**（不変 / このディレクトリ）: 決定と却下した代替案。同期し続けず、覆すときに新 ADR で supersede する。
- **plan**（使い捨て / [`../superpowers/plans/`](../superpowers/plans)）: 手順・影響ファイル・テスト。実装後すぐ陳腐化する前提で、参照・同期しない。

## 起票のしかた

1. 採番は `docs/adr/` 直下の既存最大番号 +1（4桁ゼロ埋め）。ファイル名は `NNNN-kebab-title.md`。
2. 本文は [`template.md`](template.md) に従う（Context / Decision / **Alternatives rejected（必須）** / Consequences + Status/Date/Related）。
3. Status は起票時 `Accepted`（提案段階なら `Proposed`）。
4. この索引表に 1 行追記する。
5. 覆すときは旧 ADR の Status を `Superseded by [ADR-NNNN]` にする 1 行だけ更新し、新 ADR を起こして Related に旧 ADR を書く（本文は書き換えない）。

## 索引

| ADR | 決定 | Status | 日付 |
|----:|------|--------|------|
| [0001](0001-upgrade-voicevox-core-0-16.md) | voicevox-core を 0.16.4 へ上げ pydantic v2 移行と分離する | Accepted | 2026-06-14 |
| [0002](0002-migrate-to-pydantic-v2-native.md) | Pydantic を v2 ネイティブへ全面移行する | Accepted | 2026-06-14 |
| [0003](0003-secretstr-json-via-field-serializer.md) | SecretStr の平文 JSON シリアライズに field_serializer を使う | Accepted | 2026-06-14 |
| [0004](0004-per-destination-sender-transport.md) | sender を宛先ごと並行・永続チャネル・有界キューに再構成する | Accepted | 2026-06-14 |
| [0005](0005-true-e2e-in-process-telemetry.md) | 真 E2E を wire 伝搬で測り消費はプロセス内自己集計に限定する | Accepted | 2026-06-23 |
| [0006](0006-clock-skew-threshold-warning.md) | クロック skew は自動同期せず閾値警告で検知する | Accepted | 2026-06-23 |
| [0007](0007-per-request-jsonl-telemetry.md) | 発話ごとテレメトリを 1レコード=1段・opt-in・耐障害で JSONL 追記する | Accepted | 2026-06-23 |
| [0008](0008-code-metrics-two-lens.md) | 複雑度を lizard+complexipy の2レンズで測り radon/MI/wily/SaaS を却下する | Accepted | 2026-06-24 |
| [0009](0009-code-metrics-advisory-only.md) | code-metrics は advisory 専用としゲートしない | Accepted | 2026-06-24 |
| [0010](0010-python-health-on-demand-skill.md) | 健全性ゲートを GitHub Actions でなく手元 on-demand skill にする | Accepted | 2026-06-24 |
| [0011](0011-python-health-triage-hybrid.md) | 健全性の修正はトリアージ型ハイブリッド（ruff の2種のみ自動）にする | Accepted | 2026-06-24 |
| [0012](0012-adopt-ty-type-checker.md) | 型チェッカに ty を採用し pyright を置換する | Accepted | 2026-06-24 |
| [0013](0013-skills-at-user-level.md) | 再利用スキルをユーザーレベル ~/.claude/skills に配置する | Superseded by [0014](0014-relocate-skills-to-project.md) | 2026-06-24 |
| [0014](0014-relocate-skills-to-project.md) | スキル資産をプロジェクトレベル（.claude/skills + scripts）へ移設する | Accepted | 2026-06-25 |
| [0015](0015-startup-profiler-py-spy.md) | 起動プロファイラに py-spy を spawn+--subprocesses+--idle で使う | Accepted | 2026-06-25 |
| [0016](0016-change-voice-decompose-seeded-golden.md) | change_voice を純粋ヘルパへ分解し seeded 厳密 golden で検証する | Accepted | 2026-06-25 |
| [0017](0017-rvc-input-envelope-shape-transfer.md) | RVC 音量整合を入力平均正規化 RMS シェイプ転写で行う（マイクゲイン非依存） | Accepted | 2026-07-04 |
| [0018](0018-rvc-envelope-duck-only.md) | エンベロープゲインをダック(≤1.0)に限定し max_gain 既定を 1.0 にする | Accepted | 2026-07-04 |
| [0019](0019-vc-silero-vad-gate.md) | VC ノイズ対策に Silero VAD ゲートを採用し VC パスに限定する | Accepted | 2026-07-08 |
| [0020](0020-silero-vad-v6.md) | Silero VAD モデルを v6.2.1 へ更新する（0019 の v5 pin を更新） | Accepted | 2026-07-08 |
| [0021](0021-hubert-drop-fairseq.md) | RVC content encoder を fairseq から transformers.HubertModel へ外す | Accepted | 2026-07-09 |
| [0022](0022-hubert-onnx-runtime.md) | HuBERT content encoder を ONNX 化し fairseq/transformers を lock から撤去する | Accepted (refines [0021](0021-hubert-drop-fairseq.md)) | 2026-07-10 |
| [0023](0023-hubert-equivalence-gate.md) | HuBERT 置換の正しさを特徴量数値等価ゲートで担保する | Accepted | 2026-07-10 |
| [0024](0024-onnx-session-single-factory.md) | 全 onnxruntime セッションを単一 create_session で開き device を尊重する | Accepted | 2026-07-10 |
| [0025](0025-target-python-314-phased.md) | 3.13 を経由せず段階移行で Python 3.14 を目標にする | Accepted | 2026-07-12 |
| [0026](0026-adopt-numpy-2.md) | numpy 2 を採用する（>=2,<3） | Accepted | 2026-07-12 |
| [0027](0027-cap-onnxruntime-cuda12.md) | onnxruntime-gpu を一時 <1.27 cap で CUDA 12 を凍結する | Superseded by [0028](0028-migrate-to-cuda-13.md) | 2026-07-12 |
| [0028](0028-migrate-to-cuda-13.md) | CUDA 13 へ移行する（torch cu130 / onnxruntime 1.27 / driver R580+） | Accepted | 2026-07-12 |
| [0029](0029-audioop-lts.md) | audioop を audioop-lts へ置換する | Accepted | 2026-07-12 |
| [0030](0030-pyworld-lazy-default-rmvpe.md) | pyworld を遅延 import 化し既定 f0 抽出器を rmvpe にして rvc extra から撤去する | Accepted | 2026-07-12 |
| [0031](0031-audio-pyaudio-to-sounddevice.md) | audio extra を PyAudio から sounddevice へ移行する | Accepted | 2026-07-12 |
| [0032](0032-gui-multi-pipeline-rewrite.md) | GUI を複数 pipeline マネージャへ全面書き直しする | Superseded by [0060](0060-gui-remote-control-panel.md) | 2026-07-12 |
| [0033](0033-gui-manifest-versioning.md) | GUI の version/migration を専用マニフェストに隔離し config は純粋 Config 形状を保つ | Superseded by [0060](0060-gui-remote-control-panel.md) | 2026-07-12 |
| [0034](0034-gui-corrupt-file-resilience.md) | 壊れた GUI 入力に対し対象別復旧＋非破壊退避で必ず起動する | Superseded by [0061](0061-remote-control-as-cli.md) | 2026-07-12 |
| [0035](0035-bound-sender-reconnect-backoff.md) | sender の永続チャネルの再接続バックオフを有界化する（0004 を refine） | Accepted | 2026-07-15 |
| [0036](0036-whisper-resample-via-pyav.md) | whisper のリサンプルに PyAV(libswresample) を使い torchaudio/scipy を却下する | Accepted | 2026-07-16 |
| [0037](0037-transcription-vad-skip-gate.md) | Silero VAD スキップゲートを transcription パスへ拡張する（独立ワーカーを却下、0019 を拡張） | Accepted (extends 0019) | 2026-07-16 |
| [0038](0038-worker-config-preflight-fail-loud.md) | 設定不備は起動時 preflight で fail-loud に集約する（全 worker へ一般化、0019 を一般化） | Accepted | 2026-07-16 |
| [0039](0039-whisper-hosts-need-cuda12-toolkit.md) | whisper GPU ホストに CUDA 12 ツールキット（cuBLAS + cuDNN 9）を要求する（0028 を refine） | Accepted | 2026-07-16 |
| [0040](0040-subtitle-obs-backend-via-worker-type.md) | 字幕の OBS 出力を新 EventType ではなく subtitle.worker_type のバックエンドとして足す | Accepted | 2026-07-16 |
| [0041](0041-subtitle-obs-config-authority.md) | OBS バックエンドは config を表示スタイルの権威とし、OBS の構造には触れない | Accepted | 2026-07-16 |
| [0042](0042-subtitle-obs-failure-tiers.md) | OBS 接続の失敗を「観測できたものだけ即死」で階層化する（0038 を refine） | Accepted | 2026-07-16 |
| [0043](0043-obs-websocket-client-in-house.md) | obs-websocket クライアントを websockets 上に自前実装する（simpleobsws を却下） | Accepted | 2026-07-16 |
| [0044](0044-font-size-tk-points-to-obs-lfheight.md) | font_size を Tk の符号規約のまま OBS へ渡し正値だけ 96 DPI でピクセル換算する（0041 を refine） | Accepted (refines 0041) | 2026-07-17 |
| [0045](0045-gui-readiness-reuses-preflight.md) | GUI の起動前 readiness は vspeech.preflight を単一の権威として再利用する（GUI 側に必須項目マップを持たない、0038 を再利用） | Superseded by [0060](0060-gui-remote-control-panel.md) | 2026-07-17 |
| [0046](0046-gui-shared-asset-paths-explicit-propagate.md) | マシン共通の素材パスは default.toml で編集し明示 propagate する（pipeline config の自己完結を保つ、0032 を維持） | Superseded by [0060](0060-gui-remote-control-panel.md) | 2026-07-17 |
| [0047](0047-obs-identify-unsubscribes-from-events.md) | Identify で eventSubscriptions=0 を明示し、読まないイベントを OBS に送らせない（0043 を refine） | Accepted (refines 0043) | 2026-07-18 |
| [0048](0048-gcp-auth-channel-with-retrying-session.md) | GCP のトークン更新を retry 付き session に載せるため認証チャネルを自前で組む | Accepted | 2026-07-18 |
| [0049](0049-fcpe-baked-waveform-onnx-f0-extractor.md) | FCPE を波形入力 ONNX f0 抽出器としてスパイク先行で追加する | Accepted | 2026-07-21 |
| [0050](0050-streaming-vc-separate-subsystem.md) | ストリーミング VC を Command/routing の外の専用サブシステムとして分離する | Accepted | 2026-07-22 |
| [0051](0051-stream-transport-swappable-tiered.md) | マシン間ストリーミングトランスポートを差し替え層とし段階昇格する | Accepted | 2026-07-22 |
| [0052](0052-dual-independent-mic-capture.md) | ストリーミングと発話系でマイクを二重独立キャプチャする | Accepted | 2026-07-22 |
| [0053](0053-streaming-vc-fixed-block-crossfade.md) | ストリーミング VC を固定ブロック+左文脈+クロスフェードのステートフル変換にする | Accepted | 2026-07-22 |
| [0054](0054-stream-vc-config-section.md) | ストリーミング VC 設定を [stream_vc] として発話系 VC と分離する | Accepted | 2026-07-22 |
| [0055](0055-stream-vc-producer-consumer-role-split.md) | ストリーミング VC を producer/consumer の role で 2 マシンに分割する | Accepted | 2026-07-24 |
| [0056](0056-stream-vc-consumer-jitter-buffer.md) | consumer 側の並べ替え/穴埋め/遅延上限を transport 非依存の jitter buffer に集約する | Accepted | 2026-07-24 |
| [0057](0057-streaming-input-envelope-rolling-ema.md) | ストリーミング VC の入力エンベロープ追従を rolling-EMA 参照で行う（0053 を extend） | Accepted | 2026-07-24 |
| [0059](0059-stream-vc-window-resolution-vad-gate.md) | ストリーミング VC の VAD ゲートを 32ms 窓粒度 + emit 遅延補正にする（0053 のゲート部を refine） | Accepted (refines 0053) | 2026-07-25 |
| [0060](0060-gui-remote-control-panel.md) | GUI を走っている pipeline へのリモート操作パネルへ縮小する（起動・設定編集を外す、0032/0033/0045/0046 を supersede） | Superseded by [0061](0061-remote-control-as-cli.md) | 2026-07-26 |
| [0061](0061-remote-control-as-cli.md) | 走っている pipeline の操作を GUI ではなく CLI (`vsctl`) で提供する（gui extra と依存 3 つを削除、0060 を supersede） | Accepted | 2026-07-26 |
| [0062](0062-log-throttle-time-based-episodes.md) | ログ間引きを回数ベースから時間ベース + エピソード境界へ統一する | Accepted | 2026-07-26 |
| [0063](0063-drop-gui-only-config-fields.md) | GUI 専用だった config フィールド (template_texts / text_send_operations) を互換シムを置かずに削除する | Accepted | 2026-07-26 |
| [0064](0064-code-comments-in-english.md) | コード内のコメント / docstring を英語に統一し、ユーザーが読む文字列は日本語のまま残す | Accepted | 2026-07-31 |
| [0065](0065-streaming-envelope-seam-handover.md) | ストリーミング入力エンベロープを継ぎ目引き継ぎ + emit 遅延補正にする（0057 の適用部を refine） | Accepted (refines 0057) | 2026-08-06 |
| [0066](0066-config-input-file-only.md) | config の入力を `--config` ファイル 1 本に統一する（pydantic-settings を撤去し `--config` を必須にする） | Accepted | 2026-08-09 |
| [0067](0067-drop-container-deploy-path.md) | コンテナ / Cloud Run 配備の経路を、Linux 側の依存解決ごと撤去する | Accepted | 2026-08-09 |
| [0068](0068-config-load-errors-through-preflight-report.md) | 設定ファイルの読み込み失敗も preflight と同じ per-problem レポートで出す（0038 を refine） | Accepted (refines 0038) | 2026-08-09 |
| [0069](0069-torch-213-and-terminal-torchaudio.md) | torch を 2.13.0 へ上げ、道連れで torchaudio を終端版 2.11.0 に固定する | Superseded by [0080](0080-torch-free-rvc-runtime.md) | 2026-08-09 |
| [0070](0070-f0-voiced-run-median-filter.md) | f0 の中央値フィルタを有声区間単位で全抽出器に掛ける（本家 RVC の filter_radius 相当） | Accepted | 2026-08-10 |
| [0071](0071-stream-vc-device-latency-config.md) | ストリーミング VC のデバイス latency を入出力別の設定値にする | Accepted | 2026-08-10 |
| [0072](0072-stream-vc-lookahead.md) | streaming VC の emit 読み出し位置を lookahead ぶん手前へずらして右文脈を買う | Accepted | 2026-08-11 |
| [0073](0073-device-boundary-inhouse-polyphase-resampler.md) | デバイス境界のサンプルレート変換を OS から自前 numpy ポリフェーズへ移す（0036 を refine） | Accepted | 2026-08-10 |
| [0074](0074-device-native-rate-resolution.md) | デバイスのネイティブレートを WASAPI カウンターパートから自動解決し、設定で上書きできるようにする | Accepted | 2026-08-10 |
| [0075](0075-wire-sample-rate-validation.md) | ワイヤ形式の sample_rate を範囲 + 25Hz 格子で検証し、リサンプラ側にも比の上限を置く | Accepted | 2026-08-11 |
| [0076](0076-preflight-device-rate-open-probe.md) | preflight はデバイスレートを実際に開いて検証し、比が分からない境界は標準レート族に対して確認する | Accepted | 2026-08-11 |
| [0077](0077-device-stream-calls-on-one-thread.md) | デバイスストリームの blocking 呼び出しと close を 1 本のスレッドに直列化する | Accepted | 2026-08-11 |
| [0078](0078-torch-free-device-resolution.md) | デバイス解決と ONNX プロバイダ判定を torch から切り離す（0024 を refine） | Accepted (refines 0024) | 2026-08-11 |
| [0079](0079-fp16-by-compute-capability.md) | fp16 の可否を GPU の製品名ではなく compute capability で判定する | Accepted | 2026-08-11 |
| [0080](0080-torch-free-rvc-runtime.md) | 変換経路も含めてランタイム全体を torch から切り離し、rvc extra から torch/torchaudio/faiss-cpu を外す（0078 の続き） | Accepted | 2026-08-12 |
| [0081](0081-ort-native-value-binding.md) | ONNX セッション間の受け渡しを onnxruntime ネイティブの OrtValue に統一する（torch の dlpack ゼロコピーを捨てる） | Accepted | 2026-08-12 |
| [0082](0082-rvc-resample-on-inhouse-polyphase.md) | RVC 経路のサンプルレート変換を自前ポリフェーズ実装に一本化する（torchaudio を廃止、0073 を変換経路へ拡張） | Accepted | 2026-08-12 |
| [0083](0083-cuda-runtime-from-nvidia-wheels.md) | CUDA ランタイム（cuBLAS / cuDNN）の供給元を torch から nvidia wheel へ移す | Accepted | 2026-08-12 |
| [0084](0084-dependency-table-torch-gate.md) | torch/torchaudio/faiss-cpu の不在を pyproject と uv.lock に対するテストで守る（0080 の穴を塞ぐ） | Superseded by [0087](0087-weight-guarded-by-measurement-not-named-bans.md) | 2026-08-12 |
| [0085](0085-gate-runtime-weight-on-outcome.md) | ランタイムの重さのゲートをパッケージ名の列挙から成果測定（モジュール集合 + 常駐メモリ）へ移す | Accepted | 2026-08-12 |
| [0086](0086-forbidden-name-list-by-what-else-catches-it.md) | 名前による import 禁止を「他のゲートが捉えないもの」だけに絞り、理由は ADR 層に置く | Superseded by [0087](0087-weight-guarded-by-measurement-not-named-bans.md) | 2026-08-12 |
| [0087](0087-weight-guarded-by-measurement-not-named-bans.md) | 依存の重さは名指しの禁止ではなく計測だけで守る（0084 と 0086 を supersede） | Accepted | 2026-08-12 |
| [0088](0088-mirror-test-layout-on-package-tree.md) | テストの配置をプロダクションのパッケージ木に写し、共有フィクスチャを conftest に集める | Accepted | 2026-08-13 |
| [0089](0089-runtime-asset-gates-as-registered-markers.md) | GPU・実行時資産に依存するテストのゲートを登録済みマーカーで宣言する | Accepted | 2026-08-13 |
| [0090](0090-test-runtime-collection-and-parallelism.md) | テストの実行時間は収集 import の削減と既定の並列実行で詰める | Accepted | 2026-08-13 |
| [0091](0091-scipy-to-dev-group.md) | scipy を rvc extra から dev グループへ移す（0080 が保留した判断） | Accepted | 2026-08-13 |
| [0092](0092-streaming-envelope-lift-direction.md) | ストリーミング入力エンベロープに lift 方向（負の `envelope_strength`）を許す | Accepted | 2026-08-29 |
| [0093](0093-envelope-reference-follows-speech-only.md) | 入力エンベロープの参照レベルを「VAD が開けたブロックだけ」で更新し、既定時定数を 1000ms にする | Accepted | 2026-08-29 |
| [0094](0094-reopen-udp-send-socket-on-persistent-errors.md) | ストリーミング VC の UDP 送信ソケットは、送信エラーが続いたら作り直す | Accepted | 2026-09-24 |
| [0095](0095-stream-vc-output-leveler-gated-by-vad.md) | ストリーミング VC の出力に、VAD ゲート連動の出力レベラを入れる | Accepted | 2026-10-13 |
| [0096](0096-local-llm-translation-via-external-server.md) | ローカル LLM 翻訳の推論は、別プロセスの llama-server に HTTP で任せる | Accepted | 2026-12-06 |
| [0097](0097-translation-backend-dedicated-to-plamo-contract.md) | ローカル LLM 翻訳のバックエンドは汎用にせず、PLaMo 3 Translate の契約に専用化する | Accepted | 2026-12-06 |
| [0098](0098-translation-backends-split-by-worker-type.md) | 翻訳のバックエンドを `worker_type` で分け、選ばれなかった側のクライアントを import しない | Accepted | 2026-12-06 |
| [0099](0099-translation-skips-same-language-pair.md) | 翻訳元と翻訳先が同じ言語のブロックは、バックエンドに渡さず原文のまま次へ流す | Accepted | 2026-12-19 |
