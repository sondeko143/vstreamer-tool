# 0095. ストリーミング VC の出力に、VAD ゲート連動の出力レベラを入れる

- Status: Proposed
- Date: 2026-10-13
- Related: [0017](0017-rvc-input-envelope-shape-transfer.md), [0018](0018-rvc-envelope-duck-only.md), [0059](0059-stream-vc-window-resolution-vad-gate.md), [0065](0065-streaming-envelope-seam-handover.md), [0092](0092-streaming-envelope-lift-direction.md), [0093](0093-envelope-reference-follows-speech-only.md)

## Context

配信中、入力（マイク）は平らなのに RVC 出力の一部だけが大きく、または小さくなる。発話の中でレベルがむらになる。

既存の整形は全部**入力の形**を出力へ写すものだった。[0057](0057-streaming-input-envelope-rolling-ema.md) の duck も [0092](0092-streaming-envelope-lift-direction.md) の lift も、入力の相対ラウドネス包絡から出力のゲインを決める。入力が平らなら `shape ≈ 1` でゲインは恒等になり、出力自身のむらには何もしない。

[0092](0092-streaming-envelope-lift-direction.md) は「出力自身のエンベロープを検出して圧縮する（本物のレベラ / AGC）」を 2 つの理由で却下していた。

1. **静音区間でゲインが飽和しノイズ床を持ち上げる**（[0017](0017-rvc-input-envelope-shape-transfer.md) の `÷shape_out` と同じ失敗）。
2. 入力側の形状が出力レベルの妥当な代理になっている（25ms フレームで `out_dB = 0.955 * in_dB`、corr +0.805）ので、検出器を増やす理由が無い。

2 は今回の観測で崩れた。0.955 の追従は短期ダイナミクスの話で、入力が動かないときに出力が動く成分は入力からは取れない。1 は前提が変わった。[0059](0059-stream-vc-window-resolution-vad-gate.md) の VAD ゲートが 32ms 窓ごとの発話判定をレベラの手前で既に出しており、[0093](0093-envelope-reference-follows-speech-only.md) がその判定で参照の更新を「発話だけ」に限定する手を確立している。検出と更新を発話窓に限れば、静音でゲインが飽和する経路そのものが無い。

## Decision

出力ブロック自身のフレーム RMS から決めるレベラ `StreamingLeveler`（`vspeech/stream_vc/leveler.py`）を、opt-in（`[stream_vc] leveler = true`）で入れる。既定 off で出力はビット不変。

- **発話フレームだけを測り、発話フレームだけを動かす。** 参照は発話フレームの RMS の rolling EMA（`leveler_ema_ms`）で、非発話フレームでは更新しない。非発話フレームのゲインは 1.0 へ戻す（下げなら即時、上げなら release の速さで。段差を作らないため）。発話かどうかは **VAD ゲートの per-sample マスク**が「全開（1.0）」のサンプルがフレームの半分以上あるかで決める。マスクの平均で決めてはいけない: 閉じたゲートのマスクは `vad_min_gain` で、config は 1.0 未満の任意の値を許すので、平均だと `vad_min_gain >= 0.5` で閉じたフレームが発話扱いになり、閉じたゲートのノイズを均して参照に取り込む（0092 の失敗そのもの）。レベラ自身は VAD を知らない（[0093](0093-envelope-reference-follows-speech-only.md) の「判定は 1 箇所」）。
- ゲイン則は `clip((ref / rms) ^ strength, min_gain, max_gain)`。`strength` は dB 上の傾きで、1.0 が完全に均す。
- **持ち上げ方向だけ `leveler_release_ms` で立ち上がりを制限する。** 下げ方向は即時。語尾の減衰や語間の短い谷を一瞬で参照まで持ち上げるポンピングを防ぐため。
- **フレームごとに `32767 / peak` でゲインを頭打ちにする。** RVC 出力はフルスケール近くで出てくる（[0018](0018-rvc-envelope-duck-only.md)）ので、持ち上げは構造でクリップを防ぐ。
- ゲインはフレーム中心を線形補間し、前ブロックの末尾フレームから継ぐ（[0065](0065-streaming-envelope-seam-handover.md) と同じ継ぎ目規律）。出力自身を測るので emit 遅延補正は要らない。
- **適用順は RVC 出力 → レベラ → 入力エンベロープ → VAD ゲート。** モデル由来のむらを先に均し、その上に入力の抑揚（duck / lift）を乗せ、最後に無音を切る。逆順にすると、エンベロープが意図して付けた谷をレベラが埋め戻す。
- `leveler = true` で `vad_gate = false` は config の検証で拒否する（fail-loud, [0038](0038-worker-config-preflight-fail-loud.md)）。VAD 無しのレベラは [0092](0092-streaming-envelope-lift-direction.md) が却下したそのものになる。VAD が実行時に失敗して判定が無いブロックは、測らず参照も動かさず、ゲインは非発話フレームと同じく 1.0 へ戻す（ゲートの fail-open と同じく、判定の無い音を均さない）。
- `StreamingVadGate.apply` を「per-sample マスクを作る `sample_gains()`」と「掛ける `apply_mask()`」に分け、runner はマスクを 1 回作ってレベラとゲートの両方へ渡す。ゲートの数値出力は分割前とビット一致。

既定値: `strength 1.0 / min_gain 0.5 / max_gain 2.0 / ema_ms 1000 / release_ms 200`。`max_gain` は持ち上げ上限であると同時にノイズ増幅のガード。`ema_ms` は [0093](0093-envelope-reference-follows-speech-only.md) の knee を出発点にしたもので、出力側の統計としては未計測。実機耳確認で詰める。

## Alternatives rejected

- **既存の lift（負の `envelope_strength`）を有効化して済ませる** — 入力の形を写す機能なので、入力が平らなら恒等。今回のむらは入力に無い。
- **出力 RMS の絶対閾値で発話を判定し VAD に依存しない** — [0092](0092-streaming-envelope-lift-direction.md) が却下した AGC そのもの。`vad_gate=false` では RVC がノイズ床をそのまま増幅して出しており（[0059](0059-stream-vc-window-resolution-vad-gate.md)）、閾値で切り分ける根拠が無い。判定は既に計算されている VAD から借りる。
- **レベラに窓ゲインと emit 遅延を渡し、マスクの重ね方を自前で持つ** — 継ぎ目引き継ぎ + 遅延補正という一番難しい部分の複製になり、片方だけ直る事故を生む（[0092](0092-streaming-envelope-lift-direction.md) が専用コンポーネントを作らなかった理由と同じ）。ゲートから per-sample マスクを 1 回出して共有する。
- **レベラをゲートの後に置く** — ゲートの 32ms ランプをレベラのフレームがまたぎ、ランプを部分的に打ち消す。閉じた区間は無音なので測る意味も無い。
- **時定数を持たず瞬時に追従する** — [0092](0092-streaming-envelope-lift-direction.md) は時定数を「必要になってから」と先送りしたが、出力自身を測るレベラでは語尾の減衰や語間の谷が発話フレームとして入ってくる（hangover の間はマスクが開いている）。即時に持ち上げるとポンピングになる。release だけ持つ。attack は即時で、フレーム補間の 32ms ランプが段差を消す。
- **per-sample でピーク頭打ちする** — `gain * x = 32767` に止めるのはそのサンプルをハードクリップするのと同じで、何も防いでいない。フレーム単位で頭打ちし、補間で残る境界のはみ出しは最後の clip に任せる。
- **batch 側 `worker/vc.py` にも入れる** — 要望はストリーミングのむらで、batch は発話単位で全体が見えるので別の設計になる。非ゴール。

## Consequences

発話の中のレベル差が `strength` の割合で詰まり、`min_gain` / `max_gain` がその範囲を決める。既定 off なら `apply` は呼ばれず出力は不変。`leveler = true` は `vad_gate = true` を要求する。

**参照はフレーズ頭で遅れる**（[0093](0093-envelope-reference-follows-speech-only.md) と同じ特性）。前のフレーズから参照を持ち越すので、間を置いて話す使い方ではフレーズ間のレベル差も均される方向に働く。それが望ましくなければ `ema_ms` を短くする。

hangover の間の減衰尾は発話として持ち上がる。`release_ms` がその速さを抑えるが消しはしない。`vad_hangover_ms` を短くすると尾が非発話になり持ち上がらなくなる代わりに、ゲートの語尾切れが出る。両者のトレードオフは実機耳確認で決める。

[0092](0092-streaming-envelope-lift-direction.md) の決定（lift 方向）は有効のまま。本 ADR が覆すのは 0092 の却下理由の 1 つ（出力 AGC）で、前提（VAD 判定の有無）が変わったことによる。0092 本文は触らず、Related にポインタを足す。

Status は `Proposed`。実装と退行テスト（発話だけ均す / 非発話で参照不変・ゲイン 1.0 / release が上げ速度を制限 / ピーク頭打ち / 継ぎ目連続 / reset / ゲート分割のビット一致 / 配線順 / config 検証）が入り、実機耳確認で既定値に裏づけが取れたら `Accepted` に昇格する。
