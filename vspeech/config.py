import json
import logging
from enum import Enum
from enum import IntEnum
from pathlib import Path
from typing import IO
from typing import Annotated
from typing import Any
from typing import Literal

import toml
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import SecretStr
from pydantic import field_serializer
from pydantic import model_validator
from toml.encoder import TomlArraySeparatorEncoder

from vspeech.exceptions import ReplaceFilterParseError

type Anchor = Literal["nw", "n", "ne", "w", "center", "e", "sw", "s", "se"]

# The device latency requested of PortAudio (ADR-0071). "low"/"high" are the device's
# own defaults; a float is an explicit suggestedLatency **in seconds** -- sounddevice's
# own unit, so the value is handed over without conversion.
type DeviceLatency = Literal["low", "high"] | Annotated[float, Field(gt=0)]


class SampleFormat(IntEnum):
    UINT8 = 1
    INT8 = 2
    INT16 = 4
    INT24 = 8
    FLOAT32 = 16
    INVALID = 0


def get_sample_size(format: SampleFormat) -> int:
    if format == SampleFormat.UINT8:
        return 1
    if format == SampleFormat.INT8:
        return 1
    if format == SampleFormat.INT16:
        return 2
    if format == SampleFormat.INT24:
        return 3
    if format == SampleFormat.FLOAT32:
        return 4

    raise ValueError(f"Invalid format: {format}")


class EventType(Enum):
    tts = "tts"
    vc = "vc"
    subtitle = "subtitle"
    transcription = "transcription"
    translation = "translation"
    recording = "recording"
    playback = "playback"
    pause = "pause"
    resume = "resume"
    reload = "reload"
    set_filters = "set_filters"
    ping = "ping"
    forward = "forward"

    @classmethod
    def from_string(cls, name: str):
        try:
            return cls(name)
        except ValueError as e:
            if name in ["sub"]:
                return EventType.subtitle
            if name in ["transc"]:
                return EventType.transcription
            if name in ["transl"]:
                return EventType.translation
            if name in ["rec"]:
                return EventType.recording
            if name in ["play"]:
                return EventType.playback
            if name in ["fwd"]:
                return EventType.forward
            else:
                raise e


class TranscriptionWorkerType(Enum):
    ACP = "ACP"
    GCP = "GCP"
    WHISPER = "WHISPER"


class TtsWorkerType(Enum):
    VR2 = "VR2"
    VOICEVOX = "VOICEVOX"


class SubtitleWorkerType(Enum):
    TK = "TK"
    OBS = "OBS"


class TranslationWorkerType(Enum):
    GCP = "GCP"
    PLAMO = "PLAMO"


class PlamoForm(Enum):
    PLAIN = "plain"
    POLITE = "polite"


class VR2Param(BaseModel):
    volume: float = 1.0
    speed: float = 1.0
    pitch: float = 1.0
    emphasis: float = 1.0
    pause_middle: float = 150
    pause_long: float = 370
    pause_sentence: float = 800
    master_volume: float = 1.0


class VoicevoxParam(BaseModel):
    speed_scale: float = 1.0
    pitch_scale: float = 0.0
    intonation_scale: float = 1.0
    volume_scale: float = 1.0
    pre_phoneme_length: float = 0.1
    post_phoneme_length: float = 0.1


class ReplaceFilter(BaseModel):
    pattern: str
    replaced: str

    def __str__(self) -> str:
        return self.pattern + "=" + self.replaced

    def __repr__(self) -> str:
        return self.__str__()

    @staticmethod
    def from_str(value: str) -> ReplaceFilter:
        try:
            pattern, replaced = value.split("=")
        except ValueError as e:
            raise ReplaceFilterParseError(e)
        return ReplaceFilter(pattern=pattern, replaced=replaced)


type RoutesList = list[list[str]]


class RecordingConfig(BaseModel):
    enable: bool = False
    routes_list: RoutesList = Field(default_factory=lambda: [["transcription"]])
    format: SampleFormat = SampleFormat.INT16
    channels: int = Field(default=1, gt=0, description="recording channels")
    rate: int = Field(default=16000, gt=0, description="recording rate")
    chunk: int = Field(default=1024, gt=0, description="recording block size")
    interval_sec: float = Field(default=0.1, description="recording interval sec.")
    silence_threshold: int = Field(
        default=-40,
        description="voice detection volume percentage (approx)",
    )
    max_recording_sec: float = Field(
        default=5,
        description="max wav file length to process",
    )
    gradually_stopping_interval: int = Field(default=3)
    last_interval_frames_buffer_size: int = Field(default=5)
    input_host_api_name: str | None = Field(
        default=None, description="PortAudio host api name to select an input device"
    )
    input_device_name: str | None = Field(
        default=None, description="PortAudio device name to select an input device"
    )
    input_device_index: int | None = Field(
        default=None, description="use this device as recording input if supplied"
    )
    input_device_rate: int | None = Field(
        default=None,
        gt=0,
        description="録音デバイスを開くレート。未指定なら自動判定 (WASAPI の"
        "ミックス形式から逆引き)。ここと rate が違うときだけプロセス内で"
        "リサンプルする。MME/DirectSound は PortAudio が 44100 固定を返すので、"
        "自動判定できない場合のみ Windows のサウンド設定の「既定の形式」を指定する",
    )


class TranscriptionConfig(BaseModel):
    enable: bool = False
    worker_type: TranscriptionWorkerType = TranscriptionWorkerType.GCP
    transliterate_with_mozc: bool = False
    recording_log: bool = False
    recording_log_dir: Path = Path("./rec")
    # Silero VAD skip gate (opt-in). Independent of vc.vad_* (ADR-0037).
    # Drops chunks whose speech ratio is below the threshold before recognition.
    # No output ducking.
    vad_gate: bool = False
    vad_model_file: Path = Field(default=Path())
    vad_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    vad_min_speech_ratio: float = Field(default=0.1, ge=0.0, le=1.0)


class TtsConfig(BaseModel):
    enable: bool = False
    worker_type: TtsWorkerType = TtsWorkerType.VR2


class PlaybackConfig(BaseModel):
    enable: bool = False
    volume: int = 100
    output_host_api_name: str | None = Field(
        default=None,
        description="PortAudio host api name to select an output device",
    )
    output_device_name: str | None = Field(
        default=None,
        description="PortAudio device name to select an output device",
    )
    output_device_index: int | None = Field(
        default=None,
        description="use this device as voiceroid2 output if supplied",
    )
    output_device_rate: int | None = Field(
        default=None,
        gt=0,
        description="再生デバイスを開くレート。未指定なら自動判定。固定レートで"
        "開くので、音声ソースのレートが変わってもデバイスは開き直さない",
    )


class SubtitleTextConfig(BaseModel):
    anchor: Anchor = "center"
    display_sec_per_letter: float = 0.5
    min_display_sec: float = 2.5
    max_text_len: int = 30
    font_size: int = 20
    font_family: str = "Meiryo"
    font_style: str = "bold"
    font_color: str = "#ffffff"
    outline_color: str = "#000000"
    max_histories: int = 10
    delimiter: str = " "
    margin: int = 4


class SubtitleObsConfig(BaseModel):
    url: str = Field(
        default="ws://127.0.0.1:4455",
        description="obs-websocket server URL (Tools -> obs-websocket Settings)",
    )
    password: SecretStr = Field(
        default=SecretStr(""), description="obs-websocket server password"
    )
    text_source: str = Field(
        default="",
        description="name of the OBS Text (GDI+) source that shows transcription",
    )
    translated_source: str = Field(
        default="",
        description="name of the OBS Text (GDI+) source that shows translation",
    )

    @field_serializer("password", when_used="json")
    def serialize_password(self, v: SecretStr) -> str:
        return v.get_secret_value()


class SubtitleConfig(BaseModel):
    enable: bool = False
    worker_type: SubtitleWorkerType = SubtitleWorkerType.TK
    window_width: int = 1600
    window_height: int = 120
    bg_color: str = "#00ff00"
    text: SubtitleTextConfig = Field(
        default_factory=lambda: SubtitleTextConfig(anchor="s")
    )
    translated: SubtitleTextConfig = Field(
        default_factory=lambda: SubtitleTextConfig(anchor="n")
    )
    obs: SubtitleObsConfig = Field(default_factory=SubtitleObsConfig)


class TranslationConfig(BaseModel):
    enable: bool = False
    worker_type: TranslationWorkerType = Field(
        default=TranslationWorkerType.GCP,
        description="翻訳バックエンド (GCP / PLAMO)",
    )
    sec_await_next_text: int = 5
    max_sec_await_total: int = 10
    max_n_chunk_await_total: int = 10


class VcConfig(BaseModel):
    enable: bool = False
    adjust_output_vol_to_input_voice: bool = True
    envelope_strength: float = 1.0
    min_gain: float = 0.1
    max_gain: float = 1.0
    volume_adjust_window_ms: float = 25.0
    vad_gate: bool = False
    vad_model_file: Path = Field(default=Path())
    vad_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    vad_min_speech_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    vad_speech_pad_ms: float = 100.0
    vad_min_gain: float = 0.0


class AmiConfig(BaseModel):
    appkey: SecretStr = Field(
        default=SecretStr(""), description="Amivoice Cloud Platform API APPKEY"
    )
    engine_name: str = Field(
        default="", description="AmiVoice Cloud Platform API engine name"
    )
    engine_uri: str = Field(
        default="",
        description="AmiVoice Cloud Platform API engine uri (sync http only)",
    )
    service_id: str = Field(
        default="", description="AmiVoice Cloud Platform API service id"
    )
    request_timeout: float = 3.0
    extra_parameters: str = "keepFillerToken=1"

    @field_serializer("appkey", when_used="json")
    def serialize_appkey(self, v: SecretStr) -> str:
        return v.get_secret_value()


class PlamoConfig(BaseModel):
    # A new section with no configs in the wild to break: reject mistyped keys
    # (e.g. `from` for `form`) instead of silently dropping them.
    model_config = ConfigDict(extra="forbid")

    base_url: str = Field(
        default="http://127.0.0.1:8000",
        description="llama-server のベース URL",
    )
    model: str = Field(
        default="plamo-3-translate",
        description="リクエストに載せるモデル名",
    )
    form: PlamoForm | None = Field(
        default=None,
        description="訳文の文体 (plain / polite)。未指定ならモデル任せ",
    )
    request_timeout: float = Field(
        default=5.0, gt=0, description="1 リクエストの待ち時間 (秒)"
    )
    max_retry_count: int = Field(default=1, ge=0, description="再試行の最大回数")
    retry_delay_sec: float = Field(default=0.5, ge=0, description="再試行の間隔 (秒)")
    max_tokens: int = Field(default=512, gt=0, description="訳文の最大トークン数")


type ServiceAccountInfo = dict[str, SecretStr]


class GcpConfig(BaseModel):
    service_account_file_path: Path | None = Field(
        default=None,
        description="Google Cloud Platform API credentials file (key.json)",
    )
    service_account_info: ServiceAccountInfo = Field(
        default_factory=dict,
        description="Google Cloud Platform API service account info",
    )
    use_ce_credentials: bool = Field(
        default=False,
        description="Whether to use Compute Engine credentials",
    )
    request_timeout: float = 3.0
    max_retry_count: int = 5
    retry_delay_sec: float = 0.5

    @field_serializer("service_account_info", when_used="json")
    def serialize_service_account_info(self, v: ServiceAccountInfo) -> dict[str, str]:
        return {k: secret.get_secret_value() for k, secret in v.items()}


class Vr2Config(BaseModel):
    params: VR2Param = Field(default_factory=VR2Param)
    voice_name: str | None = None


class WhisperConfig(BaseModel):
    model: str = "large-v3"
    no_speech_prob_threshold: float = 0.6
    logprob_threshold: float = -1.0
    gpu_id: int | None = None
    gpu_name: str = ""


class VoicevoxConfig(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    speaker_id: int = 1
    params: VoicevoxParam = Field(default_factory=VoicevoxParam)
    openjtalk_dir: Path = Path("./voicevox/dict/open_jtalk_dic_utf_8-1.11")
    model_dir: Path = Path("./voicevox/models/vvms")
    onnxruntime_path: Path | None = Field(
        default=None,
        description="voicevox_onnxruntime ライブラリの実パス (onnxruntime-gpu とは別物)",
    )


class RvcQuality(IntEnum):
    zero = 0
    one = 1


class F0ExtractorType(Enum):
    dio = "dio"
    harvest = "harvest"
    rmvpe = "rmvpe"
    fcpe = "fcpe"


class RvcConfig(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_file: Path = Field(default=Path())
    hubert_model_file: Path = Field(
        default=Path(),
        description="scripts/convert_hubert.py が出力した変換済み ContentVec 資産ディレクトリ",
    )
    f0_up_key: int = Field(default=0)
    window: int = Field(default=160)
    quality: RvcQuality = Field(default=RvcQuality.zero)
    gpu_id: int | None = Field(default=None)
    gpu_name: str = Field(default="")
    f0_extractor_type: F0ExtractorType = Field(default=F0ExtractorType.rmvpe)
    f0_filter_radius: int = Field(
        default=1,
        ge=0,
        le=7,
        description="f0 の中央値フィルタ半径 (窓長 = 2r+1、0 で無効)。無声フレームを"
        "跨がず有声区間ごとに適用する。3 を超えると streaming の右文脈が足りず、"
        "出力へ渡る末尾フレームが実質未フィルタになる (ADR-0070)",
    )
    input_boost: float = Field(default=1.0)
    rmvpe_model_file: Path = Field(default=Path())
    fcpe_model_file: Path = Field(default=Path())


class TransportType(Enum):
    in_process = "in_process"
    udp = "udp"


class StreamVcRole(Enum):
    local = "local"  # M2: capture+vc+playback in one process (default, unchanged)
    producer = "producer"  # capture + vc + UDP send (GPU host)
    consumer = "consumer"  # UDP recv + jitter buffer + playback (no torch/GPU)


class StreamVcConfig(BaseModel):
    enable: bool = False
    # Model settings independent of the utterance path [vc]/[rvc] (ADR-0054). Shared
    # asset paths are written out per section rather than inherited. Only the f0
    # extractor overrides RvcConfig's default (rmvpe) with fcpe: streaming pulls f0 on
    # every block, so the lighter per-inference fcpe fits, and the on-hardware ear
    # check was done in that configuration (ADR-0053). [stream_vc] is disabled by
    # default, so existing behaviour does not change.
    #
    # default_factory alone cannot express this override: it only fires when
    # [stream_vc.rvc] is **entirely absent**, while a realistic config containing
    # model_file and friends makes pydantic validate the RvcConfig table, where an
    # omitted f0_extractor_type falls back to RvcConfig's own default (rmvpe). Hence
    # the before-validator below injects fcpe only when "the raw dict has no
    # f0_extractor_type" (an explicit value is honoured, even rmvpe).
    rvc: RvcConfig = Field(
        default_factory=lambda: RvcConfig(f0_extractor_type=F0ExtractorType.fcpe),
        description="ストリーミング専用の RVC 設定。f0_extractor_type を省略すると "
        "[rvc] の既定 (rmvpe) ではなく fcpe になる(streaming の実機耳確認済み構成)。"
        "明示した値は尊重する",
    )

    @model_validator(mode="before")
    @classmethod
    def _default_stream_rvc_f0_to_fcpe(cls, data):
        """Inject fcpe when the [stream_vc.rvc] table has no f0_extractor_type.

        default_factory only fires when the table is missing altogether, so a realistic
        table carrying model_file and friends would let f0 fall back to RvcConfig's
        default rmvpe. Detect "not specified" while the data is still a raw dict and
        supply fcpe (an explicit rmvpe/fcpe is left alone). When rvc is not a dict
        (unspecified -> default_factory, or an RvcConfig instance passed directly),
        leave it untouched.
        """
        if isinstance(data, dict):
            rvc = data.get("rvc")
            if isinstance(rvc, dict) and "f0_extractor_type" not in rvc:
                data = {
                    **data,
                    "rvc": {**rvc, "f0_extractor_type": F0ExtractorType.fcpe.value},
                }
        return data

    @model_validator(mode="after")
    def _check_envelope_gain_bounds(self):
        if self.envelope_min_gain > self.envelope_max_gain:
            raise ValueError(
                f"envelope_min_gain ({self.envelope_min_gain}) must be <= "
                f"envelope_max_gain ({self.envelope_max_gain})"
            )
        return self

    @model_validator(mode="after")
    def _check_leveler(self):
        # min_gain <= 1 <= max_gain is already enforced by the field bounds, so unlike
        # the envelope there is no ordering to check here.
        # Without a speech verdict the leveler is the ungated AGC ADR-0092 rejected.
        if self.leveler and not self.vad_gate:
            raise ValueError(
                "leveler = true には vad_gate = true が必要です (ADR-0095)"
            )
        return self

    block_ms: float = Field(
        default=160.0,
        gt=0,
        description="固定ブロック(hop)長 ms。160ms が実機耳確認で clean、"
        "80ms は速い代わりに seam のプチプチが残る",
    )
    context_ms: float = Field(
        default=500.0,
        ge=0,
        description="rolling 左文脈 ms。実機耳確認で 500ms 未満はガタつき、"
        "500ms 超にしても改善しない",
    )
    crossfade_ms: float = Field(
        default=25.0,
        ge=0,
        description="クロスフェード帯 ms (< block, <= context)。フェード則は SOLA の "
        "有無で変わる(on=振幅保存/off=等電力)。25ms が実機耳確認済みの値",
    )
    sola_search_ms: float = Field(
        default=5.0,
        ge=0,
        description="SOLA 位相合わせの探索半幅 ms (0 で無効)。実測 ±5ms で十分",
    )
    lookahead_ms: float = Field(
        default=40.0,
        ge=0,
        description="emit の読み出し位置を手前へずらして未来文脈(右文脈)を増やす ms。"
        "0 にすると導入前と完全に同一の出力。既定構成の右文脈は 30ms しかなく、"
        "HuBERT は窓全体に attention を張る双方向モデルなのでここが品質の天井に"
        "なっている。増やした分だけ片道遅延が増え、解析窓も同じだけ伸びる"
        "(context_ms の左文脈は保たれる)ので推論コストも上がる。"
        "既定 40 は実機測定 (ADR-0072) で決めた値: バッチ変換との log-mel 距離の "
        "p95 (最悪フレーム) 改善のうち 65% がここで得られ、遅延は 40ms で済む。"
        "160 まで上げると p95 はさらに縮むが、遅延を 120ms 余計に払う。"
        "`uv run poe stream-vc-lookahead-eval` で自分の環境を測り直せる",
    )
    # Silero VAD noise gate (opt-in). Independent of the utterance path vc.vad_*
    # (ADR-0053). Decided on the input block, applied to the output block (inference
    # is never skipped = context and crossfade stay continuous).
    vad_gate: bool = Field(
        default=False,
        description="ストリーミング経路の VAD ノイズゲート。off だと無音中も"
        "部屋のノイズフロアが変換されて鳴り続ける",
    )
    vad_model_file: Path = Field(
        default=Path(),
        description="silero_vad.onnx (v6.2.1)。[vc] と同じファイルで良い",
    )
    vad_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="speech と判定する窓確率の閾値。判定も適用も 32ms 窓ごと。"
        "VAD の再帰状態を持ち越すので発話窓はほぼ 1.0 に張り付く = 下げる必要は無い",
    )
    vad_hangover_ms: float = Field(
        default=300.0,
        ge=0,
        description="最後に speech と判定した窓からゲートを開けたまま保つ時間 ms "
        "(後方 dilation のみ)。語間の短い無音でゲートがバタつくのを防ぐ。前方へは "
        "広げない — 語頭直前のブレスを開けてしまうため",
    )
    vad_min_gain: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="ゲートが閉じたときの出力ゲイン (0.0 = 完全ミュート)",
    )
    # Input envelope following (opt-in, ADR-0057). Shapes the output volume by the
    # input's relative loudness envelope, in either direction: duck (ADR-0018) or lift
    # (ADR-0092), selected by the sign of envelope_strength. Off by default =
    # bit-identical. The reference is a rolling EMA of the mean input RMS
    # (envelope_ema_ms) that only follows blocks the VAD gate opened (ADR-0093).
    # Applied before the VAD gate.
    envelope_follow: bool = Field(
        default=False,
        description="出力音量を入力の相対ラウドネス包絡で整形する。envelope_strength "
        "の符号で向きが決まる (正=追従 / 負=圧縮)。off だと RVC 生出力のまま",
    )
    # [Open, deferred 2026-08-06, numbers predate ADR-0093] The default stays 1.0 even
    # though the measurement says 0.3 is where the shaping actually happens (min rail
    # 36.6% -> 0%, shaping range 14.7% -> 46.7%). Moving a tuned default wants an ear
    # check to back it, and the comparison on the rig was inconclusive -- 0.3 and 1.0
    # were not reliably tellable apart. Revisit if a later listening session separates
    # them. NB those rail figures were taken against the old reference; ADR-0093 changed
    # what the reference is, so they would have to be re-measured before being acted on.
    envelope_strength: float = Field(
        default=1.0,
        description="包絡形状の指数 (dB では傾き)。**正 = 追従** (入力の静かな所を"
        "下げる)、0 = 無効、**負 = 圧縮/リフト** (静かな所を持ち上げ大きい所を下げる, "
        "ADR-0092)。負にするときは envelope_max_gain を >1 にしないと持ち上がらない。"
        "|値| が大きいほど効きが強い (実測の出発点: リフトなら -0.3)",
    )
    envelope_min_gain: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description="ゲイン下限。追従 (正) では duck の下限 = 静音部の残し量。"
        "リフト (負) では loud 部をどこまで下げるかの下限",
    )
    envelope_max_gain: float = Field(
        default=1.0,
        ge=0.0,
        description="ゲイン上限。追従 (正) では 1.0 = duck のみ (クリップしない, "
        "ADR-0018)。リフト (負) では**持ち上げの上限**で、同時にノイズ増幅のガードに"
        "なる (ノイズは発話より 30-40dB 下 = shape 0.01-0.03 なので素だと 3-4 倍まで"
        "持ち上がる)。相対値なのでマイクゲインには依存しない。実測ヘッドルームは "
        "2.3dB しかないので、大きくしすぎると loud 部がクリップする",
    )
    envelope_window_ms: float = Field(
        default=25.0, gt=0, description="入力 RMS のフレーム窓 ms"
    )
    envelope_ema_ms: float = Field(
        default=1000.0,
        gt=0,
        description="参照レベル (入力平均 RMS の rolling EMA) の時定数 ms。短いと "
        "loud onset で参照が跳ねて過敏、長いと参照が発話レベルまで上がりきらず "
        "shape が 1 から外れっぱなしになる。実測 (発話デューティ 13% / 76% の 2 本) "
        "で 1000ms が knee: リフト -0.3 の張り付きが 2000ms の 15.8% に対し 12.3%、"
        "連続発話側は不変。500ms 以下は参照がピーク追従になって再び悪化 (ADR-0093)",
    )
    # Output leveler (opt-in, ADR-0095). Evens out the RVC output's own level within
    # speech, measured on the output itself; the input envelope above cannot see a
    # variation that is not in the input. Only frames the VAD gate opened are measured or
    # moved, which is why it requires vad_gate. Applied before the envelope and the gate.
    leveler: bool = Field(
        default=False,
        description="RVC 出力自身のフレーム音量を発話の中で均す。発話の判定は VAD ゲート"
        "から借りるので vad_gate = true が必要。off だと RVC 生出力のまま",
    )
    leveler_strength: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="参照からの偏差 (dB) をどれだけ詰めるか。1.0 = 完全に均す、0 = 無効",
    )
    leveler_min_gain: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="ゲイン下限 = 大きいフレームをどこまで下げるか (0.5 = -6dB)",
    )
    leveler_max_gain: float = Field(
        default=2.0,
        ge=1.0,
        description="ゲイン上限 = 小さいフレームをどこまで持ち上げるか (2.0 = +6dB)。"
        "ノイズ増幅のガードでもある。フレームのピークが int16 に収まる範囲で頭打ち",
    )
    leveler_ema_ms: float = Field(
        default=1000.0,
        gt=0,
        description="参照レベル (発話フレーム RMS の rolling EMA) の時定数 ms。短いと"
        "フレーズ内の抑揚まで消え、長いとフレーズ頭で参照が遅れる",
    )
    leveler_release_ms: float = Field(
        default=200.0,
        ge=0,
        description="持ち上げ方向の立ち上がり時定数 ms (下げは即時)。語尾の減衰や語間の"
        "谷を一瞬で持ち上げるポンピングを抑える。0 で即時",
    )
    input_host_api_name: str | None = Field(default=None)
    input_device_name: str | None = Field(default=None)
    input_device_index: int | None = Field(default=None)
    input_device_rate: int | None = Field(
        default=None,
        gt=0,
        description="ストリーミング入力デバイスを開くレート。未指定なら自動判定",
    )
    output_host_api_name: str | None = Field(default=None)
    output_device_name: str | None = Field(default=None)
    output_device_index: int | None = Field(default=None)
    output_device_rate: int | None = Field(
        default=None,
        gt=0,
        description="ストリーミング出力デバイスを開くレート。未指定なら自動判定",
    )
    # Handed to sounddevice untouched (ADR-0071). The default matches the value that
    # used to be hardcoded, so an existing config opens exactly as before. Input and
    # output are separate fields because they are separate devices -- separate machines
    # once role is producer/consumer (ADR-0055).
    input_latency: DeviceLatency = Field(
        default="low",
        description="入力(マイク)ストリームがデバイスへ要求する latency。"
        '"low"/"high" はデバイス既定の低/高遅延、数値は秒での明示指定(例 0.02 = 20ms)。'
        "低すぎると overflow が止まらず、高すぎると block_ms を詰めても取り返せない。"
        "実際に得られた値は open 時のログに出る(要求値は保証されない)",
    )
    output_latency: DeviceLatency = Field(
        default="low",
        description="出力(再生)ストリームがデバイスへ要求する latency。"
        '"low"/"high" はデバイス既定の低/高遅延、数値は秒での明示指定(例 0.02 = 20ms)。'
        "低すぎると underflow が止まらず、高すぎると block_ms を詰めても取り返せない。"
        "実際に得られた値は open 時のログに出る(要求値は保証されない)",
    )
    transport_type: TransportType = Field(default=TransportType.in_process)
    max_queued_blocks: int = Field(
        default=8, gt=0, description="capture/transport の上限。満杯で最古を drop"
    )
    role: StreamVcRole = Field(
        default=StreamVcRole.local,
        description="local=M2 単一プロセス(既定)。producer=capture+vc+送信。"
        "consumer=受信+jitter buffer+再生(GPU/torch 不要)。ADR-0055",
    )
    # producer: where to send. consumer: where to listen. Unused when role=local.
    peer_host: str | None = Field(
        default=None, description="producer の送信先ホスト(consumer の bind と一致)"
    )
    peer_port: int | None = Field(
        default=None, gt=0, le=65535, description="producer の送信先ポート"
    )
    bind_host: str = Field(
        default="0.0.0.0",  # nosec B104 - LAN receiver binds all interfaces by design; override to restrict
        description="consumer の待受ホスト(既定 全 IF)",
    )
    bind_port: int | None = Field(
        default=None, gt=0, le=65535, description="consumer の待受ポート"
    )
    jitter_buffer_ms: float = Field(
        default=0.0,
        ge=0,
        description="consumer のジッタバッファ深さ ms。深さ=付加遅延なので既定は"
        "浅く保ち、実測ジッタから最小に詰める(ADR-0056)。round(jitter_buffer_ms/"
        "block_ms) ブロックを prebuffer してから再生を始める",
    )


class TelemetryConfig(BaseModel):
    enable: bool = True
    max_samples: int = 5000
    log_raw_e2e: bool = True
    skew_warn_threshold: float = 10.0
    skew_hard_ceiling_sec: float = 60.0
    jsonl_path: str = ""


class CustomTomlEncoder(TomlArraySeparatorEncoder):
    def dump_value(self, v: Any) -> str:
        if isinstance(v, Path):
            v = str(v)
        if isinstance(v, Enum):
            v = v.value
        return super().dump_value(v)


class Config(BaseModel):
    recording: RecordingConfig = Field(default_factory=RecordingConfig)
    transcription: TranscriptionConfig = Field(default_factory=TranscriptionConfig)
    tts: TtsConfig = Field(default_factory=TtsConfig)
    playback: PlaybackConfig = Field(default_factory=PlaybackConfig)
    subtitle: SubtitleConfig = Field(default_factory=SubtitleConfig)
    translation: TranslationConfig = Field(default_factory=TranslationConfig)
    vc: VcConfig = Field(default_factory=VcConfig)
    ami: AmiConfig = Field(default_factory=AmiConfig)
    gcp: GcpConfig = Field(default_factory=GcpConfig)
    plamo: PlamoConfig = Field(default_factory=PlamoConfig)
    vr2: Vr2Config = Field(default_factory=Vr2Config)
    whisper: WhisperConfig = Field(default_factory=WhisperConfig)
    voicevox: VoicevoxConfig = Field(default_factory=VoicevoxConfig)
    rvc: RvcConfig = Field(default_factory=RvcConfig)
    stream_vc: StreamVcConfig = Field(default_factory=StreamVcConfig)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)

    listen_address: str = "[::]"
    listen_port: int = 8080
    filters: list[ReplaceFilter] = []
    log_file: str = "./voice_%%Y_%%m_%%d.log"
    log_level: int | str = logging.INFO

    # `extra="forbid"` was inherited implicitly from SettingsConfigDict before
    # ADR-0066. Restate it here or a typo'd key in config.toml starts being
    # swallowed: plain BaseModel defaults to extra="ignore".
    #
    # [Open, deferred 2026-08-09] This only guards the top level. The nested
    # section models (RecordingConfig and friends) are plain BaseModel, so
    # `[recording] enabel = true` is still ignored silently. Tightening them
    # was left out of ADR-0066 to avoid stacking a second breaking change onto
    # the top-level one, not because the stricter behaviour is undesirable — it
    # is the same fail-loud the top level already gets.
    model_config = ConfigDict(extra="forbid")

    @staticmethod
    def is_file_json(file_path: str | Path):
        file_name = str(file_path)
        return file_name.endswith(".json")

    @staticmethod
    def read_config_from_file(file: IO[bytes]):
        file_name = file.name
        if Config.is_file_json(file_name):
            config_obj = json.loads(file.read())
        else:
            config_obj = toml.loads(file.read().decode("utf-8"))
        return Config.model_validate(config_obj)

    def export_to_toml(self):
        encoded = self.model_dump()
        # Every SecretStr field in Config must be hand-unwrapped below, or its
        # raw value leaks as a masked/repr string; guarded by
        # tests/config/test_secret.py::test_every_secret_str_field_survives_export_to_toml
        conf_dict = {
            **encoded,
            "ami": {**encoded["ami"], "appkey": self.ami.appkey.get_secret_value()},
            "gcp": {
                **encoded["gcp"],
                "service_account_info": {
                    k: v.get_secret_value()
                    for k, v in self.gcp.service_account_info.items()
                },
            },
            "subtitle": {
                **encoded["subtitle"],
                "obs": {
                    **encoded["subtitle"]["obs"],
                    "password": self.subtitle.obs.password.get_secret_value(),
                },
            },
        }
        return toml.dumps(conf_dict, encoder=CustomTomlEncoder(dict, separator="\n"))

    def get_nested_value(self, name: str):
        *attributes, child = name.split(".")
        nest = self
        for attribute in attributes:
            nest = getattr(nest, attribute)
        return getattr(nest, child)
