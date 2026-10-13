"""Output leveler for streaming VC (ADR-0095).

Evens out the level of the RVC output *itself* within speech: each 32ms frame of the
emitted block is measured (RMS) against a rolling EMA of the speech frames before it, and
the frame is pulled towards that reference by `clip((ref / rms) ^ strength, min_gain,
max_gain)`. This is what the input envelope (envelope.py) cannot do: that one transfers
the *input's* shape, and is identity when the input is flat while the output is not.

What keeps this from being the ungated AGC that ADR-0092 rejected is the speech verdict.
The caller hands in the VAD gate's per-sample mask for this emit (1.0 = open), and only
frames the gate opened -- at least half their samples at full gain -- are measured or
allowed to update the reference. A closed gate sits at `vad_min_gain`, which may be
anything below 1.0, so the verdict reads "fully open", never "above some level". Closed
frames (and a block with no verdict at all) are not measured, the reference is frozen
across them, and their gain is steered back to unity at the release rate (instantly
when that is a cut), so silence never saturates the gain and never drags the reference
to the noise floor. The leveler does not know what a VAD is -- the decision stays in one
place (ADR-0093's discipline). Two things the mask alone gets wrong were measured on a
real recording and are handled here: the gate's hangover keeps the mask open over the
model's noise floor after each phrase (a frame more than `_FLOOR_DB` under the reference
is treated as non-speech), and the first open frame of a phrase is the gate's opening
ramp (the reference cold-starts from the block's loudest speech frame, not its first).

Two guards on the gain, both per frame:

- the lift direction is rate-limited by `release_ms` (the cut direction is instant), so a
  decay tail or an inter-word dip inside the gate's hangover is not yanked up to the
  reference within one frame (pumping);
- the gain is capped at `32767 / peak` so a lifted frame cannot clip. The RVC output is
  already near full scale (ADR-0018), so lifting has to prove headroom first. The cap is
  per frame; the interpolation towards a louder neighbour can still overshoot it near a
  frame edge, and that residue is left to the final clip.

The gain is linearly interpolated between frame centres and continues from the value the
previous block went out with, so the seam carries no step (the same discipline as
envelope.py / gate.py, ADR-0065). It measures the emit itself, so there is no emit delay
to correct.

Pure decide-and-apply logic; numpy is imported inside the method so the module stays
cheap to import and unit-testable on CPU with no model.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from vspeech.lib.vad import VAD_SAMPLE_RATE
from vspeech.lib.vad import VAD_WINDOW_SAMPLES

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

# Frame length (ms). Fixed at the VAD window so a frame's speech verdict is one gate
# window's worth of mask rather than a fraction of one.
_FRAME_MS = VAD_WINDOW_SAMPLES * 1000.0 / VAD_SAMPLE_RATE

# A frame at least this fraction of whose samples sit at full gain (mask == 1.0) is
# speech. The fraction, not the mean: a closed gate's mask is `vad_min_gain`, which the
# config allows up to 1.0, so a mean would call a closed frame speech at
# vad_min_gain >= 0.5 and level closed-gate noise -- the very failure of ADR-0092.
_SPEECH_FRACTION = 0.5

# Frames below this RMS (int16 scale; 1.0 is -90dB) are treated as non-speech even when
# the mask is open: they are digital silence (a zeros context right after a reset, or a
# dropped block), and both `ref / rms` and the reference update would be poisoned by it.
# Only the cold start depends on it; once a reference exists `_FLOOR_DB` is the guard.
_SILENCE_RMS = 1.0

# A speech frame more than this far below the reference is not at speech level and is
# handled like a non-speech frame: not measured, reference frozen, gain steered to unity.
# Relative to the reference, never an absolute level (that was the ungated AGC ADR-0092
# rejected). The gate's hangover keeps the mask open for `vad_hangover_ms` after speech,
# and in those frames the emit is the model's noise floor, 40-60dB under the speech;
# measured on the user's own recording, those frames dragged the reference 2.5-2.8dB
# down at every pause and were themselves lifted by up to +4.7dB. 20dB is well outside
# the frame-to-frame spread of speech itself (std 7-8dB at 32ms on a real recording),
# so a quiet syllable is still inside it.
_FLOOR_DB = 20.0
_FLOOR_RATIO = 10.0 ** (-_FLOOR_DB / 20.0)

_INT16_MAX = 32767.0


class StreamingLeveler:
    """Per-frame output leveling against a rolling-EMA reference of speech frames.

    The state is the reference level `_ref` (a scalar, None until the first block with
    speech establishes it), the last smoothed gain `_gain` (what `release_ms` ramps
    from), and the previous block's last frame for the seam handover.
    """

    def __init__(
        self,
        strength: float,
        min_gain: float,
        max_gain: float,
        ema_ms: float,
        release_ms: float,
    ) -> None:
        self.strength = strength
        self.min_gain = min_gain
        self.max_gain = max_gain
        self.ema_ms = ema_ms
        self.release_ms = release_ms
        self._ref: float | None = None
        self._gain = 1.0
        # The gain the previous block went out with at its last sample, which is where
        # the next block's curve starts. None right after construction or a reset: the
        # handover then starts from unity.
        self._prev: float | None = None

    def reset(self) -> None:
        """Return to the cold-start state (called by the runner on pause/resume and on a
        capture reopen). The next block with speech re-establishes the reference from its
        loudest speech frame, and the first block hands over from unity."""
        self._ref = None
        self._gain = 1.0
        self._prev = None

    def apply(
        self,
        out_i16: NDArray[np.int16],
        speech: NDArray[np.float64] | None,
        sample_rate: int,
    ) -> NDArray[np.int16]:
        """Level the output block in place of its own frame-level unevenness.

        `speech` is the VAD gate's per-sample mask for this emit (`sample_gains()`), 1.0
        where the gate is open; a frame is speech when at least half its samples are at
        1.0. `None` means there is no verdict for this block (the gate failed open):
        nothing is measured, the reference is frozen, and the gain is steered back to
        unity -- leveling without a verdict is the ungated AGC ADR-0092 rejected.

        A speech frame more than `_FLOOR_DB` below the reference is handled the same way
        (the hangover's noise tail is open-gated but not speech level), and the reference
        is cold-started from the loudest speech frame of the first block that has one,
        not from its first: the first speech frame is the gate's opening ramp.
        """
        import numpy as np

        n = int(out_i16.shape[0])
        if n == 0 or self.strength == 0.0:
            return out_i16
        if speech is not None and speech.shape[0] != n:
            raise ValueError(
                f"speech マスク長 {speech.shape[0]} が出力ブロック長 {n} と一致しません"
            )
        frame_len = max(1, round(_FRAME_MS * sample_rate / 1000.0))
        n_frames = max(1, n // frame_len)
        bounds = np.linspace(0, n, n_frames + 1).astype(np.int64)
        # The time constants are measured in real time, so the per-frame coefficients
        # come from the frame length this block actually got (n / n_frames: 40ms at
        # block_ms=80, where 80 is not a multiple of 32), not from the nominal 32ms.
        frame_ms = n / n_frames / sample_rate * 1000.0
        alpha_ref = 1.0 - math.exp(-frame_ms / self.ema_ms) if self.ema_ms > 0 else 1.0
        alpha_rel = (
            1.0 - math.exp(-frame_ms / self.release_ms) if self.release_ms > 0 else 1.0
        )
        out_f = out_i16.astype(np.float64)
        frame_rms = np.empty(n_frames, dtype=np.float64)
        is_speech = np.zeros(n_frames, dtype=bool)
        for i in range(n_frames):
            seg = out_f[bounds[i] : bounds[i + 1]]
            frame_rms[i] = float(np.sqrt(np.mean(seg**2))) if seg.shape[0] else 0.0
            if speech is not None and seg.shape[0]:
                is_speech[i] = (
                    float((speech[bounds[i] : bounds[i + 1]] >= 1.0).mean())
                    >= _SPEECH_FRACTION
                ) and frame_rms[i] >= _SILENCE_RMS
        if self._ref is None and bool(is_speech.any()):
            # Cold start. The first speech frame of a phrase is the gate's opening ramp
            # (measured -59dBFS against -13dBFS speech one frame later); seeding from it
            # left the reference a full `ema_ms` below the phrase and pinned the whole
            # phrase at min_gain. The loudest speech frame of the block is at speech
            # level by construction, and the quieter frames around it are then inside
            # the floor and get leveled towards it, not the other way round.
            self._ref = float(frame_rms[is_speech].max())
        gains = np.empty(n_frames, dtype=np.float64)
        for i in range(n_frames):
            seg = out_f[bounds[i] : bounds[i + 1]]
            target = 1.0
            if is_speech[i]:
                rms = float(frame_rms[i])
                assert self._ref is not None
                if rms >= self._ref * _FLOOR_RATIO:
                    target = float(
                        np.clip(
                            (self._ref / rms) ** self.strength,
                            self.min_gain,
                            self.max_gain,
                        )
                    )
                    # Headroom guard: a lifted frame must not clip.
                    peak = float(np.abs(seg).max())
                    if peak > 0.0:
                        target = min(target, _INT16_MAX / peak)
                    self._ref = alpha_ref * rms + (1.0 - alpha_ref) * self._ref
                # else: open-gated but far under speech level (the hangover's noise
                # tail): not measured, reference frozen, gain steered to unity below.
            # Cut instantly, lift at the release rate (one pole in the dB domain).
            if target < self._gain:
                self._gain = target
            else:
                prev_db = 20.0 * math.log10(self._gain)
                target_db = 20.0 * math.log10(target)
                self._gain = 10.0 ** (
                    (prev_db + (target_db - prev_db) * alpha_rel) / 20.0
                )
            gains[i] = self._gain
        # Frame gains are anchored at the frame centres and linearly interpolated. Past
        # the last centre the curve holds the last frame's gain (np.interp clamps), and
        # that held value is exactly where the next block starts: its curve is anchored
        # at sample 0 with it, so the seam carries no step at all. The head therefore
        # ramps over half a frame rather than a full one -- the price of having no
        # emit delay to make the seam interior (envelope.py / gate.py have one, ADR-0065).
        centres = (bounds[:-1] + bounds[1:]) / 2.0
        prev_gain = 1.0 if self._prev is None else self._prev
        self._prev = float(gains[-1])
        if prev_gain == 1.0 and float(gains.min()) == 1.0 and float(gains.max()) == 1.0:
            return out_i16
        gain = np.interp(
            np.arange(n, dtype=np.float64),
            np.concatenate([[0.0], centres]),
            np.concatenate([[prev_gain], gains]),
        )
        return np.clip(np.rint(out_f * gain), -32768.0, _INT16_MAX).astype(np.int16)
