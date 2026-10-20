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
is treated as non-speech), and the first open frame of a phrase is mostly pre-onset
audio, since the mask's ramp ends mid-frame (the reference cold-starts from the frames
at the block's speech level, not from its first open frame). A seed can still be
wrong -- a cough the VAD let through at startup puts the reference 20dB over the voice,
and then nothing is ever measured again -- so a reference is *provisional* until a
speech frame outside the block that seeded it has been measured against it: while
provisional, open-gated audio that stays under the floor for longer than `hangover_ms`
plus a grace is taken as the voice and the reference is re-seeded from it. A confirmed
reference is trusted over such a run instead: measured on a 180s lecture, the VAD keeps
the gate open through pauses 30dB under the voice ten times in three minutes (once
within the first second), and re-seeding from those cut the next phrase at min_gain for
a second each time.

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

# Grace (ms) on top of `hangover_ms` before a run of open-gated frames under the floor
# is taken as a provisional reference having missed the voice. The hangover bounds how
# long the tail can stay open after speech; the grace covers the mask's half-frame ramp
# and a stop closure butting against the tail, so a real tail never trips it (a tail
# ends with the gate closing, which resets the run). Five frames.
_FLOOR_GRACE_MS = 5 * _FRAME_MS

_INT16_MAX = 32767.0


def _seed(frame_rms: NDArray[np.float64]) -> float:
    """The reference to start from, given the RMS of a run of speech frames: the linear
    mean of those within `_FLOOR_DB` of the loudest. The loudest alone would sit about
    one standard deviation (4-9dB at 32ms on real recordings) above the level the EMA
    settles at and cut the first second of speech by that much; the mean of the frames
    the floor would admit is that steady state, while the frames under it (pre-onset
    audio, closures) stay out of the seed as they stay out of the EMA."""
    import numpy as np

    top = float(frame_rms.max())
    return float(np.mean(frame_rms[frame_rms >= top * _FLOOR_RATIO]))


class StreamingLeveler:
    """Per-frame output leveling against a rolling-EMA reference of speech frames.

    The state is the reference level `_ref` (a scalar, None until the first block with
    speech establishes it), the last smoothed gain `_gain` (what `release_ms` ramps
    from), the previous block's last frame for the seam handover, whether the reference
    is still provisional (`_provisional`: no speech frame outside its seeding block has
    been measured against it yet), and, while provisional, the current run of open-gated
    frames under the floor (`_under`, see `_FLOOR_GRACE_MS`).

    `hangover_ms` is the gate's `vad_hangover_ms`: how long the mask stays open after
    speech, and therefore how long a provisional reference may exclude open-gated audio
    before the exclusion itself is the error. The leveler still makes no speech decision
    of its own -- it is handed one number about the decision it is given.
    """

    def __init__(
        self,
        strength: float,
        min_gain: float,
        max_gain: float,
        ema_ms: float,
        release_ms: float,
        hangover_ms: float,
    ) -> None:
        self.strength = strength
        self.min_gain = min_gain
        self.max_gain = max_gain
        self.ema_ms = ema_ms
        self.release_ms = release_ms
        self.hangover_ms = hangover_ms
        self._ref: float | None = None
        self._gain = 1.0
        # True from a seed until a speech frame from outside the seeding block (or the
        # seeding run) is measured against it. Only a provisional reference may be
        # re-seeded; see `_FLOOR_GRACE_MS`.
        self._provisional = False
        # While provisional: the RMS of each frame in the current run of consecutive
        # open-gated frames under the floor, and the run's length in ms. A measured
        # frame, a closed frame, a block without a verdict or a re-seed ends the run,
        # and a confirmed reference does not track it at all, so it never holds more
        # than a patience's worth of frames.
        self._under: list[float] = []
        self._under_ms = 0.0
        # The gain the previous block went out with at its last sample, which is where
        # the next block's curve starts. None right after construction or a reset: the
        # handover then starts from unity.
        self._prev: float | None = None

    def reset(self) -> None:
        """Return to the cold-start state (called by the runner on pause/resume and on a
        capture reopen). The next block with speech re-establishes the reference from its
        speech-level frames (`_seed`), and the first block hands over from unity."""
        self._ref = None
        self._gain = 1.0
        self._prev = None
        self._provisional = False
        self._under = []
        self._under_ms = 0.0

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
        (the hangover's noise tail is open-gated but not speech level) -- unless the
        reference is still provisional (nothing outside its seeding block has confirmed
        it) and such frames have run on for longer than the hangover plus a grace,
        which no tail can: then the seed missed the voice and is replaced from that
        run. The reference is cold-started from the speech-level
        frames of the first block that has speech, not from its first open frame, which
        is mostly pre-onset audio.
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
        ref = self._ref
        # Frames from this index on may confirm a provisional reference: a seed's own
        # frames (the seeding block, or the run a re-seed came from) cannot.
        confirm_from = 0
        if ref is None and bool(is_speech.any()):
            # Cold start. The first open frame of a phrase is mostly pre-onset audio
            # (measured -59dBFS against -13dBFS speech one frame later); seeding from it
            # left the reference a full `ema_ms` below the phrase and pinned the whole
            # phrase at min_gain. Seed from the block's frames at speech level instead.
            ref = _seed(frame_rms[is_speech])
            self._provisional = True
            confirm_from = n_frames
        patience_ms = self.hangover_ms + _FLOOR_GRACE_MS
        gains = np.empty(n_frames, dtype=np.float64)
        for i in range(n_frames):
            seg = out_f[bounds[i] : bounds[i + 1]]
            target = 1.0
            if is_speech[i] and ref is not None:
                rms = float(frame_rms[i])
                if rms < ref * _FLOOR_RATIO and self._provisional:
                    # Open-gated but far under speech level, against a reference
                    # nothing has confirmed yet: the hangover's noise tail or a stop
                    # closure, not measured and not lifted (the gain is steered to
                    # unity below) -- unless it has gone on longer than any tail can,
                    # in which case the seed missed the voice and this run is it. A
                    # confirmed reference is trusted over such a run (the VAD does
                    # leave the gate open through long pauses far under the voice; see
                    # the module docstring).
                    self._under.append(rms)
                    self._under_ms += frame_ms
                    if self._under_ms > patience_ms:
                        ref = _seed(np.array(self._under))
                        confirm_from = i + 1
                        # The run is spent. If the frames that follow are still
                        # under the new floor (the run's head was 20dB louder than
                        # its tail), they start a new run, bounded like the first;
                        # keeping the old frames instead would let a loud head in the
                        # run pin the seed, and a voice 20dB under that head could
                        # never confirm it -- the permanent no-op this exists to
                        # remove.
                        self._under = []
                        self._under_ms = 0.0
                if rms >= ref * _FLOOR_RATIO:
                    self._under = []
                    self._under_ms = 0.0
                    if i >= confirm_from:
                        self._provisional = False
                    target = float(
                        np.clip(
                            (ref / rms) ** self.strength,
                            self.min_gain,
                            self.max_gain,
                        )
                    )
                    # Headroom guard: a lifted frame must not clip.
                    peak = float(np.abs(seg).max())
                    if peak > 0.0:
                        target = min(target, _INT16_MAX / peak)
                    ref = alpha_ref * rms + (1.0 - alpha_ref) * ref
            else:
                # A closed frame or a block without a verdict ends an under-floor run:
                # the tail always ends this way, which is what keeps it from ever
                # reaching the patience. (The else of the floor test above is a
                # confirmed reference's excluded frame: nothing to track.)
                self._under = []
                self._under_ms = 0.0
            # Cut instantly, lift at the release rate (one pole in the dB domain).
            # [Open, deferred 2026-10-21] The instant cut is what trims phrase heads:
            # a phrase-initial syllable sits 3-9dB over the body in natural speech,
            # so right after the gate opens it is over the running mean and is cut to
            # it at once, down to min_gain (13 of 39 lecture phrases by more than
            # 3dB; a per-phrase reference reset does not change that). An attack time
            # on the cut, with the peak guard below kept instant, removes it at 100ms
            # (13 -> 1) and costs part of the 32ms leveling. Measured, not applied:
            # it reverses the "cut is instant" decision, so it is a new ADR
            # superseding ADR-0095, whose Consequences hold the numbers.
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
        self._ref = ref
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
