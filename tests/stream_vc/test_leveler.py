"""The output leveler of streaming VC (ADR-0095): pure decide-and-apply logic on CPU.

The probes are constant-amplitude blocks, so the returned samples divided by the input
amplitude ARE the applied gain and the curve can be read sample by sample. The speech
mask is the VAD gate's per-sample mask (1.0 open), which the runner hands over.
"""

import warnings

import numpy as np

from vspeech.stream_vc.leveler import StreamingLeveler

_RATE = 40000
_FRAME = 1280  # 32ms at 40k, the leveler's fixed frame = the VAD window
_BLOCK = 5 * _FRAME  # 160ms
_AMP = 10000


def _lev(**kw):
    base = dict(
        strength=1.0,
        min_gain=0.5,
        max_gain=2.0,
        ema_ms=1000.0,
        release_ms=1.0,  # effectively instant unless a test says otherwise
        hangover_ms=200.0,
    )
    base.update(kw)
    return StreamingLeveler(**base)


def _out(level=_AMP, n=_BLOCK):
    return np.full(n, level, dtype=np.int16)


def _speech(n=_BLOCK):
    return np.ones(n, dtype=np.float64)


def _settle(lev, level=_AMP, blocks=20):
    """Establish the reference at `level` with a run of speech blocks."""
    for _ in range(blocks):
        lev.apply(_out(level), _speech(), _RATE)


def _gain(out, level):
    return out.astype(np.float64) / level


def test_strength_zero_is_identity():
    lev = _lev(strength=0.0)
    out = _out()
    assert lev.apply(out, _speech(), _RATE) is out


def test_first_speech_block_is_unity():
    # cold start: ref := this block's level -> gain 1 -> unchanged.
    lev = _lev()
    out = _out()
    got = lev.apply(out.copy(), _speech(), _RATE)
    assert np.array_equal(got, out)


def test_quiet_tail_is_lifted_towards_the_reference():
    lev = _lev()
    _settle(lev)
    block = np.concatenate([_out(_AMP, 2 * _FRAME), _out(_AMP // 4, 3 * _FRAME)])
    got = lev.apply(block, _speech(), _RATE)
    # Read the last frame's centre: fully inside the quiet part, past the handover ramp.
    centre = got[4 * _FRAME + _FRAME // 2]
    assert abs(int(centre) - _AMP // 2) <= 2  # x4 wanted, max_gain 2.0 caps it at x2
    assert got[_FRAME // 2] == _AMP  # the loud head sits at the reference: untouched


def test_loud_tail_is_pulled_down_towards_the_reference():
    lev = _lev()
    _settle(lev)
    block = np.concatenate([_out(_AMP, 2 * _FRAME), _out(2 * _AMP, 3 * _FRAME)])
    got = lev.apply(block, _speech(), _RATE)
    centre = got[4 * _FRAME + _FRAME // 2]
    # x2 over the reference -> gain 0.5. The reference itself climbs a little over the
    # three loud frames (ema 1000ms), so this is close, not exact.
    assert abs(int(centre) - _AMP) < _AMP * 0.1


def test_strength_is_the_fraction_of_the_deviation_corrected():
    lev = _lev(strength=0.5, max_gain=4.0)
    _settle(lev)
    got = lev.apply(_out(_AMP // 4), _speech(), _RATE)
    # Half the dB deviation: 12dB below the reference -> +6dB = x2 (x4 at strength 1,
    # which max_gain 4.0 would have allowed). Close, not exact: the reference drifts
    # towards the quiet level over the block.
    centre = got[4 * _FRAME + _FRAME // 2]
    assert abs(int(centre) - _AMP // 2) < _AMP // 2 * 0.1


def test_min_and_max_gain_clamp():
    lev = _lev(min_gain=0.8, max_gain=1.25)
    _settle(lev)
    # -14dB under the reference (inside the 20dB measurement floor): x5 wanted.
    lifted = lev.apply(_out(_AMP // 5), _speech(), _RATE)
    assert abs(_gain(lifted[-_FRAME // 2], _AMP // 5) - 1.25) < 0.01
    lev2 = _lev(min_gain=0.8, max_gain=1.25)
    _settle(lev2)
    ducked = lev2.apply(_out(3 * _AMP), _speech(), _RATE)
    assert abs(_gain(ducked[-_FRAME // 2], 3 * _AMP) - 0.8) < 0.01


# --- the speech verdict --------------------------------------------------------


def test_non_speech_frames_are_unity_and_do_not_move_the_reference():
    lev = _lev()
    _settle(lev)
    quiet = _out(_AMP // 4)
    # A quiet block the gate closed: not touched (the gate mutes it anyway), and it must
    # not drag the reference down.
    got = lev.apply(quiet.copy(), np.zeros(_BLOCK), _RATE)
    assert np.array_equal(got, quiet)
    # The next speech block at the same quiet level is lifted = the reference stayed at
    # the speech level rather than following the closed block.
    got = lev.apply(quiet.copy(), _speech(), _RATE)
    assert got[4 * _FRAME + _FRAME // 2] > _AMP // 4 * 1.9


def test_speech_is_decided_per_frame_from_the_mask():
    lev = _lev()
    _settle(lev)
    mask = np.concatenate([np.ones(2 * _FRAME), np.zeros(3 * _FRAME)])
    got = lev.apply(_out(_AMP // 4), mask, _RATE)
    assert got[_FRAME + _FRAME // 2] > _AMP // 4 * 1.9  # open frame: lifted
    assert got[4 * _FRAME + _FRAME // 2] == _AMP // 4  # closed frame: unity


def test_a_closed_gate_with_a_high_min_gain_is_still_not_speech():
    """The verdict must not depend on vad_min_gain: a closed gate's mask sits at
    vad_min_gain, which the config allows up to 1.0. Reading "mask averages >= 0.5" as
    speech would level and learn from closed-gate noise at vad_min_gain=0.6 -- the
    ungated AGC ADR-0092 rejected, from a config both validators accept."""
    lev = _lev()
    _settle(lev)
    quiet = _out(_AMP // 4)
    closed = np.full(_BLOCK, 0.6)
    assert np.array_equal(lev.apply(quiet.copy(), closed, _RATE), quiet)
    got = lev.apply(quiet.copy(), _speech(), _RATE)  # reference stayed at speech level
    assert got[4 * _FRAME + _FRAME // 2] > _AMP // 4 * 1.9


def test_no_verdict_passes_through_and_freezes_the_reference():
    """The VAD gate failed open for this block (not decided): no speech decision, so
    leveling it would be the ungated AGC ADR-0092 rejected. Nothing is measured and the
    reference is frozen."""
    lev = _lev()
    _settle(lev)
    quiet = _out(_AMP // 4)
    assert np.array_equal(lev.apply(quiet.copy(), None, _RATE), quiet)
    got = lev.apply(quiet.copy(), _speech(), _RATE)
    assert got[4 * _FRAME + _FRAME // 2] > _AMP // 4 * 1.9


def test_no_verdict_after_a_cut_steers_the_gain_back_to_unity_without_a_step():
    """Carrying a cut gain into an unjudged block would keep leveling it; snapping to
    unity would be a step. The gain is steered back to 1.0 at the release rate, so an
    unjudged block is neither leveled nor clicked into."""
    lev = _lev(release_ms=200.0)
    _settle(lev)
    lev.apply(_out(2 * _AMP), _speech(), _RATE)  # cut to 0.5
    g = _gain(lev.apply(_out(_AMP), None, _RATE), _AMP)
    assert g[0] < 0.6  # continues from the cut, no step at the seam
    assert np.all(np.diff(g) >= -1e-9)  # monotonically back towards unity
    assert g[-1] < 1.0
    g2 = _gain(lev.apply(_out(_AMP), None, _RATE), _AMP)
    assert g2[-1] > g[-1]  # and keeps going


def test_a_cold_start_in_non_speech_does_not_establish_a_reference():
    lev = _lev()
    lev.apply(_out(_AMP), np.zeros(_BLOCK), _RATE)  # closed: must not seed ref=_AMP
    quiet = _out(_AMP // 4)
    got = lev.apply(quiet.copy(), _speech(), _RATE)  # first speech: ref := its level
    assert np.array_equal(got, quiet)


# --- time constants and clipping ------------------------------------------------


def test_release_limits_how_fast_the_gain_rises():
    fast = _lev(release_ms=1.0)
    slow = _lev(release_ms=200.0)
    _settle(fast)
    _settle(slow)
    quiet = _out(_AMP // 4)
    g_fast = _gain(fast.apply(quiet.copy(), _speech(), _RATE), _AMP // 4)
    g_slow = _gain(slow.apply(quiet.copy(), _speech(), _RATE), _AMP // 4)
    first_centre = _FRAME // 2
    assert g_fast[first_centre] > 1.9
    assert 1.0 < g_slow[first_centre] < 1.5
    # and it keeps rising over the block
    assert g_slow[4 * _FRAME + _FRAME // 2] > g_slow[first_centre]


def test_attack_is_instant():
    slow = _lev(release_ms=200.0)
    _settle(slow)
    g = _gain(slow.apply(_out(2 * _AMP), _speech(), _RATE), 2 * _AMP)
    assert abs(g[_FRAME // 2] - 0.5) < 0.01


def test_the_peak_guard_keeps_a_lifted_frame_inside_int16():
    lev = _lev()
    _settle(lev)
    block = _out(2000)
    spike = 2 * _FRAME + _FRAME // 2  # the centre of the middle frame
    block[spike] = 30000
    got = lev.apply(block, _speech(), _RATE)
    # The guard bound the gain for the whole frame (32767/30000 = 1.09), not just the
    # spike: the samples next to it were not lifted to the x2 their RMS asked for, and
    # the spike went out at the same gain as its neighbours (without the guard it would
    # be pinned at the rail while they sat at x2 = a clipped, distorted frame).
    assert got[spike - 10] < 2000 * 1.2
    assert abs(got[spike] / 30000.0 - got[spike - 10] / 2000.0) < 0.02
    # while a frame without a peak problem was lifted
    assert got[4 * _FRAME + _FRAME // 2] > 2000 * 1.9


def test_gain_is_continuous_across_the_block_seam():
    lev = _lev(min_gain=0.5, max_gain=2.0, release_ms=50.0)
    # No probe above 16000: a block whose head still carries the previous block's x2
    # lift would otherwise pin at 32767 and the clip, not the gain, would show as a step.
    levels = [_AMP, _AMP, _AMP // 8, _AMP // 8, 15000, _AMP // 3, _AMP, 16000]
    curves = [_gain(lev.apply(_out(v), _speech(), _RATE), v) for v in levels]
    interior = max(float(np.abs(np.diff(c)).max()) for c in curves)
    seams = [abs(curves[k + 1][0] - curves[k][-1]) for k in range(len(curves) - 1)]
    # 1e-3 covers the int16 quantization of the lowest constant probe (1 LSB / 1250).
    assert max(seams) <= interior + 1e-3, (
        f"seam step {max(seams):.5f} exceeds the largest interior step {interior:.5f}"
    )


def test_a_mask_of_the_wrong_length_is_an_error():
    import pytest

    lev = _lev()
    with pytest.raises(ValueError):
        lev.apply(_out(), np.ones(_BLOCK - 1), _RATE)


def test_time_constants_follow_the_actual_frame_length():
    """At block lengths that are not a multiple of 32ms the frames are longer (80ms ->
    two 40ms frames), and the release has to be measured in real time, not in frames:
    the same release_ms must reach the same gain after the same number of milliseconds
    whichever framing the block length imposes."""
    # 320ms = 10 frames of 32ms; 80ms blocks = 2 frames of 40ms.
    a = _lev(release_ms=200.0)
    b = _lev(release_ms=200.0)
    _settle(a, blocks=20)
    for _ in range(80):
        b.apply(_out(_AMP, 3200), _speech(3200), _RATE)
    ga = _gain(
        a.apply(_out(_AMP // 4, 10 * _FRAME), _speech(10 * _FRAME), _RATE), _AMP // 4
    )
    gb = np.concatenate(
        [
            _gain(b.apply(_out(_AMP // 4, 3200), _speech(3200), _RATE), _AMP // 4)
            for _ in range(4)
        ]
    )
    # Compare at the end of 320ms, past the ramps of both framings.
    assert abs(ga[-1] - gb[-1]) < 0.05


def test_reset_cold_starts_the_reference_and_the_handover():
    lev = _lev()
    _settle(lev)
    lev.reset()
    quiet = _out(_AMP // 4)
    got = lev.apply(quiet.copy(), _speech(), _RATE)
    assert np.array_equal(got, quiet)


def test_empty_block_and_digital_silence_pass_without_warnings():
    lev = _lev()
    _settle(lev)
    empty = np.zeros(0, dtype=np.int16)
    assert lev.apply(empty, np.zeros(0), _RATE) is empty
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        silent = np.zeros(_BLOCK, dtype=np.int16)
        got = lev.apply(silent, _speech(), _RATE)  # rms 0 marked speech: no inf/NaN
    assert np.array_equal(got, silent)
    # and a silent speech frame did not poison the reference
    got = lev.apply(_out(_AMP), _speech(), _RATE)
    assert np.array_equal(got, _out(_AMP))


# --- what counts as speech level (measured on real recordings, ADR-0095) ----------


def test_frames_far_below_the_reference_are_neither_measured_nor_lifted():
    """The gate's hangover keeps the mask open for 200ms after speech, and in those
    frames the output is the model's noise floor, 40-60dB under the speech. Measured:
    they dragged the reference 2.5-2.8dB down per pause and were themselves lifted up to
    +4.7dB. A frame more than 20dB below the reference is therefore handled like a
    non-speech frame: not measured, reference frozen, gain steered to unity."""
    lev = _lev()
    _settle(lev)
    floor = _out(_AMP // 100)  # -40dB under the reference
    got = lev.apply(floor.copy(), _speech(), _RATE)
    assert np.array_equal(got, floor)  # not lifted
    got = lev.apply(_out(_AMP // 4), _speech(), _RATE)
    assert got[4 * _FRAME + _FRAME // 2] > _AMP // 4 * 1.9  # reference stayed at _AMP


def test_frames_far_below_the_reference_steer_a_cut_gain_back_to_unity():
    lev = _lev(release_ms=200.0)
    _settle(lev)
    lev.apply(_out(2 * _AMP), _speech(), _RATE)  # cut to 0.5
    g = _gain(lev.apply(_out(_AMP // 100), _speech(), _RATE), _AMP // 100)
    assert g[0] < 0.6  # continues from the cut, no step at the seam
    assert np.all(np.diff(g) >= -1e-9)
    assert g[-1] > g[0]  # steered, not held
    assert g[-1] <= 1.0 + 1e-9  # and never lifted above unity


def test_cold_start_takes_the_speech_level_frames_of_the_block_as_reference():
    """The first open frame after a cold start is mostly pre-onset audio (the mask's
    ramp ends mid-frame; measured -59dBFS against -13dBFS speech 32ms later); seeding
    the reference from it pinned the whole first phrase at min_gain while the 1000ms
    EMA caught up. The reference is seeded from the frames of the first block with
    speech that are within the floor of its loudest one instead."""
    lev = _lev()
    block = np.concatenate([_out(_AMP // 100, _FRAME), _out(_AMP, 4 * _FRAME)])
    got = lev.apply(block, _speech(), _RATE)
    assert got[3 * _FRAME + _FRAME // 2] == _AMP  # the phrase sits at the reference
    assert got[_FRAME // 2] == _AMP // 100  # the ramp frame is 40dB under: not lifted


def test_cold_start_lifts_a_quieter_lead_frame_towards_the_loudest():
    lev = _lev()
    block = np.concatenate([_out(_AMP // 2, _FRAME), _out(_AMP, 4 * _FRAME)])
    got = lev.apply(block, _speech(), _RATE)
    # The lead frame is inside the floor, so it is part of the seed (the linear mean
    # of the block's speech-level frames = 9000, the EMA's own steady state for them)
    # and is then measured: lifted x1.8 while the phrase sits a little under unity.
    assert got[_FRAME // 2] > _AMP // 2 * 1.7
    assert _AMP * 0.85 < got[3 * _FRAME + _FRAME // 2] < _AMP


def test_a_reference_stuck_far_above_the_speech_is_reseeded_after_the_patience():
    """A loud transient the VAD let through (a cough at startup) seeds the reference
    20dB over the voice; with every voice frame then under the floor, nothing would
    ever measure again and the leveler would be a silent no-op for the session. Open-
    gated audio that stays under the floor for longer than the hangover (plus a grace)
    cannot be the hangover's tail, so the reference is re-seeded from that run."""
    lev = _lev(hangover_ms=200.0)
    cold = np.concatenate([_out(20000, _FRAME), _out(1200, 4 * _FRAME)])
    # reference := 20000 (1200 is 24dB under it); the cough cannot confirm itself.
    lev.apply(cold, _speech(), _RATE)
    # 128ms of the cold block + 160ms blocks: the run passes 360ms in the second block
    # (384ms) and re-seeds; the frames after it, and the third block, confirm it.
    for _ in range(3):
        lev.apply(_out(1200), _speech(), _RATE)
    got = lev.apply(_out(600), _speech(), _RATE)  # re-seeded at 1200: 600 is lifted
    # x2 wanted; the re-seeded reference then follows the 600 frames down a little
    # over the block (ema 1000ms), so close, not exact.
    assert got[4 * _FRAME + _FRAME // 2] > 600 * 1.8


def test_a_confirmed_reference_is_not_reseeded_by_a_long_open_gated_pause():
    """Measured on a 180s lecture: the VAD keeps the gate open through pauses at
    -40..-50dBFS for well over the hangover, ten times in three minutes, once within
    the first second of speech. Re-seeding from those put the reference 30dB under the
    voice and cut the next phrase at min_gain for a second each time. A reference that
    one speech frame outside its seeding block has confirmed is trusted over such a
    run; only a provisional one is replaced."""
    lev = _lev(hangover_ms=200.0)
    lev.apply(_out(_AMP), _speech(), _RATE)  # seeds
    lev.apply(_out(_AMP), _speech(), _RATE)  # confirms
    pause = _out(_AMP // 100)
    for _ in range(4):  # 640ms open-gated, 40dB under: far past the patience
        assert np.array_equal(lev.apply(pause.copy(), _speech(), _RATE), pause)
    got = lev.apply(_out(_AMP // 4), _speech(), _RATE)
    assert got[4 * _FRAME + _FRAME // 2] > _AMP // 4 * 1.9  # reference still _AMP


def test_the_hangover_tail_does_not_trip_the_patience():
    """The tail is bounded by the hangover and ends with the gate closing, so split
    runs of under-floor frames, each shorter than the patience, never re-seed. The
    reference is seeded by one block and left provisional: a confirmed one does not
    track runs at all, and this is the test of the run being reset by a closed
    frame."""
    lev = _lev(hangover_ms=200.0)
    lev.apply(_out(_AMP), _speech(), _RATE)  # seeds; nothing confirms it yet
    tail = _out(_AMP // 100)
    for _ in range(2):
        for _ in range(2):  # 320ms open-gated noise tail (< 200 + 160ms)
            assert np.array_equal(lev.apply(tail.copy(), _speech(), _RATE), tail)
        lev.apply(tail.copy(), np.zeros(_BLOCK), _RATE)  # the gate closes: run reset
    got = lev.apply(_out(_AMP // 4), _speech(), _RATE)
    assert got[4 * _FRAME + _FRAME // 2] > _AMP // 4 * 1.9  # reference still _AMP


def test_a_loud_head_in_a_spent_run_cannot_pin_the_seed():
    """A re-seed spends the run. Keeping its frames would let a loud head (a laugh
    the cough's floor admitted) stay in every later re-seed and pin the seed there,
    and a voice 20dB under it could never confirm the reference: the permanent no-op
    the re-seed exists to remove. With the run cleared, the voice re-seeds and is
    leveled."""
    lev = _lev(hangover_ms=200.0)
    cold = np.concatenate([_out(20000, _FRAME), _out(1900, 4 * _FRAME)])
    lev.apply(cold, _speech(), _RATE)  # cough seeds 20000; the laugh (1900) is under
    for _ in range(40):  # 6.4s of voice at 150, 22dB under the laugh
        lev.apply(_out(150), _speech(), _RATE)
    got = lev.apply(_out(75), _speech(), _RATE)
    assert got[4 * _FRAME + _FRAME // 2] > 75 * 1.8  # reference at the voice: lifted


def test_a_run_never_holds_more_than_a_patience_of_frames():
    """The memory bound behind the test above: the run is private state, but it is
    the one list in the class that grows per frame, so its bound is pinned directly."""
    lev = _lev(hangover_ms=200.0)
    cold = np.concatenate([_out(20000, _FRAME), _out(1700, 4 * _FRAME)])
    lev.apply(cold, _speech(), _RATE)
    for _ in range(40):  # 6.4s of open-gated noise far under everything
        lev.apply(_out(10), _speech(), _RATE)
    assert len(lev._under) <= 360.0 / 32.0 + 1
