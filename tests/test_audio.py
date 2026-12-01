import numpy as np

from bluemagpie.audio import (
    apply_loudness_floor,
    audio_peak_rms,
    fade_internal_chunk_edges,
    match_chunk_rms,
)


def test_apply_loudness_floor_raises_quiet_audio_without_clipping():
    wav = np.full(1600, 0.02, dtype=np.float32)

    out, stats = apply_loudness_floor(wav, min_rms=0.08, peak_limit=0.95, max_gain=10.0)

    peak, rms = audio_peak_rms(out)
    assert abs(rms - 0.08) < 1e-5
    assert abs(stats["rms"] - rms) < 1e-7
    assert abs(stats["peak"] - peak) < 1e-7
    assert abs(stats["gain"] - 4.0) < 1e-5
    assert peak < 0.95


def test_apply_loudness_floor_respects_peak_limit_and_max_gain():
    wav = np.asarray([0.5, -0.5, 0.01, -0.01], dtype=np.float32)

    out, stats = apply_loudness_floor(wav, min_rms=0.9, peak_limit=0.6, max_gain=10.0)

    peak, rms = audio_peak_rms(out)
    assert peak <= 0.600001
    assert rms < 0.9
    assert abs(stats["peak"] - peak) < 1e-7


def test_match_chunk_rms_caps_adjustment_in_decibels():
    reference = np.full(1600, 0.1, dtype=np.float32)
    chunk = np.full(1600, 0.01, dtype=np.float32)

    out, gain = match_chunk_rms(reference, chunk, max_adjust_db=4.0)

    expected_gain = 10.0 ** (4.0 / 20.0)
    assert abs(gain - expected_gain) < 1e-6
    assert abs(audio_peak_rms(out)[1] - 0.01 * expected_gain) < 1e-6


def test_match_chunk_rms_respects_peak_limit():
    reference = np.full(100, 0.5, dtype=np.float32)
    chunk = np.full(100, 0.01, dtype=np.float32)
    chunk[0] = 0.9

    out, gain = match_chunk_rms(reference, chunk, max_adjust_db=12.0, peak_limit=0.95)

    assert gain <= 0.95 / 0.9 + 1e-6
    assert audio_peak_rms(out)[0] <= 0.950001


def test_internal_chunk_edge_fade_preserves_outer_request_edges():
    first = np.ones(100, dtype=np.float32)
    second = np.ones(100, dtype=np.float32)

    faded_first, faded_second = fade_internal_chunk_edges(
        [first, second],
        sample_rate=1000,
        fade_ms=10.0,
    )

    assert faded_first[0] == 1.0
    assert faded_first[-1] == 0.0
    assert faded_second[0] == 0.0
    assert faded_second[-1] == 1.0
    assert np.array_equal(first, np.ones(100, dtype=np.float32))
    assert np.array_equal(second, np.ones(100, dtype=np.float32))
