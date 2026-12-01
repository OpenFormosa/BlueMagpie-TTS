"""Small audio post-processing helpers used by release inference scripts."""

from __future__ import annotations

import numpy as np


def audio_peak_rms(wav: np.ndarray) -> tuple[float, float]:
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(wav, dtype=np.float64)))) if wav.size else 0.0
    return peak, rms


def match_chunk_rms(
    reference: np.ndarray,
    chunk: np.ndarray,
    *,
    max_adjust_db: float = 0.0,
    peak_limit: float = 0.99,
) -> tuple[np.ndarray, float]:
    """Match a chunk to a reference RMS with bounded, clipping-safe gain."""

    output = np.asarray(chunk, dtype=np.float32).reshape(-1).copy()
    max_adjust_db = max(0.0, float(max_adjust_db))
    if max_adjust_db == 0.0 or output.size == 0:
        return output, 1.0

    _, reference_rms = audio_peak_rms(reference)
    chunk_peak, chunk_rms = audio_peak_rms(output)
    if reference_rms <= 0.0 or chunk_rms <= 0.0:
        return output, 1.0

    max_gain_ratio = 10.0 ** (max_adjust_db / 20.0)
    gain = float(np.clip(reference_rms / chunk_rms, 1.0 / max_gain_ratio, max_gain_ratio))
    if peak_limit > 0.0 and chunk_peak > 0.0:
        gain = min(gain, float(peak_limit) / chunk_peak)
    output *= gain
    return output, gain


def fade_internal_chunk_edges(
    chunks: list[np.ndarray],
    *,
    sample_rate: int,
    fade_ms: float = 0.0,
) -> list[np.ndarray]:
    """Fade only chunk edges that become internal synthesis boundaries."""

    outputs = [np.asarray(chunk, dtype=np.float32).reshape(-1).copy() for chunk in chunks]
    requested = max(0, int(round(float(fade_ms) * int(sample_rate) / 1000.0)))
    if requested <= 0 or len(outputs) < 2:
        return outputs

    for index, output in enumerate(outputs):
        fade_samples = min(requested, int(output.size))
        if fade_samples <= 0:
            continue
        if index > 0:
            output[:fade_samples] *= np.linspace(
                0.0,
                1.0,
                fade_samples,
                endpoint=True,
                dtype=np.float32,
            )
        if index + 1 < len(outputs):
            output[-fade_samples:] *= np.linspace(
                1.0,
                0.0,
                fade_samples,
                endpoint=True,
                dtype=np.float32,
            )
    return outputs


def apply_loudness_floor(
    wav: np.ndarray,
    *,
    min_rms: float = 0.0,
    peak_limit: float = 0.95,
    max_gain: float = 3.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Raise quiet audio to an RMS floor while respecting a peak limit.

    This is intentionally conservative: it never attenuates already loud audio
    except when needed to prevent clipping, and it caps the gain so very quiet
    failure cases are not amplified into noise.
    """

    audio = np.asarray(wav, dtype=np.float32).reshape(-1).copy()
    peak_before, rms_before = audio_peak_rms(audio)
    applied_gain = 1.0

    if min_rms > 0.0 and rms_before > 0.0 and rms_before < min_rms:
        applied_gain = min(float(max_gain), float(min_rms) / rms_before)
        audio *= applied_gain

    peak_after, rms_after = audio_peak_rms(audio)
    if peak_limit > 0.0 and peak_after > peak_limit:
        peak_gain = float(peak_limit) / peak_after
        audio *= peak_gain
        applied_gain *= peak_gain
        peak_after, rms_after = audio_peak_rms(audio)

    return audio, {
        "peak_before": peak_before,
        "rms_before": rms_before,
        "peak": peak_after,
        "rms": rms_after,
        "gain": applied_gain,
    }
