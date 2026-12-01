"""Speaker conditioning for BlueMagpie-TTS (v1).

v1 conditions on a *speaker centroid* — a per-speaker ECAPA-TDNN embedding
averaged over several clips (built offline by
``scripts/build_speaker_centroids.py``). The centroid carries the constant part
of a voice (identity, timbre, baseline pitch); using a denoised per-speaker
average rather than a per-utterance embedding prevents the model from leaking
that clip's prosody/content as a shortcut.

The release ``speaker-reference-audio-only`` mode uses the same global ECAPA
speaker space, but extracts a single embedding from the provided reference wav
instead of looking up a stored centroid. This is intentionally different from
raw reference-audio token prompting: the reference clip is reduced to one
speaker vector before it reaches the TTS model, so target text remains the only
content source.

``SpeakerProjector`` maps the centroid into the Barbet hidden space; the
resulting vector is placed at the ``[spk]`` token slot in the input sequence
(see ``BlueMagpieModel``), so Barbet's causal attention propagates the speaker
identity into every downstream position.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .adapter import RMSNorm


class SpeakerProjector(nn.Module):
    """Project an L2-normalized speaker centroid into the Barbet hidden space."""

    def __init__(self, in_dim: int, out_dim: int, eps: float = 1.0e-6) -> None:
        super().__init__()
        self.norm = RMSNorm(in_dim, eps)
        self.proj = nn.Linear(in_dim, out_dim)
        # Small init so a cold-started speaker vector does not destabilize the
        # warm-started (pretrained) Barbet backbone early in training.
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(self, centroid: torch.Tensor) -> torch.Tensor:
        """``centroid``: [B, in_dim] -> [B, out_dim]."""
        return self.proj(self.norm(centroid))


@torch.no_grad()
def speaker_embedding_from_wav(
    wav_path: str | Path,
    *,
    model_id: str = "speechbrain/spkrec-ecapa-voxceleb",
    device: str = "cpu",
    min_duration_sec: float = 3.0,
    window_sec: float = 0.0,
    hop_sec: float = 0.0,
    include_full: bool = True,
    classifier=None,
    max_windows: int = 0,
    full_clip_max_seconds: float = 0.0,
) -> torch.Tensor:
    """Extract one L2-normalized ECAPA speaker embedding from a wav/flac file.

    This is the inference-time counterpart of the centroid table builder. It is
    intended for zero-shot speaker-reference generation where the reference
    audio has no transcript: the resulting vector can be passed to
    ``BlueMagpieModel.generate(..., speaker_centroid=embedding)``.

    References shorter than ``min_duration_sec`` are rejected. Very short clips
    produce unstable ECAPA embeddings and were a repeated source of speaker
    drift in two-mode evaluation.

    When ``window_sec`` is positive, embeddings are extracted from overlapping
    windows and averaged after L2 normalization. This gives release inference a
    transcript-free way to denoise single reference clips without changing the
    TTS model or leaking reference content. Callers evaluating many files may
    pass a preloaded SpeechBrain ``classifier`` to avoid reloading ECAPA for
    every utterance. ``max_windows`` uniformly subsamples very long recordings
    so a runaway TTS sample cannot create an unbounded ECAPA batch;
    ``full_clip_max_seconds`` can omit the uncropped full-clip pass for the same
    reason while preserving it for ordinary references.
    """

    try:
        import soundfile as sf
    except Exception as exc:  # pragma: no cover - optional inference deps
        raise RuntimeError(
            "speaker reference audio mode requires soundfile and speechbrain; "
            "install the training/inference extras first"
        ) from exc

    wav, sr = sf.read(str(wav_path), dtype="float32")
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    duration_sec = float(wav.shape[0] / int(sr)) if int(sr) > 0 else 0.0
    if min_duration_sec > 0.0 and duration_sec < float(min_duration_sec):
        raise ValueError(
            f"speaker reference audio must be at least {float(min_duration_sec):.1f}s; "
            f"got {duration_sec:.3f}s from {wav_path}"
        )

    target_sr = 16000
    if int(sr) != target_sr:
        try:
            import torchaudio.functional as AF

            wav_t = torch.from_numpy(wav).float()
            wav = AF.resample(wav_t, int(sr), target_sr).cpu().numpy()
        except Exception:
            from scipy.signal import resample_poly

            gcd = np.gcd(int(sr), target_sr)
            wav = resample_poly(wav, target_sr // gcd, int(sr) // gcd).astype(np.float32)

    segments: list[np.ndarray] = []
    if include_full and (
        float(full_clip_max_seconds) <= 0.0 or duration_sec <= float(full_clip_max_seconds)
    ):
        segments.append(wav)
    if window_sec > 0.0:
        window_samples = int(round(float(window_sec) * target_sr))
        hop_samples = int(round(float(hop_sec if hop_sec > 0.0 else window_sec) * target_sr))
        if window_samples <= 0 or hop_samples <= 0:
            raise ValueError("window_sec and hop_sec must produce positive sample counts")
        if wav.shape[0] >= window_samples:
            starts = list(range(0, wav.shape[0] - window_samples + 1, hop_samples))
            final_start = wav.shape[0] - window_samples
            if not starts or starts[-1] != final_start:
                starts.append(final_start)
            if int(max_windows) > 0 and len(starts) > int(max_windows):
                selected = np.linspace(0, len(starts) - 1, num=int(max_windows), dtype=np.int64)
                starts = [starts[int(index)] for index in selected]
            segments.extend(wav[start : start + window_samples] for start in starts)
    if not segments:
        segments.append(wav)

    max_len = max(int(seg.shape[0]) for seg in segments)
    batch = np.zeros((len(segments), max_len), dtype=np.float32)
    lengths = []
    for i, seg in enumerate(segments):
        batch[i, : int(seg.shape[0])] = seg.astype(np.float32, copy=False)
        lengths.append(float(seg.shape[0]) / float(max_len))

    if classifier is None:
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except Exception as exc:  # pragma: no cover - optional inference dep
            raise RuntimeError(
                "speaker reference audio mode requires speechbrain; "
                "install the training/inference extras first"
            ) from exc
        classifier = EncoderClassifier.from_hparams(source=model_id, run_opts={"device": device})
    x = torch.as_tensor(batch, dtype=torch.float32, device=device)
    wav_lens = torch.as_tensor(lengths, dtype=torch.float32, device=device)
    emb = classifier.encode_batch(x, wav_lens=wav_lens).reshape(len(segments), -1).float().cpu()
    emb = torch.nn.functional.normalize(emb, dim=1)
    return torch.nn.functional.normalize(emb.mean(dim=0), dim=0)
