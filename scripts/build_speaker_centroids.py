#!/usr/bin/env python3
"""Build per-speaker ECAPA centroids for BlueMagpie v1 speaker conditioning.

For each ``speaker_id`` it samples up to ``--clips-per-speaker`` utterances,
runs them through an ECAPA-TDNN speaker encoder, L2-normalizes and averages the
embeddings, then L2-normalizes the mean into a single denoised identity vector.
The output table maps speaker_id -> centroid and is consumed by
``train_bluemagpie.py --speaker-centroids``.

Cost is O(num_speakers x clips_per_speaker), NOT O(num_utterances), so the
runtime is controlled by the number of speakers sampled rather than corpus size.

Example:
    python scripts/build_speaker_centroids.py \
        --dataset /path/to/private_parquet_dataset --split train \
        --out checkpoints/private_speaker_centroids.pt

Rights note: the centroid table is a derived speaker artifact. Keep it local
unless the speaker and data rights are cleared for the intended release.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


def get_encoder(model_id: str, device: str):
    """Load an ECAPA-TDNN encoder. Returns a fn(wav_1d, sr) -> [D] embedding."""
    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except Exception as e:  # pragma: no cover - heavy optional dep
        raise SystemExit(
            f"speechbrain is required for centroid extraction ({e}). "
            "Install with: pip install speechbrain"
        )
    import torchaudio.functional as AF

    classifier = EncoderClassifier.from_hparams(source=model_id, run_opts={"device": device})
    target_sr = 16000

    @torch.no_grad()
    def embed(wav: np.ndarray, sr: int) -> torch.Tensor:
        x = torch.as_tensor(wav, dtype=torch.float32)
        if x.dim() > 1:
            x = x.mean(dim=-1)
        if sr != target_sr:
            x = AF.resample(x, sr, target_sr)
        emb = classifier.encode_batch(x.unsqueeze(0).to(device)).reshape(-1)  # [D]
        return torch.nn.functional.normalize(emb, dim=0).cpu()

    return embed


def local_parquet_files(root: Path, split: str) -> list[Path]:
    patterns = [
        root / "data" / split / "*.parquet",
        root / "data" / f"{split}-*.parquet",
        root / split / "*.parquet",
        root / f"{split}-*.parquet",
    ]
    files: list[Path] = []
    for pattern in patterns:
        files.extend(sorted(pattern.parent.glob(pattern.name)))
    return sorted(dict.fromkeys(files))


def load_audio_dataset(dataset: str, split: str, audio_column: str):
    from datasets import Audio, load_dataset

    root = Path(dataset)
    if root.exists():
        files = local_parquet_files(root, split)
        if not files:
            raise SystemExit(f"no local parquet files found for split={split!r} under {root}")
        ds = load_dataset("parquet", data_files={split: [str(p) for p in files]}, split=split, streaming=True)
    else:
        ds = load_dataset(dataset, split=split, streaming=True)
    return ds.cast_column(audio_column, Audio(sampling_rate=16000))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="HF dataset id or local path (parquet)")
    parser.add_argument("--split", default="train")
    parser.add_argument("--out", required=True, help="output .pt table")
    parser.add_argument("--speaker-column", default="speaker_id")
    parser.add_argument("--audio-column", default="audio")
    parser.add_argument("--clips-per-speaker", type=int, default=30)
    parser.add_argument("--min-duration", type=float, default=3.0)
    parser.add_argument("--max-duration", type=float, default=10.0)
    parser.add_argument("--ecapa-model", default="speechbrain/spkrec-ecapa-voxceleb")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-speakers", type=int, default=0, help="0 = all")
    args = parser.parse_args()

    # Stream so the full corpus is never materialized; we early-stop per speaker.
    ds = load_audio_dataset(args.dataset, args.split, args.audio_column)

    embed = get_encoder(args.ecapa_model, args.device)

    sums: dict = {}
    counts: dict = defaultdict(int)
    done = set()
    seen = 0

    for row in ds:
        sid = row.get(args.speaker_column, row.get("speaker"))
        if sid is None:
            raise KeyError(f"missing speaker column {args.speaker_column!r} and fallback 'speaker'")
        if sid in done:
            continue
        dur = row.get("duration")
        if dur is not None and not (args.min_duration <= float(dur) <= args.max_duration):
            continue
        audio = row[args.audio_column]
        try:
            emb = embed(np.asarray(audio["array"], dtype=np.float32), int(audio["sampling_rate"]))
        except Exception as e:
            print(f"[warn] skip clip for speaker {sid}: {e}", file=sys.stderr)
            continue

        sums[sid] = emb if sid not in sums else sums[sid] + emb
        counts[sid] += 1
        seen += 1
        if counts[sid] >= args.clips_per_speaker:
            done.add(sid)
            if args.max_speakers and len(done) >= args.max_speakers:
                break
        if seen % 1000 == 0:
            print(f"  processed {seen} clips, {len(counts)} speakers ({len(done)} complete)", file=sys.stderr)

    speaker_ids = sorted(sums.keys(), key=lambda x: (str(type(x)), x))
    centroids = torch.stack(
        [torch.nn.functional.normalize(sums[sid] / max(counts[sid], 1), dim=0) for sid in speaker_ids]
    )
    dim = centroids.shape[1]
    torch.save({"speaker_ids": speaker_ids, "centroids": centroids, "dim": dim}, args.out)
    print(
        f"Saved {len(speaker_ids)} centroids (dim={dim}) to {args.out}; "
        f"min clips/speaker={min(counts.values())}, max={max(counts.values())}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
