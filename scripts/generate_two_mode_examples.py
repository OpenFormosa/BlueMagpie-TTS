#!/usr/bin/env python3
"""Generate side-by-side examples for the release BlueMagpie speaker modes.

The release surface is intentionally limited to two modes:

- centroid-only
- speaker-reference-audio-only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from bluemagpie.audio import apply_loudness_floor
from bluemagpie import BlueMagpieModel, speaker_embedding_from_wav


def load_speaker_centroid(path: str, speaker_id: str) -> torch.Tensor:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(blob, dict) and "centroids" in blob and "speaker_ids" in blob:
        speaker_ids = [str(sid) for sid in blob["speaker_ids"]]
        if speaker_id not in speaker_ids:
            raise KeyError(f"speaker_id={speaker_id!r} not found in {path}")
        return blob["centroids"][speaker_ids.index(speaker_id)].float()
    if isinstance(blob, dict) and speaker_id in blob:
        return torch.as_tensor(blob[speaker_id]).float()
    raise TypeError(f"Unsupported speaker centroid table: {path}")


def write_wav(
    path: Path,
    audio: torch.Tensor,
    sample_rate: int,
    *,
    min_rms: float,
    peak_limit: float,
    max_gain: float,
) -> dict[str, float]:
    wav = audio.detach().cpu().float().numpy().reshape(-1)
    wav, loudness = apply_loudness_floor(
        wav,
        min_rms=min_rms,
        peak_limit=peak_limit,
        max_gain=max_gain,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, wav, sample_rate)
    return {
        "samples": int(wav.shape[0]),
        "peak": loudness["peak"],
        "rms": loudness["rms"],
        "loudness_gain": loudness["gain"],
        "duration_sec": float(wav.shape[0] / sample_rate),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--speaker-centroids", required=True)
    parser.add_argument("--speaker-id", required=True)
    parser.add_argument("--reference-wav", required=True, help="reference wav/flac; must be at least 3 seconds")
    parser.add_argument(
        "--reference-audio-conditioning",
        default="speaker-embedding",
        choices=["speaker-embedding", "tokens"],
        help=(
            "speaker-reference-audio-only backend; speaker-embedding is production, "
            "tokens is an experimental raw-prefix backend"
        ),
    )
    parser.add_argument("--speaker-encoder", default="speechbrain/spkrec-ecapa-voxceleb")
    parser.add_argument("--speaker-encoder-device", default="cpu")
    parser.add_argument(
        "--speaker-reference-window-sec",
        type=float,
        default=3.0,
        help="average speaker embeddings over reference windows of this length; 0 uses one full-clip embedding",
    )
    parser.add_argument(
        "--speaker-reference-hop-sec",
        type=float,
        default=1.5,
        help="hop size for --speaker-reference-window-sec; 0 uses non-overlapping windows",
    )
    parser.add_argument("--speaker-prompt", default="", help="deprecated and ignored; prompt-only is not a release mode")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--inference-timesteps", type=int, default=10)
    parser.add_argument("--cfg-value", type=float, default=2.0)
    parser.add_argument("--min-len", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=2000)
    parser.add_argument("--stop-threshold", type=float, default=0.65)
    parser.add_argument("--stop-consecutive", type=int, default=2)
    parser.add_argument("--retry-badcase-max-times", type=int, default=3)
    parser.add_argument("--retry-badcase-ratio-threshold", type=float, default=4.0)
    parser.add_argument("--min-rms", type=float, default=0.07, help="raise generated examples to this RMS floor")
    parser.add_argument("--peak-limit", type=float, default=0.95, help="peak cap after loudness normalization")
    parser.add_argument("--max-gain", type=float, default=3.0, help="maximum gain used by --min-rms")
    args = parser.parse_args()

    texts = [
        "這是第一個兩模式語音合成測試，請確認說話者是否穩定，內容是否清楚。",
        "今天的 meeting 先取消一次，這只是 AI TTS code switching 測試，不是真實通知。",
        "如果長一點的句子包含 transformer、speaker similarity 和語速控制，模型仍然需要保持自然的台灣華語節奏。",
    ]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    centroid = load_speaker_centroid(args.speaker_centroids, args.speaker_id)
    model = BlueMagpieModel.from_local(args.checkpoint, training=False, device=args.device)
    reference_kwargs = (
        {
            "speaker_centroid": speaker_embedding_from_wav(
                args.reference_wav,
                model_id=args.speaker_encoder,
                device=args.speaker_encoder_device,
                window_sec=args.speaker_reference_window_sec,
                hop_sec=args.speaker_reference_hop_sec,
            )
        }
        if args.reference_audio_conditioning == "speaker-embedding"
        else {"reference_wav_path": args.reference_wav}
    )

    modes = [
        ("centroid-only", {"speaker_centroid": centroid}),
        ("speaker-reference-audio-only", reference_kwargs),
    ]
    records = []
    for mode, speaker_kwargs in modes:
        for idx, text in enumerate(texts, start=1):
            wav_path = out_dir / mode / f"{idx:02d}.wav"
            audio = model.generate(
                target_text=text,
                min_len=args.min_len,
                max_len=args.max_len,
                inference_timesteps=args.inference_timesteps,
                cfg_value=args.cfg_value,
                retry_badcase=True,
                retry_badcase_max_times=args.retry_badcase_max_times,
                retry_badcase_ratio_threshold=args.retry_badcase_ratio_threshold,
                stop_threshold=args.stop_threshold,
                stop_consecutive=args.stop_consecutive,
                **speaker_kwargs,
            )
            stats = write_wav(
                wav_path,
                audio,
                int(model.sample_rate),
                min_rms=args.min_rms,
                peak_limit=args.peak_limit,
                max_gain=args.max_gain,
            )
            record = {
                "mode": mode,
                "index": idx,
                "text": text,
                "wav": str(wav_path),
                "checkpoint": args.checkpoint,
                "speaker_id": args.speaker_id,
                "reference_wav": args.reference_wav if mode == "speaker-reference-audio-only" else "",
                "reference_audio_conditioning": (
                    args.reference_audio_conditioning if mode == "speaker-reference-audio-only" else ""
                ),
                **stats,
            }
            records.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)

    (out_dir / "manifest.jsonl").write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
