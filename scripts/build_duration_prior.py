#!/usr/bin/env python3
"""Build a versioned text-only quantile duration prior from calibration data."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from bluemagpie import BlueMagpieModel
from bluemagpie.duration_prior import DurationExample, fit_quantile_duration_prior
from bluemagpie.text_normalization import normalize_tts_text


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(value)
    return rows


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _text_fingerprints(rows: list[dict[str, Any]], text_field: str) -> set[str]:
    fingerprints = set()
    for row in rows:
        text = normalize_tts_text(str(row.get(text_field) or ""))
        if text:
            fingerprints.add(hashlib.sha256(text.encode("utf-8")).hexdigest())
    return fingerprints


def assert_source_is_disjoint(
    source_path: str | Path,
    source_rows: list[dict[str, Any]],
    *,
    forbidden_manifests: list[str],
    forbidden_source_hashes: list[str],
    text_field: str,
) -> None:
    source_path = Path(source_path).expanduser().resolve()
    source_file_hash = file_sha256(source_path)
    forbidden_hashes = {value.lower() for value in forbidden_source_hashes}
    if source_file_hash.lower() in forbidden_hashes:
        raise ValueError("calibration source matches a forbidden release-evaluation source hash")

    source_texts = _text_fingerprints(source_rows, text_field)
    for forbidden in forbidden_manifests:
        forbidden_path = Path(forbidden).expanduser().resolve()
        if forbidden_path == source_path or file_sha256(forbidden_path) == source_file_hash:
            raise ValueError("release evaluation manifest cannot be used as duration-prior calibration data")
        overlap = source_texts & _text_fingerprints(read_jsonl(forbidden_path), text_field)
        if overlap:
            raise ValueError(
                "duration-prior calibration text overlaps the forbidden release evaluation manifest "
                f"({len(overlap)} normalized texts)"
            )


def _audio_path(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("path", "audio", "file"):
            if value.get(key):
                return str(value[key])
    return ""


@torch.inference_mode()
def target_latent_steps(model: BlueMagpieModel, audio_path: str) -> int:
    latent = model._encode_wav(audio_path, padding_mode="right")
    if not isinstance(latent, torch.Tensor) or latent.ndim < 1:
        raise ValueError(f"AudioVAE did not return a latent sequence for {audio_path!r}")
    return max(1, int(latent.shape[0]))


def build_examples(args: argparse.Namespace, rows: list[dict[str, Any]]) -> list[DurationExample]:
    model = None
    examples: list[DurationExample] = []
    for index, row in enumerate(rows):
        if args.max_samples > 0 and len(examples) >= args.max_samples:
            break
        text = str(row.get(args.text_field) or "").strip()
        if not text:
            continue
        steps = row.get(args.target_steps_field)
        if steps is None:
            steps = row.get("latent_steps")
        if steps is None and args.latent_step_seconds > 0:
            duration = row.get(args.duration_field)
            if duration is None:
                audio_path = _audio_path(row.get(args.audio_field))
                if not audio_path:
                    raise ValueError(
                        f"row {index} needs {args.duration_field!r} or {args.audio_field!r} "
                        "for latent-step time quantization"
                    )
                import soundfile as sf

                info = sf.info(audio_path)
                duration = info.frames / float(info.samplerate)
            steps = max(1, int(math.ceil(float(duration) / args.latent_step_seconds)))
        if steps is None:
            audio_path = _audio_path(row.get(args.audio_field))
            if not audio_path:
                raise ValueError(
                    f"row {index} needs {args.target_steps_field!r}, 'latent_steps', or {args.audio_field!r}"
                )
            if not args.checkpoint:
                raise ValueError("--checkpoint is required when target latent steps are not precomputed")
            if model is None:
                model = BlueMagpieModel.from_local(
                    args.checkpoint,
                    training=False,
                    device=args.device,
                )
            steps = target_latent_steps(model, audio_path)
        examples.append(DurationExample.from_text(text, int(steps)))
    return examples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="training/calibration JSONL manifest")
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-role", required=True, choices=("training", "calibration"))
    parser.add_argument("--checkpoint", default="", help="required only when rows contain audio instead of steps")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--audio-field", default="audio")
    parser.add_argument("--target-steps-field", default="target_latent_steps")
    parser.add_argument("--duration-field", default="duration")
    parser.add_argument(
        "--latent-step-seconds",
        type=float,
        default=0.0,
        help="quantize row duration/audio length to latent steps; 0 uses precomputed steps or AudioVAE",
    )
    parser.add_argument(
        "--forbidden-manifest",
        action="append",
        default=[],
        help="release-evaluation manifest that must be path/hash/text-disjoint; repeatable",
    )
    parser.add_argument(
        "--forbidden-source-hash",
        action="append",
        default=[],
        help="SHA-256 of a source that must never be used for fitting; repeatable",
    )
    parser.add_argument("--bucket-width", type=int, default=4)
    parser.add_argument("--min-bucket-count", type=int, default=8)
    parser.add_argument("--min-group-count", type=int, default=24)
    parser.add_argument("--shrinkage-strength", type=float, default=16.0)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()
    if not args.forbidden_manifest and not args.forbidden_source_hash:
        parser.error("provide --forbidden-manifest or --forbidden-source-hash to guard the release eval")
    if args.bucket_width < 1 or args.min_bucket_count < 1 or args.min_group_count < 1:
        parser.error("bucket and group counts must be positive")
    if args.shrinkage_strength < 0:
        parser.error("--shrinkage-strength must be non-negative")
    if args.latent_step_seconds < 0:
        parser.error("--latent-step-seconds must be non-negative")
    if args.cv_folds < 2:
        parser.error("--cv-folds must be at least 2")
    return args


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.manifest)
    assert_source_is_disjoint(
        args.manifest,
        rows,
        forbidden_manifests=args.forbidden_manifest,
        forbidden_source_hashes=args.forbidden_source_hash,
        text_field=args.text_field,
    )
    examples = build_examples(args, rows)
    artifact = fit_quantile_duration_prior(
        examples,
        source_role=args.source_role,
        source_hash=file_sha256(args.manifest),
        bucket_width=args.bucket_width,
        min_bucket_count=args.min_bucket_count,
        min_group_count=args.min_group_count,
        shrinkage_strength=args.shrinkage_strength,
        cv_folds=args.cv_folds,
    )
    artifact["source"]["target_step_derivation"] = (
        "duration_quantization"
        if args.latent_step_seconds > 0
        else "precomputed_or_audiovae"
    )
    artifact["source"]["latent_step_seconds"] = (
        float(args.latent_step_seconds) if args.latent_step_seconds > 0 else None
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "sample_count": len(examples),
                "source_sha256": artifact["source"]["sha256"],
                "cross_validation": artifact["cross_validation"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
