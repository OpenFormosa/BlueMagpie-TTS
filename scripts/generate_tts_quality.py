#!/usr/bin/env python3
"""Generate and select a high-quality BlueMagpie-TTS candidate.

This is the slower production-quality path. It generates several candidates,
transcribes each one, measures speaker similarity, and promotes the candidate
with the lowest ASR/speaker score. The ordinary single-candidate generator
remains available in ``scripts/generate_tts.py``.
"""

from __future__ import annotations

import argparse
import json
import secrets
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import soundfile as sf

from bluemagpie.audio import apply_loudness_floor
from bluemagpie.text_normalization import normalize_tts_text

try:
    from scripts.evaluate_stability import run_evaluation
except ModuleNotFoundError:  # Direct ``python scripts/...`` execution.
    from evaluate_stability import run_evaluation


def read_text_arg(text: str, text_file: str) -> str:
    if text_file:
        return Path(text_file).read_text(encoding="utf-8").strip()
    return text.strip()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", default="")
    parser.add_argument("--text-file", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--mode",
        required=True,
        choices=("centroid-only", "speaker-reference-audio-only"),
    )
    parser.add_argument("--speaker-centroids", default="")
    parser.add_argument("--speaker-id", default="")
    parser.add_argument("--speaker-reference-wav", default="")
    parser.add_argument("--candidates", type=int, default=10)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--candidate-speaker-weight", type=float, default=0.05)
    parser.add_argument("--candidate-boundary-speaker-weight", type=float, default=0.1)
    parser.add_argument("--candidate-max-boundary-speaker-drop", type=float, default=0.03)
    parser.add_argument("--candidate-truncation-penalty", type=float, default=1.0)
    parser.add_argument(
        "--allow-boundary-fallback",
        action="store_true",
        help="allow output when no candidate passes the configured speaker-boundary gate",
    )
    parser.add_argument(
        "--candidate-dir",
        default="",
        help="optional directory that preserves every candidate and the evaluation report",
    )
    parser.add_argument("--metadata-out", default="")

    parser.add_argument("--asr-backend", default="whisper", help="command, whisper, or module:function")
    parser.add_argument("--asr-command", default="", help="command template containing {wav}")
    parser.add_argument("--asr-model", default="", help="local or Hugging Face Whisper checkpoint")
    parser.add_argument("--asr-device", default="cuda")
    parser.add_argument("--asr-chunk-sec", type=float, default=30.0)
    parser.add_argument("--asr-chunk-overlap-sec", type=float, default=1.0)
    parser.add_argument("--speaker-encoder", default="speechbrain/spkrec-ecapa-voxceleb")
    parser.add_argument("--speaker-encoder-device", default="cpu")
    parser.add_argument("--speaker-window-sec", type=float, default=3.0)
    parser.add_argument("--speaker-hop-sec", type=float, default=1.5)
    parser.add_argument("--speaker-max-windows", type=int, default=12)

    parser.add_argument("--device", default="cuda")
    parser.add_argument("--inference-timesteps", type=int, default=10)
    parser.add_argument("--cfg-value", type=float, default=2.0)
    parser.add_argument("--min-len", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=300)
    parser.add_argument("--stop-threshold", type=float, default=0.65)
    parser.add_argument("--stop-consecutive", type=int, default=2)
    parser.add_argument("--target-chars-per-sec", type=float, default=4.2)
    parser.add_argument("--chunk-chars", type=int, default=0)
    parser.add_argument("--min-chunk-chars", type=int, default=12)
    parser.add_argument("--chunk-pause-sec", type=float, default=0.35)
    parser.add_argument("--crossfade-ms", type=float, default=80.0)
    parser.add_argument("--chunk-edge-fade-ms", type=float, default=80.0)
    parser.add_argument("--chunk-rms-match-db", type=float, default=4.0)
    parser.add_argument("--continuation-context-sec", type=float, default=0.0)
    parser.add_argument("--continuation-prefix-text-units", type=int, default=25)
    parser.add_argument("--fixed-chunk-seed", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--min-rms", type=float, default=0.07)
    parser.add_argument("--peak-limit", type=float, default=0.95)
    parser.add_argument("--max-gain", type=float, default=3.0)
    args = parser.parse_args(argv)

    args.target_text = normalize_tts_text(read_text_arg(args.text, args.text_file))
    if not args.target_text:
        parser.error("pass --text or --text-file")
    if args.candidates < 2:
        parser.error("--candidates must be >= 2; use generate_tts.py for one candidate")
    if (
        args.candidate_speaker_weight < 0
        or args.candidate_boundary_speaker_weight < 0
        or args.candidate_truncation_penalty < 0
    ):
        parser.error("candidate weights must be non-negative")
    if args.asr_backend == "none":
        parser.error("quality candidate selection requires an ASR backend")
    if args.asr_backend == "whisper" and not args.asr_model:
        parser.error("--asr-model is required for the whisper backend")
    if args.asr_backend == "command" and "{wav}" not in args.asr_command:
        parser.error("--asr-command must contain {wav}")
    if args.mode == "centroid-only":
        if not args.speaker_centroids or not args.speaker_id:
            parser.error("centroid-only requires --speaker-centroids and --speaker-id")
        if args.speaker_reference_wav:
            parser.error("centroid-only cannot use --speaker-reference-wav")
    else:
        if not args.speaker_reference_wav:
            parser.error("speaker-reference-audio-only requires --speaker-reference-wav")
        if args.speaker_centroids or args.speaker_id:
            parser.error("speaker-reference-audio-only cannot use centroid arguments")
    return args


def _evaluation_args(
    args: argparse.Namespace,
    *,
    output_dir: Path,
    manifest: Path,
) -> SimpleNamespace:
    return SimpleNamespace(
        checkpoint=args.checkpoint,
        output_dir=str(output_dir),
        text_manifest=str(manifest),
        target_audio_manifest="",
        reference_wav=args.speaker_reference_wav,
        speaker_centroids=args.speaker_centroids,
        speaker_id=args.speaker_id,
        mode=(
            "centroid-only"
            if args.mode == "centroid-only"
            else "speaker-reference-embedding"
        ),
        num_seeds=args.candidates,
        seed=args.seed if args.seed >= 0 else secrets.randbelow(2**31 - args.candidates),
        max_texts=1,
        chunked_long_form=args.chunk_chars > 0,
        chunk_chars=args.chunk_chars,
        min_chunk_chars=args.min_chunk_chars,
        chunk_pause_sec=args.chunk_pause_sec,
        crossfade_ms=args.crossfade_ms,
        chunk_edge_fade_ms=args.chunk_edge_fade_ms,
        chunk_rms_match_db=args.chunk_rms_match_db,
        continuation_context_sec=args.continuation_context_sec,
        continuation_prefix_text_units=args.continuation_prefix_text_units,
        fixed_chunk_seed=args.fixed_chunk_seed,
        target_chars_per_sec=args.target_chars_per_sec,
        asr_backend=args.asr_backend,
        asr_command=args.asr_command,
        asr_model=args.asr_model,
        asr_device=args.asr_device,
        asr_chunk_sec=args.asr_chunk_sec,
        asr_chunk_overlap_sec=args.asr_chunk_overlap_sec,
        speaker_encoder_backend="ecapa",
        speaker_encoder=args.speaker_encoder,
        speaker_encoder_device=args.speaker_encoder_device,
        speaker_window_sec=args.speaker_window_sec,
        speaker_hop_sec=args.speaker_hop_sec,
        speaker_max_windows=args.speaker_max_windows,
        device=args.device,
        deterministic_kernels=False,
        inference_timesteps=args.inference_timesteps,
        cfg_value=args.cfg_value,
        min_len=args.min_len,
        max_len=args.max_len,
        stop_threshold=args.stop_threshold,
        stop_consecutive=args.stop_consecutive,
        stop_progress_scale=None,
        stop_progress_bias=None,
        stop_progress_source="speech_units",
        duration_stop_guidance="off",
        duration_prior_path="",
        duration_lower_quantile="q05",
        duration_upper_quantile="q99",
        duration_hazard_strength=1.0,
        duration_head_lower_ratio=0.9,
        duration_head_upper_ratio=1.4,
        duration_force_upper=True,
        collect_stop_probs=True,
        retry_badcase=False,
        retry_badcase_max_times=1,
        retry_badcase_ratio_threshold=6.0,
        oracle_window_steps=2,
        duration_variant=None,
        normal_only=True,
        leakage_margin=0.05,
        asr_outlier_cer=0.5,
        candidate_rerank="asr-speaker",
        candidate_speaker_weight=args.candidate_speaker_weight,
        candidate_boundary_speaker_weight=args.candidate_boundary_speaker_weight,
        candidate_max_boundary_speaker_drop=args.candidate_max_boundary_speaker_drop,
        candidate_truncation_penalty=args.candidate_truncation_penalty,
    )


def run_quality_generation(
    args: argparse.Namespace,
    *,
    evaluator: Callable[..., tuple[list[dict[str, Any]], dict[str, Any]]] = run_evaluation,
) -> dict[str, Any]:
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def execute(work_dir: Path) -> dict[str, Any]:
        work_dir.mkdir(parents=True, exist_ok=True)
        manifest = work_dir / "request.jsonl"
        manifest.write_text(
            json.dumps({"id": "request", "text": args.target_text}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        records, summary = evaluator(
            _evaluation_args(args, output_dir=work_dir, manifest=manifest)
        )
        boundary_fallback_count = int(summary.get("selected_boundary_fallback_count") or 0)
        if boundary_fallback_count and not args.allow_boundary_fallback:
            raise RuntimeError(
                "no candidate passed the speaker-boundary gate; increase --candidates, "
                "adjust chunking, or explicitly pass --allow-boundary-fallback"
            )
        selected = [
            record
            for record in records
            if record.get("candidate_selected") and record.get("duration_variant") == "normal"
        ]
        if len(selected) != 1:
            raise RuntimeError(f"expected exactly one selected candidate, got {len(selected)}")
        selected_record = selected[0]
        wav, sample_rate = sf.read(selected_record["output_wav_path"], dtype="float32")
        wav, loudness = apply_loudness_floor(
            wav,
            min_rms=args.min_rms,
            peak_limit=args.peak_limit,
            max_gain=args.max_gain,
        )
        sf.write(out, wav, sample_rate)
        metadata = {
            "checkpoint": args.checkpoint,
            "mode": args.mode,
            "candidate_count": args.candidates,
            "selected_seed": selected_record["seed"],
            "selected_cer": selected_record.get("cer"),
            "selected_wer": selected_record.get("wer"),
            "selected_speaker_similarity": (
                selected_record.get("speaker_similarity_to_reference")
                if args.mode == "speaker-reference-audio-only"
                else selected_record.get("speaker_similarity_to_centroid")
            ),
            "selected_chars_per_sec": selected_record.get("chars_per_sec"),
            "selected_stop_reason": selected_record.get("stop_reason"),
            "boundary_fallback_count": boundary_fallback_count,
            "loudness": loudness,
            "evaluation_summary": summary,
        }
        metadata_path = Path(args.metadata_out) if args.metadata_out else out.with_suffix(out.suffix + ".json")
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return metadata

    if args.candidate_dir:
        work_dir = Path(args.candidate_dir)
        if work_dir.exists() and any(work_dir.iterdir()):
            raise FileExistsError(f"candidate directory is not empty: {work_dir}")
        return execute(work_dir)
    with tempfile.TemporaryDirectory(prefix="bluemagpie-quality-") as temporary:
        return execute(Path(temporary))


def main() -> None:
    args = parse_args()
    metadata = run_quality_generation(args)
    print(
        f"wrote {args.out} candidates={args.candidates} selected_seed={metadata['selected_seed']} "
        f"cer={metadata['selected_cer']} speaker_similarity={metadata['selected_speaker_similarity']}"
    )


if __name__ == "__main__":
    main()
