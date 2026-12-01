#!/usr/bin/env python3
"""Generate BlueMagpie-TTS audio with one explicit conditioning mode.

Supported modes:

- centroid-only: use a precomputed speaker centroid table and speaker id.
- speaker-reference-audio-only: extract a windowed speaker embedding from a
  wav/flac once per request, with no reference transcript. An experimental raw
  reference-token backend remains available explicitly.
"""

from __future__ import annotations

import argparse
import math
import random
import secrets
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from bluemagpie.audio import apply_loudness_floor, fade_internal_chunk_edges, match_chunk_rms
from bluemagpie import BlueMagpieModel, speaker_embedding_from_wav
from bluemagpie.text_normalization import count_speech_units, normalize_tts_text


def set_generation_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def scale_speaker_residual_gate(model, scale: float) -> float | None:
    """Apply an inference-only multiplier to the effective residual speaker gate."""

    scale = float(scale)
    if not math.isfinite(scale) or not 0.0 <= scale <= 1.0:
        raise ValueError("speaker residual gate scale must be finite and in [0, 1]")
    gate = getattr(model, "spk_res_gate", None)
    if gate is None:
        if scale != 1.0:
            raise ValueError("speaker residual gate scaling requires a checkpoint with spk_res_gate")
        return None
    with torch.no_grad():
        effective_gate = torch.tanh(gate.detach().float()) * scale
        gate.copy_(torch.atanh(effective_gate).to(device=gate.device, dtype=gate.dtype))
    return float(effective_gate.cpu().item())


def read_text_arg(text: str, text_file: str) -> str:
    if text_file:
        return Path(text_file).read_text(encoding="utf-8").strip()
    return text.strip()


def is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0x3040 <= cp <= 0x30FF
        or 0xAC00 <= cp <= 0xD7AF
    )


def normalize_word_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    ascii_buf: list[str] = []

    def flush_ascii() -> None:
        if ascii_buf:
            tokens.append("".join(ascii_buf))
            ascii_buf.clear()

    for ch in text.lower():
        if ch.isascii() and ch.isalnum():
            ascii_buf.append(ch)
        elif is_cjk(ch):
            flush_ascii()
            tokens.append(ch)
        elif ch.isspace():
            flush_ascii()
        else:
            flush_ascii()
    flush_ascii()
    return tokens


def speech_duration_units(text: str) -> int:
    return count_speech_units(text)


def estimate_bluemagpie_step_sec(model, sample_rate: int) -> float | None:
    patch_size = int(getattr(model, "patch_size", 0) or getattr(getattr(model, "config", None), "patch_size", 0) or 0)
    audio_vae = getattr(model, "audio_vae", None)
    decode_chunk = int(
        getattr(model, "_decode_chunk_size", 0)
        or getattr(audio_vae, "decode_chunk_size", 0)
        or getattr(audio_vae, "chunk_size", 0)
        or 0
    )
    if patch_size <= 0 or decode_chunk <= 0 or sample_rate <= 0:
        return None
    return float(patch_size * decode_chunk / sample_rate)


def target_cps_min_len(
    text: str,
    target_cps: float,
    step_sec: float | None,
    base_min_len: int,
    stop_consecutive: int = 1,
) -> int:
    if target_cps <= 0.0 or not step_sec or step_sec <= 0.0:
        return int(base_min_len)
    units = speech_duration_units(text)
    if units <= 0:
        return int(base_min_len)
    target_steps = int(math.ceil((units / target_cps) / step_sec))
    earliest_stop_offset = max(1, int(stop_consecutive)) + 1
    return max(int(base_min_len), max(0, target_steps - earliest_stop_offset))


def _hard_split_text(text: str, max_chars: int, min_chunk_chars: int = 12) -> list[str]:
    chunks: list[str] = []
    remaining = text.strip()
    min_chunk_chars = max(1, min(int(min_chunk_chars), max(1, int(max_chars))))
    soft_breaks = "，,、；;：: "
    while len(remaining) > max_chars:
        window = remaining[: max_chars + 1]
        split_at = -1
        for ch in soft_breaks:
            split_at = max(split_at, window.rfind(ch))
        if split_at < min_chunk_chars:
            cut = max_chars
        else:
            cut = split_at if window[split_at].isspace() else split_at + 1
        tail_len = len(remaining) - cut
        if 0 < tail_len < min_chunk_chars and len(remaining) >= 2 * min_chunk_chars:
            cut = len(remaining) - min_chunk_chars
        chunk = remaining[:cut].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[cut:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks


def split_text_for_tts(
    text: str,
    max_chars: int,
    extra_break_chars: str = "",
    min_chunk_chars: int = 12,
) -> list[str]:
    extra_break_chars = extra_break_chars or ""
    if (max_chars <= 0 or len(text) <= max_chars) and not extra_break_chars:
        return [text]

    sentence_breaks = "".join(dict.fromkeys(f"。！？!?；;{extra_break_chars}"))
    units: list[str] = []
    buf: list[str] = []
    for ch in text:
        buf.append(ch)
        if ch in sentence_breaks:
            unit = "".join(buf).strip()
            if unit:
                units.append(unit)
            buf.clear()
    tail = "".join(buf).strip()
    if tail:
        units.append(tail)
    if max_chars <= 0:
        return units or [text]

    chunks: list[str] = []
    current = ""
    for unit in units:
        pieces = (
            _hard_split_text(unit, max_chars, min_chunk_chars)
            if max_chars > 0 and len(unit) > max_chars
            else [unit]
        )
        for piece in pieces:
            if max_chars > 0 and current and len(current) + len(piece) > max_chars:
                chunks.append(current)
                current = piece
            else:
                current = f"{current}{piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks or [text]


def punctuation_pause_seconds(text: str, fallback: float) -> float:
    stripped = text.rstrip()
    if not stripped:
        return max(0.0, float(fallback))
    final = stripped[-1]
    if final in "，,、":
        return 0.15
    if final in "；;：:":
        return 0.23
    if final in "。！？.!?":
        return 0.35
    return max(0.0, float(fallback))


def speech_unit_suffix(text: str, max_units: int) -> str:
    """Return the shortest text suffix containing at most ``max_units``."""

    text = str(text)
    max_units = max(1, int(max_units))
    if count_speech_units(text) <= max_units:
        return text
    for start in range(len(text)):
        suffix = text[start:]
        if count_speech_units(suffix) <= max_units:
            return suffix.lstrip()
    return text[-1:]


def join_audio_chunks(
    chunks: list[np.ndarray],
    pauses: list[int],
    *,
    crossfade_samples: int = 0,
) -> np.ndarray:
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    output = np.asarray(chunks[0], dtype=np.float32).copy()
    for idx, next_chunk in enumerate(chunks[1:]):
        next_chunk = np.asarray(next_chunk, dtype=np.float32).copy()
        pause_samples = max(0, int(pauses[idx] if idx < len(pauses) else 0))
        crossfade = min(max(0, int(crossfade_samples)), output.size, next_chunk.size)
        if pause_samples > 0:
            if crossfade > 0:
                output[-crossfade:] *= np.linspace(1.0, 0.0, crossfade, endpoint=True, dtype=np.float32)
                next_chunk[:crossfade] *= np.linspace(0.0, 1.0, crossfade, endpoint=True, dtype=np.float32)
            output = np.concatenate((output, np.zeros(pause_samples, dtype=np.float32), next_chunk))
        elif crossfade > 0:
            fade_out = np.linspace(1.0, 0.0, crossfade, endpoint=False, dtype=np.float32)
            fade_in = 1.0 - fade_out
            overlap = output[-crossfade:] * fade_out + next_chunk[:crossfade] * fade_in
            output = np.concatenate((output[:-crossfade], overlap, next_chunk[crossfade:]))
        else:
            output = np.concatenate((output, next_chunk))
    return output.astype(np.float32, copy=False)


def load_speaker_centroid(path: str, speaker_id: str) -> torch.Tensor:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(blob, dict) and "centroids" in blob and "speaker_ids" in blob:
        speaker_ids = [str(sid) for sid in blob["speaker_ids"]]
        if speaker_id not in speaker_ids:
            raise KeyError(f"speaker_id={speaker_id!r} not found in {path}")
        return blob["centroids"][speaker_ids.index(speaker_id)].float()
    if isinstance(blob, dict):
        if speaker_id not in blob:
            raise KeyError(f"speaker_id={speaker_id!r} not found in {path}")
        return torch.as_tensor(blob[speaker_id]).float()
    raise TypeError(f"Unsupported speaker centroid table: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="BlueMagpie checkpoint directory")
    parser.add_argument("--text", default="", help="target text")
    parser.add_argument("--text-file", default="", help="UTF-8 file containing target text")
    parser.add_argument("--out", required=True, help="output wav path")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["centroid-only", "speaker-reference-audio-only"],
        help="conditioning mode; modes are intentionally mutually exclusive",
    )
    parser.add_argument("--speaker-centroids", default="", help="centroid table for centroid-only mode")
    parser.add_argument("--speaker-id", default="", help="speaker id inside --speaker-centroids")
    parser.add_argument(
        "--speaker-reference-wav",
        default="",
        help="wav/flac for speaker-reference-audio-only mode; must be at least 3 seconds",
    )
    parser.add_argument(
        "--speaker-encoder",
        default="speechbrain/spkrec-ecapa-voxceleb",
        help="ECAPA speaker encoder used by the release speaker-reference-audio-only backend",
    )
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
    parser.add_argument(
        "--speaker-reference-max-windows",
        type=int,
        default=12,
        help="uniformly sample at most this many ECAPA windows; 0 keeps every window",
    )
    parser.add_argument(
        "--speaker-reference-full-max-seconds",
        type=float,
        default=12.0,
        help="omit the full-clip ECAPA pass above this duration and use capped windows only",
    )
    parser.add_argument(
        "--reference-audio-conditioning",
        default="speaker-embedding",
        choices=["speaker-embedding", "tokens"],
        help=(
            "speaker-reference-audio-only backend. speaker-embedding is the production path; "
            "tokens is an experimental raw reference-audio prefix path."
        ),
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--inference-timesteps", type=int, default=10)
    parser.add_argument("--cfg-value", type=float, default=2.0)
    parser.add_argument(
        "--speaker-res-gate-scale",
        type=float,
        default=1.0,
        help="multiply the checkpoint's effective residual speaker gate; range [0, 1]",
    )
    parser.add_argument("--min-len", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=2000)
    parser.add_argument("--stop-threshold", type=float, default=0.65)
    parser.add_argument("--stop-consecutive", type=int, default=2)
    parser.add_argument(
        "--duration-stop-guidance",
        choices=["off", "constant", "quantile", "head"],
        default="off",
        help="optional inference-only duration guidance; head uses a trained checkpoint duration head",
    )
    parser.add_argument("--duration-prior-path", default="", help="JSON built by build_duration_prior.py")
    parser.add_argument(
        "--duration-lower-quantile",
        choices=["q05", "q50", "q95", "q99"],
        default="q05",
    )
    parser.add_argument(
        "--duration-upper-quantile",
        choices=["q05", "q50", "q95", "q99"],
        default="q99",
    )
    parser.add_argument("--duration-hazard-strength", type=float, default=1.0)
    parser.add_argument("--duration-head-lower-ratio", type=float, default=0.9)
    parser.add_argument("--duration-head-upper-ratio", type=float, default=1.4)
    parser.add_argument(
        "--remaining-guidance-strength",
        type=float,
        default=0.0,
        help="generated-context remaining-step stop guidance; 0 preserves checkpoint behavior",
    )
    parser.add_argument(
        "--remaining-stop-threshold",
        type=float,
        default=0.5,
        help="predicted remaining steps where stop guidance becomes favorable",
    )
    parser.add_argument(
        "--stop-progress-source",
        choices=("speech_units", "duration_head"),
        default="speech_units",
        help="denominator used by optional stop-progress calibration",
    )
    parser.add_argument(
        "--duration-force-upper",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="force stop at the selected upper duration quantile",
    )
    parser.add_argument("--seed", type=int, default=-1, help="generation seed; negative keeps default randomness")
    parser.add_argument(
        "--fixed-chunk-seed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="when --seed is non-negative, reuse the same seed for every text chunk",
    )
    parser.add_argument(
        "--retry-badcase",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="retry generations whose ASR/text length ratio suggests missing starts or extra tails",
    )
    parser.add_argument("--retry-badcase-max-times", type=int, default=5)
    parser.add_argument(
        "--retry-badcase-ratio-threshold",
        type=float,
        default=6.0,
        help="retry only extreme generated-latent/text ratios; this is not a generation length cap",
    )
    parser.add_argument(
        "--chunk-chars",
        type=int,
        default=0,
        help="split long target text into chunks of at most this many chars; 0 disables chunking",
    )
    parser.add_argument("--min-chunk-chars", type=int, default=12)
    parser.add_argument("--chunk-pause-sec", type=float, default=0.25, help="silence inserted between TTS chunks")
    parser.add_argument(
        "--punctuation-aware-pause",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="select pause duration from the punctuation ending each chunk",
    )
    parser.add_argument("--crossfade-ms", type=float, default=0.0)
    parser.add_argument(
        "--chunk-edge-fade-ms",
        type=float,
        default=0.0,
        help="additional fade at internal chunk edges after RMS matching; 0 disables",
    )
    parser.add_argument(
        "--chunk-rms-match-db",
        type=float,
        default=0.0,
        help="bound each later chunk's RMS adjustment toward the first chunk; 0 disables",
    )
    parser.add_argument(
        "--continuation-context-sec",
        type=float,
        default=0.0,
        help="feed this much generated audio tail into the next chunk; use with a continuation-trained checkpoint",
    )
    parser.add_argument("--continuation-prefix-text-units", type=int, default=25)
    parser.add_argument(
        "--extra-break-chars",
        default="",
        help="additional characters that force chunk boundaries, for example '，。！？；、'",
    )
    parser.add_argument(
        "--target-chars-per-sec",
        type=float,
        default=0.0,
        help="raise per-chunk min-len to avoid over-fast speech; 0 keeps --min-len unchanged",
    )
    parser.add_argument(
        "--min-rms",
        type=float,
        default=0.07,
        help="raise generated audio to this RMS floor after synthesis; pass 0 to disable",
    )
    parser.add_argument("--peak-limit", type=float, default=0.95, help="peak cap after loudness normalization")
    parser.add_argument("--max-gain", type=float, default=3.0, help="maximum gain used by --min-rms")
    args = parser.parse_args()

    target_text = read_text_arg(args.text, args.text_file)
    if not target_text:
        parser.error("pass --text or --text-file")
    args.target_text = normalize_tts_text(target_text)
    if not 0.0 <= args.stop_threshold <= 1.0:
        parser.error("--stop-threshold must be between 0 and 1")
    if not math.isfinite(args.speaker_res_gate_scale) or not 0.0 <= args.speaker_res_gate_scale <= 1.0:
        parser.error("--speaker-res-gate-scale must be finite and in [0, 1]")
    if args.stop_consecutive < 1:
        parser.error("--stop-consecutive must be >= 1")
    if args.duration_stop_guidance == "quantile" and not args.duration_prior_path:
        parser.error("quantile duration guidance requires --duration-prior-path")
    if args.duration_hazard_strength < 0:
        parser.error("--duration-hazard-strength must be non-negative")
    if not 0.0 < args.duration_head_lower_ratio <= 1.0:
        parser.error("--duration-head-lower-ratio must be in (0, 1]")
    if args.duration_head_upper_ratio < 1.0:
        parser.error("--duration-head-upper-ratio must be >= 1")
    if args.remaining_guidance_strength < 0:
        parser.error("--remaining-guidance-strength must be non-negative")
    if args.remaining_stop_threshold < 0:
        parser.error("--remaining-stop-threshold must be non-negative")
    quantile_order = {"q05": 5, "q50": 50, "q95": 95, "q99": 99}
    if quantile_order[args.duration_lower_quantile] > quantile_order[args.duration_upper_quantile]:
        parser.error("--duration-lower-quantile must not exceed --duration-upper-quantile")
    if args.min_chunk_chars < 1:
        parser.error("--min-chunk-chars must be >= 1")
    if args.crossfade_ms < 0:
        parser.error("--crossfade-ms must be non-negative")
    if args.chunk_edge_fade_ms < 0:
        parser.error("--chunk-edge-fade-ms must be non-negative")
    if args.chunk_rms_match_db < 0:
        parser.error("--chunk-rms-match-db must be non-negative")
    if args.continuation_context_sec < 0:
        parser.error("--continuation-context-sec must be non-negative")
    if args.continuation_prefix_text_units < 1:
        parser.error("--continuation-prefix-text-units must be >= 1")
    if args.speaker_reference_max_windows < 0:
        parser.error("--speaker-reference-max-windows must be non-negative")
    if args.speaker_reference_full_max_seconds < 0:
        parser.error("--speaker-reference-full-max-seconds must be non-negative")

    if args.mode == "centroid-only":
        if not args.speaker_centroids or not args.speaker_id:
            parser.error("centroid-only mode requires --speaker-centroids and --speaker-id")
        if args.speaker_reference_wav:
            parser.error("centroid-only mode cannot be combined with speaker reference or prompt arguments")
    elif args.mode == "speaker-reference-audio-only":
        if not args.speaker_reference_wav:
            parser.error("speaker-reference-audio-only mode requires --speaker-reference-wav")
        if args.speaker_centroids or args.speaker_id:
            parser.error("speaker-reference-audio-only mode cannot be combined with centroid or prompt arguments")
    return args


def main() -> None:
    args = parse_args()

    model = BlueMagpieModel.from_local(args.checkpoint, training=False, device=args.device)
    effective_speaker_res_gate = scale_speaker_residual_gate(model, args.speaker_res_gate_scale)
    sample_rate = int(model.sample_rate)
    base_generate_kwargs = {
        "min_len": args.min_len,
        "max_len": args.max_len,
        "inference_timesteps": args.inference_timesteps,
        "cfg_value": args.cfg_value,
        "retry_badcase": args.retry_badcase,
        "retry_badcase_max_times": args.retry_badcase_max_times,
        "retry_badcase_ratio_threshold": args.retry_badcase_ratio_threshold,
        "stop_threshold": args.stop_threshold,
        "stop_consecutive": args.stop_consecutive,
        "duration_prior_path": args.duration_prior_path,
        "duration_stop_guidance": args.duration_stop_guidance,
        "duration_lower_quantile": args.duration_lower_quantile,
        "duration_upper_quantile": args.duration_upper_quantile,
        "duration_hazard_strength": args.duration_hazard_strength,
        "duration_force_upper": args.duration_force_upper,
        "duration_head_lower_ratio": args.duration_head_lower_ratio,
        "duration_head_upper_ratio": args.duration_head_upper_ratio,
        "remaining_guidance_strength": args.remaining_guidance_strength,
        "remaining_stop_threshold": args.remaining_stop_threshold,
        "stop_progress_source": args.stop_progress_source,
    }

    if args.mode == "centroid-only":
        base_generate_kwargs["speaker_centroid"] = load_speaker_centroid(args.speaker_centroids, args.speaker_id)
    elif args.mode == "speaker-reference-audio-only":
        if args.reference_audio_conditioning == "speaker-embedding":
            base_generate_kwargs["speaker_centroid"] = speaker_embedding_from_wav(
                args.speaker_reference_wav,
                model_id=args.speaker_encoder,
                device=args.speaker_encoder_device,
                window_sec=args.speaker_reference_window_sec,
                hop_sec=args.speaker_reference_hop_sec,
                max_windows=args.speaker_reference_max_windows,
                full_clip_max_seconds=args.speaker_reference_full_max_seconds,
            )
        else:
            base_generate_kwargs["reference_wav_path"] = args.speaker_reference_wav

    text_chunks = split_text_for_tts(
        args.target_text,
        args.chunk_chars,
        args.extra_break_chars,
        args.min_chunk_chars,
    )
    request_seed = int(args.seed)
    if request_seed < 0 and args.fixed_chunk_seed and len(text_chunks) > 1:
        request_seed = secrets.randbelow(2**31)
    step_sec = estimate_bluemagpie_step_sec(model, sample_rate)
    audio_chunks: list[np.ndarray] = []
    raw_context_chunks: list[np.ndarray] = []
    chunk_rms_gains: list[float] = []
    pause_samples: list[int] = []
    effective_min_lens: list[int] = []
    for idx, chunk_text in enumerate(text_chunks):
        if request_seed >= 0:
            chunk_seed = request_seed if args.fixed_chunk_seed else request_seed + idx
            set_generation_seed(chunk_seed)
        chunk_kwargs = dict(base_generate_kwargs)
        if request_seed >= 0:
            chunk_kwargs["generation_seed"] = chunk_seed
        chunk_kwargs["target_text"] = chunk_text
        chunk_kwargs["min_len"] = target_cps_min_len(
            chunk_text,
            args.target_chars_per_sec,
            step_sec,
            args.min_len,
            args.stop_consecutive,
        )
        effective_min_lens.append(int(chunk_kwargs["min_len"]))
        if idx > 0 and args.continuation_context_sec > 0 and raw_context_chunks[-1].size:
            tail_samples = max(1, int(round(args.continuation_context_sec * sample_rate)))
            context_audio = raw_context_chunks[-1][-tail_samples:]
            if pause_samples and pause_samples[-1] > 0:
                context_audio = np.concatenate(
                    (context_audio, np.zeros(pause_samples[-1], dtype=np.float32))
                )
            with tempfile.NamedTemporaryFile(suffix=".wav") as context_file:
                sf.write(context_file.name, context_audio, sample_rate, subtype="FLOAT")
                chunk_kwargs["prompt_wav_path"] = context_file.name
                chunk_kwargs["prompt_text"] = speech_unit_suffix(
                    text_chunks[idx - 1],
                    args.continuation_prefix_text_units,
                )
                audio = model.generate(**chunk_kwargs)
        else:
            audio = model.generate(**chunk_kwargs)
        chunk_np = audio.detach().cpu().float().numpy().reshape(-1)
        raw_context_chunks.append(chunk_np.copy())
        if audio_chunks:
            chunk_np, rms_gain = match_chunk_rms(
                audio_chunks[0],
                chunk_np,
                max_adjust_db=args.chunk_rms_match_db,
                peak_limit=args.peak_limit,
            )
        else:
            rms_gain = 1.0
        chunk_rms_gains.append(float(rms_gain))
        audio_chunks.append(chunk_np)
        if idx + 1 < len(text_chunks):
            pause_sec = (
                punctuation_pause_seconds(chunk_text, args.chunk_pause_sec)
                if args.punctuation_aware_pause
                else max(0.0, float(args.chunk_pause_sec))
            )
            pause_samples.append(int(round(pause_sec * sample_rate)))

    audio_chunks = fade_internal_chunk_edges(
        audio_chunks,
        sample_rate=sample_rate,
        fade_ms=args.chunk_edge_fade_ms,
    )
    wav = join_audio_chunks(
        audio_chunks,
        pause_samples,
        crossfade_samples=max(0, int(round(args.crossfade_ms * sample_rate / 1000.0))),
    )
    wav, loudness = apply_loudness_floor(
        wav,
        min_rms=args.min_rms,
        peak_limit=args.peak_limit,
        max_gain=args.max_gain,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, wav, sample_rate)
    print(
        f"wrote {out} mode={args.mode} sample_rate={sample_rate} samples={wav.shape[0]} "
        f"chunks={len(text_chunks)} max_effective_min_len={max(effective_min_lens) if effective_min_lens else args.min_len} "
        f"seed={args.seed} request_seed={request_seed} fixed_chunk_seed={args.fixed_chunk_seed} "
        f"duration_stop_guidance={args.duration_stop_guidance} "
        f"speaker_res_gate={effective_speaker_res_gate} "
        f"chunk_rms_gains={chunk_rms_gains} "
        f"chunk_edge_fade_ms={args.chunk_edge_fade_ms} "
        f"rms={loudness['rms']:.6f} gain={loudness['gain']:.6f}"
    )


if __name__ == "__main__":
    main()
