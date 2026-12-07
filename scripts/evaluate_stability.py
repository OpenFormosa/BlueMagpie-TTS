#!/usr/bin/env python3
"""Evaluate BlueMagpie intelligibility, duration, endpoint, and speaker stability."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import re
import shlex
import subprocess
import tempfile
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np
import soundfile as sf
import torch

from bluemagpie import BlueMagpieModel, count_speech_units, speaker_embedding_from_wav
from bluemagpie.audio import fade_internal_chunk_edges, match_chunk_rms
from bluemagpie.text_normalization import normalize_tts_eval_text, normalize_tts_text


_ASR_WORD_UNIT_RE = re.compile(r"[\u3100-\u312f\u3400-\u9fff\uf900-\ufaff]|[a-z0-9]+", re.IGNORECASE)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(value)
    return rows


def _configure_deterministic_kernels(enabled: bool) -> None:
    if not enabled:
        return
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False


def _audio_path(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("path", "audio", "file"):
            if value.get(key):
                return str(value[key])
    return ""


def _edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row, ref_item in enumerate(reference, 1):
        current = [row]
        for col, hyp_item in enumerate(hypothesis, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[col] + 1,
                    previous[col - 1] + (ref_item != hyp_item),
                )
            )
        previous = current
    return previous[-1]


def _score_text(reference: str, hypothesis: str) -> tuple[float, float]:
    ref = _normalize_asr_score_text(reference)
    hyp = _normalize_asr_score_text(hypothesis)
    ref_chars = [char for char in ref if not char.isspace()]
    hyp_chars = [char for char in hyp if not char.isspace()]
    ref_words = _ASR_WORD_UNIT_RE.findall(ref)
    hyp_words = _ASR_WORD_UNIT_RE.findall(hyp)
    cer = _edit_distance(ref_chars, hyp_chars) / max(1, len(ref_chars))
    wer = _edit_distance(ref_words, hyp_words) / max(1, len(ref_words))
    return float(cer), float(wer)


def _candidate_boundary_speaker_drop(record: dict[str, Any]) -> float | None:
    """Return the worst available whole-output or sentence-level speaker drift."""

    values = [
        float(record[key])
        for key in ("begin_to_end_speaker_drop", "first_to_last_sentence_speaker_drop")
        if record.get(key) is not None
    ]
    return max((max(0.0, value) for value in values), default=None)


def _quality_candidate_score(
    record: dict[str, Any],
    *,
    speaker_weight: float,
    boundary_speaker_weight: float,
    truncation_penalty: float,
) -> float:
    """Score one generated candidate; lower is better."""

    if record.get("cer") is None:
        raise ValueError("ASR-backed candidate reranking requires CER for every candidate")
    speaker_similarity = record.get("speaker_similarity_to_reference")
    if speaker_similarity is None:
        speaker_similarity = record.get("speaker_similarity_to_centroid")
    speaker_cost = 0.0 if speaker_similarity is None else 1.0 - float(speaker_similarity)
    boundary_drop = _candidate_boundary_speaker_drop(record) or 0.0
    truncation_cost = float(truncation_penalty) if record.get("sentence_final_truncation") else 0.0
    return (
        float(record["cer"])
        + float(speaker_weight) * speaker_cost
        + float(boundary_speaker_weight) * boundary_drop
        + truncation_cost
    )


def _select_quality_candidate_indices(
    records: list[dict[str, Any]],
    reference_group_keys: list[str],
    *,
    speaker_weight: float,
    boundary_speaker_weight: float,
    truncation_penalty: float,
    max_boundary_speaker_drop: float | None = None,
) -> list[int]:
    """Select one candidate for each text/reference/duration group."""

    grouped: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        grouped[
            (
                str(record["text_id"]),
                str(reference_group_keys[index]),
                str(record["duration_variant"]),
            )
        ].append(index)

    selected: list[int] = []
    for indices in grouped.values():
        eligible = indices
        if max_boundary_speaker_drop is not None:
            bounded = [
                index
                for index in indices
                if _candidate_boundary_speaker_drop(records[index]) is not None
                and _candidate_boundary_speaker_drop(records[index])
                <= float(max_boundary_speaker_drop)
            ]
            if bounded:
                eligible = bounded
        selected.append(
            min(
                eligible,
                key=lambda index: (
                    _quality_candidate_score(
                        records[index],
                        speaker_weight=speaker_weight,
                        boundary_speaker_weight=boundary_speaker_weight,
                        truncation_penalty=truncation_penalty,
                    ),
                    int(records[index]["seed"]),
                ),
            )
        )
    return selected


def _normalize_asr_score_text(text: str) -> str:
    """Normalize away punctuation that speech recognizers do not transcribe."""

    normalized = normalize_tts_eval_text(text).casefold()
    without_punctuation = "".join(
        " " if unicodedata.category(char).startswith("P") else char
        for char in normalized
    )
    return " ".join(without_punctuation.split())


def _asr_endpoint_flags(reference: str, hypothesis: str) -> tuple[Optional[float], Optional[bool]]:
    ref_chars = [char for char in _normalize_asr_score_text(reference) if not char.isspace()]
    hyp_chars = [char for char in _normalize_asr_score_text(hypothesis) if not char.isspace()]
    if not ref_chars:
        return None, None
    ratio = len(hyp_chars) / float(len(ref_chars))
    tail_size = min(6, len(ref_chars))
    ref_tail = ref_chars[-tail_size:]
    hyp_tail = hyp_chars[-tail_size:]
    tail_error = _edit_distance(ref_tail, hyp_tail) / float(tail_size)
    truncated = len(hyp_chars) < max(1, len(ref_chars) - 2) and tail_error > 0.5
    return ratio, bool(truncated)


def _cosine(left: Optional[torch.Tensor], right: Optional[torch.Tensor]) -> Optional[float]:
    if left is None or right is None:
        return None
    left = torch.as_tensor(left, dtype=torch.float32).reshape(-1)
    right = torch.as_tensor(right, dtype=torch.float32).reshape(-1)
    if left.numel() != right.numel() or left.numel() == 0:
        return None
    return float(torch.nn.functional.cosine_similarity(left.unsqueeze(0), right.unsqueeze(0)).item())


def _mean_pairwise(values: list[torch.Tensor]) -> Optional[float]:
    scores = [_cosine(values[i], values[j]) for i in range(len(values)) for j in range(i + 1, len(values))]
    scores = [score for score in scores if score is not None]
    return float(np.mean(scores)) if scores else None


def _rms(audio: np.ndarray) -> float:
    audio = np.asarray(audio, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0


def _trim_speaker_activity(
    audio: np.ndarray,
    sample_rate: int,
    *,
    top_db: float = 35.0,
) -> np.ndarray:
    """Remove low-energy outer tails before begin/middle/end speaker scoring."""

    signal = np.asarray(audio, dtype=np.float32).reshape(-1)
    frame = max(160, int(round(0.025 * sample_rate)))
    hop = max(80, int(round(0.010 * sample_rate)))
    if signal.size < frame:
        return signal
    starts = np.arange(0, signal.size - frame + 1, hop, dtype=np.int64)
    frame_rms = np.asarray([_rms(signal[start : start + frame]) for start in starts])
    peak_rms = float(frame_rms.max(initial=0.0))
    if peak_rms <= 0.0:
        return signal
    threshold = max(1.0e-4, peak_rms * (10.0 ** (-max(0.0, float(top_db)) / 20.0)))
    active = np.flatnonzero(frame_rms >= threshold)
    if active.size == 0:
        return signal
    margin = max(0, int(round(0.05 * sample_rate)))
    start = max(0, int(starts[int(active[0])]) - margin)
    end = min(signal.size, int(starts[int(active[-1])]) + frame + margin)
    return signal[start:end] if end > start else signal


def _window_rms(audio: np.ndarray, sample_rate: int, *, leading: bool, window_ms: float = 100.0) -> float:
    count = max(1, int(round(float(window_ms) * sample_rate / 1000.0)))
    return _rms(audio[:count] if leading else audio[-count:])


def _boundary_jump(audio: np.ndarray, boundaries: list[int], sample_rate: int) -> Optional[float]:
    window = max(1, int(round(0.05 * sample_rate)))
    jumps = []
    for boundary in boundaries:
        left = audio[max(0, boundary - window) : boundary]
        right = audio[boundary : min(audio.size, boundary + window)]
        if left.size and right.size:
            jumps.append(abs(_rms(left) - _rms(right)))
    return float(np.mean(jumps)) if jumps else None


def _boundary_sample_jumps(audio: np.ndarray, boundaries: list[int]) -> tuple[Optional[float], Optional[float]]:
    jumps = []
    for boundary in sorted(set(int(value) for value in boundaries)):
        if 0 < boundary < audio.size:
            jumps.append(abs(float(audio[boundary]) - float(audio[boundary - 1])))
    if not jumps:
        return None, None
    return float(np.mean(jumps)), float(np.max(jumps))


def load_centroid(path: str, speaker_id: str) -> Optional[torch.Tensor]:
    if not path:
        return None
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(blob, dict) and "centroids" in blob and "speaker_ids" in blob:
        ids = [str(value) for value in blob["speaker_ids"]]
        if str(speaker_id) not in ids:
            raise KeyError(f"speaker id {speaker_id!r} not found in centroid table")
        return torch.as_tensor(blob["centroids"][ids.index(str(speaker_id))], dtype=torch.float32)
    if isinstance(blob, dict) and speaker_id in blob:
        return torch.as_tensor(blob[speaker_id], dtype=torch.float32)
    raise ValueError(f"unsupported centroid table: {path}")


def _load_callable(spec: str) -> Callable:
    module_name, separator, function_name = spec.partition(":")
    if not separator:
        raise ValueError(f"backend must be module:function, got {spec!r}")
    function = getattr(importlib.import_module(module_name), function_name)
    if not callable(function):
        raise TypeError(f"backend {spec!r} is not callable")
    return function


def build_asr_backend(args) -> Optional[Callable[[str], str]]:
    if args.asr_backend == "none" and not args.asr_command:
        return None
    if args.asr_backend == "whisper":
        if not args.asr_model:
            raise ValueError("whisper ASR backend requires --asr-model")
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        device_name = args.asr_device if str(args.asr_device).startswith("cuda") and torch.cuda.is_available() else "cpu"
        device = torch.device(device_name)
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        processor = WhisperProcessor.from_pretrained(args.asr_model)
        model = WhisperForConditionalGeneration.from_pretrained(args.asr_model, torch_dtype=dtype).eval().to(device)
        sampling_rate = int(processor.feature_extractor.sampling_rate)

        @torch.inference_mode()
        def transcribe_whisper(wav_path: str) -> str:
            audio, source_rate = sf.read(str(wav_path), dtype="float32")
            audio = np.asarray(audio, dtype=np.float32)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if int(source_rate) != sampling_rate:
                from scipy.signal import resample_poly

                divisor = math.gcd(int(source_rate), sampling_rate)
                audio = resample_poly(
                    audio,
                    sampling_rate // divisor,
                    int(source_rate) // divisor,
                ).astype(np.float32)

            chunk_samples = int(round(float(args.asr_chunk_sec) * sampling_rate))
            overlap_samples = min(
                int(round(float(args.asr_chunk_overlap_sec) * sampling_rate)),
                chunk_samples // 2 if chunk_samples > 0 else 0,
            )
            if chunk_samples <= 0 or audio.size <= chunk_samples:
                chunks = [audio]
            else:
                hop = max(1, chunk_samples - overlap_samples)
                chunks = []
                start = 0
                while start < audio.size:
                    end = min(start + chunk_samples, audio.size)
                    if chunks and end - start < int(0.5 * sampling_rate):
                        break
                    chunks.append(audio[start:end])
                    if end >= audio.size:
                        break
                    start += hop

            transcripts = []
            for chunk in chunks:
                inputs = processor(
                    chunk,
                    sampling_rate=sampling_rate,
                    return_attention_mask=True,
                    return_tensors="pt",
                )
                input_features = inputs.input_features.to(device=device, dtype=dtype)
                generate_kwargs = {}
                if hasattr(inputs, "attention_mask"):
                    generate_kwargs["attention_mask"] = inputs.attention_mask.to(device)
                generated = model.generate(input_features, **generate_kwargs)
                text = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
                if text:
                    transcripts.append(text)
            return " ".join(transcripts).strip()

        return transcribe_whisper
    if args.asr_backend not in {"none", "command"}:
        backend = _load_callable(args.asr_backend)
        return lambda wav_path: str(backend(wav_path))
    if not args.asr_command:
        raise ValueError("command ASR backend requires --asr-command")

    def transcribe(wav_path: str) -> str:
        command = args.asr_command.format(wav=shlex.quote(str(wav_path)))
        completed = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        return completed.stdout.strip()

    return transcribe


def build_speaker_backend(args) -> Optional[Callable[[str], torch.Tensor]]:
    if args.speaker_encoder_backend == "none":
        return None
    if args.speaker_encoder_backend != "ecapa":
        backend = _load_callable(args.speaker_encoder_backend)
        return lambda wav_path: torch.as_tensor(backend(wav_path), dtype=torch.float32)

    from speechbrain.inference.speaker import EncoderClassifier

    classifier = EncoderClassifier.from_hparams(
        source=args.speaker_encoder,
        run_opts={"device": args.speaker_encoder_device},
    )

    def encode_with_policy(wav_path: str, *, include_full: bool) -> torch.Tensor:
        return speaker_embedding_from_wav(
            wav_path,
            model_id=args.speaker_encoder,
            device=args.speaker_encoder_device,
            min_duration_sec=0.0,
            window_sec=args.speaker_window_sec,
            hop_sec=args.speaker_hop_sec,
            classifier=classifier,
            include_full=include_full,
            max_windows=args.speaker_max_windows,
            full_clip_max_seconds=12.0,
        )

    def encode(wav_path: str) -> torch.Tensor:
        return encode_with_policy(wav_path, include_full=False)

    encode.encode_reference = lambda wav_path: encode_with_policy(wav_path, include_full=True)
    return encode


def compute_target_latent_steps(model, audio_path: str) -> int:
    """Encode target audio, falling back to AudioVAE timing metadata."""

    if hasattr(model, "_encode_wav"):
        latent = model._encode_wav(audio_path, padding_mode="right")
        if isinstance(latent, torch.Tensor) and latent.dim() >= 1:
            return int(latent.shape[0])

    info = sf.info(str(audio_path))
    audio_vae = getattr(model, "audio_vae", None)
    hop = int(getattr(audio_vae, "hop_length", 0) or getattr(audio_vae, "chunk_size", 0) or 0)
    patch = int(getattr(model, "patch_size", 0) or getattr(getattr(model, "config", None), "patch_size", 0) or 0)
    encode_sr = int(getattr(audio_vae, "sample_rate", 0) or info.samplerate)
    if hop <= 0 or patch <= 0 or info.samplerate <= 0:
        raise ValueError("model/audio_vae metadata does not expose hop_length, patch_size, and sample_rate")
    resampled_frames = int(math.ceil(info.frames * encode_sr / info.samplerate))
    return max(1, int(math.ceil(resampled_frames / float(hop * patch))))


def _step_seconds(model, sample_rate: int) -> Optional[float]:
    audio_vae = getattr(model, "audio_vae", None)
    chunk = int(
        getattr(model, "_decode_chunk_size", 0)
        or getattr(audio_vae, "decode_chunk_size", 0)
        or getattr(audio_vae, "chunk_size", 0)
        or 0
    )
    patch = int(getattr(model, "patch_size", 0) or 0)
    if chunk <= 0 or patch <= 0 or sample_rate <= 0:
        return None
    return patch * chunk / float(sample_rate)


def _target_cps_min_len(
    text: str,
    target_cps: float,
    step_seconds: Optional[float],
    base: int,
    stop_consecutive: int = 1,
) -> int:
    if target_cps <= 0 or not step_seconds:
        return int(base)
    target_steps = math.ceil((count_speech_units(text) / target_cps) / step_seconds)
    earliest_stop_offset = max(1, int(stop_consecutive)) + 1
    return max(int(base), max(0, int(target_steps) - earliest_stop_offset))


def _split_long_text(text: str, max_chars: int, min_chars: int) -> list[str]:
    if max_chars <= 0 or len(text) <= max_chars:
        return [text]

    def hard_split(unit: str) -> list[str]:
        pieces: list[str] = []
        remaining = unit.strip()
        minimum = max(1, min(int(min_chars), int(max_chars)))
        soft_breaks = "，,、；;：: "
        while len(remaining) > max_chars:
            window = remaining[: max_chars + 1]
            split_at = max((window.rfind(character) for character in soft_breaks), default=-1)
            cut = max_chars if split_at < minimum else split_at + (not window[split_at].isspace())
            tail_length = len(remaining) - cut
            if 0 < tail_length < minimum and len(remaining) >= 2 * minimum:
                cut = len(remaining) - minimum
            piece = remaining[:cut].strip()
            if piece:
                pieces.append(piece)
            remaining = remaining[cut:].lstrip()
        if remaining:
            pieces.append(remaining)
        return pieces

    sentences = []
    buffer = ""
    for character in text:
        buffer += character
        if character in "。！？.!?；;":
            sentences.append(buffer.strip())
            buffer = ""
    if buffer.strip():
        sentences.append(buffer.strip())
    chunks = []
    current = ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(hard_split(sentence))
        elif current and len(current) + len(sentence) > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current += sentence
    if current:
        chunks.append(current)
    return chunks or [text]


def _punctuation_pause(text: str, fallback: float) -> float:
    final = text.rstrip()[-1:] if text.rstrip() else ""
    if final in "，,、":
        return 0.15
    if final in "；;：:":
        return 0.23
    if final in "。！？.!?":
        return 0.35
    return max(0.0, float(fallback))


def _speech_unit_suffix(text: str, max_units: int) -> str:
    max_units = max(1, int(max_units))
    if count_speech_units(text) <= max_units:
        return text
    for start in range(len(text)):
        suffix = text[start:]
        if count_speech_units(suffix) <= max_units:
            return suffix.lstrip()
    return text[-1:]


def _generation_variants(target_steps: Optional[int], oracle_window: int) -> list[tuple[str, dict[str, Any]]]:
    variants = [("normal", {})]
    if target_steps is not None:
        variants.extend(
            [
                (
                    "oracle-window",
                    {
                        "min_len": max(0, int(target_steps) - int(oracle_window) - 2),
                        "max_len": max(1, int(target_steps) + int(oracle_window)),
                    },
                ),
                (
                    "forced-fixed",
                    {
                        "min_len": 0,
                        "max_len": max(1, int(target_steps)),
                        "force_length_steps": max(1, int(target_steps)),
                    },
                ),
            ]
        )
    return variants


def _selected_generation_variants(
    target_steps: Optional[int],
    oracle_window: int,
    requested: Optional[list[str]],
) -> list[tuple[str, dict[str, Any]]]:
    available = dict(_generation_variants(target_steps, oracle_window))
    if not requested:
        return list(available.items())
    missing = [name for name in requested if name not in available]
    if missing:
        raise ValueError(
            f"duration variants {missing!r} require target audio with a computable latent length"
        )
    return [(name, available[name]) for name in requested]


def _segment_similarities(
    audio: np.ndarray,
    sample_rate: int,
    target_embedding: Optional[torch.Tensor],
    speaker_backend: Optional[Callable[[str], torch.Tensor]],
) -> tuple[Optional[float], Optional[float], Optional[float]]:
    if target_embedding is None or speaker_backend is None or audio.size < 3:
        return None, None, None
    audio = _trim_speaker_activity(audio, sample_rate)
    values = []
    for segment in np.array_split(audio, 3):
        if segment.size < max(160, int(0.1 * sample_rate)):
            values.append(None)
            continue
        with tempfile.NamedTemporaryFile(suffix=".wav") as handle:
            sf.write(handle.name, segment, sample_rate)
            values.append(_cosine(speaker_backend(handle.name), target_embedding))
    return tuple(values)


def _chunk_speaker_similarities(
    audio: np.ndarray,
    chunk_spans: list[list[int]],
    sample_rate: int,
    target_embedding: Optional[torch.Tensor],
    speaker_backend: Optional[Callable[[str], torch.Tensor]],
) -> list[float]:
    if not chunk_spans or target_embedding is None or speaker_backend is None:
        return []
    similarities = []
    for start, end in chunk_spans:
        segment = audio[max(0, int(start)) : min(audio.size, int(end))]
        if segment.size < max(160, int(0.1 * sample_rate)):
            continue
        with tempfile.NamedTemporaryFile(suffix=".wav") as handle:
            sf.write(handle.name, segment, sample_rate)
            similarities.append(_cosine(speaker_backend(handle.name), target_embedding))
    return [float(value) for value in similarities if value is not None]


def _generate_request(
    model,
    text: str,
    generate_kwargs: dict[str, Any],
    *,
    chunked: bool,
    chunk_chars: int,
    min_chunk_chars: int,
    pause_seconds: float,
    target_chars_per_sec: float,
    step_seconds: Optional[float],
    base_min_len: int,
    continuation_context_sec: float,
    continuation_prefix_text_units: int,
    fixed_chunk_seed: bool,
    crossfade_ms: float,
    chunk_edge_fade_ms: float,
    chunk_rms_match_db: float,
) -> tuple[np.ndarray, dict[str, Any], list[int]]:
    sample_rate = int(model.sample_rate)
    chunks = _split_long_text(text, chunk_chars, min_chunk_chars) if chunked else [text]
    waveforms = []
    infos = []
    boundaries = []
    transition_boundaries = []
    chunk_spans = []
    generated_chunks = []
    raw_context_chunks = []
    chunk_rms_gains = []
    rms_anchor = None
    running = 0
    pause_durations = []
    for index, chunk in enumerate(chunks):
        chunk_kwargs = dict(generate_kwargs)
        if chunk_kwargs.get("generation_seed") is not None and not fixed_chunk_seed:
            chunk_kwargs["generation_seed"] = int(chunk_kwargs["generation_seed"]) + index
        if len(chunks) > 1 and "force_length_steps" not in chunk_kwargs:
            chunk_kwargs["min_len"] = _target_cps_min_len(
                chunk,
                target_chars_per_sec,
                step_seconds,
                base_min_len,
                int(chunk_kwargs.get("stop_consecutive", 1)),
            )
        selected_pause = _punctuation_pause(chunks[index - 1], pause_seconds) if index else 0.0
        if index and continuation_context_sec > 0 and raw_context_chunks[-1].size:
            tail_samples = max(1, int(round(float(continuation_context_sec) * sample_rate)))
            context_audio = raw_context_chunks[-1][-tail_samples:]
            pause = np.zeros(max(0, int(round(selected_pause * sample_rate))), dtype=np.float32)
            if pause.size:
                context_audio = np.concatenate((context_audio, pause))
            with tempfile.NamedTemporaryFile(suffix=".wav") as context_file:
                sf.write(context_file.name, context_audio, sample_rate, subtype="FLOAT")
                chunk_kwargs["prompt_wav_path"] = context_file.name
                chunk_kwargs["prompt_text"] = _speech_unit_suffix(
                    chunks[index - 1],
                    continuation_prefix_text_units,
                )
                result = model.generate(target_text=chunk, return_info=True, max_chars=None, **chunk_kwargs)
        else:
            result = model.generate(target_text=chunk, return_info=True, max_chars=None, **chunk_kwargs)
        waveform, info = result
        waveform = torch.as_tensor(waveform).detach().cpu().float().numpy().reshape(-1)
        raw_context_chunks.append(waveform.copy())
        if rms_anchor is None:
            rms_anchor = waveform.copy()
            rms_gain = 1.0
        else:
            waveform, rms_gain = match_chunk_rms(
                rms_anchor,
                waveform,
                max_adjust_db=chunk_rms_match_db,
            )
        chunk_rms_gains.append(float(rms_gain))
        if index:
            fade_samples = min(
                max(0, int(round(float(crossfade_ms) * sample_rate / 1000.0))),
                int(generated_chunks[-1].size),
                int(waveform.size),
            )
            if fade_samples > 0:
                generated_chunks[-1][-fade_samples:] *= np.linspace(
                    1.0,
                    0.0,
                    fade_samples,
                    endpoint=True,
                    dtype=np.float32,
                )
                waveform[:fade_samples] *= np.linspace(
                    0.0,
                    1.0,
                    fade_samples,
                    endpoint=True,
                    dtype=np.float32,
                )
            transition_boundaries.append(running)
            pause = np.zeros(max(0, int(round(selected_pause * sample_rate))), dtype=np.float32)
            waveforms.append(pause)
            running += pause.size
            pause_durations.append(selected_pause)
            boundaries.append(running)
            transition_boundaries.append(running)
        waveforms.append(waveform)
        generated_chunks.append(waveform)
        chunk_spans.append([running, running + waveform.size])
        running += waveform.size
        infos.append(dict(info))
    faded_chunks = fade_internal_chunk_edges(
        generated_chunks,
        sample_rate=sample_rate,
        fade_ms=chunk_edge_fade_ms,
    )
    for original, faded in zip(generated_chunks, faded_chunks):
        original[...] = faded
    merged = np.concatenate(waveforms).astype(np.float32) if waveforms else np.zeros(0, dtype=np.float32)
    chunk_durations = [chunk.size / float(sample_rate) for chunk in generated_chunks]
    chunk_units = [count_speech_units(chunk) for chunk in chunks]
    chunk_units_per_sec = [
        units / duration if duration > 0 else None
        for units, duration in zip(chunk_units, chunk_durations)
    ]
    chunk_rms = [_rms(chunk) for chunk in generated_chunks]
    aggregate = {
        "generated_steps": int(sum(int(info.get("generated_steps") or 0) for info in infos)),
        "context_len": int(sum(int(info.get("context_len") or 0) for info in infos)),
        "target_text_length": int(sum(int(info.get("target_text_length") or 0) for info in infos)),
        "duration_pred_steps": (
            float(sum(float(info["duration_pred_steps"]) for info in infos))
            if infos and all(info.get("duration_pred_steps") is not None for info in infos)
            else None
        ),
        "duration_speech_units": (
            int(sum(int(info["duration_speech_units"]) for info in infos))
            if infos and all(info.get("duration_speech_units") is not None for info in infos)
            else None
        ),
        "min_len": int(sum(int(info.get("min_len") or 0) for info in infos)),
        "max_len": int(sum(int(info.get("max_len") or 0) for info in infos)),
        "stop_step": [info.get("stop_step") for info in infos],
        "stop_raw_step": [info.get("stop_raw_step") for info in infos],
        "stop_selected_step": [info.get("stop_selected_step") for info in infos],
        "stop_probs": [info.get("stop_probs") for info in infos],
        "remaining_log_predictions": [
            info.get("remaining_log_predictions") for info in infos
        ],
        "remaining_pred_steps": [info.get("remaining_pred_steps") for info in infos],
        "remaining_prior_steps": [info.get("remaining_prior_steps") for info in infos],
        "remaining_guided_stop_probs": [
            info.get("remaining_guided_stop_probs") for info in infos
        ],
        "remaining_guidance_biases": [
            info.get("remaining_guidance_biases") for info in infos
        ],
        "duration_prior_lower": [info.get("duration_prior_lower") for info in infos],
        "duration_prior_median": [info.get("duration_prior_median") for info in infos],
        "duration_prior_upper": [info.get("duration_prior_upper") for info in infos],
        "blocked_early_stop_count": int(
            sum(int(info.get("blocked_early_stop_count") or 0) for info in infos)
        ),
        "duration_guidance_bias": [info.get("duration_guidance_bias") for info in infos],
        "duration_prior_relative_position": [
            info.get("duration_prior_relative_position") for info in infos
        ],
        "retry_count": int(sum(int(info.get("retry_count") or 0) for info in infos)),
        "selected_retry_candidate_length": int(
            sum(int(info.get("selected_retry_candidate_length") or 0) for info in infos)
        ),
        "stop_reason": [info.get("stop_reason") for info in infos],
        "chunk_count": len(chunks),
        "chunk_texts": chunks,
        "chunk_generated_steps": [info.get("generated_steps") for info in infos],
        "chunk_generation_seeds": [info.get("generation_seed") for info in infos],
        "chunk_durations": chunk_durations,
        "chunk_duration_units": chunk_units,
        "chunk_duration_units_per_sec": chunk_units_per_sec,
        "chunk_rms": chunk_rms,
        "chunk_rms_gains": chunk_rms_gains,
        "chunk_spans": chunk_spans,
        "chunk_pause_seconds": pause_durations,
        "transition_boundaries": sorted(set(transition_boundaries)),
    }
    return merged, aggregate, boundaries


def _jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _blend_module_from_state(
    model,
    module_name: str,
    baseline_state_path: str | Path,
    alpha: float,
    *,
    alpha_name: str,
) -> str:
    """Blend one loaded checkpoint module with a small baseline state."""

    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError(f"{alpha_name} must be finite and in [0, 1]")
    module = getattr(model, module_name, None)
    if module is None:
        raise ValueError(f"module blending requires model.{module_name}")

    state_path = Path(baseline_state_path)
    payload = torch.load(state_path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and isinstance(payload.get("state_dict"), dict):
        payload = payload["state_dict"]
    if not isinstance(payload, dict):
        raise ValueError(f"unsupported speaker projector baseline state: {state_path}")

    target_state = module.state_dict()
    missing = []
    with torch.no_grad():
        for local_name, target in target_state.items():
            candidates = (
                local_name,
                f"{module_name}.{local_name}",
                f"module.{module_name}.{local_name}",
            )
            baseline = next((payload[name] for name in candidates if name in payload), None)
            if baseline is None:
                missing.append(local_name)
                continue
            baseline = torch.as_tensor(baseline, dtype=torch.float32, device="cpu")
            if tuple(baseline.shape) != tuple(target.shape):
                raise ValueError(
                    f"{module_name} shape mismatch for {local_name}: "
                    f"baseline={tuple(baseline.shape)} checkpoint={tuple(target.shape)}"
                )
            candidate = target.detach().to(device="cpu", dtype=torch.float32)
            blended = baseline + alpha * (candidate - baseline)
            target.copy_(blended.to(device=target.device, dtype=target.dtype))
    if missing:
        raise ValueError(f"{module_name} baseline is missing keys: {missing}")
    return hashlib.sha256(state_path.read_bytes()).hexdigest()


def _blend_speaker_projector_from_state(
    model,
    baseline_state_path: str | Path,
    alpha: float,
) -> str:
    """Blend the loaded checkpoint's speaker projector with a baseline state."""

    return _blend_module_from_state(
        model,
        "speaker_projector",
        baseline_state_path,
        alpha,
        alpha_name="speaker_projector_blend_alpha",
    )


def run_evaluation(
    args,
    *,
    model=None,
    asr_backend: Optional[Callable[[str], str]] = None,
    speaker_backend: Optional[Callable[[str], torch.Tensor]] = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    _configure_deterministic_kernels(bool(getattr(args, "deterministic_kernels", False)))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = model or BlueMagpieModel.from_local(args.checkpoint, training=False, device=args.device)
    speaker_projector_blend_alpha = float(
        getattr(args, "speaker_projector_blend_alpha", 1.0)
    )
    speaker_projector_baseline_state = str(
        getattr(args, "speaker_projector_baseline_state", "")
    )
    speaker_projector_baseline_sha256 = None
    if speaker_projector_baseline_state:
        speaker_projector_baseline_sha256 = _blend_speaker_projector_from_state(
            model,
            speaker_projector_baseline_state,
            speaker_projector_blend_alpha,
        )
    elif speaker_projector_blend_alpha != 1.0:
        raise ValueError(
            "--speaker-projector-blend-alpha requires --speaker-projector-baseline-state"
        )
    res_to_dit_blend_alpha = float(getattr(args, "res_to_dit_blend_alpha", 1.0))
    res_to_dit_baseline_state = str(getattr(args, "res_to_dit_baseline_state", ""))
    res_to_dit_baseline_sha256 = None
    if res_to_dit_baseline_state:
        res_to_dit_baseline_sha256 = _blend_module_from_state(
            model,
            "res_to_dit_proj",
            res_to_dit_baseline_state,
            res_to_dit_blend_alpha,
            alpha_name="res_to_dit_blend_alpha",
        )
    elif res_to_dit_blend_alpha != 1.0:
        raise ValueError("--res-to-dit-blend-alpha requires --res-to-dit-baseline-state")
    speaker_dit_injection_target = getattr(args, "speaker_dit_injection_target", "checkpoint")
    model_config = getattr(model, "config", None)
    if speaker_dit_injection_target != "checkpoint":
        if model_config is None:
            raise ValueError("speaker DiT target overrides require model.config")
        model_config.speaker_dit_injection_target = speaker_dit_injection_target
    model_speaker_dit_injection_target = getattr(
        model_config,
        "speaker_dit_injection_target",
        "all",
    )
    speaker_dit_gate_scale = float(getattr(args, "speaker_dit_gate_scale", 1.0))
    if not math.isfinite(speaker_dit_gate_scale) or not 0.0 <= speaker_dit_gate_scale <= 1.0:
        raise ValueError("speaker_dit_gate_scale must be finite and in [0, 1]")
    model_speaker_dit_gate = getattr(model, "spk_dit_gate", None)
    if speaker_dit_gate_scale != 1.0:
        if model_speaker_dit_gate is None:
            raise ValueError("speaker DiT gate scaling requires a model with spk_dit_gate")
        with torch.no_grad():
            effective_gate = torch.tanh(model_speaker_dit_gate.detach().float())
            scaled_gate = effective_gate * speaker_dit_gate_scale
            model_speaker_dit_gate.copy_(
                torch.atanh(scaled_gate).to(
                    device=model_speaker_dit_gate.device,
                    dtype=model_speaker_dit_gate.dtype,
                )
            )
    speaker_res_gate_scale = float(getattr(args, "speaker_res_gate_scale", 1.0))
    if not math.isfinite(speaker_res_gate_scale) or not 0.0 <= speaker_res_gate_scale <= 1.0:
        raise ValueError("speaker_res_gate_scale must be finite and in [0, 1]")
    model_speaker_res_gate = getattr(model, "spk_res_gate", None)
    if speaker_res_gate_scale != 1.0:
        if model_speaker_res_gate is None:
            raise ValueError("speaker residual gate scaling requires a model with spk_res_gate")
        with torch.no_grad():
            effective_gate = torch.tanh(model_speaker_res_gate.detach().float())
            scaled_gate = effective_gate * speaker_res_gate_scale
            model_speaker_res_gate.copy_(
                torch.atanh(scaled_gate).to(
                    device=model_speaker_res_gate.device,
                    dtype=model_speaker_res_gate.dtype,
                )
            )
    progress_scale_override = getattr(args, "stop_progress_scale", None)
    progress_bias_override = getattr(args, "stop_progress_bias", None)
    if progress_scale_override is not None or progress_bias_override is not None:
        if not hasattr(model, "stop_progress_scale") or not hasattr(model, "stop_progress_bias"):
            raise ValueError("stop-progress overrides require a model with endpoint-progress support")
        with torch.no_grad():
            if progress_scale_override is not None:
                model.stop_progress_scale.fill_(float(progress_scale_override))
            if progress_bias_override is not None:
                model.stop_progress_bias.fill_(float(progress_bias_override))
    model_progress_scale = getattr(model, "stop_progress_scale", None)
    model_progress_bias = getattr(model, "stop_progress_bias", None)
    asr_backend = asr_backend if asr_backend is not None else build_asr_backend(args)
    speaker_backend = speaker_backend if speaker_backend is not None else build_speaker_backend(args)
    sample_rate = int(model.sample_rate)
    step_seconds = _step_seconds(model, sample_rate)

    text_rows = read_jsonl(args.text_manifest)
    max_texts = int(getattr(args, "max_texts", 0))
    if max_texts > 0:
        text_rows = text_rows[:max_texts]
    target_audio = {
        str(row.get("id")): str(row.get("audio") or row.get("wav"))
        for row in read_jsonl(args.target_audio_manifest)
    } if args.target_audio_manifest else {}
    centroid = load_centroid(args.speaker_centroids, args.speaker_id) if args.speaker_centroids else None
    if args.mode == "centroid-only":
        if centroid is None:
            raise ValueError("centroid-only mode requires --speaker-centroids and --speaker-id")
    if args.mode == "speaker-reference-embedding" and speaker_backend is None:
        raise ValueError("speaker-reference-embedding mode requires a speaker backend")

    reference_embedding_cache: dict[str, torch.Tensor] = {}
    reference_speaker_backend = getattr(speaker_backend, "encode_reference", speaker_backend)

    def reference_embedding_for(path: str) -> Optional[torch.Tensor]:
        if not path or reference_speaker_backend is None:
            return None
        if path not in reference_embedding_cache:
            reference_embedding_cache[path] = reference_speaker_backend(path)
        return reference_embedding_cache[path]

    records: list[dict[str, Any]] = []
    speaker_vectors: list[Optional[torch.Tensor]] = []
    reference_group_keys: list[str] = []
    for row_index, row in enumerate(text_rows):
        text_id = str(row.get("id", row_index))
        text = normalize_tts_text(str(row.get("text") or ""))
        if not text:
            continue
        tags = row.get("tags") or []
        if isinstance(tags, str):
            tags = [tags]
        tags = [str(tag) for tag in tags]
        if any(character.isascii() and character.isalnum() for character in text):
            tags.append("ascii_or_code_switch")
        if row.get("category"):
            tags.append(str(row["category"]))
        tags = sorted(set(tags))
        row_reference_wav = str(
            row.get("reference_wav")
            or row.get("reference_audio")
            or args.reference_wav
            or ""
        )
        reference_group_key = str(row.get("reference_id") or row_reference_wav or "none")
        public_reference_id = row.get("reference_id")
        if public_reference_id is None and row_reference_wav:
            public_reference_id = "cli-reference" if row_reference_wav == args.reference_wav else f"row-{row_index}"
        row_reference_embedding = reference_embedding_for(row_reference_wav)
        conditioning: dict[str, Any] = {}
        if args.mode == "centroid-only":
            conditioning["speaker_centroid"] = centroid
        elif args.mode == "speaker-reference-embedding":
            if row_reference_embedding is None:
                raise ValueError(
                    f"text row {text_id!r} needs reference_wav for speaker-reference-embedding mode"
                )
            conditioning["speaker_centroid"] = row_reference_embedding
        elif args.mode == "raw-reference-tokens":
            if not row_reference_wav:
                raise ValueError(f"text row {text_id!r} needs reference_wav for raw-reference-tokens mode")
            conditioning["reference_wav_path"] = row_reference_wav
        elif args.mode == "null-speaker":
            conditioning["use_null_speaker"] = True
        target_speaker = row_reference_embedding if row_reference_embedding is not None else centroid
        target_path = target_audio.get(text_id) or _audio_path(
            row.get("target_audio") or row.get("target_wav") or row.get("audio")
        )
        target_steps = compute_target_latent_steps(model, target_path) if target_path else None
        requested_variants = getattr(args, "duration_variant", None)
        variants = (
            [("normal", {})]
            if args.chunked_long_form or getattr(args, "normal_only", False)
            else _selected_generation_variants(
                target_steps,
                args.oracle_window_steps,
                requested_variants,
            )
        )
        for variant, variant_kwargs in variants:
            for seed_offset in range(args.num_seeds):
                seed = int(args.seed + seed_offset)
                torch.manual_seed(seed)
                np.random.seed(seed % (2**32 - 1))
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                effective_min_len = _target_cps_min_len(
                    text,
                    args.target_chars_per_sec,
                    step_seconds,
                    args.min_len,
                    args.stop_consecutive,
                )
                generate_kwargs = {
                    **conditioning,
                    "min_len": effective_min_len,
                    "max_len": args.max_len,
                    "inference_timesteps": args.inference_timesteps,
                    "cfg_value": args.cfg_value,
                    "generation_seed": seed,
                    "retry_badcase": args.retry_badcase,
                    "retry_badcase_max_times": args.retry_badcase_max_times,
                    "retry_badcase_ratio_threshold": args.retry_badcase_ratio_threshold,
                    "stop_threshold": args.stop_threshold,
                    "stop_consecutive": args.stop_consecutive,
                    "collect_stop_probs": args.collect_stop_probs,
                    "duration_prior_path": getattr(args, "duration_prior_path", ""),
                    "duration_stop_guidance": getattr(args, "duration_stop_guidance", "off"),
                    "duration_lower_quantile": getattr(args, "duration_lower_quantile", "q05"),
                    "duration_upper_quantile": getattr(args, "duration_upper_quantile", "q99"),
                    "duration_hazard_strength": getattr(args, "duration_hazard_strength", 1.0),
                    "duration_force_upper": getattr(args, "duration_force_upper", True),
                    "duration_head_lower_ratio": getattr(args, "duration_head_lower_ratio", 0.9),
                    "duration_head_upper_ratio": getattr(args, "duration_head_upper_ratio", 1.4),
                    "remaining_guidance_strength": getattr(
                        args, "remaining_guidance_strength", 0.0
                    ),
                    "remaining_stop_threshold": getattr(
                        args, "remaining_stop_threshold", 0.5
                    ),
                    "stop_progress_source": getattr(args, "stop_progress_source", "speech_units"),
                    **variant_kwargs,
                }
                waveform, info, boundaries = _generate_request(
                    model,
                    text,
                    generate_kwargs,
                    chunked=args.chunked_long_form,
                    chunk_chars=args.chunk_chars,
                    min_chunk_chars=args.min_chunk_chars,
                    pause_seconds=args.chunk_pause_sec,
                    target_chars_per_sec=args.target_chars_per_sec,
                    step_seconds=step_seconds,
                    base_min_len=args.min_len,
                    continuation_context_sec=args.continuation_context_sec,
                    continuation_prefix_text_units=args.continuation_prefix_text_units,
                    fixed_chunk_seed=bool(getattr(args, "fixed_chunk_seed", True)),
                    crossfade_ms=args.crossfade_ms,
                    chunk_edge_fade_ms=getattr(args, "chunk_edge_fade_ms", 0.0),
                    chunk_rms_match_db=getattr(args, "chunk_rms_match_db", 0.0),
                )
                safe_text_id = "".join(character if character.isalnum() or character in "-_" else "_" for character in text_id)
                wav_path = output_dir / f"{safe_text_id}_row{row_index}_{variant}_seed{seed}.wav"
                sf.write(wav_path, waveform, sample_rate)
                wav_sha256 = hashlib.sha256(wav_path.read_bytes()).hexdigest()
                duration = waveform.size / float(sample_rate) if sample_rate > 0 else 0.0
                duration_units = count_speech_units(text)
                pace_target_steps = (
                    int(math.ceil((duration_units / args.target_chars_per_sec) / step_seconds))
                    if duration_units > 0 and args.target_chars_per_sec > 0 and step_seconds
                    else None
                )
                target_audio_chars_per_sec = (
                    duration_units / (float(target_steps) * step_seconds)
                    if duration_units > 0 and target_steps is not None and target_steps > 0 and step_seconds
                    else None
                )
                asr_text = asr_backend(str(wav_path)) if asr_backend else None
                cer, wer = _score_text(text, asr_text) if asr_text is not None else (None, None)
                asr_length_ratio, sentence_final_truncation = (
                    _asr_endpoint_flags(text, asr_text) if asr_text is not None else (None, None)
                )
                generated_speaker = speaker_backend(str(wav_path)) if speaker_backend else None
                begin_sim, middle_sim, end_sim = _segment_similarities(
                    waveform,
                    sample_rate,
                    target_speaker,
                    speaker_backend,
                )
                reference_text = row.get("reference_text")
                leakage = None
                if asr_text is not None and reference_text:
                    target_cer, _ = _score_text(text, asr_text)
                    reference_cer, _ = _score_text(str(reference_text), asr_text)
                    leakage = bool(reference_cer + args.leakage_margin < target_cer)
                chunk_pace = [
                    float(value)
                    for value in (info.get("chunk_duration_units_per_sec") or [])
                    if value is not None
                ]
                chunk_rms = [float(value) for value in (info.get("chunk_rms") or [])]
                chunk_pace_cv = (
                    float(np.std(chunk_pace) / np.mean(chunk_pace))
                    if len(chunk_pace) > 1 and float(np.mean(chunk_pace)) > 0
                    else None
                )
                chunk_rms_cv = (
                    float(np.std(chunk_rms) / np.mean(chunk_rms))
                    if len(chunk_rms) > 1 and float(np.mean(chunk_rms)) > 0
                    else None
                )
                transition_boundaries = info.get("transition_boundaries") or boundaries
                boundary_sample_jump_mean, boundary_sample_jump_max = _boundary_sample_jumps(
                    waveform,
                    transition_boundaries,
                )
                chunk_speaker_similarities = _chunk_speaker_similarities(
                    waveform,
                    info.get("chunk_spans") or [],
                    sample_rate,
                    target_speaker,
                    speaker_backend,
                )
                record = {
                    "text_id": text_id,
                    "text": text,
                    "tags": tags,
                    "seed": seed,
                    "mode": args.mode,
                    "reference_id": str(public_reference_id) if public_reference_id is not None else None,
                    "duration_variant": variant,
                    "output_wav_path": str(wav_path),
                    "output_wav_sha256": wav_sha256,
                    "generated_duration": duration,
                    "generated_latent_steps": info.get("generated_steps"),
                    "duration_pred_steps": info.get("duration_pred_steps"),
                    "duration_pred_relative_error": (
                        abs(float(info["duration_pred_steps"]) - float(target_steps))
                        / max(float(target_steps), 1.0)
                        if info.get("duration_pred_steps") is not None and target_steps is not None
                        else None
                    ),
                    "duration_speech_units": info.get("duration_speech_units"),
                    "context_len": info.get("context_len"),
                    "target_text_length": info.get("target_text_length"),
                    "effective_min_len": info.get("min_len", effective_min_len),
                    "min_len": info.get("min_len"),
                    "max_len": info.get("max_len"),
                    "duration_units": duration_units,
                    "duration_units_per_sec": duration_units / duration if duration > 0 else None,
                    # Kept as a compatibility alias; CJK speech units map one-to-one to characters.
                    "chars_per_sec": duration_units / duration if duration > 0 else None,
                    "chunk_durations": info.get("chunk_durations"),
                    "chunk_generation_seeds": info.get("chunk_generation_seeds"),
                    "chunk_texts": info.get("chunk_texts"),
                    "chunk_spans": info.get("chunk_spans"),
                    "chunk_duration_units_per_sec": info.get("chunk_duration_units_per_sec"),
                    "chunk_pace_cv": chunk_pace_cv,
                    "first_to_last_chunk_pace_delta": (
                        float(chunk_pace[-1] - chunk_pace[0]) if len(chunk_pace) > 1 else None
                    ),
                    "asr_transcript": asr_text,
                    "cer": cer,
                    "wer": wer,
                    "asr_length_ratio": asr_length_ratio,
                    "sentence_final_truncation": sentence_final_truncation,
                    "speaker_similarity_to_reference": _cosine(generated_speaker, row_reference_embedding),
                    "speaker_similarity_to_centroid": _cosine(generated_speaker, centroid),
                    "pairwise_speaker_similarity_same_text": None,
                    "pairwise_speaker_similarity_across_texts": None,
                    "pairwise_speaker_similarity_across_references": None,
                    "begin_speaker_similarity": begin_sim,
                    "middle_speaker_similarity": middle_sim,
                    "end_speaker_similarity": end_sim,
                    "begin_to_end_speaker_drop": (
                        float(begin_sim - end_sim) if begin_sim is not None and end_sim is not None else None
                    ),
                    "chunk_speaker_similarities": chunk_speaker_similarities,
                    "first_to_last_sentence_speaker_drop": (
                        float(chunk_speaker_similarities[0] - chunk_speaker_similarities[-1])
                        if len(chunk_speaker_similarities) > 1
                        else None
                    ),
                    "leading_rms": _window_rms(waveform, sample_rate, leading=True),
                    "trailing_rms": _window_rms(waveform, sample_rate, leading=False),
                    "output_rms": _rms(waveform),
                    "chunk_rms": info.get("chunk_rms"),
                    "chunk_rms_gains": info.get("chunk_rms_gains"),
                    "chunk_rms_cv": chunk_rms_cv,
                    "first_to_last_chunk_rms_db_delta": (
                        float(20.0 * math.log10(max(chunk_rms[-1], 1.0e-8) / max(chunk_rms[0], 1.0e-8)))
                        if len(chunk_rms) > 1
                        else None
                    ),
                    "boundary_rms_jump": _boundary_jump(waveform, transition_boundaries, sample_rate),
                    "boundary_sample_jump_mean": boundary_sample_jump_mean,
                    "boundary_sample_jump_max": boundary_sample_jump_max,
                    "chunk_pause_seconds": info.get("chunk_pause_seconds"),
                    "stop_reason": info.get("stop_reason"),
                    "stop_step": info.get("stop_step"),
                    "stop_raw_step": info.get("stop_raw_step"),
                    "stop_selected_step": info.get("stop_selected_step"),
                    "stop_probs": info.get("stop_probs"),
                    "remaining_log_predictions": info.get("remaining_log_predictions"),
                    "remaining_pred_steps": info.get("remaining_pred_steps"),
                    "remaining_prior_steps": info.get("remaining_prior_steps"),
                    "remaining_guided_stop_probs": info.get(
                        "remaining_guided_stop_probs"
                    ),
                    "remaining_guidance_biases": info.get("remaining_guidance_biases"),
                    "duration_prior_lower": info.get("duration_prior_lower"),
                    "duration_prior_median": info.get("duration_prior_median"),
                    "duration_prior_upper": info.get("duration_prior_upper"),
                    "blocked_early_stop_count": info.get("blocked_early_stop_count"),
                    "duration_guidance_bias": info.get("duration_guidance_bias"),
                    "duration_prior_relative_position": info.get(
                        "duration_prior_relative_position"
                    ),
                    "retry_count": info.get("retry_count"),
                    "selected_retry_candidate_length": info.get("selected_retry_candidate_length"),
                    "target_latent_steps": target_steps,
                    "pace_target_latent_steps": pace_target_steps,
                    "target_audio_chars_per_sec": target_audio_chars_per_sec,
                    "content_leakage": leakage,
                }
                records.append(record)
                speaker_vectors.append(generated_speaker)
                reference_group_keys.append(reference_group_key)

    groups = defaultdict(list)
    for index, record in enumerate(records):
        groups[(record["text_id"], reference_group_keys[index], record["duration_variant"])].append(index)
    for indices in groups.values():
        vectors = [speaker_vectors[index] for index in indices if speaker_vectors[index] is not None]
        score = _mean_pairwise(vectors)
        for index in indices:
            records[index]["pairwise_speaker_similarity_same_text"] = score
    for index, record in enumerate(records):
        if speaker_vectors[index] is None:
            continue
        others = [
            speaker_vectors[other]
            for other, other_record in enumerate(records)
            if other_record["duration_variant"] == record["duration_variant"]
            and other_record["text_id"] != record["text_id"]
            and reference_group_keys[other] == reference_group_keys[index]
            and speaker_vectors[other] is not None
        ]
        similarities = [_cosine(speaker_vectors[index], value) for value in others]
        similarities = [value for value in similarities if value is not None]
        record["pairwise_speaker_similarity_across_texts"] = (
            float(np.mean(similarities)) if similarities else None
        )
        across_references = [
            speaker_vectors[other]
            for other, other_record in enumerate(records)
            if other_record["duration_variant"] == record["duration_variant"]
            and other_record["text_id"] == record["text_id"]
            and reference_group_keys[other] != reference_group_keys[index]
            and speaker_vectors[other] is not None
        ]
        reference_similarities = [_cosine(speaker_vectors[index], value) for value in across_references]
        reference_similarities = [value for value in reference_similarities if value is not None]
        record["pairwise_speaker_similarity_across_references"] = (
            float(np.mean(reference_similarities)) if reference_similarities else None
        )

    candidate_rerank = str(getattr(args, "candidate_rerank", "none"))
    selected_indices: list[int] = []
    if candidate_rerank == "asr-speaker":
        speaker_weight = float(getattr(args, "candidate_speaker_weight", 0.05))
        boundary_speaker_weight = float(
            getattr(args, "candidate_boundary_speaker_weight", 0.0)
        )
        truncation_penalty = float(getattr(args, "candidate_truncation_penalty", 1.0))
        configured_boundary_max = float(
            getattr(args, "candidate_max_boundary_speaker_drop", -1.0)
        )
        boundary_max = configured_boundary_max if configured_boundary_max >= 0.0 else None
        selected_indices = _select_quality_candidate_indices(
            records,
            reference_group_keys,
            speaker_weight=speaker_weight,
            boundary_speaker_weight=boundary_speaker_weight,
            truncation_penalty=truncation_penalty,
            max_boundary_speaker_drop=boundary_max,
        )
        selected_set = set(selected_indices)
        for index, record in enumerate(records):
            record["candidate_selected"] = index in selected_set
            record["candidate_rerank_score"] = _quality_candidate_score(
                record,
                speaker_weight=speaker_weight,
                boundary_speaker_weight=boundary_speaker_weight,
                truncation_penalty=truncation_penalty,
            )
        for index in selected_indices:
            record = records[index]
            if speaker_vectors[index] is None:
                continue
            others = [
                speaker_vectors[other]
                for other in selected_indices
                if records[other]["duration_variant"] == record["duration_variant"]
                and records[other]["text_id"] != record["text_id"]
                and reference_group_keys[other] == reference_group_keys[index]
                and speaker_vectors[other] is not None
            ]
            similarities = [_cosine(speaker_vectors[index], value) for value in others]
            similarities = [value for value in similarities if value is not None]
            record["selected_pairwise_speaker_similarity_across_texts"] = (
                float(np.mean(similarities)) if similarities else None
            )

    def values(name: str, *, variant: str = "normal") -> list[float]:
        return [
            float(record[name])
            for record in records
            if record["duration_variant"] == variant and record.get(name) is not None
        ]

    normal_cps = values("chars_per_sec")
    target_pairs = [
        record
        for record in records
        if record["duration_variant"] == "normal"
        and record.get("target_latent_steps") is not None
        and record.get("generated_latent_steps") is not None
    ]
    pace_pairs = [
        record
        for record in records
        if record["duration_variant"] == "normal"
        and record.get("pace_target_latent_steps") is not None
        and record.get("generated_latent_steps") is not None
    ]
    duration_cvs = []
    output_rms_cvs = []
    normal_duration_groups = defaultdict(list)
    normal_rms_groups = defaultdict(list)
    for record_index, record in enumerate(records):
        if record["duration_variant"] == "normal":
            group_key = (record["text_id"], reference_group_keys[record_index])
            normal_duration_groups[group_key].append(float(record["generated_duration"]))
            normal_rms_groups[group_key].append(float(record["output_rms"]))
    for durations in normal_duration_groups.values():
        if len(durations) > 1 and float(np.mean(durations)) > 0:
            duration_cvs.append(float(np.std(durations) / np.mean(durations)))
    for rms_values in normal_rms_groups.values():
        if len(rms_values) > 1 and float(np.mean(rms_values)) > 0:
            output_rms_cvs.append(float(np.std(rms_values) / np.mean(rms_values)))

    duration_variants = sorted({record["duration_variant"] for record in records})
    cer_by_variant = {}
    wer_by_variant = {}
    outlier_rate_by_variant = {}
    for variant in duration_variants:
        variant_records = [record for record in records if record["duration_variant"] == variant]
        variant_values = [
            float(record["cer"])
            for record in variant_records
            if record.get("cer") is not None
        ]
        variant_wer_values = [
            float(record["wer"])
            for record in variant_records
            if record.get("wer") is not None
        ]
        cer_by_variant[variant] = float(np.mean(variant_values)) if variant_values else None
        wer_by_variant[variant] = float(np.mean(variant_wer_values)) if variant_wer_values else None
        outlier_rate_by_variant[variant] = (
            float(np.mean([value >= float(args.asr_outlier_cer) for value in variant_values]))
            if variant_values
            else None
        )

    cer_by_tag = {}
    wer_by_tag = {}
    all_tags = sorted({tag for record in records for tag in record.get("tags", [])})
    for tag in all_tags:
        tagged = [
            record
            for record in records
            if record["duration_variant"] == "normal" and tag in record.get("tags", [])
        ]
        tag_cer = [float(record["cer"]) for record in tagged if record.get("cer") is not None]
        tag_wer = [float(record["wer"]) for record in tagged if record.get("wer") is not None]
        cer_by_tag[tag] = float(np.mean(tag_cer)) if tag_cer else None
        wer_by_tag[tag] = float(np.mean(tag_wer)) if tag_wer else None
    cer_by_variant_and_tag = {}
    wer_by_variant_and_tag = {}
    for variant in duration_variants:
        cer_by_variant_and_tag[variant] = {}
        wer_by_variant_and_tag[variant] = {}
        for tag in all_tags:
            tagged = [
                record
                for record in records
                if record["duration_variant"] == variant and tag in record.get("tags", [])
            ]
            tag_cer = [float(record["cer"]) for record in tagged if record.get("cer") is not None]
            tag_wer = [float(record["wer"]) for record in tagged if record.get("wer") is not None]
            cer_by_variant_and_tag[variant][tag] = float(np.mean(tag_cer)) if tag_cer else None
            wer_by_variant_and_tag[variant][tag] = float(np.mean(tag_wer)) if tag_wer else None
    asr_outliers = [
        {
            "text_id": record["text_id"],
            "reference_id": record.get("reference_id"),
            "seed": record["seed"],
            "cer": record["cer"],
            "wav": record["output_wav_path"],
        }
        for record in records
        if record["duration_variant"] == "normal"
        and record.get("cer") is not None
        and float(record["cer"]) >= float(args.asr_outlier_cer)
    ]

    summary = {
        "checkpoint": args.checkpoint,
        "mode": args.mode,
        "duration_stop_guidance": getattr(args, "duration_stop_guidance", "off"),
        "duration_hazard_strength": getattr(args, "duration_hazard_strength", 1.0),
        "duration_head_lower_ratio": getattr(args, "duration_head_lower_ratio", 0.9),
        "duration_head_upper_ratio": getattr(args, "duration_head_upper_ratio", 1.4),
        "remaining_guidance_strength": getattr(args, "remaining_guidance_strength", 0.0),
        "remaining_stop_threshold": getattr(args, "remaining_stop_threshold", 0.5),
        "stop_progress_source": getattr(args, "stop_progress_source", "speech_units"),
        "evaluation_contract": {
            "text_manifest_sha256": hashlib.sha256(Path(args.text_manifest).read_bytes()).hexdigest(),
            "target_audio_manifest_sha256": (
                hashlib.sha256(Path(args.target_audio_manifest).read_bytes()).hexdigest()
                if args.target_audio_manifest
                else None
            ),
            "max_texts": int(getattr(args, "max_texts", 0)),
            "num_seeds": int(args.num_seeds),
            "seed": int(args.seed),
            "mode": args.mode,
            "chunked_long_form": bool(args.chunked_long_form),
            "chunk_chars": int(getattr(args, "chunk_chars", 80)),
            "min_chunk_chars": int(getattr(args, "min_chunk_chars", 12)),
            "chunk_pause_sec": float(getattr(args, "chunk_pause_sec", 0.35)),
            "crossfade_ms": float(getattr(args, "crossfade_ms", 0.0)),
            "fixed_chunk_seed": bool(getattr(args, "fixed_chunk_seed", True)),
            "chunk_rms_match_db": float(getattr(args, "chunk_rms_match_db", 0.0)),
            "chunk_edge_fade_ms": float(getattr(args, "chunk_edge_fade_ms", 0.0)),
            "continuation_context_sec": float(getattr(args, "continuation_context_sec", 0.0)),
            "target_chars_per_sec": float(args.target_chars_per_sec),
            "inference_timesteps": int(args.inference_timesteps),
            "cfg_value": float(args.cfg_value),
            "min_len": int(args.min_len),
            "max_len": int(args.max_len),
            "stop_threshold": float(args.stop_threshold),
            "stop_consecutive": int(args.stop_consecutive),
            "retry_badcase": bool(args.retry_badcase),
            "retry_badcase_max_times": int(args.retry_badcase_max_times),
            "retry_badcase_ratio_threshold": float(args.retry_badcase_ratio_threshold),
            "deterministic_kernels": bool(getattr(args, "deterministic_kernels", False)),
            "speaker_segment_activity_trim": "rms_top_db_35",
            "duration_lower_quantile": getattr(args, "duration_lower_quantile", "q05"),
            "duration_upper_quantile": getattr(args, "duration_upper_quantile", "q99"),
            "duration_force_upper": bool(getattr(args, "duration_force_upper", True)),
            "duration_head_lower_ratio": float(getattr(args, "duration_head_lower_ratio", 0.9)),
            "duration_head_upper_ratio": float(getattr(args, "duration_head_upper_ratio", 1.4)),
            "remaining_guidance_strength": float(
                getattr(args, "remaining_guidance_strength", 0.0)
            ),
            "remaining_stop_threshold": float(
                getattr(args, "remaining_stop_threshold", 0.5)
            ),
            "stop_progress_source": getattr(args, "stop_progress_source", "speech_units"),
            "speaker_dit_gate_scale": speaker_dit_gate_scale,
            "speaker_dit_injection_target": model_speaker_dit_injection_target,
            "speaker_projector_blend_alpha": speaker_projector_blend_alpha,
            "speaker_projector_baseline_sha256": speaker_projector_baseline_sha256,
            "res_to_dit_blend_alpha": res_to_dit_blend_alpha,
            "res_to_dit_baseline_sha256": res_to_dit_baseline_sha256,
            "speaker_res_gate_scale": speaker_res_gate_scale,
            "speaker_res_effective_gate": (
                float(torch.tanh(model_speaker_res_gate.detach().float()).cpu().item())
                if model_speaker_res_gate is not None
                else None
            ),
            "speaker_dit_effective_gate": (
                float(torch.tanh(model_speaker_dit_gate.detach().float()).cpu().item())
                if model_speaker_dit_gate is not None
                else None
            ),
            "stop_progress_scale": (
                float(model_progress_scale.detach().float().cpu().item())
                if model_progress_scale is not None
                else None
            ),
            "stop_progress_bias": (
                float(model_progress_bias.detach().float().cpu().item())
                if model_progress_bias is not None
                else None
            ),
            "candidate_rerank": candidate_rerank,
            "candidate_speaker_weight": float(getattr(args, "candidate_speaker_weight", 0.05)),
            "candidate_boundary_speaker_weight": float(
                getattr(args, "candidate_boundary_speaker_weight", 0.0)
            ),
            "candidate_truncation_penalty": float(
                getattr(args, "candidate_truncation_penalty", 1.0)
            ),
            "candidate_max_boundary_speaker_drop": float(
                getattr(args, "candidate_max_boundary_speaker_drop", -1.0)
            ),
        },
        "sample_count": len(records),
        "text_row_count": len(text_rows),
        "normal_cer_mean": float(np.mean(values("cer"))) if values("cer") else None,
        "normal_wer_mean": float(np.mean(values("wer"))) if values("wer") else None,
        "sentence_final_truncation_rate": (
            float(np.mean([
                record["sentence_final_truncation"]
                for record in records
                if record["duration_variant"] == "normal"
                and record["sentence_final_truncation"] is not None
            ]))
            if any(
                record["duration_variant"] == "normal"
                and record["sentence_final_truncation"] is not None
                for record in records
            )
            else None
        ),
        "normal_chars_per_sec_median": float(np.median(normal_cps)) if normal_cps else None,
        "normal_chars_per_sec_p95": float(np.percentile(normal_cps, 95)) if normal_cps else None,
        "normal_duration_units_per_sec_median": (
            float(np.median(values("duration_units_per_sec")))
            if values("duration_units_per_sec")
            else None
        ),
        "normal_duration_units_per_sec_p95": (
            float(np.percentile(values("duration_units_per_sec"), 95))
            if values("duration_units_per_sec")
            else None
        ),
        "cer_mean_by_duration_variant": cer_by_variant,
        "wer_mean_by_duration_variant": wer_by_variant,
        "asr_outlier_rate_by_duration_variant": outlier_rate_by_variant,
        "normal_cer_by_tag": cer_by_tag,
        "normal_wer_by_tag": wer_by_tag,
        "cer_mean_by_duration_variant_and_tag": cer_by_variant_and_tag,
        "wer_mean_by_duration_variant_and_tag": wer_by_variant_and_tag,
        "asr_outlier_count": len(asr_outliers),
        "normal_asr_outlier_rate": outlier_rate_by_variant.get("normal"),
        "asr_outliers": asr_outliers,
        "oracle_window_cer_improvement": (
            cer_by_variant.get("normal") - cer_by_variant.get("oracle-window")
            if cer_by_variant.get("normal") is not None and cer_by_variant.get("oracle-window") is not None
            else None
        ),
        "early_stop_rate": (
            float(np.mean([
                record["generated_latent_steps"] < record["target_latent_steps"] - args.oracle_window_steps
                for record in target_pairs
            ]))
            if target_pairs
            else None
        ),
        "overrun_rate": (
            float(np.mean([
                record["generated_latent_steps"] > record["target_latent_steps"] + args.oracle_window_steps
                for record in target_pairs
            ]))
            if target_pairs
            else None
        ),
        "pace_early_stop_rate": (
            float(np.mean([
                record["generated_latent_steps"]
                < record["pace_target_latent_steps"] - args.oracle_window_steps
                for record in pace_pairs
            ]))
            if pace_pairs
            else None
        ),
        "pace_overrun_rate": (
            float(np.mean([
                record["generated_latent_steps"]
                > record["pace_target_latent_steps"] + args.oracle_window_steps
                for record in pace_pairs
            ]))
            if pace_pairs
            else None
        ),
        "target_audio_chars_per_sec_median": (
            float(np.median(values("target_audio_chars_per_sec")))
            if values("target_audio_chars_per_sec")
            else None
        ),
        "target_audio_chars_per_sec_p05": (
            float(np.percentile(values("target_audio_chars_per_sec"), 5))
            if values("target_audio_chars_per_sec")
            else None
        ),
        "target_audio_chars_per_sec_p95": (
            float(np.percentile(values("target_audio_chars_per_sec"), 95))
            if values("target_audio_chars_per_sec")
            else None
        ),
        "duration_cv": float(np.median(duration_cvs)) if duration_cvs else None,
        "duration_pred_relative_error_mean": (
            float(np.mean(values("duration_pred_relative_error")))
            if values("duration_pred_relative_error")
            else None
        ),
        "duration_pred_relative_error_p95": (
            float(np.percentile(values("duration_pred_relative_error"), 95))
            if values("duration_pred_relative_error")
            else None
        ),
        "output_rms_median": (
            float(np.median(values("output_rms"))) if values("output_rms") else None
        ),
        "output_rms_cv": float(np.median(output_rms_cvs)) if output_rms_cvs else None,
        "chunk_pace_cv_median": (
            float(np.median(values("chunk_pace_cv"))) if values("chunk_pace_cv") else None
        ),
        "first_to_last_chunk_pace_delta_p95": (
            float(np.percentile(values("first_to_last_chunk_pace_delta"), 95))
            if values("first_to_last_chunk_pace_delta")
            else None
        ),
        "first_to_last_chunk_pace_abs_delta_p95": (
            float(np.percentile(np.abs(values("first_to_last_chunk_pace_delta")), 95))
            if values("first_to_last_chunk_pace_delta")
            else None
        ),
        "chunk_rms_cv_median": (
            float(np.median(values("chunk_rms_cv"))) if values("chunk_rms_cv") else None
        ),
        "first_to_last_chunk_rms_db_abs_delta_p95": (
            float(np.percentile(np.abs(values("first_to_last_chunk_rms_db_delta")), 95))
            if values("first_to_last_chunk_rms_db_delta")
            else None
        ),
        "speaker_pairwise_same_text_median": (
            float(np.median(values("pairwise_speaker_similarity_same_text")))
            if values("pairwise_speaker_similarity_same_text")
            else None
        ),
        "speaker_pairwise_across_texts_median": (
            float(np.median(values("pairwise_speaker_similarity_across_texts")))
            if values("pairwise_speaker_similarity_across_texts")
            else None
        ),
        "speaker_pairwise_across_references_median": (
            float(np.median(values("pairwise_speaker_similarity_across_references")))
            if values("pairwise_speaker_similarity_across_references")
            else None
        ),
        "speaker_similarity_to_reference_p10": (
            float(np.percentile(values("speaker_similarity_to_reference"), 10))
            if values("speaker_similarity_to_reference")
            else None
        ),
        "speaker_similarity_to_centroid_p10": (
            float(np.percentile(values("speaker_similarity_to_centroid"), 10))
            if values("speaker_similarity_to_centroid")
            else None
        ),
        "begin_to_end_speaker_drop_p95": (
            float(np.percentile(values("begin_to_end_speaker_drop"), 95))
            if values("begin_to_end_speaker_drop")
            else None
        ),
        "first_to_last_sentence_speaker_drop_p95": (
            float(np.percentile(values("first_to_last_sentence_speaker_drop"), 95))
            if values("first_to_last_sentence_speaker_drop")
            else None
        ),
        "boundary_rms_jump_median": (
            float(np.median(values("boundary_rms_jump"))) if values("boundary_rms_jump") else None
        ),
        "boundary_sample_jump_mean": (
            float(np.mean(values("boundary_sample_jump_mean")))
            if values("boundary_sample_jump_mean")
            else None
        ),
        "boundary_sample_jump_p95_max": (
            float(np.percentile(values("boundary_sample_jump_max"), 95))
            if values("boundary_sample_jump_max")
            else None
        ),
        "content_leakage_rate": (
            float(np.mean([record["content_leakage"] for record in records if record["content_leakage"] is not None]))
            if any(record["content_leakage"] is not None for record in records)
            else None
        ),
    }
    if selected_indices:
        selected_records = [records[index] for index in selected_indices]

        def selected_values(name: str, *, variant: str = "normal") -> list[float]:
            return [
                float(record[name])
                for record in selected_records
                if record["duration_variant"] == variant and record.get(name) is not None
            ]

        selected_truncation = [
            bool(record["sentence_final_truncation"])
            for record in selected_records
            if record["duration_variant"] == "normal"
            and record.get("sentence_final_truncation") is not None
        ]
        summary.update(
            {
                "candidate_rerank": candidate_rerank,
                "selected_sample_count": len(selected_records),
                "selected_normal_cer_mean": (
                    float(np.mean(selected_values("cer"))) if selected_values("cer") else None
                ),
                "selected_normal_wer_mean": (
                    float(np.mean(selected_values("wer"))) if selected_values("wer") else None
                ),
                "selected_normal_chars_per_sec_median": (
                    float(np.median(selected_values("chars_per_sec")))
                    if selected_values("chars_per_sec")
                    else None
                ),
                "selected_normal_chars_per_sec_p95": (
                    float(np.percentile(selected_values("chars_per_sec"), 95))
                    if selected_values("chars_per_sec")
                    else None
                ),
                "selected_sentence_final_truncation_rate": (
                    float(np.mean(selected_truncation)) if selected_truncation else None
                ),
                "selected_speaker_pairwise_across_texts_median": (
                    float(
                        np.median(
                            selected_values("selected_pairwise_speaker_similarity_across_texts")
                        )
                    )
                    if selected_values("selected_pairwise_speaker_similarity_across_texts")
                    else None
                ),
                "selected_speaker_similarity_to_reference_p10": (
                    float(np.percentile(selected_values("speaker_similarity_to_reference"), 10))
                    if selected_values("speaker_similarity_to_reference")
                    else None
                ),
                "selected_speaker_similarity_to_centroid_p10": (
                    float(np.percentile(selected_values("speaker_similarity_to_centroid"), 10))
                    if selected_values("speaker_similarity_to_centroid")
                    else None
                ),
                "selected_begin_to_end_speaker_drop_p95": (
                    float(np.percentile(selected_values("begin_to_end_speaker_drop"), 95))
                    if selected_values("begin_to_end_speaker_drop")
                    else None
                ),
                "selected_first_to_last_sentence_speaker_drop_p95": (
                    float(
                        np.percentile(
                            selected_values("first_to_last_sentence_speaker_drop"), 95
                        )
                    )
                    if selected_values("first_to_last_sentence_speaker_drop")
                    else None
                ),
                "selected_boundary_rms_jump_median": (
                    float(np.median(selected_values("boundary_rms_jump")))
                    if selected_values("boundary_rms_jump")
                    else None
                ),
                "selected_output_rms_median": (
                    float(np.median(selected_values("output_rms")))
                    if selected_values("output_rms")
                    else None
                ),
                "selected_boundary_fallback_count": sum(
                    1
                    for record in selected_records
                    if float(getattr(args, "candidate_max_boundary_speaker_drop", -1.0)) >= 0.0
                    and (
                        _candidate_boundary_speaker_drop(record) is None
                        or _candidate_boundary_speaker_drop(record)
                        > float(args.candidate_max_boundary_speaker_drop)
                    )
                ),
            }
        )
        with (output_dir / "selected_samples.jsonl").open("w", encoding="utf-8") as handle:
            for record in selected_records:
                handle.write(json.dumps(record, ensure_ascii=False, default=_jsonable) + "\n")
    with (output_dir / "samples.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, default=_jsonable) + "\n")
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, default=_jsonable)
    return records, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--text-manifest", required=True)
    parser.add_argument("--target-audio-manifest", default="")
    parser.add_argument("--reference-wav", default="")
    parser.add_argument("--speaker-centroids", default="")
    parser.add_argument("--speaker-id", default="")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["centroid-only", "speaker-reference-embedding", "raw-reference-tokens", "null-speaker"],
    )
    parser.add_argument("--num-seeds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--max-texts", type=int, default=0, help="evaluate only the first N rows; 0 keeps all")
    parser.add_argument("--chunked-long-form", action="store_true")
    parser.add_argument("--chunk-chars", type=int, default=80)
    parser.add_argument("--min-chunk-chars", type=int, default=12)
    parser.add_argument("--chunk-pause-sec", type=float, default=0.35)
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
    parser.add_argument("--continuation-context-sec", type=float, default=0.0)
    parser.add_argument("--continuation-prefix-text-units", type=int, default=25)
    parser.add_argument(
        "--fixed-chunk-seed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="reuse each request seed across chunks; request seeds still vary independently",
    )
    parser.add_argument("--target-chars-per-sec", type=float, default=0.0)
    parser.add_argument("--asr-backend", default="none", help="none, command, whisper, or module:function")
    parser.add_argument("--asr-command", default="", help="shell command template containing {wav}")
    parser.add_argument("--asr-model", default="", help="local/Hugging Face Whisper checkpoint")
    parser.add_argument("--asr-device", default="cuda")
    parser.add_argument("--asr-chunk-sec", type=float, default=30.0)
    parser.add_argument("--asr-chunk-overlap-sec", type=float, default=1.0)
    parser.add_argument("--speaker-encoder-backend", default="ecapa", help="none, ecapa, or module:function")
    parser.add_argument("--speaker-encoder", default="speechbrain/spkrec-ecapa-voxceleb")
    parser.add_argument("--speaker-encoder-device", default="cpu")
    parser.add_argument("--speaker-window-sec", type=float, default=3.0)
    parser.add_argument("--speaker-hop-sec", type=float, default=1.5)
    parser.add_argument("--speaker-max-windows", type=int, default=12)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--deterministic-kernels",
        action="store_true",
        help="use deterministic CUDA kernels for reproducibility audits; may reduce throughput",
    )
    parser.add_argument("--inference-timesteps", type=int, default=10)
    parser.add_argument("--cfg-value", type=float, default=2.0)
    parser.add_argument("--min-len", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=2000)
    parser.add_argument("--stop-threshold", type=float, default=0.65)
    parser.add_argument("--stop-consecutive", type=int, default=2)
    parser.add_argument(
        "--speaker-dit-gate-scale",
        type=float,
        default=1.0,
        help="attenuate the checkpoint's effective DiT speaker gate for calibration; range [0, 1]",
    )
    parser.add_argument(
        "--speaker-projector-baseline-state",
        default="",
        help="small baseline speaker_projector state used for checkpoint-delta calibration",
    )
    parser.add_argument(
        "--speaker-projector-blend-alpha",
        type=float,
        default=1.0,
        help="apply this fraction of the loaded checkpoint's speaker_projector delta; range [0, 1]",
    )
    parser.add_argument(
        "--speaker-res-gate-scale",
        type=float,
        default=1.0,
        help="attenuate the checkpoint's effective residual speaker gate; range [0, 1]",
    )
    parser.add_argument(
        "--res-to-dit-baseline-state",
        default="",
        help="small baseline res_to_dit_proj state used for checkpoint-delta calibration",
    )
    parser.add_argument(
        "--res-to-dit-blend-alpha",
        type=float,
        default=1.0,
        help="apply this fraction of the loaded checkpoint's res_to_dit_proj delta; range [0, 1]",
    )
    parser.add_argument(
        "--speaker-dit-injection-target",
        choices=["checkpoint", "all", "acoustic"],
        default="checkpoint",
        help="override whether the DiT speaker residual reaches all conditioning or only its acoustic half",
    )
    parser.add_argument(
        "--stop-progress-scale",
        type=float,
        default=None,
        help="override the checkpoint's endpoint-progress scale for calibration sweeps",
    )
    parser.add_argument(
        "--stop-progress-bias",
        type=float,
        default=None,
        help="override the checkpoint's endpoint-progress bias for calibration sweeps",
    )
    parser.add_argument(
        "--duration-stop-guidance",
        choices=["off", "constant", "quantile", "head"],
        default="off",
    )
    parser.add_argument("--duration-prior-path", default="")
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
    parser.add_argument("--remaining-guidance-strength", type=float, default=0.0)
    parser.add_argument("--remaining-stop-threshold", type=float, default=0.5)
    parser.add_argument(
        "--stop-progress-source",
        choices=("speech_units", "duration_head"),
        default="speech_units",
    )
    parser.add_argument(
        "--duration-force-upper",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--collect-stop-probs", action="store_true")
    parser.add_argument("--retry-badcase", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--retry-badcase-max-times", type=int, default=5)
    parser.add_argument("--retry-badcase-ratio-threshold", type=float, default=1.25)
    parser.add_argument("--oracle-window-steps", type=int, default=2)
    parser.add_argument(
        "--duration-variant",
        action="append",
        choices=("normal", "oracle-window", "forced-fixed"),
        default=None,
        help="evaluate only this duration variant; repeat to select more than one",
    )
    parser.add_argument(
        "--normal-only",
        action="store_true",
        help="retain target-duration diagnostics but skip oracle-window and forced-fixed generations",
    )
    parser.add_argument("--leakage-margin", type=float, default=0.05)
    parser.add_argument("--asr-outlier-cer", type=float, default=0.5)
    parser.add_argument(
        "--candidate-rerank",
        choices=("none", "asr-speaker"),
        default="none",
        help="select one quality candidate per text after evaluating all seeds",
    )
    parser.add_argument("--candidate-speaker-weight", type=float, default=0.05)
    parser.add_argument("--candidate-boundary-speaker-weight", type=float, default=0.0)
    parser.add_argument(
        "--candidate-max-boundary-speaker-drop",
        type=float,
        default=-1.0,
        help=(
            "prefer candidates whose worst begin/end or first/last-sentence speaker drop "
            "is at or below this value; negative disables the hard preference"
        ),
    )
    parser.add_argument("--candidate-truncation-penalty", type=float, default=1.0)
    args = parser.parse_args()
    if args.num_seeds < 1:
        parser.error("--num-seeds must be >= 1")
    if args.max_texts < 0:
        parser.error("--max-texts must be non-negative")
    if args.candidate_speaker_weight < 0:
        parser.error("--candidate-speaker-weight must be non-negative")
    if args.candidate_boundary_speaker_weight < 0:
        parser.error("--candidate-boundary-speaker-weight must be non-negative")
    if args.candidate_truncation_penalty < 0:
        parser.error("--candidate-truncation-penalty must be non-negative")
    if args.candidate_rerank != "none" and args.num_seeds < 2:
        parser.error("candidate reranking requires --num-seeds >= 2")
    if args.candidate_rerank == "asr-speaker" and args.asr_backend == "none":
        parser.error("asr-speaker candidate reranking requires an ASR backend")
    if args.normal_only and args.duration_variant:
        parser.error("--normal-only cannot be combined with --duration-variant")
    if args.chunked_long_form and args.duration_variant and args.duration_variant != ["normal"]:
        parser.error("chunked long-form supports only the normal duration variant")
    if args.continuation_context_sec < 0:
        parser.error("--continuation-context-sec must be non-negative")
    if args.crossfade_ms < 0:
        parser.error("--crossfade-ms must be non-negative")
    if args.chunk_edge_fade_ms < 0:
        parser.error("--chunk-edge-fade-ms must be non-negative")
    if args.chunk_rms_match_db < 0:
        parser.error("--chunk-rms-match-db must be non-negative")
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
    if args.continuation_prefix_text_units < 1:
        parser.error("--continuation-prefix-text-units must be >= 1")
    if args.mode == "centroid-only" and (not args.speaker_centroids or not args.speaker_id):
        parser.error("centroid-only requires --speaker-centroids and --speaker-id")
    # Reference modes may provide reference_wav per text-manifest row. The
    # evaluator validates each row after loading the manifest.
    return args


def main() -> None:
    args = parse_args()
    _, summary = run_evaluation(args)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
