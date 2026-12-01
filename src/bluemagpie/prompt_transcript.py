"""MOSS-Audio helpers for prompt transcription and speaker descriptions."""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Any


_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"</?think>", flags=re.IGNORECASE)
_RECORDING_QUALITY_KEYWORDS = (
    "錄音",
    "录音",
    "收音",
    "背景噪",
    "噪音",
    "雜訊",
    "杂讯",
    "麥克風",
    "麦克风",
    "音訊品質",
    "音频质量",
    "音質",
    "音质",
)
DEFAULT_SPEAKER_DESCRIPTION_INSTRUCTION = (
    "你是用於 TTS speaker conditioning 的語者描述器。請描述說話者本人，並只根據這段音訊推測「語者本人」"
    "穩定且可模仿的聲音特徵，不要轉錄或摘要說話內容。請詳細描述：推測性別與年齡層、"
    "音高範圍、音色、共鳴位置、嗓音厚薄、亮暗、鼻音感、咬字清晰度、發音習慣、"
    "口音或方言線索、語調起伏、語速、停頓節奏、能量、情緒與說話風格。不要描述"
    "錄音品質、麥克風、背景噪音、房間、距離或裝置。請用繁體中文輸出 1 段詳細描述，"
    "長度 2 到 4 句完整句子；只輸出最終答案，不要條列、不要逐字稿、不要 <think> "
    "或推理過程。描述應以「推測這位語者」開頭，輸出完該段後立刻停止。"
)


def strip_reasoning(text: str) -> str:
    """Remove common reasoning wrappers from audio-LLM transcription output."""
    text = _THINK_RE.sub("", text)
    text = _THINK_TAG_RE.sub("", text)
    return text.strip()


def clean_transcript(text: str) -> str:
    text = strip_reasoning(text)
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].strip()
    text = text.strip().strip("`")
    for prefix in (
        "Transcript:",
        "Transcription:",
        "逐字稿：",
        "逐字稿:",
        "轉錄：",
        "转录：",
    ):
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
    return text.strip().strip("\"'“”‘’")


def remove_recording_quality_phrases(text: str) -> str:
    """Remove recording/environment quality clauses from speaker descriptions."""

    text = (text or "").strip()
    if not text:
        return ""
    clauses = [p.strip(" `\"'“”‘’。、，,；;") for p in re.split(r"[，,。；;\n]+", text)]
    kept = [
        clause
        for clause in clauses
        if clause and not any(keyword in clause for keyword in _RECORDING_QUALITY_KEYWORDS)
    ]
    if not kept:
        return text
    return "，".join(kept).strip("，")


def to_traditional_chinese(text: str, config: str = "s2twp") -> str:
    """Convert text to Traditional Chinese with OpenCC.

    The dependency is optional so normal TTS inference stays lightweight.
    Install with ``pip install opencc-python-reimplemented`` or
    ``pip install -e ".[prompt]"``.
    """

    try:
        from opencc import OpenCC
    except ModuleNotFoundError as exc:  # pragma: no cover - depends on env extras
        raise RuntimeError(
            "Traditional Chinese conversion requires OpenCC. Install "
            "`opencc-python-reimplemented` or `pip install -e \".[prompt]\"`."
        ) from exc
    return OpenCC(config).convert(text)


def _extract_text(payload: dict[str, Any]) -> str:
    if isinstance(payload.get("text"), str):
        return payload["text"]
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                return message["content"]
            if isinstance(first.get("text"), str):
                return first["text"]
    raise ValueError(f"MOSS-Audio response did not contain transcription text: keys={list(payload)}")


def transcribe_with_moss_audio_generate(
    audio_path: str | Path,
    base_url: str,
    *,
    instruction: str = "請轉錄這段音訊。只輸出逐字稿，不要加入說明。",
    timeout_sec: float = 120.0,
    max_new_tokens: int = 1024,
) -> str:
    """Call a local MOSS-Audio SGLang ``/generate`` endpoint."""

    if not base_url:
        raise ValueError("base_url is required")
    url = base_url.rstrip("/") + "/generate"
    body = {
        "text": instruction,
        "audio_data": str(audio_path),
        "sampling_params": {
            "max_new_tokens": max_new_tokens,
            "temperature": 0.0,
        },
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_sec) as response:  # noqa: S310 - user-provided service
        payload = json.loads(response.read().decode("utf-8"))
    return clean_transcript(_extract_text(payload))


def transcribe_with_moss_audio_chat(
    audio_path: str | Path,
    base_url: str,
    *,
    instruction: str = "請轉錄這段音訊。只輸出逐字稿，不要加入說明。",
    timeout_sec: float = 120.0,
    max_tokens: int = 1024,
) -> str:
    """Call a local MOSS-Audio OpenAI-compatible chat endpoint."""

    if not base_url:
        raise ValueError("base_url is required")
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = {
        "model": "default",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "audio_url", "audio_url": {"url": str(audio_path)}},
                    {"type": "text", "text": instruction},
                ],
            }
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "separate_reasoning": True,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_sec) as response:  # noqa: S310 - user-provided service
        payload = json.loads(response.read().decode("utf-8"))
    return clean_transcript(_extract_text(payload))


def transcribe_prompt_with_moss_audio(
    audio_path: str | Path,
    base_url: str,
    *,
    api: str = "generate",
    instruction: str = "請轉錄這段音訊。只輸出逐字稿，不要加入說明。",
    timeout_sec: float = 120.0,
    max_tokens: int = 1024,
    opencc_config: str = "s2twp",
) -> str:
    if api == "generate":
        text = transcribe_with_moss_audio_generate(
            audio_path,
            base_url,
            instruction=instruction,
            timeout_sec=timeout_sec,
            max_new_tokens=max_tokens,
        )
    elif api == "chat":
        text = transcribe_with_moss_audio_chat(
            audio_path,
            base_url,
            instruction=instruction,
            timeout_sec=timeout_sec,
            max_tokens=max_tokens,
        )
    else:
        raise ValueError(f"Unsupported MOSS-Audio API: {api}")
    return to_traditional_chinese(text, config=opencc_config).strip()


def describe_speaker_with_moss_audio(
    audio_path: str | Path,
    base_url: str,
    *,
    api: str = "generate",
    instruction: str = DEFAULT_SPEAKER_DESCRIPTION_INSTRUCTION,
    timeout_sec: float = 120.0,
    max_tokens: int = 1024,
    opencc_config: str = "s2twp",
) -> str:
    """Use MOSS-Audio to describe speaker identity/style from a reference clip."""

    if api == "generate":
        text = transcribe_with_moss_audio_generate(
            audio_path,
            base_url,
            instruction=instruction,
            timeout_sec=timeout_sec,
            max_new_tokens=max_tokens,
        )
    elif api == "chat":
        text = transcribe_with_moss_audio_chat(
            audio_path,
            base_url,
            instruction=instruction,
            timeout_sec=timeout_sec,
            max_tokens=max_tokens,
        )
    else:
        raise ValueError(f"Unsupported MOSS-Audio API: {api}")
    text = to_traditional_chinese(text, config=opencc_config).strip()
    return remove_recording_quality_phrases(text)
