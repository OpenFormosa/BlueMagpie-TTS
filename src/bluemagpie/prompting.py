"""Text formatting helpers for speaker-description prompt conditioning."""

from __future__ import annotations


def format_speaker_prompt_text(target_text: str, speaker_prompt: str) -> str:
    """Serialize speaker description plus target transcript for prompt-only TTS."""

    prompt = (speaker_prompt or "").strip()
    text = str(target_text or "")
    if not prompt:
        return text
    return f"聲音描述：{prompt}\n逐字稿：{text}"
