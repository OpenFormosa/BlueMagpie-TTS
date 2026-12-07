"""Split long text into sentence-sized chunks for TTS (issue #10).

One forward pass over a long paragraph can skip words near the end. Synthesizing
sentence-sized chunks one by one and joining them with short pauses avoids it.
``BlueMagpieModel.generate`` uses these helpers when ``max_chars`` is set, and
``scripts/generate_tts.py`` uses them for ``--chunk-chars``.
"""

from __future__ import annotations

SENTENCE_BREAKS = "。！？!?；;"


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
    """Split at sentence ends, then pack sentences into chunks of at most ``max_chars``.

    A sentence longer than ``max_chars`` is cut at the last comma-like break that
    fits (or hard-cut when there is none). ``max_chars <= 0`` disables packing.
    """

    extra_break_chars = extra_break_chars or ""
    if (max_chars <= 0 or len(text) <= max_chars) and not extra_break_chars:
        return [text]

    sentence_breaks = "".join(dict.fromkeys(f"{SENTENCE_BREAKS}{extra_break_chars}"))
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
    """Pause after a chunk, chosen from the punctuation that ends it."""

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
