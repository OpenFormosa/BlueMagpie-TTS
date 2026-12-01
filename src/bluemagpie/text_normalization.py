"""Text normalization helpers for BlueMagpie TTS."""

from __future__ import annotations

import re
import unicodedata
import math


_SPACE_RE = re.compile(r"\s+")
_PUNCT_NO_LEFT_SPACE_RE = re.compile(r"\s+([，。！？；：、,.!?;:])")
_CJK_PUNCT_RIGHT_SPACE_RE = re.compile(r"([，。！？；：、])\s+")

_FULLWIDTH_ALNUM_START = ord("！")
_FULLWIDTH_ALNUM_END = ord("～")
_BOPOMOFO_TONES = {"ˊ", "ˇ", "ˋ", "˙"}
_BOPOMOFO_ASR_POPO_RE = re.compile(
    r"(?i)(?<![a-z0-9])(?:po|bo)\s*(?:po|bo)\s*(?:mo|摸)(?![a-z0-9])"
)
_BOPOMOFO_READINGS = {
    "ㄅ": "波",
    "ㄆ": "坡",
    "ㄇ": "摸",
    "ㄈ": "佛",
    "ㄉ": "得",
    "ㄊ": "特",
    "ㄋ": "呢",
    "ㄌ": "了",
    "ㄍ": "哥",
    "ㄎ": "科",
    "ㄏ": "喝",
    "ㄐ": "基",
    "ㄑ": "欺",
    "ㄒ": "希",
    "ㄓ": "知",
    "ㄔ": "吃",
    "ㄕ": "師",
    "ㄖ": "日",
    "ㄗ": "資",
    "ㄘ": "雌",
    "ㄙ": "思",
    "ㄚ": "啊",
    "ㄛ": "喔",
    "ㄜ": "鵝",
    "ㄝ": "欸",
    "ㄞ": "哀",
    "ㄟ": "欸",
    "ㄠ": "凹",
    "ㄡ": "歐",
    "ㄢ": "安",
    "ㄣ": "恩",
    "ㄤ": "昂",
    "ㄥ": "鞥",
    "ㄦ": "兒",
    "ㄧ": "衣",
    "ㄨ": "烏",
    "ㄩ": "迂",
}


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0x3040 <= cp <= 0x30FF
        or 0xAC00 <= cp <= 0xD7AF
    )


def _is_ascii_alnum(ch: str) -> bool:
    return bool(ch) and ch.isascii() and ch.isalnum()


def _has_cjk(text: str) -> bool:
    return any(_is_cjk(ch) for ch in text)


def _is_bopomofo(ch: str) -> bool:
    cp = ord(ch)
    return 0x3100 <= cp <= 0x312F or 0x31A0 <= cp <= 0x31BF or ch in _BOPOMOFO_TONES


def _normalize_width(ch: str) -> str:
    cp = ord(ch)
    if _FULLWIDTH_ALNUM_START <= cp <= _FULLWIDTH_ALNUM_END:
        folded = unicodedata.normalize("NFKC", ch)
        if folded.isascii() and folded.isalnum():
            return folded
    return ch


def _map_context_punct(ch: str, prev_ch: str, next_ch: str, has_cjk: bool) -> str:
    if ch in {",", "，", "﹐", "､"}:
        if prev_ch.isdigit() and next_ch.isdigit():
            return ","
        return "，" if has_cjk else ","
    if ch in {".", "。", "｡", "．"}:
        if _is_ascii_alnum(prev_ch) and _is_ascii_alnum(next_ch):
            return "."
        return "。" if has_cjk else "."
    if ch in {"?", "？", "﹖"}:
        return "？" if has_cjk else "?"
    if ch in {"!", "！", "﹗"}:
        return "！" if has_cjk else "!"
    if ch in {";", "；"}:
        return "；" if has_cjk else ";"
    if ch in {":", "："}:
        if next_ch == "/" or prev_ch.isdigit() and next_ch.isdigit():
            return ":"
        return "：" if has_cjk else ":"
    return ch


def _collapse_repeated_punctuation(text: str) -> str:
    text = re.sub(r"[，]{2,}", "，", text)
    text = re.sub(r"[,]{2,}", ",", text)
    text = re.sub(r"[、]{2,}", "、", text)
    text = re.sub(r"[。]{2,}", "。", text)
    text = re.sub(r"(?<!\.)\.{2,}(?!\.)", ".", text)
    text = re.sub(r"[！]{2,}", "！", text)
    text = re.sub(r"[!]{2,}", "!", text)
    text = re.sub(r"[？]{2,}", "？", text)
    text = re.sub(r"[?]{2,}", "?", text)
    text = re.sub(r"[！？]{2,}", lambda m: "？" if "？" in m.group(0) else "！", text)
    text = re.sub(r"[!?]{2,}", lambda m: "?" if "?" in m.group(0) else "!", text)
    return text


def normalize_tts_text(text: str) -> str:
    """Normalize user/dataset text before TTS tokenization.

    Punctuation remains part of the text-token stream. This function only makes
    common punctuation variants canonical so training, inference and eval see a
    similar token distribution.
    """

    raw = unicodedata.normalize("NFC", str(text or ""))
    has_cjk = _has_cjk(raw)
    chars: list[str] = []
    i = 0
    while i < len(raw):
        ch = raw[i]
        if ch in {"\r", "\n", "\t", "\u3000"} or ch.isspace():
            chars.append(" ")
            i += 1
            continue
        if unicodedata.category(ch)[0] == "C":
            i += 1
            continue
        if raw.startswith("...", i):
            chars.append("。" if has_cjk else ".")
            i += 3
            while i < len(raw) and raw[i] == ".":
                i += 1
            continue
        if ch in {"…", "⋯"}:
            chars.append("。" if has_cjk else ".")
            i += 1
            while i < len(raw) and raw[i] in {"…", "⋯"}:
                i += 1
            continue
        if _is_bopomofo(ch):
            while i < len(raw) and _is_bopomofo(raw[i]):
                reading = _BOPOMOFO_READINGS.get(raw[i])
                if reading:
                    chars.append(reading)
                i += 1
            continue

        prev_ch = raw[i - 1] if i > 0 else ""
        next_ch = raw[i + 1] if i + 1 < len(raw) else ""
        ch = _normalize_width(ch)
        if ch in {",", "，", "﹐", "､", ".", "。", "｡", "．", "?", "？", "﹖", "!", "！", "﹗", ";", "；", ":", "："}:
            chars.append(_map_context_punct(ch, prev_ch, next_ch, has_cjk))
        elif ch in {"“", "”", "„", "＂"}:
            chars.append('"')
        elif ch in {"‘", "’", "＇"}:
            chars.append("'")
        elif ch in {"（"}:
            chars.append("(")
        elif ch in {"）"}:
            chars.append(")")
        elif ch in {"［"}:
            chars.append("[")
        elif ch in {"］"}:
            chars.append("]")
        else:
            chars.append(ch)
        i += 1

    normalized = "".join(chars)
    normalized = _SPACE_RE.sub(" ", normalized)
    normalized = _PUNCT_NO_LEFT_SPACE_RE.sub(r"\1", normalized)
    normalized = _CJK_PUNCT_RIGHT_SPACE_RE.sub(r"\1", normalized)
    normalized = _collapse_repeated_punctuation(normalized)
    return normalized.strip()


def normalize_tts_eval_text(text: str) -> str:
    """Normalize text for ASR-based intelligibility scoring.

    This intentionally stays narrower than ``normalize_tts_text``. It handles
    stable ASR renderings of Bopomofo examples without changing the text fed to
    the TTS model during training or inference.
    """

    normalized = normalize_tts_text(text)
    if "注音" in normalized or "符號" in normalized:
        normalized = _BOPOMOFO_ASR_POPO_RE.sub("波坡摸", normalized)
    return normalized


def count_speech_units(text: str) -> int:
    """Count language-agnostic duration units for pace supervision.

    CJK characters count individually. Contiguous ASCII words and numbers are
    compressed so their contribution better matches spoken duration than raw
    character count.
    """

    normalized = normalize_tts_text(text).lower()
    units = 0
    ascii_buf: list[str] = []

    def flush_ascii() -> None:
        nonlocal units
        if not ascii_buf:
            return
        token = "".join(ascii_buf)
        if token.isdigit():
            units += max(1, math.ceil(len(token) / 2))
        else:
            units += max(1, math.ceil(len(token) / 4))
        ascii_buf.clear()

    for char in normalized:
        if char.isascii() and char.isalnum():
            ascii_buf.append(char)
        elif _is_cjk(char):
            flush_ascii()
            units += 1
        else:
            flush_ascii()
    flush_ascii()
    return units
