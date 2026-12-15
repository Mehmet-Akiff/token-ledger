"""Deterministic offline heuristic/BPE-style tokenizer shared with the TypeScript SDK."""

from __future__ import annotations

import math


def _is_ascii_upper(ch: str) -> bool:
    code = ord(ch)
    return 65 <= code <= 90


def _is_ascii_lower(ch: str) -> bool:
    code = ord(ch)
    return 97 <= code <= 122


def _is_ascii_alpha(ch: str) -> bool:
    return _is_ascii_upper(ch) or _is_ascii_lower(ch)


def _is_ascii_digit(ch: str) -> bool:
    code = ord(ch)
    return 48 <= code <= 57


def _is_space_or_tab(ch: str) -> bool:
    return ch == " " or ch == "\t"


def _is_whitespace(ch: str) -> bool:
    return ch in (" ", "\t", "\n", "\r", "\v", "\f")


def split_camel_case(word: str) -> list[str]:
    """Split an ASCII alphabetic identifier into camelCase / acronym segments."""
    if not word:
        return []
    segments: list[str] = []
    start = 0
    n = len(word)
    for i in range(1, n):
        prev = word[i - 1]
        curr = word[i]
        nxt = word[i + 1] if i + 1 < n else ""
        if _is_ascii_lower(prev) and _is_ascii_upper(curr):
            segments.append(word[start:i])
            start = i
        elif (
            _is_ascii_upper(prev)
            and _is_ascii_upper(curr)
            and nxt
            and _is_ascii_lower(nxt)
        ):
            segments.append(word[start:i])
            start = i
    segments.append(word[start:])
    return segments


_REPEATABLE_SYMBOLS = frozenset(("-", "=", "*", "#", "~", ".", "_"))


def tokenize(text: str) -> list[str]:
    """Deterministically split text into subword/symbol tokens without network calls."""
    if not text:
        return []

    tokens: list[str] = []
    n = len(text)
    i = 0

    while i < n:
        ch = text[i]

        if ch == "\r":
            if i + 1 < n and text[i + 1] == "\n":
                i += 2
            else:
                i += 1
            tokens.append("\n")
            continue

        if ch == "\n":
            i += 1
            tokens.append("\n")
            continue

        if _is_space_or_tab(ch):
            j = i
            while j < n and _is_space_or_tab(text[j]):
                j += 1
            run = text[i:j]
            run_len = j - i
            if run_len == 1 and ch == " " and j < n and not _is_whitespace(text[j]):
                # Single inter-word space merges with the following token (BPE style).
                i = j
                continue
            chunk_count = math.ceil(run_len / 4)
            for k in range(chunk_count):
                tokens.append(run[k * 4 : (k + 1) * 4])
            i = j
            continue

        if _is_whitespace(ch):
            i += 1
            tokens.append(ch)
            continue

        if _is_ascii_alpha(ch):
            j = i
            while j < n and _is_ascii_alpha(text[j]):
                j += 1
            word = text[i:j]
            for seg in split_camel_case(word):
                seg_len = len(seg)
                chunks = max(1, math.ceil(seg_len / 4))
                for k in range(chunks):
                    tokens.append(seg[k * 4 : (k + 1) * 4])
            i = j
            continue

        if _is_ascii_digit(ch):
            j = i
            while j < n and _is_ascii_digit(text[j]):
                j += 1
            run = text[i:j]
            chunks = max(1, math.ceil(len(run) / 3))
            for k in range(chunks):
                tokens.append(run[k * 3 : (k + 1) * 3])
            i = j
            continue

        if ord(ch) > 127:
            j = i
            while j < n and ord(text[j]) > 127 and not _is_whitespace(text[j]):
                j += 1
            run = text[i:j]
            chunks = max(1, math.ceil(len(run) / 2))
            for k in range(chunks):
                tokens.append(run[k * 2 : (k + 1) * 2])
            i = j
            continue

        # ASCII punctuation / underscore / JSON symbols
        if ch in _REPEATABLE_SYMBOLS:
            j = i
            while j < n and text[j] == ch:
                j += 1
            run_len = j - i
            if run_len >= 2:
                run = text[i:j]
                chunks = math.ceil(run_len / 3)
                for k in range(chunks):
                    tokens.append(run[k * 3 : (k + 1) * 3])
                i = j
                continue

        tokens.append(ch)
        i += 1

    return tokens


def count_tokens(text: str) -> int:
    """Return deterministic offline token count for ``text``."""
    return len(tokenize(text))


def extract_word_shingles_base(text: str) -> list[str]:
    """Extract lowercased ASCII/Unicode alphanumeric words for n-gram redundancy analysis."""
    words: list[str] = []
    buf: list[str] = []
    for ch in text:
        code = ord(ch)
        is_word_char = (
            _is_ascii_alpha(ch)
            or _is_ascii_digit(ch)
            or (code > 127 and not _is_whitespace(ch))
        )
        if is_word_char:
            buf.append(ch.lower())
        else:
            if buf:
                words.append("".join(buf))
                buf.clear()
    if buf:
        words.append("".join(buf))
    return words
