"""Prompt bloat diagnostics and context-rot risk curve modeling."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass

from .tokenizer import count_tokens, extract_word_shingles_base

A_MID: float = 0.45
GAMMA: float = 1.5
W_D: float = 0.35
K_D: float = 3.0

BOILERPLATE_PHRASES: tuple[str, ...] = (
    "please note that",
    "as an ai",
    "i want you to",
    "your task is to",
    "make sure to",
    "do not forget to",
    "it is important that",
    "keep in mind that",
    "be sure to",
    "in order to",
    "please ensure",
    "thank you in advance",
    "step by step",
    "as follows",
    "below is",
    "here is",
    "if you have any questions",
    "you must always",
)


@dataclass(frozen=True)
class JsonSpan:
    start: int
    end: int
    raw: str
    minified: str


@dataclass(frozen=True)
class BloatReport:
    total_tokens: int
    redundancy_ratio: float
    boilerplate_ratio: float
    duplication_ratio: float
    json_whitespace_waste_tokens: int
    bloat_score: float

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


@dataclass(frozen=True)
class RotCurvePoint:
    position_u: float
    recall: float


@dataclass(frozen=True)
class ContextRotReport:
    tokens_used: int
    effective_window: int
    window_fill: float
    distractor_ratio: float
    mean_recall: float
    min_recall_mid: float
    rot_risk: float
    curve: tuple[RotCurvePoint, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "tokens_used": self.tokens_used,
            "effective_window": self.effective_window,
            "window_fill": self.window_fill,
            "distractor_ratio": self.distractor_ratio,
            "mean_recall": self.mean_recall,
            "min_recall_mid": self.min_recall_mid,
            "rot_risk": self.rot_risk,
            "curve": [{"position_u": p.position_u, "recall": p.recall} for p in self.curve],
        }


def find_json_spans(text: str) -> list[JsonSpan]:
    """Locate top-level balanced JSON object/array blocks in arbitrary prompt text."""
    spans: list[JsonSpan] = []
    n = len(text)
    i = 0

    while i < n:
        ch = text[i]
        if ch not in ("{", "["):
            i += 1
            continue

        in_string = False
        escaped = False
        depth = 0
        j = i
        found_end = -1

        while j < n:
            c = text[j]
            if in_string:
                if escaped:
                    escaped = False
                elif c == "\\":
                    escaped = True
                elif c == '"':
                    in_string = False
            else:
                if c == '"':
                    in_string = True
                elif c in ("{", "["):
                    depth += 1
                elif c in ("}", "]"):
                    depth -= 1
                    if depth == 0:
                        found_end = j + 1
                        break
            j += 1

        if found_end != -1:
            candidate = text[i:found_end]
            try:
                parsed = json.loads(candidate)
            except (ValueError, TypeError):
                i += 1
                continue
            if isinstance(parsed, (dict, list)):
                minified = json.dumps(parsed, separators=(",", ":"), ensure_ascii=False)
                spans.append(JsonSpan(start=i, end=found_end, raw=candidate, minified=minified))
                i = found_end
                continue

        i += 1

    return spans


def _normalize_line_for_dup(line: str) -> str:
    return re.sub(r"\s+", " ", line.strip().lower())


def compute_redundancy_ratio(text: str) -> float:
    """3-gram shingle uniqueness deficit in [0, 1]."""
    words = extract_word_shingles_base(text)
    if len(words) < 3:
        return 0.0
    total_grams = len(words) - 2
    unique_grams = len({(words[idx], words[idx + 1], words[idx + 2]) for idx in range(total_grams)})
    ratio = 1.0 - (unique_grams / total_grams)
    return min(1.0, max(0.0, ratio))


def compute_boilerplate_ratio(text: str, total_tokens: int | None = None) -> float:
    """Fraction of tokens consumed by known meta-filler phrases."""
    tokens_total = total_tokens if total_tokens is not None else count_tokens(text)
    if tokens_total <= 0:
        return 0.0

    lower = text.lower()
    matched_tokens = 0
    occupied: list[tuple[int, int]] = []

    for phrase in BOILERPLATE_PHRASES:
        start = 0
        while True:
            idx = lower.find(phrase, start)
            if idx == -1:
                break
            end = idx + len(phrase)
            overlaps = any(not (end <= s or idx >= e) for s, e in occupied)
            if not overlaps:
                occupied.append((idx, end))
                matched_tokens += count_tokens(text[idx:end])
            start = end

    return min(1.0, max(0.0, matched_tokens / tokens_total))


def compute_duplication_ratio(text: str) -> float:
    """Fraction of duplicate non-empty lines (or sentences for single-line prompts)."""
    lines = [_normalize_line_for_dup(line) for line in text.splitlines() if line.strip()]
    if len(lines) >= 2:
        unique_lines = len(set(lines))
        return min(1.0, max(0.0, (len(lines) - unique_lines) / len(lines)))

    if len(lines) == 1:
        sentences = [
            _normalize_line_for_dup(s)
            for s in re.split(r"[.!?]+", lines[0])
            if s.strip()
        ]
        if len(sentences) >= 2:
            unique_sent = len(set(sentences))
            return min(1.0, max(0.0, (len(sentences) - unique_sent) / len(sentences)))

    return 0.0


def compute_json_whitespace_waste(text: str) -> int:
    """Extra tokens spent on pretty-printed JSON whitespace across valid JSON blocks."""
    waste = 0
    for span in find_json_spans(text):
        diff = count_tokens(span.raw) - count_tokens(span.minified)
        if diff > 0:
            waste += diff
    return waste


def analyze_prompt_bloat(text: str) -> BloatReport:
    """Compute full prompt bloat diagnostics and composite bloat score in [0, 100]."""
    total_tokens = count_tokens(text)
    redundancy = compute_redundancy_ratio(text)
    boilerplate = compute_boilerplate_ratio(text, total_tokens=total_tokens)
    duplication = compute_duplication_ratio(text)
    json_waste = compute_json_whitespace_waste(text)

    json_waste_ratio = min(1.0, json_waste / max(1, total_tokens))
    bloat_score = 100.0 * (
        0.35 * redundancy
        + 0.30 * duplication
        + 0.20 * boilerplate
        + 0.15 * json_waste_ratio
    )
    bloat_score = min(100.0, max(0.0, bloat_score))

    return BloatReport(
        total_tokens=total_tokens,
        redundancy_ratio=redundancy,
        boilerplate_ratio=boilerplate,
        duplication_ratio=duplication,
        json_whitespace_waste_tokens=json_waste,
        bloat_score=bloat_score,
    )


def recall_at_position(
    position_u: float,
    window_fill: float,
    a_mid: float = A_MID,
    gamma: float = GAMMA,
) -> float:
    """Lost-in-the-middle recall curve R(u) = 1 - A_mid * 4*u*(1-u) * f^gamma."""
    u = min(1.0, max(0.0, float(position_u)))
    f = min(1.0, max(0.0, float(window_fill)))
    val = 1.0 - a_mid * 4.0 * u * (1.0 - u) * (f ** gamma)
    return min(1.0, max(0.0, val))


def evaluate_context_rot(
    tokens_used: int,
    effective_window: int,
    distractor_ratio: float = 0.0,
    *,
    a_mid: float = A_MID,
    gamma: float = GAMMA,
    w_d: float = W_D,
    k_d: float = K_D,
    curve_steps: int = 21,
) -> ContextRotReport:
    """Evaluate position-dependent recall and composite context-rot risk in [0, 1]."""
    if effective_window <= 0:
        raise ValueError("effective_window must be positive")
    if tokens_used < 0:
        raise ValueError("tokens_used must be non-negative")
    if curve_steps < 2:
        raise ValueError("curve_steps must be at least 2")

    f = min(1.0, max(0.0, tokens_used / effective_window))
    rho = min(1.0, max(0.0, float(distractor_ratio)))

    # Exact integral over u in [0, 1]: int_0^1 4*u*(1-u) du = 2/3
    mean_recall = min(1.0, max(0.0, 1.0 - (2.0 / 3.0) * a_mid * (f ** gamma)))
    min_recall_mid = recall_at_position(0.5, f, a_mid=a_mid, gamma=gamma)

    rot_raw = (1.0 - mean_recall) + w_d * (1.0 - math.exp(-k_d * rho))
    rot_risk = min(1.0, max(0.0, rot_raw))

    curve = tuple(
        RotCurvePoint(
            position_u=idx / (curve_steps - 1),
            recall=recall_at_position(idx / (curve_steps - 1), f, a_mid=a_mid, gamma=gamma),
        )
        for idx in range(curve_steps)
    )

    return ContextRotReport(
        tokens_used=tokens_used,
        effective_window=effective_window,
        window_fill=f,
        distractor_ratio=rho,
        mean_recall=mean_recall,
        min_recall_mid=min_recall_mid,
        rot_risk=rot_risk,
        curve=curve,
    )
