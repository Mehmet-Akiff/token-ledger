"""Lossless prompt and schema compression passes with token monotonicity guarantees."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import asdict, dataclass
from typing import Any

from .analyzer import find_json_spans
from .tokenizer import count_tokens

_STRUCTURAL_LINES = frozenset({"{", "}", "[", "]", "},", "],", "---", "===", "```"})


@dataclass(frozen=True)
class CompressionPassResult:
    name: str
    before_tokens: int
    after_tokens: int
    saved_tokens: int
    applied: bool


@dataclass(frozen=True)
class CompressionReport:
    original_text: str
    compressed_text: str
    original_tokens: int
    compressed_tokens: int
    saved_tokens: int
    compression_ratio: float
    passes: tuple[CompressionPassResult, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "original_tokens": self.original_tokens,
            "compressed_tokens": self.compressed_tokens,
            "saved_tokens": self.saved_tokens,
            "compression_ratio": self.compression_ratio,
            "passes": [asdict(p) for p in self.passes],
            "compressed_text": self.compressed_text,
        }


def _split_fenced_segments(text: str) -> list[tuple[bool, str]]:
    """Split text into [(is_fenced, segment_text), ...] preserving fenced code blocks."""
    lines = text.splitlines(keepends=True)
    segments: list[tuple[bool, str]] = []
    buf: list[str] = []
    in_fence = False

    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("```"):
            if not in_fence:
                if buf:
                    segments.append((False, "".join(buf)))
                    buf.clear()
                in_fence = True
                buf.append(line)
            else:
                buf.append(line)
                segments.append((True, "".join(buf)))
                buf.clear()
                in_fence = False
        else:
            buf.append(line)

    if buf:
        segments.append((in_fence, "".join(buf)))

    return segments


def normalize_whitespace(text: str) -> str:
    """Collapse redundant whitespace and blank lines outside fenced code blocks."""
    if not text:
        return text

    out_parts: list[str] = []
    for is_fenced, seg in _split_fenced_segments(text):
        if is_fenced:
            out_parts.append(seg)
            continue

        normalized = seg.replace("\r\n", "\n").replace("\r", "\n")
        cleaned_lines: list[str] = []
        for line in normalized.split("\n"):
            trimmed_end = line.rstrip(" \t")
            # Collapse 2+ horizontal spaces between non-whitespace characters, preserving leading indent.
            leading_len = len(trimmed_end) - len(trimmed_end.lstrip(" \t"))
            leading = trimmed_end[:leading_len]
            body = re.sub(r"[ \t]{2,}", " ", trimmed_end[leading_len:])
            cleaned_lines.append(leading + body)

        joined = "\n".join(cleaned_lines)
        joined = re.sub(r"\n{3,}", "\n\n", joined)
        out_parts.append(joined)

    candidate = "".join(out_parts).strip("\n") if text.strip() else "".join(out_parts)
    if text.endswith("\n") and candidate and not candidate.endswith("\n"):
        candidate += "\n"
    return candidate if count_tokens(candidate) <= count_tokens(text) else text


def minify_json_blocks(text: str) -> str:
    """Minify valid JSON blocks when doing so does not increase token count."""
    spans = find_json_spans(text)
    if not spans:
        return text

    parts: list[str] = []
    cursor = 0
    for span in spans:
        parts.append(text[cursor : span.start])
        if count_tokens(span.minified) <= count_tokens(span.raw):
            parts.append(span.minified)
        else:
            parts.append(span.raw)
        cursor = span.end
    parts.append(text[cursor:])
    candidate = "".join(parts)
    return candidate if count_tokens(candidate) <= count_tokens(text) else text


def deduplicate_instructions(text: str) -> str:
    """Remove repeated identical non-empty instruction lines outside fenced code blocks."""
    if not text:
        return text

    seen: set[str] = set()
    out_parts: list[str] = []

    for is_fenced, seg in _split_fenced_segments(text):
        if is_fenced:
            out_parts.append(seg)
            continue

        lines = seg.splitlines(keepends=True)
        kept: list[str] = []
        for line in lines:
            raw_no_nl = line.rstrip("\r\n")
            norm = re.sub(r"\s+", " ", raw_no_nl.strip().lower())
            if not norm or norm in _STRUCTURAL_LINES:
                kept.append(line)
                continue
            if norm in seen:
                continue
            seen.add(norm)
            kept.append(line)
        out_parts.append("".join(kept))

    candidate = "".join(out_parts)
    return candidate if count_tokens(candidate) <= count_tokens(text) else text


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def fold_json_schema_object(schema_obj: dict[str, Any]) -> dict[str, Any]:
    """Hoist repeated dict sub-schemas into root ``$defs`` when net token gain > 0."""
    if not isinstance(schema_obj, dict):
        return schema_obj

    working = copy.deepcopy(schema_obj)
    base_str = _compact_json(working)
    base_tokens = count_tokens(base_str)

    # Collect candidate non-root dict subtrees in deterministic pre-order.
    counts: dict[str, int] = {}
    samples: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    def visit(node: Any, is_root: bool = False, in_defs: bool = False) -> None:
        if isinstance(node, dict):
            if not is_root and not in_defs and "$ref" not in node and len(node) >= 2:
                key = _canonical_json(node)
                if len(key) >= 32:
                    if key not in counts:
                        counts[key] = 0
                        samples[key] = node
                        order.append(key)
                    counts[key] += 1
                    # Still visit children in case a larger container isn't repeated but inner ones are.
            for k, v in node.items():
                visit(v, is_root=False, in_defs=in_defs or (is_root and k in ("$defs", "definitions")))
        elif isinstance(node, list):
            for item in node:
                visit(item, is_root=False, in_defs=in_defs)

    visit(working, is_root=True, in_defs=False)

    repeated_keys = [k for k in order if counts[k] >= 2]
    if not repeated_keys:
        return working

    existing_defs: dict[str, Any] = working.get("$defs", {}) if isinstance(working.get("$defs"), dict) else {}
    def_idx = 1

    def next_def_name() -> str:
        nonlocal def_idx
        while f"SchemaDef{def_idx}" in existing_defs:
            def_idx += 1
        name = f"SchemaDef{def_idx}"
        def_idx += 1
        return name

    for target_key in repeated_keys:
        # Re-count current occurrences outside $defs (a parent might already have been folded).
        current_matches = 0

        def count_curr(node: Any, is_root: bool = False, in_defs: bool = False) -> None:
            nonlocal current_matches
            if isinstance(node, dict):
                if not is_root and not in_defs and "$ref" not in node and _canonical_json(node) == target_key:
                    current_matches += 1
                    return
                for k, v in node.items():
                    count_curr(v, is_root=False, in_defs=in_defs or (is_root and k in ("$defs", "definitions")))
            elif isinstance(node, list):
                for item in node:
                    count_curr(item, is_root=False, in_defs=in_defs)

        count_curr(working, is_root=True, in_defs=False)
        if current_matches < 2:
            continue

        trial = copy.deepcopy(working)
        def_name = next_def_name()
        ref_obj = {"$ref": f"#/$defs/{def_name}"}

        def replace_node(node: Any, is_root: bool = False, in_defs: bool = False) -> Any:
            if isinstance(node, dict):
                if not is_root and not in_defs and "$ref" not in node and _canonical_json(node) == target_key:
                    return dict(ref_obj)
                return {
                    k: replace_node(v, is_root=False, in_defs=in_defs or (is_root and k in ("$defs", "definitions")))
                    for k, v in node.items()
                }
            if isinstance(node, list):
                return [replace_node(item, is_root=False, in_defs=in_defs) for item in node]
            return node

        trial = replace_node(trial, is_root=True, in_defs=False)
        defs_dict = dict(trial.get("$defs", {})) if isinstance(trial.get("$defs"), dict) else {}
        defs_dict[def_name] = copy.deepcopy(samples[target_key])
        trial["$defs"] = defs_dict

        prev_tokens = count_tokens(_compact_json(working))
        trial_tokens = count_tokens(_compact_json(trial))
        if trial_tokens < prev_tokens:
            working = trial
            existing_defs = defs_dict

    if count_tokens(_compact_json(working)) >= base_tokens:
        return schema_obj
    return working


def fold_repeated_schemas(text: str) -> str:
    """Fold repeated sub-objects in JSON schema blocks into ``$defs``/``$ref`` when net token gain > 0."""
    spans = find_json_spans(text)
    if not spans:
        return text

    parts: list[str] = []
    cursor = 0
    for span in spans:
        parts.append(text[cursor : span.start])
        try:
            parsed = json.loads(span.raw)
        except (ValueError, TypeError):
            parts.append(span.raw)
            cursor = span.end
            continue

        if isinstance(parsed, dict):
            folded = fold_json_schema_object(parsed)
            folded_str = _compact_json(folded)
            if count_tokens(folded_str) < count_tokens(span.raw):
                parts.append(folded_str)
            else:
                parts.append(span.raw)
        else:
            parts.append(span.raw)
        cursor = span.end
    parts.append(text[cursor:])
    candidate = "".join(parts)
    return candidate if count_tokens(candidate) <= count_tokens(text) else text


def compress_prompt(text: str) -> CompressionReport:
    """Run all lossless compression passes sequentially with strict token monotonicity."""
    original_tokens = count_tokens(text)
    current = text
    passes: list[CompressionPassResult] = []

    pipeline = (
        ("normalize_whitespace", normalize_whitespace),
        ("minify_json_blocks", minify_json_blocks),
        ("deduplicate_instructions", deduplicate_instructions),
        ("fold_repeated_schemas", fold_repeated_schemas),
    )

    for name, fn in pipeline:
        before = count_tokens(current)
        next_text = fn(current)
        after = count_tokens(next_text)
        if after <= before:
            applied = next_text != current
            current = next_text
        else:
            after = before
            applied = False
        passes.append(
            CompressionPassResult(
                name=name,
                before_tokens=before,
                after_tokens=after,
                saved_tokens=before - after,
                applied=applied,
            )
        )

    compressed_tokens = count_tokens(current)
    saved_tokens = original_tokens - compressed_tokens
    ratio = (saved_tokens / original_tokens) if original_tokens > 0 else 0.0

    return CompressionReport(
        original_text=text,
        compressed_text=current,
        original_tokens=original_tokens,
        compressed_tokens=compressed_tokens,
        saved_tokens=saved_tokens,
        compression_ratio=ratio,
        passes=tuple(passes),
    )
