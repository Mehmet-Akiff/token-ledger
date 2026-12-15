from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from token_ledger import (
    A_MID,
    DEFAULT_MODEL_CATALOG,
    GAMMA,
    K_D,
    W_D,
    analyze_prompt_bloat,
    compress_prompt,
    compute_cache_economics,
    count_tokens,
    deduplicate_instructions,
    evaluate_context_rot,
    fold_json_schema_object,
    minify_json_blocks,
    model_vram_gib,
    normalize_whitespace,
    recall_at_position,
    solve_pareto_frontier,
    tokenize,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
VECTORS_PATH = REPO_ROOT / "vectors" / "parity_vectors.json"


def test_tokenizer_determinism_and_splits() -> None:
    text = "HTTPServerConfig get_user_id_12345"
    toks = tokenize(text)
    assert toks == tokenize(text)
    assert "HTTP" in toks
    assert "Serv" in toks
    assert "er" in toks
    assert count_tokens("") == 0
    assert tokenize("") == []


def test_bloat_metrics_bounds_and_detection() -> None:
    bloated = (
        "Please note that your task is to extract JSON.\n"
        "Make sure to follow the schema.\n"
        "Make sure to follow the schema.\n"
        '{\n  "a": 1,\n  "b": 2\n}'
    )
    rep = analyze_prompt_bloat(bloated)
    assert rep.total_tokens > 0
    assert 0.0 <= rep.redundancy_ratio <= 1.0
    assert 0.0 < rep.boilerplate_ratio <= 1.0
    assert rep.duplication_ratio > 0.0
    assert rep.json_whitespace_waste_tokens > 0
    assert 0.0 < rep.bloat_score <= 100.0

    lean = 'Return {"ok":true}.'
    lean_rep = analyze_prompt_bloat(lean)
    assert lean_rep.bloat_score < rep.bloat_score
    assert lean_rep.json_whitespace_waste_tokens == 0


def test_context_rot_curve_exact_formula() -> None:
    tokens_used = 16384
    window = 32768
    rho = 0.25
    rep = evaluate_context_rot(tokens_used, window, distractor_ratio=rho)

    f = 0.5
    assert math.isclose(rep.window_fill, f, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(recall_at_position(0.0, f), 1.0, abs_tol=1e-12)
    assert math.isclose(recall_at_position(1.0, f), 1.0, abs_tol=1e-12)
    expected_mid = 1.0 - A_MID * (f ** GAMMA)
    assert math.isclose(rep.min_recall_mid, expected_mid, abs_tol=1e-12)

    expected_mean = 1.0 - (2.0 / 3.0) * A_MID * (f ** GAMMA)
    expected_rot = (1.0 - expected_mean) + W_D * (1.0 - math.exp(-K_D * rho))
    assert math.isclose(rep.mean_recall, expected_mean, abs_tol=1e-12)
    assert math.isclose(rep.rot_risk, expected_rot, abs_tol=1e-12)


def test_cache_economics_break_even() -> None:
    rep = compute_cache_economics(
        prefix_tokens=8000,
        suffix_tokens=500,
        output_tokens=400,
        price_input_per_1m=3.0,
        price_output_per_1m=15.0,
        write_multiplier=1.25,
        read_multiplier=0.10,
        hit_rate=1.0,
        calls_horizon=50,
    )
    # 1 + ceil((1.25 - 1.0) / (1.0 - 0.10)) = 1 + ceil(0.25 / 0.90) = 2
    assert rep.break_even_calls == 2
    assert rep.c_write > rep.c_base > rep.c_hit
    assert rep.net_savings_usd > 0.0

    # When hit_rate is too low, misses exceed savings -> None
    bad = compute_cache_economics(
        prefix_tokens=5000,
        suffix_tokens=200,
        output_tokens=200,
        price_input_per_1m=3.0,
        price_output_per_1m=15.0,
        write_multiplier=1.50,
        read_multiplier=0.20,
        hit_rate=0.25,
    )
    assert bad.break_even_calls is None
    assert bad.net_savings_usd < 0.0


def test_lossless_compression_passes_and_invariants() -> None:
    # 1. Code fences preserved under whitespace & deduplication
    prompt_with_code = (
        "Rule A:   check types.\n"
        "Rule A:   check types.\n\n\n\n"
        "```python\nx = 1   +   2\nx = 1   +   2\n```\n"
    )
    normed = normalize_whitespace(prompt_with_code)
    assert "x = 1   +   2" in normed
    assert "\n\n\n" not in normed

    deduped = deduplicate_instructions(normed)
    assert deduped.count("Rule A:") == 1
    assert deduped.count("x = 1   +   2") == 2

    # 2. JSON minification preserves semantic equality
    json_prompt = 'Payload:\n{\n  "alpha": 1,\n  "beta": [true, false, null]\n}\n'
    minified = minify_json_blocks(json_prompt)
    assert '{"alpha":1,"beta":[true,false,null]}' in minified
    assert count_tokens(minified) <= count_tokens(json_prompt)

    # 3. Repeated schema folding emits $defs/$ref when net gain > 0
    schema = {
        "type": "object",
        "properties": {
            "billing": {
                "type": "object",
                "description": "Postal street address for billing",
                "properties": {
                    "street": {"type": "string"},
                    "city": {"type": "string"},
                    "postal": {"type": "string"},
                },
                "required": ["street", "city", "postal"],
            },
            "shipping": {
                "type": "object",
                "description": "Postal street address for billing",
                "properties": {
                    "street": {"type": "string"},
                    "city": {"type": "string"},
                    "postal": {"type": "string"},
                },
                "required": ["street", "city", "postal"],
            },
        },
    }
    folded = fold_json_schema_object(schema)
    assert "$defs" in folded
    assert "$ref" in folded["properties"]["billing"]
    assert "$ref" in folded["properties"]["shipping"]

    # 4. Full pipeline monotonicity
    vectors = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))
    for case in vectors["compression_cases"]:
        comp = compress_prompt(case["text"])
        assert comp.compressed_tokens <= comp.original_tokens
        assert comp.saved_tokens >= 0
        assert comp.compressed_tokens < comp.original_tokens


def test_pareto_frontier_vram_filtering() -> None:
    vram_7b = model_vram_gib(7.62, 4.85, 8192, num_layers=28, num_kv_heads=4, head_dim=128)
    vram_14b = model_vram_gib(14.77, 4.85, 8192, num_layers=48, num_kv_heads=8, head_dim=128)
    assert vram_7b < 8.0
    assert vram_14b > 8.0

    report = solve_pareto_frontier(
        DEFAULT_MODEL_CATALOG,
        host_vram_gib=8.0,
        ctx_len=8192,
        calls_per_month=25_000,
    )
    infeasible_names = {m.name for m in report.infeasible_models}
    feasible_names = {m.name for m in report.feasible_models}
    assert "qwen2.5:14b-q4_k_m" in infeasible_names
    assert "qwen2.5:32b-q4_k_m" in infeasible_names
    assert "qwen2.5-coder:7b-q4_k_m" in feasible_names
    assert len(report.pareto_frontier) >= 2
    assert all(m.is_pareto_optimal for m in report.pareto_frontier)


def test_cli_smoke_commands() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "token_ledger.cli",
            "cache",
            "--prefix-tokens",
            "8000",
            "--price-in",
            "3.0",
            "--price-out",
            "15.0",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["break_even_calls"] == 2


def test_expected_parity_snapshot_in_sync() -> None:
    vectors = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))
    expected = json.loads((REPO_ROOT / "vectors" / "expected_parity.json").read_text(encoding="utf-8"))
    for tc in vectors["tokenizer_cases"]:
        assert tokenize(tc["text"]) == expected["tokenizer_cases"][tc["id"]]["tokens"]
    for rc in vectors["rot_cases"]:
        rep = evaluate_context_rot(rc["tokens_used"], rc["effective_window"], rc["distractor_ratio"])
        assert math.isclose(rep.rot_risk, expected["rot_cases"][rc["id"]]["rot_risk"], abs_tol=1e-12)
    for cc in vectors["cache_cases"]:
        rep = compute_cache_economics(
            cc["prefix_tokens"],
            cc["suffix_tokens"],
            cc["output_tokens"],
            cc["price_input_per_1m"],
            cc["price_output_per_1m"],
            write_multiplier=cc["write_multiplier"],
            read_multiplier=cc["read_multiplier"],
            hit_rate=cc["hit_rate"],
            calls_horizon=cc["calls_horizon"],
        )
        assert rep.break_even_calls == expected["cache_cases"][cc["id"]]["break_even_calls"]

