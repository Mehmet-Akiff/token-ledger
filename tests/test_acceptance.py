"""Black-box acceptance tests for token-ledger Python SDK & CLI."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path

from token_ledger import (
    DEFAULT_MODEL_CATALOG,
    analyze_prompt_bloat,
    compress_prompt,
    compute_cache_economics,
    count_tokens,
    evaluate_context_rot,
    minify_json_blocks,
    model_vram_gib,
    recall_at_position,
    solve_pareto_frontier,
    tokenize,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
VECTORS = json.loads((REPO_ROOT / "vectors" / "parity_vectors.json").read_text(encoding="utf-8"))
EXPECTED = json.loads((REPO_ROOT / "vectors" / "expected_parity.json").read_text(encoding="utf-8"))


def test_full_parity_vectors_bloat_compression_and_pareto() -> None:
    for bc in VECTORS["bloat_cases"]:
        exp = EXPECTED["bloat_cases"][bc["id"]]
        rep = analyze_prompt_bloat(bc["text"])
        assert rep.total_tokens == exp["total_tokens"]
        assert rep.json_whitespace_waste_tokens == exp["json_whitespace_waste_tokens"]
        assert math.isclose(rep.redundancy_ratio, exp["redundancy_ratio"], abs_tol=1e-6)
        assert math.isclose(rep.boilerplate_ratio, exp["boilerplate_ratio"], abs_tol=1e-6)
        assert math.isclose(rep.duplication_ratio, exp["duplication_ratio"], abs_tol=1e-6)
        assert math.isclose(rep.bloat_score, exp["bloat_score"], abs_tol=1e-6)

    for cc in VECTORS["compression_cases"]:
        exp = EXPECTED["compression_cases"][cc["id"]]
        comp = compress_prompt(cc["text"])
        assert comp.compressed_tokens <= comp.original_tokens
        assert comp.original_tokens == exp["original_tokens"]
        assert comp.compressed_tokens == exp["compressed_tokens"]
        assert comp.compressed_text == exp["compressed_text"]

    for pc in VECTORS["pareto_cases"]:
        exp = EXPECTED["pareto_cases"][pc["id"]]
        rep = solve_pareto_frontier(
            DEFAULT_MODEL_CATALOG,
            host_vram_gib=pc["host_vram_gib"],
            ctx_len=pc["ctx_len"],
            calls_per_month=pc["calls_per_month"],
            avg_input_tokens=pc["avg_input_tokens"],
            avg_output_tokens=pc["avg_output_tokens"],
            min_quality=pc["min_quality"],
        )
        assert [m.name for m in rep.pareto_frontier] == [m["name"] for m in exp["pareto_frontier"]]
        assert [m.name for m in rep.infeasible_models] == [m["name"] for m in exp["infeasible_models"]]
        for got, want in zip(rep.feasible_models, exp["feasible_models"], strict=True):
            assert got.name == want["name"]
            assert got.is_pareto_optimal == want["is_pareto_optimal"]
            assert math.isclose(got.required_vram_gib, want["required_vram_gib"], abs_tol=1e-6)
            assert math.isclose(got.monthly_cost_usd, want["monthly_cost_usd"], abs_tol=1e-6)


def test_context_rot_bounds_and_u_shaped_symmetry() -> None:
    for tokens_used, window, rho in [
        (0, 32768, 0.0),
        (16384, 32768, 0.0),
        (65536, 32768, 1.0),
        (32768, 32768, 0.5),
    ]:
        rep = evaluate_context_rot(tokens_used, window, distractor_ratio=rho)
        assert 0.0 <= rep.window_fill <= 1.0
        assert 0.0 <= rep.mean_recall <= 1.0
        assert 0.0 <= rep.min_recall_mid <= 1.0
        assert 0.0 <= rep.rot_risk <= 1.0

    for u in (0.05, 0.15, 0.30, 0.45):
        r_left = recall_at_position(u, 0.8)
        r_right = recall_at_position(1.0 - u, 0.8)
        assert math.isclose(r_left, r_right, abs_tol=1e-12)
        assert recall_at_position(0.5, 0.8) <= r_left


def test_cache_break_even_n_star_crossover_property() -> None:
    for hit_rate in (1.0, 0.85, 0.60):
        rep = compute_cache_economics(
            prefix_tokens=12000,
            suffix_tokens=400,
            output_tokens=300,
            price_input_per_1m=3.0,
            price_output_per_1m=15.0,
            write_multiplier=1.25,
            read_multiplier=0.10,
            hit_rate=hit_rate,
            calls_horizon=50,
        )
        n_star = rep.break_even_calls
        assert n_star is not None and n_star >= 1
        cost_cached_n = rep.c_write + (n_star - 1) * rep.expected_subsequent_cost
        cost_uncached_n = n_star * rep.c_base
        assert cost_cached_n <= cost_uncached_n + 1e-12
        if n_star > 1:
            cost_cached_prev = rep.c_write + (n_star - 2) * rep.expected_subsequent_cost
            cost_uncached_prev = (n_star - 1) * rep.c_base
            assert cost_cached_prev > cost_uncached_prev


def test_lossless_compression_semantic_json_and_token_monotonicity() -> None:
    payload_obj = {
        "service": "ledger",
        "limits": {"max_tokens": 8192, "strict": True},
        "tags": ["finops", "cache"],
    }
    prompt = (
        "Please   ensure   valid   output.\n"
        "Please   ensure   valid   output.\n\n\n"
        "```python\n"
        "x = 1   +   2\n"
        "```\n"
        f"{json.dumps(payload_obj, indent=2)}\n"
    )
    comp = compress_prompt(prompt)
    assert comp.compressed_tokens <= comp.original_tokens
    assert count_tokens(comp.compressed_text) == comp.compressed_tokens
    # Python code fence whitespace preserved verbatim
    assert "x = 1   +   2" in comp.compressed_text
    # Non-fenced JSON block remains valid & semantically identical
    minified = minify_json_blocks(json.dumps(payload_obj, indent=2))
    assert json.loads(minified) == payload_obj


def test_pareto_frontier_dominance_invariant() -> None:
    for vram in (4.0, 8.0, 16.0, 24.0):
        rep = solve_pareto_frontier(DEFAULT_MODEL_CATALOG, host_vram_gib=vram, ctx_len=8192)
        for cand in rep.feasible_models:
            if cand.provider == "ollama":
                assert cand.required_vram_gib <= vram + 1e-9
        for m in rep.infeasible_models:
            assert m.required_vram_gib > vram

        frontier = rep.pareto_frontier
        assert len(frontier) >= 1
        for a in frontier:
            for b in rep.feasible_models:
                strictly_better = (
                    b.monthly_cost_usd <= a.monthly_cost_usd
                    and b.e2e_latency_ms <= a.e2e_latency_ms
                    and b.quality_score >= a.quality_score
                    and (
                        b.monthly_cost_usd < a.monthly_cost_usd
                        or b.e2e_latency_ms < a.e2e_latency_ms
                        or b.quality_score > a.quality_score
                    )
                )
                assert not strictly_better
    assert model_vram_gib(7.62, 4.85, 8192) > 0
    assert len(tokenize("hello_world")) >= 2


def test_cli_all_subcommands_end_to_end(tmp_path: Path) -> None:
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(
        'Please note that you must check JSON.\n{\n  "a": 1,\n  "b": 2\n}\n',
        encoding="utf-8",
    )

    def run_cli(*args: str) -> dict[str, object]:
        proc = subprocess.run(
            [sys.executable, "-m", "token_ledger.cli", *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout)

    a = run_cli("analyze", "--file", str(prompt_file), "--window", "4096")
    assert 0.0 <= a["bloat"]["bloat_score"] <= 100.0
    assert 0.0 <= a["context_rot"]["rot_risk"] <= 1.0

    r = run_cli("rot", "--tokens", "4096", "--window", "8192", "--distractor-ratio", "0.2")
    assert math.isclose(r["window_fill"], 0.5, abs_tol=1e-9)

    c = run_cli("compress", "--file", str(prompt_file))
    assert c["compressed_tokens"] <= c["original_tokens"]
    assert not re.search(r'"a":\s+1', c["compressed_text"])

    p = run_cli("pareto", "--vram", "8.0", "--ctx-len", "8192")
    assert len(p["pareto_frontier"]) >= 1
