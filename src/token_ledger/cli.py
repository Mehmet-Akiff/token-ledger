"""Command-line interface for token-ledger."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .analyzer import analyze_prompt_bloat, evaluate_context_rot
from .compressor import compress_prompt
from .economics import compute_cache_economics
from .pareto import DEFAULT_MODEL_CATALOG, solve_pareto_frontier


def _read_prompt_input(file_path: str | None, text: str | None) -> str:
    if text is not None:
        return text
    if file_path is not None:
        return Path(file_path).read_text(encoding="utf-8")
    return sys.stdin.read()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="token-ledger",
        description="AI FinOps & context governance CLI (offline, deterministic)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_analyze = sub.add_parser("analyze", help="Analyze prompt tokens, bloat metrics, and context-rot risk")
    p_analyze.add_argument("--file", "-f", help="Path to prompt text file")
    p_analyze.add_argument("--text", "-t", help="Inline prompt text")
    p_analyze.add_argument("--window", type=int, default=32768, help="Effective context window tokens")
    p_analyze.add_argument("--distractor-ratio", type=float, default=0.0, help="Distractor ratio in [0, 1]")

    p_rot = sub.add_parser("rot", help="Evaluate context-rot risk curve")
    p_rot.add_argument("--tokens", type=int, required=True, help="Tokens used")
    p_rot.add_argument("--window", type=int, required=True, help="Effective context window")
    p_rot.add_argument("--distractor-ratio", type=float, default=0.0, help="Distractor ratio in [0, 1]")

    p_cache = sub.add_parser("cache", help="Compute prompt-cache prefix-hit economics and break-even N*")
    p_cache.add_argument("--prefix-tokens", type=int, required=True)
    p_cache.add_argument("--suffix-tokens", type=int, default=200)
    p_cache.add_argument("--output-tokens", type=int, default=300)
    p_cache.add_argument("--price-in", type=float, required=True, help="Input USD per 1M tokens")
    p_cache.add_argument("--price-out", type=float, required=True, help="Output USD per 1M tokens")
    p_cache.add_argument("--write-mult", type=float, default=1.25)
    p_cache.add_argument("--read-mult", type=float, default=0.10)
    p_cache.add_argument("--hit-rate", type=float, default=1.0)
    p_cache.add_argument("--calls", type=int, default=100)

    p_comp = sub.add_parser("compress", help="Run lossless prompt & schema compression passes")
    p_comp.add_argument("--file", "-f", help="Path to prompt text file")
    p_comp.add_argument("--text", "-t", help="Inline prompt text")

    p_pareto = sub.add_parser("pareto", help="Solve local Ollama (VRAM-aware) vs. cloud Pareto frontier")
    p_pareto.add_argument("--vram", type=float, default=8.0, help="Host GPU VRAM in GiB")
    p_pareto.add_argument("--ctx-len", type=int, default=8192, help="Context length tokens")
    p_pareto.add_argument("--calls-per-month", type=int, default=10_000)
    p_pareto.add_argument("--avg-in", type=int, default=1500)
    p_pareto.add_argument("--avg-out", type=int, default=400)
    p_pareto.add_argument("--min-quality", type=float, default=0.0)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "analyze":
        prompt = _read_prompt_input(args.file, args.text)
        bloat = analyze_prompt_bloat(prompt)
        rot = evaluate_context_rot(
            bloat.total_tokens,
            args.window,
            distractor_ratio=args.distractor_ratio,
        )
        payload = {"bloat": bloat.to_dict(), "context_rot": rot.to_dict()}
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "rot":
        rot = evaluate_context_rot(
            args.tokens,
            args.window,
            distractor_ratio=args.distractor_ratio,
        )
        print(json.dumps(rot.to_dict(), indent=2))
        return 0

    if args.command == "cache":
        rep = compute_cache_economics(
            prefix_tokens=args.prefix_tokens,
            suffix_tokens=args.suffix_tokens,
            output_tokens=args.output_tokens,
            price_input_per_1m=args.price_in,
            price_output_per_1m=args.price_out,
            write_multiplier=args.write_mult,
            read_multiplier=args.read_mult,
            hit_rate=args.hit_rate,
            calls_horizon=args.calls,
        )
        print(json.dumps(rep.to_dict(), indent=2))
        return 0

    if args.command == "compress":
        prompt = _read_prompt_input(args.file, args.text)
        rep = compress_prompt(prompt)
        print(json.dumps(rep.to_dict(), indent=2))
        return 0

    if args.command == "pareto":
        rep = solve_pareto_frontier(
            DEFAULT_MODEL_CATALOG,
            host_vram_gib=args.vram,
            ctx_len=args.ctx_len,
            calls_per_month=args.calls_per_month,
            avg_input_tokens=args.avg_in,
            avg_output_tokens=args.avg_out,
            min_quality=args.min_quality,
        )
        print(json.dumps(rep.to_dict(), indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
