"""VRAM-aware local Ollama vs. cloud Pareto frontier routing solver."""

from __future__ import annotations

from dataclasses import asdict, dataclass

GIB_BYTES: float = float(1024 ** 3)


@dataclass(frozen=True)
class ModelCandidate:
    name: str
    provider: str  # "ollama" | "cloud"
    params_b: float
    bpw: float
    e2e_latency_ms: float
    quality_score: float
    monthly_cost_usd: float = 0.0
    price_input_per_1m: float = 0.0
    price_output_per_1m: float = 0.0
    num_layers: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    kv_bytes_per_elem: float = 2.0
    runtime_overhead_gib: float = 0.5


@dataclass(frozen=True)
class EvaluatedModel:
    name: str
    provider: str
    required_vram_gib: float
    vram_feasible: bool
    monthly_cost_usd: float
    e2e_latency_ms: float
    quality_score: float
    is_pareto_optimal: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ParetoReport:
    host_vram_gib: float
    ctx_len: int
    feasible_models: tuple[EvaluatedModel, ...]
    infeasible_models: tuple[EvaluatedModel, ...]
    pareto_frontier: tuple[EvaluatedModel, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "host_vram_gib": self.host_vram_gib,
            "ctx_len": self.ctx_len,
            "feasible_models": [m.to_dict() for m in self.feasible_models],
            "infeasible_models": [m.to_dict() for m in self.infeasible_models],
            "pareto_frontier": [m.to_dict() for m in self.pareto_frontier],
        }


DEFAULT_MODEL_CATALOG: tuple[ModelCandidate, ...] = (
    ModelCandidate(
        name="qwen2.5:3b-q4_k_m",
        provider="ollama",
        params_b=3.09,
        bpw=4.85,
        e2e_latency_ms=190.0,
        quality_score=0.71,
        monthly_cost_usd=2.5,
        num_layers=36,
        num_kv_heads=2,
        head_dim=128,
    ),
    ModelCandidate(
        name="qwen2.5-coder:7b-q4_k_m",
        provider="ollama",
        params_b=7.62,
        bpw=4.85,
        e2e_latency_ms=340.0,
        quality_score=0.81,
        monthly_cost_usd=4.0,
        num_layers=28,
        num_kv_heads=4,
        head_dim=128,
    ),
    ModelCandidate(
        name="llama3.1:8b-q4_k_m",
        provider="ollama",
        params_b=8.03,
        bpw=4.85,
        e2e_latency_ms=370.0,
        quality_score=0.80,
        monthly_cost_usd=4.2,
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
    ),
    ModelCandidate(
        name="qwen2.5:14b-q4_k_m",
        provider="ollama",
        params_b=14.77,
        bpw=4.85,
        e2e_latency_ms=680.0,
        quality_score=0.86,
        monthly_cost_usd=6.5,
        num_layers=48,
        num_kv_heads=8,
        head_dim=128,
    ),
    ModelCandidate(
        name="qwen2.5:32b-q4_k_m",
        provider="ollama",
        params_b=32.76,
        bpw=4.85,
        e2e_latency_ms=1450.0,
        quality_score=0.90,
        monthly_cost_usd=10.0,
        num_layers=64,
        num_kv_heads=8,
        head_dim=128,
    ),
    ModelCandidate(
        name="gemini-2.5-flash",
        provider="cloud",
        params_b=0.0,
        bpw=0.0,
        e2e_latency_ms=420.0,
        quality_score=0.89,
        price_input_per_1m=0.15,
        price_output_per_1m=0.60,
    ),
    ModelCandidate(
        name="gpt-4o-mini",
        provider="cloud",
        params_b=0.0,
        bpw=0.0,
        e2e_latency_ms=460.0,
        quality_score=0.87,
        price_input_per_1m=0.15,
        price_output_per_1m=0.60,
    ),
    ModelCandidate(
        name="claude-3.5-haiku",
        provider="cloud",
        params_b=0.0,
        bpw=0.0,
        e2e_latency_ms=510.0,
        quality_score=0.88,
        price_input_per_1m=0.80,
        price_output_per_1m=4.00,
    ),
    ModelCandidate(
        name="claude-3.7-sonnet",
        provider="cloud",
        params_b=0.0,
        bpw=0.0,
        e2e_latency_ms=920.0,
        quality_score=0.96,
        price_input_per_1m=3.00,
        price_output_per_1m=15.00,
    ),
)


def model_vram_gib(
    params_b: float,
    bpw: float,
    ctx_len: int,
    *,
    num_layers: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    kv_bytes_per_elem: float = 2.0,
    runtime_overhead_gib: float = 0.5,
) -> float:
    """Estimate local model VRAM footprint in GiB including GQA KV-cache and runtime overhead."""
    if params_b <= 0.0 or bpw <= 0.0:
        return 0.0
    weights_gib = (params_b * 1e9 * bpw) / (8.0 * GIB_BYTES)
    kv_bytes = 2.0 * num_layers * num_kv_heads * head_dim * max(0, ctx_len) * kv_bytes_per_elem
    kv_gib = kv_bytes / GIB_BYTES
    return weights_gib + kv_gib + runtime_overhead_gib


def compute_monthly_cost_usd(
    candidate: ModelCandidate,
    *,
    calls_per_month: int = 10_000,
    avg_input_tokens: int = 1_500,
    avg_output_tokens: int = 400,
) -> float:
    """Compute effective monthly USD cost for a candidate given workload volume."""
    if candidate.provider != "cloud":
        return float(candidate.monthly_cost_usd)
    if candidate.price_input_per_1m == 0.0 and candidate.price_output_per_1m == 0.0:
        return float(candidate.monthly_cost_usd)
    in_cost = (calls_per_month * avg_input_tokens / 1_000_000.0) * candidate.price_input_per_1m
    out_cost = (calls_per_month * avg_output_tokens / 1_000_000.0) * candidate.price_output_per_1m
    return float(candidate.monthly_cost_usd) + in_cost + out_cost


def dominates(a: tuple[float, float, float], b: tuple[float, float, float]) -> bool:
    """Return True iff (cost_a, lat_a, qual_a) Pareto-dominates (cost_b, lat_b, qual_b)."""
    cost_a, lat_a, qual_a = a
    cost_b, lat_b, qual_b = b
    no_worse = (cost_a <= cost_b) and (lat_a <= lat_b) and (qual_a >= qual_b)
    strictly_better = (cost_a < cost_b) or (lat_a < lat_b) or (qual_a > qual_b)
    return no_worse and strictly_better


def solve_pareto_frontier(
    candidates: list[ModelCandidate] | tuple[ModelCandidate, ...] = DEFAULT_MODEL_CATALOG,
    *,
    host_vram_gib: float = 8.0,
    ctx_len: int = 8192,
    calls_per_month: int = 10_000,
    avg_input_tokens: int = 1_500,
    avg_output_tokens: int = 400,
    min_quality: float = 0.0,
) -> ParetoReport:
    """Filter local Ollama models by VRAM feasibility and extract the non-dominated Pareto frontier."""
    if host_vram_gib <= 0.0:
        raise ValueError("host_vram_gib must be positive")
    if ctx_len < 0:
        raise ValueError("ctx_len must be non-negative")

    prelim: list[tuple[ModelCandidate, float, bool, float]] = []
    for c in candidates:
        is_local = c.provider.lower() == "ollama"
        req_vram = (
            model_vram_gib(
                c.params_b,
                c.bpw,
                ctx_len,
                num_layers=c.num_layers,
                num_kv_heads=c.num_kv_heads,
                head_dim=c.head_dim,
                kv_bytes_per_elem=c.kv_bytes_per_elem,
                runtime_overhead_gib=c.runtime_overhead_gib,
            )
            if is_local
            else 0.0
        )
        vram_ok = (not is_local) or (req_vram <= host_vram_gib)
        quality_ok = c.quality_score >= min_quality
        cost = compute_monthly_cost_usd(
            c,
            calls_per_month=calls_per_month,
            avg_input_tokens=avg_input_tokens,
            avg_output_tokens=avg_output_tokens,
        )
        prelim.append((c, req_vram, vram_ok and quality_ok, cost))

    feasible_raw = [item for item in prelim if item[2]]
    infeasible_raw = [item for item in prelim if not item[2]]

    pareto_flags: list[bool] = []
    for idx, (cand_i, _, _, cost_i) in enumerate(feasible_raw):
        vec_i = (cost_i, cand_i.e2e_latency_ms, cand_i.quality_score)
        is_dom = False
        for jdx, (cand_j, _, _, cost_j) in enumerate(feasible_raw):
            if idx == jdx:
                continue
            vec_j = (cost_j, cand_j.e2e_latency_ms, cand_j.quality_score)
            if dominates(vec_j, vec_i):
                is_dom = True
                break
        pareto_flags.append(not is_dom)

    feasible_models = [
        EvaluatedModel(
            name=cand.name,
            provider=cand.provider,
            required_vram_gib=req_vram,
            vram_feasible=True,
            monthly_cost_usd=cost,
            e2e_latency_ms=cand.e2e_latency_ms,
            quality_score=cand.quality_score,
            is_pareto_optimal=is_opt,
        )
        for (cand, req_vram, _, cost), is_opt in zip(feasible_raw, pareto_flags)
    ]
    infeasible_models = [
        EvaluatedModel(
            name=cand.name,
            provider=cand.provider,
            required_vram_gib=req_vram,
            vram_feasible=False,
            monthly_cost_usd=cost,
            e2e_latency_ms=cand.e2e_latency_ms,
            quality_score=cand.quality_score,
            is_pareto_optimal=False,
        )
        for cand, req_vram, _, cost in infeasible_raw
    ]

    sort_key = lambda m: (m.monthly_cost_usd, m.e2e_latency_ms, -m.quality_score, m.name)
    feasible_sorted = tuple(sorted(feasible_models, key=sort_key))
    infeasible_sorted = tuple(sorted(infeasible_models, key=sort_key))
    frontier_sorted = tuple(m for m in feasible_sorted if m.is_pareto_optimal)

    return ParetoReport(
        host_vram_gib=host_vram_gib,
        ctx_len=ctx_len,
        feasible_models=feasible_sorted,
        infeasible_models=infeasible_sorted,
        pareto_frontier=frontier_sorted,
    )
