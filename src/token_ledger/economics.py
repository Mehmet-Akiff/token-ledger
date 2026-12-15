"""Prompt-cache prefix-hit economics and exact break-even modeling."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CacheEconomicsReport:
    prefix_tokens: int
    suffix_tokens: int
    output_tokens: int
    price_input_per_1m: float
    price_output_per_1m: float
    write_multiplier: float
    read_multiplier: float
    hit_rate: float
    c_write: float
    c_hit: float
    c_base: float
    expected_subsequent_cost: float
    break_even_calls: int | None
    calls_horizon: int
    total_cached_cost: float
    total_uncached_cost: float
    net_savings_usd: float
    savings_ratio: float

    def to_dict(self) -> dict[str, int | float | None]:
        return asdict(self)


def compute_cache_economics(
    prefix_tokens: int,
    suffix_tokens: int,
    output_tokens: int,
    price_input_per_1m: float,
    price_output_per_1m: float,
    *,
    write_multiplier: float = 1.25,
    read_multiplier: float = 0.10,
    hit_rate: float = 1.0,
    calls_horizon: int = 100,
) -> CacheEconomicsReport:
    """Compute prompt-cache call costs, exact break-even N*, and horizon savings."""
    if prefix_tokens < 0 or suffix_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative")
    if price_input_per_1m < 0.0 or price_output_per_1m < 0.0:
        raise ValueError("Prices must be non-negative")
    if write_multiplier < 1.0:
        raise ValueError("write_multiplier must be >= 1.0")
    if not (0.0 < read_multiplier < 1.0):
        raise ValueError("read_multiplier must lie in (0, 1)")
    if not (0.0 <= hit_rate <= 1.0):
        raise ValueError("hit_rate must lie in [0, 1]")
    if calls_horizon < 1:
        raise ValueError("calls_horizon must be >= 1")

    out_cost = (output_tokens / 1_000_000.0) * price_output_per_1m
    c_write = ((prefix_tokens * write_multiplier + suffix_tokens) / 1_000_000.0) * price_input_per_1m + out_cost
    c_hit = ((prefix_tokens * read_multiplier + suffix_tokens) / 1_000_000.0) * price_input_per_1m + out_cost
    c_base = ((prefix_tokens + suffix_tokens) / 1_000_000.0) * price_input_per_1m + out_cost

    expected_subsequent = hit_rate * c_hit + (1.0 - hit_rate) * c_write

    break_even: int | None
    if prefix_tokens == 0 or price_input_per_1m == 0.0 or hit_rate == 0.0:
        break_even = None
    elif abs(hit_rate - 1.0) <= 1e-12:
        raw = (write_multiplier - 1.0) / (1.0 - read_multiplier)
        if raw <= 1e-12:
            break_even = 1
        else:
            break_even = 1 + math.ceil(raw - 1e-12)
    else:
        saving_per_subsequent = c_base - expected_subsequent
        if saving_per_subsequent <= 1e-15:
            break_even = None
        else:
            write_premium = c_write - c_base
            if write_premium <= 1e-15:
                break_even = 1
            else:
                break_even = 1 + math.ceil((write_premium / saving_per_subsequent) - 1e-12)

    total_cached = c_write + max(0, calls_horizon - 1) * expected_subsequent
    total_uncached = calls_horizon * c_base
    net_savings = total_uncached - total_cached
    savings_ratio = (net_savings / total_uncached) if total_uncached > 0.0 else 0.0

    return CacheEconomicsReport(
        prefix_tokens=prefix_tokens,
        suffix_tokens=suffix_tokens,
        output_tokens=output_tokens,
        price_input_per_1m=price_input_per_1m,
        price_output_per_1m=price_output_per_1m,
        write_multiplier=write_multiplier,
        read_multiplier=read_multiplier,
        hit_rate=hit_rate,
        c_write=c_write,
        c_hit=c_hit,
        c_base=c_base,
        expected_subsequent_cost=expected_subsequent,
        break_even_calls=break_even,
        calls_horizon=calls_horizon,
        total_cached_cost=total_cached,
        total_uncached_cost=total_uncached,
        net_savings_usd=net_savings,
        savings_ratio=savings_ratio,
    )
