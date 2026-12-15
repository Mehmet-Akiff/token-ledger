/** Prompt-cache prefix-hit economics and exact break-even modeling. */

export interface CacheEconomicsOptions {
  writeMultiplier?: number;
  readMultiplier?: number;
  hitRate?: number;
  callsHorizon?: number;
}

export interface CacheEconomicsReport {
  prefix_tokens: number;
  suffix_tokens: number;
  output_tokens: number;
  price_input_per_1m: number;
  price_output_per_1m: number;
  write_multiplier: number;
  read_multiplier: number;
  hit_rate: number;
  c_write: number;
  c_hit: number;
  c_base: number;
  expected_subsequent_cost: number;
  break_even_calls: number | null;
  calls_horizon: number;
  total_cached_cost: number;
  total_uncached_cost: number;
  net_savings_usd: number;
  savings_ratio: number;
}

export function computeCacheEconomics(
  prefixTokens: number,
  suffixTokens: number,
  outputTokens: number,
  priceInputPer1M: number,
  priceOutputPer1M: number,
  options: CacheEconomicsOptions = {}
): CacheEconomicsReport {
  const writeMultiplier = options.writeMultiplier ?? 1.25;
  const readMultiplier = options.readMultiplier ?? 0.1;
  const hitRate = options.hitRate ?? 1.0;
  const callsHorizon = options.callsHorizon ?? 100;

  if (prefixTokens < 0 || suffixTokens < 0 || outputTokens < 0) {
    throw new Error("Token counts must be non-negative");
  }
  if (priceInputPer1M < 0.0 || priceOutputPer1M < 0.0) {
    throw new Error("Prices must be non-negative");
  }
  if (writeMultiplier < 1.0) {
    throw new Error("writeMultiplier must be >= 1.0");
  }
  if (!(readMultiplier > 0.0 && readMultiplier < 1.0)) {
    throw new Error("readMultiplier must lie in (0, 1)");
  }
  if (!(hitRate >= 0.0 && hitRate <= 1.0)) {
    throw new Error("hitRate must lie in [0, 1]");
  }
  if (callsHorizon < 1) {
    throw new Error("callsHorizon must be >= 1");
  }

  const outCost = (outputTokens / 1_000_000.0) * priceOutputPer1M;
  const cWrite =
    ((prefixTokens * writeMultiplier + suffixTokens) / 1_000_000.0) * priceInputPer1M +
    outCost;
  const cHit =
    ((prefixTokens * readMultiplier + suffixTokens) / 1_000_000.0) * priceInputPer1M +
    outCost;
  const cBase =
    ((prefixTokens + suffixTokens) / 1_000_000.0) * priceInputPer1M + outCost;

  const expectedSubsequent = hitRate * cHit + (1.0 - hitRate) * cWrite;

  let breakEven: number | null;
  if (prefixTokens === 0 || priceInputPer1M === 0.0 || hitRate === 0.0) {
    breakEven = null;
  } else if (Math.abs(hitRate - 1.0) <= 1e-12) {
    const raw = (writeMultiplier - 1.0) / (1.0 - readMultiplier);
    if (raw <= 1e-12) {
      breakEven = 1;
    } else {
      breakEven = 1 + Math.ceil(raw - 1e-12);
    }
  } else {
    const savingPerSubsequent = cBase - expectedSubsequent;
    if (savingPerSubsequent <= 1e-15) {
      breakEven = null;
    } else {
      const writePremium = cWrite - cBase;
      if (writePremium <= 1e-15) {
        breakEven = 1;
      } else {
        breakEven = 1 + Math.ceil(writePremium / savingPerSubsequent - 1e-12);
      }
    }
  }

  const totalCached = cWrite + Math.max(0, callsHorizon - 1) * expectedSubsequent;
  const totalUncached = callsHorizon * cBase;
  const netSavings = totalUncached - totalCached;
  const savingsRatio = totalUncached > 0.0 ? netSavings / totalUncached : 0.0;

  return {
    prefix_tokens: prefixTokens,
    suffix_tokens: suffixTokens,
    output_tokens: outputTokens,
    price_input_per_1m: priceInputPer1M,
    price_output_per_1m: priceOutputPer1M,
    write_multiplier: writeMultiplier,
    read_multiplier: readMultiplier,
    hit_rate: hitRate,
    c_write: cWrite,
    c_hit: cHit,
    c_base: cBase,
    expected_subsequent_cost: expectedSubsequent,
    break_even_calls: breakEven,
    calls_horizon: callsHorizon,
    total_cached_cost: totalCached,
    total_uncached_cost: totalUncached,
    net_savings_usd: netSavings,
    savings_ratio: savingsRatio,
  };
}
