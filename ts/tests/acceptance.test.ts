import { describe, expect, it } from "vitest";
import {
  DEFAULT_MODEL_CATALOG,
  analyzePromptBloat,
  compressPrompt,
  computeCacheEconomics,
  countTokens,
  evaluateContextRot,
  minifyJsonBlocks,
  recallAtPosition,
  solveParetoFrontier,
} from "../src/index.js";

describe("token-ledger TS black-box acceptance invariants", () => {
  it("enforces context-rot bounds and symmetric U-shaped recall", () => {
    for (const [used, win, rho] of [
      [0, 32768, 0.0],
      [16384, 32768, 0.0],
      [65536, 32768, 1.0],
    ]) {
      const rep = evaluateContextRot(used, win, rho);
      expect(rep.window_fill).toBeGreaterThanOrEqual(0);
      expect(rep.window_fill).toBeLessThanOrEqual(1);
      expect(rep.rot_risk).toBeGreaterThanOrEqual(0);
      expect(rep.rot_risk).toBeLessThanOrEqual(1);
    }
    expect(recallAtPosition(0.15, 0.8)).toBeCloseTo(recallAtPosition(0.85, 0.8), 12);
    expect(recallAtPosition(0.5, 0.8)).toBeLessThanOrEqual(recallAtPosition(0.15, 0.8));
  });

  it("verifies break-even N* cumulative cost crossover", () => {
    for (const hitRate of [1.0, 0.85, 0.6]) {
      const rep = computeCacheEconomics(12000, 400, 300, 3.0, 15.0, {
        writeMultiplier: 1.25,
        readMultiplier: 0.1,
        hitRate,
        callsHorizon: 50,
      });
      const nStar = rep.break_even_calls;
      expect(nStar).not.toBeNull();
      const n = nStar!;
      const cached = rep.c_write + (n - 1) * rep.expected_subsequent_cost;
      const uncached = n * rep.c_base;
      expect(cached).toBeLessThanOrEqual(uncached + 1e-12);
      if (n > 1) {
        const cachedPrev = rep.c_write + (n - 2) * rep.expected_subsequent_cost;
        const uncachedPrev = (n - 1) * rep.c_base;
        expect(cachedPrev).toBeGreaterThan(uncachedPrev);
      }
    }
  });

  it("preserves code fences, JSON equivalence, and compressed_tokens <= original_tokens", () => {
    const obj = { service: "ledger", limits: { max_tokens: 8192, strict: true } };
    const prompt =
      "Validate input.\nValidate input.\n\n\n" +
      "```python\nx = 1   +   2\n```\n" +
      JSON.stringify(obj, null, 2);

    const bloat = analyzePromptBloat(prompt);
    expect(bloat.bloat_score).toBeGreaterThan(0);
    expect(bloat.bloat_score).toBeLessThanOrEqual(100);

    const comp = compressPrompt(prompt);
    expect(comp.compressed_tokens).toBeLessThanOrEqual(comp.original_tokens);
    expect(countTokens(comp.compressed_text)).toBe(comp.compressed_tokens);
    expect(comp.compressed_text).toContain("x = 1   +   2");
    expect(JSON.parse(minifyJsonBlocks(JSON.stringify(obj, null, 2)))).toEqual(obj);
  });

  it("guarantees non-dominated Pareto frontier models under VRAM constraints", () => {
    for (const vram of [4.0, 8.0, 16.0, 24.0]) {
      const rep = solveParetoFrontier(DEFAULT_MODEL_CATALOG, {
        hostVramGib: vram,
        ctxLen: 8192,
      });
      for (const m of rep.feasible_models) {
        if (m.provider === "ollama") {
          expect(m.required_vram_gib).toBeLessThanOrEqual(vram + 1e-9);
        }
      }
      for (const a of rep.pareto_frontier) {
        for (const b of rep.feasible_models) {
          const dominates =
            b.monthly_cost_usd <= a.monthly_cost_usd &&
            b.e2e_latency_ms <= a.e2e_latency_ms &&
            b.quality_score >= a.quality_score &&
            (b.monthly_cost_usd < a.monthly_cost_usd ||
              b.e2e_latency_ms < a.e2e_latency_ms ||
              b.quality_score > a.quality_score);
          expect(dominates).toBe(false);
        }
      }
    }
  });
});
