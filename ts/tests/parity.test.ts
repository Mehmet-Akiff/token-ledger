import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  A_MID,
  DEFAULT_MODEL_CATALOG,
  GAMMA,
  K_D,
  W_D,
  analyzePromptBloat,
  compressPrompt,
  computeCacheEconomics,
  countTokens,
  evaluateContextRot,
  foldJsonSchemaObject,
  modelVramGib,
  recallAtPosition,
  solveParetoFrontier,
  tokenize,
} from "../src/index.js";

const here = dirname(fileURLToPath(import.meta.url));
const vectorsDir = resolve(here, "..", "..", "vectors");
const vectors = JSON.parse(
  readFileSync(resolve(vectorsDir, "parity_vectors.json"), "utf8")
);
const expected = JSON.parse(
  readFileSync(resolve(vectorsDir, "expected_parity.json"), "utf8")
);

describe("token-ledger TS <-> Python parity", () => {
  it("matches tokenizer outputs identically", () => {
    for (const tc of vectors.tokenizer_cases) {
      const exp = expected.tokenizer_cases[tc.id];
      const toks = tokenize(tc.text);
      expect(toks).toEqual(exp.tokens);
      expect(countTokens(tc.text)).toBe(exp.count);
    }
  });

  it("matches prompt bloat metrics within 1e-6", () => {
    for (const bc of vectors.bloat_cases) {
      const exp = expected.bloat_cases[bc.id];
      const rep = analyzePromptBloat(bc.text);
      expect(rep.total_tokens).toBe(exp.total_tokens);
      expect(rep.json_whitespace_waste_tokens).toBe(
        exp.json_whitespace_waste_tokens
      );
      expect(Math.abs(rep.redundancy_ratio - exp.redundancy_ratio)).toBeLessThan(1e-6);
      expect(Math.abs(rep.boilerplate_ratio - exp.boilerplate_ratio)).toBeLessThan(1e-6);
      expect(Math.abs(rep.duplication_ratio - exp.duplication_ratio)).toBeLessThan(1e-6);
      expect(Math.abs(rep.bloat_score - exp.bloat_score)).toBeLessThan(1e-6);
    }
  });

  it("matches context-rot risk curve within 1e-6", () => {
    expect(A_MID).toBe(0.45);
    expect(GAMMA).toBe(1.5);
    expect(W_D).toBe(0.35);
    expect(K_D).toBe(3.0);
    expect(Math.abs(recallAtPosition(0.0, 0.5) - 1.0)).toBeLessThan(1e-12);

    for (const rc of vectors.rot_cases) {
      const exp = expected.rot_cases[rc.id];
      const rep = evaluateContextRot(
        rc.tokens_used,
        rc.effective_window,
        rc.distractor_ratio
      );
      expect(Math.abs(rep.window_fill - exp.window_fill)).toBeLessThan(1e-6);
      expect(Math.abs(rep.mean_recall - exp.mean_recall)).toBeLessThan(1e-6);
      expect(Math.abs(rep.min_recall_mid - exp.min_recall_mid)).toBeLessThan(1e-6);
      expect(Math.abs(rep.rot_risk - exp.rot_risk)).toBeLessThan(1e-6);
      expect(rep.curve.length).toBe(exp.curve.length);
      for (let i = 0; i < rep.curve.length; i++) {
        expect(Math.abs(rep.curve[i].recall - exp.curve[i].recall)).toBeLessThan(1e-6);
      }
    }
  });

  it("matches prompt-cache economics & break-even N* within 1e-6", () => {
    for (const cc of vectors.cache_cases) {
      const exp = expected.cache_cases[cc.id];
      const rep = computeCacheEconomics(
        cc.prefix_tokens,
        cc.suffix_tokens,
        cc.output_tokens,
        cc.price_input_per_1m,
        cc.price_output_per_1m,
        {
          writeMultiplier: cc.write_multiplier,
          readMultiplier: cc.read_multiplier,
          hitRate: cc.hit_rate,
          callsHorizon: cc.calls_horizon,
        }
      );
      expect(rep.break_even_calls).toBe(exp.break_even_calls);
      expect(Math.abs(rep.c_write - exp.c_write)).toBeLessThan(1e-6);
      expect(Math.abs(rep.c_hit - exp.c_hit)).toBeLessThan(1e-6);
      expect(Math.abs(rep.c_base - exp.c_base)).toBeLessThan(1e-6);
      expect(
        Math.abs(rep.expected_subsequent_cost - exp.expected_subsequent_cost)
      ).toBeLessThan(1e-6);
      expect(Math.abs(rep.net_savings_usd - exp.net_savings_usd)).toBeLessThan(1e-6);
      expect(Math.abs(rep.savings_ratio - exp.savings_ratio)).toBeLessThan(1e-6);
    }
  });

  it("matches lossless compression outputs and token monotonicity", () => {
    for (const compCase of vectors.compression_cases) {
      const exp = expected.compression_cases[compCase.id];
      const rep = compressPrompt(compCase.text);
      expect(rep.compressed_tokens).toBeLessThanOrEqual(rep.original_tokens);
      expect(rep.original_tokens).toBe(exp.original_tokens);
      expect(rep.compressed_tokens).toBe(exp.compressed_tokens);
      expect(rep.compressed_text).toBe(exp.compressed_text);
    }

    const folded = foldJsonSchemaObject({
      type: "object",
      properties: {
        a: {
          type: "object",
          description: "Repeated coordinate object definition",
          properties: { x: { type: "number" }, y: { type: "number" } },
          required: ["x", "y"],
        },
        b: {
          type: "object",
          description: "Repeated coordinate object definition",
          properties: { x: { type: "number" }, y: { type: "number" } },
          required: ["x", "y"],
        },
      },
    });
    expect("$defs" in folded).toBe(true);
  });

  it("matches VRAM-aware Pareto frontier within 1e-6", () => {
    expect(modelVramGib(0, 0, 8192)).toBe(0);

    for (const pc of vectors.pareto_cases) {
      const exp = expected.pareto_cases[pc.id];
      const rep = solveParetoFrontier(DEFAULT_MODEL_CATALOG, {
        hostVramGib: pc.host_vram_gib,
        ctxLen: pc.ctx_len,
        callsPerMonth: pc.calls_per_month,
        avgInputTokens: pc.avg_input_tokens,
        avgOutputTokens: pc.avg_output_tokens,
        minQuality: pc.min_quality,
      });

      expect(rep.pareto_frontier.map((m) => m.name)).toEqual(
        exp.pareto_frontier.map((m: { name: string }) => m.name)
      );
      expect(rep.infeasible_models.map((m) => m.name)).toEqual(
        exp.infeasible_models.map((m: { name: string }) => m.name)
      );
      for (let i = 0; i < rep.feasible_models.length; i++) {
        const got = rep.feasible_models[i];
        const want = exp.feasible_models[i];
        expect(got.name).toBe(want.name);
        expect(got.is_pareto_optimal).toBe(want.is_pareto_optimal);
        expect(
          Math.abs(got.required_vram_gib - want.required_vram_gib)
        ).toBeLessThan(1e-6);
        expect(
          Math.abs(got.monthly_cost_usd - want.monthly_cost_usd)
        ).toBeLessThan(1e-6);
      }
    }
  });
});
