/** VRAM-aware local Ollama vs. cloud Pareto frontier routing solver. */

export const GIB_BYTES = 1024 ** 3;

export interface ModelCandidate {
  name: string;
  provider: string; // "ollama" | "cloud"
  params_b: number;
  bpw: number;
  e2e_latency_ms: number;
  quality_score: number;
  monthly_cost_usd?: number;
  price_input_per_1m?: number;
  price_output_per_1m?: number;
  num_layers?: number;
  num_kv_heads?: number;
  head_dim?: number;
  kv_bytes_per_elem?: number;
  runtime_overhead_gib?: number;
}

export interface EvaluatedModel {
  name: string;
  provider: string;
  required_vram_gib: number;
  vram_feasible: boolean;
  monthly_cost_usd: number;
  e2e_latency_ms: number;
  quality_score: number;
  is_pareto_optimal: boolean;
}

export interface ParetoReport {
  host_vram_gib: number;
  ctx_len: number;
  feasible_models: EvaluatedModel[];
  infeasible_models: EvaluatedModel[];
  pareto_frontier: EvaluatedModel[];
}

export const DEFAULT_MODEL_CATALOG: readonly ModelCandidate[] = [
  {
    name: "qwen2.5:3b-q4_k_m",
    provider: "ollama",
    params_b: 3.09,
    bpw: 4.85,
    e2e_latency_ms: 190.0,
    quality_score: 0.71,
    monthly_cost_usd: 2.5,
    num_layers: 36,
    num_kv_heads: 2,
    head_dim: 128,
  },
  {
    name: "qwen2.5-coder:7b-q4_k_m",
    provider: "ollama",
    params_b: 7.62,
    bpw: 4.85,
    e2e_latency_ms: 340.0,
    quality_score: 0.81,
    monthly_cost_usd: 4.0,
    num_layers: 28,
    num_kv_heads: 4,
    head_dim: 128,
  },
  {
    name: "llama3.1:8b-q4_k_m",
    provider: "ollama",
    params_b: 8.03,
    bpw: 4.85,
    e2e_latency_ms: 370.0,
    quality_score: 0.8,
    monthly_cost_usd: 4.2,
    num_layers: 32,
    num_kv_heads: 8,
    head_dim: 128,
  },
  {
    name: "qwen2.5:14b-q4_k_m",
    provider: "ollama",
    params_b: 14.77,
    bpw: 4.85,
    e2e_latency_ms: 680.0,
    quality_score: 0.86,
    monthly_cost_usd: 6.5,
    num_layers: 48,
    num_kv_heads: 8,
    head_dim: 128,
  },
  {
    name: "qwen2.5:32b-q4_k_m",
    provider: "ollama",
    params_b: 32.76,
    bpw: 4.85,
    e2e_latency_ms: 1450.0,
    quality_score: 0.9,
    monthly_cost_usd: 10.0,
    num_layers: 64,
    num_kv_heads: 8,
    head_dim: 128,
  },
  {
    name: "gemini-2.5-flash",
    provider: "cloud",
    params_b: 0.0,
    bpw: 0.0,
    e2e_latency_ms: 420.0,
    quality_score: 0.89,
    price_input_per_1m: 0.15,
    price_output_per_1m: 0.6,
  },
  {
    name: "gpt-4o-mini",
    provider: "cloud",
    params_b: 0.0,
    bpw: 0.0,
    e2e_latency_ms: 460.0,
    quality_score: 0.87,
    price_input_per_1m: 0.15,
    price_output_per_1m: 0.6,
  },
  {
    name: "claude-3.5-haiku",
    provider: "cloud",
    params_b: 0.0,
    bpw: 0.0,
    e2e_latency_ms: 510.0,
    quality_score: 0.88,
    price_input_per_1m: 0.8,
    price_output_per_1m: 4.0,
  },
  {
    name: "claude-3.7-sonnet",
    provider: "cloud",
    params_b: 0.0,
    bpw: 0.0,
    e2e_latency_ms: 920.0,
    quality_score: 0.96,
    price_input_per_1m: 3.0,
    price_output_per_1m: 15.0,
  },
];

export interface VramOptions {
  numLayers?: number;
  numKvHeads?: number;
  headDim?: number;
  kvBytesPerElem?: number;
  runtimeOverheadGib?: number;
}

export function modelVramGib(
  paramsB: number,
  bpw: number,
  ctxLen: number,
  options: VramOptions = {}
): number {
  if (paramsB <= 0.0 || bpw <= 0.0) return 0.0;
  const numLayers = options.numLayers ?? 32;
  const numKvHeads = options.numKvHeads ?? 8;
  const headDim = options.headDim ?? 128;
  const kvBytesPerElem = options.kvBytesPerElem ?? 2.0;
  const runtimeOverheadGib = options.runtimeOverheadGib ?? 0.5;

  const weightsGib = (paramsB * 1e9 * bpw) / (8.0 * GIB_BYTES);
  const kvBytes =
    2.0 * numLayers * numKvHeads * headDim * Math.max(0, ctxLen) * kvBytesPerElem;
  const kvGib = kvBytes / GIB_BYTES;
  return weightsGib + kvGib + runtimeOverheadGib;
}

export function computeMonthlyCostUsd(
  candidate: ModelCandidate,
  callsPerMonth = 10_000,
  avgInputTokens = 1_500,
  avgOutputTokens = 400
): number {
  const base = candidate.monthly_cost_usd ?? 0.0;
  if (candidate.provider !== "cloud") return base;
  const pIn = candidate.price_input_per_1m ?? 0.0;
  const pOut = candidate.price_output_per_1m ?? 0.0;
  if (pIn === 0.0 && pOut === 0.0) return base;
  const inCost = ((callsPerMonth * avgInputTokens) / 1_000_000.0) * pIn;
  const outCost = ((callsPerMonth * avgOutputTokens) / 1_000_000.0) * pOut;
  return base + inCost + outCost;
}

export function dominates(
  a: [number, number, number],
  b: [number, number, number]
): boolean {
  const [costA, latA, qualA] = a;
  const [costB, latB, qualB] = b;
  const noWorse = costA <= costB && latA <= latB && qualA >= qualB;
  const strictlyBetter = costA < costB || latA < latB || qualA > qualB;
  return noWorse && strictlyBetter;
}

export interface ParetoOptions {
  hostVramGib?: number;
  ctxLen?: number;
  callsPerMonth?: number;
  avgInputTokens?: number;
  avgOutputTokens?: number;
  minQuality?: number;
}

export function solveParetoFrontier(
  candidates: readonly ModelCandidate[] = DEFAULT_MODEL_CATALOG,
  options: ParetoOptions = {}
): ParetoReport {
  const hostVramGib = options.hostVramGib ?? 8.0;
  const ctxLen = options.ctxLen ?? 8192;
  const callsPerMonth = options.callsPerMonth ?? 10_000;
  const avgInputTokens = options.avgInputTokens ?? 1_500;
  const avgOutputTokens = options.avgOutputTokens ?? 400;
  const minQuality = options.minQuality ?? 0.0;

  if (hostVramGib <= 0.0) throw new Error("hostVramGib must be positive");
  if (ctxLen < 0) throw new Error("ctxLen must be non-negative");

  interface Prelim {
    cand: ModelCandidate;
    reqVram: number;
    feasible: boolean;
    cost: number;
  }

  const prelim: Prelim[] = candidates.map((c) => {
    const isLocal = c.provider.toLowerCase() === "ollama";
    const reqVram = isLocal
      ? modelVramGib(c.params_b, c.bpw, ctxLen, {
          numLayers: c.num_layers ?? 32,
          numKvHeads: c.num_kv_heads ?? 8,
          headDim: c.head_dim ?? 128,
          kvBytesPerElem: c.kv_bytes_per_elem ?? 2.0,
          runtimeOverheadGib: c.runtime_overhead_gib ?? 0.5,
        })
      : 0.0;
    const vramOk = !isLocal || reqVram <= hostVramGib;
    const qualityOk = c.quality_score >= minQuality;
    const cost = computeMonthlyCostUsd(
      c,
      callsPerMonth,
      avgInputTokens,
      avgOutputTokens
    );
    return { cand: c, reqVram, feasible: vramOk && qualityOk, cost };
  });

  const feasibleRaw = prelim.filter((p) => p.feasible);
  const infeasibleRaw = prelim.filter((p) => !p.feasible);

  const feasibleModels: EvaluatedModel[] = feasibleRaw.map((item, idx) => {
    const vecI: [number, number, number] = [
      item.cost,
      item.cand.e2e_latency_ms,
      item.cand.quality_score,
    ];
    let isDom = false;
    for (let jdx = 0; jdx < feasibleRaw.length; jdx++) {
      if (idx === jdx) continue;
      const other = feasibleRaw[jdx];
      const vecJ: [number, number, number] = [
        other.cost,
        other.cand.e2e_latency_ms,
        other.cand.quality_score,
      ];
      if (dominates(vecJ, vecI)) {
        isDom = true;
        break;
      }
    }
    return {
      name: item.cand.name,
      provider: item.cand.provider,
      required_vram_gib: item.reqVram,
      vram_feasible: true,
      monthly_cost_usd: item.cost,
      e2e_latency_ms: item.cand.e2e_latency_ms,
      quality_score: item.cand.quality_score,
      is_pareto_optimal: !isDom,
    };
  });

  const infeasibleModels: EvaluatedModel[] = infeasibleRaw.map((item) => ({
    name: item.cand.name,
    provider: item.cand.provider,
    required_vram_gib: item.reqVram,
    vram_feasible: false,
    monthly_cost_usd: item.cost,
    e2e_latency_ms: item.cand.e2e_latency_ms,
    quality_score: item.cand.quality_score,
    is_pareto_optimal: false,
  }));

  const compareModels = (a: EvaluatedModel, b: EvaluatedModel): number => {
    if (a.monthly_cost_usd !== b.monthly_cost_usd) {
      return a.monthly_cost_usd - b.monthly_cost_usd;
    }
    if (a.e2e_latency_ms !== b.e2e_latency_ms) {
      return a.e2e_latency_ms - b.e2e_latency_ms;
    }
    if (a.quality_score !== b.quality_score) {
      return b.quality_score - a.quality_score;
    }
    return a.name < b.name ? -1 : a.name > b.name ? 1 : 0;
  };

  feasibleModels.sort(compareModels);
  infeasibleModels.sort(compareModels);
  const paretoFrontier = feasibleModels.filter((m) => m.is_pareto_optimal);

  return {
    host_vram_gib: hostVramGib,
    ctx_len: ctxLen,
    feasible_models: feasibleModels,
    infeasible_models: infeasibleModels,
    pareto_frontier: paretoFrontier,
  };
}
