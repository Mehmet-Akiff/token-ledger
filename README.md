# token-ledger

**AI FinOps & Context Governance Engine** — deterministic offline tokenization, prompt bloat diagnostics, lost-in-the-middle context-rot risk modeling, prompt-cache prefix-hit economics, lossless prompt/schema compression, and VRAM-aware local Ollama vs. cloud Pareto frontier routing in both **Python 3.12** and **TypeScript**.

## Architecture

```mermaid
flowchart LR
    Prompt[Prompt / JSON Schema / Workload] --> Tok[Deterministic Offline Tokenizer]
    Tok --> Bloat[Prompt Bloat Analyzer]
    Tok --> Rot[Context-Rot Risk Curve]
    Tok --> Comp[Lossless Compression Pipeline]
    Comp --> Tok
    Prompt --> Cache[Prompt-Cache Break-Even Solver]
    Prompt --> Pareto[VRAM-Aware Ollama vs Cloud Pareto Solver]
    Vectors[(Shared Parity Vectors)] -. "1e-6 cross-SDK parity" .- Tok
    Vectors -.-> Bloat
    Vectors -.-> Rot
    Vectors -.-> Cache
    Vectors -.-> Comp
    Vectors -.-> Pareto
```

## Mathematical Models

### 1. Context-Rot Risk Curve (Lost-in-the-Middle)
With pinned defaults $A_{\text{mid}} = 0.45$, $\gamma = 1.5$, $w_d = 0.35$, $k_d = 3.0$, window fill $f = \min(1, T_{\text{used}} / T_{\text{eff}})$, and distractor ratio $\rho \in [0, 1]$:

$$R(u) = 1 - A_{\text{mid}} \cdot 4u(1 - u) \cdot f^{\gamma}, \qquad \bar{R} = 1 - \frac{2}{3} A_{\text{mid}} f^{\gamma}$$

$$\text{rot\_risk} = \operatorname{clamp}\!\left(0, 1, (1 - \bar{R}) + w_d \left(1 - e^{-k_d \rho}\right)\right)$$

### 2. Prompt-Cache Prefix-Hit Economics
For prefix tokens $T_{\text{prefix}}$, suffix tokens $T_{\text{suffix}}$, output tokens $T_{\text{out}}$, write multiplier $m_{\text{write}} \ge 1.0$, and read multiplier $m_{\text{read}} \in (0, 1)$:

$$C_{\text{write}} = \frac{T_{\text{prefix}} m_{\text{write}} + T_{\text{suffix}}}{10^6} p_{\text{in}} + \frac{T_{\text{out}}}{10^6} p_{\text{out}}, \quad C_{\text{hit}} = \frac{T_{\text{prefix}} m_{\text{read}} + T_{\text{suffix}}}{10^6} p_{\text{in}} + \frac{T_{\text{out}}}{10^6} p_{\text{out}}$$

Exact break-even calls at full cache hit ($h = 1$):

$$N^* = 1 + \left\lceil \frac{m_{\text{write}} - 1}{1 - m_{\text{read}}} \right\rceil$$

### 3. Lossless Compression Passes
1. `normalize_whitespace` — collapses trailing spaces and redundant blank lines outside fenced code blocks.
2. `minify_json_blocks` — compacts valid JSON blocks while preserving semantic equivalence.
3. `deduplicate_instructions` — removes repeated instruction lines outside fenced code blocks.
4. `fold_repeated_schemas` — hoists repeated JSON Schema sub-objects into `$defs` + `$ref` when net token gain $> 0$.

Every pass enforces `compressed_tokens <= original_tokens`.

### 4. Local Ollama (VRAM-Aware) vs. Cloud Pareto Frontier
Estimates local VRAM footprint:

$$\text{VRAM}_{\text{GiB}} = \frac{P \cdot 10^9 \cdot \text{bpw}}{8 \cdot 1024^3} + \frac{2 L H_{\text{kv}} d_{\text{head}} T_{\text{ctx}} b_{\text{kv}}}{1024^3} + \text{overhead}_{\text{GiB}}$$

Filters local models exceeding `host_vram_gib`, then extracts the non-dominated Pareto frontier minimizing `(monthly_cost_usd, e2e_latency_ms)` and maximizing `quality_score`.

## Quick Start

### Python 3.12 (Stdlib-Only Runtime)
```powershell
python -m pip install --no-build-isolation -e ".[dev]"
python -m pytest -v
```

CLI examples:
```powershell
token-ledger analyze --text "Please note that your task is to return JSON." --window 32768
token-ledger cache --prefix-tokens 8000 --price-in 3.0 --price-out 15.0
token-ledger pareto --vram 8.0 --ctx-len 8192 --calls-per-month 25000
```

### TypeScript SDK (`ts/`)
```powershell
cd ts
npm.cmd install
npm.cmd test
npm.cmd run build
```

```ts
import {
  analyzePromptBloat,
  evaluateContextRot,
  computeCacheEconomics,
  compressPrompt,
  solveParetoFrontier,
} from "token-ledger";

const rot = evaluateContextRot(16384, 32768, 0.2);
const cache = computeCacheEconomics(8000, 500, 400, 3.0, 15.0);
const pareto = solveParetoFrontier(undefined, { hostVramGib: 8.0, ctxLen: 8192 });
```

## License
MIT © 2026 Mehmet Akif Ürey
