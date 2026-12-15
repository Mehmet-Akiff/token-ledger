/** Prompt bloat diagnostics and context-rot risk curve modeling. */

import { countTokens, extractWordShinglesBase } from "./tokenizer.js";

export const A_MID = 0.45;
export const GAMMA = 1.5;
export const W_D = 0.35;
export const K_D = 3.0;

export const BOILERPLATE_PHRASES: readonly string[] = [
  "please note that",
  "as an ai",
  "i want you to",
  "your task is to",
  "make sure to",
  "do not forget to",
  "it is important that",
  "keep in mind that",
  "be sure to",
  "in order to",
  "please ensure",
  "thank you in advance",
  "step by step",
  "as follows",
  "below is",
  "here is",
  "if you have any questions",
  "you must always",
];

export interface JsonSpan {
  start: number;
  end: number;
  raw: string;
  minified: string;
}

export interface BloatReport {
  total_tokens: number;
  redundancy_ratio: number;
  boilerplate_ratio: number;
  duplication_ratio: number;
  json_whitespace_waste_tokens: number;
  bloat_score: number;
}

export interface RotCurvePoint {
  position_u: number;
  recall: number;
}

export interface ContextRotReport {
  tokens_used: number;
  effective_window: number;
  window_fill: number;
  distractor_ratio: number;
  mean_recall: number;
  min_recall_mid: number;
  rot_risk: number;
  curve: RotCurvePoint[];
}

export function findJsonSpans(text: string): JsonSpan[] {
  const spans: JsonSpan[] = [];
  const n = text.length;
  let i = 0;

  while (i < n) {
    const ch = text[i];
    if (ch !== "{" && ch !== "[") {
      i += 1;
      continue;
    }

    let inString = false;
    let escaped = false;
    let depth = 0;
    let j = i;
    let foundEnd = -1;

    while (j < n) {
      const c = text[j];
      if (inString) {
        if (escaped) {
          escaped = false;
        } else if (c === "\\") {
          escaped = true;
        } else if (c === '"') {
          inString = false;
        }
      } else {
        if (c === '"') {
          inString = true;
        } else if (c === "{" || c === "[") {
          depth += 1;
        } else if (c === "}" || c === "]") {
          depth -= 1;
          if (depth === 0) {
            foundEnd = j + 1;
            break;
          }
        }
      }
      j += 1;
    }

    if (foundEnd !== -1) {
      const candidate = text.slice(i, foundEnd);
      try {
        const parsed: unknown = JSON.parse(candidate);
        if (parsed !== null && typeof parsed === "object") {
          const minified = JSON.stringify(parsed);
          spans.push({ start: i, end: foundEnd, raw: candidate, minified });
          i = foundEnd;
          continue;
        }
      } catch {
        // Not valid JSON; advance one character.
      }
    }

    i += 1;
  }

  return spans;
}

function normalizeLineForDup(line: string): string {
  return line.trim().toLowerCase().replace(/\s+/g, " ");
}

export function computeRedundancyRatio(text: string): number {
  const words = extractWordShinglesBase(text);
  if (words.length < 3) return 0.0;
  const totalGrams = words.length - 2;
  const seen = new Set<string>();
  for (let i = 0; i < totalGrams; i++) {
    seen.add(`${words[i]}\u0000${words[i + 1]}\u0000${words[i + 2]}`);
  }
  const ratio = 1.0 - seen.size / totalGrams;
  return Math.min(1.0, Math.max(0.0, ratio));
}

export function computeBoilerplateRatio(text: string, totalTokens?: number): number {
  const tokensTotal = totalTokens ?? countTokens(text);
  if (tokensTotal <= 0) return 0.0;

  const lower = text.toLowerCase();
  let matchedTokens = 0;
  const occupied: Array<[number, number]> = [];

  for (const phrase of BOILERPLATE_PHRASES) {
    let start = 0;
    while (true) {
      const idx = lower.indexOf(phrase, start);
      if (idx === -1) break;
      const end = idx + phrase.length;
      const overlaps = occupied.some(([s, e]) => !(end <= s || idx >= e));
      if (!overlaps) {
        occupied.push([idx, end]);
        matchedTokens += countTokens(text.slice(idx, end));
      }
      start = end;
    }
  }

  return Math.min(1.0, Math.max(0.0, matchedTokens / tokensTotal));
}

export function computeDuplicationRatio(text: string): number {
  const lines = text
    .split(/\r?\n/)
    .map((line) => normalizeLineForDup(line))
    .filter((line) => line.length > 0);

  if (lines.length >= 2) {
    const uniqueLines = new Set(lines).size;
    return Math.min(1.0, Math.max(0.0, (lines.length - uniqueLines) / lines.length));
  }

  if (lines.length === 1) {
    const sentences = lines[0]
      .split(/[.!?]+/)
      .map((s) => normalizeLineForDup(s))
      .filter((s) => s.length > 0);
    if (sentences.length >= 2) {
      const uniqueSent = new Set(sentences).size;
      return Math.min(1.0, Math.max(0.0, (sentences.length - uniqueSent) / sentences.length));
    }
  }

  return 0.0;
}

export function computeJsonWhitespaceWaste(text: string): number {
  let waste = 0;
  for (const span of findJsonSpans(text)) {
    const diff = countTokens(span.raw) - countTokens(span.minified);
    if (diff > 0) waste += diff;
  }
  return waste;
}

export function analyzePromptBloat(text: string): BloatReport {
  const totalTokens = countTokens(text);
  const redundancy = computeRedundancyRatio(text);
  const boilerplate = computeBoilerplateRatio(text, totalTokens);
  const duplication = computeDuplicationRatio(text);
  const jsonWaste = computeJsonWhitespaceWaste(text);

  const jsonWasteRatio = Math.min(1.0, jsonWaste / Math.max(1, totalTokens));
  let bloatScore =
    100.0 *
    (0.35 * redundancy +
      0.30 * duplication +
      0.20 * boilerplate +
      0.15 * jsonWasteRatio);
  bloatScore = Math.min(100.0, Math.max(0.0, bloatScore));

  return {
    total_tokens: totalTokens,
    redundancy_ratio: redundancy,
    boilerplate_ratio: boilerplate,
    duplication_ratio: duplication,
    json_whitespace_waste_tokens: jsonWaste,
    bloat_score: bloatScore,
  };
}

export function recallAtPosition(
  positionU: number,
  windowFill: number,
  aMid = A_MID,
  gamma = GAMMA
): number {
  const u = Math.min(1.0, Math.max(0.0, positionU));
  const f = Math.min(1.0, Math.max(0.0, windowFill));
  const val = 1.0 - aMid * 4.0 * u * (1.0 - u) * Math.pow(f, gamma);
  return Math.min(1.0, Math.max(0.0, val));
}

export interface ContextRotOptions {
  aMid?: number;
  gamma?: number;
  wD?: number;
  kD?: number;
  curveSteps?: number;
}

export function evaluateContextRot(
  tokensUsed: number,
  effectiveWindow: number,
  distractorRatio = 0.0,
  options: ContextRotOptions = {}
): ContextRotReport {
  if (effectiveWindow <= 0) {
    throw new Error("effectiveWindow must be positive");
  }
  if (tokensUsed < 0) {
    throw new Error("tokensUsed must be non-negative");
  }
  const aMid = options.aMid ?? A_MID;
  const gamma = options.gamma ?? GAMMA;
  const wD = options.wD ?? W_D;
  const kD = options.kD ?? K_D;
  const curveSteps = options.curveSteps ?? 21;
  if (curveSteps < 2) {
    throw new Error("curveSteps must be at least 2");
  }

  const f = Math.min(1.0, Math.max(0.0, tokensUsed / effectiveWindow));
  const rho = Math.min(1.0, Math.max(0.0, distractorRatio));

  const meanRecall = Math.min(
    1.0,
    Math.max(0.0, 1.0 - (2.0 / 3.0) * aMid * Math.pow(f, gamma))
  );
  const minRecallMid = recallAtPosition(0.5, f, aMid, gamma);

  const rotRaw = 1.0 - meanRecall + wD * (1.0 - Math.exp(-kD * rho));
  const rotRisk = Math.min(1.0, Math.max(0.0, rotRaw));

  const curve: RotCurvePoint[] = [];
  for (let idx = 0; idx < curveSteps; idx++) {
    const u = idx / (curveSteps - 1);
    curve.push({
      position_u: u,
      recall: recallAtPosition(u, f, aMid, gamma),
    });
  }

  return {
    tokens_used: tokensUsed,
    effective_window: effectiveWindow,
    window_fill: f,
    distractor_ratio: rho,
    mean_recall: meanRecall,
    min_recall_mid: minRecallMid,
    rot_risk: rotRisk,
    curve,
  };
}
