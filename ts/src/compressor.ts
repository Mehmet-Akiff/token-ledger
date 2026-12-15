/** Lossless prompt and schema compression passes with token monotonicity guarantees. */

import { findJsonSpans } from "./analyzer.js";
import { countTokens } from "./tokenizer.js";

const STRUCTURAL_LINES = new Set([
  "{",
  "}",
  "[",
  "]",
  "},",
  "],",
  "---",
  "===",
  "```",
]);

export interface CompressionPassResult {
  name: string;
  before_tokens: number;
  after_tokens: number;
  saved_tokens: number;
  applied: boolean;
}

export interface CompressionReport {
  original_tokens: number;
  compressed_tokens: number;
  saved_tokens: number;
  compression_ratio: number;
  passes: CompressionPassResult[];
  compressed_text: string;
}

function splitLinesKeepEnds(text: string): string[] {
  if (!text) return [];
  const matches = text.match(/[^\n]*\n|[^\n]+/g);
  return matches ?? [];
}

function splitFencedSegments(text: string): Array<[boolean, string]> {
  const lines = splitLinesKeepEnds(text);
  const segments: Array<[boolean, string]> = [];
  let buf: string[] = [];
  let inFence = false;

  for (const line of lines) {
    const stripped = line.trimStart();
    if (stripped.startsWith("```")) {
      if (!inFence) {
        if (buf.length > 0) {
          segments.push([false, buf.join("")]);
          buf = [];
        }
        inFence = true;
        buf.push(line);
      } else {
        buf.push(line);
        segments.push([true, buf.join("")]);
        buf = [];
        inFence = false;
      }
    } else {
      buf.push(line);
    }
  }

  if (buf.length > 0) {
    segments.push([inFence, buf.join("")]);
  }

  return segments;
}

export function normalizeWhitespace(text: string): string {
  if (!text) return text;

  const outParts: string[] = [];
  for (const [isFenced, seg] of splitFencedSegments(text)) {
    if (isFenced) {
      outParts.push(seg);
      continue;
    }

    const normalized = seg.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
    const cleanedLines = normalized.split("\n").map((line) => {
      const trimmedEnd = line.replace(/[ \t]+$/g, "");
      const leadingMatch = trimmedEnd.match(/^[ \t]*/);
      const leading = leadingMatch ? leadingMatch[0] : "";
      const body = trimmedEnd.slice(leading.length).replace(/[ \t]{2,}/g, " ");
      return leading + body;
    });

    const joined = cleanedLines.join("\n").replace(/\n{3,}/g, "\n\n");
    outParts.push(joined);
  }

  let candidate = outParts.join("");
  if (text.trim().length > 0) {
    candidate = candidate.replace(/^\n+|\n+$/g, "");
  }
  if (text.endsWith("\n") && candidate.length > 0 && !candidate.endsWith("\n")) {
    candidate += "\n";
  }
  return countTokens(candidate) <= countTokens(text) ? candidate : text;
}

export function minifyJsonBlocks(text: string): string {
  const spans = findJsonSpans(text);
  if (spans.length === 0) return text;

  const parts: string[] = [];
  let cursor = 0;
  for (const span of spans) {
    parts.push(text.slice(cursor, span.start));
    if (countTokens(span.minified) <= countTokens(span.raw)) {
      parts.push(span.minified);
    } else {
      parts.push(span.raw);
    }
    cursor = span.end;
  }
  parts.push(text.slice(cursor));
  const candidate = parts.join("");
  return countTokens(candidate) <= countTokens(text) ? candidate : text;
}

export function deduplicateInstructions(text: string): string {
  if (!text) return text;

  const seen = new Set<string>();
  const outParts: string[] = [];

  for (const [isFenced, seg] of splitFencedSegments(text)) {
    if (isFenced) {
      outParts.push(seg);
      continue;
    }

    const lines = splitLinesKeepEnds(seg);
    const kept: string[] = [];
    for (const line of lines) {
      const rawNoNl = line.replace(/\r?\n$/, "");
      const norm = rawNoNl.trim().toLowerCase().replace(/\s+/g, " ");
      if (!norm || STRUCTURAL_LINES.has(norm)) {
        kept.push(line);
        continue;
      }
      if (seen.has(norm)) {
        continue;
      }
      seen.add(norm);
      kept.push(line);
    }
    outParts.push(kept.join(""));
  }

  const candidate = outParts.join("");
  return countTokens(candidate) <= countTokens(text) ? candidate : text;
}

function isPlainObject(val: unknown): val is Record<string, unknown> {
  return typeof val === "object" && val !== null && !Array.isArray(val);
}

function canonicalize(node: unknown): unknown {
  if (Array.isArray(node)) {
    return node.map((item) => canonicalize(item));
  }
  if (isPlainObject(node)) {
    const out: Record<string, unknown> = {};
    for (const k of Object.keys(node).sort()) {
      out[k] = canonicalize(node[k]);
    }
    return out;
  }
  return node;
}

function canonicalJson(obj: unknown): string {
  return JSON.stringify(canonicalize(obj));
}

function compactJson(obj: unknown): string {
  return JSON.stringify(obj);
}

function deepClone<T>(obj: T): T {
  return JSON.parse(JSON.stringify(obj)) as T;
}

export function foldJsonSchemaObject(
  schemaObj: Record<string, unknown>
): Record<string, unknown> {
  if (!isPlainObject(schemaObj)) return schemaObj;

  let working = deepClone(schemaObj);
  const baseTokens = countTokens(compactJson(working));

  const counts = new Map<string, number>();
  const samples = new Map<string, Record<string, unknown>>();
  const order: string[] = [];

  const visit = (node: unknown, isRoot: boolean, inDefs: boolean): void => {
    if (isPlainObject(node)) {
      const keys = Object.keys(node);
      if (!isRoot && !inDefs && !("$ref" in node) && keys.length >= 2) {
        const key = canonicalJson(node);
        if (key.length >= 32) {
          if (!counts.has(key)) {
            counts.set(key, 0);
            samples.set(key, node);
            order.push(key);
          }
          counts.set(key, (counts.get(key) ?? 0) + 1);
        }
      }
      for (const [k, v] of Object.entries(node)) {
        visit(v, false, inDefs || (isRoot && (k === "$defs" || k === "definitions")));
      }
    } else if (Array.isArray(node)) {
      for (const item of node) {
        visit(item, false, inDefs);
      }
    }
  };

  visit(working, true, false);

  const repeatedKeys = order.filter((k) => (counts.get(k) ?? 0) >= 2);
  if (repeatedKeys.length === 0) return working;

  let existingDefs: Record<string, unknown> = isPlainObject(working.$defs)
    ? working.$defs
    : {};
  let defIdx = 1;

  const nextDefName = (): string => {
    while (`SchemaDef${defIdx}` in existingDefs) {
      defIdx += 1;
    }
    const name = `SchemaDef${defIdx}`;
    defIdx += 1;
    return name;
  };

  for (const targetKey of repeatedKeys) {
    let currentMatches = 0;

    const countCurr = (node: unknown, isRoot: boolean, inDefs: boolean): void => {
      if (isPlainObject(node)) {
        if (
          !isRoot &&
          !inDefs &&
          !("$ref" in node) &&
          canonicalJson(node) === targetKey
        ) {
          currentMatches += 1;
          return;
        }
        for (const [k, v] of Object.entries(node)) {
          countCurr(v, false, inDefs || (isRoot && (k === "$defs" || k === "definitions")));
        }
      } else if (Array.isArray(node)) {
        for (const item of node) {
          countCurr(item, false, inDefs);
        }
      }
    };

    countCurr(working, true, false);
    if (currentMatches < 2) continue;

    const defName = nextDefName();
    const refObj = { $ref: `#/$defs/${defName}` };

    const replaceNode = (node: unknown, isRoot: boolean, inDefs: boolean): unknown => {
      if (isPlainObject(node)) {
        if (
          !isRoot &&
          !inDefs &&
          !("$ref" in node) &&
          canonicalJson(node) === targetKey
        ) {
          return { ...refObj };
        }
        const out: Record<string, unknown> = {};
        for (const [k, v] of Object.entries(node)) {
          out[k] = replaceNode(
            v,
            false,
            inDefs || (isRoot && (k === "$defs" || k === "definitions"))
          );
        }
        return out;
      }
      if (Array.isArray(node)) {
        return node.map((item) => replaceNode(item, false, inDefs));
      }
      return node;
    };

    const trial = replaceNode(deepClone(working), true, false) as Record<string, unknown>;
    const defsDict: Record<string, unknown> = isPlainObject(trial.$defs)
      ? { ...trial.$defs }
      : {};
    defsDict[defName] = deepClone(samples.get(targetKey)!);
    trial.$defs = defsDict;

    const prevTokens = countTokens(compactJson(working));
    const trialTokens = countTokens(compactJson(trial));
    if (trialTokens < prevTokens) {
      working = trial;
      existingDefs = defsDict;
    }
  }

  if (countTokens(compactJson(working)) >= baseTokens) {
    return schemaObj;
  }
  return working;
}

export function foldRepeatedSchemas(text: string): string {
  const spans = findJsonSpans(text);
  if (spans.length === 0) return text;

  const parts: string[] = [];
  let cursor = 0;
  for (const span of spans) {
    parts.push(text.slice(cursor, span.start));
    try {
      const parsed: unknown = JSON.parse(span.raw);
      if (isPlainObject(parsed)) {
        const folded = foldJsonSchemaObject(parsed);
        const foldedStr = compactJson(folded);
        if (countTokens(foldedStr) < countTokens(span.raw)) {
          parts.push(foldedStr);
        } else {
          parts.push(span.raw);
        }
      } else {
        parts.push(span.raw);
      }
    } catch {
      parts.push(span.raw);
    }
    cursor = span.end;
  }
  parts.push(text.slice(cursor));
  const candidate = parts.join("");
  return countTokens(candidate) <= countTokens(text) ? candidate : text;
}

export function compressPrompt(text: string): CompressionReport {
  const originalTokens = countTokens(text);
  let current = text;
  const passes: CompressionPassResult[] = [];

  const pipeline: Array<[string, (input: string) => string]> = [
    ["normalize_whitespace", normalizeWhitespace],
    ["minify_json_blocks", minifyJsonBlocks],
    ["deduplicate_instructions", deduplicateInstructions],
    ["fold_repeated_schemas", foldRepeatedSchemas],
  ];

  for (const [name, fn] of pipeline) {
    const before = countTokens(current);
    const nextText = fn(current);
    let after = countTokens(nextText);
    let applied = false;
    if (after <= before) {
      applied = nextText !== current;
      current = nextText;
    } else {
      after = before;
    }
    passes.push({
      name,
      before_tokens: before,
      after_tokens: after,
      saved_tokens: before - after,
      applied,
    });
  }

  const compressedTokens = countTokens(current);
  const savedTokens = originalTokens - compressedTokens;
  const ratio = originalTokens > 0 ? savedTokens / originalTokens : 0.0;

  return {
    original_tokens: originalTokens,
    compressed_tokens: compressedTokens,
    saved_tokens: savedTokens,
    compression_ratio: ratio,
    passes,
    compressed_text: current,
  };
}
