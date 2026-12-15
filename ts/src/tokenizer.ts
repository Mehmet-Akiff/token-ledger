/** Deterministic offline heuristic/BPE-style tokenizer matching Python token_ledger.tokenizer. */

function isAsciiUpper(ch: string): boolean {
  const code = ch.charCodeAt(0);
  return code >= 65 && code <= 90;
}

function isAsciiLower(ch: string): boolean {
  const code = ch.charCodeAt(0);
  return code >= 97 && code <= 122;
}

function isAsciiAlpha(ch: string): boolean {
  return ch.length === 1 && (isAsciiUpper(ch) || isAsciiLower(ch));
}

function isAsciiDigit(ch: string): boolean {
  const code = ch.charCodeAt(0);
  return ch.length === 1 && code >= 48 && code <= 57;
}

function isSpaceOrTab(ch: string): boolean {
  return ch === " " || ch === "\t";
}

function isWhitespace(ch: string): boolean {
  return (
    ch === " " ||
    ch === "\t" ||
    ch === "\n" ||
    ch === "\r" ||
    ch === "\v" ||
    ch === "\f"
  );
}

export function splitCamelCase(word: string): string[] {
  if (!word) return [];
  const segments: string[] = [];
  let start = 0;
  const n = word.length;
  for (let i = 1; i < n; i++) {
    const prev = word[i - 1];
    const curr = word[i];
    const nxt = i + 1 < n ? word[i + 1] : "";
    if (isAsciiLower(prev) && isAsciiUpper(curr)) {
      segments.push(word.slice(start, i));
      start = i;
    } else if (isAsciiUpper(prev) && isAsciiUpper(curr) && nxt && isAsciiLower(nxt)) {
      segments.push(word.slice(start, i));
      start = i;
    }
  }
  segments.push(word.slice(start));
  return segments;
}

const REPEATABLE_SYMBOLS = new Set(["-", "=", "*", "#", "~", ".", "_"]);

export function tokenize(text: string): string[] {
  if (!text) return [];

  const chars = Array.from(text);
  const tokens: string[] = [];
  const n = chars.length;
  let i = 0;

  while (i < n) {
    const ch = chars[i];

    if (ch === "\r") {
      if (i + 1 < n && chars[i + 1] === "\n") {
        i += 2;
      } else {
        i += 1;
      }
      tokens.push("\n");
      continue;
    }

    if (ch === "\n") {
      i += 1;
      tokens.push("\n");
      continue;
    }

    if (isSpaceOrTab(ch)) {
      let j = i;
      while (j < n && isSpaceOrTab(chars[j])) {
        j += 1;
      }
      const runLen = j - i;
      if (runLen === 1 && ch === " " && j < n && !isWhitespace(chars[j])) {
        i = j;
        continue;
      }
      const run = chars.slice(i, j).join("");
      const chunkCount = Math.ceil(runLen / 4);
      for (let k = 0; k < chunkCount; k++) {
        tokens.push(run.slice(k * 4, (k + 1) * 4));
      }
      i = j;
      continue;
    }

    if (isWhitespace(ch)) {
      i += 1;
      tokens.push(ch);
      continue;
    }

    if (isAsciiAlpha(ch)) {
      let j = i;
      while (j < n && isAsciiAlpha(chars[j])) {
        j += 1;
      }
      const word = chars.slice(i, j).join("");
      for (const seg of splitCamelCase(word)) {
        const chunks = Math.max(1, Math.ceil(seg.length / 4));
        for (let k = 0; k < chunks; k++) {
          tokens.push(seg.slice(k * 4, (k + 1) * 4));
        }
      }
      i = j;
      continue;
    }

    if (isAsciiDigit(ch)) {
      let j = i;
      while (j < n && isAsciiDigit(chars[j])) {
        j += 1;
      }
      const run = chars.slice(i, j).join("");
      const chunks = Math.max(1, Math.ceil(run.length / 3));
      for (let k = 0; k < chunks; k++) {
        tokens.push(run.slice(k * 3, (k + 1) * 3));
      }
      i = j;
      continue;
    }

    const cp = ch.codePointAt(0) ?? 0;
    if (cp > 127) {
      let j = i;
      while (j < n && (chars[j].codePointAt(0) ?? 0) > 127 && !isWhitespace(chars[j])) {
        j += 1;
      }
      const runChars = chars.slice(i, j);
      const chunks = Math.max(1, Math.ceil(runChars.length / 2));
      for (let k = 0; k < chunks; k++) {
        tokens.push(runChars.slice(k * 2, (k + 1) * 2).join(""));
      }
      i = j;
      continue;
    }

    if (REPEATABLE_SYMBOLS.has(ch)) {
      let j = i;
      while (j < n && chars[j] === ch) {
        j += 1;
      }
      const runLen = j - i;
      if (runLen >= 2) {
        const run = chars.slice(i, j).join("");
        const chunks = Math.ceil(runLen / 3);
        for (let k = 0; k < chunks; k++) {
          tokens.push(run.slice(k * 3, (k + 1) * 3));
        }
        i = j;
        continue;
      }
    }

    tokens.push(ch);
    i += 1;
  }

  return tokens;
}

export function countTokens(text: string): number {
  return tokenize(text).length;
}

export function extractWordShinglesBase(text: string): string[] {
  const words: string[] = [];
  let buf: string[] = [];
  for (const ch of text) {
    const code = ch.codePointAt(0) ?? 0;
    const isWordChar =
      isAsciiAlpha(ch) ||
      isAsciiDigit(ch) ||
      (code > 127 && !isWhitespace(ch));
    if (isWordChar) {
      buf.push(ch.toLowerCase());
    } else if (buf.length > 0) {
      words.push(buf.join(""));
      buf = [];
    }
  }
  if (buf.length > 0) {
    words.push(buf.join(""));
  }
  return words;
}
