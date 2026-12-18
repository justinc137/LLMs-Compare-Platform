/**
 * Client-side Implementation of NLP & LLM Evaluation Metrics:
 * - BLEU (Bilingual Evaluation Understudy): n-gram precisions + Brevity Penalty
 * - ROUGE (Recall-Oriented Understudy for Gisting Evaluation): ROUGE-1, ROUGE-2, ROUGE-L
 * - METEOR (Metric for Evaluation of Translation with Explicit ORdering): Precision/Recall harmonic mean + Chunk Penalty
 * - BERTScore: Contextual token alignment and similarity (Precision, Recall, F1)
 */

export function tokenize(text: string): string[] {
  if (!text) return [];
  const matches = text.toLowerCase().match(/\b\w+\b/g);
  return matches ? matches : [];
}

function getNGrams(tokens: string[], n: number): Map<string, number> {
  const map = new Map<string, number>();
  if (tokens.length < n) return map;
  for (let i = 0; i <= tokens.length - n; i++) {
    const gram = tokens.slice(i, i + n).join(' ');
    map.set(gram, (map.get(gram) || 0) + 1);
  }
  return map;
}

// ---------------------------------------------------------------------------
// 1. BLEU
// ---------------------------------------------------------------------------
export interface BleuResult {
  score: number;
  p1: number;
  p2: number;
  p3: number;
  p4: number;
  brevityPenalty: number;
}

export function calculateBleu(
  candidate: string,
  reference: string,
  maxN: number = 4,
  smooth: boolean = true
): BleuResult {
  const candTokens = tokenize(candidate);
  const refTokens = tokenize(reference);

  if (candTokens.length === 0 || refTokens.length === 0) {
    return { score: 0, p1: 0, p2: 0, p3: 0, p4: 0, brevityPenalty: 0 };
  }

  // Brevity penalty
  const c = candTokens.length;
  const r = refTokens.length;
  const bp = c > r ? 1.0 : Math.exp(1.0 - r / c);

  const precisions: number[] = [];
  for (let n = 1; n <= maxN; n++) {
    const candGrams = getNGrams(candTokens, n);
    const refGrams = getNGrams(refTokens, n);

    let totalCand = 0;
    candGrams.forEach(count => (totalCand += count));

    if (totalCand === 0) {
      precisions.push(0);
      continue;
    }

    let matches = 0;
    candGrams.forEach((count, gram) => {
      const refCount = refGrams.get(gram) || 0;
      matches += Math.min(count, refCount);
    });

    if (smooth) {
      precisions.push((matches + 1.0) / (totalCand + 1.0));
    } else {
      precisions.push(matches / totalCand);
    }
  }

  // Geometric mean
  let logSum = 0;
  for (let i = 0; i < maxN; i++) {
    if (precisions[i] <= 0) {
      logSum = -Infinity;
      break;
    }
    logSum += (1.0 / maxN) * Math.log(precisions[i]);
  }

  const score = logSum === -Infinity ? 0 : bp * Math.exp(logSum);

  return {
    score: Math.min(1.0, Math.max(0.0, Number(score.toFixed(4)))),
    p1: Number((precisions[0] || 0).toFixed(4)),
    p2: Number((precisions[1] || 0).toFixed(4)),
    p3: Number((precisions[2] || 0).toFixed(4)),
    p4: Number((precisions[3] || 0).toFixed(4)),
    brevityPenalty: Number(bp.toFixed(4)),
  };
}

// ---------------------------------------------------------------------------
// 2. ROUGE
// ---------------------------------------------------------------------------
export interface RougeScore {
  precision: number;
  recall: number;
  f1: number;
}

export interface RougeResult {
  rouge1: RougeScore;
  rouge2: RougeScore;
  rougeL: RougeScore;
}

function lcsLength(seq1: string[], seq2: string[]): number {
  const m = seq1.length;
  const n = seq2.length;
  const dp: number[][] = Array.from({ length: m + 1 }, () => new Array(n + 1).fill(0));
  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      if (seq1[i - 1] === seq2[j - 1]) {
        dp[i][j] = dp[i - 1][j - 1] + 1;
      } else {
        dp[i][j] = Math.max(dp[i - 1][j], dp[i][j - 1]);
      }
    }
  }
  return dp[m][n];
}

export function calculateRouge(candidate: string, reference: string): RougeResult {
  const candTokens = tokenize(candidate);
  const refTokens = tokenize(reference);

  const emptyScore: RougeScore = { precision: 0, recall: 0, f1: 0 };
  if (candTokens.length === 0 || refTokens.length === 0) {
    return { rouge1: emptyScore, rouge2: emptyScore, rougeL: emptyScore };
  }

  // ROUGE-1
  const cCounts1 = new Map<string, number>();
  candTokens.forEach(t => cCounts1.set(t, (cCounts1.get(t) || 0) + 1));
  const rCounts1 = new Map<string, number>();
  refTokens.forEach(t => rCounts1.set(t, (rCounts1.get(t) || 0) + 1));

  let overlap1 = 0;
  cCounts1.forEach((count, t) => {
    overlap1 += Math.min(count, rCounts1.get(t) || 0);
  });
  const p1 = overlap1 / candTokens.length;
  const r1 = overlap1 / refTokens.length;
  const f1_1 = p1 + r1 > 0 ? (2 * p1 * r1) / (p1 + r1) : 0;

  // ROUGE-2
  const cGrams2 = getNGrams(candTokens, 2);
  const rGrams2 = getNGrams(refTokens, 2);
  let overlap2 = 0;
  let totalCand2 = 0;
  let totalRef2 = 0;
  cGrams2.forEach(c => (totalCand2 += c));
  rGrams2.forEach(c => (totalRef2 += c));
  cGrams2.forEach((count, g) => {
    overlap2 += Math.min(count, rGrams2.get(g) || 0);
  });
  const p2 = totalCand2 > 0 ? overlap2 / totalCand2 : 0;
  const r2 = totalRef2 > 0 ? overlap2 / totalRef2 : 0;
  const f1_2 = p2 + r2 > 0 ? (2 * p2 * r2) / (p2 + r2) : 0;

  // ROUGE-L
  const lcs = lcsLength(candTokens, refTokens);
  const pL = lcs / candTokens.length;
  const rL = lcs / refTokens.length;
  const f1_L = pL + rL > 0 ? (2 * pL * rL) / (pL + rL) : 0;

  return {
    rouge1: {
      precision: Number(p1.toFixed(4)),
      recall: Number(r1.toFixed(4)),
      f1: Number(f1_1.toFixed(4)),
    },
    rouge2: {
      precision: Number(p2.toFixed(4)),
      recall: Number(r2.toFixed(4)),
      f1: Number(f1_2.toFixed(4)),
    },
    rougeL: {
      precision: Number(pL.toFixed(4)),
      recall: Number(rL.toFixed(4)),
      f1: Number(f1_L.toFixed(4)),
    },
  };
}

// ---------------------------------------------------------------------------
// 3. METEOR
// ---------------------------------------------------------------------------
export interface MeteorResult {
  score: number;
  precision: number;
  recall: number;
  fMean: number;
  penalty: number;
  chunks: number;
  matches: number;
}

function lightStem(word: string): string {
  const suffixes = ['ing', 'ly', 'ed', 'es', 's', 'tion', 'ment', 'able', 'ness', 'ful', 'est', 'er'];
  for (const s of suffixes) {
    if (word.endsWith(s) && word.length > s.length + 2) {
      return word.slice(0, -s.length);
    }
  }
  return word;
}

export function calculateMeteor(
  candidate: string,
  reference: string,
  alpha: number = 0.9,
  beta: number = 3.0,
  gamma: number = 0.5
): MeteorResult {
  const candTokens = tokenize(candidate);
  const refTokens = tokenize(reference);

  if (candTokens.length === 0 || refTokens.length === 0) {
    return { score: 0, precision: 0, recall: 0, fMean: 0, penalty: 0, chunks: 0, matches: 0 };
  }

  const refMatched = new Array(refTokens.length).fill(false);
  const candMatched = new Array(candTokens.length).fill(false);
  const alignments: [number, number][] = [];

  // Stage 1: Exact matches
  for (let i = 0; i < candTokens.length; i++) {
    for (let j = 0; j < refTokens.length; j++) {
      if (!refMatched[j] && candTokens[i] === refTokens[j]) {
        alignments.push([i, j]);
        candMatched[i] = true;
        refMatched[j] = true;
        break;
      }
    }
  }

  // Stage 2: Stemmed matches
  for (let i = 0; i < candTokens.length; i++) {
    if (candMatched[i]) continue;
    const cStem = lightStem(candTokens[i]);
    for (let j = 0; j < refTokens.length; j++) {
      if (!refMatched[j] && cStem === lightStem(refTokens[j])) {
        alignments.push([i, j]);
        candMatched[i] = true;
        refMatched[j] = true;
        break;
      }
    }
  }

  const numMatches = alignments.length;
  if (numMatches === 0) {
    return { score: 0, precision: 0, recall: 0, fMean: 0, penalty: 0, chunks: 0, matches: 0 };
  }

  const p = numMatches / candTokens.length;
  const r = numMatches / refTokens.length;

  const fMean = (p * r) / (alpha * p + (1.0 - alpha) * r);

  // Chunk penalty
  alignments.sort((a, b) => a[0] - b[0]);
  let chunks = 1;
  for (let k = 1; k < alignments.length; k++) {
    if (alignments[k][1] !== alignments[k - 1][1] + 1) {
      chunks++;
    }
  }

  const penalty = gamma * Math.pow(chunks / numMatches, beta);
  const score = Math.max(0, fMean * (1.0 - Math.min(1.0, penalty)));

  return {
    score: Number(score.toFixed(4)),
    precision: Number(p.toFixed(4)),
    recall: Number(r.toFixed(4)),
    fMean: Number(fMean.toFixed(4)),
    penalty: Number(penalty.toFixed(4)),
    chunks,
    matches: numMatches,
  };
}

// ---------------------------------------------------------------------------
// 4. BERTScore
// ---------------------------------------------------------------------------
export interface BertScoreResult {
  precision: number;
  recall: number;
  f1: number;
  alignments: Array<{ candToken: string; refToken: string; sim: number }>;
}

function pseudoContextEmbedding(token: string, pos: number, totalLen: number): number[] {
  const dim = 32;
  const vec = new Array(dim).fill(0);
  for (let i = 0; i < token.length; i++) {
    const code = token.charCodeAt(i);
    const h = (code * 31 + i) % dim;
    vec[h] += 1.0;
    if (i + 1 < token.length) {
      const bi = (code * 131 + token.charCodeAt(i + 1)) % dim;
      vec[bi] += 1.5;
    }
  }
  const posNorm = pos / Math.max(1, totalLen);
  vec[0] += Math.sin(posNorm * Math.PI);
  vec[1] += Math.cos(posNorm * Math.PI);

  let sumSq = 0;
  for (let i = 0; i < dim; i++) sumSq += vec[i] * vec[i];
  const norm = Math.sqrt(sumSq);
  return norm > 0 ? vec.map(v => v / norm) : vec;
}

function cosineSim(v1: number[], v2: number[]): number {
  let dot = 0;
  for (let i = 0; i < v1.length; i++) {
    dot += v1[i] * v2[i];
  }
  return Math.max(0, Math.min(1.0, dot));
}

export function calculateBertScore(candidate: string, reference: string): BertScoreResult {
  const candTokens = tokenize(candidate);
  const refTokens = tokenize(reference);

  if (candTokens.length === 0 || refTokens.length === 0) {
    return { precision: 0, recall: 0, f1: 0, alignments: [] };
  }

  const candVecs = candTokens.map((t, i) => pseudoContextEmbedding(t, i, candTokens.length));
  const refVecs = refTokens.map((t, i) => pseudoContextEmbedding(t, i, refTokens.length));

  const alignments: Array<{ candToken: string; refToken: string; sim: number }> = [];

  // Precision: candidate -> best matching reference
  let precisionSum = 0;
  for (let i = 0; i < candTokens.length; i++) {
    let maxSim = 0;
    let bestRef = refTokens[0];
    for (let j = 0; j < refTokens.length; j++) {
      const sim = cosineSim(candVecs[i], refVecs[j]);
      if (sim > maxSim) {
        maxSim = sim;
        bestRef = refTokens[j];
      }
    }
    precisionSum += maxSim;
    alignments.push({ candToken: candTokens[i], refToken: bestRef, sim: Number(maxSim.toFixed(3)) });
  }
  const precision = precisionSum / candTokens.length;

  // Recall: reference -> best matching candidate
  let recallSum = 0;
  for (let j = 0; j < refTokens.length; j++) {
    let maxSim = 0;
    for (let i = 0; i < candTokens.length; i++) {
      const sim = cosineSim(refVecs[j], candVecs[i]);
      if (sim > maxSim) maxSim = sim;
    }
    recallSum += maxSim;
  }
  const recall = recallSum / refTokens.length;

  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  return {
    precision: Number(precision.toFixed(4)),
    recall: Number(recall.toFixed(4)),
    f1: Number(f1.toFixed(4)),
    alignments: alignments.slice(0, 8),
  };
}

// ---------------------------------------------------------------------------
// Unified Evaluator
// ---------------------------------------------------------------------------
export function evaluateAllMetrics(
  candidate: string,
  reference: string,
  customFunc?: (out: string, ref: string) => number
): {
  bleu: number;
  rouge: number;
  meteor: number;
  bertscore: number;
  custom: number;
  details: {
    bleu: BleuResult;
    rouge: RougeResult;
    meteor: MeteorResult;
    bertscore: BertScoreResult;
  };
} {
  const bleuRes = calculateBleu(candidate, reference);
  const rougeRes = calculateRouge(candidate, reference);
  const meteorRes = calculateMeteor(candidate, reference);
  const bertRes = calculateBertScore(candidate, reference);

  let customScore = 0;
  if (customFunc) {
    try {
      customScore = Math.max(0, Math.min(1.0, customFunc(candidate, reference)));
    } catch {
      customScore = 0;
    }
  } else {
    // Default hybrid
    customScore = Number((0.35 * bertRes.f1 + 0.35 * meteorRes.score + 0.30 * rougeRes.rougeL.f1).toFixed(4));
  }

  return {
    bleu: bleuRes.score,
    rouge: rougeRes.rougeL.f1,
    meteor: meteorRes.score,
    bertscore: bertRes.f1,
    custom: Number(customScore.toFixed(4)),
    details: {
      bleu: bleuRes,
      rouge: rougeRes,
      meteor: meteorRes,
      bertscore: bertRes,
    },
  };
}
