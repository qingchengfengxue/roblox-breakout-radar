// Roblox breakout radar -- offline, deterministic ranker for under-visited games.
// Reads every *.in file in MAKEFUN_INPUT_DIR and writes a matching *.out file
// into MAKEFUN_OUTPUT_DIR. No network, no dependencies, no randomness.
//
// Revision 2: deduplicate snapshot ids and harden every failure path so that
// malformed input always yields an empty ranked list rather than crashing.

import { readdirSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

// Logistic coefficients fitted on the 14 case-relative features below.
const WEIGHTS = [
  0.087263, 0.045389, 0.117437, -0.074520, 0.133645, 0.843510, 0.103735,
  0.153652, -0.004670, 0.007555, 0.055137, 0.420246, -0.493451, 0.158404,
];

const VISIT_CEILING = 25000;
const MAX_PICKS = 10;
const INVERTED = new Set([2, 7, 11]); // log_days, drawdown, resid

function finite(x) {
  const n = Number(x);
  return Number.isFinite(n) ? n : 0;
}

function logCount(x) {
  return Math.log(Math.max(0, finite(x)) + 1);
}

function logSeries(raw) {
  if (!Array.isArray(raw)) return [];
  return raw.map(logCount);
}

function meanOf(xs) {
  if (!xs.length) return 0;
  let s = 0;
  for (const x of xs) s += x;
  return s / xs.length;
}

function popStd(xs, m) {
  if (!xs.length) return 0;
  let s = 0;
  for (const x of xs) s += (x - m) * (x - m);
  return Math.sqrt(s / xs.length);
}

function normalId(value) {
  if (value === null || value === undefined) return null;
  const id = String(value);
  return id.length ? id : null;
}

function featureVector(g) {
  const visits = finite(g.visits);
  const favRate = finite(g.favorites) / (Math.max(0, visits) + 1);
  const session = finite(g.avg_session_min);
  const logDays = Math.log10(Math.max(0, finite(g.days_since_release)) + 1);
  const logVisits = Math.log10(Math.max(0, visits) + 1);

  const L = logSeries(g.daily_visits);
  const n = L.length;
  const last = n ? L[n - 1] : 0;
  const daysAgo = (k) => (n ? L[Math.max(0, n - 1 - k)] : 0);

  const g3 = last - daysAgo(3);
  const g7 = last - daysAgo(7);
  const g14 = last - daysAgo(14);
  const accel = g3 - g7 / 2;

  let peak = n ? L[0] : 0;
  let peakIndex = 0;
  for (let i = 1; i < n; i++) {
    if (L[i] > peak) {
      peak = L[i];
      peakIndex = i;
    }
  }
  const drawdown = last - peak;
  const pkidx = n > 1 ? peakIndex / (n - 1) : 0;

  const diffs = [];
  for (let i = 1; i < n; i++) diffs.push(L[i] - L[i - 1]);
  const tail = diffs.slice(-3);
  const up3 = tail.length ? tail.filter((d) => d > 0).length / tail.length : 0;
  const vol = popStd(diffs, meanOf(diffs));

  let slope = 0;
  let resid = 0;
  if (n >= 2) {
    const midX = (n - 1) / 2;
    const midY = meanOf(L);
    let cov = 0;
    let varX = 0;
    for (let i = 0; i < n; i++) {
      const dx = i - midX;
      cov += dx * (L[i] - midY);
      varX += dx * dx;
    }
    slope = varX ? cov / varX : 0;
    const intercept = midY - slope * midX;
    let sq = 0;
    for (let i = 0; i < n; i++) {
      const err = L[i] - (intercept + slope * i);
      sq += err * err;
    }
    resid = Math.sqrt(sq / n);
  }

  return [
    favRate, session, logDays, g3, g7, g14, accel, drawdown, pkidx, up3,
    slope, resid, vol, logVisits,
  ];
}

function regimePickCount(games) {
  const drifts = [];
  for (const g of games) {
    if (!(finite(g.visits) >= VISIT_CEILING)) continue;
    const L = logSeries(g.daily_visits);
    if (L.length < 2) continue;
    drifts.push(L[L.length - 1] - L[0]);
  }
  if (!drifts.length) return MAX_PICKS;
  drifts.sort((a, b) => a - b);
  const mid = Math.floor(drifts.length / 2);
  const drift = drifts.length % 2
    ? drifts[mid]
    : (drifts[mid - 1] + drifts[mid]) / 2;
  if (drift < -0.12) return 0;
  if (drift < 0.02) return 4;
  return MAX_PICKS;
}

function rankSnapshot(snapshot) {
  if (!snapshot || typeof snapshot !== 'object' || !Array.isArray(snapshot.games)) {
    return [];
  }

  // Keep only the first occurrence of each id so output can never repeat an id.
  const seen = new Set();
  const games = [];
  for (const g of snapshot.games) {
    if (!g || typeof g !== 'object') continue;
    const id = normalId(g.id);
    if (id === null || seen.has(id)) continue;
    seen.add(id);
    games.push(g);
  }

  const limit = regimePickCount(games);
  if (limit === 0) return [];
  const candidates = games.filter((g) => finite(g.visits) < VISIT_CEILING);
  if (!candidates.length) return [];

  const vectors = candidates.map(featureVector);
  const stats = WEIGHTS.map((_, j) => {
    const col = vectors.map((v) => v[j]);
    const m = meanOf(col);
    return { m, sd: popStd(col, m) };
  });

  const scored = candidates.map((g, i) => {
    let score = 0;
    for (let j = 0; j < WEIGHTS.length; j++) {
      let z = stats[j].sd < 1e-9 ? 0 : (vectors[i][j] - stats[j].m) / stats[j].sd;
      if (INVERTED.has(j)) z = -z;
      score += z * WEIGHTS[j];
    }
    const id = normalId(g.id);
    return { id, score: Number.isFinite(score) ? score : 0 };
  });

  scored.sort((a, b) => b.score - a.score || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  return scored.slice(0, Math.min(limit, MAX_PICKS)).map((x) => x.id);
}

function safeRank(snapshot) {
  try {
    const ranked = rankSnapshot(snapshot);
    return Array.isArray(ranked) ? ranked : [];
  } catch {
    return [];
  }
}

function main() {
  const inDir = process.env.MAKEFUN_INPUT_DIR;
  const outDir = process.env.MAKEFUN_OUTPUT_DIR;
  if (!inDir || !outDir) return;
  try {
    mkdirSync(outDir, { recursive: true });
  } catch {
    return;
  }

  let inputs;
  try {
    inputs = readdirSync(inDir).filter((f) => f.endsWith('.in')).sort();
  } catch {
    return;
  }

  for (const file of inputs) {
    const outPath = join(outDir, file.slice(0, -3) + '.out');
    let ranked = [];
    try {
      const snapshot = JSON.parse(readFileSync(join(inDir, file), 'utf8'));
      ranked = safeRank(snapshot);
    } catch {
      ranked = [];
    }
    try {
      writeFileSync(outPath, JSON.stringify({ ranked }));
    } catch {
      // An unwritable output simply leaves no answer for this case.
    }
  }
}

main();
