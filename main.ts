// Offline Roblox breakout ranker for the make.fun undervisited-radar task.
// Runs on Node 22 with no third-party packages and no network access.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { basename, join } from 'node:path';
import { pathToFileURL } from 'node:url';

export const FEATURE_NAMES = [
  'fav_rate', 'session', 'log_days', 'g3', 'g7', 'g14', 'accel',
  'drawdown', 'pkidx', 'up3', 'slope', 'resid', 'vol', 'log_visits',
] as const;

// Sign convention: these signals are harmful when large, so their z-scores
// are mirrored before the linear score is applied.
const INVERTED = new Set([2, 7, 11]);

// Logistic coefficients learned from the written feature specification.
export const WEIGHTS: number[] = [
  0.087263, 0.045389, 0.117437, -0.074520, 0.133645, 0.843510, 0.103735,
  0.153652, -0.004670, 0.007555, 0.055137, 0.420246, -0.493451, 0.158404,
];

function num(value: unknown): number {
  const n = Number(value);
  return Number.isFinite(n) ? n : 0;
}

function nonneg(value: unknown): number {
  return Math.max(0, num(value));
}

/** Build the fourteen raw signals for one game snapshot row. */
export function featureVector(game: any): number[] {
  const raw = Array.isArray(game?.daily_visits) ? game.daily_visits : [];
  const dv = raw.map((x: unknown) => nonneg(x));
  const n = dv.length;
  const logs = dv.map((v: number) => Math.log(v + 1));
  const lastLog = n > 0 ? logs[n - 1] : 0;

  // k days before the final observation; clamp to the window's first day.
  const back = (k: number): number => {
    const i = n - 1 - k;
    return i >= 0 ? logs[i] : (n > 0 ? logs[0] : 0);
  };
  const g3 = n > 0 ? lastLog - back(3) : 0;
  const g7 = n > 0 ? lastLog - back(7) : 0;
  const g14 = n > 0 ? lastLog - back(13) : 0;
  const accel = g3 - g7 / 2;

  // Daily log returns. vol is the POPULATION standard deviation: subtract
  // the mean of the diffs first, then divide by the number of diffs.
  const rets: number[] = [];
  for (let i = 1; i < n; i++) rets.push(logs[i] - logs[i - 1]);
  const meanRet = rets.length > 0 ? rets.reduce((a, b) => a + b, 0) / rets.length : 0;
  let squared = 0;
  for (const r of rets) squared += (r - meanRet) * (r - meanRet);
  const vol = rets.length > 0 ? Math.sqrt(squared / rets.length) : 0;

  const tail = rets.slice(-3);
  const up3 = tail.length > 0 ? tail.filter((r) => r > 0).length / tail.length : 0;

  // Ordinary least squares on log(daily_visits + 1) against the day index.
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (let i = 0; i < n; i++) {
    sx += i; sy += logs[i]; sxx += i * i; sxy += i * logs[i];
  }
  const den = n * sxx - sx * sx;
  const slope = den > 0 ? (n * sxy - sx * sy) / den : 0;
  const intercept = n > 0 ? (sy - slope * sx) / n : 0;
  let err = 0;
  for (let i = 0; i < n; i++) err += (logs[i] - (intercept + slope * i)) ** 2;
  const resid = n > 0 ? Math.sqrt(err / n) : 0;

  const peak = n > 0 ? Math.max(...dv) : 0;
  const drawdown = Math.log((n > 0 ? dv[n - 1] : 0) + 1) - Math.log(peak + 1);
  const peakIdx = dv.indexOf(peak);
  const pkidx = n > 1 ? peakIdx / (n - 1) : 0;

  const visits = nonneg(game?.visits);
  const favorites = nonneg(game?.favorites);
  return [
    favorites / (visits + 1),
    nonneg(game?.avg_session_min),
    Math.log10(nonneg(game?.days_since_release) + 1),
    g3, g7, g14, accel,
    drawdown, pkidx, up3, slope, resid, vol,
    Math.log10(visits + 1),
  ];
}

/** Case-relative, sign-oriented z-scores for every candidate in a snapshot. */
export function caseFeatures(games: any[]): number[][] {
  const vectors = games.map(featureVector);
  const count = vectors.length;
  if (count === 0) return [];
  const means = new Array(FEATURE_NAMES.length).fill(0);
  for (const v of vectors) for (let j = 0; j < means.length; j++) means[j] += v[j] / count;
  const stds = new Array(FEATURE_NAMES.length).fill(0);
  for (const v of vectors) {
    for (let j = 0; j < stds.length; j++) stds[j] += (v[j] - means[j]) ** 2 / count;
  }
  return vectors.map((v) => v.map((x, j) => {
    const sd = Math.sqrt(stds[j]);
    const z = sd > 1e-9 ? (x - means[j]) / sd : 0;
    return INVERTED.has(j) ? -z : z;
  }));
}

/** Estimate a 13-day drift from established (>=25k visits) games. */
export function driftOf(snapshot: any): number {
  const games = Array.isArray(snapshot?.games) ? snapshot.games : [];
  const values: number[] = [];
  for (const g of games) {
    if (num(g?.visits) < 25000) continue;
    const dv = (Array.isArray(g?.daily_visits) ? g.daily_visits : []).map(nonneg);
    if (dv.length < 2) continue;
    const span = dv.length - 1;
    const growth = Math.log(dv[dv.length - 1] + 1) - Math.log(dv[0] + 1);
    values.push(growth * 13 / span); // normalize to the canonical 14-day window
  }
  if (values.length === 0) return 0;
  values.sort((a, b) => a - b);
  const mid = values.length >> 1;
  return values.length % 2 === 1 ? values[mid] : (values[mid - 1] + values[mid]) / 2;
}

/** Pick count implied by the platform regime. */
export function picksForDrift(drift: number): number {
  if (drift < -0.12) return 0;
  if (drift < 0.02) return 4;
  return 10;
}

/** Score every candidate case-relatively, then order by logistic score. */
export function solve(snapshot: any, weights: number[] = WEIGHTS): string[] {
  try {
    const games = Array.isArray(snapshot?.games) ? snapshot.games : [];
    const candidates = games.filter((g: any) => num(g?.visits) < 25000);
    if (candidates.length === 0) return [];
    const zRows = caseFeatures(candidates);
    const scored = candidates.map((g: any, i: number) => {
      let score = 0;
      for (let j = 0; j < weights.length; j++) score += weights[j] * zRows[i][j];
      return { id: String(g?.id ?? ''), score };
    }).filter((row) => row.id.length > 0);
    scored.sort((a, b) => b.score - a.score || a.id.localeCompare(b.id));
    return scored.slice(0, picksForDrift(driftOf(snapshot))).map((row) => row.id);
  } catch {
    return [];
  }
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR || '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  mkdirSync(outputDir, { recursive: true });
  const files = readdirSync(inputDir).filter((f) => f.endsWith('.in')).sort();
  for (const file of files) {
    let ranked: string[] = [];
    try {
      const text = readFileSync(join(inputDir, file), 'utf8').replace(/^\uFEFF/, '');
      ranked = solve(JSON.parse(text));
    } catch {
      ranked = [];
    }
    const target = join(outputDir, basename(file, '.in') + '.out');
    writeFileSync(target, JSON.stringify({ ranked }), 'utf8');
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main();
