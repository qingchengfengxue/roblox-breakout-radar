// Roblox Breakout Radar - offline growth ranker, Node 22, no dependencies.
//
// Each input case is a snapshot of games. We keep only games below 25,000 visits
// (the ones still "under the radar"), score how likely each is to cross 100,000
// visits within 30 days, and return the strongest few ids in descending order.
//
// Scoring model: fourteen case-relative features are computed for every eligible
// game, standardized against the other candidates of the same case, then combined
// by a fixed linear (logistic-style) weight vector. A market-regime estimate from
// the mature games decides how many picks to return: a shrinking platform yields
// none, a flat one a conservative four, a growing one the full ten.

import { readdirSync, readFileSync, writeFileSync, mkdirSync, existsSync, statSync } from 'node:fs';
import { join, basename } from 'node:path';

// Which features are penalized when large. A long-lived game, one that has
// fallen from its peak, or a noisy series is less likely to be an emerging hit.
const INVERTED = new Set(['log_days', 'drawdown', 'resid']);

// Fitted weights (L2-regularized logistic regression, alpha = 5.0) over the
// fourteen standardized features. Order matches the feature table below.
const WEIGHTS: Record<string, number> = {
  fav_rate: 0.229135,
  session: 0.159674,
  log_days: 0.576414,
  g3: -0.140517,
  g7: 0.216878,
  g14: 0.691643,
  accel: 0.146068,
  drawdown: -0.153188,
  pkidx: 0.028343,
  up3: 0.166493,
  slope: 0.032955,
  resid: 0.316785,
  vol: -0.465859,
  log_visits: 0.499022,
};

const FEATURE_NAMES = Object.keys(WEIGHTS);
const ELIGIBLE_LIMIT = 25000;

// A safe numeric read: bad or missing data becomes zero rather than crashing.
function num(value: unknown): number {
  const n = Number(value);
  return Number.isFinite(n) ? n : 0;
}

function clamp(x: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, x));
}

// Everything is computed on log1p daily visits so a _doubling_ has the same
// meaning regardless of a game's absolute size.
function extractFeatures(game: Record<string, unknown>): Record<string, number> | null {
  const raw = game.daily_visits;
  if (!Array.isArray(raw) || raw.length < 2) return null;

  const dv = raw.map((x) => Math.max(0, num(x)) + 1);
  const n = dv.length;
  const logDv = dv.map((x) => Math.log(x));
  const visits = num(game.visits) + 1;

  // Recent growth over several look-back windows.
  const growth = (back: number): number => {
    if (back <= 0 || back >= n) return 0;
    return Math.log(dv[n - 1] / dv[n - 1 - back]);
  };
  const g3 = clamp(growth(3), -3, 3);
  const g7 = clamp(growth(7), -4, 4);
  const g14 = clamp(growth(Math.min(14, n - 1)), -5, 5);
  const accel = clamp(g3 - g7 / 2, -3, 3);

  // Where the peak happened and how far we have slid from it.
  let peak = dv[0];
  let peakIdx = 0;
  for (let i = 1; i < n; i++) {
    if (dv[i] > peak) { peak = dv[i]; peakIdx = i; }
  }
  const drawdown = Math.log(dv[n - 1] / peak);
  const pkidx = peakIdx / Math.max(n - 1, 1);

  // Volatility = population standard deviation of day-over-day log returns.
  const returns: number[] = [];
  for (let i = 1; i < n; i++) returns.push(logDv[i] - logDv[i - 1]);
  let vol = 0;
  if (returns.length > 1) {
    const meanRet = returns.reduce((a, b) => a + b, 0) / returns.length;
    let sq = 0;
    for (const r of returns) sq += (r - meanRet) * (r - meanRet);
    vol = Math.sqrt(sq / returns.length);
  }

  // Share of three-day windows that finish higher than they started.
  let up = 0;
  const windows = n - 3;
  for (let i = 0; i < windows; i++) if (dv[i + 3] > dv[i]) up++;
  const up3 = windows > 0 ? up / windows : 0;

  // Least-squares trend of the log series and its residual scatter.
  let meanX = 0;
  let meanY = 0;
  for (let i = 0; i < n; i++) { meanX += i; meanY += logDv[i]; }
  meanX /= n;
  meanY /= n;
  let cross = 0;
  let xx = 0;
  for (let i = 0; i < n; i++) {
    cross += (i - meanX) * (logDv[i] - meanY);
    xx += (i - meanX) * (i - meanX);
  }
  const slope = xx > 0 ? cross / xx : 0;
  const intercept = meanY - slope * meanX;
  let sqErr = 0;
  for (let i = 0; i < n; i++) {
    const diff = logDv[i] - (slope * i + intercept);
    sqErr += diff * diff;
  }
  const resid = Math.sqrt(sqErr / n);

  return {
    fav_rate: num(game.favorites) / visits,
    session: num(game.avg_session_min),
    log_days: Math.log10(num(game.days_since_release) + 1),
    g3, g7, g14, accel,
    drawdown,
    pkidx,
    up3,
    slope,
    resid,
    vol,
    log_visits: Math.log10(visits),
  };
}

// Estimate the health of the wider platform from established games' daily
// traffic: compare the mean of the last seven days with the first seven.
function platformDrift(games: Record<string, unknown>[]): number {
  const ratios: number[] = [];
  const collect = (pool: Record<string, unknown>[]): void => {
    for (const g of pool) {
      const dv = g.daily_visits;
      if (!Array.isArray(dv) || dv.length < 14) continue;
      const vals = dv.map((x) => num(x));
      const first = vals.slice(0, 7).reduce((a, b) => a + b, 0);
      const last = vals.slice(7, 14).reduce((a, b) => a + b, 0);
      if (first > 0) ratios.push(last / 7 / (first / 7) - 1);
    }
  };
  collect(games.filter((g) => num(g.visits) >= ELIGIBLE_LIMIT));
  if (ratios.length === 0) {
    const top = [...games].sort((a, b) => num(b.visits) - num(a.visits)).slice(0, 30);
    collect(top);
  }
  if (ratios.length === 0) return 0;
  ratios.sort((a, b) => a - b);
  const mid = Math.floor(ratios.length / 2);
  return ratios.length % 2 ? ratios[mid] : (ratios[mid - 1] + ratios[mid]) / 2;
}

function rankSnapshot(snapshot: Record<string, unknown>): string[] {
  if (!snapshot || !Array.isArray(snapshot.games)) return [];

  const games = snapshot.games as Record<string, unknown>[];
  const drift = platformDrift(games);
  let take: number;
  if (drift < -0.12) take = 0;
  else if (drift < 0.02) take = 4;
  else take = 10;
  if (take === 0) return [];

  const scored: { id: string; feats: Record<string, number> }[] = [];
  const seenIds = new Set<string>();
  for (const g of games) {
    if (num(g.visits) >= ELIGIBLE_LIMIT) continue;
    const id = String(g.id ?? '');
    if (!id || seenIds.has(id)) continue;
    const feats = extractFeatures(g);
    if (!feats) continue;
    seenIds.add(id);
    scored.push({ id, feats });
  }
  if (scored.length === 0) return [];

  // Standardize each feature against this case's candidate pool.
  const mean: Record<string, number> = {};
  const sd: Record<string, number> = {};
  for (const name of FEATURE_NAMES) {
    let sum = 0;
    for (const row of scored) sum += row.feats[name];
    mean[name] = sum / scored.length;
    let sq = 0;
    for (const row of scored) sq += (row.feats[name] - mean[name]) ** 2;
    sd[name] = Math.sqrt(sq / scored.length) + 1e-9;
  }

  for (const row of scored) {
    let score = 0;
    for (const name of FEATURE_NAMES) {
      let z = (row.feats[name] - mean[name]) / sd[name];
      if (INVERTED.has(name)) z = -z;
      score += WEIGHTS[name] * z;
    }
    (row as { id: string; feats: Record<string, number>; score?: number }).score = score;
  }

  scored.sort((a, b) => {
    const sa = (a as { score?: number }).score ?? 0;
    const sb = (b as { score?: number }).score ?? 0;
    if (sb !== sa) return sb - sa;
    return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
  });
  return scored.slice(0, Math.min(take, scored.length)).map((r) => r.id);
}

// Process every *.in file in MAKEFUN_INPUT_DIR into a *.out file.
function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  mkdirSync(outputDir, { recursive: true });

  let files: string[] = [];
  try {
    files = readdirSync(inputDir);
  } catch {
    return;
  }

  for (const file of files) {
    if (!file.endsWith('.in')) continue;
    const name = basename(file, '.in');
    let ranked: string[] = [];
    try {
      const path = join(inputDir, file);
      if (!statSync(path).isFile()) continue;
      const text = readFileSync(path, 'utf8').replace(/^\uFEFF/, '');
      const snapshot = JSON.parse(text);
      ranked = rankSnapshot(snapshot);
    } catch {
      ranked = [];
    }
    writeFileSync(join(outputDir, `${name}.out`), JSON.stringify({ ranked }) + '\n');
  }
}

main();
