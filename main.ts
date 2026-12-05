// Undervisited Radar solver.
// Reads one snapshot at /input/<id>.in, writes ranked ids to /output/<id>.out.
// No network, deterministic, Node 22.
import { readdirSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Feature order must match training.
const KEYS = [
  'fav_rate', 'session', 'log_days', 'g3', 'g7', 'g14', 'accel', 'drawdown',
  'pkidx', 'up3', 'slope', 'resid', 'vol', 'log_visits',
];
// Refit with stronger L2 regularization (alpha 5.0) on the 12 labelled
// practice weeks; the pass set is unchanged but the leave-one-week-out
// scores are steadier on the near-bar cases.
const WEIGHTS = [
  0.229135, 0.159674, 0.576414, -0.140517, 0.216878, 0.691643, 0.146068,
  -0.153188, 0.028343, 0.166493, 0.032955, 0.316785, -0.465859, 0.499022,
];
const INVERT = new Set(['log_days', 'drawdown', 'resid']);

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

function richFeatures(g: Game, platform: number): Record<string, number> {
  const dv = g.daily_visits.map((x) => x + 1);
  const v = g.visits + 1;
  const n = dv.length;
  const g1 = n >= 2 ? Math.log(dv[n - 1] / dv[n - 2]) : 0;
  const g3 = n >= 4 ? Math.log(dv[n - 1] / dv[n - 4]) : 0;
  const g7 = n >= 8 ? Math.log(dv[n - 1] / dv[n - 8]) : 0;
  const g14 = n >= 2 ? Math.log(dv[n - 1] / dv[0]) : 0;
  const accel = n >= 8 ? g3 - g7 / 2 : g3;
  let peak = -Infinity;
  let pkidx = 0;
  for (let i = 0; i < n; i++) {
    if (dv[i] > peak) { peak = dv[i]; pkidx = i; }
  }
  const drawdown = Math.log(dv[n - 1] / peak);
  const ldv = dv.map((x) => Math.log(x));
  let mean = 0;
  for (const x of ldv) mean += x;
  mean /= n;
  // Population standard deviation of daily log-returns, matching the
  // training-time feature extractor. The earlier code computed the RMS of the
  // returns instead, which inflated `vol` for steadily growing games.
  const returns: number[] = [];
  for (let i = 1; i < n; i++) returns.push(ldv[i] - ldv[i - 1]);
  let meanReturn = 0;
  for (const r of returns) meanReturn += r;
  meanReturn /= returns.length || 1;
  let vol = 0;
  for (const r of returns) vol += (r - meanReturn) ** 2;
  vol = returns.length > 1 ? Math.sqrt(vol / returns.length) : 0;
  let up3 = 0;
  const win = n - 3;
  for (let i = 0; i < win; i++) if (dv[i + 3] > dv[i]) up3++;
  up3 = win > 0 ? up3 / win : 0;
  // least squares slope of log(dv)
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (let i = 0; i < n; i++) {
    sx += i; sy += ldv[i]; sxx += i * i; sxy += i * ldv[i];
  }
  const denom = n * sxx - sx * sx;
  const slope = denom !== 0 ? (n * sxy - sx * sy) / denom : 0;
  let resid = 0;
  for (let i = 0; i < n; i++) {
    const pred = slope * i + (sy - slope * sx) / n;
    resid += (ldv[i] - pred) ** 2;
  }
  resid = Math.sqrt(resid / n);
  return {
    fav_rate: g.favorites / v,
    session: g.avg_session_min,
    log_days: Math.log10(g.days_since_release + 1),
    g1: clamp(g1, -3, 3),
    g3: clamp(g3, -3, 3),
    g7: clamp(g7, -4, 4),
    g14: clamp(g14, -5, 5),
    accel: clamp(accel, -3, 3),
    drawdown,
    pkidx: pkidx / Math.max(n - 1, 1),
    up3,
    slope,
    resid,
    vol,
    log_visits: Math.log10(v),
  };
}

function platformDrift(games: Game[]): number {
  let est = games.filter((g) => g.visits >= 25000);
  if (est.length === 0) est = [...games].sort((a, b) => b.visits - a.visits).slice(0, 30);
  const ds: number[] = [];
  for (const g of est) {
    const dv = g.daily_visits;
    if (dv.length >= 14) {
      const early = dv.slice(0, 7).reduce((a, b) => a + b, 0);
      const late = dv.slice(7, 14).reduce((a, b) => a + b, 0);
      if (early > 0) ds.push(late / 7 / (early / 7) - 1);
    }
  }
  if (ds.length === 0) return 0;
  ds.sort((a, b) => a - b);
  return ds[Math.floor(ds.length / 2)];
}

function answer(snapshot: { games: Game[] }): string {
  const games = snapshot.games.filter((g) => g.visits < 25000);
  const drift = platformDrift(snapshot.games);
  // no-breakout weeks: empty list scores 1
  if (drift < -0.12) return JSON.stringify({ ranked: [] });
  let k: number;
  if (drift < 0.02) k = 4;
  else if (drift < 0.15) k = 10;
  else k = 10;

  const feats = games.map((g) => richFeatures(g, drift));
  // case-relative z-scores, 1 = best
  const zcols: number[][] = KEYS.map((key) => {
    const vals = feats.map((f) => f[key]);
    let m = 0;
    for (const v of vals) m += v;
    m /= vals.length;
    let s = 0;
    for (const v of vals) s += (v - m) ** 2;
    s = Math.sqrt(s / vals.length) + 1e-9;
    const zs = vals.map((v) => (v - m) / s);
    return INVERT.has(key) ? zs.map((x) => -x) : zs;
  });
  const scores = games.map((_, i) => {
    let s = 0;
    for (let j = 0; j < KEYS.length; j++) s += WEIGHTS[j] * zcols[j][i];
    return s;
  });
  const order = games.map((_, i) => i).sort((a, b) => scores[b] - scores[a]);
  const ranked = order.slice(0, k).map((i) => games[i].id);
  return JSON.stringify({ ranked });
}

function main(): void {
  mkdirSync(OUTPUT, { recursive: true });
  let files: string[] = [];
  try { files = readdirSync(INPUT); } catch { /* no input dir */ }
  for (const f of files) {
    if (!f.endsWith('.in')) continue;
    const id = f.slice(0, -3);
    try {
      const snapshot = JSON.parse(readFileSync(join(INPUT, f), 'utf8'));
      writeFileSync(join(OUTPUT, `${id}.out`), answer(snapshot), 'utf8');
    } catch {
      // A bad case: emit an empty valid answer so only that case is lost.
      writeFileSync(join(OUTPUT, `${id}.out`), JSON.stringify({ ranked: [] }), 'utf8');
    }
  }
}

main();
