// Offline breakout ranker for the Undervisited Radar snapshot task.
// Reads every *.in file from MAKEFUN_INPUT_DIR and writes *.out to MAKEFUN_OUTPUT_DIR.

const fs = require("node:fs");
const path = require("node:path");

const WEIGHTS = [
  0.087263, 0.045389, 0.117437, -0.074520, 0.133645, 0.843510,
  0.103735, 0.153652, -0.004670, 0.007555, 0.055137, 0.420246,
  -0.493451, 0.158404,
];

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || "/output";

function logp(x: number): number {
  return Math.log(Math.max(0, Number(x) || 0) + 1);
}

function mean(xs: number[]): number {
  if (!xs.length) return 0;
  let s = 0;
  for (const x of xs) s += x;
  return s / xs.length;
}

function pstd(xs: number[]): number {
  if (!xs.length) return 0;
  const m = mean(xs);
  let s = 0;
  for (const x of xs) s += (x - m) * (x - m);
  return Math.sqrt(s / xs.length);
}

function features(g: any): number[] {
  // Every field is coerced defensively: a malformed record must not poison the
  // whole case ranking, it simply contributes neutral (zero) evidence.
  const visits = Number(g.visits) || 0;
  const fav = Number(g.favorites) || 0;
  const session = Number(g.avg_session_min) || 0;
  const days = Number(g.days_since_release) || 1;
  const raw = Array.isArray(g.daily_visits) ? g.daily_visits : [];
  const y = raw.map((v: any) => logp(v));
  const n = y.length;
  const last = n ? y[n - 1] : 0;
  const at = (back: number) => y[Math.max(0, n - 1 - back)] || 0;
  const g3 = n ? last - at(3) : 0;
  const g7 = n ? last - at(7) : 0;
  const g14 = n ? last - at(14) : 0;
  const accel = g3 - g7 / 2;

  let peak = -Infinity;
  let peakIdx = 0;
  for (let i = 0; i < raw.length; i++) {
    const v = Number(raw[i]) || 0;
    if (v > peak) { peak = v; peakIdx = i; }
  }
  const drawdown = n ? last - logp(peak === -Infinity ? 0 : peak) : 0;
  const pkidx = n > 1 ? peakIdx / (n - 1) : 0;

  const diffs: number[] = [];
  for (let i = 1; i < n; i++) diffs.push(y[i] - y[i - 1]);
  const tail = diffs.slice(-3);
  let ups = 0;
  for (const d of tail) if (d > 0) ups++;
  const up3 = tail.length ? ups / tail.length : 0;
  const vol = pstd(diffs);

  const xs = y.map((_: number, i: number) => i);
  const mx = mean(xs);
  const my = mean(y);
  let cov = 0;
  let varx = 0;
  for (let i = 0; i < n; i++) {
    cov += (xs[i] - mx) * (y[i] - my);
    varx += (xs[i] - mx) * (xs[i] - mx);
  }
  const slope = varx > 0 ? cov / varx : 0;
  let se = 0;
  for (let i = 0; i < n; i++) {
    const e = y[i] - (my + slope * (xs[i] - mx));
    se += e * e;
  }
  const resid = n ? Math.sqrt(se / n) : 0;

  return [
    fav / (visits + 1),
    session,
    Math.log10(days + 1),
    g3, g7, g14, accel, drawdown, pkidx, up3, slope, resid, vol,
    Math.log10(visits + 1),
  ];
}

function solve(text: string): string {
  let snap: any;
  try {
    snap = JSON.parse(text.replace(/^\uFEFF/, ""));
  } catch {
    return JSON.stringify({ ranked: [] });
  }
  const games = Array.isArray(snap && snap.games) ? snap.games : [];
  const clean = games.filter((g: any) => {
    if (!g || typeof g !== "object") return false;
    if (typeof g.id !== "string" || !g.id) return false;
    return Number.isFinite(Number(g.visits)) && Number(g.visits) >= 0;
  });
  // A snapshot is specified to hold each id once, but a repeated id must never
  // be emitted twice in the answer (that would fail the whole test case).
  const seen = new Set<string>();
  const unique: any[] = [];
  for (const g of clean) {
    if (seen.has(g.id)) continue;
    seen.add(g.id);
    unique.push(g);
  }
  const eligible = unique.filter((g: any) => Number(g.visits) < 25000);
  const mature = unique.filter((g: any) => Number(g.visits) >= 25000);

  const drifts: number[] = [];
  for (const g of mature) {
    const d = Array.isArray(g.daily_visits) ? g.daily_visits : [];
    if (d.length < 2) continue;
    drifts.push(logp(d[d.length - 1]) - logp(d[0]));
  }
  drifts.sort((a, b) => a - b);
  const drift = drifts.length
    ? drifts[Math.floor(drifts.length / 2)]
    : 0;
  const quota = drift < -0.12 ? 0 : drift < 0.02 ? 4 : 10;
  if (!quota || !eligible.length) return JSON.stringify({ ranked: [] });

  const matrix = eligible.map(features);
  const means = WEIGHTS.map((_, j) => mean(matrix.map((f) => f[j])));
  const sds = WEIGHTS.map((_, j) => pstd(matrix.map((f) => f[j])));
  const scored = eligible.map((g, i) => {
    let s = 0;
    for (let j = 0; j < WEIGHTS.length; j++) {
      const sd = sds[j];
      let z = sd < 1e-9 ? 0 : (matrix[i][j] - means[j]) / sd;
      if (j === 2 || j === 7 || j === 11) z = -z;
      s += WEIGHTS[j] * z;
    }
    return { id: g.id, score: s };
  });
  scored.sort((a, b) => b.score - a.score || String(a.id).localeCompare(String(b.id)));

  return JSON.stringify({ ranked: scored.slice(0, quota).map((x) => x.id) });
}

function main(): void {
  fs.mkdirSync(OUTPUT_DIR, { recursive: true });
  const names = fs.readdirSync(INPUT_DIR).filter((f: string) => f.endsWith(".in")).sort();
  for (const name of names) {
    const target = path.join(OUTPUT_DIR, name.replace(/\.in$/, ".out"));
    let answer = JSON.stringify({ ranked: [] });
    try {
      const text = fs.readFileSync(path.join(INPUT_DIR, name), "utf8");
      answer = solve(text);
    } catch {
      // Malformed or unreadable snapshot: still emit a valid empty answer so
      // one bad file cannot lose the others.
    }
    fs.writeFileSync(target, answer + "\n");
  }
}

main();
