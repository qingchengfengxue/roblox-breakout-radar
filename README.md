# Roblox Breakout Radar

An offline Node.js 22 solver for the Undervisited Radar bounty. It reads each
`*.in` snapshot from `MAKEFUN_INPUT_DIR`, ranks eligible games (`visits < 25000`)
by the likelihood of crossing 100,000 visits in the following 30 days, and
writes one `*.out` answer per snapshot to `MAKEFUN_OUTPUT_DIR`.

## Method

For every eligible game the program computes 14 case-relative features:

`fav_rate, session, log_days, g3, g7, g14, accel, drawdown, pkidx, up3, slope, resid, vol, log_visits`

Daily counts are floored at zero and log-transformed. Growth features compare
the last day with 3, 7 and 14 days earlier (clamped to the first day). `accel`
is `g3 - g7/2`, `drawdown` measures the fall from the peak day, `pkidx` is the
peak's position in the window, `up3` is the share of positive last-three log
returns, `vol` is the population standard deviation of log returns, and
`slope`/`resid` come from a least-squares line on the log daily series.

Features are z-scored over all eligible games in the same snapshot (population
standard deviation, zeroed below 1e-9). `log_days`, `drawdown` and `resid` are
sign-reversed. A fixed L2-fitted logistic weight vector produces the score, and
games are sorted by it.

A platform regime is estimated from the median 13-day log drift of mature games
(`visits >= 25000`). A strongly falling platform returns no picks; a flat or
falling one returns four; a rising one returns ten. Malformed input yields an
empty ranked list rather than a crash.

## Run locally

```bash
KIT=../radar-kit/current
OUT=../radar-out-v3
mkdir -p "$OUT"
MAKEFUN_INPUT_DIR="$KIT/examples/input" MAKEFUN_OUTPUT_DIR="$OUT" node main.ts
```

No dependencies, no network access, deterministic output.
