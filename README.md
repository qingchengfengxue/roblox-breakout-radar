# Roblox Breakout Radar

An offline, deterministic Node 22 solver that ranks under-visited Roblox games by
how likely they are to pass 100,000 visits within 30 days.

## I/O contract

- Input directory: `MAKEFUN_INPUT_DIR`; output directory: `MAKEFUN_OUTPUT_DIR`.
- Every `*.in` snapshot produces a matching `*.out` file containing
  `{"ranked":["<game id>", ...]}`.
- Only games with `visits < 25000` are eligible. At most 10 ids are emitted,
  each appearing once. Malformed input produces `{"ranked":[]}`.

## Method

For each eligible game the solver builds 14 features, then converts them to
z-scores using the mean and population standard deviation over all eligible
games in the same snapshot (a standard deviation below `1e-9` becomes zero).
`log_days`, `drawdown`, and `resid` are sign-inverted because smaller values
are favourable. A fixed logistic weight vector turns the z-scores into a score;
games are sorted by score with id as a deterministic tie-breaker.

Feature order:

1. `fav_rate` — `favorites / (visits + 1)`
2. `session` — `avg_session_min`
3. `log_days` — `log10(days_since_release + 1)`
4. `g3`, `g7`, `g14` — log growth of the last day versus 3/7/14 days earlier
   (clamped to the first available day)
5. `accel` — `g3 - g7 / 2`
6. `drawdown` — last day minus the peak of the log daily series
7. `pkidx` — index of the peak divided by `n - 1`
8. `up3` — fraction of positive daily log returns among the last three
9. `slope`, `resid` — least-squares slope and RMSE of the log daily series
10. `vol` — population standard deviation of daily log returns
11. `log_visits` — `log10(visits + 1)`

Daily values are clamped at zero and transformed with `log(v + 1)` before any
growth, volatility, or trend statistic is computed.

## Platform regime

The median 13-day log drift of games with at least 25,000 visits sets the
number of picks: a drift below `-0.12` means no picks (a contracting platform),
a drift below `0.02` means 4 picks, otherwise 10 picks.

## Verification

```bash
KIT="F:/workbudy/2026-12-05-09-42-49/radar-kit/current"
REPO="F:/workbudy/2026-12-05-09-42-49/roblox-submission"
OUT="F:/workbudy/2026-12-05-09-42-49/radar-out-v2"
mkdir -p "$OUT"; rm -f "$OUT"/*.out
MAKEFUN_INPUT_DIR="$KIT/examples/input" MAKEFUN_OUTPUT_DIR="$OUT" node "$REPO/main.ts"
for n in ex1 p01 p02 p03 p04 p05 p06 p07 p08 p09 p10 p11 p12; do
  printf '%s ' "$n"
  node "$KIT/examples/reference/checker/pack/main.ts" \
    "$KIT/examples/input/$n.in" "$KIT/examples/reference/$n.out" "$OUT/$n.out"
done
```

The solver uses only Node built-ins, performs no network calls, and is fully
deterministic for a given snapshot.
