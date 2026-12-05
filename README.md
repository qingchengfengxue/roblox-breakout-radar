# Roblox Breakout Radar

Offline solver for the "undervisited radar" bounty: rank the under-25,000-visits
Roblox games most likely to cross 100,000 visits within 30 days.

## Approach

For each snapshot we consider only eligible games (visits < 25,000). Every
candidate is described by fourteen features measured from its snapshot:

- **fav_rate** - favorites per visit
- **session** - average session length in minutes
- **log_days / log_visits** - log scale of age and current size
- **g3 / g7 / g14** - recent log-growth over 3, 7 and 14 days
- **accel** - whether recent growth is accelerating
- **drawdown / pkidx** - distance from and recency of the traffic peak
- **up3 / slope / resid / vol** - consistency, trend and volatility of the series

Features are standardized within the case's candidate pool, then weighted by a
fixed vector fitted with L2-regularized logistic regression (alpha = 5.0) on the
official practice pack. Lower scores are given to older, faded or volatile games.

A market-regime estimate is computed from established games' recent daily
traffic. A shrinking platform yields no picks; a flat one yields four; a growing
one yields up to ten. Invalid input always produces an empty ranking instead of
failing.

## Running

Requires Node 22 and no external dependencies.

```bash
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output node main.ts
```

Each `<id>.in` file is read from the input directory and a matching `<id>.out`
is written to the output directory as `{"ranked":["game id", ...]}`.
