# Roblox Breakout Radar

A deterministic, dependency-free Node 22 solver for the make.fun
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4` bounty.

It reads every `/input/*.in` snapshot, ranks games with fewer than 25,000
visits by how likely they are to cross 100,000 visits within 30 days, and
writes `/output/*.out` files of the form:

```json
{"ranked":["g123","g456"]}
```

## Method

Each candidate is described by fourteen case-relative signals:

| Signal | Meaning |
| --- | --- |
| `fav_rate` | favorites / (visits + 1) |
| `session` | average session length in minutes |
| `log_days` | log10(days since release + 1), inverted |
| `g3`, `g7`, `g14` | log growth of visits+1 versus 3, 7 and 14 days earlier |
| `accel` | `g3 - g7 / 2` |
| `drawdown` | log((last + 1) / (peak + 1)), inverted |
| `pkidx` | normalized position of the peak day |
| `up3` | share of positive daily log returns in the last three days |
| `slope` | slope of the least-squares line on log(visits + 1) |
| `resid` | RMSE around that line, inverted |
| `vol` | population standard deviation of daily log returns |
| `log_visits` | log10(visits + 1) |

All signals are standardized against the candidates of the same snapshot.
`log_days`, `drawdown` and `resid` are sign-flipped so that larger z always
means a more favourable signal. A logistic weighting of the z-scores gives
the final ranking order.

`vol` is deliberately a population statistic: the daily log returns are
centered on their own mean before squaring, and the sum is divided by the
number of return observations (never by the number of days, and never
treated as an RMS).

## Platform regime

The 13-day log drift of established games (at least 25,000 visits) is
estimated with a median, which is resistant to a few runaway titles.

- `drift < -0.12`: the regime is contracting, return an empty list.
- `drift < 0.02`: return the top 4 candidates.
- otherwise: return the top 10 candidates.

Malformed or unreadable inputs always produce an empty list rather than
crashing the process.

## Running

```bash
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output node main.ts
```

The program uses only Node built-ins (`node:fs`, `node:path`, `node:url`),
never touches the network, and is fully deterministic.
