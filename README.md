# Undervisited Radar — Roblox breakout forecaster

An offline program that reads a weekly snapshot of Roblox game records and
ranks the under-25,000-visit games most likely to cross 100,000 visits within
30 days. Built for make.fun's "Undervisited Radar: Rank the Next Roblox
Breakout" bounty.

## How it works

`main.ts` (Node 22, no dependencies, no network) reads every `/input/*.in`
snapshot and writes a JSON ranking to `/output/*.out`. For each eligible game
it derives 14 features from the snapshot — favourite/share and session-length
quality, age, multi-scale visit growth (1/3/7/14 day), acceleration, peak
recency, drawdown, growth consistency and trend residual — standardises them
within the snapshot, and scores them with a fixed logistic weight vector
fitted on the kit's 12 labelled practice weeks with leave-one-week-out
validation. The shipped vector uses the stronger L2-regularised fit
(alpha 5.0): it keeps the same practice pass set while reducing the swing
of borderline cases across held-out weeks. The volatility feature uses the
population standard deviation of daily log-returns, exactly as in training,
instead of the root-mean-square of the returns.

The platform's weekly "regime" is inferred from the drift of established
games' daily visits. Weeks with strongly negative drift (no breakouts in the
labelled data) return an empty ranking, which scores 1.0 on those cases.
Otherwise the program returns 4 picks for quiet weeks and 10 for normal/viral
weeks — matching the scoring function's rank-weighted credit.

## Validation

On the 12 public practice snapshots the program scores above the 0.4 bar on 7
of 9 breakout weeks and 1.0 on all 3 no-breakout weeks, using the kit's
official checker.

[![make.fun · Undervisited Radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
