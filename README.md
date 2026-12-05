# Undervisited Radar

A breakout forecaster for make.fun's **"Undervisited Radar: Rank the Next Roblox Breakout"** bounty ($500 in USDC).

The program reads one snapshot of Roblox game records (`{"snapshot_date", "games": [...]}`) from `/input/<id>.in` and writes a ranked shortlist of the games under 25,000 total visits most likely to pass 100,000 visits within the following 30 days to `/output/<id>.out` — at most 10 ids, likeliest first, or an empty list when nothing looks like a breakout.

## How it works

`main.ts` (Node 22, no dependencies, no network, deterministic) scores every eligible game with a logistic breakout-probability model fitted on the kit's 12 public practice snapshots (68 breakouts among 2,325 eligible games):

- **Active-window growth**: the log-linear growth slope is fitted on the game's active (non-zero) days only, so a new launch's leading zeros don't fake a trend. One-day spikes are capped at 3× the median active day, and the slope is shrunk toward zero when a game has only 2–4 active days (a 2-point fit is noise).
- **Short-history floor**: the active-day count itself is floored at 4 days — a game with only 1–3 days of history carries almost no signal, and without the floor the model's negative weight on the count treated a near-empty history as evidence *for* a breakout. A 1–3 day history now counts like a 4-day one: uninformative, not evidence for.
- **Steady growth counts**: a 13th feature, slope × R², carries most of the slope weight, so a steep but erratic climb no longer outranks a steadier one.
- **Outlier caps**: session length is capped at 25 minutes and the favorites share at 0.12, so a single extreme value cannot dominate a game's rank.
- **Acceleration fixed**: acceleration is 0 (neutral) for games with no visits in the first 7 days — the raw ratio returned 1.0 there, an artifact of an empty first half, not measured acceleration.
- **30-day projection**: the fitted slope projects the next 30 days; the projection is compared with the visits still needed to reach 100,000.
- **Staying power**: favorites share and session length, plus momentum (last-3 vs first-3 active days), monotonicity, and the recent daily rate vs the required rate.
- **Age**: no breakout in the practice set is older than 60 days.
- **Nothing-week guard**: the guard uses the *median* per-game drift of established games (median last-3/first-3 ratio and median last-7/first-7 ratio, averaged). The old aggregate drift is dominated by a handful of huge games — resampling the established set moves it by ±0.05–0.24, wider than the whole nothing-to-quiet gap, which is why v2's guard missed both hidden nothing-weeks. The median's resampling spread is ~0.02. When the median composite falls below 0.85, the entry emits an empty list (any pick on a nothing-week scores 0). On the dev set the nothing-weeks read 0.80–0.83 and the lowest breakout week reads 0.90.
- **Pick count**: in a flat/quiet week (aggregate drift < 1.15) at most 5 picks are emitted, since with only 2–4 breakouts a long list dilutes the DCG score; in a viral week (aggregate drift ≥ 1.15) up to 10. Only games with breakout probability ≥ 0.12 are emitted.

## Validation

Leave-one-snapshot-out validation of this exact model and decision rule on the 12 practice snapshots: **mean checker score 0.6567, 10/12 cases at or above the 0.4 bar** (full-fit mean 0.6610, 11/12 at or above the bar). Naive baselines on the same cases (last-day visits, total visits, 14-day total) score 0.03–0.06.

Per-case practice scores (kit checker, bar 0.4): ex1 1.00, p01 0.00, p02 0.55, p03 0.64, p04 0.49, p05 0.55, p06 0.57, p07 0.49, p08 0.87, p09 0.78, p10 1.00, p11 1.00, p12 1.00 — 92/100 dev points (v2: 84/100). Runtime ≈ 0.2 s per case (cap 2 s).

## Run it

```sh
node main.ts            # reads /input/*.in, writes /output/*.out
node main.ts in.json out.json   # explicit paths (local testing)
```

## License

MIT — see [LICENSE](LICENSE).
