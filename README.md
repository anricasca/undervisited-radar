# Undervisited Radar

A breakout forecaster for make.fun's **"Undervisited Radar: Rank the Next Roblox Breakout"** bounty ($500 in USDC).

The program reads one snapshot of Roblox game records (`{"snapshot_date", "games": [...]}`) from `/input/<id>.in` and writes a ranked shortlist of the games under 25,000 total visits most likely to pass 100,000 visits within the following 30 days to `/output/<id>.out` — at most 10 ids, likeliest first, or an empty list when nothing looks like a breakout.

## How it works

`main.ts` (Node 22, no dependencies, no network, deterministic) scores every eligible game with a logistic breakout-probability model fitted on the kit's 12 public practice snapshots (68 breakouts among 2,325 eligible games):

- **Active-window growth**: the log-linear growth slope is fitted on the game's active (non-zero) days only, so a new launch's leading zeros don't fake a trend. One-day spikes are capped at 3× the median active day, and the slope is shrunk toward zero when a game has only 2–4 active days (a 2-point fit is noise).
- **Short-history floor**: the active-day count itself is floored at 4 days — a game with only 1–3 days of history carries almost no signal, and without the floor the model's negative weight on the count treated a near-empty history as evidence *for* a breakout. A 1–3 day history now counts like a 4-day one: uninformative, not evidence for.
- **Steep *and* steady**: a `slope × R²` feature rewards games that grow fast *and* smoothly — a steep but erratic climb (low R²) scores lower than the same slope held steadily.
- **Outlier caps**: favorites share is capped at 0.12 and session length at 25 minutes, so one extreme value on a young game cannot dominate the score.
- **Acceleration fix**: acceleration reads 0 (neutral) when a game's first 7 days are all zero — the old value was a +1.0 artifact for games with only 1–2 active days.
- **30-day projection**: the fitted slope projects the next 30 days; the projection is compared with the visits still needed to reach 100,000.
- **Staying power**: favorites share and session length, plus momentum (last-3 vs first-3 active days), monotonicity, and the recent daily rate vs the required rate.
- **Age**: no breakout in the practice set is older than 60 days.
- **Nothing-week guard (median drift)**: the guard uses the *median* per-game drift of established games — (med3 + med7) / 2, where med-w is the median over established games of (last-w + 1) / (first-w + 1). Below 0.85 the entry emits an empty list (any pick on a nothing-week scores 0). The median drift is ~5× stabler than the aggregate sum it replaces (bootstrap SD 0.016–0.044 vs 0.05–0.24): dev nothing-weeks read 0.80–0.83, the lowest breakout week 0.90, so the threshold sits with margin on both sides. The aggregate drift is no longer used in the guard — it stays only as a model feature and for the pick cap below.
- **Pick count**: in a flat/quiet week (aggregate drift < 1.15) at most 5 picks are emitted, since with only 2–4 breakouts a long list dilutes the DCG score; in a viral week (drift ≥ 1.15) up to 10. Picks need a breakout probability of at least 0.12.

## Validation

Leave-one-snapshot-out validation of this exact model and decision rule on the 12 practice snapshots: **mean checker score 0.6567, 10/12 cases at or above the 0.4 bar** (full-fit mean 0.661, 11/12). Naive baselines on the same cases (last-day visits, total visits, 14-day total) score 0.03–0.06.

Per-case practice scores (kit checker, bar 0.4): ex1 1.00, p01 0.00, p02 0.55, p03 0.64, p04 0.49, p05 0.55, p06 0.57, p07 0.49, p08 0.87, p09 0.78, p10 1.00, p11 1.00, p12 1.00 — 92/100 dev points. Runtime ≈ 0.2 s per case (cap 2 s).

## Run it

```sh
node main.ts            # reads /input/*.in, writes /output/*.out
node main.ts in.json out.json   # explicit paths (local testing)
```

## License

MIT — see [LICENSE](LICENSE).
