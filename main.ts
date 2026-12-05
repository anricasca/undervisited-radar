// Undervisited Radar v3 — breakout forecaster for make.fun's
// "Undervisited Radar: Rank the Next Roblox Breakout" bounty.
//
// Reads one snapshot of Roblox game records and writes the ranked
// shortlist of games under 25,000 visits most likely to pass 100,000
// visits in the following 30 days: at most 10 ids, likeliest first,
// or an empty list when the week looks like a nothing-week.
//
// Model: logistic breakout probability over 13 standardized features,
// fitted on the kit's 12 public practice snapshots (68 breakouts among
// 2,325 eligible games; gradient descent, lam = 1.0, 3000 iterations).
// Validation of this exact model + rule: LOSO mean 0.6567 (10/12 cases
// at or above the 0.4 bar), full-fit mean 0.661, dev grade-local 92/100
// (12/13: ex1 + 11 practice cases; p01 stays 0.00, an irreducible miss).
//
// What v3 changes over v2 (LOSO 0.630, dev 84/100):
//  - Nothing-week guard is now the MEDIAN per-game drift of established
//    games, not the aggregate sum: emit [] when (med3 + med7) / 2 < 0.85.
//    The aggregate drift is dominated by a few huge games (bootstrap SD
//    0.05-0.24, wider than the nothing-to-quiet gap), so it missed both
//    hidden nothing-weeks in round 1; the median drift is ~5x stabler
//    (bootstrap SD 0.016-0.044) and separates dev nothing-weeks
//    (composite 0.80-0.83) from the lowest breakout week (0.90) with
//    margin on both sides. The aggregate drift stays only as a model
//    feature and for the 5/10 pick cap.
//  - New feature slope x R^2: a game must grow steeply AND steadily.
//  - Session length capped at 25 min and favorites share capped at
//    0.12, so one extreme value cannot dominate the score.
//  - Acceleration is 0 (neutral) when a game's first 7 days are all
//    zero; the old value was a +1.0 artifact for 1-2 day histories.
//  - Emission threshold raised to 0.12.
//
// Entry point: node main.ts (reads /input/*.in, writes /output/*.out),
// or node main.ts <in.json> <out.json> for local testing. Node 22,
// no dependencies, no network, deterministic.

import * as fs from "node:fs";
import * as path from "node:path";

type Game = {
  id: string;
  name: string;
  creator: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

type Snapshot = { snapshot_date: string; games: Game[] };

// Fitted constants, candidate A (full precision from the fit script).
// Feature order: log_proj, r2_s, slope_s, neg_log_age, fav, sess,
// log_mom, mono, log_cover, drift, log_nact, accel, slope_r2.
const W = [
  0.735614439601, -0.172976372254, 0.093237732648, 0.206743393367,
  0.343527178866, 0.292852173053, 0.198162001723, -0.144834573617,
  0.389013508697, 0.363787329667, -0.029883696906, -0.429193074084,
  0.609540157975,
];
const MU = [
  -1.280700028086, 0.308742605710, 0.008119638591, -1.551636308642,
  0.051764136824, 1.341058064516, 0.035533545400, 0.516476829025,
  -1.460369340475, 1.098379617775, 1.050606823964, 0.103003736768,
  0.004317943708,
];
const SD = [
  0.835302148179, 0.255958260135, 0.056853277669, 0.686942306851,
  0.027738350278, 0.665169457643, 0.289062650567, 0.199233910756,
  0.703033724704, 0.229767604984, 0.190640131974, 0.285538293287,
  0.035063467397,
];
const BIAS = -4.528817508358;

// Decision rule.
const THRESHOLD = 0.12; // minimum breakout probability to emit a pick
const GUARD = 0.85; // (med3 + med7) / 2 below this -> nothing-week, emit []
const CAP_BOUNDARY = 1.15; // aggregate drift below this -> at most 5 picks
const ESTABLISHED = 25000; // visits at/above this mark a game established
const TARGET = 100000; // visits a breakout must reach within 30 days

function sum(xs: number[]): number {
  let total = 0;
  for (const x of xs) total += x;
  return total;
}

function median(xs: number[]): number {
  const ordered = [...xs].sort((a, b) => a - b);
  const mid = ordered.length >> 1;
  return ordered.length % 2 === 1
    ? ordered[mid]
    : (ordered[mid - 1] + ordered[mid]) / 2;
}

// Ordinary least squares of log(visits + 1) against day index, over the
// game's active days. Returns the growth slope and the fit quality R^2.
function logFit(days: number[], visits: number[]): { slope: number; r2: number } {
  const n = days.length;
  const logged = visits.map((v) => Math.log(v + 1));
  const dayMean = sum(days) / n;
  const logMean = sum(logged) / n;
  let cross = 0;
  let daySpread = 0;
  let totalSpread = 0;
  for (let i = 0; i < n; i++) {
    const dt = days[i] - dayMean;
    cross += dt * (logged[i] - logMean);
    daySpread += dt * dt;
    totalSpread += (logged[i] - logMean) ** 2;
  }
  const slope = daySpread > 0 ? cross / daySpread : 0;
  const intercept = logMean - slope * dayMean;
  let residual = 0;
  for (let i = 0; i < n; i++) {
    const err = logged[i] - (slope * days[i] + intercept);
    residual += err * err;
  }
  return { slope, r2: totalSpread > 0 ? 1 - residual / totalSpread : 0 };
}

type WeekStats = { agg3: number; med3: number; med7: number; composite: number };

// Week-kind statistics from the established games (>= 25k visits).
// ratio(g, w) is (last-w + 1) / (first-w + 1) of daily visits.
function weekStats(games: Game[]): WeekStats {
  const established = games.filter((g) => g.visits >= ESTABLISHED);
  if (established.length === 0) {
    return { agg3: 1, med3: 1, med7: 1, composite: 1 };
  }
  const ratio = (g: Game, w: number): number =>
    (sum(g.daily_visits.slice(-w)) + 1) / (sum(g.daily_visits.slice(0, w)) + 1);
  const first3 = sum(established.map((g) => sum(g.daily_visits.slice(0, 3))));
  const last3 = sum(established.map((g) => sum(g.daily_visits.slice(-3))));
  const med3 = median(established.map((g) => ratio(g, 3)));
  const med7 = median(established.map((g) => ratio(g, 7)));
  return { agg3: (last3 + 1) / (first3 + 1), med3, med7, composite: (med3 + med7) / 2 };
}

// The 13 model features for one game, in W/MU/SD order. Growth is
// measured on the ACTIVE (non-zero) window only, so leading zeros do
// not fake a trend; one-day spikes are capped at 3x the median active
// day, and slope/R^2 are shrunk toward zero on short histories.
function features(g: Game, ws: WeekStats): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const total14 = sum(d);
  const activeDays: number[] = [];
  const activeVisits: number[] = [];
  d.forEach((v, i) => {
    if (v > 0) {
      activeDays.push(i);
      activeVisits.push(v);
    }
  });
  const na = activeVisits.length;

  let capped = activeVisits;
  if (na >= 3) {
    const spikeCap = Math.max(3 * median(activeVisits), 1);
    capped = activeVisits.map((v) => Math.min(v, spikeCap));
  }
  let rawSlope = 0;
  let rawR2 = 0;
  if (na >= 2) {
    const fit = logFit(activeDays, capped);
    rawSlope = fit.slope;
    rawR2 = fit.r2;
  }
  const shrink = na >= 2 ? (na - 1) / (na + 2) : 0;
  const slopeS = rawSlope * shrink;
  const r2S = rawR2 * shrink;

  // 30-day projection from the last (capped) active day at the fitted
  // slope, against the visits still needed to reach 100k.
  const lastDay = capped.length > 0 ? capped[capped.length - 1] : 0;
  let projected = lastDay * 30;
  if (slopeS > 0) {
    projected = 0;
    for (let t = 0; t < 30; t++) projected += lastDay * Math.exp(slopeS * (t + 1));
  }
  const need = TARGET - g.visits;
  const projCover = need > 0 ? projected / need : 0;

  // Momentum: mean of the last 3 active days over the first 3.
  const momentum =
    na >= 3
      ? sum(capped.slice(-3)) / 3 / (sum(capped.slice(0, 3)) / 3 + 1)
      : 1;

  // Monotonicity: share of active-day steps that do not fall.
  let rises = 0;
  for (let i = 1; i < na; i++) if (capped[i] >= capped[i - 1]) rises++;
  const mono = rises / Math.max(na - 1, 1);

  // Recent daily rate against the rate needed to reach 100k in 30 days.
  const recentRate = sum(d.slice(-3)) / 3;
  const requiredRate = need / 30;
  const cover = requiredRate > 0 ? recentRate / requiredRate : 0;

  // Acceleration: second-half minus first-half visits, over the total.
  // A game with zero visits in its first 7 days has no meaningful
  // acceleration — it reads 0 (neutral), not the +1 artifact of v2.
  const firstWeek = sum(d.slice(0, 7));
  const secondHalf = n >= 14 ? sum(d.slice(7)) : sum(d.slice(Math.floor(n / 2)));
  const accel = firstWeek === 0 ? 0 : (secondHalf - firstWeek) / (total14 + 1);

  // Favorites share and session length, capped so one extreme value
  // cannot dominate the score (v3 outlier caps).
  const fav = Math.min(g.favorites / Math.max(g.visits, 1), 0.12);
  const sess = Math.min(g.avg_session_min, 25) / 10;

  return [
    Math.log10(Math.max(projCover, 1e-3)),
    r2S,
    slopeS,
    -Math.log10(Math.max(g.days_since_release, 1)),
    fav,
    sess,
    Math.log10(Math.max(Math.min(momentum, 30), 0.05)),
    mono,
    Math.log10(Math.max(cover, 1e-3)),
    ws.agg3,
    Math.log10(Math.max(na, 4)),
    accel,
    slopeS * r2S,
  ];
}

// Logistic breakout probability for one game's feature vector.
function breakoutProbability(feats: number[]): number {
  let z = BIAS;
  for (let i = 0; i < W.length; i++) {
    z += ((feats[i] - MU[i]) / SD[i]) * W[i];
  }
  const clipped = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-clipped));
}

// Rank one snapshot. A nothing-week (median-drift composite under the
// guard) emits an empty list; otherwise the eligible games are ranked
// by breakout probability and the top picks above the threshold are
// emitted — at most 5 in a flat/quiet week, up to 10 in a viral one.
function rankSnapshot(snap: Snapshot): string[] {
  const ws = weekStats(snap.games);
  if (ws.composite < GUARD) return [];
  const scored = snap.games
    .filter((g) => g.visits < ESTABLISHED)
    .map((g) => ({ id: g.id, p: breakoutProbability(features(g, ws)) }))
    .sort((a, b) => b.p - a.p);
  const cap = ws.agg3 < CAP_BOUNDARY ? 5 : 10;
  return scored
    .filter((s) => s.p >= THRESHOLD)
    .slice(0, cap)
    .map((s) => s.id);
}

function processFile(inPath: string, outPath: string): void {
  const snap = JSON.parse(fs.readFileSync(inPath, "utf8")) as Snapshot;
  const ranked = rankSnapshot(snap);
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, JSON.stringify({ ranked }) + "\n");
}

function main(): void {
  const args = process.argv.slice(2);
  if (args.length >= 2) {
    processFile(args[0], args[1]);
    return;
  }
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  for (const file of fs.readdirSync(inDir)) {
    if (!file.endsWith(".in")) continue;
    processFile(
      path.join(inDir, file),
      path.join(outDir, file.replace(/\.in$/, ".out")),
    );
  }
}

main();
