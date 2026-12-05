// Undervisited Radar v3 — breakout forecaster for make.fun
// "Undervisited Radar: Rank the Next Roblox Breakout"
//
// Reads one snapshot ({"snapshot_date", "games": [...]}) from /input/<id>.in
// and writes {"ranked": [...]} (at most 10 eligible game ids, likeliest first)
// to /output/<id>.out. Deterministic, no network, no randomness.
//
// Model: a logistic breakout-probability score fitted on the kit's 12 public
// practice snapshots (p01-p12, 68 breakouts among 2,325 eligible games).
// Leave-one-snapshot-out validation of this exact model + decision rule:
// mean checker score 0.6567, 10/12 practice cases at or above the 0.4 bar;
// full-fit (in-sample) mean 0.6610, 11/12 at or above the bar, dev total
// 92/100 (ex1 + 11 practice cases). Naive baselines score 0.03-0.06.
//
// What changed since v2 (dev 84/100, round 1 rank 5173/6338, score 84 —
// 14 of 15 breakout weeks passed, BOTH nothing-weeks failed):
//  - Nothing-week detection no longer trusts the aggregate drift. The
//    aggregate (established games' summed last-3 over first-3 visits) is
//    dominated by a handful of huge games: resampling the established set
//    moves it by +-0.05..0.24, wider than the whole nothing-to-quiet gap,
//    so a hidden nothing-week can read above the old 0.93 guard. The v3
//    guard uses the MEDIAN per-game drift instead: the median last-3/first-3
//    ratio and the median last-7/first-7 ratio over established games, whose
//    resampling spread is ~0.02. A week is treated as a nothing-week (emit
//    []) only when (median3 + median7) / 2 < 0.85. On the dev set the
//    nothing-weeks read 0.80-0.83 and the lowest breakout week reads 0.90;
//    bootstrap resampling never flips either side.
//  - Growth is credited only when it is steady: a 13th feature,
//    slope x R-squared, carries most of the slope weight, so a steep but
//    erratic climb no longer outranks a steadier one.
//  - Two outlier caps: session length is capped at 25 minutes and the
//    favorites share at 0.12, so one extreme value cannot dominate a rank.
//  - Acceleration is 0 (neutral) for games with no visits in the first 7
//    days: the old formula returned 1.0 there, an artifact of an empty
//    first half, not measured acceleration.
//  - The emission threshold is 0.12 (was 0.10).
//  - Kept from v2: the active-window log-linear slope (spike-capped at 3x
//    the median active day, shrunk for short windows), the 30-day projection
//    against the visits still needed to reach 100,000, the active-day count
//    floored at 4, and the pick cap of 5 in flat weeks (aggregate drift
//    below 1.15) vs 10 in viral weeks.

import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";

// ---------------------------------------------------------------------------
// Fitted logistic model (standardized features, gradient descent, lam = 1.0,
// 3000 iterations, fitted on all 12 practice snapshots).
// Feature order: log_proj, r2_s, slope_s, neg_log_age, fav, sess, log_mom,
// mono, log_cover, drift, log_nact, accel, slope_r2.
// ---------------------------------------------------------------------------
const W = [
  0.735614439601, -0.172976372254, 0.093237732648, 0.206743393367,
  0.343527178866, 0.292852173053, 0.198162001723, -0.144834573617,
  0.389013508697, 0.363787329667, -0.029883696906, -0.429193074084,
  0.609540157975,
];
const MU = [
  -1.280700028086, 0.30874260571, 0.008119638591, -1.551636308642,
  0.051764136824, 1.341058064516, 0.0355335454, 0.516476829025,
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

// Decision rule (tuned by leave-one-snapshot-out validation).
const PROB_THRESHOLD = 0.12; // emit only games with p(breakout) >= 0.12
const NOTHING_COMPOSITE = 0.85; // below this median-drift composite: emit []
const DRIFT_VIRAL = 1.15; // at/above this aggregate drift: up to 10 picks; below: 5
const MAX_PICKS = 10;
const ELIGIBLE_MAX_VISITS = 25000;
const BREAKOUT_TARGET = 100000;
const FORECAST_DAYS = 30;
const SESSION_CAP_MIN = 25; // session lengths above this are capped
const FAV_CAP = 0.12; // favorites shares above this are capped

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

type WeekStats = {
  aggDrift: number; // established games' summed last-3 over first-3 visits
  composite: number; // (median per-game drift, 3-day + 7-day) / 2
};

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const s = [...values].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

// Ordinary least squares of log(y + 1) on x; returns [slope, rSquared].
function logFit(xs: number[], ys: number[]): [number, number] {
  const n = xs.length;
  if (n < 2) return [0, 0];
  const ly = ys.map((v) => Math.log(v + 1));
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ly.reduce((a, b) => a + b, 0) / n;
  let sxx = 0;
  let sxy = 0;
  for (let i = 0; i < n; i++) {
    sxx += (xs[i] - mx) * (xs[i] - mx);
    sxy += (xs[i] - mx) * (ly[i] - my);
  }
  if (sxx === 0) return [0, 0];
  const slope = sxy / sxx;
  const intercept = my - slope * mx;
  let ssTot = 0;
  let ssRes = 0;
  for (let i = 0; i < n; i++) {
    const pred = slope * xs[i] + intercept;
    ssTot += (ly[i] - my) * (ly[i] - my);
    ssRes += (ly[i] - pred) * (ly[i] - pred);
  }
  return [slope, ssTot > 0 ? 1 - ssRes / ssTot : 0];
}

// Week-kind signals from the established (>= 25k visits) games. Two
// statistics are computed: the aggregate drift (sums, used as a model
// feature and for the pick cap) and the median per-game drift over two
// windows (used for the nothing-week guard — the median is stable where
// the aggregate is dominated by the biggest games).
function weekStats(games: Game[]): WeekStats {
  const established = games.filter((g) => g.visits >= ELIGIBLE_MAX_VISITS);
  if (established.length === 0) return { aggDrift: 1, composite: 1 };
  const windowRatio = (g: Game, w: number): number => {
    const d = g.daily_visits;
    const first = d.slice(0, w).reduce((a, b) => a + b, 0) + 1;
    const last = d.slice(-w).reduce((a, b) => a + b, 0) + 1;
    return last / first;
  };
  let first3 = 0;
  let last3 = 0;
  for (const g of established) {
    const d = g.daily_visits;
    first3 += d.slice(0, 3).reduce((a, b) => a + b, 0);
    last3 += d.slice(-3).reduce((a, b) => a + b, 0);
  }
  const med3 = median(established.map((g) => windowRatio(g, 3)));
  const med7 = median(established.map((g) => windowRatio(g, 7)));
  return { aggDrift: (last3 + 1) / (first3 + 1), composite: (med3 + med7) / 2 };
}

function features(g: Game, ws: WeekStats): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const sum14 = d.reduce((a, b) => a + b, 0);

  // Active window: days with visits > 0 (a game released < 14 days ago has
  // leading zeros that must not count as flat history).
  const idx: number[] = [];
  const act: number[] = [];
  for (let i = 0; i < n; i++) {
    if (d[i] > 0) {
      idx.push(i);
      act.push(d[i]);
    }
  }
  const nAct = act.length;

  // Cap one-day spikes at 3x the median active day: a spike that fades is
  // not growth, and it must not inflate the slope or the recent rate.
  let capped = act;
  if (nAct >= 3) {
    const cap = Math.max(3 * median(act), 1);
    capped = act.map((v) => Math.min(v, cap));
  }

  // Log-linear growth slope over the active days, shrunk toward zero when
  // the active window is short (a 2-point fit carries almost no signal).
  let slopeS = 0;
  let r2S = 0;
  if (nAct >= 2) {
    const [slopeA, r2A] = logFit(idx, capped);
    const shrink = (nAct - 1) / (nAct + 2);
    slopeS = slopeA * shrink;
    r2S = r2A * shrink;
  }

  // Project the next 30 days if the active exponential trend continues,
  // and compare with the visits still needed to reach 100,000.
  const lastVal = nAct > 0 ? capped[nAct - 1] : 0;
  let proj = lastVal * FORECAST_DAYS;
  if (slopeS > 0) {
    proj = 0;
    for (let t = 0; t < FORECAST_DAYS; t++) {
      proj += lastVal * Math.exp(slopeS * (t + 1));
    }
  }
  const need = BREAKOUT_TARGET - g.visits;
  const projCover = need > 0 ? proj / need : 0;
  const logProj = Math.log10(Math.max(projCover, 1e-3));

  // Momentum: last-3 active days vs first-3 active days (clamped).
  let mom = 1;
  if (nAct >= 3) {
    const first3 = (capped[0] + capped[1] + capped[2]) / 3;
    const last3 = (capped[nAct - 3] + capped[nAct - 2] + capped[nAct - 1]) / 3;
    mom = last3 / (first3 + 1);
  }
  const logMom = Math.log10(Math.min(Math.max(mom, 0.05), 30));

  // Monotonicity over the active window.
  let inc = 0;
  for (let i = 1; i < nAct; i++) {
    if (capped[i] >= capped[i - 1]) inc++;
  }
  const mono = inc / Math.max(nAct - 1, 1);

  // Recent daily rate vs the daily rate the game still needs.
  const last3Raw = n >= 3 ? d[n - 3] + d[n - 2] + d[n - 1] : sum14;
  const recent = last3Raw / 3;
  const reqRate = need / FORECAST_DAYS;
  const cover = reqRate > 0 ? recent / reqRate : 0;
  const logCover = Math.log10(Math.max(cover, 1e-3));

  // Acceleration: second half of the window vs the first half. When the
  // game had no visits in the first 7 days there is no first half to
  // compare with, so acceleration is neutral (0) instead of the 1.0 the
  // raw ratio would give for an empty first half.
  const first7 = d.slice(0, 7).reduce((a, b) => a + b, 0);
  const last7 = (n >= 14 ? d.slice(7) : d.slice(Math.floor(n / 2))).reduce(
    (a, b) => a + b,
    0,
  );
  const accel = first7 === 0 ? 0 : (last7 - first7) / (sum14 + 1);

  // Favorites share and session length, capped: a single extreme value
  // (a 50-minute session, a 0.15 favorites share on a tiny game) must not
  // dominate the rank on its own.
  const fav = Math.min(g.favorites / Math.max(g.visits, 1), FAV_CAP);
  const sess = Math.min(g.avg_session_min, SESSION_CAP_MIN) / 10;

  // Active-day count, floored at 4: a game with only 1-3 days of history
  // carries almost no signal, and the raw log count would reward it —
  // the fitted weight on this feature is negative, so an un-floored
  // 1-day history scored as strong evidence for a breakout. Four active
  // days is the floor the leave-one-snapshot-out validation supports.
  const logNAct = Math.log10(Math.max(nAct, 4));

  return [
    logProj,
    r2S,
    slopeS,
    -Math.log10(Math.max(g.days_since_release, 1)),
    fav,
    sess,
    logMom,
    mono,
    logCover,
    ws.aggDrift,
    logNAct,
    accel,
    slopeS * r2S,
  ];
}

function breakoutProbability(g: Game, ws: WeekStats): number {
  const x = features(g, ws);
  let z = BIAS;
  for (let i = 0; i < W.length; i++) {
    z += W[i] * ((x[i] - MU[i]) / SD[i]);
  }
  const zc = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-zc));
}

function rankSnapshot(snap: { games: Game[] }): string[] {
  const games = snap.games ?? [];
  const ws = weekStats(games);
  // Nothing-week guard: when the median established game is still
  // shrinking across both the 3-day and the 7-day windows, no game in
  // the snapshot is breaking out — emitting any pick scores 0 on such a
  // week, so the answer is the empty list.
  if (ws.composite < NOTHING_COMPOSITE) return [];
  const cap = ws.aggDrift < DRIFT_VIRAL ? 5 : MAX_PICKS;
  const scored: { id: string; p: number }[] = [];
  for (const g of games) {
    if (typeof g.id !== "string") continue;
    if (!(g.visits < ELIGIBLE_MAX_VISITS)) continue;
    const p = breakoutProbability(g, ws);
    if (p >= PROB_THRESHOLD) scored.push({ id: g.id, p });
  }
  scored.sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  return scored.slice(0, cap).map((s) => s.id);
}

function processFile(inPath: string, outPath: string): void {
  const snap = JSON.parse(readFileSync(inPath, "utf8"));
  const ranked = rankSnapshot(snap);
  writeFileSync(outPath, JSON.stringify({ ranked }) + "\n", "utf8");
}

function main(): void {
  const [inArg, outArg] = process.argv.slice(2);
  if (inArg) {
    // Explicit paths (local testing): node main.ts <input> [<output>].
    const outPath =
      outArg ?? join("/tmp", `${basename(inArg).replace(/\.in$/, "")}.out`);
    processFile(inArg, outPath);
    return;
  }
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const dir = existsSync(inputDir)
    ? inputDir
    : existsSync("./input")
      ? "./input"
      : null;
  if (dir === null) {
    console.error(`no input directory found (looked for ${inputDir} and ./input)`);
    process.exit(1);
  }
  mkdirSync(outputDir, { recursive: true });
  const files = readdirSync(dir)
    .filter((f) => f.endsWith(".in"))
    .sort();
  for (const f of files) {
    const id = f.replace(/\.in$/, "");
    processFile(join(dir, f), join(outputDir, `${id}.out`));
  }
}

main();
