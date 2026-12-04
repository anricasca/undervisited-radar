// Undervisited Radar — breakout forecaster for make.fun
// "Undervisited Radar: Rank the Next Roblox Breakout"
//
// Reads one snapshot ({"snapshot_date", "games": [...]}) from /input/<id>.in
// and writes {"ranked": [...]} (at most 10 eligible game ids, likeliest first)
// to /output/<id>.out. Deterministic, no network, no randomness.
//
// Model: a logistic breakout-probability score fitted on the kit's 12 public
// practice snapshots (p01-p12, 68 breakouts among 2,325 eligible games).
// Leave-one-snapshot-out validation of this exact model + decision rule:
// mean checker score 0.630, 10/12 practice cases at or above the 0.4 bar
// (full-fit mean 0.626, 10/12 at or above the bar; dev total 84/100).
// Naive baselines on the same cases score 0.03-0.06.
//
// What the model learned (see BUILD.md in the bounty workdir for the full
// record):
//  - Breakouts keep growing exponentially through their whole active window;
//    one-day launch spikes that then go flat do not. So the growth slope is
//    fitted on the ACTIVE (non-zero) days only, with the last-day spike
//    capped at 3x the median active day, and the slope is shrunk toward
//    zero when a game has only 2-4 active days (a 2-point fit is noise).
//  - The fitted slope projects the next 30 days; the projection is compared
//    with the visits still needed to reach 100,000 (log_proj).
//  - No breakout in the practice set is older than 60 days; staying power
//    shows in the favorites share and the session length.
//  - The platform drift (established games' last-3-days vs first-3-days
//    visits) separates the week kinds: nothing-weeks drift 0.85-0.88,
//    breakout weeks 0.98-1.57. Below 0.93 the entry emits an empty list —
//    the nothing-week guard (worth 10 points; any pick on such a week
//    scores 0).
//  - In a flat/quiet week (drift < 1.15) at most 5 picks are emitted:
//    with only 2-4 breakouts, a long list dilutes the DCG score. In a
//    viral week (drift >= 1.15) up to 10 picks go out.

import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";

// ---------------------------------------------------------------------------
// Fitted logistic model (standardized features, gradient descent, lam = 1.0,
// 3000 iterations, fitted on all 12 practice snapshots).
// Feature order: log_proj, r2_s, slope_s, neg_log_age, fav, sess, log_mom,
// mono, log_cover, drift, log_nact, accel.
// ---------------------------------------------------------------------------
const W = [
  0.858728608174, -0.11155420842, 0.302772207325, 0.317086283986,
  0.362529479622, 0.189613781048, 0.365470709075, -0.084848377594,
  0.266085489809, 0.387212018682, -0.235925699163, -0.356414438972,
];
const MU = [
  -1.280700028086, 0.30874260571, 0.008119638591, -1.551636308642,
  0.052467210006, 1.389870967742, 0.0355335454, 0.516476829025,
  -1.460369340475, 1.098379617775, 1.050606823964, 0.267828303064,
];
const SD = [
  0.835302148179, 0.255958260135, 0.056853277669, 0.686942306851,
  0.029846974927, 0.77481357072, 0.289062650567, 0.199233910756,
  0.703033724704, 0.229767604984, 0.190640131974, 0.429999891558,
];
const BIAS = -4.508480458381;

// Decision rule (tuned by leave-one-snapshot-out validation).
const PROB_THRESHOLD = 0.1; // emit only games with p(breakout) >= 0.10
const DRIFT_GUARD = 0.93; // below this drift: nothing is breaking out, emit []
const DRIFT_VIRAL = 1.15; // at/above: viral week, up to 10 picks; below: 5
const MAX_PICKS = 10;
const ELIGIBLE_MAX_VISITS = 25000;
const BREAKOUT_TARGET = 100000;
const FORECAST_DAYS = 30;

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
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

// Platform drift: established (>= 25k visits) games' last-3-days visits
// over their first-3-days visits. Viral weeks drift up, nothing-weeks down.
function platformDrift(games: Game[]): number {
  let first = 0;
  let last = 0;
  let count = 0;
  for (const g of games) {
    if (g.visits < ELIGIBLE_MAX_VISITS) continue;
    const d = g.daily_visits;
    if (d.length < 3) continue;
    first += d[0] + d[1] + d[2];
    last += d[d.length - 3] + d[d.length - 2] + d[d.length - 1];
    count++;
  }
  if (count === 0) return 1;
  return (last + 1) / (first + 1);
}

function features(g: Game, drift: number): number[] {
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

  // Acceleration: second half of the window vs the first half.
  const first7 = d.slice(0, 7).reduce((a, b) => a + b, 0);
  const last7 = (n >= 14 ? d.slice(7) : d.slice(Math.floor(n / 2))).reduce(
    (a, b) => a + b,
    0,
  );
  const accel = (last7 - first7) / (sum14 + 1);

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
    g.favorites / Math.max(g.visits, 1),
    g.avg_session_min / 10,
    logMom,
    mono,
    logCover,
    drift,
    logNAct,
    accel,
  ];
}

function breakoutProbability(g: Game, drift: number): number {
  const x = features(g, drift);
  let z = BIAS;
  for (let i = 0; i < W.length; i++) {
    z += W[i] * ((x[i] - MU[i]) / SD[i]);
  }
  const zc = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-zc));
}

function rankSnapshot(snap: { games: Game[] }): string[] {
  const games = snap.games ?? [];
  const drift = platformDrift(games);
  // Nothing-week guard: platform drift this low never had a breakout in
  // the practice set (0.85-0.88 vs 0.98+ for every breakout week).
  if (drift < DRIFT_GUARD) return [];
  const cap = drift < DRIFT_VIRAL ? 5 : MAX_PICKS;
  const scored: { id: string; p: number }[] = [];
  for (const g of games) {
    if (typeof g.id !== "string") continue;
    if (!(g.visits < ELIGIBLE_MAX_VISITS)) continue;
    const p = breakoutProbability(g, drift);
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
