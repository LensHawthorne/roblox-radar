// Undervisited Radar: rank the Roblox games most likely to pass 100,000 visits
// within 30 days after the snapshot.
//
// How it works (all fitted on the 12 public practice snapshots p01-p12):
//
//  1. Spike excision. One-day spikers are the big trap in this data: a flat game
//     jumps 16-40x on a single day, decays over the next two days, and never
//     breaks out (0 of 257 such games in the practice set broke out, while every
//     genuine grower never jumps more than ~2.4x in a day). So any day whose
//     visits exceed 2.5x the previous day marks that day plus the next two as
//     contaminated, and they are dropped from the level/trend fit.
//  2. Level and trend. L is the median of the last 3 clean daily counts (robust
//     to a spike sitting in the last days). The trend is the log-linear slope of
//     the last up-to-10 clean daily counts, shrunk toward zero by the number of
//     points that support it (a 2-point slope is mostly noise), because new
//     launches with 1-2 days of history otherwise dominate on noise.
//  3. A logistic model turns [level, shrunk trend, favorites share, session
//     length, age, gap to 100k, ...] into P(breakout). Its weights were fitted
//     by gradient descent (L2 = 1.0) on all eligible games of the 12 practice
//     snapshots (2,325 games, 68 breakouts) and are hard-coded below, together
//     with the feature means/scales used in training.
//  4. Output rule. The score punishes wrong picks, and punishes them hardest
//     on quiet weeks (few breakouts), so the list length adapts: a game is
//     listed only when P >= 0.30, at most 10, and when no game reaches
//     P >= 0.40 the list is empty (on the practice set the no-breakout weeks'
//     best candidate stays below 0.40 while every breakout week's best is
//     above it). Leave-one-snapshot-out cross-validation of this whole rule on
//     the practice set: mean score 0.55, 9 of 12 cases pass at bar 0.4, versus
//     0.06 / 0 of 12 for the last-day top-10 baseline and 0.05 / 0 of 12 for
//     the total-visits top-10 baseline.
//
// The program reads /input/<id>.in and writes /output/<id>.out (argv paths
// override, for local testing). Under the process driver the mounts are
// passed as MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR instead, so those win
// over the /input and /output defaults. Deterministic, dependency-free, fast.

import { readdirSync, readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { join, basename } from "node:path";

// --- fitted constants (logistic regression on the 12 practice snapshots) ---
const BIAS = -5.779119947331086;
const W = [
  0.9028694653293796, -0.26963507248894897, 0.4418913414571746,
  0.06361951751159056, 0.30229745007454917, -0.08605878871924183,
  0.3840745467010629, 0.8733587376453495, 0.40816447508842685,
  1.2413774975492635, 0.3726213892963464, 0.18433030544926712,
];
const MU = [
  4.584416122902439, 0.006042122547399555, 0.022795698924731184,
  0.5246721000601701, 1.3898709677419345, 3.5727746340272803,
  11.446982157075968, -3.459044447401382, 11.931612903225806,
  0.035929896380138854, 2.41370640025023, 8.848172043010752,
];
const SD = [
  1.521925976979469, 0.05949344070504612, 0.14925165002526875,
  0.298469749266367, 0.7748135707201969, 1.5817431155028097,
  0.07147674885333805, 1.5444444347711566, 4.0277599340967605,
  0.32699945400430663, 1.6559407022648567, 2.558175150264998,
];

// Decision thresholds, tuned by leave-one-snapshot-out CV on the practice set.
const PICK_MIN = 0.3; // list a game only when P(breakout) >= 0.30
const GATE_MIN = 0.4; // output [] when the best candidate is below 0.40
const MAX_PICKS = 10;
const ELIGIBLE_MAX = 25000;
const TARGET = 100000;
const JUMP = 2.5; // day-over-day jump that marks a spike (see header)

type Game = {
  id: string;
  visits: number;
  favorites?: number;
  avg_session_min?: number;
  days_since_release?: number;
  daily_visits: number[];
};

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

// Least-squares slope of log(value) against day index, over the given points.
function logSlope(pts: Array<[number, number]>): number | null {
  if (pts.length < 2) return null;
  let n = pts.length;
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (const [x, v] of pts) {
    const y = Math.log(v);
    sx += x; sy += y; sxx += x * x; sxy += x * y;
  }
  const den = n * sxx - sx * sx;
  if (den === 0) return null;
  return (n * sxy - sx * sy) / den;
}

// Score one eligible game: P(breakout) in [0, 1], or null when unusable.
function breakoutProb(g: Game): number | null {
  const d = Array.isArray(g.daily_visits) ? g.daily_visits : [];
  const n = d.length;
  if (n === 0) return null;

  // Mark spike days (a >2.5x jump) and the two following days as contaminated.
  const bad = new Set<number>();
  for (let i = 1; i < n; i++) {
    if (d[i - 1] > 0 && d[i] > JUMP * d[i - 1]) {
      for (let k = i; k < Math.min(n, i + 3); k++) bad.add(k);
    }
  }
  const keep: Array<[number, number]> = [];
  for (let i = 0; i < n; i++) {
    if (!bad.has(i) && d[i] > 0) keep.push([i, d[i]]);
  }
  if (keep.length === 0) return null;

  // Robust recent level: median of the last 3 clean daily counts.
  const lastVals = keep.slice(-3).map(([, v]) => v);
  const level = median(lastVals);
  if (level <= 0) return null;

  // Trend over the last up-to-10 clean counts, shrunk by its support.
  const tail = keep.slice(-10);
  const slope = logSlope(tail);
  const npts = tail.length;
  const shrunk = slope === null ? 0 : slope * (npts / (npts + 3));
  const missing = slope === null ? 1 : 0;

  const visits = g.visits || 0;
  const fav = visits > 0 ? (g.favorites || 0) / visits : 0;
  const sess = g.avg_session_min || 0;
  const dsr = g.days_since_release || 14;
  const gap = TARGET - visits;
  const active = d.filter((v) => v > 0).length;

  const logL = Math.log(Math.max(1, level));
  const x = [
    logL,
    shrunk,
    missing,
    fav * 10,
    sess / 10,
    Math.log(Math.max(1, dsr)),
    Math.log(Math.max(1, gap)),
    Math.log(Math.max(1e-3, (level * 30) / gap)),
    active,
    shrunk * logL,
    logL * fav * 10,
    npts,
  ];
  let z = BIAS;
  for (let i = 0; i < W.length; i++) z += W[i] * ((x[i] - MU[i]) / SD[i]);
  z = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-z));
}

function main(): void {
  // Input discovery: argv paths win; otherwise the single *.in under /input.
  let inPath: string;
  let outPath: string;
  if (process.argv.length >= 4) {
    inPath = process.argv[2];
    outPath = process.argv[3];
  } else {
    const dir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
    const outDir0 = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
    const files = readdirSync(dir).filter((f) => f.endsWith(".in")).sort();
    if (files.length === 0) throw new Error(`no .in file under ${dir}`);
    const id = basename(files[0], ".in");
    inPath = join(dir, files[0]);
    outPath = join(outDir0, id + ".out");
  }

  const snap = JSON.parse(readFileSync(inPath, "utf8"));
  const games: Game[] = Array.isArray(snap?.games) ? snap.games : [];

  const scored: Array<[number, string]> = [];
  for (const g of games) {
    if (typeof g?.id !== "string") continue;
    if ((g.visits ?? 0) >= ELIGIBLE_MAX) continue;
    const p = breakoutProb(g);
    if (p === null) continue;
    scored.push([p, g.id]);
  }
  // Highest probability first; id breaks ties so the output is deterministic.
  scored.sort((a, b) => b[0] - a[0] || (a[1] < b[1] ? -1 : a[1] > b[1] ? 1 : 0));

  let ranked: string[] = [];
  if (scored.length > 0 && scored[0][0] >= GATE_MIN) {
    ranked = scored.filter(([p]) => p >= PICK_MIN).slice(0, MAX_PICKS).map(([, id]) => id);
  }

  const outDir = outPath.slice(0, outPath.lastIndexOf("/"));
  if (outDir && !existsSync(outDir)) mkdirSync(outDir, { recursive: true });
  writeFileSync(outPath, JSON.stringify({ ranked }) + "\n", "utf8");
}

main();
