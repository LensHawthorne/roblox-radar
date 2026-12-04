// Roblox breakout radar — rank the under-25k-visit games most likely to reach
// 100,000 visits within 30 days of the snapshot.
//
// The idea, in one paragraph: most games in these snapshots are flat, fading,
// or one-day wonders. A single huge day followed by a decay is a spike, not a
// breakout — across the 12 public practice weeks, none of the 257 games that
// jumped more than 2.5x in a day ever broke out, while no genuine grower ever
// jumped that hard. So spike days (and the two days after them, while the
// spike decays) are thrown out before any fitting. What survives gets two
// summaries: a robust recent level (median of the last three clean days) and
// a shrunken log-linear trend over the last ten clean days — shrinkage
// matters because a new launch with one or two days of history would
// otherwise dominate on noise. Those, plus staying-power signals (what share
// of visits became favorites, session length, age, how far the game still is
// from 100k, how many days it was active at all), feed a logistic model
// whose weights were fitted on the 2,325 eligible games of the practice
// weeks (68 breakouts). The output list adapts to the week: a game enters
// only at P >= 0.30, and when even the best candidate sits below 0.40 the
// answer is empty — on quiet and no-breakout weeks that restraint is what
// saves the score, because wrong picks cost points.
//
// The program reads one snapshot from /input/<id>.in and writes
// {"ranked": [...]} to /output/<id>.out (argv paths override, for local
// testing; the harness may instead pass the directories as
// MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR, which win over the defaults).
// Deterministic, dependency-free, and fast.

import { readdirSync, readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { join, basename } from "node:path";

// --- fitted model (logistic regression on the 12 practice snapshots) ---
// Intercept, per-feature coefficients, and the means/scales the features
// were standardized with during training. Order of the 12 features:
// log level, shrunk trend, trend missing, favorites share x10, session/10,
// log age, log gap to 100k, log (30-day level / gap), active days,
// trend x log level, log level x favorites share x10, supporting points.
const INTERCEPT = -5.779119947331086;
const COEF = [
  0.9028694653293796, -0.26963507248894897, 0.4418913414571746,
  0.06361951751159056, 0.30229745007454917, -0.08605878871924183,
  0.3840745467010629, 0.8733587376453495, 0.40816447508842685,
  1.2413774975492635, 0.3726213892963464, 0.18433030544926712,
];
const MEAN = [
  4.584416122902439, 0.006042122547399555, 0.022795698924731184,
  0.5246721000601701, 1.3898709677419345, 3.5727746340272803,
  11.446982157075968, -3.459044447401382, 11.931612903225806,
  0.035929896380138854, 2.41370640025023, 8.848172043010752,
];
const SCALE = [
  1.521925976979469, 0.05949344070504612, 0.14925165002526875,
  0.298469749266367, 0.7748135707201969, 1.5817431155028097,
  0.07147674885333805, 1.5444444347711566, 4.0277599340967605,
  0.32699945400430663, 1.6559407022648567, 2.558175150264998,
];

// Decision thresholds, tuned by leave-one-snapshot-out cross-validation.
const PICK_AT = 0.3; // list a game only at P(breakout) >= 0.30
const GATE_AT = 0.4; // answer [] when the best candidate is below 0.40
const MAX_LIST = 10;
const ELIGIBLE_UNDER = 25000;
const GOAL = 100000;
const SPIKE_JUMP = 2.5; // day-over-day jump that marks a spike

type Game = {
  id: string;
  visits: number;
  favorites?: number;
  avg_session_min?: number;
  days_since_release?: number;
  daily_visits: number[];
};

function midPoint(values: number[]): number {
  const ordered = [...values].sort((a, b) => a - b);
  const half = ordered.length >> 1;
  return ordered.length % 2 === 1
    ? ordered[half]
    : (ordered[half - 1] + ordered[half]) / 2;
}

// Least-squares slope of log(value) against the day index, or null when the
// points cannot support a slope (fewer than two, or a degenerate spread).
function logLinearSlope(points: Array<[number, number]>): number | null {
  const n = points.length;
  if (n < 2) return null;
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (const [day, value] of points) {
    const y = Math.log(value);
    sx += day; sy += y; sxx += day * day; sxy += day * y;
  }
  const denom = n * sxx - sx * sx;
  if (denom === 0) return null;
  return (n * sxy - sx * sy) / denom;
}

// Drop spike days and the two days after each spike; keep [day, visits]
// pairs with a positive count. A spike is a day jumping >2.5x the day
// before it.
function cleanSeries(series: number[]): Array<[number, number]> {
  const tainted = new Set<number>();
  for (let i = 1; i < series.length; i++) {
    if (series[i - 1] > 0 && series[i] > SPIKE_JUMP * series[i - 1]) {
      for (let k = i; k < Math.min(series.length, i + 3); k++) tainted.add(k);
    }
  }
  const kept: Array<[number, number]> = [];
  for (let i = 0; i < series.length; i++) {
    if (!tainted.has(i) && series[i] > 0) kept.push([i, series[i]]);
  }
  return kept;
}

// The 12 model features for one game, or null when the game carries too
// little usable history to score.
function gameFeatures(g: Game): number[] | null {
  const series = Array.isArray(g.daily_visits) ? g.daily_visits : [];
  if (series.length === 0) return null;
  const kept = cleanSeries(series);
  if (kept.length === 0) return null;

  const recent = kept.slice(-3).map(([, v]) => v);
  const level = midPoint(recent);
  if (level <= 0) return null;

  const window = kept.slice(-10);
  const slope = logLinearSlope(window);
  const support = window.length;
  const trend = slope === null ? 0 : slope * (support / (support + 3));
  const noTrend = slope === null ? 1 : 0;

  const total = g.visits || 0;
  const favShare = total > 0 ? (g.favorites || 0) / total : 0;
  const session = g.avg_session_min || 0;
  const age = g.days_since_release || 14;
  const gap = GOAL - total;
  const activeDays = series.filter((v) => v > 0).length;
  const logLevel = Math.log(Math.max(1, level));

  return [
    logLevel,
    trend,
    noTrend,
    favShare * 10,
    session / 10,
    Math.log(Math.max(1, age)),
    Math.log(Math.max(1, gap)),
    Math.log(Math.max(1e-3, (level * 30) / gap)),
    activeDays,
    trend * logLevel,
    logLevel * favShare * 10,
    support,
  ];
}

// P(breakout) for one eligible game, or null when it cannot be scored.
function breakoutChance(g: Game): number | null {
  const feats = gameFeatures(g);
  if (feats === null) return null;
  let z = INTERCEPT;
  for (let i = 0; i < COEF.length; i++) {
    z += COEF[i] * ((feats[i] - MEAN[i]) / SCALE[i]);
  }
  z = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-z));
}

function resolvePaths(): [string, string] {
  if (process.argv.length >= 4) return [process.argv[2], process.argv[3]];
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const inputs = readdirSync(inDir).filter((f) => f.endsWith(".in")).sort();
  if (inputs.length === 0) throw new Error(`no .in file under ${inDir}`);
  const id = basename(inputs[0], ".in");
  return [join(inDir, inputs[0]), join(outDir, id + ".out")];
}

function main(): void {
  const [inPath, outPath] = resolvePaths();
  const snap = JSON.parse(readFileSync(inPath, "utf8"));
  const games: Game[] = Array.isArray(snap?.games) ? snap.games : [];

  const scored: Array<{ p: number; id: string }> = [];
  for (const g of games) {
    if (typeof g?.id !== "string") continue;
    if ((g.visits ?? 0) >= ELIGIBLE_UNDER) continue;
    const p = breakoutChance(g);
    if (p === null) continue;
    scored.push({ p, id: g.id });
  }
  // Surest first; the id breaks ties so the output is deterministic.
  scored.sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));

  let ranked: string[] = [];
  if (scored.length > 0 && scored[0].p >= GATE_AT) {
    ranked = scored
      .filter((s) => s.p >= PICK_AT)
      .slice(0, MAX_LIST)
      .map((s) => s.id);
  }

  const dir = outPath.slice(0, outPath.lastIndexOf("/"));
  if (dir && !existsSync(dir)) mkdirSync(dir, { recursive: true });
  writeFileSync(outPath, JSON.stringify({ ranked }) + "\n", "utf8");
}

main();
