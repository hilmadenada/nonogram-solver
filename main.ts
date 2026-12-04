// Nonogram solver for make.fun "Build the best nonogram solver, 2 December 2026".
// Written from scratch for this bounty (own implementation of the standard
// forward/backward DP line solver + propagation + line-placement search).
// Plain JavaScript in a .ts file (no TS-only syntax), so Node 22 runs it as-is.
//
// Design:
//  - Cells: 0 unknown, 1 filled, 2 empty. Grid is one Int8Array, row-major.
//  - Line solving: exact DP (prefix/suffix feasibility) that writes every cell
//    all consistent placements of the clue agree on. O(k*L) per line.
//  - Propagation: dirty-line queue to a fixed point (solved / stuck / contradiction).
//  - Search: depth-first; branch on the whole line with the fewest consistent
//    placements (counted by a capped DP), trying each placement in turn.
//    Falls back to single-cell branching when every line has many placements.
//  - Deterministic: the budget is counted in line solves, never wall-clock
//    time, so two runs on the same set write the same bytes. No Date, no
//    Math.random anywhere in this file.
//  - Always writes a valid-format grid (unknown cells become '.') so every
//    instance counts as answered even when a search runs out of budget.
//
// Usage (as the grader runs it): node main.ts, reading /input/<id>/puzzle.txt
// and writing /output/<id>/solution.txt. Locally the two dirs can be
// overridden with MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Total work budget for the whole set, in line solves. Measured throughput
// here is ~40k line solves a second, so this is ~12-13 s on this machine,
// leaving headroom for a harder scored set and a slower grader machine
// inside the 60 s wall. (The kit advises keeping the slowest execution
// near a third of the wall.)
const TOTAL_WORK_BUDGET = 600000;
// A single puzzle may borrow at most this multiple of its fair share of the
// remaining budget: enough for a mid-size puzzle whose root probe needs
// more than its share, but not so much that the first big puzzle starves
// the other three (they all fail alike here, so an even split gives each
// the same chance on the scored set).
const BORROW_MULTIPLE = 1.5;
// Branching only enumerates a line when it has at most this many placements.
const MAX_BRANCH_PLACEMENTS = 64;
// Placement counts are capped one above that: a count of COUNT_CAP means
// "more than MAX_BRANCH_PLACEMENTS" and must never be treated as exact,
// or the search would branch on a truncated placement list and could miss
// the solution entirely.
const COUNT_CAP = MAX_BRANCH_PLACEMENTS + 1;
// How many of the most-constrained lines get their placements counted at
// each search node (counting every line each node is the main cost).
const BRANCH_SHORTLIST = 8;

// ---------------------------------------------------------------- parsing

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// ------------------------------------------------------- line solver (DP)

// Scratch buffers shared by every line solve (max line 70, max blocks ~35).
function makeScratch(maxL, maxK) {
  return {
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
    cnt: new Uint32Array((maxK + 1) * (maxL + 1)),
    prefE: new Int32Array(maxL + 1),
    prefF: new Int32Array(maxL + 1),
    canEmpty: new Uint8Array(maxL),
    fillMark: new Int32Array(maxL + 1),
  };
}

// Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY, `clue` the block
// lengths; `out` receives the forced values (UNKNOWN where not forced).
// Returns false on contradiction, true otherwise.
function solveLine(line, clue, out, ws) {
  const L = line.length;
  const k = clue.length;
  const { fwd, bwd, prefE, prefF, canEmpty, fillMark } = ws;
  // Scratch is reused across calls: clear the DP tables first. (The j>=1,
  // i=0 column of fwd and the i=L column of bwd are read but never written
  // by the recurrences below, so stale values there once produced wrong
  // answers; see test-diff.mjs.)
  fwd.fill(0);
  bwd.fill(0);
  prefE[0] = 0;
  prefF[0] = 0;
  for (let i = 0; i < L; i++) {
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
  }
  // Prefix sums are read inline below (noE(a,b) is prefE[b]-prefE[a]===0,
  // noF(a,b) is prefF[b]-prefF[a]===0); keeping them as closures here cost
  // several microseconds per line solve in the hot loop.
  const W1 = L + 1;
  const W2 = L + 2;
  // fwd[j*W1+i]: blocks 0..j-1 fit inside [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = prefF[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED ? 1 : 0;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && prefE[i] - prefE[s] === 0) {
          if (j === 1) ok = fwd[s] === 1 ? 1 : 0;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1 ? 1 : 0;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  // bwd[j*W2+i]: blocks j..k-1 fit inside [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = prefF[L] - prefF[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1 ? 1 : 0;
      if (!ok) {
        const e = i + len;
        if (e <= L && prefE[e] - prefE[i] === 0) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1 ? 1 : 0;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1 ? 1 : 0;
        }
      }
      bwd[base + i] = ok;
    }
  }
  // A cell can be empty iff some split point (j blocks before it) is feasible.
  canEmpty.fill(0, 0, L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // A cell can be filled iff some placement of some block covers it.
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (prefE[s + len] - prefE[s] !== 0) continue;
      const left = j === 0
        ? fwd[s] === 1
        : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1
        ? bwd[k * W2 + e] === 1
        : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Count the placements of `clue` consistent with `line`, capped at `cap`
// (we only need to know whether the count is small). Returns the capped count.
function countPlacements(line, clue, ws, cap) {
  const L = line.length;
  const k = clue.length;
  const { cnt, prefE, prefF } = ws;
  cnt.fill(0); // reused scratch: the j>=1, i=0 column is read, never written
  prefE[0] = 0;
  prefF[0] = 0;
  for (let i = 0; i < L; i++) {
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) cnt[i] = prefF[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? cnt[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && prefE[i] - prefE[s] === 0) {
        if (j === 1) v += cnt[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += cnt[prev + s - 1];
      }
      cnt[base + i] = v > cap ? cap : v;
    }
  }
  return cnt[k * W1 + L];
}

// Enumerate every placement of `clue` consistent with `line` into `out`
// (each placement is a Uint8Array of FILLED/EMPTY of length L). Stops after
// `limit` placements. Returns the number written.
function enumPlacements(line, clue, out, limit) {
  const L = line.length;
  const k = clue.length;
  let n = 0;
  const starts = new Int32Array(k);
  // For each block, the earliest start that respects the cells already set.
  // (A block may not cover an EMPTY cell; the gap before it may not cover
  // a FILLED cell; the cell right after a block may not be FILLED.)
  const rec = (j, minS) => {
    if (n >= limit) return;
    if (j === k) {
      // Every cell after the last block must be empty-able: no FILLED left.
      // minS is one past the separator after the last block, so the trailing
      // gap starts at minS-1 (or 0 when there is no block at all).
      const from = k === 0 ? 0 : minS - 1;
      for (let i = from; i < L; i++) if (line[i] === FILLED) return;
      const pl = new Uint8Array(L).fill(EMPTY);
      for (let b = 0; b < k; b++) {
        for (let i = 0; i < clue[b]; i++) pl[starts[b] + i] = FILLED;
      }
      out[n++] = pl;
      return;
    }
    const len = clue[j];
    // Latest start: leave room for this block, the separator and the
    // remaining blocks at their minimum length.
    let rest = 0;
    for (let b = j + 1; b < k; b++) rest += clue[b] + 1;
    const maxS = L - len - rest;
    for (let s = minS; s <= maxS; s++) {
      // Gap [minS, s) must hold no FILLED cell.
      let bad = false;
      for (let i = minS; i < s; i++) if (line[i] === FILLED) { bad = true; break; }
      if (bad) break; // a later start only extends the gap
      // Block cells must hold no EMPTY cell.
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { bad = true; break; }
      if (bad) continue;
      // The separator after the block (unless it is the last) must not be FILLED.
      if (j < k - 1 && line[s + len] === FILLED) continue;
      starts[j] = s;
      rec(j + 1, s + len + 1);
      if (n >= limit) return;
    }
  };
  rec(0, 0);
  return n;
}

// ------------------------------------------------------------ propagation

// One solver run's mutable state (scratch + budget counters).
function makeCtx(puzzle) {
  const maxL = Math.max(puzzle.width, puzzle.height);
  let maxK = 0;
  for (const c of [...puzzle.rows, ...puzzle.cols]) maxK = Math.max(maxK, c.length);
  return {
    p: puzzle,
    ws: makeScratch(maxL, maxK),
    rowBuf: new Int8Array(puzzle.width),
    rowOut: new Int8Array(puzzle.width),
    colBuf: new Int8Array(puzzle.height),
    colOut: new Int8Array(puzzle.height),
    rowDirty: new Uint8Array(puzzle.height),
    colDirty: new Uint8Array(puzzle.width),
    // Scratch for probing trials and seeded propagation.
    trialGridA: new Int8Array(puzzle.width * puzzle.height),
    trialGridB: new Int8Array(puzzle.width * puzzle.height),
    seedRow: new Uint8Array(puzzle.height),
    seedCol: new Uint8Array(puzzle.width),
    emptyRow: new Uint8Array(puzzle.height),
    emptyCol: new Uint8Array(puzzle.width),
    work: 0, // line solves spent
    budget: Infinity,
    nodes: 0, // search nodes visited (diagnostics)
    maxDepth: 0,
  };
}

// Propagate `grid` to a fixed point. Returns 'solved' | 'stuck' |
// 'contradiction' | 'budget'. Mutates grid in place.
// `seedRows` / `seedCols` are flag arrays of the lines to start from (null
// means all lines: the root call, or a grid that is not already at a
// fixpoint). Seeding only the lines a change touches is what makes trial
// propagation cheap: a trial re-solves a handful of lines instead of all
// ~140, and a search child re-solves only the lines its branch assignment
// touched. Sound because every line not reachable from the changed cells is
// already at a fixpoint.
function propagate(ctx, grid, seedRows = null, seedCols = null) {
  const { p, ws } = ctx;
  const { width: W, height: H, rows, cols } = p;
  const rowDirty = ctx.rowDirty;
  const colDirty = ctx.colDirty;
  if (seedRows) rowDirty.set(seedRows);
  else rowDirty.fill(1);
  if (seedCols) colDirty.set(seedCols);
  else colDirty.fill(1);
  for (;;) {
    let moved = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        ctx.rowBuf[x] = grid[y * W + x];
        if (ctx.rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++ctx.work > ctx.budget) return 'budget';
      if (!solveLine(ctx.rowBuf, rows[y], ctx.rowOut, ws)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (ctx.rowOut[x] !== ctx.rowBuf[x]) {
          grid[y * W + x] = ctx.rowOut[x];
          colDirty[x] = 1;
          moved = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        ctx.colBuf[y] = grid[y * W + x];
        if (ctx.colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++ctx.work > ctx.budget) return 'budget';
      if (!solveLine(ctx.colBuf, cols[x], ctx.colOut, ws)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (ctx.colOut[y] !== ctx.colBuf[y]) {
          grid[y * W + x] = ctx.colOut[y];
          rowDirty[y] = 1;
          moved = true;
        }
      }
    }
    if (!moved) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

function lineClueOf(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(p, grid) {
  const { width: W, height: H } = p;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClueOf(grid.subarray(y * W, (y + 1) * W)), p.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(lineClueOf(col), p.cols[x])) return false;
  }
  return true;
}

// ------------------------------------------------------------------ search

// Pick the branching line: the row/column with the fewest consistent
// placements (at least 2), ties broken by most unknown cells, then rows
// before columns, then lowest index. Only the lines with the fewest unknown
// cells are counted (placement count tracks unknown count closely, and
// counting all ~140 lines at every node dominates the runtime).
// Returns null when every line is full or has exactly one placement
// (unreachable after propagation) or when no line has few placements.
function chooseBranch(ctx, grid) {
  const { p, ws } = ctx;
  const { width: W, height: H, rows, cols } = p;
  // Shortlist: the lines with the fewest unknown cells.
  const cand = [];
  const consider = (isRow, idx, line, unknown) => {
    if (unknown === 0) return;
    let at = cand.length;
    cand.push({ isRow, idx, unknown });
    while (at > 0 && cand[at - 1].unknown > cand[at].unknown) {
      const t = cand[at - 1];
      cand[at - 1] = cand[at];
      cand[at] = t;
      at--;
    }
    if (cand.length > BRANCH_SHORTLIST) cand.length = BRANCH_SHORTLIST;
  };
  for (let y = 0; y < H; y++) {
    let unknown = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unknown++;
    consider(true, y, null, unknown);
  }
  for (let x = 0; x < W; x++) {
    let unknown = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unknown++;
    consider(false, x, null, unknown);
  }
  let best = null;
  for (const c of cand) {
    const line = c.isRow ? ctx.rowBuf : ctx.colBuf;
    const L = line.length;
    if (c.isRow) {
      for (let x = 0; x < W; x++) line[x] = grid[c.idx * W + x];
    } else {
      for (let y = 0; y < H; y++) line[y] = grid[y * W + c.idx];
    }
    const clue = c.isRow ? rows[c.idx] : cols[c.idx];
    ctx.work += 1; // a placement count costs about one line solve
    const n = countPlacements(line, clue, ws, COUNT_CAP);
    if (n < 2) continue; // 0 = contradiction, 1 = forced (both unreachable)
    if (!best || n < best.count || (n === best.count && c.unknown > best.unknown)) {
      best = { isRow: c.isRow, idx: c.idx, count: n, unknown: c.unknown };
    }
    if (best.count === 2) break; // cannot do better than a binary branch
  }
  return best;
}

// Depth-first search from `grid` (already propagated or fresh). Returns a
// solved grid, or null when the tree is exhausted or the budget runs out.
// How many unknown cells of the branch line get probed at one node (the
// branch line is the most constrained one, so its cells are the most
// informative, and probing them is what starts a cascade).
const PROBE_CELLS_PER_NODE = 48;
// Trials (one cell, one value) a single probe pass may spend.
const PROBE_TRIALS_PER_PASS = 96;

// Probe ONE unknown cell: try it FILLED and EMPTY (each trial propagates,
// seeded to the cell's row and column), and keep the deductions. A value
// that contradicts proves the other (the whole other trial grid, already
// at a fixpoint, is adopted); the cells both trials agree on are forced
// (and propagated from). Returns 'solved' | 'moved' | 'stuck' |
// 'contradiction' | 'budget'. Mutates `g`.
function probeCell(ctx, g, cell) {
  const { p } = ctx;
  const { width: W } = p;
  if (g[cell] !== UNKNOWN) return 'stuck';
  const y = (cell / W) | 0;
  const x = cell % W;
  ctx.seedRow.fill(0);
  ctx.seedCol.fill(0);
  ctx.seedRow[y] = 1;
  ctx.seedCol[x] = 1;
  ctx.trialGridA.set(g);
  ctx.trialGridA[cell] = FILLED;
  const sA = propagate(ctx, ctx.trialGridA, ctx.seedRow, ctx.seedCol);
  if (sA === 'budget') return 'budget';
  if (sA === 'solved') {
    g.set(ctx.trialGridA);
    return 'solved';
  }
  ctx.trialGridB.set(g);
  ctx.trialGridB[cell] = EMPTY;
  const sB = propagate(ctx, ctx.trialGridB, ctx.seedRow, ctx.seedCol);
  if (sB === 'budget') return 'budget';
  if (sB === 'solved') {
    g.set(ctx.trialGridB);
    return 'solved';
  }
  if (sA === 'contradiction' && sB === 'contradiction') return 'contradiction';
  if (sA === 'contradiction') {
    g.set(ctx.trialGridB); // EMPTY proven; adopt the whole trial grid
    return 'moved';
  }
  if (sB === 'contradiction') {
    g.set(ctx.trialGridA);
    return 'moved';
  }
  // Both trials stuck: force the cells they agree on, then propagate from
  // the rows/columns of the forced cells.
  let forced = false;
  ctx.seedRow.fill(0);
  ctx.seedCol.fill(0);
  for (let i = 0; i < g.length; i++) {
    if (
      g[i] === UNKNOWN &&
      ctx.trialGridA[i] !== UNKNOWN &&
      ctx.trialGridA[i] === ctx.trialGridB[i]
    ) {
      g[i] = ctx.trialGridA[i];
      ctx.seedRow[(i / W) | 0] = 1;
      ctx.seedCol[i % W] = 1;
      forced = true;
    }
  }
  if (!forced) return 'stuck';
  const s = propagate(ctx, g, ctx.seedRow, ctx.seedCol);
  if (s === 'solved') return 'solved';
  if (s === 'contradiction') return 'contradiction';
  if (s === 'budget') return 'budget';
  return 'moved';
}

// Full probing passes over every unknown cell, until a whole pass moves
// nothing or `workCap` line solves are spent (deductions kept so far are
// sound, so stopping early only weakens the inference). Sound inference
// only: it never guesses, so it is what collapses the mid-size puzzles
// before any branching starts. Returns 'solved' | 'stuck' |
// 'contradiction' | 'budget'. Leaves `g` propagated.
function probeAll(ctx, g, workCap) {
  const cap = Math.min(ctx.budget, ctx.work + workCap);
  for (;;) {
    let moved = false;
    for (let cell = 0; cell < g.length; cell++) {
      if (g[cell] !== UNKNOWN) continue;
      if (ctx.work > cap) return 'budget';
      const r = probeCell(ctx, g, cell);
      if (r === 'solved') return 'solved';
      if (r === 'contradiction') return 'contradiction';
      if (r === 'budget') return 'budget';
      if (r === 'moved') moved = true;
    }
    if (!moved) return 'stuck';
  }
}

// Root-probe work caps by puzzle area: the mid-size tier collapses under
// full probing, the 60-70 tier barely moves, so it gets only a small cap.
function rootProbeCap(puzzle) {
  const area = puzzle.width * puzzle.height;
  return area <= 2600 ? 150000 : 25000;
}

// Probe the unknown cells of the branch line `br`, one value at a time
// (see probeCell). Mutates `g` (and leaves it propagated when it returns
// 'moved'). Returns 'solved' | 'moved' | 'stuck' | 'contradiction' |
// 'budget'.
function probeBranchLine(ctx, g, br) {
  const { p } = ctx;
  const { width: W, height: H } = p;
  // The branch line's unknown cells, in line order.
  const cells = [];
  if (br.isRow) {
    for (let x = 0; x < W && cells.length < PROBE_CELLS_PER_NODE; x++) {
      if (g[br.idx * W + x] === UNKNOWN) cells.push(br.idx * W + x);
    }
  } else {
    for (let y = 0; y < H && cells.length < PROBE_CELLS_PER_NODE; y++) {
      if (g[y * W + br.idx] === UNKNOWN) cells.push(y * W + br.idx);
    }
  }
  let moved = false;
  let trials = 0;
  for (const cell of cells) {
    if (g[cell] !== UNKNOWN) continue;
    if (trials >= PROBE_TRIALS_PER_PASS || ctx.work > ctx.budget) {
      return moved ? 'moved' : 'stuck';
    }
    trials++;
    const r = probeCell(ctx, g, cell);
    if (r === 'solved') return 'solved';
    if (r === 'contradiction' || r === 'budget') return r;
    if (r === 'moved') moved = true;
  }
  return moved ? 'moved' : 'stuck';
}

// Probe the branch line's placements: set each placement in turn on a copy
// of `g` and propagate (seeded to the lines the placement touched).
// Placements that contradict are eliminated; the cells all surviving
// placements agree on are forced into `g` (and `g` is propagated from
// them). A surviving trial grid is already at a fixpoint, so it is kept as
// the child grid for branching, with no re-propagation. This is strictly
// stronger than probing single cells of the line: a placement is a joint
// assignment, so its propagation prunes what cell probing cannot.
// Returns {status, survivors}: status 'solved' (g adopted a solved trial)
// | 'moved' (cells forced and/or exactly one survivor adopted, g propagated)
// | 'stuck' (no forcing; survivors ready to branch on) | 'contradiction'
// | 'budget'; survivors is the list of {grid} for the placements left.
function probePlacements(ctx, g, br) {
  const { p } = ctx;
  const { width: W, height: H } = p;
  const line = br.isRow ? p.rows[br.idx] : p.cols[br.idx];
  const cur = br.isRow ? ctx.rowBuf : ctx.colBuf;
  const L = cur.length;
  if (br.isRow) {
    for (let x = 0; x < W; x++) cur[x] = g[br.idx * W + x];
  } else {
    for (let y = 0; y < H; y++) cur[y] = g[y * W + br.idx];
  }
  const placements = new Array(br.count);
  const n = enumPlacements(cur, line, placements, br.count);
  const survivors = [];
  for (let i = 0; i < n; i++) {
    if (ctx.work > ctx.budget) return { status: 'budget', survivors };
    const pl = placements[i];
    const tg = g.slice();
    if (br.isRow) {
      ctx.seedCol.fill(0);
      for (let x = 0; x < L; x++) {
        if (pl[x] !== tg[br.idx * W + x]) ctx.seedCol[x] = 1;
        tg[br.idx * W + x] = pl[x];
      }
      const s = propagate(ctx, tg, ctx.emptyRow, ctx.seedCol);
      if (s === 'budget') return { status: 'budget', survivors };
      if (s === 'solved') {
        g.set(tg);
        return { status: 'solved', survivors: [] };
      }
      if (s !== 'contradiction') survivors.push({ grid: tg });
    } else {
      ctx.seedRow.fill(0);
      for (let y = 0; y < L; y++) {
        if (pl[y] !== tg[y * W + br.idx]) ctx.seedRow[y] = 1;
        tg[y * W + br.idx] = pl[y];
      }
      const s = propagate(ctx, tg, ctx.seedRow, ctx.emptyCol);
      if (s === 'budget') return { status: 'budget', survivors };
      if (s === 'solved') {
        g.set(tg);
        return { status: 'solved', survivors: [] };
      }
      if (s !== 'contradiction') survivors.push({ grid: tg });
    }
  }
  if (survivors.length === 0) return { status: 'contradiction', survivors };
  if (survivors.length === 1) {
    g.set(survivors[0].grid); // already at a fixpoint
    return { status: 'moved', survivors: [] };
  }
  // Force the cells every surviving placement agrees on.
  let forced = false;
  ctx.seedRow.fill(0);
  ctx.seedCol.fill(0);
  const first = survivors[0].grid;
  for (let i = 0; i < g.length; i++) {
    if (g[i] !== UNKNOWN) continue;
    const v = first[i];
    if (v === UNKNOWN) continue;
    let all = true;
    for (let s = 1; s < survivors.length; s++) {
      if (survivors[s].grid[i] !== v) { all = false; break; }
    }
    if (all) {
      g[i] = v;
      ctx.seedRow[(i / W) | 0] = 1;
      ctx.seedCol[i % W] = 1;
      forced = true;
    }
  }
  if (forced) {
    const s = propagate(ctx, g, ctx.seedRow, ctx.seedCol);
    if (s === 'solved') return { status: 'solved', survivors: [] };
    if (s === 'contradiction') return { status: 'contradiction', survivors };
    if (s === 'budget') return { status: 'budget', survivors };
    return { status: 'moved', survivors };
  }
  return { status: 'stuck', survivors };
}

// Branch on `br` from a propagated grid `g`: try each placement of the
// branch line (or, when it has too many placements, both values of its
// first unknown cell), recursing into visit() with seeds for only the
// lines the assignment touched. Returns a solved grid or null.
function branchOn(ctx, g, br, visit, depth) {
  const { p } = ctx;
  const { width: W, height: H } = p;
  if (br.count <= MAX_BRANCH_PLACEMENTS) {
    const line = br.isRow ? p.rows[br.idx] : p.cols[br.idx];
    const cur = br.isRow ? ctx.rowBuf : ctx.colBuf;
    const L = cur.length;
    if (br.isRow) {
      for (let x = 0; x < W; x++) cur[x] = g[br.idx * W + x];
    } else {
      for (let y = 0; y < H; y++) cur[y] = g[y * W + br.idx];
    }
    const placements = new Array(br.count);
    const n = enumPlacements(cur, line, placements, br.count);
    for (let i = 0; i < n; i++) {
      const g2 = g.slice();
      const pl = placements[i];
      if (br.isRow) {
        ctx.seedCol.fill(0);
        for (let x = 0; x < L; x++) {
          if (pl[x] !== g2[br.idx * W + x]) ctx.seedCol[x] = 1;
          g2[br.idx * W + x] = pl[x];
        }
        const r = visit(g2, ctx.emptyRow, ctx.seedCol, depth + 1);
        if (r) return r;
      } else {
        ctx.seedRow.fill(0);
        for (let y = 0; y < L; y++) {
          if (pl[y] !== g2[y * W + br.idx]) ctx.seedRow[y] = 1;
          g2[y * W + br.idx] = pl[y];
        }
        const r = visit(g2, ctx.seedRow, ctx.emptyCol, depth + 1);
        if (r) return r;
      }
      if (ctx.work > ctx.budget) return null;
    }
    return null;
  }
  // Fallback: single-cell branch on the first unknown cell of that line.
  let cell = -1;
  if (br.isRow) {
    for (let x = 0; x < W; x++) {
      if (g[br.idx * W + x] === UNKNOWN) { cell = br.idx * W + x; break; }
    }
  } else {
    for (let y = 0; y < H; y++) {
      if (g[y * W + br.idx] === UNKNOWN) { cell = y * W + br.idx; break; }
    }
  }
  if (cell < 0) return null;
  const y = (cell / W) | 0;
  const x = cell % W;
  for (const v of [FILLED, EMPTY]) {
    const g2 = g.slice();
    g2[cell] = v;
    ctx.seedRow.fill(0);
    ctx.seedCol.fill(0);
    ctx.seedRow[y] = 1;
    ctx.seedCol[x] = 1;
    const r = visit(g2, ctx.seedRow, ctx.seedCol, depth + 1);
    if (r) return r;
    if (ctx.work > ctx.budget) return null;
  }
  return null;
}

// Depth-first search from `grid`, already propagated to a fixpoint.
// Returns a solved grid, or null when the tree is exhausted or the budget
// runs out. At every node: seed the propagation with only the lines the
// parent's assignment touched, then probe the branch line's placements
// (eliminating contradictions and forcing agreed cells) until nothing
// moves, then branch on the survivors.
function search(ctx, grid) {
  const visit = (g, seedRows, seedCols, depth) => {
    ctx.nodes++;
    if (depth > ctx.maxDepth) ctx.maxDepth = depth;
    if (ctx.work > ctx.budget) return null;
    if (seedRows !== null || seedCols !== null) {
      const st = propagate(ctx, g, seedRows, seedCols);
      if (st === 'solved') return g;
      if (st !== 'stuck') return null; // contradiction or budget
    }
    for (;;) {
      const br = chooseBranch(ctx, g);
      if (!br) return null;
      if (br.count <= MAX_BRANCH_PLACEMENTS) {
        const pr = probePlacements(ctx, g, br);
        if (pr.status === 'solved') return g;
        if (pr.status === 'contradiction' || pr.status === 'budget') return null;
        if (pr.status === 'moved' && pr.survivors.length === 0) continue; // one survivor adopted; probe again
        // 'stuck', or 'moved' with survivors left: branch on the surviving
        // placements (already propagated grids; the forced cells, if any,
        // are in every one of them).
        for (const s of pr.survivors) {
          const r = visit(s.grid, ctx.emptyRow, ctx.emptyCol, depth + 1);
          if (r) return r;
          if (ctx.work > ctx.budget) return null;
        }
        return null;
      }
      // Too many placements to probe: probe single cells, then branch.
      const pr = probeBranchLine(ctx, g, br);
      if (pr === 'solved') return g;
      if (pr === 'contradiction' || pr === 'budget') return null;
      if (pr === 'moved') continue;
      return branchOn(ctx, g, br, visit, depth);
    }
  };
  return visit(grid, null, null, 0);
}

// Solve one puzzle within `budget` line solves. Phase 1 is sound inference
// only (propagate, then full probing); phase 2 is the search. Returns
// {grid, solved, work}.
function solvePuzzle(puzzle, budget) {
  const ctx = makeCtx(puzzle);
  ctx.budget = budget;
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const st = propagate(ctx, grid);
  if (st === 'solved') return { grid, solved: true, work: ctx.work, nodes: 0, maxDepth: 0 };
  if (st === 'stuck') {
    const pr = probeAll(ctx, grid, rootProbeCap(puzzle));
    if (pr === 'solved') return { grid, solved: true, work: ctx.work, nodes: 0, maxDepth: 0 };
    if (pr === 'contradiction') return { grid, solved: false, work: ctx.work, nodes: 0, maxDepth: 0 };
  }
  const solved = search(ctx, grid);
  return { grid: solved ?? grid, solved: solved !== null, work: ctx.work, nodes: ctx.nodes, maxDepth: ctx.maxDepth };
}

// -------------------------------------------------------------------- main

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(I).sort();
let spent = 0;
for (let i = 0; i < ids.length; i++) {
  const id = ids[i];
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const remaining = TOTAL_WORK_BUDGET - spent;
  const left = ids.length - i;
  const budget = Math.min(
    remaining,
    Math.ceil((remaining / left) * BORROW_MULTIPLE),
  );
  const { grid, solved, work, nodes, maxDepth } = solvePuzzle(puzzle, budget);
  spent += work;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
  if (process.env.MAKEFUN_DEBUG) {
    console.error(`${id}: ${puzzle.width}x${puzzle.height} solved=${solved} work=${work} nodes=${nodes} maxDepth=${maxDepth} spent=${spent}`);
  }
}
