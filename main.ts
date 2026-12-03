// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// The practice puzzles are loose: line solving alone settles ~2 cells of a
// 61x66 grid, single-cell probing settles one more, and plain backtracking
// burns millions of line solves without finishing. The solver that works is
// loopy belief propagation plus decimation, finished by exact search:
//
//   1. Exact line solving (forward/backward DP over block placements)
//      propagated to a fixed point, then bounded single-cell probing.
//      This alone settles the small and medium puzzles.
//   2. Belief propagation: each row and column factor sends log-messages to
//      its cells (a weighted forward/backward DP over the line's placements,
//      weighted by the perpendicular factors' messages). Iterating sharpens
//      the per-cell beliefs far beyond the one-shot row/column marginals.
//   3. Decimation: fix the cells whose beliefs are most extreme, in small
//      batches, re-running BP warm-started between batches, propagating
//      after each batch. This walks the puzzle down to a small hard core.
//   4. Exact depth-first search (propagation, probing, placement/cell
//      branching guided by the BP beliefs) finishes the core. A work budget
//      in line solves bounds the search; a greedy completion is the
//      fallback for a puzzle the budget runs out on.
//
// Everything is deterministic: fixed iteration counts and work budgets, no
// wall-clock reads, no randomness, no files outside /input and /output, no
// network. Two runs on the same set write the same bytes.
//
// Node 22, erasable TypeScript only (this file is plain JavaScript), standard
// library only. main.ts at the repository root; the harness runs
// `node /bot/main.ts` with /input/<id>/puzzle.txt and expects
// /output/<id>/solution.txt, one line a row of '#' and '.'.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
const NEG = -Infinity;

// ---------------------------------------------------------------------------
// Work accounting for the exact parts (propagation, probing, search). Every
// line solve costs one unit. BP and decimation are bounded by fixed iteration
// counts instead, so they need no clock either.
// ---------------------------------------------------------------------------
const state = {
  work: 0, // line solves spent so far, whole set
  limit: 400000, // global work budget for the exact parts, whole set
};

function outOfWork() {
  return state.work > state.limit;
}

// ---------------------------------------------------------------------------
// Exact line solving. line is an Int8Array of UNKNOWN/FILLED/EMPTY, clue an
// array of block lengths. Writes the cells every consistent placement agrees
// on into out and returns true; returns false when no placement fits.
// ---------------------------------------------------------------------------
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const ePref = new Int32Array(L + 1);
  const fPref = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    ePref[i + 1] = ePref[i] + (line[i] === EMPTY ? 1 : 0);
    fPref[i + 1] = fPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => ePref[b] - ePref[a] === 0;
  const noFilled = (a, b) => fPref[b] - fPref[a] === 0;
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = line[i - 1] !== FILLED && fwd[base + i - 1] === 1;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  const mark = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left =
        j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      mark[s]++;
      mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Puzzle plumbing.
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    W: width,
    H: height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function verify(pz, grid) {
  for (let y = 0; y < pz.H; y++) {
    if (!lineMatches(grid, y * pz.W, 1, pz.W, pz.rows[y])) return false;
  }
  for (let x = 0; x < pz.W; x++) {
    if (!lineMatches(grid, x, pz.W, pz.H, pz.cols[x])) return false;
  }
  return true;
}

function lineMatches(grid, start, step, len, clue) {
  let bi = 0;
  let runLen = 0;
  for (let i = 0; i < len; i++) {
    const filled = grid[start + i * step] === FILLED;
    if (filled) runLen++;
    else if (runLen > 0) {
      if (bi >= clue.length || clue[bi] !== runLen) return false;
      bi++;
      runLen = 0;
    }
  }
  if (runLen > 0) {
    if (bi >= clue.length || clue[bi] !== runLen) return false;
    bi++;
  }
  return bi === clue.length;
}

function countUnknown(pz, grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point, from the dirty lines given (all of them by
// default). Returns 'solved' | 'stuck' | 'contradiction' | 'out'.
// ---------------------------------------------------------------------------
function propagate(pz, grid, dirtyRows, dirtyCols) {
  const { W, H } = pz;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowStack = [];
  const colStack = [];
  for (let y = 0; y < H; y++) if (rowDirty[y]) rowStack.push(y);
  for (let x = 0; x < W; x++) if (colDirty[x]) colStack.push(x);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  while (rowStack.length > 0 || colStack.length > 0) {
    while (rowStack.length > 0) {
      const y = rowStack.pop();
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        if (!lineMatches(grid, y * W, 1, W, pz.rows[y])) return 'contradiction';
        continue;
      }
      if (++state.work > state.limit) return 'out';
      if (!solveLine(rowBuf, pz.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          if (!colDirty[x]) {
            colDirty[x] = 1;
            colStack.push(x);
          }
        }
      }
    }
    while (colStack.length > 0) {
      const x = colStack.pop();
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        if (!lineMatches(grid, x, W, H, pz.cols[x])) return 'contradiction';
        continue;
      }
      if (++state.work > state.limit) return 'out';
      if (!solveLine(colBuf, pz.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          if (!rowDirty[y]) {
            rowDirty[y] = 1;
            rowStack.push(y);
          }
        }
      }
    }
  }
  return countUnknown(pz, grid) === 0 ? (verify(pz, grid) ? 'solved' : 'contradiction') : 'stuck';
}

// ---------------------------------------------------------------------------
// Probing: try unknown cells on the most-constrained lines both ways with
// propagation. A value that contradicts is ruled out; cells both trials
// agree on are kept. Returns 'solved' | 'stuck' | 'contradiction' | 'out'.
// ---------------------------------------------------------------------------
function probe(pz, grid, maxWork, maxCells, lineCap) {
  const { W, H } = pz;
  const startWork = state.work;
  const workCap = startWork + maxWork;
  for (let round = 0; round < 6; round++) {
    const rowU = new Int32Array(H);
    const colU = new Int32Array(W);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          rowU[y]++;
          colU[x]++;
        }
      }
    }
    let remaining = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) remaining++;
    if (remaining === 0) return verify(pz, grid) ? 'solved' : 'contradiction';
    const lines = [];
    for (let y = 0; y < H; y++) if (rowU[y] > 0) lines.push({ isRow: true, index: y, n: rowU[y] });
    for (let x = 0; x < W; x++) if (colU[x] > 0) lines.push({ isRow: false, index: x, n: colU[x] });
    lines.sort((a, b) => a.n - b.n || (a.isRow === b.isRow ? a.index - b.index : a.isRow ? -1 : 1));
    const cellSet = new Set();
    for (const ln of lines.slice(0, lineCap)) {
      if (ln.isRow) {
        for (let x = 0; x < W; x++) if (grid[ln.index * W + x] === UNKNOWN) cellSet.add(ln.index * W + x);
      } else {
        for (let y = 0; y < H; y++) if (grid[y * W + ln.index] === UNKNOWN) cellSet.add(y * W + ln.index);
      }
    }
    const cells = [...cellSet];
    cells.sort((a, b) => {
      const sa = Math.min(rowU[(a / W) | 0], colU[a % W]);
      const sb = Math.min(rowU[(b / W) | 0], colU[b % W]);
      return sa - sb || a - b;
    });
    let moved = false;
    const n = Math.min(cells.length, maxCells);
    for (let ci = 0; ci < n; ci++) {
      if (state.work > workCap) return 'out';
      const cell = cells[ci];
      if (grid[cell] !== UNKNOWN) continue;
      const y = (cell / W) | 0;
      const x = cell % W;
      const trials = [];
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = v;
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        dr[y] = 1;
        dc[x] = 1;
        const saveLimit = state.limit;
        state.limit = Math.min(state.limit, workCap);
        const st = propagate(pz, g, dr, dc);
        state.limit = saveLimit;
        if (st === 'out') return 'out';
        trials.push({ grid: g, status: st });
        if (state.work > workCap) return 'out';
      }
      const [a, b] = trials;
      if (a.status === 'solved' || b.status === 'solved') {
        if (a.status === 'solved' && b.status === 'contradiction') {
          grid.set(a.grid);
          return 'solved';
        }
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        moved = true;
        continue;
      }
      if (b.status === 'contradiction') {
        grid.set(a.grid);
        moved = true;
        continue;
      }
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
          grid[i] = a.grid[i];
          changed = true;
        }
      }
      if (changed) {
        moved = true;
        const saveLimit = state.limit;
        state.limit = Math.min(state.limit, workCap);
        const st = propagate(pz, grid);
        state.limit = saveLimit;
        if (st === 'solved') return 'solved';
        if (st === 'contradiction') return 'contradiction';
        if (st === 'out') return 'out';
      }
    }
    if (!moved) return 'stuck';
  }
  return 'stuck';
}

// ---------------------------------------------------------------------------
// Belief propagation. Each line factor sends log-messages to its cells: a
// weighted forward/backward DP over the line's placements, weighted by the
// perpendicular factors' messages. Messages iterate row<->column with
// damping; fixed cells send a delta. Counts overflow doubles outright on
// these puzzles, so the tables hold log-weights and combine with logsumexp.
// A raw -Inf in a prefix sum makes later differences NaN, so the prefix
// sums use a large finite floor instead.
// ---------------------------------------------------------------------------
const logAdd = (a, b) => {
  if (a === NEG) return b;
  if (b === NEG) return a;
  const m = a > b ? a : b;
  return m + Math.log1p(Math.exp(-Math.abs(a - b)));
};
const LOG_FLOOR = -1e9;

function lineMessages(line, clue, logWf, logWe) {
  const L = line.length;
  const k = clue.length;
  const ePref = new Int32Array(L + 1);
  const fPref = new Int32Array(L + 1);
  const wfPref = new Float64Array(L + 1);
  const wePref = new Float64Array(L + 1);
  const cF = (v) => (v === NEG ? LOG_FLOOR : v);
  for (let i = 0; i < L; i++) {
    ePref[i + 1] = ePref[i] + (line[i] === EMPTY ? 1 : 0);
    fPref[i + 1] = fPref[i] + (line[i] === FILLED ? 1 : 0);
    wfPref[i + 1] = wfPref[i] + cF(logWf[i]);
    wePref[i + 1] = wePref[i] + cF(logWe[i]);
  }
  const noEmpty = (a, b) => ePref[b] - ePref[a] === 0;
  const noFilled = (a, b) => fPref[b] - fPref[a] === 0;
  const W1 = L + 1;
  const lf = new Float64Array((k + 1) * W1).fill(NEG);
  for (let i = 0; i <= L; i++) lf[i] = noFilled(0, i) ? wePref[i] : NEG;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? lf[base + i - 1] + logWe[i - 1] : NEG;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        const bw = wfPref[i] - wfPref[s];
        const b =
          j === 1 ? lf[s] + bw : s >= 1 && line[s - 1] !== FILLED ? lf[prev + s - 1] + logWe[s - 1] + bw : NEG;
        v = logAdd(v, b);
      }
      lf[base + i] = v;
    }
  }
  const logTotal = lf[k * W1 + L];
  if (logTotal === NEG) return null;
  const W2 = L + 2;
  const lb = new Float64Array((k + 1) * W2).fill(NEG);
  for (let i = 0; i <= L; i++) lb[k * W2 + i] = noFilled(i, L) ? wePref[L] - wePref[i] : NEG;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = line[i] !== FILLED ? lb[base + i + 1] + logWe[i] : NEG;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        const bw = wfPref[e] - wfPref[i];
        const b =
          j === k - 1 ? lb[k * W2 + e] + bw : e < L && line[e] !== FILLED ? lb[next + e + 1] + logWe[e] + bw : NEG;
        v = logAdd(v, b);
      }
      lb[base + i] = v;
    }
  }
  const msgF = new Float64Array(L);
  const msgE = new Float64Array(L);
  const logFill = new Float64Array(L).fill(NEG);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const bw = wfPref[s + len] - wfPref[s];
      let left;
      if (j === 0) left = lf[s];
      else if (s >= 1 && line[s - 1] !== FILLED) left = lf[j * W1 + s - 1] + logWe[s - 1];
      else continue;
      if (left === NEG) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = lb[k * W2 + e];
      else if (e < L && line[e] !== FILLED) right = lb[(j + 1) * W2 + e + 1] + logWe[e];
      else continue;
      if (right === NEG) continue;
      const w = left + bw + right;
      for (let c = s; c < e; c++) logFill[c] = logAdd(logFill[c], w);
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      msgF[c] = 0;
      msgE[c] = NEG;
      continue;
    }
    if (line[c] === EMPTY) {
      msgF[c] = NEG;
      msgE[c] = 0;
      continue;
    }
    let le = NEG;
    for (let j = 0; j <= k; j++) {
      const a = lf[j * W1 + c];
      const b = lb[j * W2 + c + 1];
      if (a !== NEG && b !== NEG) le = logAdd(le, a + logWe[c] + b);
    }
    const mf = logFill[c] === NEG ? NEG : logFill[c] - logWf[c];
    const me = le === NEG ? NEG : le - logWe[c];
    const m = Math.max(mf, me);
    msgF[c] = mf - m;
    msgE[c] = me - m;
  }
  return { msgF, msgE };
}

// BP state for one puzzle: messages from row/column factors to each cell.
function newBP(pz) {
  const n = pz.W * pz.H;
  return {
    rowF: new Float64Array(n),
    rowE: new Float64Array(n),
    colF: new Float64Array(n),
    colE: new Float64Array(n),
  };
}

function runBP(pz, grid, bp, rounds, damping) {
  const { W, H } = pz;
  const line = new Int8Array(Math.max(W, H));
  const lwf = new Float64Array(Math.max(W, H));
  const lwe = new Float64Array(Math.max(W, H));
  const keep = 1 - damping;
  for (let r = 0; r < rounds; r++) {
    const newRowF = new Float64Array(W * H);
    const newRowE = new Float64Array(W * H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const cell = y * W + x;
        line[x] = grid[cell];
        if (line[x] === FILLED) {
          lwf[x] = 0;
          lwe[x] = NEG;
        } else if (line[x] === EMPTY) {
          lwf[x] = NEG;
          lwe[x] = 0;
        } else {
          lwf[x] = bp.colF[cell];
          lwe[x] = bp.colE[cell];
        }
      }
      const m = lineMessages(line.subarray(0, W), pz.rows[y], lwf.subarray(0, W), lwe.subarray(0, W));
      if (!m) return false;
      for (let x = 0; x < W; x++) {
        newRowF[y * W + x] = m.msgF[x];
        newRowE[y * W + x] = m.msgE[x];
      }
    }
    const newColF = new Float64Array(W * H);
    const newColE = new Float64Array(W * H);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        const cell = y * W + x;
        line[y] = grid[cell];
        if (line[y] === FILLED) {
          lwf[y] = 0;
          lwe[y] = NEG;
        } else if (line[y] === EMPTY) {
          lwf[y] = NEG;
          lwe[y] = 0;
        } else {
          lwf[y] = bp.rowF[cell];
          lwe[y] = bp.rowE[cell];
        }
      }
      const m = lineMessages(line.subarray(0, H), pz.cols[x], lwf.subarray(0, H), lwe.subarray(0, H));
      if (!m) return false;
      for (let y = 0; y < H; y++) {
        newColF[y * W + x] = m.msgF[y];
        newColE[y * W + x] = m.msgE[y];
      }
    }
    for (let i = 0; i < W * H; i++) {
      if (grid[i] !== UNKNOWN) {
        const f = grid[i] === FILLED;
        bp.rowF[i] = f ? 0 : NEG;
        bp.rowE[i] = f ? NEG : 0;
        bp.colF[i] = bp.rowF[i];
        bp.colE[i] = bp.rowE[i];
        continue;
      }
      const damp = (oF, oE, nF, nE) => {
        if (nF === NEG && nE === NEG) return [oF, oE];
        const poF = 1 / (1 + Math.exp(oE - oF));
        const pnF = nF === NEG ? 0 : nE === NEG ? 1 : 1 / (1 + Math.exp(nE - nF));
        const qF = damping * poF + keep * pnF;
        const qE = 1 - qF;
        return [Math.log(Math.max(qF, 1e-300)), Math.log(Math.max(qE, 1e-300))];
      };
      const r1 = damp(bp.rowF[i], bp.rowE[i], newRowF[i], newRowE[i]);
      const r2 = damp(bp.colF[i], bp.colE[i], newColF[i], newColE[i]);
      bp.rowF[i] = r1[0];
      bp.rowE[i] = r1[1];
      bp.colF[i] = r2[0];
      bp.colE[i] = r2[1];
    }
  }
  return true;
}

function computeBeliefs(pz, grid, bp) {
  const b = new Float64Array(pz.W * pz.H);
  for (let i = 0; i < b.length; i++) {
    if (grid[i] !== UNKNOWN) {
      b[i] = grid[i] === FILLED ? 1 : 0;
      continue;
    }
    const lf = bp.rowF[i] + bp.colF[i];
    const le = bp.rowE[i] + bp.colE[i];
    b[i] = 1 / (1 + Math.exp(le - lf));
  }
  return b;
}

function clampMessages(pz, grid, bp) {
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) continue;
    const f = grid[i] === FILLED;
    bp.rowF[i] = f ? 0 : NEG;
    bp.rowE[i] = f ? NEG : 0;
    bp.colF[i] = bp.rowF[i];
    bp.colE[i] = bp.rowE[i];
  }
}

// ---------------------------------------------------------------------------
// Decimation: BP, then fix the most extreme cells in small batches, propagate
// after each batch. Returns 'solved' | 'stuck' | 'contradiction' and leaves
// the last beliefs in out.beliefs (null when BP never ran).
// ---------------------------------------------------------------------------
function decimate(pz, grid, out) {
  const bp = newBP(pz);
  const BATCH = 10;
  const THRESH = 0.4; // |belief - 0.5| must exceed this to fix a cell
  const MAX_ITERS = 80;
  let beliefs = null;
  let first = true;
  for (let iter = 0; iter < MAX_ITERS; iter++) {
    if (countUnknown(pz, grid) === 0) return verify(pz, grid) ? 'solved' : 'contradiction';
    const ok = runBP(pz, grid, bp, first ? 15 : 4, 0.5);
    first = false;
    if (!ok) return 'contradiction';
    beliefs = computeBeliefs(pz, grid, bp);
    out.beliefs = beliefs;
    const cells = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
    cells.sort((a, b) => Math.abs(beliefs[b] - 0.5) - Math.abs(beliefs[a] - 0.5));
    if (cells.length === 0) return verify(pz, grid) ? 'solved' : 'contradiction';
    if (Math.abs(beliefs[cells[0]] - 0.5) <= THRESH) return 'stuck';
    const checkpoint = grid.slice();
    const top = cells.slice(0, BATCH);
    for (const cell of top) {
      grid[cell] = beliefs[cell] > 0.5 ? FILLED : EMPTY;
    }
    clampMessages(pz, grid, bp);
    const st = propagate(pz, grid);
    if (st === 'solved') return 'solved';
    if (st === 'contradiction') {
      // A batch fix was wrong: restore and stop decimation; the exact
      // search finishes from the last good grid.
      grid.set(checkpoint);
      clampMessages(pz, grid, bp);
      return 'stuck';
    }
    if (st === 'out') return 'stuck';
  }
  return 'stuck';
}

// ---------------------------------------------------------------------------
// Branching. The line with the fewest unknown cells; its consistent
// placements when there are few (a whole-line branch), else the cell whose
// BP belief is most extreme (or, without beliefs, whose placement share is
// closest to half). Placements and values are ordered most-likely first.
// ---------------------------------------------------------------------------
function enumeratePlacements(line, clue, cap) {
  const L = line.length;
  const out = [];
  const cur = new Int8Array(L).fill(EMPTY);
  const rec = (j, pos) => {
    if (out.length > cap) return;
    if (j === clue.length) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    const rest = clue.slice(j + 1).reduce((a, b) => a + b + 1, 0);
    for (let s = pos; s + len + rest <= L; s++) {
      let ok = true;
      for (let i = pos; i < s; i++) if (line[i] === FILLED) {
        ok = false;
        break;
      }
      if (!ok) break;
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) {
        ok = false;
        break;
      }
      if (!ok) continue;
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      rec(j + 1, s + len + 1);
      for (let i = s; i < s + len; i++) cur[i] = EMPTY;
      if (line[s] === FILLED) break;
    }
  };
  rec(0, 0);
  return out;
}

function pickBranch(pz, grid, beliefs) {
  const { W, H } = pz;
  let bestLine = null;
  let bestU = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n < bestU) {
      bestU = n;
      bestLine = { isRow: true, index: y };
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n < bestU) {
      bestU = n;
      bestLine = { isRow: false, index: x };
    }
  }
  if (!bestLine) return null;
  const { isRow, index } = bestLine;
  const len = isRow ? W : H;
  const line = new Int8Array(len);
  const clue = isRow ? pz.rows[index] : pz.cols[index];
  for (let i = 0; i < len; i++) line[i] = isRow ? grid[index * W + i] : grid[i * W + index];
  const placements = enumeratePlacements(line, clue, 32);
  if (placements.length >= 2 && placements.length <= 32) {
    if (beliefs) {
      const score = (p) => {
        let s = 0;
        for (let i = 0; i < len; i++) {
          const cell = isRow ? index * W + i : i * W + index;
          const b = beliefs[cell];
          s += p[i] === FILLED ? Math.log(Math.max(b, 1e-9)) : Math.log(Math.max(1 - b, 1e-9));
        }
        return s;
      };
      placements.sort((a, b) => score(b) - score(a));
    }
    return { kind: 'placements', isRow, index, placements };
  }
  // Cell branch: the unknown cell with the most extreme belief (or, without
  // beliefs, the one whose placement share is closest to half).
  let bestCell = -1;
  let bestScore = -1;
  let bestOrder = [FILLED, EMPTY];
  for (let i = 0; i < len; i++) {
    if (line[i] !== UNKNOWN) continue;
    const cell = isRow ? index * W + i : i * W + index;
    if (beliefs) {
      const d = Math.abs(beliefs[cell] - 0.5);
      if (d > bestScore) {
        bestScore = d;
        bestCell = cell;
        bestOrder = beliefs[cell] >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
      }
    }
  }
  if (beliefs && bestCell >= 0) return { kind: 'cell', cell: bestCell, order: bestOrder };
  // No beliefs: fall back to the placement-share heuristic.
  const out = new Int8Array(len);
  const counts = linePlacementCounts(line, clue, out);
  let bc = -1;
  let bs = Infinity;
  for (let i = 0; i < len; i++) {
    if (line[i] !== UNKNOWN) continue;
    const share = counts.total > 0 ? counts.fill[i] / counts.total : 0.5;
    const score = Math.abs(share - 0.5);
    if (score < bs) {
      bs = score;
      bc = i;
    }
  }
  if (bc < 0) bc = line.findIndex((c) => c === UNKNOWN);
  const cell = isRow ? index * W + bc : bc * W + index;
  const share = counts.total > 0 ? counts.fill[bc] / counts.total : 0.5;
  return { kind: 'cell', cell, order: share >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED] };
}

// Placement counts for one line (capped), for the no-beliefs branch heuristic.
function linePlacementCounts(line, clue, out) {
  const counts = { fill: new Float64Array(line.length), total: 0 };
  // Reuse the feasibility DP's structure with capped counting.
  const L = line.length;
  const k = clue.length;
  const CAP = 1 << 20;
  const ePref = new Int32Array(L + 1);
  const fPref = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    ePref[i + 1] = ePref[i] + (line[i] === EMPTY ? 1 : 0);
    fPref[i + 1] = fPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => ePref[b] - ePref[a] === 0;
  const noFilled = (a, b) => fPref[b] - fPref[a] === 0;
  const W1 = L + 1;
  const cFwd = new Float64Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) cFwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let n = line[i - 1] !== FILLED ? cFwd[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) n += cFwd[s];
        else if (s >= 1 && line[s - 1] !== FILLED) n += cFwd[prev + s - 1];
      }
      cFwd[base + i] = n > CAP ? CAP : n;
    }
  }
  const W2 = L + 2;
  const cBwd = new Float64Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) cBwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let n = line[i] !== FILLED ? cBwd[base + i + 1] : 0;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) n += cBwd[k * W2 + e];
        else if (e < L && line[e] !== FILLED) n += cBwd[next + e + 1];
      }
      cBwd[base + i] = n > CAP ? CAP : n;
    }
  }
  const fill = counts.fill;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left;
      if (j === 0) left = cFwd[s];
      else if (s >= 1 && line[s - 1] !== FILLED) left = cFwd[j * W1 + s - 1];
      else continue;
      if (left === 0) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = cBwd[k * W2 + e];
      else if (e < L && line[e] !== FILLED) right = cBwd[(j + 1) * W2 + e + 1];
      else continue;
      if (right === 0) continue;
      const w = left * right > CAP ? CAP : left * right;
      for (let c = s; c < e; c++) {
        fill[c] += w;
        if (fill[c] > CAP) fill[c] = CAP;
      }
    }
  }
  counts.total = cFwd[k * W1 + L];
  return counts;
}

// ---------------------------------------------------------------------------
// Depth-first search. Probing budgets shrink with depth; the global work
// budget bounds the whole search. Returns a solved grid or null.
// ---------------------------------------------------------------------------
function dfs(pz, grid, depth, beliefs) {
  for (;;) {
    const st = propagate(pz, grid);
    if (st === 'solved') return grid;
    if (st !== 'stuck') return null;
    const maxWork = depth === 0 ? 40000 : depth === 1 ? 8000 : 1500;
    const maxCells = depth === 0 ? 400 : depth === 1 ? 150 : 50;
    const lineCap = depth === 0 ? 16 : depth === 1 ? 8 : 4;
    const pr = probe(pz, grid, maxWork, maxCells, lineCap);
    if (pr === 'solved') return grid;
    if (pr === 'contradiction') return null;
    // A probe that only ran out of its own work cap is not a dead end: the
    // grid may still be solvable, so fall through to branching. Only a
    // globally exhausted work budget abandons the search.
    if (pr === 'out' && outOfWork()) return null;
    const branch = pickBranch(pz, grid, beliefs);
    if (!branch) return null;
    if (branch.kind === 'placements') {
      for (const p of branch.placements) {
        const g = grid.slice();
        for (let i = 0; i < p.length; i++) {
          if (branch.isRow) g[branch.index * pz.W + i] = p[i];
          else g[i * pz.W + branch.index] = p[i];
        }
        const r = dfs(pz, g, depth + 1, beliefs);
        if (r) return r;
        if (outOfWork()) return null;
      }
      return null;
    }
    for (const v of branch.order) {
      const g = grid.slice();
      g[branch.cell] = v;
      const r = dfs(pz, g, depth + 1, beliefs);
      if (r) return r;
      if (outOfWork()) return null;
    }
    return null;
  }
}

// ---------------------------------------------------------------------------
// Fallback completion: fill the remaining unknown cells greedily, each by
// the majority of its row's and column's consistent placements (or its BP
// belief when one is known). Only used when the search budget runs out.
// ---------------------------------------------------------------------------
function greedyComplete(pz, grid, beliefs) {
  const { W, H } = pz;
  const rowLine = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colLine = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] !== UNKNOWN) continue;
      if (beliefs) {
        grid[y * W + x] = beliefs[y * W + x] >= 0.5 ? FILLED : EMPTY;
        continue;
      }
      for (let i = 0; i < W; i++) rowLine[i] = grid[y * W + i];
      for (let i = 0; i < H; i++) colLine[i] = grid[i * W + x];
      const rc = linePlacementCounts(rowLine, pz.rows[y], rowOut);
      const cc = linePlacementCounts(colLine, pz.cols[x], colOut);
      const rShare = rc.total > 0 ? rc.fill[x] / rc.total : 0.5;
      const cShare = cc.total > 0 ? cc.fill[y] / cc.total : 0.5;
      grid[y * W + x] = rShare + cShare >= 1 ? FILLED : EMPTY;
    }
  }
}

// ---------------------------------------------------------------------------
// Solve one puzzle. A per-instance work cap stops one hard puzzle from
// starving the rest of the set: each instance may spend at most
// PER_INSTANCE_WORK line solves of the exact budget, on top of what earlier
// instances already spent, and never more than the global limit.
// ---------------------------------------------------------------------------
const PER_INSTANCE_WORK = 100000;

function solvePuzzle(pz) {
  const savedLimit = state.limit;
  state.limit = Math.min(state.limit, state.work + PER_INSTANCE_WORK);
  try {
    return solvePuzzleInner(pz);
  } finally {
    state.limit = savedLimit;
  }
}

function solvePuzzleInner(pz) {
  const grid = new Int8Array(pz.W * pz.H);
  // Phase 1: exact propagation + bounded probing (settles small puzzles).
  let st = propagate(pz, grid);
  if (st === 'solved') return grid;
  if (st === 'contradiction') return grid;
  const pr = probe(pz, grid, 20000, 300, 8);
  if (pr === 'solved') return grid;
  if (pr === 'contradiction') return grid;
  // Phase 2: belief propagation + decimation.
  const out = { beliefs: null };
  const dec = decimate(pz, grid, out);
  if (dec === 'solved') return grid;
  // Phase 3: exact search from the decimated grid (or the probed grid when
  // decimation contradicted and restored itself). Beliefs guide branching.
  const solved = dfs(pz, grid, 0, out.beliefs);
  if (solved) return solved;
  greedyComplete(pz, grid, out.beliefs);
  return grid;
}

function gridText(pz, grid) {
  const lines = [];
  for (let y = 0; y < pz.H; y++) {
    let s = '';
    for (let x = 0; x < pz.W; x++) s += grid[y * pz.W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Entry point: every instance under /input, answer under /output.
// ---------------------------------------------------------------------------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const pz = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(pz);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(pz, grid));
}
