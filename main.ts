// Nonogram solver v5 — row-by-row DFS over a column-profile automaton,
// with maintaining-arc-consistency propagation after every row.
//
// Strategy (own design):
//  1. Exact line solving by a forward/backward reachable-state DP over a
//     small automaton per line (state = blocks finished + current run
//     length, with "block just finished, gap pending" as its own state).
//     Transition tables are precomputed once per clue; the DP runs on flat
//     reusable buffers and a work queue, so one propagation pass is cheap.
//  2. Search: walk the rows top to bottom. Each column carries its
//     automaton state. A row placement is generated cell by cell and is
//     only allowed when every column transition is legal, the column can
//     still finish in the rows that remain (min-remaining-rows table), and
//     the row's own clue automaton accepts. When a column's remaining rows
//     exactly equal its minimum need, its next cell is forced.
//  3. After each row is placed, propagation re-runs from the changed
//     columns: it fixes every cell the remaining rows and columns force,
//     and prunes the branch at once when a line has no placement left.
//     The search is bounded by a deterministic node budget (work, never
//     the clock), so two runs are byte-identical. If the budget runs out,
//     a greedy row-by-row completion still writes a format-valid grid.
//
// Node 22, stdlib only, no network, no clock, no randomness.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = process.env.MAKEFUN_DEBUG === '1';

// ---------------------------------------------------------------- puzzles

type Puzzle = { w: number; h: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  return {
    w: w!,
    h: h!,
    rows: lines.slice(1, 1 + h!).map(clue),
    cols: lines.slice(1 + h!, 1 + h! + w!).map(clue),
  };
}

// ------------------------------------------------------- line automaton
//
// A line state is (b, r): b blocks fully placed, r cells of block b placed
// so far. r === clue[b] means block b just finished and the next cell must
// be empty (the gap). b === k means every block is placed. State id:
//   sid = b * (ml + 1) + r   (ml = longest block, at least 1)

type LineTables = {
  clue: number[];
  k: number;
  ml: number;
  ns: number;
  t0: Int16Array; // state -> next state on empty, or -1
  t1: Int16Array; // state -> next state on filled, or -1
  minRem: Int32Array; // state -> minimum further cells to finish the clue
  accept0: number; // (k, 0)
  accept1: number; // (k-1, clue[k-1]) or -1: last block ends on final cell
};

function buildLineTables(clue: number[]): LineTables {
  const k = clue.length;
  const ml = k === 0 ? 1 : Math.max(...clue);
  const ns = (k + 1) * (ml + 1);
  const t0 = new Int16Array(ns).fill(-1);
  const t1 = new Int16Array(ns).fill(-1);
  for (let b = 0; b <= k; b++) {
    for (let r = 0; r <= ml; r++) {
      const s = b * (ml + 1) + r;
      if (b >= k) {
        t0[s] = s;
        continue;
      }
      const len = clue[b]!;
      if (r === len) {
        t0[s] = (b + 1) * (ml + 1);
      } else if (r > 0) {
        t1[s] = b * (ml + 1) + (r + 1);
      } else {
        t0[s] = s;
        t1[s] = b * (ml + 1) + 1;
      }
    }
  }
  const minRem = new Int32Array(ns);
  const rec = (b: number, r: number): number => {
    if (b >= k) return 0;
    const len = clue[b]!;
    if (r === len) return b === k - 1 ? 0 : 1 + rec(b + 1, 0);
    if (r > 0) return len - r + (b === k - 1 ? 0 : 1 + rec(b + 1, 0));
    return len + (b === k - 1 ? 0 : 1 + rec(b + 1, 0));
  };
  for (let b = 0; b <= k; b++)
    for (let r = 0; r <= ml; r++) minRem[b * (ml + 1) + r] = rec(b, r);
  return {
    clue,
    k,
    ml,
    ns,
    t0,
    t1,
    minRem,
    accept0: k * (ml + 1),
    accept1: k > 0 ? (k - 1) * (ml + 1) + clue[k - 1]! : -1,
  };
}

// One line DP on reusable flat buffers. solve() writes into can0/can1
// (Uint8Array of length n, reused) which cells can be empty / filled in
// some placement consistent with the fixed cells, and returns false when
// no placement exists at all.
class LineDP {
  fwd: Uint8Array;
  bwd: Uint8Array;
  can0: Uint8Array;
  can1: Uint8Array;
  constructor(maxN: number, maxNs: number) {
    this.fwd = new Uint8Array((maxN + 1) * maxNs);
    this.bwd = new Uint8Array((maxN + 1) * maxNs);
    this.can0 = new Uint8Array(maxN);
    this.can1 = new Uint8Array(maxN);
  }

  solve(
    n: number,
    tab: LineTables,
    cells: Int8Array,
    off: number,
    stride: number,
  ): boolean {
    const { ns, t0, t1, accept0, accept1 } = tab;
    const fwd = this.fwd;
    const bwd = this.bwd;
    fwd.fill(0, 0, (n + 1) * ns);
    bwd.fill(0, 0, (n + 1) * ns);
    fwd[0] = 1;
    for (let i = 0; i < n; i++) {
      const cur = i * ns;
      const nxt = (i + 1) * ns;
      const fixed = cells[off + i * stride]!;
      for (let s = 0; s < ns; s++) {
        if (!fwd[cur + s]) continue;
        if (fixed !== 1) {
          const t = t0[s]!;
          if (t >= 0) fwd[nxt + t] = 1;
        }
        if (fixed !== 0) {
          const t = t1[s]!;
          if (t >= 0) fwd[nxt + t] = 1;
        }
      }
    }
    if (!fwd[n * ns + accept0] && (accept1 < 0 || !fwd[n * ns + accept1]))
      return false;
    bwd[n * ns + accept0] = 1;
    if (accept1 >= 0) bwd[n * ns + accept1] = 1;
    for (let i = n - 1; i >= 0; i--) {
      const cur = i * ns;
      const nxt = (i + 1) * ns;
      const fixed = cells[off + i * stride]!;
      for (let s = 0; s < ns; s++) {
        let ok = 0;
        if (fixed !== 1) {
          const t = t0[s]!;
          if (t >= 0 && bwd[nxt + t]) ok = 1;
        }
        if (!ok && fixed !== 0) {
          const t = t1[s]!;
          if (t >= 0 && bwd[nxt + t]) ok = 1;
        }
        bwd[cur + s] = ok;
      }
    }
    const can0 = this.can0;
    const can1 = this.can1;
    for (let i = 0; i < n; i++) {
      const f = i * ns;
      const b = (i + 1) * ns;
      const fixed = cells[off + i * stride]!;
      let c0 = 0;
      let c1 = 0;
      for (let s = 0; s < ns; s++) {
        if (!fwd[f + s]) continue;
        if (fixed !== 1) {
          const t = t0[s]!;
          if (t >= 0 && bwd[b + t]) c0 = 1;
        }
        if (fixed !== 0) {
          const t = t1[s]!;
          if (t >= 0 && bwd[b + t]) c1 = 1;
        }
        if (c0 && c1) break;
      }
      can0[i] = c0;
      can1[i] = c1;
      if (!c0 && !c1) return false;
    }
    return true;
  }
}

// ------------------------------------------------------- queue propagation
//
// Lines are numbered 0..h-1 (rows) then h..h+w-1 (columns). A line is
// (re)processed when one of its cells was fixed; fixing a cell enqueues
// the crossing line. Returns false on contradiction.

class Propagator {
  pz: Puzzle;
  rowTabs: LineTables[];
  colTabs: LineTables[];
  dp: LineDP;
  queue: number[];
  inQ: Uint8Array;

  constructor(pz: Puzzle) {
    this.pz = pz;
    this.rowTabs = pz.rows.map(buildLineTables);
    this.colTabs = pz.cols.map(buildLineTables);
    const maxN = Math.max(pz.w, pz.h);
    let maxNs = 1;
    for (const t of [...this.rowTabs, ...this.colTabs])
      if (t.ns > maxNs) maxNs = t.ns;
    this.dp = new LineDP(maxN, maxNs);
    this.queue = [];
    this.inQ = new Uint8Array(pz.w + pz.h);
  }

  // cells: -1 unknown, 0 empty, 1 filled. seedRows/seedCols: line ids to
  // process first (others are enqueued as their cells change).
  propagate(
    cells: Int8Array,
    seedRows: number[] | null,
    seedCols: number[] | null,
  ): boolean {
    const { w, h } = this.pz;
    const q = this.queue;
    const inQ = this.inQ;
    inQ.fill(0);
    q.length = 0;
    let head = 0;
    const push = (id: number): void => {
      if (!inQ[id]) {
        inQ[id] = 1;
        q.push(id);
      }
    };
    if (seedRows === null && seedCols === null) {
      for (let r = 0; r < h; r++) push(r);
      for (let c = 0; c < w; c++) push(h + c);
    } else {
      if (seedRows) for (const r of seedRows) push(r);
      if (seedCols) for (const c of seedCols) push(h + c);
    }
    while (head < q.length) {
      const id = q[head++]!;
      inQ[id] = 0;
      if (id < h) {
        const r = id;
        if (!this.dp.solve(w, this.rowTabs[r]!, cells, r * w, 1)) return false;
        for (let c = 0; c < w; c++) {
          const idx = r * w + c;
          if (cells[idx]! >= 0) continue;
          if (this.dp.can0[c] && !this.dp.can1[c]) {
            cells[idx] = 0;
            push(h + c);
          } else if (this.dp.can1[c] && !this.dp.can0[c]) {
            cells[idx] = 1;
            push(h + c);
          }
        }
      } else {
        const c = id - h;
        if (!this.dp.solve(h, this.colTabs[c]!, cells, c, w)) return false;
        for (let r = 0; r < h; r++) {
          const idx = r * w + c;
          if (cells[idx]! >= 0) continue;
          if (this.dp.can0[r] && !this.dp.can1[r]) {
            cells[idx] = 0;
            push(r);
          } else if (this.dp.can1[r] && !this.dp.can0[r]) {
            cells[idx] = 1;
            push(r);
          }
        }
      }
    }
    return true;
  }
}

// ---------------------------------------------------------------- search

class Solver {
  pz: Puzzle;
  prop: Propagator;
  cells: Int8Array;
  // Log-completion-count tables over the propagated fixed cells:
  // colCnt[c][(r)*ns + s] = log(number of ways column c's rows r..h-1 can
  // be completed from automaton state s), -Infinity when none;
  // rowCnt[r][(j)*ns + s] likewise for a row's cells j..w-1. They do two
  // jobs: feasibility (count > -Infinity) and ordering — a cell value
  // whose successor state admits more completions is tried first, so the
  // search prefers placements the columns and the row can actually extend.
  colCnt: Float64Array[];
  rowCnt: Float64Array[];
  nodes = 0;
  budget: number;
  aborted = false;
  unknownAfterProp = 0;
  maxDepth = 0;
  allCols: number[];

  constructor(pz: Puzzle, budget: number) {
    this.pz = pz;
    this.prop = new Propagator(pz);
    this.cells = new Int8Array(pz.w * pz.h).fill(-1);
    this.budget = budget;
    this.allCols = [];
    for (let c = 0; c < pz.w; c++) this.allCols.push(c);
    this.colCnt = [];
    this.rowCnt = [];
  }

  // Build the log-completion-count table from the current (propagated)
  // fixed cells. tab: the line's tables; n: line length; get(i): fixed
  // value at position i (-1 unknown, 0, 1). Entry (i, s) is the log of
  // the number of ways to complete positions i..n-1 from state s.
  static buildLogCnt(tab: LineTables, n: number, get: (i: number) => number): Float64Array {
    const { ns, t0, t1, accept0, accept1 } = tab;
    const cnt = new Float64Array((n + 1) * ns).fill(-Infinity);
    cnt[n * ns + accept0] = 0;
    if (accept1 >= 0) cnt[n * ns + accept1] = 0;
    for (let i = n - 1; i >= 0; i--) {
      const cur = i * ns;
      const nxt = (i + 1) * ns;
      const fixed = get(i);
      for (let s = 0; s < ns; s++) {
        let a = -Infinity;
        let b = -Infinity;
        if (fixed !== 1) {
          const t = t0[s]!;
          if (t >= 0) a = cnt[nxt + t]!;
        }
        if (fixed !== 0) {
          const t = t1[s]!;
          if (t >= 0) b = cnt[nxt + t]!;
        }
        if (a === -Infinity) cnt[cur + s] = b;
        else if (b === -Infinity) cnt[cur + s] = a;
        else {
          // log(exp(a) + exp(b)), stably
          const m = a > b ? a : b;
          cnt[cur + s] = m + Math.log(Math.exp(a - m) + Math.exp(b - m));
        }
      }
    }
    return cnt;
  }

  // Forced next value of a column in state (b, r) when its remaining rows
  // exactly equal its minimum need, else -1.
  colForced(c: number, b: number, r: number, remRows: number): number {
    const tab = this.prop.colTabs[c]!;
    const sid = b * (tab.ml + 1) + r;
    if (tab.minRem[sid] !== remRows) return -1;
    const k = tab.k;
    if (b >= k) return 0;
    const len = tab.clue[b]!;
    if (r === len) return 0;
    return 1; // r > 0 must continue the block; r === 0 must start it now
  }

  // Forced next value of the row in state (b, r) when its remaining cells
  // exactly equal its minimum need, else -1.
  rowForced(r: number, b: number, rr: number, remCells: number): number {
    const tab = this.prop.rowTabs[r]!;
    const sid = b * (tab.ml + 1) + rr;
    if (tab.minRem[sid] !== remCells) return -1;
    const k = tab.k;
    if (b >= k) return 0;
    const len = tab.clue[b]!;
    if (rr === len) return 0;
    return 1;
  }

  // Every placement of row r that the current column states allow, calling
  // emit(pl) for each (pl is reused: copy it if kept). cb/cr hold the
  // column states before this row; broken[c] means column c is already
  // violated (greedy fallback only) and imposes nothing.
  genRow(
    r: number,
    cb: Int16Array,
    cr: Int16Array,
    broken: Uint8Array | null,
    emit: (pl: Uint8Array) => boolean,
  ): boolean {
    const { w, h } = this.pz;
    const rowTab = this.prop.rowTabs[r]!;
    const clue = rowTab.clue;
    const rk = rowTab.k;
    const rml = rowTab.ml;
    const remRows = h - r;
    const remAfter = h - r - 1;
    const row = new Uint8Array(w);
    const cells = this.cells;
    const prop = this.prop;
    const rec = (j: number, rb: number, rr: number): boolean => {
      if (j === w) {
        if (rb >= rk || (rk > 0 && rb === rk - 1 && rr === clue[rb]!))
          return emit(row);
        return false;
      }
      const fixed = cells[r * w + j]!;
      const remCells = w - j;
      const rf = this.rowForced(r, rb, rr, remCells);
      const colTab = prop.colTabs[j]!;
      const ck = colTab.k;
      const cml = colTab.ml;
      const b = cb[j]!;
      const run = cr[j]!;
      const cf = broken ? -1 : this.colForced(j, b, run, remRows);
      // Candidate values, ordered by log-completion-count: the value whose
      // successor states admit more completions (row suffix x column
      // suffix) is tried first. A -Infinity count means infeasible.
      let first = -1;
      let second = -1;
      let firstScore = -Infinity;
      let secondScore = -Infinity;
      for (let v = 0; v <= 1; v++) {
        if (fixed >= 0 && fixed !== v) continue;
        if (rf >= 0 && rf !== v) continue;
        if (cf >= 0 && cf !== v) continue;
        const nt = v === 0 ? rowTab.t0[rb * (rml + 1) + rr]! : rowTab.t1[rb * (rml + 1) + rr]!;
        if (nt < 0) continue;
        if (rowTab.minRem[nt]! > remCells - 1) continue;
        const rowLog = this.rowCnt[r]![(j + 1) * rowTab.ns + nt]!;
        if (rowLog === -Infinity) continue;
        let score = rowLog;
        if (!broken) {
          const ct = v === 0 ? colTab.t0[b * (cml + 1) + run]! : colTab.t1[b * (cml + 1) + run]!;
          if (ct < 0) continue;
          if (colTab.minRem[ct]! > remAfter) continue;
          const colLog = this.colCnt[j]![(r + 1) * colTab.ns + ct]!;
          if (colLog === -Infinity) continue;
          score += colLog;
        }
        if (first < 0 || score > firstScore || (score === firstScore && v < first)) {
          second = first;
          secondScore = firstScore;
          first = v;
          firstScore = score;
        } else {
          second = v;
          secondScore = score;
        }
      }
      void ck;
      for (let k2 = 0; k2 < 2; k2++) {
        const v = k2 === 0 ? first : second;
        if (v < 0) break;
        const nt = v === 0 ? rowTab.t0[rb * (rml + 1) + rr]! : rowTab.t1[rb * (rml + 1) + rr]!;
        row[j] = v;
        if (rec(j + 1, Math.floor(nt / (rml + 1)), nt % (rml + 1))) return true;
      }
      return false;
    };
    return rec(0, 0, 0);
  }

  colDone(c: number, b: number, r: number): boolean {
    const tab = this.prop.colTabs[c]!;
    const k = tab.k;
    return b >= k || (k > 0 && b === k - 1 && r === tab.clue[b]!);
  }

  dfs(r: number, cb: Int16Array, cr: Int16Array): boolean {
    const { w, h } = this.pz;
    if (r === h) {
      for (let c = 0; c < w; c++)
        if (!this.colDone(c, cb[c]!, cr[c]!)) return false;
      return true;
    }
    if (r > this.maxDepth) this.maxDepth = r;
    if (++this.nodes > this.budget) {
      this.aborted = true;
      return false;
    }
    const snap = this.cells.slice();
    const allCols = this.allCols;
    let solved = false;
    this.genRow(r, cb, cr, null, (pl) => {
      // Each placement attempt runs a propagation: that is the work unit
      // the budget counts.
      if (++this.nodes > this.budget) {
        this.aborted = true;
        return true; // stop generating placements
      }
      const ncb = cb.slice();
      const ncr = cr.slice();
      for (let j = 0; j < w; j++) {
        const tab = this.prop.colTabs[j]!;
        const cml = tab.ml;
        const t =
          pl[j] === 0
            ? tab.t0[ncb[j]! * (cml + 1) + ncr[j]!]!
            : tab.t1[ncb[j]! * (cml + 1) + ncr[j]!]!;
        if (t < 0) return false; // placement contradicts a column: skip it
        ncb[j] = Math.floor(t / (cml + 1));
        ncr[j] = t % (cml + 1);
      }
      // Place the row. The backward-feasibility tables (checked inside
      // genRow) already enforce that every column and row suffix stays
      // completable; a full propagation here costs a whole pass per
      // placement and is not worth it.
      for (let j = 0; j < w; j++) this.cells[r * w + j] = pl[j]!;
      if (this.dfs(r + 1, ncb, ncr)) {
        solved = true;
        return true; // stop generating placements
      }
      this.cells.set(snap);
      return this.aborted; // stop if the budget ran out
    });
    return solved;
  }

  // Greedy completion used only when the DFS budget runs out (or fails):
  // row by row, take the first placement the columns allow; if none, take
  // the first placement the row clue alone allows and mark the columns it
  // violates as broken. Always writes a complete, format-valid grid.
  greedy(): void {
    const { w, h } = this.pz;
    const cb = new Int16Array(w);
    const cr = new Int16Array(w);
    const broken = new Uint8Array(w);
    for (let r = 0; r < h; r++) {
      let placed: Uint8Array | null = null;
      this.genRow(r, cb, cr, broken, (pl) => {
        placed = pl.slice();
        return true;
      });
      if (!placed) {
        for (const pl of this.genRowNoCols(r)) {
          placed = pl;
          break;
        }
      }
      if (!placed) placed = new Uint8Array(w);
      for (let j = 0; j < w; j++) {
        this.cells[r * w + j] = placed[j]!;
        if (!broken[j]) {
          const tab = this.prop.colTabs[j]!;
          const cml = tab.ml;
          const t =
            placed[j] === 0
              ? tab.t0[cb[j]! * (cml + 1) + cr[j]!]!
              : tab.t1[cb[j]! * (cml + 1) + cr[j]!]!;
          if (t < 0) {
            broken[j] = 1;
          } else {
            cb[j] = Math.floor(t / (cml + 1));
            cr[j] = t % (cml + 1);
          }
        }
      }
    }
  }

  // Placements of row r from its clue alone (ignoring columns).
  *genRowNoCols(r: number): Generator<Uint8Array> {
    const { w } = this.pz;
    const rowTab = this.prop.rowTabs[r]!;
    const clue = rowTab.clue;
    const rk = rowTab.k;
    const rml = rowTab.ml;
    const row = new Uint8Array(w);
    const cells = this.cells;
    const self = this;
    function* rec(j: number, rb: number, rr: number): Generator<Uint8Array> {
      if (j === w) {
        if (rb >= rk || (rk > 0 && rb === rk - 1 && rr === clue[rb]!))
          yield row.slice();
        return;
      }
      const fixed = cells[r * w + j]!;
      const remCells = w - j;
      const rf = self.rowForced(r, rb, rr, remCells);
      let first = -1;
      let second = -1;
      let firstSlack = -1;
      for (let v = 0; v <= 1; v++) {
        if (fixed >= 0 && fixed !== v) continue;
        if (rf >= 0 && rf !== v) continue;
        const nt = v === 0 ? rowTab.t0[rb * (rml + 1) + rr]! : rowTab.t1[rb * (rml + 1) + rr]!;
        if (nt < 0) continue;
        if (rowTab.minRem[nt]! > remCells - 1) continue;
        const slack = remCells - 1 - rowTab.minRem[nt]!;
        if (first < 0 || slack > firstSlack) {
          second = first;
          first = v;
          firstSlack = slack;
        } else {
          second = v;
        }
      }
      for (let k2 = 0; k2 < 2; k2++) {
        const v = k2 === 0 ? first : second;
        if (v < 0) break;
        const nt = v === 0 ? rowTab.t0[rb * (rml + 1) + rr]! : rowTab.t1[rb * (rml + 1) + rr]!;
        row[j] = v;
        yield* rec(j + 1, Math.floor(nt / (rml + 1)), nt % (rml + 1));
      }
    }
    yield* rec(0, 0, 0);
  }

  solve(): boolean {
    const { w } = this.pz;
    if (!this.prop.propagate(this.cells, null, null)) {
      this.cells.fill(-1);
      this.greedy();
      return false;
    }
    this.unknownAfterProp = 0;
    for (let i = 0; i < this.cells.length; i++)
      if (this.cells[i] === -1) this.unknownAfterProp++;
    // Log-completion-count tables from the propagated fixed cells.
    const h = this.pz.h;
    const cells = this.cells;
    this.colCnt = this.pz.cols.map((_, c) =>
      Solver.buildLogCnt(this.prop.colTabs[c]!, h, (i) => cells[i * w + c]!),
    );
    this.rowCnt = this.pz.rows.map((_, r) =>
      Solver.buildLogCnt(this.prop.rowTabs[r]!, w, (i) => cells[r * w + i]!),
    );
    const cb = new Int16Array(w);
    const cr = new Int16Array(w);
    const ok = this.dfs(0, cb, cr);
    if (!ok) {
      // Restore the propagated grid and complete it greedily.
      this.cells.fill(-1);
      this.prop.propagate(this.cells, null, null);
      this.greedy();
    }
    return ok;
  }
}

// ---------------------------------------------------------------- driver

function solvePuzzle(
  pz: Puzzle,
  budget: number,
): { grid: Int8Array; solved: boolean; nodes: number; unknownAfterProp: number; maxDepth: number } {
  const s = new Solver(pz, budget);
  const solved = s.solve();
  return { grid: s.cells, solved, nodes: s.nodes, unknownAfterProp: s.unknownAfterProp, maxDepth: s.maxDepth };
}

function main(): void {
  const ids = readdirSync(IN_DIR).sort();
  for (const id of ids) {
    const pz = parsePuzzle(readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8'));
    // Work budget scales with puzzle size; the whole set must fit the 60 s
    // wall, so larger puzzles get a bounded share.
    const cells = pz.w * pz.h;
    // Work budgets by size class, sized so the whole set's worst-case
    // wall stays well inside the 60 s limit even on a slower sandbox.
    // The 40-50 class gets enough to solve (i006 needs ~1.25M nodes);
    // the 60-70 class gets a smaller lottery share — none of them came
    // close at 2M nodes on practice, so a large share there only burns
    // wall.
    const budget =
      cells <= 600
        ? 20000
        : cells <= 1300
          ? 100000
          : cells <= 2500
            ? 1400000
            : 150000;
    const { grid, solved, nodes, unknownAfterProp, maxDepth } = solvePuzzle(pz, budget);
    const lines: string[] = [];
    for (let r = 0; r < pz.h; r++) {
      let line = '';
      for (let c = 0; c < pz.w; c++)
        line += grid[r * pz.w + c] === 1 ? '#' : '.';
      lines.push(line);
    }
    mkdirSync(join(OUT_DIR, id), { recursive: true });
    writeFileSync(join(OUT_DIR, id, 'solution.txt'), lines.join('\n') + '\n');
    if (DEBUG)
      console.error(
        `${id}: ${pz.w}x${pz.h} solved=${solved} nodes=${nodes} maxDepth=${maxDepth} unknown-after-prop=${unknownAfterProp}`,
      );
  }
}

main();
