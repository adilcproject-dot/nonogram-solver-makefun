// Nonogram solver, written from scratch for make.fun nonogram-solver-01-run-20261202.
// Approach: exact line solving by dynamic programming (prefix/suffix feasibility
// tables over block placements, giving every cell's forced value), propagated
// incrementally to a fixed point over all rows and columns, then backtracking
// search that branches on whole-line placements of the most constrained line.
// Work is budgeted by search nodes, never by the wall clock, so two runs are
// byte-identical.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Search-node budget per puzzle, by number of cells. Generous: the practice set
// needs far fewer nodes than this; the cap only stops a pathological puzzle from
// eating the whole 60 s wall budget of the set.
function nodeBudget(cells: number): number {
  if (cells <= 900) return 60000;
  if (cells <= 2500) return 40000;
  // Large puzzles: exact search cannot finish these in JS time; a small
  // budget fails fast so the whole set still finishes well inside the wall.
  return 800;
}

interface Line {
  cells: Int32Array; // grid indices, in order
  clue: number[];
}

class Solver {
  W: number;
  H: number;
  grid: Int8Array; // -1 unknown, 0 empty, 1 filled
  lines: Line[];
  nodes = 0;
  budget: number;
  probeCount = 0;
  probeBudget = 40000;
  // Probing is what cracks the small/medium puzzles; on the large ones it
  // forces almost nothing, so cap it hard there to fail fast.
  // scratch, reused by line solving
  vals: Int8Array;
  preZero: Int32Array;
  pref: Uint8Array;
  suff: Uint8Array;
  cnt: Int32Array;
  placeOK: Uint8Array;
  diff: Int16Array;
  changed: Int32Array;
  changedN = 0;

  constructor(W: number, H: number, rowClues: number[][], colClues: number[][]) {
    this.W = W;
    this.H = H;
    this.grid = new Int8Array(W * H).fill(-1);
    this.lines = [];
    for (let r = 0; r < H; r++) {
      const cells = new Int32Array(W);
      for (let c = 0; c < W; c++) cells[c] = r * W + c;
      this.lines.push({ cells, clue: rowClues[r]! });
    }
    for (let c = 0; c < W; c++) {
      const cells = new Int32Array(H);
      for (let r = 0; r < H; r++) cells[r] = r * W + c;
      this.lines.push({ cells, clue: colClues[c]! });
    }
    this.budget = nodeBudget(W * H);
    this.probeBudget = W * H <= 2500 ? 40000 : 2000;
    const maxN = Math.max(W, H);
    const maxK = Math.max(1, ...rowClues.map((x) => x.length), ...colClues.map((x) => x.length));
    this.vals = new Int8Array(maxN);
    this.preZero = new Int32Array(maxN + 1);
    this.pref = new Uint8Array((maxK + 1) * (maxN + 1));
    this.suff = new Uint8Array((maxK + 1) * (maxN + 1));
    this.cnt = new Int32Array((maxK + 1) * (maxN + 1));
    this.placeOK = new Uint8Array(maxK * maxN);
    this.diff = new Int16Array(maxN + 1);
    this.changed = new Int32Array(maxN);
  }

  // Extract a line's current values into this.vals; returns [length, unknowns].
  private loadLine(li: number): [number, number] {
    const line = this.lines[li]!;
    const n = line.cells.length;
    let u = 0;
    for (let i = 0; i < n; i++) {
      const v = this.grid[line.cells[i]!]!;
      this.vals[i] = v;
      if (v === -1) u++;
    }
    return [n, u];
  }

  // Solve one line exactly: set every cell that has the same value in all
  // placements consistent with the clues and the known cells.
  // Returns -1 contradiction, 0 no change, 1 changed (changed cells in this.changed).
  private solveLine(li: number): number {
    const line = this.lines[li]!;
    const clue = line.clue;
    const k = clue.length;
    const [n, unknowns] = this.loadLine(li);
    if (unknowns === 0) return 0;
    const vals = this.vals;
    const preZero = this.preZero;
    preZero[0] = 0;
    for (let i = 0; i < n; i++) preZero[i + 1] = preZero[i]! + (vals[i] === 0 ? 1 : 0);
    const rangeFree = (a: number, b: number): boolean => preZero[b]! - preZero[a]! === 0;

    const stride = n + 1;
    const pref = this.pref;
    const suff = this.suff;
    // pref[i][p]: first i blocks placeable in the first p cells.
    pref[0] = 1;
    for (let p = 1; p <= n; p++) pref[p] = vals[p - 1] !== 1 ? pref[p - 1]! : 0;
    for (let i = 1; i <= k; i++) {
      const L = clue[i - 1]!;
      const base = i * stride;
      pref[base] = 0;
      for (let p = 1; p <= n; p++) {
        let v = vals[p - 1] !== 1 ? pref[base + p - 1]! : 0;
        if (p >= L && rangeFree(p - L, p)) {
          if (p - L === 0) {
            if (i === 1) v = 1;
          } else if (vals[p - L - 1] !== 1) {
            v = v || pref[(i - 1) * stride + p - L - 1]!;
          }
        }
        pref[base + p] = v;
      }
    }
    if (!pref[k * stride + n]) return -1;
    // suff[i][p]: blocks i..k-1 placeable in cells [p, n).
    const kbase = k * stride;
    suff[kbase + n] = 1;
    for (let p = n - 1; p >= 0; p--) suff[kbase + p] = vals[p] !== 1 ? suff[kbase + p + 1]! : 0;
    for (let i = k - 1; i >= 0; i--) {
      const L = clue[i]!;
      const base = i * stride;
      suff[base + n] = 0;
      for (let p = n - 1; p >= 0; p--) {
        let v = vals[p] !== 1 ? suff[base + p + 1]! : 0;
        if (p + L <= n && rangeFree(p, p + L)) {
          if (p + L === n) {
            if (i === k - 1) v = 1;
          } else if (vals[p + L] !== 1) {
            v = v || suff[(i + 1) * stride + p + L + 1]!;
          }
        }
        suff[base + p] = v;
      }
    }

    // placeOK[i][s]: block i can start at s in some consistent placement.
    const placeOK = this.placeOK;
    for (let i = 0; i < k; i++) {
      const L = clue[i]!;
      for (let s = 0; s + L <= n; s++) {
        let ok = 0;
        if (rangeFree(s, s + L)) {
          const before = s === 0 ? (i === 0 ? 1 : 0) : (vals[s - 1] !== 1 ? pref[i * stride + s - 1]! : 0);
          const after = s + L === n ? (i === k - 1 ? 1 : 0) : (vals[s + L] !== 1 ? suff[(i + 1) * stride + s + L + 1]! : 0);
          if (before && after) ok = 1;
        }
        placeOK[i * n + s] = ok;
      }
    }
    // canFill via a difference array over all valid block placements.
    const diff = this.diff;
    for (let p = 0; p <= n; p++) diff[p] = 0;
    for (let i = 0; i < k; i++) {
      const L = clue[i]!;
      for (let s = 0; s + L <= n; s++) {
        if (placeOK[i * n + s]) { diff[s]!++; diff[s + L]!--; }
      }
    }
    let run = 0;
    this.changedN = 0;
    for (let p = 0; p < n; p++) {
      run += diff[p]!;
      const canFill = run > 0;
      let canEmpty = false;
      if (vals[p] !== 1) {
        for (let i = 0; i <= k; i++) {
          if (pref[i * stride + p] && suff[i * stride + p + 1]) { canEmpty = true; break; }
        }
      }
      if (!canFill && !canEmpty) return -1;
      if (vals[p] === -1) {
        if (canFill && !canEmpty) {
          this.grid[line.cells[p]!] = 1;
          this.changed[this.changedN++] = line.cells[p]!;
        } else if (canEmpty && !canFill) {
          this.grid[line.cells[p]!] = 0;
          this.changed[this.changedN++] = line.cells[p]!;
        }
      }
    }
    return this.changedN > 0 ? 1 : 0;
  }

  // Number of placements of a line consistent with its known cells, capped at cap+1.
  private countPlacements(li: number, cap: number): number {
    const line = this.lines[li]!;
    const clue = line.clue;
    const k = clue.length;
    const [n] = this.loadLine(li);
    const vals = this.vals;
    const stride = n + 1;
    const cnt = this.cnt;
    cnt[0] = 1;
    for (let p = 1; p <= n; p++) cnt[p] = vals[p - 1] !== 1 ? cnt[p - 1]! : 0;
    const preZero = this.preZero;
    preZero[0] = 0;
    for (let i = 0; i < n; i++) preZero[i + 1] = preZero[i]! + (vals[i] === 0 ? 1 : 0);
    for (let i = 1; i <= k; i++) {
      const L = clue[i - 1]!;
      const base = i * stride;
      cnt[base] = 0;
      for (let p = 1; p <= n; p++) {
        let v = vals[p - 1] !== 1 ? cnt[base + p - 1]! : 0;
        if (p >= L && preZero[p]! - preZero[p - L]! === 0) {
          if (p - L === 0) {
            if (i === 1) v += 1;
          } else if (vals[p - L - 1] !== 1) {
            v += cnt[(i - 1) * stride + p - L - 1]!;
          }
        }
        cnt[base + p] = v > cap ? cap + 1 : v;
      }
    }
    return cnt[k * stride + n]!;
  }

  // Enumerate all placements of a line consistent with its known cells, up to
  // `cap` placements; returns null when there are more than cap. Each placement
  // is a Uint8Array of the line's values (0/1).
  private enumeratePlacements(li: number, cap: number): Uint8Array[] | null {
    const line = this.lines[li]!;
    const clue = line.clue;
    const k = clue.length;
    const [n] = this.loadLine(li);
    const vals = this.vals;
    const out: Uint8Array[] = [];
    const cur = new Uint8Array(n);
    const rec = (bi: number, startMin: number): boolean => {
      if (out.length > cap) return false;
      if (bi === k) {
        for (let p = startMin; p < n; p++) if (vals[p] === 1) return true;
        out.push(Uint8Array.from(cur));
        return true;
      }
      const L = clue[bi]!;
      let rem = 0;
      for (let j = bi; j < k; j++) rem += clue[j]! + 1;
      rem -= 1;
      for (let s = startMin; s + rem <= n; s++) {
        let ok = true;
        for (let p = startMin; p < s; p++) if (vals[p] === 1) { ok = false; break; }
        if (!ok) break; // any later start keeps this filled cell in the gap
        for (let p = s; p < s + L; p++) if (vals[p] === 0) { ok = false; break; }
        if (!ok) continue;
        for (let p = s; p < s + L; p++) cur[p] = 1;
        if (!rec(bi + 1, s + L + 1)) return false;
        for (let p = s; p < s + L; p++) cur[p] = 0;
      }
      return true;
    };
    if (!rec(0, 0)) return null;
    return out.length > cap ? null : out;
  }

  // Propagate line solving from the given dirty lines until a fixed point.
  // Returns false on contradiction.
  private propagate(initial: number[]): boolean {
    const L = this.lines.length;
    const inQ = new Uint8Array(L);
    const q: number[] = [];
    for (const li of initial) {
      if (!inQ[li]) { inQ[li] = 1; q.push(li); }
    }
    let head = 0;
    while (head < q.length) {
      const li = q[head++]!;
      inQ[li] = 0;
      const r = this.solveLine(li);
      if (r === -1) return false;
      if (r === 1) {
        for (let i = 0; i < this.changedN; i++) {
          const cell = this.changed[i]!;
          // crossing line: a row cell's column, or a column cell's row
          const cross = li < this.H ? this.H + (cell % this.W) : Math.floor(cell / this.W);
          if (!inQ[cross]) { inQ[cross] = 1; q.push(cross); }
        }
      }
    }
    return true;
  }

  // Probing: for each unknown cell, try both values with propagation. If one
  // contradicts, the other is forced. Returns false on contradiction. The
  // total number of trial propagations is capped by probeBudget, a work
  // budget, never by the clock.
  private probe(maxRounds: number): boolean {
    for (let round = 0; round < maxRounds; round++) {
      let forced = 0;
      const u = this.unknownCounts();
      const cells: number[] = [];
      for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === -1) cells.push(i);
      cells.sort((a, b) => {
        const ra = Math.floor(a / this.W), ca = a % this.W;
        const rb = Math.floor(b / this.W), cb = b % this.W;
        return Math.min(u[ra]!, u[this.H + ca]!) - Math.min(u[rb]!, u[this.H + cb]!);
      });
      for (const cell of cells) {
        if (this.grid[cell] !== -1) continue;
        if (this.probeCount >= this.probeBudget) return true;
        const row = Math.floor(cell / this.W);
        const col = cell % this.W;
        const saved = this.grid.slice();
        let contra1 = false, contra0 = false;
        this.probeCount++;
        this.grid[cell] = 1;
        if (!this.propagate([row, this.H + col])) contra1 = true;
        this.grid.set(saved);
        if (!contra1) {
          this.probeCount++;
          this.grid[cell] = 0;
          if (!this.propagate([row, this.H + col])) contra0 = true;
          this.grid.set(saved);
        }
        if (contra1 && contra0) return false;
        if (contra1) {
          this.grid[cell] = 0;
          if (!this.propagate([row, this.H + col])) return false;
          forced++;
        } else if (contra0) {
          this.grid[cell] = 1;
          if (!this.propagate([row, this.H + col])) return false;
          forced++;
        }
      }
      if (forced === 0) break;
    }
    return true;
  }

  private unknownCounts(): Int32Array {
    const u = new Int32Array(this.lines.length);
    for (let li = 0; li < this.lines.length; li++) {
      const line = this.lines[li]!;
      let c = 0;
      for (let i = 0; i < line.cells.length; i++) if (this.grid[line.cells[i]!] === -1) c++;
      u[li] = c;
    }
    return u;
  }

  private allKnown(): boolean {
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === -1) return false;
    return true;
  }

  // Backtracking search. `dirty` lists the lines whose inputs changed since the
  // parent's fixed point, so propagation only re-solves those. Mutates this.grid
  // to a solution on success.
  search(dirty: number[]): boolean {
    this.nodes++;
    if (this.nodes > this.budget) return false;
    if (!this.propagate(dirty)) return false;
    if (this.allKnown()) return true;
    if (this.nodes > this.budget) return false;

    // Choose the most constrained line: among the lines with the fewest
    // unknown cells, the one with the fewest consistent placements.
    const u = this.unknownCounts();
    const cand: number[] = [];
    for (let li = 0; li < this.lines.length; li++) if (u[li]! > 0) cand.push(li);
    cand.sort((a, b) => u[a]! - u[b]! || a - b);
    const shortlist = cand.slice(0, 6);
    let best = shortlist[0]!;
    let bestCount = Infinity;
    for (const li of shortlist) {
      const c = this.countPlacements(li, 512);
      if (c < bestCount) { bestCount = c; best = li; if (c <= 2) break; }
    }

    const saved = this.grid.slice();
    const line = this.lines[best]!;
    const placements = bestCount <= 256 ? this.enumeratePlacements(best, 256) : null;
    if (placements && placements.length > 0) {
      // dirty lines after applying the placement: the crossing lines of each
      // cell of this line (its own cells are fully set by the placement).
      const dirtyNext: number[] = [];
      if (best < this.H) {
        for (let c = 0; c < this.W; c++) dirtyNext.push(this.H + c);
      } else {
        for (let r = 0; r < this.H; r++) dirtyNext.push(r);
      }
      for (const pl of placements) {
        this.grid.set(saved);
        for (let i = 0; i < line.cells.length; i++) this.grid[line.cells[i]!] = pl[i]!;
        if (this.search(dirtyNext)) return true;
        if (this.nodes > this.budget) { this.grid.set(saved); return false; }
      }
      this.grid.set(saved);
      return false;
    }
    // Fallback: branch on one unknown cell of the chosen line.
    let cell = -1;
    for (let i = 0; i < line.cells.length; i++) {
      if (this.grid[line.cells[i]!] === -1) { cell = line.cells[i]!; break; }
    }
    const row = Math.floor(cell / this.W);
    const col = cell % this.W;
    for (const v of [1, 0]) {
      this.grid.set(saved);
      this.grid[cell] = v;
      if (this.search([row, this.H + col])) return true;
      if (this.nodes > this.budget) { this.grid.set(saved); return false; }
    }
    this.grid.set(saved);
    return false;
  }

  solve(): boolean {
    const all = Array.from({ length: this.lines.length }, (_, i) => i);
    if (!this.propagate(all)) return false;
    if (!this.probe(20)) return false;
    return this.search(all);
  }

  text(): string {
    const rows: string[] = [];
    for (let r = 0; r < this.H; r++) {
      let s = '';
      for (let c = 0; c < this.W; c++) s += this.grid[r * this.W + c] === 1 ? '#' : '.';
      rows.push(s);
    }
    return rows.join('\n') + '\n';
  }
}

function parsePuzzle(text: string): { W: number; H: number; rows: number[][]; cols: number[][] } {
  const lines = text.split('\n');
  const [W, H] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (s: string | undefined): number[] => {
    if (s === undefined) return [];
    const t = s.trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let r = 0; r < H!; r++) rows.push(clue(lines[1 + r]));
  const cols: number[][] = [];
  for (let c = 0; c < W!; c++) cols.push(clue(lines[1 + H! + c]));
  return { W: W!, H: H!, rows, cols };
}

for (const id of readdirSync(I).sort()) {
  const { W, H, rows, cols } = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(W, H, rows, cols);
  solver.solve();
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), solver.text());
}
