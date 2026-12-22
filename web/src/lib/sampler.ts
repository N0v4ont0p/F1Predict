// The staged Plackett-Luce sampler with retirements, ported from f1p.eval.forecast.sample_orders
// so the What-if Lab can re-run a forecast in the browser. Same model, same estimators:
//   - each car is classified with probability pFinish;
//   - place k (for the first stageScales.length places) goes to an exponential race among the
//     classified cars still unplaced, with rates exp(stageScales[k] * logStrength);
//   - the remaining classified cars follow by plain Plackett-Luce (Gumbel-max) and the
//     retirements fill the slots behind them;
//   - P(win) is Rao-Blackwellised: the exact PL win probability given each sampled finisher set;
//   - when another model set P(win) (winTilt, before the weekend), P(win) is tilted by it and the
//     sampled orders are reweighted to match: the order behind the winner is unchanged.
// No imports: this module also runs under `node --experimental-strip-types` for the
// cross-language check (scripts/check-sampler.ts).

export interface SampleInput {
  logStrength: number[];
  pFinish: number[];
  stageScales: number[] | null;
  /** log(published P(win) / this sampler's own P(win)) per car; null = no winner model. */
  winTilt?: number[] | null;
  samples: number;
  seed: number;
}

export interface SampleOutput {
  /** positionProbs[i][k] = P(car i finishes in place k+1). */
  positionProbs: number[][];
  pWin: number[];
  pFinish: number[];
}

/** mulberry32: a small, fast, well-distributed 32-bit PRNG (seeded, reproducible). */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (((t ^ (t >>> 14)) >>> 0) + 0.5) / 4294967296; // in (0, 1), never 0
  };
}

export function sample(input: SampleInput): SampleOutput {
  const { logStrength: ls, pFinish, samples } = input;
  const n = ls.length;
  const stages = input.stageScales ? Math.min(input.stageScales.length, n) : 0;
  const scales = input.stageScales ?? [];
  const u = rng(input.seed);
  const max = Math.max(...ls);
  const centred = ls.map((v) => v - max);
  // exp(-scale_k * centred_i) for every stage, precomputed
  const invW: Float64Array[] = [];
  for (let k = 0; k < stages; k++) {
    const s = scales[k] ?? 1;
    invW.push(Float64Array.from(centred, (c) => Math.exp(-s * c)));
  }
  const firstScale = stages > 0 ? (scales[0] ?? 1) : 1;
  const winW = Float64Array.from(centred, (c) => Math.exp(firstScale * c));

  const counts = Array.from({ length: n }, () => new Float64Array(n));
  const winAcc = new Float64Array(n);
  const finAcc = new Float64Array(n);
  const key = new Float64Array(n);
  const finished = new Uint8Array(n);
  const avail = new Uint8Array(n);
  const order = new Int32Array(n);
  const tilt = input.winTilt ?? null;
  const orders = tilt ? new Int32Array(samples * n) : null; // kept to reweight at the end

  for (let s = 0; s < samples; s++) {
    let tot = 0;
    for (let i = 0; i < n; i++) {
      const fin = u() < (pFinish[i] ?? 1) ? 1 : 0;
      finished[i] = fin;
      avail[i] = fin;
      key[i] = (ls[i] ?? 0) - Math.log(-Math.log(u())) - (fin ? 0 : 1e9);
      if (fin) {
        finAcc[i] = (finAcc[i] ?? 0) + 1;
        tot += winW[i] ?? 0;
      }
    }
    if (tot > 0) {
      for (let i = 0; i < n; i++)
        if (finished[i]) winAcc[i] = (winAcc[i] ?? 0) + (winW[i] ?? 0) / tot;
    }
    for (let k = 0; k < stages; k++) {
      let best = -1;
      let bestT = Number.POSITIVE_INFINITY;
      const w = invW[k] as Float64Array;
      for (let i = 0; i < n; i++) {
        if (!avail[i]) continue;
        const t = -Math.log(u()) * (w[i] ?? 1);
        if (t < bestT) {
          bestT = t;
          best = i;
        }
      }
      if (best < 0) break;
      avail[best] = 0;
      key[best] = 1e12 - k;
    }
    for (let i = 0; i < n; i++) order[i] = i;
    order.sort((a, b) => (key[b] ?? 0) - (key[a] ?? 0));
    orders?.set(order, s * n);
    for (let p = 0; p < n; p++) {
      const row = counts[order[p] as number] as Float64Array;
      row[p] = (row[p] ?? 0) + 1;
    }
  }
  const winTotal = winAcc.reduce((a, b) => a + b, 0) || 1;
  const pWin = Array.from(winAcc, (w) => w / winTotal);
  const pFinishOut = Array.from(finAcc, (f) => f / samples);
  if (tilt && orders) {
    const tilted = pWin.map((p, i) => p * Math.exp(tilt[i] ?? 0));
    const total = tilted.reduce((a, b) => a + b, 0) || 1;
    const win = tilted.map((p) => p / total);
    return { positionProbs: reweighted(orders, win), pWin: win, pFinish: pFinishOut };
  }
  return {
    positionProbs: counts.map((row) => Array.from(row, (c) => c / samples)),
    pWin,
    pFinish: pFinishOut,
  };
}

/** Position probabilities with the sampled orders (samples x n, best first) weighted so that
 * P(P1) is exactly `win`. A car that never won a sample gets its share by moving it to the
 * front of all of them. Port of f1p.eval.forecast.reweighted_position_matrix. */
function reweighted(orders: Int32Array, win: number[]): number[][] {
  const n = win.length;
  const samples = orders.length / n;
  const wins = new Float64Array(n);
  for (let o = 0; o < orders.length; o += n) {
    const w = orders[o] as number;
    wins[w] = (wins[w] ?? 0) + 1;
  }
  const out = Array.from({ length: n }, () => new Float64Array(n));
  const add = (car: number, place: number, weight: number) => {
    const row = out[car] as Float64Array;
    row[place] = (row[place] ?? 0) + weight;
  };
  const unseen = win.flatMap((p, i) => (p > 0 && !wins[i] ? [i] : []));
  for (let o = 0; o < orders.length; o += n) {
    const first = orders[o] as number;
    const weight = (win[first] ?? 0) / (wins[first] ?? 1);
    for (let p = 0; p < n; p++) add(orders[o + p] as number, p, weight);
    for (const i of unseen) {
      const share = (win[i] ?? 0) / samples;
      add(i, 0, share);
      let place = 1;
      for (let p = 0; p < n; p++) {
        const car = orders[o + p] as number;
        if (car !== i) add(car, place++, share);
      }
    }
  }
  return out.map((row) => Array.from(row));
}
