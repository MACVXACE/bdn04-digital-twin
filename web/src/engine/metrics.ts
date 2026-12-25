// Link metrics. Mirror of bdn04wb/metrics.py.
import { dlog10 } from "./detmath";

export const DB3 = 1.9952623149688795;
export const SMOOTH_BITS = 100;

export function decisionStats(y: Float64Array, car: Float64Array, spb: number, nBits: number, delay: number): Float64Array {
  const n = y.length, P = car.length;
  const st = new Float64Array(nBits);
  for (let k = 0; k < nBits; k++) {
    let s = 0.0;
    for (let j = 0; j < spb; j++) {
      const i = k * spb + j;
      const idx = i + delay;
      const v = idx < n ? y[idx] : 0.0;
      s += v * car[idx % P];
    }
    st[k] = s;
  }
  return st;
}

function medianSorted(a: Float64Array): number {
  const m = a.length;
  if (m === 0) return 0.0;
  if (m % 2 === 1) return a[(m - 1) / 2];
  return 0.5 * (a[m / 2 - 1] + a[m / 2]);
}

function insertionSort(a: Float64Array): Float64Array {
  const b = a.slice();
  for (let i = 1; i < b.length; i++) {
    const v = b[i];
    let j = i - 1;
    while (j >= 0 && b[j] > v) { b[j + 1] = b[j]; j--; }
    b[j + 1] = v;
  }
  return b;
}

export function errorCurve(stats: Float64Array, ideal: Float64Array, bits: Int32Array, W: number): Float64Array {
  const K = stats.length;
  const r = new Float64Array(K);
  for (let k = 0; k < K; k++) {
    const sg = bits[k] === 1 ? 1.0 : -1.0;
    const m2 = ideal[k] * ideal[k];
    const dv = sg * stats[k] - Math.abs(ideal[k]);
    r[k] = m2 > 0.0 ? (dv * dv) / m2 : 0.0;
  }
  const avg = new Float64Array(K);
  for (let k = 0; k < K; k++) {
    let j0 = k - W + 1;
    if (j0 < 0) j0 = 0;
    let s = 0.0;
    for (let j = j0; j <= k; j++) s += r[j];
    avg[k] = s / (k + 1 - j0);
  }
  return avg;
}

export function settle(avg: Float64Array, db3: number): [number, number] {
  const K = avg.length;
  if (K === 0) return [0.0, 0];
  const ss = medianSorted(insertionSort(avg.slice(Math.floor((3 * K) / 4))));
  const thr = ss * db3;
  let last = -1;
  for (let k = 0; k < K; k++) if (avg[k] > thr) last = k;
  return [ss, last + 1];
}

export function snrTerms(stats: Float64Array, bits: Int32Array, k0: number): [number, number] {
  const K = stats.length;
  const cnt = K - k0;
  if (cnt <= 0) return [0.0, 0.0];
  let mu = 0.0;
  for (let k = k0; k < K; k++) mu += (bits[k] === 1 ? 1.0 : -1.0) * stats[k];
  mu = mu / cnt;
  let v = 0.0;
  for (let k = k0; k < K; k++) {
    const dv = (bits[k] === 1 ? 1.0 : -1.0) * stats[k] - mu;
    v += dv * dv;
  }
  return [mu, v / cnt];
}

export function countErrors(stats: Float64Array, bits: Int32Array): number {
  let e = 0;
  for (let k = 0; k < stats.length; k++) if ((stats[k] > 0.0 ? 1 : 0) !== bits[k]) e++;
  return e;
}

export function snrDb(mu: number, v: number): number {
  const num = mu > 0.0 ? mu * mu : 0.0;
  if (num <= 0.0) return -300.0;
  if (v <= 0.0) return 300.0;
  return Math.max(-300.0, Math.min(300.0, 10.0 * dlog10(num / v)));
}

export interface ChainMetrics {
  errors: number; bits: number; ber: number; ber_upper95: number | null; snr_db: number;
  settle_bits: number; settle_ms: number; steady_error_db: number; decision_delay_us?: number;
  [k: string]: unknown;
}

export function chainMetrics(stats: Float64Array, ideal: Float64Array, bits: Int32Array, rb: number): [ChainMetrics, Float64Array] {
  const K = stats.length;
  const errors = countErrors(stats, bits);
  const k0 = Math.floor(K / 4);
  const [mu, v] = snrTerms(stats, bits, k0);
  const avg = errorCurve(stats, ideal, bits, SMOOTH_BITS);
  const [ss, nSettle] = settle(avg, DB3);
  return [{
    errors, bits: K, ber: K ? errors / K : 0.0, ber_upper95: K ? (errors === 0 ? 3.0 / K : null) : null,
    snr_db: snrDb(mu, v), settle_bits: nSettle, settle_ms: (nSettle / rb) * 1e3,
    steady_error_db: ss > 0 ? 10.0 * dlog10(ss) : -300.0,
  }, avg];
}
