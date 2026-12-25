// NLMS, guarded RLS, ridge DCD-RLS. Line-for-line mirror of bdn04wb/adaptive.py.
type Arr = Float64Array | number[];

function checkSignals(u: Arr, d: Arr): [Float64Array, Float64Array] {
  const U = Float64Array.from(u), D = Float64Array.from(d);
  if (U.length !== D.length) throw new RangeError(`length mismatch: u has ${U.length} samples, d has ${D.length}`);
  for (let i = 0; i < U.length; i++) {
    if (!Number.isFinite(U[i]) || !Number.isFinite(D[i])) throw new RangeError("u and d must be finite (NaN/Inf rejected)");
  }
  return [U, D];
}

function checkInt(name: string, v: number, lo: number, hi: number): number {
  if (typeof v !== "number" || !Number.isInteger(v) || v < lo || v > hi) throw new RangeError(`${name} must be an int in [${lo}, ${hi}], got ${v}`);
  return v;
}

function checkFloat(name: string, v: number, lo: number, hi: number, loOpen = false, hiOpen = false): number {
  const ok = typeof v === "number" && Number.isFinite(v) && (loOpen ? v > lo : v >= lo) && (hiOpen ? v < hi : v <= hi);
  if (!ok) throw new RangeError(`${name} must be in ${loOpen ? "(" : "["}${lo}, ${hi}${hiOpen ? ")" : "]"}, got ${v}`);
  return v;
}

export interface NlmsResult { e: Float64Array; w: Float64Array }
export interface RlsResult { e: Float64Array; w: Float64Array; resets: number }
export interface DcdResult { e: Float64Array; w: Float64Array; updates_per_sample: number; min_diag_R: number }

export function nlms(u: Arr, d: Arr, nTaps = 8, mu = 0.1, eps = 1e-6): NlmsResult {
  const [U, D] = checkSignals(u, d);
  const N = checkInt("n_taps", nTaps, 1, 256);
  checkFloat("mu", mu, 0.0, 2.0, true, true);
  checkFloat("eps", eps, 0.0, 1e300, true);
  const T = D.length;
  const w = new Float64Array(N), x = new Float64Array(N), e = new Float64Array(T);
  for (let n = 0; n < T; n++) {
    for (let i = N - 1; i > 0; i--) x[i] = x[i - 1];
    x[0] = U[n];
    let y = 0.0;
    for (let i = 0; i < N; i++) y += w[i] * x[i];
    const en = D[n] - y;
    e[n] = en;
    let nrm = eps;
    for (let i = 0; i < N; i++) nrm += x[i] * x[i];
    const g = (mu * en) / nrm;
    for (let i = 0; i < N; i++) w[i] += g * x[i];
  }
  return { e, w };
}

export function rls(u: Arr, d: Arr, nTaps = 8, lam = 0.9995, delta = 1e-2, traceCap = 1e6): RlsResult {
  const [U, D] = checkSignals(u, d);
  const N = checkInt("n_taps", nTaps, 1, 256);
  checkFloat("lam", lam, 0.0, 1.0, true);
  checkFloat("delta", delta, 0.0, 1e300, true);
  checkFloat("trace_cap", traceCap, 1.0, 1e300);
  const T = D.length;
  const w = new Float64Array(N), x = new Float64Array(N), P = new Float64Array(N * N);
  for (let i = 0; i < N; i++) P[i * N + i] = 1.0 / delta;
  const Px = new Float64Array(N), k = new Float64Array(N), e = new Float64Array(T);
  let resets = 0;
  const tmax = (traceCap * N) / delta;
  const reset = () => {
    for (let i = 0; i < N; i++) {
      for (let j = 0; j < N; j++) P[i * N + j] = 0.0;
      P[i * N + i] = 1.0 / delta;
    }
    resets += 1;
  };
  for (let n = 0; n < T; n++) {
    for (let i = N - 1; i > 0; i--) x[i] = x[i - 1];
    x[0] = U[n];
    let y = 0.0;
    for (let i = 0; i < N; i++) y += w[i] * x[i];
    const en = D[n] - y;
    e[n] = en;
    for (let i = 0; i < N; i++) {
      let s = 0.0;
      for (let j = 0; j < N; j++) s += P[i * N + j] * x[j];
      Px[i] = s;
    }
    let den = lam;
    for (let i = 0; i < N; i++) den += x[i] * Px[i];
    if (!(den > 0.0) || !(den < 1e300)) { reset(); continue; }
    for (let i = 0; i < N; i++) k[i] = Px[i] / den;
    for (let i = 0; i < N; i++) w[i] += k[i] * en;
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) P[i * N + j] = (P[i * N + j] - k[i] * Px[j]) / lam;
    let tr = 0.0;
    for (let i = 0; i < N; i++) {
      for (let j = i + 1; j < N; j++) {
        const s = 0.5 * (P[i * N + j] + P[j * N + i]);
        P[i * N + j] = s;
        P[j * N + i] = s;
      }
      tr += P[i * N + i];
    }
    if (!(tr <= tmax) || !(tr > 0.0)) reset();
  }
  return { e, w, resets };
}

export function dcdRls(u: Arr, d: Arr, nTaps = 8, lam = 0.9995, delta = 1e-2, H = 1.0, Mb = 16, Nu = 4): DcdResult {
  const [U, D] = checkSignals(u, d);
  const N = checkInt("n_taps", nTaps, 1, 256);
  checkFloat("lam", lam, 0.0, 1.0, true);
  checkFloat("delta", delta, 0.0, 1e300, true);
  checkFloat("H", H, 0.0, 1e300, true);
  checkInt("Mb", Mb, 1, 52);
  checkInt("Nu", Nu, 1, 256);
  const T = D.length;
  const w = new Float64Array(N), r = new Float64Array(N), x = new Float64Array(N), R = new Float64Array(N * N);
  for (let i = 0; i < N; i++) R[i * N + i] = delta;
  const e = new Float64Array(T);
  let updTotal = 0;
  const load = (1.0 - lam) * delta;
  for (let n = 0; n < T; n++) {
    for (let i = N - 1; i > 0; i--) x[i] = x[i - 1];
    x[0] = U[n];
    for (let i = N - 1; i > 0; i--) for (let j = N - 1; j > 0; j--) R[i * N + j] = R[(i - 1) * N + (j - 1)];
    for (let j = 0; j < N; j++) {
      let v = lam * R[j] + x[0] * x[j];
      if (j === 0) v = v + load;
      R[j] = v;
      R[j * N] = v;
    }
    let y = 0.0;
    for (let i = 0; i < N; i++) y += w[i] * x[i];
    const en = D[n] - y;
    e[n] = en;
    for (let i = 0; i < N; i++) r[i] = lam * r[i] + en * x[i];
    let alpha = H * 0.5;
    let m = 1;
    let kk = 0;
    let stop = false;
    while (kk < Nu && !stop) {
      let p = 0;
      let rmax = Math.abs(r[0]);
      for (let i = 1; i < N; i++) {
        const ai = Math.abs(r[i]);
        if (ai > rmax) { rmax = ai; p = i; }
      }
      while (rmax <= 0.5 * alpha * R[p * N + p]) {
        m += 1;
        alpha *= 0.5;
        if (m > Mb) { stop = true; break; }
      }
      if (stop) break;
      const s = r[p] > 0.0 ? alpha : -alpha;
      w[p] += s;
      for (let i = 0; i < N; i++) r[i] -= s * R[i * N + p];
      kk += 1;
    }
    updTotal += kk;
  }
  let rmin = R[0];
  for (let i = 1; i < N; i++) if (R[i * N + i] < rmin) rmin = R[i * N + i];
  return { e, w, updates_per_sample: T ? updTotal / T : 0.0, min_diag_R: rmin };
}
