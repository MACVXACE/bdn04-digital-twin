// RBJ biquads (Direct Form I) and a first-order RC high-pass. Mirror of bdn04wb/filters.py.
import { TWO_PI, dcos, dsin } from "./detmath";

export type Biquad = [number, number, number, number, number];

export function biquadCoeffs(kind: "bandpass" | "lowpass" | "highpass", f0: number, fs: number, q: number): Biquad {
  if (!(f0 > 0.0 && f0 < fs / 2.0)) throw new RangeError(`f0 must be in (0, fs/2), got ${f0}`);
  if (!(q > 0.0)) throw new RangeError("q must be > 0");
  const w0 = (TWO_PI * f0) / fs;
  const c = dcos(w0);
  const s = dsin(w0);
  const alpha = s / (2.0 * q);
  const a0 = 1.0 + alpha;
  let b0: number, b1: number, b2: number;
  if (kind === "bandpass") { b0 = alpha; b1 = 0.0; b2 = -alpha; }
  else if (kind === "lowpass") { b0 = (1.0 - c) / 2.0; b1 = 1.0 - c; b2 = (1.0 - c) / 2.0; }
  else if (kind === "highpass") { b0 = (1.0 + c) / 2.0; b1 = -(1.0 + c); b2 = (1.0 + c) / 2.0; }
  else throw new RangeError(String(kind));
  return [b0 / a0, b1 / a0, b2 / a0, (-2.0 * c) / a0, (1.0 - alpha) / a0];
}

export function biquad(x: Float64Array, [b0, b1, b2, a1, a2]: Biquad): Float64Array {
  const n = x.length;
  const y = new Float64Array(n);
  let x1 = 0.0, x2 = 0.0, y1 = 0.0, y2 = 0.0;
  for (let i = 0; i < n; i++) {
    const xi = x[i];
    const yi = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    x2 = x1; x1 = xi; y2 = y1; y1 = yi;
    y[i] = yi;
  }
  return y;
}

export function applyBiquads(x: Float64Array, coeffs: Biquad[]): Float64Array {
  let y = x;
  for (const c of coeffs) y = biquad(y, c);
  return y === x ? x.slice() : y;
}

export function rcHighpass(x: Float64Array, fc: number, fs: number): Float64Array {
  const n = x.length;
  const y = new Float64Array(n);
  const rc = 1.0 / (6.283185307179586 * fc);
  const dt = 1.0 / fs;
  const a = rc / (rc + dt);
  let yp = 0.0, xp = 0.0;
  for (let i = 0; i < n; i++) {
    const yi = a * (yp + x[i] - xp);
    y[i] = yi;
    yp = yi;
    xp = x[i];
  }
  return y;
}
