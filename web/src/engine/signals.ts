// Deterministic sources. Mirror of bdn04wb/signals.py.
import { TWO_PI, dcos, dsinCycles } from "./detmath";
import { biquad, biquadCoeffs } from "./filters";
import { gaussFill } from "./prng";

export function carrierTable(period: number): Float64Array {
  const c = new Float64Array(period);
  for (let k = 0; k < period; k++) c[k] = dcos((TWO_PI * k) / period);
  return c;
}

export function bpsk(bits: Int32Array, spb: number, period: number, amp: number): Float64Array {
  const car = carrierTable(period);
  const out = new Float64Array(bits.length * spb);
  for (let k = 0; k < bits.length; k++) {
    const sym = bits[k] === 1 ? amp : -amp;
    for (let j = 0; j < spb; j++) {
      const i = k * spb + j;
      out[i] = sym * car[i % period];
    }
  }
  return out;
}

export function upsampleLinear(xLo: Float64Array, D: number, n: number): Float64Array {
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const k = Math.floor(i / D);
    const frac = (i - k * D) / D;
    const a = xLo[k];
    const b = xLo[k + 1];
    out[i] = a + (b - a) * frac;
  }
  return out;
}

export function hannBump(t: number, t0: number, width: number): number {
  if (t < t0 || t > t0 + width) return 0.0;
  return 0.5 - 0.5 * dcos((TWO_PI * (t - t0)) / width);
}

export function smoothstep(t: number, t0: number, tau: number): number {
  if (t <= t0) return 0.0;
  if (t >= t0 + tau) return 1.0;
  return 0.5 - 0.5 * dcos((3.141592653589793 * (t - t0)) / tau);
}

function rms(x: Float64Array): number {
  let s = 0.0;
  for (let i = 0; i < x.length; i++) s += x[i] * x[i];
  return x.length > 0 ? Math.sqrt(s / x.length) : 0.0;
}

export function emgLo(seed: number, nLo: number, fsLo: number, bursts: number[][], floor: number, targetRms: number): Float64Array {
  const g = gaussFill(seed, nLo);
  const hp = biquadCoeffs("highpass", 20.0, fsLo, 0.7071067811865476);
  const lp = biquadCoeffs("lowpass", 450.0, fsLo, 0.7071067811865476);
  const x = biquad(biquad(g, hp), lp);
  for (let i = 0; i < nLo; i++) {
    const t = i / fsLo;
    let v = floor;
    for (const b of bursts) v += hannBump(t, b[0], b[1]);
    x[i] = x[i] * v;
  }
  const r = rms(x);
  if (r > 0.0) {
    const s = targetRms / r;
    for (let i = 0; i < nLo; i++) x[i] = x[i] * s;
  }
  return x;
}

export function mainsLo(nLo: number, fsLo: number, f0: number, amp: number, harmonics: number[], phases: number[], burst: number[] | null): Float64Array {
  const amps = harmonics.map((h) => amp * h);
  const out = new Float64Array(nLo);
  for (let i = 0; i < nLo; i++) {
    const t = i / fsLo;
    let v = 0.0;
    for (let h = 0; h < amps.length; h++) {
      const harm = 2 * h + 1;
      v += amps[h] * dsinCycles(harm * f0 * t + phases[h]);
    }
    if (burst !== null) v = v * hannBump(t, burst[0], burst[1]);
    out[i] = v;
  }
  return out;
}

export function motionLo(seed: number, nLo: number, fsLo: number, steps: number[], stepAmp: number, smooth: number,
  gainBumps: number[][], gainDepth: number): [Float64Array, Float64Array] {
  const u = gaussFill(seed, steps.length);
  const a = Array.from(u, (v) => stepAmp * Math.max(-1.0, Math.min(1.0, v / 3.0)));
  const base = new Float64Array(nLo), gain = new Float64Array(nLo);
  for (let i = 0; i < nLo; i++) {
    const t = i / fsLo;
    let b = 0.0;
    for (let k = 0; k < steps.length; k++) b += a[k] * smoothstep(t, steps[k], smooth);
    let g = 0.0;
    for (let k = 0; k < gainBumps.length; k++) g += hannBump(t, gainBumps[k][0], gainBumps[k][1]);
    base[i] = b;
    gain[i] = gainDepth * g;
  }
  return [base, gain];
}

export function tone(n: number, f: number, fs: number, amp: number): Float64Array {
  const out = new Float64Array(n);
  const r = f / fs;
  for (let i = 0; i < n; i++) out[i] = amp * dsinCycles(i * r);
  return out;
}

export function fir(h: number[], x: Float64Array): Float64Array {
  const n = x.length;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0.0;
    for (let k = 0; k < h.length; k++) if (i - k >= 0) s += h[k] * x[i - k];
    out[i] = s;
  }
  return out;
}
