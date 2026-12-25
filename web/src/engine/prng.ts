// mulberry32 + Irwin-Hall Gaussian. Mirror of bdn04wb/prng.py (unsigned 32-bit arithmetic).

/** One step: returns [newState, uniform in [0,1)]. */
export function mb32Next(state: number): [number, number] {
  const a = (state + 0x6d2b79f5) >>> 0;
  let t = Math.imul(a ^ (a >>> 15), a | 1) >>> 0;
  t = (((t + (Math.imul(t ^ (t >>> 7), t | 61) >>> 0)) >>> 0) ^ t) >>> 0;
  const out = (t ^ (t >>> 14)) >>> 0;
  return [a, out / 4294967296.0];
}

export function streamSeed(seed: number, stream: number): number {
  return ((Math.imul(seed >>> 0, 0x9e3779b1) >>> 0) + stream) >>> 0;
}

export function uniformFill(seed: number, n: number): Float64Array {
  const out = new Float64Array(n);
  let s = seed >>> 0;
  for (let i = 0; i < n; i++) {
    const r = mb32Next(s);
    s = r[0];
    out[i] = r[1];
  }
  return out;
}

export function gaussFill(seed: number, n: number): Float64Array {
  const out = new Float64Array(n);
  let s = seed >>> 0;
  for (let i = 0; i < n; i++) {
    let acc = 0.0;
    for (let j = 0; j < 12; j++) {
      const r = mb32Next(s);
      s = r[0];
      acc += r[1];
    }
    out[i] = acc - 6.0;
  }
  return out;
}

export function bitsFill(seed: number, n: number): Int32Array {
  const out = new Int32Array(n);
  let s = seed >>> 0;
  for (let i = 0; i < n; i++) {
    const r = mb32Next(s);
    s = r[0];
    out[i] = r[1] < 0.5 ? 1 : 0;
  }
  return out;
}
