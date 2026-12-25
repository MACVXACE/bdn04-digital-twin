// Deterministic elementary functions. Line-for-line mirror of bdn04wb/detmath.py.
// libm sin/cos differ by an ULP between V8 and glibc; these use arithmetic only.
export const PI = 3.141592653589793;
export const TWO_PI = 6.283185307179586;
export const HALF_PI = 1.5707963267948966;

/** Round half up: floor(x + 0.5). */
export function fround(x: number): number {
  return Math.floor(x + 0.5);
}

export function dsin(x: number): number {
  const k = Math.floor(x / TWO_PI + 0.5);
  let r = x - k * TWO_PI;
  if (r > HALF_PI) r = PI - r;
  else if (r < -HALF_PI) r = -PI - r;
  const r2 = r * r;
  let t = 1.0;
  for (let m = 20; m >= 2; m -= 2) t = 1.0 - (r2 / (m * (m + 1))) * t;
  return r * t;
}

export function dcos(x: number): number {
  return dsin(x + HALF_PI);
}

export function dsinCycles(c: number): number {
  const f = c - Math.floor(c);
  return dsin(TWO_PI * f);
}

export function dcosCycles(c: number): number {
  const f = c - Math.floor(c);
  return dcos(TWO_PI * f);
}

// Deterministic log / exp / pow. Mirror of bdn04wb/detmath.py (see the note there: libm pow was
// the only source of cross-language drift in the channel model).
export const LN2_HI = 0.6931471803691238;
export const LN2_LO = 1.9082149292705877e-10;
export const LN2 = 0.6931471805599453;
export const LN10 = 2.302585092994046;
export const SQRT2 = 1.4142135623730951;
export const SQRT1_2 = 0.7071067811865476;

export function dlog(x: number): number {
  if (!(x > 0.0) || x === Infinity) return NaN;
  let m = x;
  let e = 0;
  while (m >= SQRT2) { m = m * 0.5; e += 1; }
  while (m < SQRT1_2) { m = m * 2.0; e -= 1; }
  const s = (m - 1.0) / (m + 1.0);
  const s2 = s * s;
  let t = 1.0 / 23.0;
  for (let k = 21; k >= 1; k -= 2) t = 1.0 / k + s2 * t;
  return e * LN2_HI + (e * LN2_LO + 2.0 * s * t);
}

export function dexp(y: number): number {
  if (y !== y) return NaN;
  if (y > 709.782712893384) return Infinity;
  if (y < -745.2) return 0.0;
  let k = Math.floor(y / LN2 + 0.5);
  const r = (y - k * LN2_HI) - k * LN2_LO;
  let t = 1.0;
  for (let n = 20; n >= 1; n--) t = 1.0 + (r * t) / n;
  while (k > 0) { t = t * 2.0; k -= 1; }
  while (k < 0) { t = t * 0.5; k += 1; }
  return t;
}

export function dpow(x: number, p: number): number {
  if (x === 0.0 && p > 0.0) return 0.0;
  return dexp(p * dlog(x));
}

export const dlog10 = (x: number): number => dlog(x) / LN10;
export const dpow10 = (v: number): number => dexp(v * LN10);
