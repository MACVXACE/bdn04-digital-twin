// Display formatting only (no engine maths).

export function fmtFreq(hz: number): string {
  if (!Number.isFinite(hz)) return "n/a";
  const a = Math.abs(hz);
  const t = (v: number, u: string) => `${Number(v.toPrecision(3))} ${u}`;
  if (a >= 1e6) return t(hz / 1e6, "MHz");
  if (a >= 1e3) return t(hz / 1e3, "kHz");
  return t(hz, "Hz");
}

/** Seconds to a compact label with the right unit (µs below 1 ms). */
export function fmtTime(s: number, digits = 3): string {
  if (!Number.isFinite(s)) return "n/a";
  const a = Math.abs(s);
  if (a < 1e-3) return `${Number((s * 1e6).toPrecision(digits))} µs`;
  if (a < 1) return `${Number((s * 1e3).toPrecision(digits))} ms`;
  return `${Number(s.toPrecision(digits))} s`;
}

export const fmtInt = (n: number): string => (Number.isFinite(n) ? Math.round(n).toLocaleString("en-US") : "n/a");

export function fmtFixed(v: number, d = 1): string {
  if (!Number.isFinite(v)) return "n/a";
  const s = v.toFixed(d);
  return s === `-${(0).toFixed(d)}` ? (0).toFixed(d) : s;
}

export function fmtSci(v: number, d = 1): string {
  return Number.isFinite(v) ? v.toExponential(d) : "n/a";
}

/** Engineering-style tick label for a linear axis. */
export function fmtTick(v: number, step: number): string {
  if (v === 0) return "0";
  const decimals = Math.max(0, Math.min(6, -Math.floor(Math.log10(Math.abs(step)) + 1e-9)));
  const a = Math.abs(v);
  if (a >= 1e4 || a < 1e-3) return v.toExponential(1);
  return v.toFixed(decimals);
}

export function niceTicks(lo: number, hi: number, n = 5): { ticks: number[]; step: number } {
  if (!(hi > lo)) return { ticks: [lo], step: 1 };
  const raw = (hi - lo) / n;
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => s >= raw) ?? raw;
  const ticks: number[] = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9 * step; v += step) ticks.push(Number(v.toPrecision(12)));
  return { ticks, step };
}

/** Decade ticks for a log axis, e.g. 1e3..1e7. */
export function decadeTicks(lo: number, hi: number): number[] {
  const out: number[] = [];
  for (let e = Math.ceil(Math.log10(lo) - 1e-9); e <= Math.floor(Math.log10(hi) + 1e-9); e++) out.push(Math.pow(10, e));
  return out;
}
