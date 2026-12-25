// Adversarial / stability tests mirrored from tests/test_wb_adversarial.py.
import { describe, expect, it } from "vitest";
import { configFrom, dcdRls, dsinCycles, eqsChannelPoint, gaussFill, nlms, pathLength, rls } from "../src/engine";

const ALGOS: Record<string, (u: Float64Array, d: Float64Array) => { e: Float64Array; w: Float64Array }> = {
  nlms: (u, d) => nlms(u, d, 8, 0.5, 1e-6),
  rls: (u, d) => rls(u, d, 8, 0.995, 1e-2),
  dcd: (u, d) => dcdRls(u, d, 8, 0.995, 1e-2, 1.0, 16, 4),
};
const allFinite = (a: Float64Array) => a.every((v) => Number.isFinite(v));
const maxAbs = (a: Float64Array) => a.reduce((m, v) => Math.max(m, Math.abs(v)), 0);

describe("adversarial", () => {
  for (const [name, fn] of Object.entries(ALGOS)) {
    it(`${name}: NaN/Inf rejected`, () => {
      for (const bad of [NaN, Infinity, -Infinity]) {
        const u = gaussFill(1, 100), d = gaussFill(2, 100);
        u[37] = bad;
        expect(() => fn(u, d)).toThrow(/finite/);
        u[37] = 0;
        d[5] = bad;
        expect(() => fn(u, d)).toThrow(/finite/);
      }
    });
    it(`${name}: length mismatch rejected`, () => {
      expect(() => fn(new Float64Array(10), new Float64Array(20))).toThrow(/length mismatch/);
    });
    it(`${name}: empty input`, () => {
      expect(fn(new Float64Array(0), new Float64Array(0)).e.length).toBe(0);
    });
    it(`${name}: 2k active + 300k silent + burst stays finite and bounded`, () => {
      const a = gaussFill(3, 2000), b = gaussFill(4, 2000);
      const n = 2000 + 300000 + 2000;
      const u = new Float64Array(n), d = new Float64Array(n);
      for (let i = 0; i < 2000; i++) { u[i] = a[i]; d[i] = 0.5 * a[i]; u[302000 + i] = b[i]; d[302000 + i] = 0.5 * b[i]; }
      const r = fn(u, d);
      expect(allFinite(r.e) && allFinite(r.w)).toBe(true);
      expect(maxAbs(r.w)).toBeLessThan(10);
    });
    it(`${name}: zero-energy reference leaves weights at 0 and e = d`, () => {
      const d = gaussFill(5, 5000);
      const r = fn(new Float64Array(5000), d);
      expect(Array.from(r.w)).toEqual(new Array(8).fill(0));
      expect(Array.from(r.e)).toEqual(Array.from(d));
    });
    it(`${name}: 50 Hz reference at 4 MS/s (rank-1 R) stays finite`, () => {
      const n = 200000;
      const u = new Float64Array(n), d = new Float64Array(n), g = gaussFill(6, n);
      for (let i = 0; i < n; i++) { u[i] = dsinCycles((i * 50.0) / 4e6); d[i] = 0.9 * u[i] + 1e-3 * g[i]; }
      const r = fn(u, d);
      expect(allFinite(r.e)).toBe(true);
      expect(maxAbs(r.w)).toBeLessThan(100);
    });
  }
  it("parameter validation", () => {
    const z = new Float64Array(4);
    expect(() => rls(z, z, 8, 1.5)).toThrow(RangeError);
    expect(() => rls(z, z, 8, 0)).toThrow(RangeError);
    expect(() => rls(z, z, 8, 0.99, 0)).toThrow(RangeError);
    expect(() => rls(z, z, 2.5)).toThrow(RangeError);
    expect(() => dcdRls(z, z, 8, 0.99, 1e-2, 1, 53)).toThrow(RangeError);
    expect(() => dcdRls(z, z, 8, 0.99, 1e-2, 1, 0)).toThrow(RangeError);
    expect(() => dcdRls(z, z, 8, 0.99, 1e-2, 0)).toThrow(RangeError);
    expect(() => dcdRls(z, z, 8, 0.99, 1e-2, 1, 16, 0)).toThrow(RangeError);
    expect(() => nlms(z, z, 8, 2.0)).toThrow(RangeError);
    expect(() => nlms(z, z, 8, 0.0)).toThrow(RangeError);
    expect(() => nlms(z, z, 8, 0.5, 0)).toThrow(RangeError);
  });
  it("DCD weights sit on the H/2^Mb grid", () => {
    const u = gaussFill(7, 3000), d = new Float64Array(3000);
    for (let i = 0; i < 3000; i++) d[i] = 0.8 * u[i] - (i > 0 ? 0.3 * u[i - 1] : 0);
    const r = dcdRls(u, d, 6, 0.99, 1e-2, 2.0, 12, 3);
    for (const w of r.w) expect(Number.isInteger(w / (2.0 / 4096))).toBe(true);
  });
  it("channel input validation", () => {
    for (const f of [0, -1, 1e7 + 1, NaN, Infinity]) expect(() => eqsChannelPoint(f, configFrom())).toThrow(RangeError);
    for (const o of [{ distance: 0 }, { distance: 6 }, { c_body_total: 0 }, { c_ret_tx: -1e-12 }, { r_load: 0 }, { path: "nowhere" }, { n_seg: 1 }, { electrode: "gold" }]) {
      expect(() => eqsChannelPoint(5e5, configFrom(o))).toThrow(RangeError);
    }
    expect(eqsChannelPoint(5e5, configFrom({ distance: pathLength("wrist_to_head") })).rx_node).toBe(48);
  });
});
