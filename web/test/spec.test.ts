// Spec-first cases from spec/spec.json (shared with tests/test_wb_spec.py).
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  adc, closedFormDb, configFrom, dcdRls, dcos, dexp, dlog, dlog10, dpow, dsin, eqsChannelPoint, epsComplex, epsR, nlms, rls, sigma, snrDb, snrTerms,
  solveNetlist, TISSUES, type Branch, type ColeCole,
} from "../src/engine";

const SPEC = JSON.parse(readFileSync(new URL("../../spec/spec.json", import.meta.url), "utf8"));
const relClose = (a: number, b: number, rel: number) => Math.abs(a - b) <= rel * Math.abs(b);

describe("spec.json", () => {
  for (const c of SPEC.cases) {
    it(`${c.id} ${c.fn}`, () => {
      switch (c.fn) {
        case "dsin": case "dcos": {
          const v = (c.fn === "dsin" ? dsin : dcos)(c.x);
          expect(Math.abs(v - c.expect)).toBeLessThanOrEqual(c.abs_tol);
          break;
        }
        case "dlog": case "dexp": case "dlog10": {
          const v = ({ dlog, dexp, dlog10 } as Record<string, (x: number) => number>)[c.fn](c.x);
          expect(Math.abs(v - c.expect)).toBeLessThanOrEqual(c.abs_tol);
          break;
        }
        case "dpow": {
          expect(Math.abs(dpow(c.x, c.p) - c.expect)).toBeLessThanOrEqual(c.abs_tol);
          break;
        }
        case "debye": {
          const t: ColeCole = { name: "debye", epsInf: c.eps_inf, sigmaI: 0.0, dEps: [c.d_eps, 0, 0, 0], tau: [c.tau, 1, 1, 1], alpha: [0, 0, 0, 0] };
          const [re, im] = epsComplex(t, c.f);
          expect(relClose(re, c.expect_re, c.rel_tol)).toBe(true);
          expect(relClose(im, c.expect_im, c.rel_tol)).toBe(true);
          break;
        }
        case "tissue": {
          const t = TISSUES[c.tissue];
          expect(relClose(sigma(t, c.f), c.expect_sigma, c.rel_tol)).toBe(true);
          expect(relClose(epsR(t, c.f), c.expect_eps_r, c.rel_tol)).toBe(true);
          break;
        }
        case "netlist": {
          const [vr, vi] = solveNetlist(c.n_nodes, c.branches as Branch[], c.src, c.f);
          expect(Math.abs(vr[c.node] - c.expect_re)).toBeLessThanOrEqual(c.abs_tol);
          expect(Math.abs(vi[c.node] - c.expect_im)).toBeLessThanOrEqual(c.abs_tol);
          break;
        }
        case "eqs_vs_closed_form": {
          const cfg = configFrom(c.channel);
          expect(Math.abs(eqsChannelPoint(c.f, cfg).mag_db - closedFormDb(cfg))).toBeLessThanOrEqual(c.abs_tol_db);
          break;
        }
        case "nlms": {
          const r = nlms(c.u, c.d, c.n_taps, c.mu, c.eps);
          r.e.forEach((v, i) => expect(Math.abs(v - c.expect_e[i])).toBeLessThanOrEqual(c.abs_tol));
          r.w.forEach((v, i) => expect(Math.abs(v - c.expect_w[i])).toBeLessThanOrEqual(c.abs_tol));
          break;
        }
        case "rls": {
          const r = rls(c.u, c.d, c.n_taps, c.lam, c.delta);
          r.e.forEach((v, i) => expect(Math.abs(v - c.expect_e[i])).toBeLessThanOrEqual(c.abs_tol));
          r.w.forEach((v, i) => expect(Math.abs(v - c.expect_w[i])).toBeLessThanOrEqual(c.abs_tol));
          expect(r.resets).toBe(c.expect_resets);
          break;
        }
        case "dcd": {
          const r = dcdRls(c.u, c.d, c.n_taps, c.lam, c.delta, c.H, c.Mb, c.Nu);
          expect(Array.from(r.e)).toEqual(c.expect_e);
          expect(Array.from(r.w)).toEqual(c.expect_w);
          expect(r.updates_per_sample).toBe(c.expect_updates_per_sample);
          break;
        }
        case "snr": {
          const st = Float64Array.from(c.stats);
          const [mu, v] = snrTerms(st, Int32Array.from(c.bits), Math.floor(st.length / 4));
          expect(Math.abs(snrDb(mu, v) - c.expect_db)).toBeLessThanOrEqual(c.abs_tol);
          break;
        }
        case "adc": {
          const [out, clipped] = adc(Float64Array.from(c.x), c.full_scale, c.bits);
          expect(Array.from(out)).toEqual(c.expect);
          expect(clipped).toBe(c.expect_clipped);
          break;
        }
        default:
          throw new Error(`unknown spec fn ${c.fn}`);
      }
    });
  }
});
