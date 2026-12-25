// Gabriel 1996 4-pole Cole-Cole tissue model. Mirror of bdn04wb/tissue.py.
import { HALF_PI, dcos, dpow, dsin } from "./detmath";

export const EPS0 = 8.8541878128e-12;
const TWO_PI = 6.283185307179586;

export interface ColeCole {
  name: string;
  epsInf: number;
  sigmaI: number;
  dEps: readonly [number, number, number, number];
  tau: readonly [number, number, number, number];
  alpha: readonly [number, number, number, number];
}

/** Smith's complex division (a / b). */
export function cdiv(ar: number, ai: number, br: number, bi: number): [number, number] {
  if (Math.abs(br) >= Math.abs(bi)) {
    const r = bi / br;
    const den = br + bi * r;
    return [(ar + ai * r) / den, (ai - ar * r) / den];
  }
  const r = br / bi;
  const den = br * r + bi;
  return [(ar * r + ai) / den, (ai * r - ar) / den];
}

export function jpow(x: number, p: number): [number, number] {
  const m = dpow(x, p);
  return [m * dcos(p * HALF_PI), m * dsin(p * HALF_PI)];
}

export function epsComplex(t: ColeCole, f: number): [number, number] {
  if (!(f > 0.0) || !Number.isFinite(f)) throw new RangeError(`frequency must be finite and > 0, got ${f}`);
  const w = TWO_PI * f;
  let re = t.epsInf;
  let im = 0.0;
  for (let n = 0; n < 4; n++) {
    const [pr, pi] = jpow(w * t.tau[n], 1.0 - t.alpha[n]);
    const [qr, qi] = cdiv(t.dEps[n], 0.0, 1.0 + pr, pi);
    re += qr;
    im += qi;
  }
  im -= t.sigmaI / (w * EPS0);
  return [re, im];
}

/** gamma = j w eps0 eps*  -> [sigma_eff, w eps0 eps'] (S/m). */
export function admittivity(t: ColeCole, f: number): [number, number] {
  const [re, im] = epsComplex(t, f);
  const w = TWO_PI * f;
  return [-w * EPS0 * im, w * EPS0 * re];
}

export const sigma = (t: ColeCole, f: number) => admittivity(t, f)[0];
export const epsR = (t: ColeCole, f: number) => epsComplex(t, f)[0];

const ps = 1e-12, ns = 1e-9, us = 1e-6, ms = 1e-3;

export const TISSUES: Record<string, ColeCole> = {
  muscle: { name: "Muscle", epsInf: 4.0, sigmaI: 0.2, dEps: [50.0, 7000.0, 1.2e6, 2.5e7],
    tau: [7.234 * ps, 353.678 * ns, 318.310 * us, 2.274 * ms], alpha: [0.1, 0.1, 0.1, 0.0] },
  fat: { name: "Fat (not infiltrated)", epsInf: 2.5, sigmaI: 0.01, dEps: [3.0, 15.0, 3.3e4, 1.0e7],
    tau: [7.958 * ps, 15.915 * ns, 159.155 * us, 7.958 * ms], alpha: [0.2, 0.1, 0.05, 0.01] },
  skin_dry: { name: "Skin (dry)", epsInf: 4.0, sigmaI: 0.0002, dEps: [32.0, 1100.0, 0.0, 0.0],
    tau: [7.234 * ps, 32.481 * ns, 159.155 * us, 15.915 * ms], alpha: [0.0, 0.2, 0.2, 0.2] },
  skin_wet: { name: "Skin (wet)", epsInf: 4.0, sigmaI: 0.0004, dEps: [39.0, 280.0, 3.0e4, 3.0e4],
    tau: [7.958 * ps, 79.577 * ns, 1.592 * us, 1.592 * ms], alpha: [0.1, 0.0, 0.16, 0.2] },
  bone: { name: "Bone (cortical)", epsInf: 2.5, sigmaI: 0.02, dEps: [10.0, 180.0, 5000.0, 1.0e5],
    tau: [13.263 * ps, 79.577 * ns, 159.155 * us, 15.915 * ms], alpha: [0.2, 0.2, 0.2, 0.0] },
  blood: { name: "Blood", epsInf: 4.0, sigmaI: 0.7, dEps: [56.0, 5200.0, 0.0, 0.0],
    tau: [8.377 * ps, 132.629 * ns, 159.155 * us, 15.915 * ms], alpha: [0.1, 0.1, 0.2, 0.0] },
  grey_matter: { name: "Brain (grey matter)", epsInf: 4.0, sigmaI: 0.02, dEps: [45.0, 400.0, 2.0e5, 4.5e7],
    tau: [7.958 * ps, 15.915 * ns, 106.103 * us, 5.305 * ms], alpha: [0.1, 0.15, 0.22, 0.0] },
};
