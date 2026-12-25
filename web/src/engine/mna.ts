// EQS-HBC channel by Modified Nodal Analysis. Mirror of bdn04wb/mna.py (same stamp order,
// same pivoting, same Smith division, deterministic dpow/dlog10), so results are bit-identical to Python.
import { HALF_PI, dcos, dlog10, dpow, dpow10, dsin, fround } from "./detmath";
import { TISSUES, admittivity, cdiv } from "./tissue";

const TWO_PI = 6.283185307179586;
export const F_MAX = 10e6;
const LEAK = 1e-15;
const SKIN = 1.5e-3;

type Layer = [string, number];
export const REGIONS: Record<string, [number, Layer[]]> = {
  forearm: [0.035, [["skin_wet", SKIN], ["fat", 4e-3], ["muscle", 0.019], ["bone", 0.0]]],
  upper_arm: [0.045, [["skin_wet", SKIN], ["fat", 6e-3], ["muscle", 0.0255], ["bone", 0.0]]],
  torso: [0.150, [["skin_wet", SKIN], ["fat", 15e-3], ["muscle", 0.1035], ["bone", 0.0]]],
  neck: [0.055, [["skin_wet", SKIN], ["fat", 5e-3], ["muscle", 0.0335], ["bone", 0.0]]],
  head: [0.090, [["skin_wet", SKIN], ["fat", 3e-3], ["bone", 6e-3], ["grey_matter", 0.0]]],
  thigh: [0.080, [["skin_wet", SKIN], ["fat", 12e-3], ["muscle", 0.0525], ["bone", 0.0]]],
  shank: [0.050, [["skin_wet", SKIN], ["fat", 6e-3], ["muscle", 0.0275], ["bone", 0.0]]],
};
export const PATHS: Record<string, [string, number][]> = {
  wrist_to_head: [["forearm", 0.26], ["upper_arm", 0.30], ["torso", 0.20], ["neck", 0.12], ["head", 0.12]],
  wrist_to_wrist: [["forearm", 0.26], ["upper_arm", 0.30], ["torso", 0.36], ["upper_arm", 0.30], ["forearm", 0.26]],
  wrist_to_ankle: [["forearm", 0.26], ["upper_arm", 0.30], ["torso", 0.50], ["thigh", 0.45], ["shank", 0.42]],
};
export const ELECTRODES: Record<string, [number, number, number, number, number, number]> = {
  wet_AgAgCl: [1e-4, 2.0e4, 5.0e-8, 0.8, 10.0, 20e-6],
  dry_metal: [1e-4, 1.0e6, 1.0e-9, 0.85, 20.0, 40e-6],
};

export function pathLength(path: string): number {
  let s = 0.0;
  for (const [, L] of PATHS[path]) s += L;
  return s;
}

function layerAreas(region: string): [string, number][] {
  const [radius, layers] = REGIONS[region];
  const out: [string, number][] = [];
  let rOut = radius;
  for (let i = 0; i < layers.length; i++) {
    const [tissue, t] = layers[i];
    const rIn = i === layers.length - 1 ? 0.0 : Math.max(rOut - t, 0.0);
    out.push([tissue, Math.PI * (rOut * rOut - rIn * rIn)]);
    rOut = rIn;
  }
  return out;
}

export function regionAdmittancePerLength(region: string, f: number): [number, number] {
  let yr = 0.0;
  let yi = 0.0;
  for (const [tissue, A] of layerAreas(region)) {
    const [gr, gi] = admittivity(TISSUES[tissue], f);
    yr += gr * A;
    yi += gi * A;
  }
  return [yr, yi];
}

export function electrodeImpedance(name: string, f: number): [number, number] {
  const [area, rCt, cDl, beta, rSeries, scT] = ELECTRODES[name];
  const w = TWO_PI * f;
  const x = w * rCt * cDl;
  const m = dpow(x, beta);
  const pr = m * dcos(beta * HALF_PI);
  const pi = m * dsin(beta * HALF_PI);
  const [zdr, zdi] = cdiv(rCt, 0.0, 1.0 + pr, pi);
  const [gr, gi] = admittivity(TISSUES["skin_dry"], f);
  const [zsr, zsi] = cdiv(scT, 0.0, gr * area, gi * area);
  return [rSeries + zdr + zsr, zdi + zsi];
}

export interface ChannelConfig {
  path: string;
  distance: number;
  electrode: string;
  n_seg: number;
  c_body_total: number;
  body_surface: number;
  c_ret_tx: number;
  c_ret_rx: number;
  c_gnd_body: number;
  r_source: number;
  r_load: number;
  c_load: number;
}

export const DEFAULT_CHANNEL: ChannelConfig = {
  path: "wrist_to_head", distance: 0.9, electrode: "wet_AgAgCl", n_seg: 48,
  c_body_total: 150e-12, body_surface: 1.8, c_ret_tx: 0.5e-12, c_ret_rx: 0.5e-12,
  c_gnd_body: 0.0, r_source: 50.0, r_load: 10e6, c_load: 5e-12,
};

export const MAITY2019: Partial<ChannelConfig> = {
  c_ret_tx: 1.5e-12, c_ret_rx: 1.5e-12, c_load: 1e-12, r_load: 10e6, c_body_total: 150e-12,
};

export function configFrom(d: Partial<ChannelConfig> = {}): ChannelConfig {
  return { ...DEFAULT_CHANNEL, ...d };
}

export function validateConfig(c: ChannelConfig): void {
  if (!(c.path in PATHS)) throw new RangeError(`unknown path ${c.path}`);
  if (!(c.electrode in ELECTRODES)) throw new RangeError(`unknown electrode ${c.electrode}`);
  if (!Number.isInteger(c.n_seg) || c.n_seg < 2 || c.n_seg > 400) throw new RangeError("n_seg must be an int in [2, 400]");
  const L = pathLength(c.path);
  if (!(c.distance > 0.0 && c.distance <= L)) throw new RangeError(`distance must be in (0, ${L}] m, got ${c.distance}`);
  for (const k of ["c_body_total", "body_surface", "c_ret_tx", "c_ret_rx", "r_source", "r_load"] as const) {
    const v = c[k];
    if (!(v > 0.0) || !Number.isFinite(v)) throw new RangeError(`${k} must be finite and > 0, got ${v}`);
  }
  for (const k of ["c_gnd_body", "c_load"] as const) {
    const v = c[k];
    if (!(v >= 0.0) || !Number.isFinite(v)) throw new RangeError(`${k} must be finite and >= 0, got ${v}`);
  }
}

export function validateFreq(f: number): void {
  if (!(f > 0.0) || !Number.isFinite(f) || f > F_MAX) throw new RangeError(`frequency must be in (0, ${F_MAX}] Hz, got ${f}`);
}

export function discretize(path: string, nSeg: number): [string[], number] {
  const L = pathLength(path);
  const dl = L / nSeg;
  const bounds: number[] = [];
  let acc = 0.0;
  for (const [, Lr] of PATHS[path]) {
    acc += Lr;
    bounds.push(acc);
  }
  const regions: string[] = [];
  for (let s = 0; s < nSeg; s++) {
    const mid = (s + 0.5) * dl;
    let idx = bounds.length - 1;
    for (let i = 0; i < bounds.length; i++) {
      if (mid < bounds[i]) { idx = i; break; }
    }
    regions.push(PATHS[path][idx][0]);
  }
  return [regions, dl];
}

function cdivK(ar: number, ai: number, br: number, bi: number): [number, number] {
  return cdiv(ar, ai, br, bi);
}

/** Solve A x = b. A is row-major n*n split into re/im. Inputs are not modified. */
export function solveComplex(ArIn: Float64Array, AiIn: Float64Array, brIn: Float64Array, biIn: Float64Array): [Float64Array, Float64Array] {
  const n = brIn.length;
  const Ar = ArIn.slice(), Ai = AiIn.slice(), br = brIn.slice(), bi = biIn.slice();
  for (let k = 0; k < n; k++) {
    let p = k;
    let best = Math.abs(Ar[k * n + k]) + Math.abs(Ai[k * n + k]);
    for (let i = k + 1; i < n; i++) {
      const v = Math.abs(Ar[i * n + k]) + Math.abs(Ai[i * n + k]);
      if (v > best) { best = v; p = i; }
    }
    if (!(best > 0.0)) throw new RangeError("singular MNA matrix");
    if (p !== k) {
      for (let j = 0; j < n; j++) {
        let t = Ar[k * n + j]; Ar[k * n + j] = Ar[p * n + j]; Ar[p * n + j] = t;
        t = Ai[k * n + j]; Ai[k * n + j] = Ai[p * n + j]; Ai[p * n + j] = t;
      }
      let t = br[k]; br[k] = br[p]; br[p] = t;
      t = bi[k]; bi[k] = bi[p]; bi[p] = t;
    }
    for (let i = k + 1; i < n; i++) {
      if (Ar[i * n + k] === 0.0 && Ai[i * n + k] === 0.0) continue;
      const [fr, fi] = cdivK(Ar[i * n + k], Ai[i * n + k], Ar[k * n + k], Ai[k * n + k]);
      for (let j = k + 1; j < n; j++) {
        const tr = fr * Ar[k * n + j] - fi * Ai[k * n + j];
        const ti = fr * Ai[k * n + j] + fi * Ar[k * n + j];
        Ar[i * n + j] = Ar[i * n + j] - tr;
        Ai[i * n + j] = Ai[i * n + j] - ti;
      }
      const tr = fr * br[k] - fi * bi[k];
      const ti = fr * bi[k] + fi * br[k];
      br[i] = br[i] - tr;
      bi[i] = bi[i] - ti;
      Ar[i * n + k] = 0.0;
      Ai[i * n + k] = 0.0;
    }
  }
  const xr = new Float64Array(n), xi = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let sr = br[i], si = bi[i];
    for (let j = i + 1; j < n; j++) {
      sr = sr - (Ar[i * n + j] * xr[j] - Ai[i * n + j] * xi[j]);
      si = si - (Ar[i * n + j] * xi[j] + Ai[i * n + j] * xr[j]);
    }
    const [a, b] = cdivK(sr, si, Ar[i * n + i], Ai[i * n + i]);
    xr[i] = a; xi[i] = b;
  }
  return [xr, xi];
}

class System {
  nNodes: number; N: number; Ar: Float64Array; Ai: Float64Array;
  constructor(nNodes: number) {
    this.nNodes = nNodes;
    this.N = nNodes + 1;
    this.Ar = new Float64Array(this.N * this.N);
    this.Ai = new Float64Array(this.N * this.N);
  }
  stamp(a: number | null, b: number | null, yr: number, yi: number): void {
    const N = this.N, Ar = this.Ar, Ai = this.Ai;
    if (a !== null) { Ar[a * N + a] += yr; Ai[a * N + a] += yi; }
    if (b !== null) { Ar[b * N + b] += yr; Ai[b * N + b] += yi; }
    if (a !== null && b !== null) {
      Ar[a * N + b] -= yr; Ai[a * N + b] -= yi;
      Ar[b * N + a] -= yr; Ai[b * N + a] -= yi;
    }
  }
  source(pos: number | null, neg: number | null, volts = 1.0): [Float64Array, Float64Array] {
    const k = this.nNodes, N = this.N;
    const br = new Float64Array(N), bi = new Float64Array(N);
    if (pos !== null) { this.Ar[pos * N + k] += 1.0; this.Ar[k * N + pos] += 1.0; }
    if (neg !== null) { this.Ar[neg * N + k] -= 1.0; this.Ar[k * N + neg] -= 1.0; }
    br[k] = volts;
    return [br, bi];
  }
  solve(br: Float64Array, bi: Float64Array) { return solveComplex(this.Ar, this.Ai, br, bi); }
}

export type Branch = [number | null, number | null, "R" | "C", number];

export function solveNetlist(nNodes: number, branches: Branch[], src: [number | null, number | null, number], f: number): [Float64Array, Float64Array] {
  validateFreq(f);
  const w = TWO_PI * f;
  const sys = new System(nNodes);
  for (const [a, b, kind, val] of branches) {
    if (kind === "R") sys.stamp(a, b, 1.0 / val, 0.0);
    else if (kind === "C") sys.stamp(a, b, 0.0, w * val);
    else throw new RangeError(String(kind));
  }
  const [br, bi] = sys.source(src[0], src[1], src[2]);
  const [xr, xi] = sys.solve(br, bi);
  return [xr.slice(0, nNodes), xi.slice(0, nNodes)];
}

export interface ChannelPoint {
  f: number; h_re: number; h_im: number; mag: number; mag_db: number; rx_node: number; body_spread_pct: number; n_unknowns: number;
}

export function eqsChannelPoint(f: number, cfg: ChannelConfig): ChannelPoint {
  validateFreq(f);
  validateConfig(cfg);
  const w = TWO_PI * f;
  const [regions, dl] = discretize(cfg.path, cfg.n_seg);
  const nb = cfg.n_seg + 1;
  const TX_OUT = 0, TX_GND = 1, TX_PAD = 2, RX_PAD = 3, RX_GND = 4, B0 = 5;
  const nNodes = B0 + nb;
  const sys = new System(nNodes);
  const kRx = Math.min(Math.max(fround(cfg.distance / dl), 1), cfg.n_seg);

  const yp: Record<string, [number, number]> = {};
  for (const r of regions) if (!(r in yp)) yp[r] = regionAdmittancePerLength(r, f);
  for (let i = 0; i < regions.length; i++) {
    const r = regions[i];
    sys.stamp(B0 + i, B0 + i + 1, yp[r][0] / dl, yp[r][1] / dl);
  }
  const nodeSurf = new Array<number>(nb).fill(0.0);
  for (let i = 0; i < regions.length; i++) {
    const s = TWO_PI * REGIONS[regions[i]][0] * dl;
    nodeSurf[i] += s / 2.0;
    nodeSurf[i + 1] += s / 2.0;
  }
  const cNode = nodeSurf.map((s) => cfg.c_body_total * s / cfg.body_surface);
  let tot = 0.0;
  for (const c of cNode) tot += c;
  const resid = cfg.c_body_total - tot;
  if (resid > 0.0) {
    const torso = regions.indexOf("torso");
    cNode[torso >= 0 ? torso : Math.floor(nb / 2)] += resid;
  }
  for (let i = 0; i < nb; i++) sys.stamp(B0 + i, null, 0.0, w * cNode[i]);

  const [zr, zi] = electrodeImpedance(cfg.electrode, f);
  const [yer, yei] = cdiv(1.0, 0.0, zr, zi);
  sys.stamp(TX_OUT, TX_PAD, 1.0 / cfg.r_source, 0.0);
  sys.stamp(TX_PAD, B0, yer, yei);
  sys.stamp(TX_GND, null, 0.0, w * cfg.c_ret_tx);
  sys.stamp(B0 + kRx, RX_PAD, yer, yei);
  sys.stamp(RX_PAD, RX_GND, 1.0 / cfg.r_load, w * cfg.c_load);
  sys.stamp(RX_GND, null, 0.0, w * cfg.c_ret_rx);
  if (cfg.c_gnd_body > 0.0) {
    sys.stamp(TX_GND, B0, 0.0, w * cfg.c_gnd_body);
    sys.stamp(RX_GND, B0 + kRx, 0.0, w * cfg.c_gnd_body);
  }
  for (let n = 0; n < nNodes; n++) sys.Ar[n * sys.N + n] += LEAK;

  const [br, bi] = sys.source(TX_OUT, TX_GND, 1.0);
  const [xr, xi] = sys.solve(br, bi);
  const hr = xr[RX_PAD] - xr[RX_GND];
  const hi = xi[RX_PAD] - xi[RX_GND];
  let vmax = -Infinity, vmin = Infinity, vsum = 0.0;
  for (let i = 0; i < nb; i++) {
    const vr = xr[B0 + i] - xr[TX_GND];
    const vi = xi[B0 + i] - xi[TX_GND];
    const v = Math.sqrt(vr * vr + vi * vi);
    if (v > vmax) vmax = v;
    if (v < vmin) vmin = v;
    vsum += v;
  }
  const vmean = vsum / nb;
  const mag = Math.sqrt(hr * hr + hi * hi);
  return {
    f, h_re: hr, h_im: hi, mag, mag_db: mag > 0 ? 20.0 * dlog10(mag) : -400.0,
    rx_node: kRx, body_spread_pct: vmean > 0 ? (100.0 * (vmax - vmin)) / vmean : 0.0, n_unknowns: sys.N,
  };
}

export function closedFormDb(c: ChannelConfig): number {
  const g = (c.c_ret_tx / (c.c_body_total + c.c_ret_tx)) * c.c_ret_rx / (c.c_ret_rx + c.c_load);
  return 20.0 * dlog10(g);
}

export function logFreqs(fLo: number, fHi: number, n: number): number[] {
  const a = dlog10(fLo), b = dlog10(fHi);
  const out: number[] = [];
  for (let i = 0; i < n; i++) out.push(i === 0 ? fLo : i === n - 1 ? fHi : dpow10(a + ((b - a) * i) / (n - 1)));
  return out;
}
