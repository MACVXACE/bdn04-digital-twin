// Scenario runner. Mirror of bdn04wb/link.py (same operation order; see that file for the model).
import { dcdRls, nlms, rls } from "./adaptive";
import { dlog10, fround } from "./detmath";
import { applyBiquads, biquadCoeffs, rcHighpass } from "./filters";
import { chainMetrics, decisionStats, type ChainMetrics } from "./metrics";
import { configFrom, eqsChannelPoint, type ChannelConfig, type ChannelPoint } from "./mna";
import { bitsFill, gaussFill, streamSeed } from "./prng";
import { bpsk, carrierTable, emgLo, fir, mainsLo, motionLo, tone, upsampleLinear } from "./signals";

export const CHAINS = ["mf", "bpf", "nlms", "rls", "dcd"] as const;
export type ChainId = (typeof CHAINS)[number];
export const CHAIN_LABELS: Record<ChainId, string> = {
  mf: "Matched filter only", bpf: "Band-pass + MF", nlms: "NLMS ANC", rls: "RLS ANC (guarded)", dcd: "DCD-RLS ANC (ridge)",
};

export interface Preset {
  id: string; label: string; description: string;
  channel: Partial<ChannelConfig>;
  interference: {
    emg?: { rms: number; bursts: number[][]; floor: number } | null;
    mains?: { hz: number; amp: number; harmonics: number[]; phases: number[]; burst: number[] | null } | null;
    motion?: { steps: number[]; step_amp: number; smooth: number; gain_bumps: number[][]; gain_depth: number } | null;
    inband?: { hz: number; amp: number } | null;
  };
  reference: { sees: Record<string, number>; noise_rms: number; data_leak: number };
  noise_rms: number; adc_fs: number; afe_hp_hz: number;
  anc?: Partial<AncParams>;
}
export interface AncParams {
  n_taps: number; nlms_mu: number; nlms_eps: number; rls_lam: number; rls_delta: number; rls_trace_cap: number;
  dcd_lam: number; dcd_delta: number; dcd_H: number; dcd_Mb: number; dcd_Nu: number;
}
export interface PresetFile {
  version: number;
  common: { fs: number; carrier_period: number; bit_rate: number; duration_s: number; fs_lo: number; v_tx: number;
    adc_bits: number; bpf_q: number; coupling_fir: number[]; anc: AncParams };
  presets: Preset[];
}

export interface SimResult {
  preset: string; seed: number; gain: number; gain_db: number; channel: ChannelPoint | null;
  fs: number; fc: number; bit_rate: number; spb: number; n_samples: number; n_bits_eval: number;
  sir_in_db: number; clipped_primary: number; clipped_reference: number; bpf_delay: number;
  chains: Record<ChainId, ChainMetrics>;
  traces: {
    primary: Float64Array; reference: Float64Array; clean: Float64Array;
    out: Record<ChainId, Float64Array>; curves: Record<ChainId, Float64Array>; stats: Record<ChainId, Float64Array>;
    ideal: Float64Array; bits: Int32Array;
  };
  timing_ms: Record<string, number>;
}

export function adc(x: Float64Array, fullScale: number, nBits: number): [Float64Array, number] {
  const n = x.length;
  let q = 2.0;
  for (let b = 0; b < nBits; b++) q = q * 0.5;
  const hi = 1.0 - q;
  const out = new Float64Array(n);
  let clipped = 0;
  for (let i = 0; i < n; i++) {
    let v = x[i] / fullScale;
    if (v > hi) { v = hi; clipped++; }
    else if (v < -1.0) { v = -1.0; clipped++; }
    out[i] = Math.floor(v / q + 0.5) * q;
  }
  return [out, clipped];
}

function powerDb(num: Float64Array, den: Float64Array): number {
  let a = 0.0, b = 0.0;
  for (let i = 0; i < num.length; i++) { a += num[i] * num[i]; b += den[i] * den[i]; }
  if (a <= 0) return -300.0;
  if (b <= 0) return 300.0;
  return 10.0 * dlog10(a / b);
}

const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());

export function getPreset(file: PresetFile, id: string): Preset {
  const p = file.presets.find((x) => x.id === id);
  if (!p) throw new RangeError(`unknown preset ${id}`);
  return p;
}

export interface SimOptions { gain?: number; overrides?: Partial<Preset>; durationS?: number }

export function simulate(file: PresetFile, pid: string, seed = 0, opts: SimOptions = {}): SimResult {
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) throw new RangeError("seed must be an int in [0, 2^32)");
  const c = file.common;
  const p: Preset = { ...getPreset(file, pid), ...(opts.overrides ?? {}) };
  const fs = c.fs;
  const period = c.carrier_period;
  const fc = fs / period;
  const rb = c.bit_rate;
  const spb = Math.floor(fs / rb);
  const dur = opts.durationS === undefined ? c.duration_s : opts.durationS;
  if (!(dur > 0.0 && dur <= 1.0)) throw new RangeError("duration_s must be in (0, 1] s");
  const K = fround(dur * rb);
  if (K < 2) throw new RangeError("duration too short: need at least 2 bits");
  const n = K * spb;
  const fsLo = c.fs_lo;
  const D = Math.floor(fs / fsLo);
  const nLo = Math.floor(n / D) + 2;
  const anc: AncParams = { ...c.anc, ...(p.anc ?? {}) };
  const timing: Record<string, number> = {};

  let t0 = now();
  let ch: ChannelPoint | null = null;
  let gain = opts.gain;
  if (gain === undefined) {
    ch = eqsChannelPoint(fc, configFrom(p.channel ?? {}));
    gain = ch.mag;
  }
  if (!(gain > 0.0) || !Number.isFinite(gain)) throw new RangeError("channel gain must be finite and > 0");
  timing.channel = now() - t0;

  t0 = now();
  const bits = bitsFill(streamSeed(seed, 1), K);
  const s = bpsk(bits, spb, period, c.v_tx);
  const itf = p.interference ?? {};
  const zeros: Float64Array = new Float64Array(n);
  let emg: Float64Array = zeros, mains: Float64Array = zeros, base: Float64Array = zeros, gmod: Float64Array = zeros, inband: Float64Array = zeros;
  if (itf.emg) emg = upsampleLinear(emgLo(streamSeed(seed, 2), nLo, fsLo, itf.emg.bursts, itf.emg.floor, itf.emg.rms), D, n);
  if (itf.mains) {
    const m = itf.mains;
    mains = upsampleLinear(mainsLo(nLo, fsLo, m.hz, m.amp, m.harmonics, m.phases, m.burst ?? null), D, n);
  }
  if (itf.motion) {
    const mo = itf.motion;
    const [bLo, gLo] = motionLo(streamSeed(seed, 3), nLo, fsLo, mo.steps, mo.step_amp, mo.smooth, mo.gain_bumps, mo.gain_depth);
    base = upsampleLinear(bLo, D, n);
    gmod = upsampleLinear(gLo, D, n);
  }
  if (itf.inband) inband = tone(n, itf.inband.hz, fs, itf.inband.amp);

  const dataRx = new Float64Array(n);
  const interf = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    dataRx[i] = gain * (1.0 + gmod[i]) * s[i];
    interf[i] = emg[i] + mains[i] + base[i] + inband[i];
  }
  const coupled = fir(c.coupling_fir, interf);
  const gp = gaussFill(streamSeed(seed, 4), n);
  const gr = gaussFill(streamSeed(seed, 5), n);
  const prim = new Float64Array(n);
  const refs = new Float64Array(n);
  const sees = p.reference.sees;
  const se = sees.emg ?? 0.0, sm = sees.mains ?? 0.0, so = sees.motion ?? 0.0, si = sees.inband ?? 0.0;
  const nr = p.reference.noise_rms, leak = p.reference.data_leak, np_ = p.noise_rms;
  const diff = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    prim[i] = dataRx[i] + coupled[i] + np_ * gp[i];
    let r = se * emg[i] + sm * mains[i] + so * base[i] + si * inband[i];
    r = r + nr * gr[i] + leak * dataRx[i];
    refs[i] = r;
    diff[i] = prim[i] - dataRx[i];
  }
  const sirIn = powerDb(dataRx, diff);
  let primA: Float64Array = prim, refA: Float64Array = refs;
  if (p.afe_hp_hz > 0.0) {
    primA = rcHighpass(prim, p.afe_hp_hz, fs);
    refA = rcHighpass(refs, p.afe_hp_hz, fs);
  }
  const [pq, clipP] = adc(primA, p.adc_fs, c.adc_bits);
  const [rq, clipR] = adc(refA, p.adc_fs, c.adc_bits);
  timing.signals = now() - t0;

  const car = carrierTable(period);
  const Keval = K - 1;
  const clean = new Float64Array(n);
  for (let i = 0; i < n; i++) clean[i] = dataRx[i] / p.adc_fs;
  const ideal = decisionStats(clean, car, spb, Keval, 0);
  const bitsEval = bits.slice(0, Keval);

  const q = c.bpf_q;
  const bp = biquadCoeffs("bandpass", fc, fs, q);
  const bpfDelay = fround(((4.0 * q) / (6.283185307179586 * fc)) * fs);
  const N = anc.n_taps;

  const outs = {} as Record<ChainId, [Float64Array, number]>;
  const tele: Partial<Record<ChainId, Record<string, unknown>>> = {};
  outs.mf = [pq, 0];
  t0 = now(); outs.bpf = [applyBiquads(pq, [bp, bp]), bpfDelay]; timing.bpf = now() - t0;
  t0 = now();
  const r1 = nlms(rq, pq, N, anc.nlms_mu, anc.nlms_eps);
  timing.nlms = now() - t0;
  outs.nlms = [r1.e, 0]; tele.nlms = { w: Array.from(r1.w) };
  t0 = now();
  const r2 = rls(rq, pq, N, anc.rls_lam, anc.rls_delta, anc.rls_trace_cap);
  timing.rls = now() - t0;
  outs.rls = [r2.e, 0]; tele.rls = { w: Array.from(r2.w), resets: r2.resets };
  t0 = now();
  const r3 = dcdRls(rq, pq, N, anc.dcd_lam, anc.dcd_delta, anc.dcd_H, anc.dcd_Mb, anc.dcd_Nu);
  timing.dcd = now() - t0;
  outs.dcd = [r3.e, 0]; tele.dcd = { w: Array.from(r3.w), updates_per_sample: r3.updates_per_sample, min_diag_R: r3.min_diag_R };

  const chains = {} as Record<ChainId, ChainMetrics>;
  const curves = {} as Record<ChainId, Float64Array>;
  const statsd = {} as Record<ChainId, Float64Array>;
  for (const name of CHAINS) {
    const [y, dly] = outs[name];
    const st = decisionStats(y, car, spb, Keval, dly);
    const [m, avg] = chainMetrics(st, ideal, bitsEval, rb);
    m.decision_delay_us = ((dly + spb) / fs) * 1e6;
    Object.assign(m, tele[name] ?? {});
    chains[name] = m;
    curves[name] = avg;
    statsd[name] = st;
  }
  const out = {} as Record<ChainId, Float64Array>;
  for (const k of CHAINS) out[k] = outs[k][0];
  return {
    preset: pid, seed, gain, gain_db: 20.0 * dlog10(gain), channel: ch,
    fs, fc, bit_rate: rb, spb, n_samples: n, n_bits_eval: Keval, sir_in_db: sirIn,
    clipped_primary: clipP, clipped_reference: clipR, bpf_delay: bpfDelay, chains,
    traces: { primary: pq, reference: rq, clean, out, curves, stats: statsd, ideal, bits: bitsEval },
    timing_ms: timing,
  };
}
