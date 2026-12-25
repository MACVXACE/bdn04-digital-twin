// UI wiring. Every number in the COMMITTED panel and the takeaway comes from results/benchmarks.json;
// the LIVE panel, KPIs and charts show what this tab just computed. No network, no external assets.
import "./styles.css";
import presetsJson from "../../spec/presets.json";
import benchJson from "../../results/benchmarks.json";
import {
  CHAINS, CHAIN_LABELS, closedFormDb, configFrom, eqsChannelPoint, logFreqs, pathLength, simulate,
  type ChainId, type Preset, type PresetFile, type SimResult,
} from "./engine";
import { bitsCSV, download, toJSON, waveCSV, type RunSettings } from "./ui/exporters";
import { Chart, type Series } from "./ui/chart";
import { renderLegend } from "./ui/legend";
import { fmtFixed, fmtFreq, fmtInt, fmtSci, fmtTime } from "./ui/format";

export const ENGINE_VERSION = "0.1.0";
const PRESETS = presetsJson as unknown as PresetFile;
type BenchRow = { label: string; errors: number; bits: number; ber: number; ber_upper95: number | null; snr_db_median: number; snr_db_min: number; snr_db_max: number; settle_ms_median: number };
const BENCH = benchJson as unknown as {
  meta: { generated_utc: string; cpu: string; presets_sha256: string; bits_per_run: number };
  presets: Record<string, { label: string; seeds: number[]; chains: Record<ChainId, BenchRow> }>;
  leak_sweep: Record<string, { data_leak: number; snr_db_median: Record<ChainId, number> }[]>;
};
const LEAKS = [null, 0, 4e-6, 1e-4, 1e-3, 1e-2] as const;
/** Semantic trace colours; DCD-RLS is the emphasised series. */
export const STYLE: Record<ChainId, { color: string; dash: number[] }> = {
  mf: { color: "#94A3B8", dash: [] },
  bpf: { color: "#38BDF8", dash: [] },
  nlms: { color: "#F59E0B", dash: [] },
  rls: { color: "#A78BFA", dash: [] },
  dcd: { color: "#10B981", dash: [] },
};
const SHORT: Record<ChainId, string> = { mf: "MF", bpf: "BPF", nlms: "NLMS", rls: "RLS", dcd: "DCD-RLS" };
const RAW_COLOR = "#64748B";
const CLEAN_COLOR = "#E2E8F0";
/** BPSK decision SNR thresholds (Gaussian estimate BER = Q(sqrt(SNR))): 13.5 dB gives about 1e-6, 9.8 dB about 1e-3. */
export const SNR_PASS_DB = 13.5;
export const SNR_WARN_DB = 9.8;
const SPANS_US = [20, 100, 1000] as const;
const TAGS: Record<string, string> = { emg: "EMG", motion: "Motion", mains: "Mains", inband: "In-band tone" };

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const fmt = fmtFixed;
const el = <K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};

interface State { preset: string; result: SimResult | null; settings: RunSettings | null; overrides: Partial<Preset>; spanUs: number }
export const state: State = { preset: PRESETS.presets[0].id, result: null, settings: null, overrides: {}, spanUs: 20 };
const charts: { bode?: Chart; wave?: Chart; conv?: Chart } = {};

export function buildOverrides(p: Preset, leak: number | null, mains: string, afe: number): Partial<Preset> {
  const o: Partial<Preset> = {};
  if (leak !== null) o.reference = { ...p.reference, data_leak: leak };
  if (mains !== "preset" && p.interference.mains) o.interference = { ...p.interference, mains: { ...p.interference.mains, hz: Number(mains) } };
  if (afe > 0) o.afe_hp_hz = afe;
  return o;
}

function setStatus(s: string, kind: "idle" | "running" | "done" | "error") {
  const e = $("status");
  e.textContent = s;
  e.dataset.state = kind;
}

/** Winner = fewest bit errors, then highest decision SNR. */
export function winner(r: SimResult): ChainId {
  let best: ChainId = CHAINS[0];
  for (const c of CHAINS) {
    const a = r.chains[c], b = r.chains[best];
    if (a.errors < b.errors || (a.errors === b.errors && a.snr_db > b.snr_db)) best = c;
  }
  return best;
}

function fc(): number { return PRESETS.common.fs / PRESETS.common.carrier_period; }

function renderBode(p: Preset) {
  const cfg = configFrom(p.channel ?? {});
  const fs = logFreqs(1e3, 1e7, 61);
  const mag = fs.map((f) => eqsChannelPoint(f, cfg).mag_db);
  const at = eqsChannelPoint(fc(), cfg);
  const lo = Math.floor(Math.min(...mag) / 10) * 10 - 10, hi = Math.ceil(Math.max(...mag) / 10) * 10 + 10;
  charts.bode?.set({
    xmin: 1e3, xmax: 1e7, ymin: lo, ymax: hi, logx: true, xlabel: "Frequency", ylabel: "|H| (dB)",
    markers: [{ x: fc(), label: `${fmtFreq(fc())} carrier`, color: "#10B981" }],
  }, [{ id: "h", label: "|H(f)|", color: "#E2E8F0", y: mag, xs: fs, width: 1.75, fmt: (v) => `${fmt(v, 2)} dB` }]);
  const ro = $("ro-bode");
  ro.textContent = "";
  ro.append(`|H(${fmtFreq(fc())})| `, el("b", undefined, `${fmt(at.mag_db, 2)} dB`), " · high-Z closed form ",
    el("b", undefined, `${fmt(closedFormDb(cfg), 2)} dB`), ` · ${at.n_unknowns} MNA unknowns`);
}

function spanSamples(r: SimResult): number { return Math.round((state.spanUs * 1e-6) * r.fs); }

function renderWave(r: SimResult) {
  const chain = ($("chain") as HTMLSelectElement).value as ChainId;
  const win = $("win") as HTMLInputElement;
  const totalUs = (r.n_samples / r.fs) * 1e6;
  win.max = String(Math.max(0, totalUs - state.spanUs));
  win.step = String(state.spanUs >= 1000 ? 100 : 10);
  const w0 = Math.min(Number(win.value), Number(win.max));
  $("win-ro").textContent = fmtTime(w0 * 1e-6, 4).replace(/^0 µs$/, "0 µs");
  const dx = 1e6 / r.fs;
  const i0 = Math.floor(w0 * 1e-6 * r.fs), i1 = Math.min(r.n_samples, i0 + spanSamples(r));
  const fs3 = (v: number) => v.toPrecision(3);
  const series: Series[] = [
    { id: "raw", label: "RX primary (raw)", color: RAW_COLOR, y: r.traces.primary, dx, width: 1, fmt: fs3 },
    { id: "out", label: `${CHAIN_LABELS[chain]} output`, color: STYLE[chain].color, y: r.traces.out[chain], dx, width: 1.6, fmt: fs3 },
    { id: "clean", label: "Clean data", color: CLEAN_COLOR, y: r.traces.clean, dx, width: 1.1, dash: [4, 3], fmt: fs3 },
  ];
  let m = 1e-6;
  for (const s of series) {
    if (charts.wave?.hidden.has(s.id)) continue;
    for (let i = i0; i < i1; i++) m = Math.max(m, Math.abs(s.y[i]));
  }
  m *= 1.12;
  charts.wave?.set({
    xmin: w0, xmax: w0 + state.spanUs, ymin: -m, ymax: m, xlabel: "Time (µs)", ylabel: "ADC full-scale units",
    fmtx: (v) => `${Number(v.toPrecision(6))}`, emphasise: "out",
  }, series);
  if (charts.wave) renderLegend($("legend-wave"), charts.wave, series.map((s) => ({ id: s.id, label: s.label, color: s.color })));
}

function renderConv(r: SimResult) {
  const dx = 1e3 / r.bit_rate;
  const series: Series[] = CHAINS.map((c) => {
    const a = r.traces.curves[c];
    const db = new Float64Array(a.length);
    for (let i = 0; i < a.length; i++) db[i] = a[i] > 0 ? 10 * Math.log10(a[i]) : NaN;
    return { id: c, label: SHORT[c], color: STYLE[c].color, y: db, dx, width: c === "dcd" ? 1.9 : 1.3, fmt: (v: number) => `${fmt(v, 1)} dB` };
  });
  let lo = Infinity, hi = -Infinity;
  for (const s of series) for (let i = 0; i < s.y.length; i++) { const v = s.y[i]; if (Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }
  if (!Number.isFinite(lo)) { lo = -60; hi = 0; }
  lo = Math.floor(lo / 10) * 10; hi = Math.ceil(hi / 10) * 10 + 5;
  const T = r.n_bits_eval * dx;
  charts.conv?.set({ xmin: 0, xmax: T, ymin: lo, ymax: hi, xlabel: "Time (ms)", ylabel: "Error re ideal MF (dB)", emphasise: "dcd" }, series);
  if (charts.conv) renderLegend($("legend"), charts.conv, CHAINS.map((c) => ({ id: c, label: CHAIN_LABELS[c], color: STYLE[c].color })));
}

type Kpi = { label: string; value: string; unit?: string; sub: string; state: "pass" | "warn" | "fail" | "info"; badge: string };

export function kpis(r: SimResult, p: Preset): Kpi[] {
  const cfg = configFrom(p.channel ?? {});
  const cf = closedFormDb(cfg);
  const dGain = r.gain_db - cf;
  const w = winner(r);
  const best = r.chains[w];
  const bestSnr = Math.max(...CHAINS.map((c) => r.chains[c].snr_db));
  const snrChain = CHAINS.find((c) => r.chains[c].snr_db === bestSnr)!;
  const comp = r.timing_ms[w];
  const signalMs = (r.n_samples / r.fs) * 1e3;
  const berState = best.errors === 0 ? "pass" : best.ber < 1e-3 ? "warn" : "fail";
  const snrState = bestSnr >= SNR_PASS_DB ? "pass" : bestSnr >= SNR_WARN_DB ? "warn" : "fail";
  return [
    {
      label: `Channel gain @ ${fmtFreq(fc())}`, value: fmt(r.gain_db, 2), unit: "dB",
      sub: `MNA vs closed form ${fmt(cf, 2)} dB (Δ ${fmt(dGain, 2)})`,
      state: Math.abs(dGain) <= 0.5 ? "pass" : "warn", badge: Math.abs(dGain) <= 0.5 ? "Cross-check" : "Δ > 0.5 dB",
    },
    {
      label: "Best bit errors", value: fmtInt(best.errors), unit: `/ ${fmtInt(best.bits)}`,
      sub: `${CHAIN_LABELS[w]} · BER ${best.errors === 0 ? `< ${fmtSci(best.ber_upper95 ?? NaN)} (95 %)` : fmtSci(best.ber)}`,
      state: berState, badge: berState === "pass" ? "Error-free" : berState === "warn" ? "BER < 1e-3" : "BER ≥ 1e-3",
    },
    {
      label: "Decision SNR", value: fmt(bestSnr, 1), unit: "dB",
      sub: `${CHAIN_LABELS[snrChain]} · pass ≥ ${SNR_PASS_DB} dB (BER ≈ 1e-6 Gaussian)`,
      state: snrState, badge: snrState === "pass" ? "Pass" : snrState === "warn" ? "Marginal" : "Fail",
    },
    {
      label: "Best compute time", value: comp === undefined ? "n/a" : fmt(comp, 1), unit: "ms",
      sub: `${CHAIN_LABELS[w]} in this tab, for ${fmt(signalMs, 0)} ms of signal`,
      state: comp === undefined ? "info" : comp < signalMs ? "pass" : "warn", badge: comp === undefined ? "Not timed" : comp < signalMs ? "Faster than real time" : "Slower than real time",
    },
  ];
}

function renderKpis(r: SimResult, p: Preset) {
  const box = $("kpis");
  box.textContent = "";
  for (const k of kpis(r, p)) {
    const card = el("article", "kpi");
    card.dataset.state = k.state;
    const lab = el("div", "kpi-label");
    lab.append(el("span", undefined, k.label), el("span", `badge ${k.state}`, k.badge));
    const val = el("div", "kpi-value", k.value);
    if (k.unit) val.appendChild(el("small", undefined, k.unit));
    card.append(lab, val, el("div", "kpi-sub", k.sub));
    box.appendChild(card);
  }
}

function chainCell(c: ChainId, win: boolean): HTMLElement {
  const td = el("td");
  const wrap = el("span", "chain-cell");
  const dot = el("i", "dot");
  dot.style.background = STYLE[c].color;
  wrap.append(dot, el("span", undefined, CHAIN_LABELS[c]));
  if (win) wrap.appendChild(el("span", "badge pass", "Best"));
  td.appendChild(wrap);
  return td;
}

export function renderLive(r: SimResult) {
  const tb = $("live").querySelector("tbody")!;
  tb.textContent = "";
  const w = winner(r);
  const top = Math.max(1, ...CHAINS.map((c) => r.chains[c].snr_db).filter(Number.isFinite));
  for (const c of CHAINS) {
    const m = r.chains[c];
    const tr = el("tr");
    if (c === w) tr.className = "win";
    tr.appendChild(chainCell(c, c === w));
    const comp = r.timing_ms[c];
    const cells = [`${fmtInt(m.errors)} / ${fmtInt(m.bits)}`, m.errors === 0 ? `< ${fmtSci(m.ber_upper95 ?? NaN)}` : fmtSci(m.ber)];
    for (const v of cells) tr.appendChild(el("td", undefined, v));
    const snr = el("td", "snr-col");
    const bar = el("div", "bar");
    const track = el("div", "track");
    const fill = el("div", "fill");
    fill.style.width = `${Math.max(0, Math.min(100, (m.snr_db / top) * 100)).toFixed(1)}%`;
    fill.style.background = STYLE[c].color;
    track.appendChild(fill);
    bar.append(track, el("span", undefined, `${fmt(m.snr_db)} dB`));
    snr.appendChild(bar);
    tr.appendChild(snr);
    for (const v of [`${fmt(m.settle_ms)} ms`, `${fmt(m.decision_delay_us ?? NaN, 2)} µs`, comp === undefined ? "n/a" : `${fmt(comp, 1)} ms`]) tr.appendChild(el("td", undefined, v));
    tb.appendChild(tr);
  }
  $("ro-live").textContent = `Seed ${r.seed} · ${fmtInt(r.n_bits_eval)} evaluated bits · signal synthesis ${fmt(r.timing_ms.signals ?? NaN, 0)} ms in this tab. Best = fewest bit errors, then highest decision SNR.`;
}

function renderTakeaway(r: SimResult, p: Preset) {
  const box = $("takeaway");
  box.textContent = "";
  const lo = BENCH.presets.low_snr?.chains;
  if (lo) {
    const p1 = el("p");
    p1.append("Committed benchmark, Low-SNR stress preset (", el("span", "stat", fmtInt(lo.mf.bits)), " bits over ",
      el("span", "stat", String(BENCH.presets.low_snr.seeds.length)), " seeds): the matched filter alone makes ",
      el("strong", undefined, fmtInt(lo.mf.errors)), " bit errors; RLS makes ", el("strong", undefined, fmtInt(lo.rls.errors)),
      " and DCD-RLS ", el("strong", undefined, fmtInt(lo.dcd.errors)), ". A fixed band-pass makes ", el("span", "stat", fmtInt(lo.bpf.errors)),
      " because the interferer sits inside its passband.");
    box.appendChild(p1);
  }
  const ls = BENCH.leak_sweep.clean?.find((x) => x.data_leak === 0.01);
  if (ls) {
    const p2 = el("p");
    p2.append("The cancellers depend on a clean reference: with 1 % of the data leaking into it, DCD-RLS falls to ",
      el("span", "stat", `${fmt(ls.snr_db_median.dcd)} dB`), " on the clean preset, against ", el("span", "stat", `${fmt(ls.snr_db_median.mf)} dB`), " for the plain matched filter.");
    box.appendChild(p2);
  }
  const dl = $("diag");
  dl.textContent = "";
  const cfg = configFrom(p.channel ?? {});
  const ch = r.channel;
  const leak = (state.overrides.reference?.data_leak ?? p.reference.data_leak);
  const mainsHz = state.overrides.interference?.mains?.hz ?? p.interference.mains?.hz;
  const rows: [string, string][] = [
    ["Path", `${cfg.path} · ${cfg.distance} m`],
    ["Path length (model)", `${fmt(pathLength(cfg.path), 3)} m`],
    ["Channel gain", `${fmt(r.gain_db, 2)} dB`],
    ["Body potential spread", ch ? `${fmt(ch.body_spread_pct, 3)} %` : "n/a"],
    ["Input SIR (primary)", `${fmt(r.sir_in_db)} dB`],
    ["ADC clipped samples", fmtInt(r.clipped_primary)],
    ["Reference data leak", fmtSci(leak, 0)],
    ["Mains", mainsHz === undefined ? "none" : `${mainsHz} Hz`],
    ["AFE high-pass", state.overrides.afe_hp_hz ? fmtFreq(state.overrides.afe_hp_hz) : "off"],
  ];
  for (const [k, v] of rows) dl.append(el("dt", undefined, k), el("dd", undefined, v));
}

export function renderBench(pid: string) {
  const tb = $("bench").querySelector("tbody")!;
  tb.textContent = "";
  const pb = BENCH.presets[pid];
  if (!pb) { $("ro-bench").textContent = "No committed benchmark for this preset."; return; }
  for (const c of CHAINS) {
    const b = pb.chains[c];
    const tr = el("tr");
    const ber = b.errors === 0 ? `0 / ${b.bits} (< ${b.ber_upper95!.toExponential(1)})` : `${b.errors} / ${b.bits} (${b.ber.toExponential(1)})`;
    for (const v of [b.label, ber, fmt(b.snr_db_median), `${fmt(b.snr_db_min)} to ${fmt(b.snr_db_max)}`, `${fmt(b.settle_ms_median)} ms`]) tr.appendChild(el("td", undefined, v));
    tb.appendChild(tr);
  }
  const stale = BENCH.meta.presets_sha256 !== PRESETS_SHA ? " WARNING: spec/presets.json changed since this file was generated." : "";
  $("ro-bench").textContent = `Generated ${BENCH.meta.generated_utc} on ${BENCH.meta.cpu}; seeds ${pb.seeds[0]} to ${pb.seeds[pb.seeds.length - 1]}, ${fmtInt(BENCH.meta.bits_per_run)} bits each. SNR in dB. Preset defaults only: the leak, mains and AFE controls change the live run, not this table.${stale}`;
}

export let PRESETS_SHA = "";

export function run(): SimResult {
  const p = PRESETS.presets.find((x) => x.id === state.preset)!;
  const seed = Math.max(0, Math.min(4294967295, Math.floor(Number(($("seed") as HTMLInputElement).value) || 0)));
  const leakIdx = Number(($("leak") as HTMLSelectElement).value);
  const leak = LEAKS[leakIdx] ?? null;
  const mains = ($("mains") as HTMLSelectElement).value;
  const afe = Number(($("afe") as HTMLSelectElement).value);
  const overrides = buildOverrides(p, leak, mains, afe);
  const r = simulate(PRESETS, state.preset, seed, { overrides });
  state.result = r;
  state.overrides = overrides;
  state.settings = { preset: state.preset, seed, leak, mains, afe_hp_hz: afe };
  return r;
}

function renderAll() {
  const p = PRESETS.presets.find((x) => x.id === state.preset)!;
  $("desc").textContent = p.description;
  for (const b of $("presets").querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.id === state.preset));
  renderBode(p);
  renderBench(state.preset);
  if (state.result) {
    renderKpis(state.result, p);
    renderLive(state.result);
    renderTakeaway(state.result, p);
    renderWave(state.result);
    renderConv(state.result);
  }
}

function setSpan(us: number) {
  state.spanUs = us;
  for (const b of $("zoom").querySelectorAll<HTMLButtonElement>("button")) b.setAttribute("aria-pressed", String(Number(b.dataset.span) === us));
  if (state.result) renderWave(state.result);
}

export function runAndRender(): Promise<void> {
  setStatus("Running…", "running");
  for (const id of ["run", "exp-json", "exp-bits", "exp-wave"]) ($(id) as HTMLButtonElement).disabled = true;
  return new Promise((resolve) => {
    setTimeout(() => {
      try {
        const t0 = performance.now();
        run();
        renderAll();
        setStatus(`DONE · ${(performance.now() - t0).toFixed(0)} ms`, "done");
      } catch (e) {
        setStatus(`ERROR: ${(e as Error).message}`, "error");
      } finally {
        ($("run") as HTMLButtonElement).disabled = false;
        const ok = state.result !== null;
        for (const id of ["exp-json", "exp-bits", "exp-wave"]) ($(id) as HTMLButtonElement).disabled = !ok;
        resolve();
      }
    }, 0);
  });
}

async function sha256Hex(text: string): Promise<string> {
  if (typeof crypto === "undefined" || !crypto.subtle) return "";
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, "0")).join("");
}

function presetCard(p: Preset): HTMLButtonElement {
  const b = el("button", "scenario");
  b.type = "button";
  b.dataset.id = p.id;
  b.setAttribute("aria-pressed", "false");
  b.appendChild(el("span", "s-title", p.label));
  const tags = el("span", "s-tags");
  const keys = Object.keys(p.interference);
  if (keys.length === 0) tags.appendChild(el("span", "tag", "Noise only"));
  for (const k of keys) tags.appendChild(el("span", "tag", TAGS[k] ?? k));
  if (p.channel && Object.keys(p.channel).length) tags.appendChild(el("span", "tag", "Weak return path"));
  b.appendChild(tags);
  b.addEventListener("click", () => { state.preset = p.id; void runAndRender(); });
  return b;
}

export async function init(presetsText?: string): Promise<void> {
  PRESETS_SHA = presetsText ? await sha256Hex(presetsText) : BENCH.meta.presets_sha256;
  charts.bode = new Chart($("cv-bode"));
  charts.wave = new Chart($("cv-wave"));
  charts.conv = new Chart($("cv-conv"));
  const pc = $("presets");
  for (const p of PRESETS.presets) pc.appendChild(presetCard(p));
  const cs = $("chain") as HTMLSelectElement;
  for (const c of CHAINS) { const o = el("option", undefined, CHAIN_LABELS[c]); o.value = c; cs.appendChild(o); }
  cs.value = "dcd";
  const ls = $("leak") as HTMLSelectElement;
  LEAKS.forEach((l, i) => { const o = el("option", undefined, l === null ? "Preset" : String(l)); o.value = String(i); ls.appendChild(o); });
  $("run").addEventListener("click", () => void runAndRender());
  cs.addEventListener("change", () => state.result && renderWave(state.result));
  $("win").addEventListener("input", () => state.result && renderWave(state.result));
  for (const b of $("zoom").querySelectorAll<HTMLButtonElement>("button")) b.addEventListener("click", () => setSpan(Number(b.dataset.span)));
  $("exp-json").addEventListener("click", () => state.result && state.settings &&
    download(`bdn04_${state.settings.preset}_seed${state.settings.seed}.json`, toJSON(state.result, state.settings, state.overrides, PRESETS_SHA, ENGINE_VERSION), "application/json"));
  $("exp-bits").addEventListener("click", () => state.result && state.settings &&
    download(`bdn04_${state.settings.preset}_seed${state.settings.seed}_bits.csv`, bitsCSV(state.result), "text/csv"));
  $("exp-wave").addEventListener("click", () => {
    if (!state.result || !state.settings) return;
    const r = state.result;
    const w0 = Math.min(Number(($("win") as HTMLInputElement).value), Number(($("win") as HTMLInputElement).max));
    const i0 = Math.floor(w0 * 1e-6 * r.fs);
    download(`bdn04_${state.settings.preset}_seed${state.settings.seed}_wave_${w0}us_${state.spanUs}us.csv`, waveCSV(r, i0, Math.min(r.n_samples, i0 + spanSamples(r))), "text/csv");
  });
  if (typeof window !== "undefined") {
    let t = 0;
    window.addEventListener("resize", () => {
      clearTimeout(t);
      t = setTimeout(() => { charts.bode?.render(); charts.wave?.render(); charts.conv?.render(); }, 80) as unknown as number;
    });
  }
  await runAndRender();
}

export const SPANS = SPANS_US;

if (typeof document !== "undefined" && document.getElementById("presets") && !(globalThis as { __BDN04_TEST__?: boolean }).__BDN04_TEST__) {
  void init();
}
