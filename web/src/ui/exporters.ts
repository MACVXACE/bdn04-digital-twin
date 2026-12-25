// Reproducible exports. Pure functions (tested); the download itself is a Blob, no network.
import { CHAINS, type SimResult } from "../engine";

export interface RunSettings { preset: string; seed: number; leak: number | null; mains: string; afe_hp_hz: number }

export function toJSON(r: SimResult, settings: RunSettings, overrides: object, presetsSha: string, engineVersion: string): string {
  const per = (a: ArrayLike<number>) => Array.from(a);
  return JSON.stringify({
    generator: "bdn04 EQS-HBC workbench (browser engine)",
    engine_version: engineVersion,
    presets_sha256: presetsSha,
    settings,
    python_equivalent: { call: "bdn04wb.link.simulate(load_presets(), preset, seed, overrides=overrides)", preset: settings.preset, seed: settings.seed, overrides },
    gain: r.gain, gain_db: r.gain_db, channel: r.channel, sir_in_db: r.sir_in_db,
    fs: r.fs, fc: r.fc, bit_rate: r.bit_rate, n_samples: r.n_samples, n_bits_eval: r.n_bits_eval,
    clipped_primary: r.clipped_primary, clipped_reference: r.clipped_reference,
    chains: r.chains,
    per_bit: {
      bits: per(r.traces.bits), ideal: per(r.traces.ideal),
      stats: Object.fromEntries(CHAINS.map((c) => [c, per(r.traces.stats[c])])),
      error_curve: Object.fromEntries(CHAINS.map((c) => [c, per(r.traces.curves[c])])),
    },
    timing_ms: r.timing_ms,
  }, null, 1);
}

export function bitsCSV(r: SimResult): string {
  const head = ["bit", "true_bit", "ideal_stat", ...CHAINS.map((c) => `stat_${c}`), ...CHAINS.map((c) => `err_curve_${c}`)];
  const rows = [head.join(",")];
  for (let k = 0; k < r.n_bits_eval; k++) {
    rows.push([k, r.traces.bits[k], r.traces.ideal[k], ...CHAINS.map((c) => r.traces.stats[c][k]), ...CHAINS.map((c) => r.traces.curves[c][k])].join(","));
  }
  return rows.join("\n") + "\n";
}

export function waveCSV(r: SimResult, i0: number, i1: number): string {
  const a = Math.max(0, i0), b = Math.min(r.n_samples, i1);
  const head = ["sample", "t_us", "primary", "reference", "clean", ...CHAINS.map((c) => `out_${c}`)];
  const rows = [head.join(",")];
  for (let i = a; i < b; i++) {
    rows.push([i, (i / r.fs) * 1e6, r.traces.primary[i], r.traces.reference[i], r.traces.clean[i], ...CHAINS.map((c) => r.traces.out[c][i])].join(","));
  }
  return rows.join("\n") + "\n";
}

export function download(name: string, text: string, mime: string): void {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
