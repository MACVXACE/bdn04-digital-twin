// Measures the browser engine under Node (V8) and merges a `web_engine` section into
// results/benchmarks.json. Run after `python -m bdn04wb.bench`. Real browsers are not measured here.
import { readFileSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { cpus } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { CHAINS, simulate, type PresetFile } from "../src/engine";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const benchPath = join(ROOT, "results", "benchmarks.json");
const presetsText = readFileSync(join(ROOT, "spec", "presets.json"), "utf8");
const P: PresetFile = JSON.parse(presetsText);
const bench = JSON.parse(readFileSync(benchPath, "utf8"));
const sha = createHash("sha256").update(presetsText).digest("hex");
if (bench.meta.presets_sha256 !== sha) throw new Error("benchmarks.json was generated from a different spec/presets.json; re-run python -m bdn04wb.bench");

const med = (a: number[]) => { const b = [...a].sort((x, y) => x - y); const m = b.length >> 1; return b.length % 2 ? b[m] : 0.5 * (b[m - 1] + b[m]); };
const simMs: Record<string, number> = {};
const kernelMs: Record<string, Record<string, number>> = {};
const seed0: Record<string, Record<string, number>> = {};
let match = true;
for (let w = 0; w < 2; w++) for (const p of P.presets) simulate(P, p.id, 0); // JIT warm-up across all presets
for (const p of P.presets) {
  const t: number[] = [];
  const k: Record<string, number[]> = { nlms: [], rls: [], dcd: [], bpf: [], signals: [] };
  let last = simulate(P, p.id, 0);
  for (let i = 0; i < 5; i++) {
    const t0 = performance.now();
    last = simulate(P, p.id, 0);
    t.push(performance.now() - t0);
    for (const key of Object.keys(k)) k[key].push(last.timing_ms[key]);
  }
  simMs[p.id] = med(t);
  kernelMs[p.id] = Object.fromEntries(Object.entries(k).map(([a, v]) => [a, med(v)]));
  seed0[p.id] = Object.fromEntries(CHAINS.map((c) => [c, last.chains[c].errors]));
  for (const c of CHAINS) if (last.chains[c].errors !== bench.presets[p.id].seed0[c].errors) match = false;
}
bench.web_engine = {
  command: "cd web && npm run bench",
  generated_utc: new Date().toISOString().replace(/\.\d+Z$/, "Z"),
  node: process.version, cpu: cpus()[0]?.model ?? "unknown",
  simulate_ms_median: simMs, kernel_ms_median: kernelMs, seed0_errors: seed0,
  seed0_errors_match_python: match,
  note: "Node.js (V8) on the CPU named here, 160,000 samples per preset, median of 5 runs. A browser tab uses the same V8-class JIT but was not measured.",
};
writeFileSync(benchPath, JSON.stringify(bench, null, 1) + "\n");
console.log(JSON.stringify(bench.web_engine, null, 1));
