// UI wiring under jsdom (no real browser here; canvas drawing is skipped because jsdom has no 2D context).
// @vitest-environment jsdom
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { beforeAll, describe, expect, it } from "vitest";
import bench from "../../results/benchmarks.json";

(globalThis as { __BDN04_TEST__?: boolean }).__BDN04_TEST__ = true;
const HERE = dirname(fileURLToPath(import.meta.url));

describe("ui", () => {
  let ui: typeof import("../src/main");
  beforeAll(async () => {
    const html = readFileSync(join(HERE, "..", "index.html"), "utf8");
    document.documentElement.innerHTML = html.replace(/<script[\s\S]*?<\/script>/g, "");
    HTMLCanvasElement.prototype.getContext = (() => null) as unknown as HTMLCanvasElement["getContext"];
    ui = await import("../src/main");
    await ui.init(readFileSync(join(HERE, "..", "..", "spec", "presets.json"), "utf8"));
  }, 120000);

  it("renders four preset buttons and runs the first preset", () => {
    const buttons = document.querySelectorAll("#presets button");
    expect(buttons.length).toBe(4);
    expect(document.getElementById("status")!.textContent).toMatch(/^DONE/);
    expect(document.querySelectorAll("#live tbody tr").length).toBe(5);
  });

  it("committed table shows exactly the numbers in results/benchmarks.json", () => {
    const rows = Array.from(document.querySelectorAll("#bench tbody tr"));
    const b = (bench as any).presets.clean.chains;
    const keys = ["mf", "bpf", "nlms", "rls", "dcd"];
    rows.forEach((tr, i) => {
      const cells = Array.from(tr.querySelectorAll("td")).map((td) => td.textContent);
      expect(cells[0]).toBe(b[keys[i]].label);
      expect(cells[1]).toContain(`${b[keys[i]].errors} / ${b[keys[i]].bits}`);
      expect(cells[2]).toBe(b[keys[i]].snr_db_median.toFixed(1));
    });
    expect(document.getElementById("ro-bench")!.textContent).not.toContain("WARNING");
  });

  it("switching preset reruns and live seed-0 bit errors match the committed seed-0 Python run", async () => {
    for (const pid of ["emg", "motion_mains", "low_snr"]) {
      const btn = document.querySelector(`#presets button[data-id="${pid}"]`) as HTMLButtonElement;
      btn.click();
      await new Promise((r) => setTimeout(r, 0));
      await new Promise((r) => setTimeout(r, 0));
      const res = ui.state.result!;
      expect(res.preset).toBe(pid);
      for (const c of ["mf", "bpf", "nlms", "rls", "dcd"] as const) {
        expect(res.chains[c].errors).toBe((bench as any).presets[pid].seed0[c].errors);
      }
      expect(btn.getAttribute("aria-pressed")).toBe("true");
    }
  }, 120000);

  it("exports are valid and reproducible", async () => {
    const { toJSON, bitsCSV, waveCSV } = await import("../src/ui/exporters");
    const r = ui.state.result!;
    const j = JSON.parse(toJSON(r, ui.state.settings!, ui.state.overrides, "x", "0.1.0"));
    expect(j.chains.dcd.errors).toBe(r.chains.dcd.errors);
    expect(j.per_bit.stats.mf.length).toBe(r.n_bits_eval);
    const lines = bitsCSV(r).trim().split("\n");
    expect(lines.length).toBe(r.n_bits_eval + 1);
    expect(lines[0].split(",").length).toBe(13);
    const w = waveCSV(r, 0, 4000).trim().split("\n");
    expect(w.length).toBe(4001);
  });

  it("override builder only touches what the controls set", () => {
    const presets = JSON.parse(readFileSync(join(HERE, "..", "..", "spec", "presets.json"), "utf8"));
    const p = presets.presets.find((x: { id: string }) => x.id === "motion_mains");
    expect(ui.buildOverrides(p, null, "preset", 0)).toEqual({});
    const o = ui.buildOverrides(p, 1e-3, "60", 5000);
    expect(o.reference!.data_leak).toBe(1e-3);
    expect(o.interference!.mains!.hz).toBe(60);
    expect(o.afe_hp_hz).toBe(5000);
  });
  it("renders four KPI cards with a pass/warn/fail state and a single winner row", () => {
    const cards = Array.from(document.querySelectorAll("#kpis .kpi"));
    expect(cards.length).toBe(4);
    for (const c of cards) expect(["pass", "warn", "fail", "info"]).toContain((c as HTMLElement).dataset.state);
    const r = ui.state.result!;
    const w = ui.winner(r);
    for (const c of ["mf", "bpf", "nlms", "rls", "dcd"] as const) {
      expect(r.chains[w].errors).toBeLessThanOrEqual(r.chains[c].errors);
    }
    expect(document.querySelectorAll("#live tbody tr.win").length).toBe(1);
    const k = ui.kpis(r, JSON.parse(readFileSync(join(HERE, "..", "..", "spec", "presets.json"), "utf8")).presets.find((x: { id: string }) => x.id === r.preset));
    expect(k[1].value).toBe(r.chains[w].errors.toLocaleString("en-US"));
  });

  it("takeaway quotes the committed low-SNR numbers, not live ones", () => {
    const t = document.getElementById("takeaway")!.textContent!;
    const lo = (bench as any).presets.low_snr.chains;
    expect(t).toContain(lo.mf.errors.toLocaleString("en-US"));
    expect(t).toContain(lo.bpf.errors.toLocaleString("en-US"));
    expect(document.querySelectorAll("#diag dt").length).toBeGreaterThanOrEqual(8);
  });

  it("CH2 zoom buttons switch span and legend pills toggle traces", () => {
    const btn = document.querySelector('#zoom button[data-span="1000"]') as HTMLButtonElement;
    btn.click();
    expect(ui.state.spanUs).toBe(1000);
    expect(btn.getAttribute("aria-pressed")).toBe("true");
    expect((document.querySelector('#zoom button[data-span="20"]') as HTMLElement).getAttribute("aria-pressed")).toBe("false");
    expect(Number((document.getElementById("win") as HTMLInputElement).max)).toBe(40000 - 1000);
    const pills = document.querySelectorAll("#legend .pill");
    expect(pills.length).toBe(5);
    const dcd = document.querySelector('#legend .pill[data-id="dcd"]') as HTMLButtonElement;
    dcd.click();
    expect(dcd.getAttribute("aria-pressed")).toBe("false");
    dcd.click();
    expect(dcd.getAttribute("aria-pressed")).toBe("true");
    expect(document.querySelectorAll("#legend-wave .pill").length).toBe(3);
    (document.querySelector('#zoom button[data-span="20"]') as HTMLButtonElement).click();
  });

  it("format helpers and the envelope reducer", async () => {
    const f = await import("../src/ui/format");
    expect(f.fmtFreq(500000)).toBe("500 kHz");
    expect(f.fmtFreq(1e7)).toBe("10 MHz");
    expect(f.fmtFreq(1000)).toBe("1 kHz");
    expect(f.fmtFixed(-0.04, 1)).toBe("0.0");
    expect(f.fmtTime(20e-6)).toBe("20 µs");
    expect(f.decadeTicks(1e3, 1e7)).toEqual([1e3, 1e4, 1e5, 1e6, 1e7]);
    expect(f.niceTicks(0, 1, 5).ticks).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1]);
    const { peakDetect } = await import("../src/ui/chart");
    const y = Float64Array.from({ length: 1000 }, (_, i) => Math.sin(i));
    const { lo, hi, has } = peakDetect(y, 0, 1000, 10);
    for (let c = 0; c < 10; c++) {
      expect(has[c]).toBe(1);
      let mn = Infinity, mx = -Infinity;
      for (let i = c * 100; i < c * 100 + 100; i++) { mn = Math.min(mn, y[i]); mx = Math.max(mx, y[i]); }
      expect(lo[c]).toBe(mn);
      expect(hi[c]).toBe(mx);
    }
  });
});
