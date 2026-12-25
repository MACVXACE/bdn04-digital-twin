// Instrument-style canvas chart: HiDPI, hairline grid, line or min/max envelope traces,
// legend highlight / toggle, and a crosshair with a numeric readout. No dependencies.
import { decadeTicks, fmtFreq, fmtTick, niceTicks } from "./format";

export interface Series {
  id: string;
  label: string;
  color: string;
  y: ArrayLike<number>;
  xs?: ArrayLike<number>; // explicit x per point (log axes, Bode)
  x0?: number; // x of y[0]
  dx?: number; // x step per sample
  width?: number;
  dash?: number[];
  fmt?: (v: number) => string; // readout format
}

export interface ChartSpec {
  xmin: number; xmax: number; ymin: number; ymax: number;
  logx?: boolean;
  xlabel: string; ylabel: string;
  fmtx?: (v: number) => string;
  fmty?: (v: number) => string;
  markers?: { x: number; label: string; color?: string }[];
  emphasise?: string; // series id drawn last and slightly thicker
}

const PAD = { l: 58, r: 16, t: 14, b: 34 };
const GRID = "rgba(255,255,255,0.06)";
const AXIS = "rgba(255,255,255,0.16)";
const TICK = "#8B95A8";
const MONO = '11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
const SANS = '11px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';

/** Column-wise min/max of the samples that fall into each pixel column. */
export function peakDetect(y: ArrayLike<number>, i0: number, i1: number, cols: number): { lo: Float64Array; hi: Float64Array; has: Uint8Array } {
  const lo = new Float64Array(cols).fill(Infinity);
  const hi = new Float64Array(cols).fill(-Infinity);
  const has = new Uint8Array(cols);
  const n = i1 - i0;
  if (n <= 0 || cols <= 0) return { lo, hi, has };
  for (let i = i0; i < i1; i++) {
    const c = Math.min(cols - 1, Math.floor(((i - i0) * cols) / n));
    const v = y[i];
    if (!Number.isFinite(v)) continue;
    if (v < lo[c]) lo[c] = v;
    if (v > hi[c]) hi[c] = v;
    has[c] = 1;
  }
  return { lo, hi, has };
}

function hexA(hex: string, a: number): string {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

export class Chart {
  readonly root: HTMLElement;
  readonly base: HTMLCanvasElement;
  readonly over: HTMLCanvasElement;
  readonly tip: HTMLDivElement;
  spec: ChartSpec | null = null;
  series: Series[] = [];
  hidden = new Set<string>();
  focus: string | null = null;
  private w = 0;
  private h = 0;
  private raf = 0;
  private mouse: { x: number; y: number } | null = null;

  constructor(root: HTMLElement) {
    this.root = root;
    root.classList.add("chart");
    this.base = document.createElement("canvas");
    this.over = document.createElement("canvas");
    this.over.className = "overlay";
    this.tip = document.createElement("div");
    this.tip.className = "tip";
    this.tip.hidden = true;
    root.append(this.base, this.over, this.tip);
    this.over.addEventListener("mousemove", (e) => {
      const r = this.over.getBoundingClientRect();
      this.mouse = { x: e.clientX - r.left, y: e.clientY - r.top };
      this.schedule();
    });
    this.over.addEventListener("mouseleave", () => { this.mouse = null; this.schedule(); });
  }

  set(spec: ChartSpec, series: Series[]): void {
    this.spec = spec;
    this.series = series;
    this.render();
  }

  setFocus(id: string | null): void { this.focus = id; this.render(); }
  toggle(id: string): void { if (this.hidden.has(id)) this.hidden.delete(id); else this.hidden.add(id); this.render(); }

  private schedule(): void {
    if (this.raf) return;
    const run = () => { this.raf = 0; this.drawOverlay(); };
    this.raf = typeof requestAnimationFrame === "function" ? requestAnimationFrame(run) : (setTimeout(run, 16) as unknown as number);
  }

  private size(cv: HTMLCanvasElement): CanvasRenderingContext2D | null {
    const ctx = cv.getContext ? cv.getContext("2d") : null;
    if (!ctx) return null;
    const dpr = (typeof window !== "undefined" && window.devicePixelRatio) || 1;
    this.w = this.root.clientWidth || 600;
    this.h = this.root.clientHeight || 240;
    const W = Math.round(this.w * dpr), H = Math.round(this.h * dpr);
    if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, this.w, this.h);
    return ctx;
  }

  private fx(x: number): number {
    const s = this.spec!;
    const pw = this.w - PAD.l - PAD.r;
    const t = s.logx ? (Math.log10(x) - Math.log10(s.xmin)) / (Math.log10(s.xmax) - Math.log10(s.xmin)) : (x - s.xmin) / (s.xmax - s.xmin);
    return PAD.l + t * pw;
  }
  private ix(px: number): number {
    const s = this.spec!;
    const t = (px - PAD.l) / (this.w - PAD.l - PAD.r);
    return s.logx ? Math.pow(10, Math.log10(s.xmin) + t * (Math.log10(s.xmax) - Math.log10(s.xmin))) : s.xmin + t * (s.xmax - s.xmin);
  }
  private fy(y: number): number {
    const s = this.spec!;
    const ph = this.h - PAD.t - PAD.b;
    return PAD.t + (1 - (Math.min(Math.max(y, s.ymin), s.ymax) - s.ymin) / (s.ymax - s.ymin)) * ph;
  }

  render(): void {
    const s = this.spec;
    if (!s) return;
    const ctx = this.size(this.base);
    if (!ctx) return;
    const pw = this.w - PAD.l - PAD.r, ph = this.h - PAD.t - PAD.b;
    // grid + ticks
    const xt = s.logx ? decadeTicks(s.xmin, s.xmax) : niceTicks(s.xmin, s.xmax, Math.max(3, Math.floor(pw / 90))).ticks;
    const xstep = s.logx ? 1 : niceTicks(s.xmin, s.xmax, Math.max(3, Math.floor(pw / 90))).step;
    const yn = niceTicks(s.ymin, s.ymax, Math.max(3, Math.floor(ph / 44)));
    ctx.lineWidth = 1;
    ctx.font = MONO;
    ctx.fillStyle = TICK;
    ctx.strokeStyle = GRID;
    if (s.logx) {
      for (const d of xt) for (let m = 2; m < 10; m++) {
        const x = d * m;
        if (x <= s.xmin || x >= s.xmax) continue;
        const px = Math.round(this.fx(x)) + 0.5;
        ctx.strokeStyle = "rgba(255,255,255,0.03)";
        ctx.beginPath(); ctx.moveTo(px, PAD.t); ctx.lineTo(px, PAD.t + ph); ctx.stroke();
      }
    }
    ctx.strokeStyle = GRID;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const x of xt) {
      const px = Math.round(this.fx(x)) + 0.5;
      ctx.beginPath(); ctx.moveTo(px, PAD.t); ctx.lineTo(px, PAD.t + ph); ctx.stroke();
      const label = (s.fmtx ?? ((v: number) => (s.logx ? fmtFreq(v) : fmtTick(v, xstep))))(x);
      const half = ctx.measureText(label).width / 2;
      ctx.textAlign = px - half < PAD.l - 4 ? "left" : px + half > PAD.l + pw + 4 ? "right" : "center";
      ctx.fillText(label, ctx.textAlign === "left" ? PAD.l : ctx.textAlign === "right" ? PAD.l + pw : px, PAD.t + ph + 7);
    }
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const y of yn.ticks) {
      const py = Math.round(this.fy(y)) + 0.5;
      ctx.beginPath(); ctx.moveTo(PAD.l, py); ctx.lineTo(PAD.l + pw, py); ctx.stroke();
      ctx.fillText((s.fmty ?? ((v: number) => fmtTick(v, yn.step)))(y), PAD.l - 8, py);
    }
    ctx.strokeStyle = AXIS;
    ctx.strokeRect(PAD.l + 0.5, PAD.t + 0.5, pw - 1, ph - 1);
    ctx.font = SANS;
    ctx.fillStyle = TICK;
    ctx.textAlign = "right";
    ctx.textBaseline = "alphabetic";
    ctx.fillText(s.xlabel, PAD.l + pw, this.h - 3);
    ctx.save();
    ctx.translate(13, PAD.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.fillText(s.ylabel, 0, 0);
    ctx.restore();

    ctx.save();
    ctx.beginPath(); ctx.rect(PAD.l + 1, PAD.t + 1, pw - 2, ph - 2); ctx.clip();
    for (const m of s.markers ?? []) this.drawMarker(ctx, m, ph);
    const order = [...this.series].sort((a, b) => Number(a.id === (this.focus ?? s.emphasise)) - Number(b.id === (this.focus ?? s.emphasise)));
    for (const tr of order) {
      if (this.hidden.has(tr.id)) continue;
      const dim = this.focus !== null && this.focus !== tr.id;
      this.drawSeries(ctx, tr, Math.floor(pw), dim, tr.id === (this.focus ?? s.emphasise));
    }
    ctx.restore();
    this.drawOverlay();
  }

  private drawMarker(ctx: CanvasRenderingContext2D, m: { x: number; label: string; color?: string }, ph: number): void {
    const px = Math.round(this.fx(m.x)) + 0.5;
    const c = m.color ?? "#E2E8F0";
    ctx.strokeStyle = hexA(c.length === 7 ? c : "#E2E8F0", 0.5);
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(px, PAD.t); ctx.lineTo(px, PAD.t + ph); ctx.stroke();
    ctx.setLineDash([]);
    ctx.font = SANS;
    const tw = ctx.measureText(m.label).width + 12;
    const bx = Math.min(px + 6, this.w - PAD.r - tw - 2), by = PAD.t + 6;
    ctx.fillStyle = "#1E2638";
    ctx.strokeStyle = "#3A4560";
    ctx.beginPath();
    if (typeof ctx.roundRect === "function") ctx.roundRect(bx, by, tw, 18, 9); else ctx.rect(bx, by, tw, 18);
    ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#E2E8F0";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(m.label, bx + 6, by + 9.5);
  }

  private drawSeries(ctx: CanvasRenderingContext2D, tr: Series, cols: number, dim: boolean, emph: boolean): void {
    const s = this.spec!;
    const n = tr.y.length;
    if (n === 0) return;
    const alpha = dim ? 0.18 : 1;
    ctx.lineWidth = (tr.width ?? 1.25) + (emph ? 0.5 : 0);
    ctx.setLineDash(tr.dash ?? []);
    ctx.lineJoin = "round";
    const x0 = tr.x0 ?? 0, dx = tr.dx ?? 1;
    const i0 = tr.xs ? 0 : Math.max(0, Math.floor((s.xmin - x0) / dx));
    const i1 = tr.xs ? n : Math.min(n, Math.ceil((s.xmax - x0) / dx) + 1);
    const visible = i1 - i0;
    if (!tr.xs && visible > cols * 1.5) {
      // min/max envelope: shaded band plus its edges, never aliased line soup
      const { lo, hi, has } = peakDetect(tr.y, i0, i1, cols);
      ctx.fillStyle = hexA(tr.color, 0.28 * alpha);
      ctx.beginPath();
      let started = false;
      for (let c = 0; c < cols; c++) {
        if (!has[c]) continue;
        const px = PAD.l + c + 0.5;
        if (!started) { ctx.moveTo(px, this.fy(hi[c])); started = true; } else ctx.lineTo(px, this.fy(hi[c]));
      }
      for (let c = cols - 1; c >= 0; c--) if (has[c]) ctx.lineTo(PAD.l + c + 0.5, this.fy(lo[c]));
      ctx.closePath();
      ctx.fill();
      ctx.strokeStyle = hexA(tr.color, 0.9 * alpha);
      ctx.lineWidth = 1;
      for (const arr of [hi, lo]) {
        ctx.beginPath();
        started = false;
        for (let c = 0; c < cols; c++) {
          if (!has[c]) continue;
          const px = PAD.l + c + 0.5, py = this.fy(arr[c]);
          if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
      return;
    }
    ctx.strokeStyle = hexA(tr.color, alpha);
    ctx.beginPath();
    let started = false;
    for (let i = i0; i < i1; i++) {
      const v = tr.y[i];
      if (!Number.isFinite(v)) { started = false; continue; }
      const px = this.fx(tr.xs ? tr.xs[i] : x0 + i * dx), py = this.fy(v);
      if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }

  /** Nearest sample of each visible series at data-x `x`. */
  readout(x: number): { id: string; label: string; color: string; x: number; y: number; text: string }[] {
    const out = [];
    for (const tr of this.series) {
      if (this.hidden.has(tr.id) || tr.y.length === 0) continue;
      let i: number;
      if (tr.xs) {
        let best = 0, bd = Infinity;
        for (let k = 0; k < tr.xs.length; k++) {
          const d = this.spec!.logx ? Math.abs(Math.log10(tr.xs[k]) - Math.log10(x)) : Math.abs(tr.xs[k] - x);
          if (d < bd) { bd = d; best = k; }
        }
        i = best;
      } else {
        i = Math.round((x - (tr.x0 ?? 0)) / (tr.dx ?? 1));
      }
      if (i < 0 || i >= tr.y.length) continue;
      const xv = tr.xs ? tr.xs[i] : (tr.x0 ?? 0) + i * (tr.dx ?? 1);
      const yv = tr.y[i];
      out.push({ id: tr.id, label: tr.label, color: tr.color, x: xv, y: yv, text: (tr.fmt ?? ((v: number) => v.toPrecision(4)))(yv) });
    }
    return out;
  }

  private drawOverlay(): void {
    const ctx = this.size(this.over);
    const s = this.spec;
    if (!ctx || !s || !this.mouse) { this.tip.hidden = true; return; }
    const pw = this.w - PAD.l - PAD.r, ph = this.h - PAD.t - PAD.b;
    const { x: mx, y: my } = this.mouse;
    if (mx < PAD.l || mx > PAD.l + pw || my < PAD.t || my > PAD.t + ph) { this.tip.hidden = true; return; }
    const xv = this.ix(mx);
    const rows = this.readout(xv);
    ctx.strokeStyle = "rgba(226,232,240,0.35)";
    ctx.setLineDash([2, 3]);
    ctx.beginPath(); ctx.moveTo(Math.round(mx) + 0.5, PAD.t); ctx.lineTo(Math.round(mx) + 0.5, PAD.t + ph); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(PAD.l, Math.round(my) + 0.5); ctx.lineTo(PAD.l + pw, Math.round(my) + 0.5); ctx.stroke();
    ctx.setLineDash([]);
    for (const r of rows) {
      if (!Number.isFinite(r.y)) continue;
      ctx.fillStyle = r.color;
      ctx.beginPath(); ctx.arc(this.fx(r.x), this.fy(r.y), 3, 0, 2 * Math.PI); ctx.fill();
    }
    const xlab = s.logx ? fmtFreq(rows[0]?.x ?? xv) : (s.fmtx ?? ((v: number) => v.toPrecision(4)))(rows[0]?.x ?? xv);
    this.tip.textContent = "";
    const head = document.createElement("div");
    head.className = "tip-x";
    head.textContent = `${s.xlabel}: ${xlab}`;
    this.tip.appendChild(head);
    for (const r of rows) {
      const line = document.createElement("div");
      line.className = "tip-row";
      const dot = document.createElement("i");
      dot.className = "dot";
      dot.style.background = r.color;
      const name = document.createElement("span");
      name.textContent = r.label;
      const val = document.createElement("b");
      val.textContent = r.text;
      line.append(dot, name, val);
      this.tip.appendChild(line);
    }
    this.tip.hidden = false;
    const tw = this.tip.offsetWidth || 180, th = this.tip.offsetHeight || 60;
    const left = mx + 14 + tw > this.w ? mx - 14 - tw : mx + 14;
    const top = Math.min(Math.max(my - th / 2, 4), this.h - th - 4);
    this.tip.style.left = `${left}px`;
    this.tip.style.top = `${top}px`;
  }
}
