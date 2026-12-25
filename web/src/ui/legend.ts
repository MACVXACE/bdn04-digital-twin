// Pill legend: hover highlights a trace, click toggles it.
import type { Chart } from "./chart";

export interface PillItem { id: string; label: string; color: string }

export function renderLegend(el: HTMLElement, chart: Chart, items: PillItem[]): void {
  el.textContent = "";
  el.setAttribute("role", "group");
  for (const it of items) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "pill";
    b.dataset.id = it.id;
    b.setAttribute("aria-pressed", String(!chart.hidden.has(it.id)));
    b.title = `Click to show or hide ${it.label}; hover to highlight`;
    const dot = document.createElement("i");
    dot.className = "dot";
    dot.style.background = it.color;
    const t = document.createElement("span");
    t.textContent = it.label;
    b.append(dot, t);
    b.addEventListener("click", () => {
      chart.toggle(it.id);
      b.setAttribute("aria-pressed", String(!chart.hidden.has(it.id)));
    });
    b.addEventListener("mouseenter", () => chart.setFocus(it.id));
    b.addEventListener("mouseleave", () => chart.setFocus(null));
    b.addEventListener("focus", () => chart.setFocus(it.id));
    b.addEventListener("blur", () => chart.setFocus(null));
    el.appendChild(b);
  }
}
