// C2: the built site (web/dist) is zero-network. Run `npm run build` first (CI does).
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { CSP } from "../vite.config";

const DIST = new URL("../dist/", import.meta.url).pathname;

describe("dist (built site)", () => {
  it("exists", () => {
    expect(existsSync(join(DIST, "index.html")), "run `npm run build` before the tests").toBe(true);
  });
  const html = existsSync(join(DIST, "index.html")) ? readFileSync(join(DIST, "index.html"), "utf8") : "";
  const assets = existsSync(join(DIST, "assets")) ? readdirSync(join(DIST, "assets")).map((f) => [f, readFileSync(join(DIST, "assets", f), "utf8")] as const) : [];

  it("carries the CSP meta right after the charset, with connect-src 'none'", () => {
    const head = html.slice(0, html.indexOf("</head>"));
    const m = head.match(/<meta http-equiv="Content-Security-Policy" content="([^"]+)"/);
    expect(m).not.toBeNull();
    expect(m![1]).toBe(CSP);
    expect(m![1]).toContain("connect-src 'none'");
    expect(m![1]).toContain("default-src 'none'");
    expect(head.indexOf("Content-Security-Policy")).toBeLessThan(head.indexOf("<script"));
    expect(head.indexOf('<meta charset="utf-8" />')).toBeLessThan(head.indexOf("Content-Security-Policy"));
  });
  it("has no inline script or style and no external URL in HTML", () => {
    for (const s of html.match(/<script\b[^>]*>/g) ?? []) expect(s).toMatch(/\ssrc="\.\/assets\//);
    expect(html).not.toMatch(/<script\b[^>]*>[^<\s]/);
    expect(html).not.toMatch(/<style\b/);
    expect(html).not.toMatch(/\sstyle="/);
    expect(html).not.toMatch(/https?:\/\//);
    expect(html).not.toMatch(/(src|href)="\//);
  });
  it("bundles contain no network APIs and no absolute URLs", () => {
    expect(assets.length).toBeGreaterThan(0);
    for (const [name, text] of assets) {
      for (const bad of ["fetch(", "XMLHttpRequest", "WebSocket", "EventSource", "sendBeacon", "importScripts", "navigator.serviceWorker"]) {
        expect(text.includes(bad), `${name} contains ${bad}`).toBe(false);
      }
      expect(text, name).not.toMatch(/https?:\/\/(?!www\.w3\.org\/)/);
    }
  });
});
