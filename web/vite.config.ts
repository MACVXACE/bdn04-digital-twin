import { defineConfig, type Plugin } from "vite";

// Build-only CSP (the dev server needs a WebSocket for hot reload, so it is not applied there).
// A <meta> CSP cannot carry frame-ancestors, report-uri or sandbox; GitHub Pages cannot set headers.
export const CSP = [
  "default-src 'none'",
  "script-src 'self'",
  "style-src 'self'",
  "img-src 'self' data:",
  "font-src 'none'",
  "connect-src 'none'",
  "worker-src 'none'",
  "object-src 'none'",
  "media-src 'none'",
  "manifest-src 'none'",
  "base-uri 'none'",
  "form-action 'none'",
].join("; ");

function cspPlugin(): Plugin {
  return {
    name: "bdn04-build-csp",
    apply: "build",
    transformIndexHtml: {
      order: "post",
      handler(html) {
        const tag = '<meta charset="utf-8" />';
        if (!html.includes(tag)) throw new Error("index.html must declare <meta charset=\"utf-8\" />");
        return html.replace(tag, `${tag}\n    <meta http-equiv="Content-Security-Policy" content="${CSP}" />`);
      },
    },
  };
}

export default defineConfig({
  base: "./",
  plugins: [cspPlugin()],
  server: { fs: { allow: [".."] } },
  build: {
    outDir: "dist",
    emptyOutDir: true,
    assetsInlineLimit: 0,
    modulePreload: { polyfill: false },
    sourcemap: false,
    target: "es2022",
  },
});
