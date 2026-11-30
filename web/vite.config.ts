import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";

const PRODUCTION_CSP =
  "default-src 'self'; script-src 'self' 'wasm-unsafe-eval' blob: https://cdn.jsdelivr.net https://unpkg.com https://cubism.live2d.com; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src 'self' data: https://fonts.gstatic.com; worker-src 'self' blob:; connect-src 'self' data: blob: https://raw.githubusercontent.com https://huggingface.co https://*.hf.co https://cdn-lfs*.hf.co https://cdn-lfs*.huggingface.co https://cdn.jsdelivr.net https://unpkg.com https://*.googleapis.com https://api.github.com https://github.com https://cubism.live2d.com https: wss: ws: http://127.0.0.1:* http://localhost:* ws://127.0.0.1:* ws://localhost:*; media-src 'self' blob: mediastream:; img-src 'self' data: blob: https:; object-src 'none'; base-uri 'self';";

function productionCspPlugin(): Plugin {
  return {
    name: "kagevox-production-csp",
    apply: "build",
    transformIndexHtml(html) {
      return html.replace(
        "<head>",
        `<head>\n    <meta http-equiv="Content-Security-Policy" content="${PRODUCTION_CSP}" />`,
      );
    },
  };
}

export default defineConfig({
  plugins: [react(), productionCspPlugin()],
  server: {
    host: "0.0.0.0",
    // Arena / E2B previews serve the dev server through a generated *.e2b.app host.
    allowedHosts: [".e2b.app", ".arena.ai", ".localhost"],
  },
  preview: {
    host: "0.0.0.0",
    allowedHosts: [".e2b.app", ".arena.ai", ".localhost"],
  },
  root: ".",
  base: "./",
  optimizeDeps: {
    exclude: ["onnxruntime-web"],
  },
  build: {
    outDir: "../docs",
    emptyOutDir: true,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes("node_modules/react")) {
            return "vendor-react";
          }
          if (id.includes("node_modules/onnxruntime-web")) {
            return "vendor-ort";
          }
          if (id.includes("node_modules/@mediapipe")) {
            return "vendor-ai-core";
          }
          if (
            id.includes("node_modules/three") ||
            id.includes("node_modules/@pixiv/three-vrm") ||
            id.includes("node_modules/kalidokit")
          ) {
            return "vendor-3d";
          }
          return undefined;
        },
      },
    },
    chunkSizeWarningLimit: 1200,
  },
});
