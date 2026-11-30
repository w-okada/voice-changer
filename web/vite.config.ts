import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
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
