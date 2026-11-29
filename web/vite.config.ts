import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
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
