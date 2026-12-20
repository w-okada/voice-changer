import react from "@vitejs/plugin-react";
import { readFileSync } from "node:fs";
import { defineConfig } from "vite";

// 開発時 (pnpm dev) は、API と WebSocket を動いている vcclient-server (既定 127.0.0.1:18888) へ中継する。
// ビルド結果 (dist/) は相対パスだけを使うので、vcclient-server の --web-dir でも Tauri でもそのまま開ける。
const server = process.env.VCCLIENT_SERVER ?? "http://127.0.0.1:18888";

// 画面に出す版 (package.json の version)
const version = (
  JSON.parse(readFileSync(new URL("./package.json", import.meta.url), "utf8")) as { version: string }
).version;

export default defineConfig({
  plugins: [react()],
  define: { __APP_VERSION__: JSON.stringify(version) },
  base: "./",
  build: { outDir: "dist", target: "es2022", sourcemap: false },
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: {
      "/api": { target: server, changeOrigin: true },
      "/ws": { target: server, ws: true, changeOrigin: true },
    },
  },
});
