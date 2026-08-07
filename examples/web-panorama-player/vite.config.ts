import { defineConfig } from "vite";

export default defineConfig({
  base: "./",
  server: {
    host: "127.0.0.1",
  },
  preview: {
    host: "127.0.0.1",
  },
  build: {
    // Three.js 渲染器保持单一缓存块；实际 gzip 体积约 135 KB。
    chunkSizeWarningLimit: 550,
  },
});
