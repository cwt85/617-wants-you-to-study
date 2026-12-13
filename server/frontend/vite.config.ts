// Vite 設定：開發時把 /api 轉給 FastAPI（預設 127.0.0.1:8080），正式時由 FastAPI 直接提供 dist/
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      "/api": process.env.API_URL ?? "http://127.0.0.1:8080",
    },
  },
});
