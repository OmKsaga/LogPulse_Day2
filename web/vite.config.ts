declare const process: { env: Record<string, string | undefined> };
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Dev: the UI runs on :5173 and proxies /api to the FastAPI server (P4) on :8000.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: { "/api": { target: process.env.LOGPULSE_API_URL ?? "http://127.0.0.1:8000", changeOrigin: true } },
  },
});
