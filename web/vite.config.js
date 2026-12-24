import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development the page runs on Vite and API calls go to FastAPI.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": "http://localhost:8000" } },
});
