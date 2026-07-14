import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import { fileURLToPath } from "node:url";

const projectRoot = fileURLToPath(new URL(".", import.meta.url));

export default defineConfig({
  root: "github-pages",
  base: process.env.GITHUB_ACTIONS
    ? "/multimodal-ed-deterioration-intelligence/"
    : "/",
  plugins: [react()],
  server: {
    fs: {
      allow: [projectRoot],
    },
  },
  build: {
    outDir: "../gh-pages",
    emptyOutDir: true,
    sourcemap: true,
  },
});
