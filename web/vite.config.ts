import { defineConfig } from "vite";

// Relative paths, so the same build works at elsayed.engineer/blackout/ and on a laptop.
export default defineConfig({ base: "./", build: { target: "es2022" }, worker: { format: "es" } });
