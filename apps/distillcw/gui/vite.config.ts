import { defineConfig } from 'vite';
import { svelte } from '@sveltejs/vite-plugin-svelte';
import { fileURLToPath } from 'node:url';

const web = (p: string) => fileURLToPath(new URL(`./src/web/${p}`, import.meta.url));

// Tauri loads `dist/` in a release build and this dev server in `tauri dev`.
// `--mode web` builds the browser version into `dist-web/` (GitHub Pages): the Tauri API is
// replaced by src/web/, which runs the engine in WASM (../web, built by wasm-pack into
// src/web/pkg) in a Web Worker.
export default defineConfig(({ mode }) =>
  mode === 'web'
    ? {
        plugins: [svelte()],
        base: './',
        resolve: {
          alias: {
            '@tauri-apps/api/core': web('core.ts'),
            '@tauri-apps/api/event': web('event.ts'),
            '@tauri-apps/plugin-dialog': web('dialog.ts'),
          },
        },
        worker: { format: 'es' },
        build: { target: 'es2022', outDir: 'dist-web', emptyOutDir: true },
      }
    : {
        plugins: [svelte()],
        clearScreen: false,
        server: { port: 5174, strictPort: true },
        build: { target: 'es2022', outDir: 'dist', emptyOutDir: true },
      },
);
