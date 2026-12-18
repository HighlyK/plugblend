import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';
import { plugblend } from '../../src/vite/index.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '../..');

export default defineConfig({
  base: './',
  plugins: [plugblend()],
  resolve: {
    alias: [
      { find: 'plugblend/core', replacement: path.resolve(repoRoot, 'src/core/index.ts') },
      { find: 'plugblend/three', replacement: path.resolve(repoRoot, 'src/three/index.ts') },
      { find: 'plugblend/vite', replacement: path.resolve(repoRoot, 'src/vite/index.ts') },
      { find: 'plugblend/performance', replacement: path.resolve(repoRoot, 'src/performance/index.ts') },
      { find: 'plugblend/controls', replacement: path.resolve(repoRoot, 'src/controls/index.ts') },
      { find: 'plugblend/extensions', replacement: path.resolve(repoRoot, 'src/extensions/index.ts') },
      { find: 'plugblend', replacement: path.resolve(repoRoot, 'src/index.ts') },
    ],
  },
  server: {
    port: 5173,
    fs: {
      allow: [repoRoot],
    },
  },
  build: {
    target: 'es2022',
    chunkSizeWarningLimit: 1200,
  },
});
