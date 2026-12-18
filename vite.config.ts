import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

/**
 * Preserves a clean, bundler-portable relative Web Worker URL
 * (`new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })`)
 * in the built library output instead of Vite rewriting it to an app-root
 * `/* @vite-ignore *\/ "/assets/..."` path that 404s when installed via npm.
 */
function preserveRelativeWorkerUrlPlugin(): Plugin {
  const PLACEHOLDER = '__PLUGBLEND_RELATIVE_WORKER_URL__';
  return {
    name: 'plugblend-preserve-worker-url',
    enforce: 'pre',
    transform(code, id) {
      if (!id.replace(/\\/g, '/').endsWith('/src/core/BlendWorkerParser.ts')) {
        return null;
      }
      const replaced = code.replace(
        /new URL\(\s*['"]\.\.\/parser\/blend\.worker\.js['"]\s*,\s*import\.meta\.url\s*\)/g,
        `new URL(${PLACEHOLDER}, import.meta.url)`,
      );
      return replaced !== code ? { code: replaced, map: null } : null;
    },
    renderChunk(code) {
      if (!code.includes(PLACEHOLDER)) return null;
      return {
        code: code.replaceAll(PLACEHOLDER, "'./worker.js'"),
        map: null,
      };
    },
  };
}

/**
 * PlugBlend (`plugblend`) multi-entry library build configuration.
 * Emits tree-shakeable ESM (`.js`) and CJS (`.cjs`) bundles for:
 *   - `plugblend`             (`src/index.ts`)
 *   - `plugblend/core`        (`src/core/index.ts` — ZERO Three.js imports)
 *   - `plugblend/three`       (`src/three/index.ts` — `three` externalized as peerDependency)
 *   - `plugblend/vite`        (`src/vite/index.ts` — zero-config Vite plugin + .blend HMR)
 *   - `plugblend/performance` (`src/performance/index.ts`)
 *   - `plugblend/controls`    (`src/controls/index.ts`)
 *   - `plugblend/extensions`  (`src/extensions/index.ts`)
 */
export default defineConfig({
  plugins: [preserveRelativeWorkerUrlPlugin()],
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    target: 'es2022',
    sourcemap: true,
    minify: false,
    lib: {
      entry: {
        index: path.resolve(__dirname, 'src/index.ts'),
        core: path.resolve(__dirname, 'src/core/index.ts'),
        three: path.resolve(__dirname, 'src/three/index.ts'),
        vite: path.resolve(__dirname, 'src/vite/index.ts'),
        performance: path.resolve(__dirname, 'src/performance/index.ts'),
        controls: path.resolve(__dirname, 'src/controls/index.ts'),
        extensions: path.resolve(__dirname, 'src/extensions/index.ts'),
      },
      formats: ['es', 'cjs'],
      fileName: (format, entryName) => (format === 'es' ? `${entryName}.js` : `${entryName}.cjs`),
    },
    rollupOptions: {
      external: (id) =>
        id === 'three' ||
        id.startsWith('three/') ||
        id === 'vite' ||
        id === 'fflate' ||
        id === 'fzstd',
      output: {
        exports: 'named',
      },
    },
  },
  worker: {
    format: 'es',
  },
});
