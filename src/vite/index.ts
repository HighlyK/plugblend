/**
 * @module vite/index
 * Zero-config Vite plugin (`plugblend/vite`) enabling native `.blend` asset imports,
 * ES-module Web Worker resolution when installed via `npm install plugblend`, and
 * instant hot-reloading whenever you hit `Ctrl+S` in Blender.
 *
 * @example
 * ```ts
 * // vite.config.ts
 * import { defineConfig } from 'vite';
 * import { plugblend } from 'plugblend/vite';
 *
 * export default defineConfig({
 *   plugins: [plugblend()],
 * });
 * ```
 */
import type { HmrContext, Plugin, UserConfig } from 'vite';

export interface PlugBlendViteOptions {
  /**
   * Automatically reload or emit `plugblend:update` HMR events when a `.blend`
   * file changes on disk (default: `true`).
   */
  hmr?: boolean;
  /**
   * Trigger a full page reload when a `.blend` changes (default: `true`).
   * Set to `false` if your app listens to `import.meta.hot.on('plugblend:update', ...)` directly.
   */
  fullReloadOnChange?: boolean;
}

const PLUGBLEND_ENTRIES = [
  'plugblend',
  'plugblend/core',
  'plugblend/three',
  'plugblend/performance',
  'plugblend/controls',
  'plugblend/extensions',
];

/**
 * Vite plugin configuring `.blend` asset imports, ES module Web Workers,
 * `optimizeDeps.exclude` (preserving `plugblend`'s relative worker URL), and `.blend` HMR.
 */
export function plugblend(options: PlugBlendViteOptions = {}): Plugin {
  const enableHmr = options.hmr ?? true;
  const fullReload = options.fullReloadOnChange ?? true;

  return {
    name: 'vite-plugin-plugblend',

    config(userConfig): UserConfig {
      const existingAssets = userConfig.assetsInclude;
      const mergedAssets: (string | RegExp)[] = ['**/*.blend'];
      if (typeof existingAssets === 'string' || existingAssets instanceof RegExp) {
        mergedAssets.push(existingAssets);
      } else if (Array.isArray(existingAssets)) {
        mergedAssets.push(...existingAssets);
      }

      const existingExclude = userConfig.optimizeDeps?.exclude ?? [];
      const mergedExclude = Array.from(new Set([...existingExclude, ...PLUGBLEND_ENTRIES]));

      return {
        assetsInclude: mergedAssets,
        worker: {
          format: 'es',
        },
        optimizeDeps: {
          exclude: mergedExclude,
        },
      };
    },

    handleHotUpdate(ctx: HmrContext) {
      if (!enableHmr || !ctx.file.toLowerCase().endsWith('.blend')) {
        return;
      }

      ctx.server.ws.send({
        type: 'custom',
        event: 'plugblend:update',
        data: {
          file: ctx.file,
          timestamp: Date.now(),
        },
      });

      if (fullReload) {
        ctx.server.ws.send({ type: 'full-reload' });
      }
      return [];
    },
  };
}

export default plugblend;
