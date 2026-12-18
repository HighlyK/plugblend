/**
 * PlugBlend — Minimal 5-line drop-in native `.blend` embed (ZERO .glb conversion).
 *
 * Works identically with Vite `?url` imports OR plain static paths served from `public/`:
 *   // Bundler import:
 *   import sceneBlendUrl from './scene.blend?url';
 *   await scene.load(sceneBlendUrl);
 *
 *   // Plain static URL (e.g. `public/models/scene.blend`):
 *   await scene.load('/models/scene.blend');
 */
import { PlugBlendScene } from 'plugblend';
import sceneBlendUrl from '../../../scene.blend?url';

const scene = new PlugBlendScene('#viewer', {
  features: { debugHUD: true },
  performance: { preset: 'auto' },
});

// Optional: override with `?src=/models/scene.blend` in the URL query string to test plain paths
const customUrl = new URLSearchParams(window.location.search).get('src');
await scene.load(customUrl ?? sceneBlendUrl);
