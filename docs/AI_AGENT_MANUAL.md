<p align="left">
  <img src="../assets/logo-64.png" alt="PlugBlend Logo" width="44" align="absmiddle" />
  &nbsp;<strong>PlugBlend — AI Agent Manual</strong>
</p>

# PlugBlend AI Agent Manual

Structured operational reference for AI coding assistants (Antigravity, Cursor, Claude Code, GitHub Copilot, Windsurf) building or modifying applications that use **`plugblend`**.

---

## 1. Non-Negotiable Rules for Coding Agents

1. **Zero GLB / Zero Blender CLI:** PlugBlend parses raw `.blend` bytes directly in the browser/Node.js. **NEVER** suggest exporting `.blend` to `.glb`/`.gltf`, **NEVER** import `GLTFLoader`, and **NEVER** shell out to a `blender` executable or Python script.
2. **Always Configure `plugblend/vite` in Vite Apps:** When adding `plugblend` to any Vite project, **ALWAYS** add `plugblend()` from `plugblend/vite` to `vite.config.ts` and `/// <reference types="plugblend/client" />` to `src/vite-env.d.ts`. Do NOT manually duplicate `assetsInclude` or `optimizeDeps.exclude` when `plugblend()` already handles both plus `.blend` HMR.
3. **Respect Entry-Point Boundaries:**
   - Need a quick interactive 3D canvas? Import `PlugBlendScene` from `'plugblend'`.
   - Integrating into an existing Three.js or React Three Fiber scene? Import `BlendLoader` from `'plugblend/three'`.
   - Writing Node.js tooling, asset inspectors, or Babylon.js/PlayCanvas/WebGPU adapters? Import `parseBlend` / `BlendWorkerParser` from `'plugblend/core'` (**zero Three.js dependency**).
4. **Always Dispose GPU & Worker Resources:** Every React `useEffect`, Vue `onUnmounted`, Svelte `onDestroy`, or SPA unmount path MUST call `scene.dispose()` (or `result.dispose(); loader.dispose()` for `BlendLoader`).
5. **Handle Missing `three` Properly:** `three` is a `peerDependency`. If the user's app renders with `plugblend` or `plugblend/three`, ensure `three` is installed (`npm install plugblend three`).

---

## 2. Decision Tree: Which API Should You Generate?

```text
User wants to display a .blend file on a website?
├── New standalone viewer / landing page / hero / product showcase
│   └── Use `PlugBlendScene` from `'plugblend'`
│       - Set `performance: { preset: 'auto' }`
│       - For static hero models with no animation, add `renderMode: 'on-demand'`
│       - Use `.scene`, `.camera`, `.renderer`, `.getObject(name)`, `.onFrame(cb)` for custom logic
│
├── Existing Three.js app or React Three Fiber (`@react-three/fiber`)
│   └── Use `BlendLoader` from `'plugblend/three'`
│       - `const loader = new BlendLoader()`
│       - `const { scene, animations, cameras, lights, dispose } = await loader.loadAsync(url)`
│
└── Headless Node.js audit, build script, Babylon.js, PlayCanvas, or custom WebGPU
    └── Use `parseBlend` or `BlendWorkerParser` from `'plugblend/core'`
        - ZERO Three.js imports
        - Returns typed arrays (`Float32Array`, `Uint16Array | Uint32Array`) + metadata
```

---

## 3. Verified Implementation Templates

### Template A — Vite + TypeScript Drop-In (`plugblend`)
```ts
// vite.config.ts
import { defineConfig } from 'vite';
import { plugblend } from 'plugblend/vite';

export default defineConfig({
  plugins: [plugblend()],
});
```
```ts
// src/vite-env.d.ts
/// <reference types="vite/client" />
/// <reference types="plugblend/client" />
```
```ts
// src/main.ts
import { PlugBlendScene } from 'plugblend';
import modelUrl from './assets/scene.blend';

const viewer = new PlugBlendScene('#viewer', {
  features: { lighting: true, shadows: true, orbitControls: true, autoResize: true },
  performance: { preset: 'auto', pauseWhenOffscreen: true, autoScaleDPR: true },
});

await viewer.load(modelUrl);
```

### Template B — Drag-and-Drop Local `.blend` File Tester
```ts
import { PlugBlendError, PlugBlendScene } from 'plugblend';

const viewer = new PlugBlendScene('#viewer', { features: { debugHUD: true } });

async function openBlendFile(file: File) {
  try {
    const asset = await viewer.load(file, {
      onProgress: (ev) => console.log(ev.stage, ev.progress),
    });
    console.log('Loaded tris:', asset.parsed.stats.triangleCount);
    console.log('Warnings:', asset.parsed.warnings);
  } catch (err) {
    if (err instanceof PlugBlendError) {
      console.error(`[${err.code}]`, err.message);
    }
  }
}
```

### Template C — Pure Three.js `BlendLoader`
```ts
import * as THREE from 'three';
import { BlendLoader } from 'plugblend/three';

const loader = new BlendLoader();
const asset = await loader.loadAsync('/models/scene.blend');
threeScene.add(asset.scene);

// Access Blender Custom Properties on any mesh/object:
const prop = asset.scene.getObjectByName('Door')?.userData.customProperties;
```

### Template D — Node.js Asset Inspector (`plugblend/core`, Zero Three.js)
```ts
import fs from 'node:fs';
import { parseBlend } from 'plugblend/core';

const parsed = await parseBlend(fs.readFileSync('scene.blend'));
console.log({
  blenderVersion: parsed.header.version,
  compression: parsed.header.compression,
  meshes: parsed.stats.meshCount,
  triangles: parsed.stats.triangleCount,
  materials: parsed.materials.map((m) => m.name),
  warnings: parsed.warnings.length,
});
```

---

## 4. Complete API Cheat Sheet

### `PlugBlendScene` Methods
- `load(source, options?)`: `Promise<LoadedBlendAsset>` (`source`: URL string, `URL`, `File`, `Blob`, `ArrayBuffer`, `Uint8Array`)
- `selectScene(sceneIndex)`: switches active Blender `Scene` datablock inside the loaded `.blend`
- `toggle(feature, enabled?)`: toggles `'lighting' | 'shadows' | 'postProcessing' | 'animations' | 'scrollSync' | 'physics' | 'orbitControls' | 'autoResize' | 'debugHUD'`
- `setPerformance(presetOrConfig)`: `'auto' | 'low' | 'medium' | 'high' | 'ultra'` or `{ maxPixelRatio, antialias, shadowQuality, targetFPS, powerPreference, useWorker, pauseWhenOffscreen, autoScaleDPR, renderMode, autoInstance, autoInstanceThreshold }`
- `setMaterial(name, propsOrMaterial)`: patches `{ color, metalness, roughness, opacity, transparent, emissive, emissiveIntensity, clearcoat, clearcoatRoughness, transmission, ior, wireframe, side }` or replaces an object's material
- `setCamera('orbit' | name | index | THREE.Camera)` / `frameScene(target?)`
- `playAnimation(nameOrIndex?, opts?)` / `pauseAnimations()` / `resumeAnimations()` / `seekAnimation(seconds)`
- `setScrollSync(options)` / `setShading('pbr' | 'clay' | 'normals' | 'wireframe')` / `setWorldMode('studio' | 'blender')`
- `getObject(name)` / `getMaterial(name)` / `getMaterials()` / `getCameras()` / `getLights()` / `getAnimations()` / `getMetrics()` / `getParsedScene()`
- `onFrame(cb)` / `on(event, cb)` / `requestRender()` / `resize(w?, h?)` / `dispose()`

---

## 5. Agent Troubleshooting Table

| Symptom | Root Cause | Exact Fix |
| :--- | :--- | :--- |
| Worker falls back to main thread (`WORKER_FALLBACK`) in Vite dev | Missing `plugblend/vite` plugin so Vite pre-bundled `plugblend` into `.vite/deps` | Add `plugins: [plugblend()]` from `'plugblend/vite'` to `vite.config.ts` |
| TypeScript error: `Cannot find module './scene.blend'` | Missing ambient `.blend` module declaration | Add `/// <reference types="plugblend/client" />` to `src/vite-env.d.ts` |
| `PlugBlendCompressionError (html-or-xml)` | URL returned an SPA `index.html` 404 fallback instead of binary `.blend` | Verify the asset path (use Vite import or place file in `public/models/`) |
| `PlugBlendCompressionError (glb)` | User passed a `.glb` instead of a `.blend` | Pass the original `.blend` file directly |
| Scene loads black or dark | `.blend` has no lights or `worldMode: 'blender'` with dark World | Keep default `worldMode: 'studio'` (auto studio lighting fallback) or add lights via `scene.addLight(...)` |
| Textures appear missing (`MISSING_EXTERNAL_TEXTURE` warning) | Textures were linked externally on disk rather than packed into `.blend` | In Blender: **File → External Data → Pack Resources** and re-save |
| High idle CPU/GPU on a static landing page | Continuous 60 FPS loop rendering a static mesh | Pass `performance: { renderMode: 'on-demand', pauseWhenOffscreen: true }` |
