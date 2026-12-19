<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/logo-wordmark-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/logo-wordmark-light.png" />
    <img alt="PlugBlend — Native .blend for JavaScript, Zero GLB" src="./assets/logo-wordmark-dark.png" width="380" />
  </picture>
</p>

<p align="center">
  <strong>Plug native <code>.blend</code> files directly into the web. Zero GLB conversion.</strong>
</p>

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-ea7600.svg" alt="License: MIT" /></a>
  <a href="https://www.npmjs.com/package/plugblend"><img src="https://img.shields.io/npm/v/plugblend?color=f7df1e&labelColor=121318" alt="npm version" /></a>
  <a href="#key-highlights"><img src="https://img.shields.io/badge/pipeline-Zero%20GLB%20%2F%20Native%20.blend-10b981.svg" alt="Zero GLB" /></a>
  <a href="#installation"><img src="https://img.shields.io/badge/TypeScript-5.x%20Strict-2e86de.svg" alt="TypeScript" /></a>
</p>

<p align="center">
  <a href="https://highlyk.github.io/plugblend/"><strong>Live Interactive Demo &amp; Testbench</strong></a> ·
  <a href="./docs/DEVELOPER_GUIDE.md"><strong>Developer Guide</strong></a> ·
  <a href="./docs/AI_AGENT_MANUAL.md"><strong>AI Agent Manual</strong></a> ·
  <a href="./llms.txt"><strong>llms.txt</strong></a>
</p>

**PlugBlend** is a production-ready, open-source TypeScript/JavaScript 3D web library that parses native Blender (`.blend`) binary files directly in the browser via **Web Workers** and **zero-copy Transferable `ArrayBuffer`s**—with **no `.glb`/`.gltf` export step**, **no `GLTFLoader`**, and **no local Blender binary or server**.

---

## Key Highlights

- **4 Clean Entry Points (`sideEffects: false`)**
  - `plugblend/core` — 100% engine-agnostic `.blend` binary parser & Web Worker (**zero Three.js imports**, ready for Babylon.js, PlayCanvas, or raw WebGPU/WebGL).
  - `plugblend/three` — Native `BlendLoader` (`extends THREE.Loader`) returning standard `THREE.Group`, `THREE.Mesh`, `THREE.Camera`, `THREE.Light`, and `THREE.AnimationClip` objects (`three` strictly in `peerDependencies`).
  - `plugblend/vite` — Zero-config Vite plugin enabling `.blend` imports, automatic Web Worker bundling, and live `Ctrl+S` hot-reloading from Blender.
  - `plugblend` — High-level `PlugBlendScene` drop-in wrapper with sensible visual defaults, 9 live feature toggles, performance presets, and Three.js escape hatches.
- **Aggressive Runtime Performance**
  - Off-main-thread Web Worker decompression & SDNA parsing with compact detached Transferables (plus automatic main-thread fallback).
  - Deduplicated indexed `BufferGeometry`, frustum culling, and automatic `THREE.InstancedMesh` batching for repeated static objects.
  - Battery-aware render loop with `IntersectionObserver` offscreen pausing, `visibilitychange` background-tab pausing, `targetFPS` pacing, `'on-demand'` static mode, and EMA frame-budget `autoScaleDPR`.
  - Complete `.dispose()` GPU/worker/observer teardown pipeline for SPA mount/unmount hygiene.
- **Typed Extension Hooks (`plugblend/extensions`)**
  - Incrementally extend PlugBlend with `MaterialNodeTranslator`, `ModifierEvaluator`, `AnimationRigAdapter`, `WorldEnvironmentAdapter`, and `GeometryNodeHook` without modifying the core parser.

---

## Installation

```bash
npm install plugblend three
```

### Vite Setup (`plugblend/vite` — Recommended)

Add the 1-line `plugblend()` plugin to `vite.config.ts` so Vite handles `.blend` asset imports, ES-module Web Workers, and live `Ctrl+S` hot-reloading automatically:

```ts
// vite.config.ts
import { defineConfig } from 'vite';
import { plugblend } from 'plugblend/vite';

export default defineConfig({
  plugins: [plugblend()],
});
```

For TypeScript `.blend` import types, add one line to `src/vite-env.d.ts`:

```ts
/// <reference types="plugblend/client" />
```

> Using PlugBlend **without Three.js** (e.g., Babylon.js, PlayCanvas, or Node.js tooling)? Install only `plugblend` and import from `plugblend/core`:
>
> ```bash
> npm install plugblend
> ```

---

## Quickstart

### 1. Drop-In 5-Line Embed (`plugblend`)

Works with both bundler `?url` imports and plain static asset paths (e.g., `public/models/scene.blend`):

```ts
import { PlugBlendScene } from 'plugblend';
import sceneBlendUrl from './scene.blend?url';

const scene = new PlugBlendScene('#viewer', {
  features: { debugHUD: true },
  performance: { preset: 'auto' },
});
await scene.load(sceneBlendUrl);
// Or from a static public path, File, Blob, ArrayBuffer, or Uint8Array:
// await scene.load('/models/scene.blend');
```

### 2. Pure Three.js `BlendLoader` (`plugblend/three`)

```ts
import * as THREE from 'three';
import { BlendLoader } from 'plugblend/three';

const loader = new BlendLoader();
const { scene, animations, cameras, lights, dispose } = await loader.loadAsync('/models/scene.blend');

threeScene.add(scene);

// When unmounting:
dispose();
loader.dispose();
```

### 3. Engine-Agnostic Parser (`plugblend/core` — Zero Three.js)

```ts
import { parseBlend, BlendWorkerParser } from 'plugblend/core';

// Option A: Direct in-memory parse (Browser, Web Worker, or Node.js)
const buffer = await fetch('/models/scene.blend').then((r) => r.arrayBuffer());
const parsed = await parseBlend(buffer, { evaluateModifiers: true });
console.log(parsed.header, parsed.meshes, parsed.materials, parsed.scenes[0].nodes);

// Option B: Off-main-thread Web Worker parser with Transferable ArrayBuffers
const workerParser = new BlendWorkerParser({ useWorker: true });
const ast = await workerParser.load('/models/scene.blend', {
  onProgress: (ev) => console.log(ev.stage, Math.round(ev.progress * 100) + '%'),
});
workerParser.dispose();
```

---

## Escape Hatches & Live Programmability

`PlugBlendScene` never locks you out of Three.js or third-party animation/scroll libraries (GSAP, Lenis, Rapier, etc.):

```ts
import * as THREE from 'three';
import { PlugBlendScene } from 'plugblend';

const viewer = new PlugBlendScene('#viewer', {
  features: { shadows: true, orbitControls: true, debugHUD: true },
  performance: { preset: 'high', autoScaleDPR: true },
});

await viewer.load('/models/car.blend', {
  onProgress: (ev) => console.log(`${ev.stage}: ${Math.round(ev.progress * 100)}%`),
});

// Direct Three.js escape hatches
viewer.scene.add(new THREE.GridHelper(20, 20));
const wheel = viewer.getObject('Wheel_FL');
console.log('Custom Properties:', wheel?.userData.customProperties);

// Programmatic PBR material updates
viewer.setMaterial('CarPaint', { color: '#1d4ed8', metalness: 0.85, roughness: 0.16, clearcoat: 1.0 });

// Per-frame hook (works seamlessly with GSAP / Lenis / custom shaders)
const stopTick = viewer.onFrame(({ delta, camera, metrics }) => {
  if (wheel) wheel.rotation.x += delta * 1.5;
});

// Live runtime toggles & performance presets
viewer.toggle('shadows', false);
viewer.setPerformance({ preset: 'medium', maxPixelRatio: 1.5, targetFPS: 60 });

// Full SPA cleanup
stopTick();
viewer.dispose();
```

---

## API Reference

### `PlugBlendScene` (`plugblend`)

| Member | Description |
| :--- | :--- |
| `new PlugBlendScene(target, options?)` | Mounts onto a CSS selector, container `HTMLElement`, or existing `HTMLCanvasElement`. |
| `scene.load(source, options?)` | Loads URL, `URL`, `ArrayBuffer`, `Uint8Array`, `File`, or `Blob` (`await` + `onProgress`/`onLoad`/`onError`). |
| `scene.toggle(feature, enabled?)` | Live runtime toggle for any of the 9 subsystems without breaking the render loop. |
| `scene.setPerformance(presetOrConfig)` | Switches preset (`'auto' \| 'low' \| 'medium' \| 'high' \| 'ultra'`) or updates granular controls live. |
| `scene.setMaterial(name, propsOrMat)` | Patches PBR properties on a Blender material by name or replaces an object's material. |
| `scene.setCamera(ref)` / `scene.frameScene()` | Switches between `'orbit'`, a Blender camera name/index, or a custom `THREE.Camera`. |
| `scene.playAnimation(...)` / `seekAnimation(s)` | Controls native `THREE.AnimationClip` playback extracted from Blender F-Curves. |
| `scene.setScrollSync(options)` | Binds page scroll progress to animation scrubbing and Blender Curve camera rails. |
| `scene.scene`, `scene.camera`, `scene.renderer` | Escape hatches exposing the live `THREE.Scene`, active `THREE.Camera`, and `THREE.WebGLRenderer`. |
| `scene.getObject(name)` / `scene.onFrame(cb)` | Escape hatches for direct object lookup (including `userData.customProperties`) and per-frame hooks. |
| `scene.dispose()` | Releases all GPU geometries, textures, materials, render targets, Web Workers, observers, HUD, and listeners. |

### Live Feature Toggles (`features` & `scene.toggle(feature, bool)`)

| Feature Flag | Default | Runtime Behavior |
| :--- | :---: | :--- |
| `lighting` | `true` | Toggles Blender lights, studio fallback rig, and IBL environment cleanly. |
| `shadows` | `true` | Toggles shadow casting/receiving and shadow map updates across all lights & meshes. |
| `postProcessing` | `false` | Toggles Blender Compositor (Glare/Bloom, Color Balance, Lens Distortion) & Camera DoF passes. |
| `animations` | `true` | Toggles native `THREE.AnimationMixer` & custom `AnimationRigAdapter` playback. |
| `scrollSync` | `false` | Attaches/detaches passive scroll-driven animation scrubbing and camera rails. |
| `physics` | `true` | Toggles rigid-body kinematics & baked `PointCache` playback. |
| `orbitControls` | `true` | Toggles damped orbit/pan/zoom camera interaction. |
| `autoResize` | `true` | Attaches/detaches throttled `ResizeObserver` container tracking. |
| `debugHUD` | `false` | Shows/hides the lightweight overlay displaying FPS, frame/render ms, DPR, draw calls, tris, and GPU memory. |

### Performance Settings & Presets (`performance` & `scene.setPerformance(...)`)

| Option | Type | Default (`'auto'`) | Description |
| :--- | :--- | :--- | :--- |
| `preset` | `'auto' \| 'low' \| 'medium' \| 'high' \| 'ultra'` | `'auto'` | Profiles hardware cores, memory & GPU tier to select a baseline profile. |
| `maxPixelRatio` | `number` | Hardware-adaptive (`1`–`2`) | Upper cap for `WebGLRenderer.setPixelRatio()`. |
| `antialias` | `boolean` | `true` (`false` on `'low'`) | WebGL MSAA antialiasing hint at renderer initialization. |
| `shadowQuality` | `'off' \| 'low' \| 'medium' \| 'high'` | `'medium'` | Shadow map resolution (`0`, `512`, `1024`, `2048`). |
| `targetFPS` | `number` | `60` (`30` on `'low'`) | Frame-rate pacing target for battery & thermal efficiency. |
| `powerPreference` | `'high-performance' \| 'low-power' \| 'default'` | `'high-performance'` | WebGL GPU selection preference. |
| `useWorker` | `boolean` | `true` | Offloads decompression, SDNA decoding & mesh extraction to a Web Worker. |
| `pauseWhenOffscreen` | `boolean` | `true` | Pauses rendering automatically via `IntersectionObserver` + `visibilitychange`. |
| `autoScaleDPR` | `boolean` | `true` | Dynamically steps DPR down/up when rolling EMA frame time exceeds/clears budget. |
| `renderMode` | `'continuous' \| 'on-demand'` | `'continuous'` | Stops RAF spinning when idle in static scenes (`scene.requestRender()` wakes it). |

---

## Extension Hooks (`plugblend/extensions`)

Extend PlugBlend incrementally without modifying the core parser:

```ts
import { registerModifierEvaluator, registerMaterialNodeTranslator } from 'plugblend/extensions';

registerModifierEvaluator({
  id: 'custom-bevel-plugin',
  modifierTypes: ['BevelModifierData'],
  evaluate({ mesh, modifier }) {
    // Return modified EditableMeshGeometry or null to keep built-in fallback
    return null;
  },
});

registerMaterialNodeTranslator({
  id: 'custom-toon-shader',
  canTranslate: ({ material }) => material.name.startsWith('Toon_'),
  translate: ({ material }) => ({
    handled: true,
    materialPatch: { roughnessFactor: 0.9, metallicFactor: 0.0 },
  }),
});
```

Available typed interfaces in `plugblend/extensions`:
- `MaterialNodeTranslator` — custom shader-node graph translations beyond Principled BSDF.
- `ModifierEvaluator` — custom pure-TS/WASM modifier mesh evaluators.
- `AnimationRigAdapter` — custom keyframe interpolation, skeletal IK, and shape-key runtimes.
- `WorldEnvironmentAdapter` — custom HDRI/sky domes and wide-gamut/ACES color-management hooks.
- `GeometryNodeHook` — registration contract for procedural or cached Geometry Nodes evaluation.

---

## Compatibility Matrix

PlugBlend parses real `.blend` binaries dynamically via `DNA1` SDNA schemas (Blender 2.7x–5.0+, legacy 12B and modern 17B `LargeBHead8` headers). Here is an honest breakdown of what works out of the box vs. fallback/roadmap paths:

### Tier 1 — Supported in v1.0
- **Core Mesh Geometry:** Legacy `MVert`/`MLoop`/`MPoly`, modern Blender 3.6–4.x `CustomDataLayer` SoA (`position`, `.corner_vert`, `UVMap`, vertex colors), and Blender 5.0+ `AttributeStorage` + per-ID `DATA` address scoping.
- **Scene Graph & Metadata:** Parent-child transforms (Blender Z-up → Web Y-up), Collections hierarchy, viewport/render visibility flags, and **Custom Properties** (`ID.properties` -> `userData.customProperties`).
- **Cameras & Lights:** Perspective & Orthographic cameras (focal length, sensor fit, clip planes, DoF settings) and Point, Spot, Sun/Directional, and Area (`RectAreaLight`) lights.
- **Core PBR Materials:** Principled BSDF (base color, metallic, roughness, normal maps, emission, transmission/IOR, clearcoat, alpha modes, `ShaderNodeGroup` unwrapping).
- **Runtime & Performance:** Off-main-thread Web Worker parsing with zero-copy Transferables, automatic `InstancedMesh` deduplication, 9 live feature toggles, performance presets, adaptive DPR, offscreen/tab pausing, `debugHUD`, and full `.dispose()`.

### Tier 2 — Partial / Fallback
- **Compression:** Uncompressed (`BLENDER`), Gzip (`1F 8B` via native `DecompressionStream` / `fflate`), and Zstandard (`28 B5 2F FD` via built-in `fzstd` or pluggable `decompressZstd` hook). Unknown streams or unsupported header format versions throw typed `PlugBlendCompressionError` / `PlugBlendHeaderError` with actionable hints.
- **Packed Textures & External Files:** Embedded `PackedFile` PNG/JPEG/WebP/HDR/EXR images decode natively; missing external relative texture paths emit structured `MISSING_EXTERNAL_TEXTURE` warnings and fall back cleanly to material base colors.
- **Animations & Modifiers:** Object TRS, bone pose channels, and shape-key F-Curves (legacy `bAction` & Blender 4.4–5.0 Slotted Actions) plus core pure-TS `Mirror`, `Array`, `Solidify`, `Subsurf`, and `Displace` modifiers; unsupported modifiers (e.g. `Bevel`, `Boolean`, `WeightedNormal`) log clear `UNAPPLIED_MODIFIER` warnings and render base geometry cleanly.
- **World & Compositor:** Solid world backgrounds, packed HDRI/EXR, Nishita Sky, `AgX`/`Filmic`/`Neutral`/`Standard` tone mapping, and basic Glare/DoF/ColorBalance post-processing with studio fallback when disabled or absent.

### Roadmap — Extension Hooks Ready (`src/extensions/`)
- **Full Arbitrary Cycles/EEVEE Shader Node Graphs:** Extensible via `MaterialNodeTranslator` (core includes baseline WebGL GLSL / WebGPU TSL procedural subsets).
- **Complex Modifiers (Boolean, Bevel, Cloth/Fluid Simulation Bake):** Extensible via `ModifierEvaluator`.
- **Advanced Rigging, Drivers, NLA Blending & Full IK Solvers:** Extensible via `AnimationRigAdapter`.
- **ACES / Wide-Gamut LUTs & Custom Volumetric World Shaders:** Extensible via `WorldEnvironmentAdapter`.
- **Full Procedural Geometry Nodes Evaluation:** Extensible via `GeometryNodeHook` (core handles basic point-distribution instancing and preserves base mesh otherwise).

---

## Documentation & AI Agent Manuals

Both human developers and AI coding agents get full documentation bundled directly inside the npm package (`node_modules/plugblend/`):

- **[Developer Guide (`docs/DEVELOPER_GUIDE.md`)](./docs/DEVELOPER_GUIDE.md)** — Bundler setup (Vite/Next.js/Webpack), React/R3F integration, escape hatches, Custom Properties, performance tuning, error handling, extension plugins, and Blender artist checklist.
- **[AI Agent Manual (`docs/AI_AGENT_MANUAL.md`)](./docs/AI_AGENT_MANUAL.md)** — Decision trees, non-negotiable rules, verified framework templates, and troubleshooting table for coding agents (Antigravity, Cursor, Claude Code, Copilot, Windsurf).
- **[`llms.txt`](./llms.txt)** — Compact LLM-ready API index and copy-paste reference shipped at the package root.

---

## Running Local Examples & Tests

```bash
npm test              # Build ESM + CJS + worker + .d.ts and run full integration test suite
npm run typecheck     # Strict TypeScript check across library + all 3 examples
npm run dev           # Interactive drag-and-drop Playground (http://localhost:5173)
npm run dev:quickstart # Minimal 5-line PlugBlendScene quickstart (http://localhost:5174)
npm run dev:three     # Pure Three.js BlendLoader example (http://localhost:5175)
```

---

## License

MIT © PlugBlend Contributors — see [LICENSE](./LICENSE).
