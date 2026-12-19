<p align="left">
  <img src="../assets/logo-64.png" alt="PlugBlend Logo" width="44" align="absmiddle" />
  &nbsp;<strong>PlugBlend — Developer Guide</strong>
</p>

# PlugBlend Developer Guide

Complete practical manual for integrating **PlugBlend** (`plugblend` v1.0) into production web applications, Vite sites, Three.js / React Three Fiber projects, and custom 3D engines.

---

## Table of Contents
1. [Choosing the Right Entry Point](#1-choosing-the-right-entry-point)
2. [Installation & Bundler Setup (Vite, TypeScript, Next.js)](#2-installation--bundler-setup)
3. [Drop-In Viewer (`PlugBlendScene`)](#3-drop-in-viewer-plugblendscene)
4. [Escape Hatches & Third-Party Libraries (GSAP, Lenis, React)](#4-escape-hatches--third-party-libraries)
5. [Pure Three.js & React Three Fiber (`plugblend/three`)](#5-pure-threejs--react-three-fiber)
6. [Engine-Agnostic Core (`plugblend/core`)](#6-engine-agnostic-core)
7. [Performance Tuning & Memory Management](#7-performance-tuning--memory-management)
8. [Blender Custom Properties (`ID.properties`)](#8-blender-custom-properties)
9. [Error Handling & Custom Decompressors](#9-error-handling--custom-decompressors)
10. [Writing Extension Plugins (`plugblend/extensions`)](#10-writing-extension-plugins)
11. [Blender Artist Checklist for Best Web Results](#11-blender-artist-checklist)

---

## 1. Choosing the Right Entry Point

PlugBlend ships with `"sideEffects": false` and cleanly separated subpath exports so you only pay for what you use:

| Import Path | Use When | Requires `three`? |
| :--- | :--- | :---: |
| `plugblend` | You want a drop-in 3D canvas (`PlugBlendScene`) with defaults, orbit, auto-resize, 9 feature toggles, performance presets, and HUD. | Yes (peer) |
| `plugblend/three` | You already own a Three.js or React Three Fiber scene and want `BlendLoader` (`extends THREE.Loader`). | Yes (peer) |
| `plugblend/core` | You use Babylon.js, PlayCanvas, raw WebGPU/WebGL, or Node.js scripts and want plain typed-array scene data. | **No** |
| `plugblend/vite` | You build with Vite and want zero-config `.blend` imports, Web Worker bundling, and live `Ctrl+S` HMR. | No |
| `plugblend/extensions` | You want to register custom shader, modifier, rig, world, or Geometry Nodes plugins. | No |

---

## 2. Installation & Bundler Setup

### Vite (Recommended)
```bash
npm install plugblend three
```

Add `plugblend()` to `vite.config.ts`:
```ts
import { defineConfig } from 'vite';
import { plugblend } from 'plugblend/vite';

export default defineConfig({
  plugins: [plugblend()],
});
```

Add TypeScript support in `src/vite-env.d.ts`:
```ts
/// <reference types="vite/client" />
/// <reference types="plugblend/client" />
```

Now you can import `.blend` files directly in TypeScript/JavaScript:
```ts
import carUrl from './assets/car.blend';
// or load from `public/`:
// const carUrl = '/models/car.blend';
```

> **Why `plugblend()` matters in Vite:** It sets `assetsInclude: ['**/*.blend']`, `worker: { format: 'es' }`, excludes `plugblend` from Vite's dev `optimizeDeps` pre-bundler (so `new Worker(new URL('./worker.js', import.meta.url))` resolves cleanly in both `vite dev` and `vite build`), and enables live hot-reloading whenever you save in Blender.

### Webpack 5 / Next.js
Webpack 5 natively recognizes `new Worker(new URL('./worker.js', import.meta.url))`. Serve `.blend` files from `public/` (e.g. `'/models/scene.blend'`) and load them inside a Client Component (`'use client'`).

---

## 3. Drop-In Viewer (`PlugBlendScene`)

```ts
import { PlugBlendScene } from 'plugblend';
import sceneUrl from './scene.blend';

const scene = new PlugBlendScene('#viewer', {
  features: {
    lighting: true,
    shadows: true,
    orbitControls: true,
    autoResize: true,
    debugHUD: false,
  },
  performance: {
    preset: 'auto',
    autoScaleDPR: true,
    pauseWhenOffscreen: true,
  },
  worldMode: 'studio', // 'studio' | 'blender'
  backgroundColor: '#0b0c0f',
});

const asset = await scene.load(sceneUrl, {
  onProgress: (ev) => console.log(`${ev.stage}: ${Math.round(ev.progress * 100)}%`),
});
```

### Supported Input Sources for `scene.load(source)`
- Static URL string (`'/models/scene.blend'` or Vite `import url from './scene.blend'`)
- `URL` instance
- `File` (from `<input type="file">` or drag-and-drop `dataTransfer.files[0]`)
- `Blob`
- `ArrayBuffer` or `Uint8Array`

### Runtime Customization
```ts
// Toggle any of the 9 subsystems live without recreating the canvas
scene.toggle('shadows', false);
scene.toggle('postProcessing', true);
scene.toggle('debugHUD', true);

// Switch performance presets or granular knobs live
scene.setPerformance('medium');
scene.setPerformance({ maxPixelRatio: 1.5, targetFPS: 60, shadowQuality: 'low' });

// Update Blender PBR material properties by name
scene.setMaterial('CarPaint', {
  color: '#1d4ed8',
  metalness: 0.85,
  roughness: 0.16,
  clearcoat: 1.0,
});

// Switch camera ('orbit', Blender camera name, index, or custom THREE.Camera)
scene.setCamera('Camera.001');
scene.frameScene();

// Control extracted Blender animations (legacy bAction + Blender 4.4–5.0 Slotted Actions)
scene.playAnimation(0);
scene.seekAnimation(1.25);
scene.pauseAnimations();
```

---

## 4. Escape Hatches & Third-Party Libraries

`PlugBlendScene` exposes direct Three.js handles so you never hit a ceiling:

- `scene.scene` — underlying `THREE.Scene`
- `scene.camera` — currently active `THREE.Camera`
- `scene.renderer` — underlying `THREE.WebGLRenderer`
- `scene.getObject(name)` — case-insensitive lookup of any Blender object (`THREE.Object3D`)
- `scene.onFrame(cb)` — per-frame hook receiving `{ delta, elapsed, frameIntervalMs, scene, camera, renderer, metrics }` (returns an unsubscribe function)

### Example: React Component with Strict Cleanup
```tsx
import { useEffect, useRef } from 'react';
import { PlugBlendScene } from 'plugblend';
import modelUrl from './hero.blend';

export function BlendHero() {
  const hostRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!hostRef.current) return;
    const viewer = new PlugBlendScene(hostRef.current, {
      performance: { preset: 'auto', pauseWhenOffscreen: true },
    });

    const stopFrame = viewer.onFrame(({ delta }) => {
      const wheel = viewer.getObject('Wheel_FL');
      if (wheel) wheel.rotation.x += delta * 2;
    });

    void viewer.load(modelUrl);

    return () => {
      stopFrame();
      viewer.dispose(); // Releases GPU geometries, textures, materials, Worker & observers
    };
  }, []);

  return <div ref={hostRef} style={{ width: '100%', height: '70vh' }} />;
}
```

### Example: Scroll-Driven Showcase (`scrollSync` or GSAP ScrollTrigger)
```ts
// Built-in scroll sync (scrubs Blender animations & Blender Curve camera rails):
scene.setScrollSync({
  target: window,
  damping: 8,
  triggers: [
    { id: 'hero-close', start: 0.25, end: 0.6, onEnter: () => scene.setShading('pbr') },
  ],
});
scene.toggle('scrollSync', true);
```

---

## 5. Pure Three.js & React Three Fiber (`plugblend/three`)

`BlendLoader` extends `THREE.Loader` and works directly with `THREE.LoadingManager` and React Three Fiber's `useLoader`:

```ts
import * as THREE from 'three';
import { BlendLoader, applyColorManagement } from 'plugblend/three';

const loader = new BlendLoader();
const result = await loader.loadAsync('/models/scene.blend');

threeScene.add(result.scene);
applyColorManagement(
  renderer,
  result.parsed.scenes[result.parsed.activeSceneIndex].colorManagement,
);

// Dispose GPU resources & Worker when done
result.dispose();
loader.dispose();
```

---

## 6. Engine-Agnostic Core (`plugblend/core`)

Zero Three.js imports. Works in browsers, Web Workers, Node.js, Bun, and Deno:

```ts
import { parseBlend, BlendWorkerParser } from 'plugblend/core';

// In Node.js or main thread:
const parsed = await parseBlend(uint8Array, {
  evaluateModifiers: true,
  includeAnimations: true,
});

for (const mesh of parsed.meshes) {
  for (const prim of mesh.primitives) {
    // Ready for WebGPU / Babylon.js / PlayCanvas buffers:
    // prim.positions (Float32Array), prim.normals (Float32Array),
    // prim.uvs (Float32Array | null), prim.indices (Uint16Array | Uint32Array)
  }
}

// In browser off-main-thread Web Worker:
const worker = new BlendWorkerParser({ useWorker: true });
const ast = await worker.load('/models/scene.blend');
worker.dispose();
```

---

## 7. Performance Tuning & Memory Management

- **Static Product Viewer (Near-0% Idle GPU Usage):**
  ```ts
  const scene = new PlugBlendScene('#viewer', {
    performance: { preset: 'high', renderMode: 'on-demand', pauseWhenOffscreen: true },
  });
  ```
  In `'on-demand'` mode, the render loop stops spinning `requestAnimationFrame` when idle and wakes immediately on orbit interaction, resize, or `scene.requestRender()`.
- **Mobile / Embedded Hero:** Use `preset: 'auto'` (default) with `autoScaleDPR: true`. If rolling EMA frame times exceed budget, DPR steps down automatically and recovers when load drops.
- **Auto-Instancing:** Identical static meshes sharing geometry + materials are automatically collapsed into `THREE.InstancedMesh` batches (`autoInstance: true`, `autoInstanceThreshold: 2`).
- **Disposal:** Always invoke `scene.dispose()` (or `result.dispose()` + `loader.dispose()`) on route transitions to prevent WebGL context and Worker leaks.

---

## 8. Blender Custom Properties

PlugBlend decodes Blender `IDProperty` trees (`ID.properties`) across Objects and Scenes — supporting strings, ints, floats, doubles, booleans, arrays, nested groups, and ID references:

- In `plugblend/core`: `node.customProperties` and `sceneDescriptor.customProperties`
- In `plugblend/three` & `PlugBlendScene`: `object.userData.customProperties`

Great for driving web interactivity directly from Blender (e.g., hotspot IDs, product SKUs, click actions, physics metadata).

---

## 9. Error Handling & Custom Decompressors

PlugBlend throws typed errors instead of failing silently with corrupt buffers:

```ts
import {
  PlugBlendError,
  PlugBlendCompressionError,
  PlugBlendHeaderError,
} from 'plugblend';

try {
  await scene.load('/models/scene.blend');
} catch (err) {
  if (err instanceof PlugBlendCompressionError) {
    console.error(err.code, err.detectedFormat, err.hint);
  } else if (err instanceof PlugBlendHeaderError) {
    console.error(err.code, err.formatVersion, err.hint);
  } else if (err instanceof PlugBlendError) {
    console.error(err.code, err.message);
  }
}
```

You can also plug in a custom WASM Zstd or Gzip decoder:
```ts
const parsed = await parseBlend(rawBytes, {
  decompressZstd: async (compressed) => myWasmZstdDecode(compressed),
});
```

---

## 10. Writing Extension Plugins (`plugblend/extensions`)

Register plugins on the default registry or an isolated `new PlugBlendExtensionRegistry()`:

```ts
import {
  PlugBlendExtensionRegistry,
  registerMaterialNodeTranslator,
  registerModifierEvaluator,
} from 'plugblend/extensions';

const unsub = registerMaterialNodeTranslator({
  id: 'my-matcap-override',
  priority: 10,
  canTranslate: ({ material }) => material.name.startsWith('UI_'),
  translate: () => ({
    handled: true,
    materialPatch: { roughnessFactor: 1.0, metallicFactor: 0.0 },
  }),
});

// Clean up later if needed
unsub();
```

> **Note on Web Workers:** When no parse-time extensions are registered (default), `BlendWorkerParser` runs completely off-main-thread in a Web Worker. When a JS parse-time extension (`MaterialNodeTranslator`, `ModifierEvaluator`, `AnimationRigAdapter`, `GeometryNodeHook`) is registered, PlugBlend automatically runs parsing on the main thread so your JavaScript hooks execute seamlessly.

---

## 11. Blender Artist Checklist

To make `.blend` files load fast and look accurate on the web:
1. **Pack External Textures:** In Blender go to **File → External Data → Pack Resources** before saving so textures live inside the `.blend` file.
2. **Enable Compression:** Save with Blender's built-in Zstandard compression checked (**Save As → gear icon → Compress**) to cut file size by 50–70%.
3. **Apply Heavy Modifiers:** PlugBlend evaluates `Mirror`, `Array`, `Solidify`, `Subsurf`, and `Displace` in pure TypeScript, while `Bevel`, `Boolean`, and `WeightedNormal` fall back to base geometry (logged in `parsed.warnings`). Apply destructive modifiers or bake complex Geometry Nodes before shipping.
4. **Use Principled BSDF:** Connect textures cleanly into Principled BSDF (`Base Color`, `Metallic`, `Roughness`, `Normal`, `Emission`, `Transmission`, `Coat`) or inside a `ShaderNodeGroup` wrapping Principled BSDF.
5. **Keep Triangle Budgets Reasonable:** Target `< 300K` tris for mobile-friendly interactive pages; enable `performance: { preset: 'auto', autoScaleDPR: true }` for heavy showcase assets.
