<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/logo-wordmark-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/logo-wordmark-light.png" />
    <img alt="PlugBlend — Native .blend for JavaScript, Zero GLB" src="./assets/logo-wordmark-dark.png" width="380" />
  </picture>
</p>

<p align="center">
  <strong>A JavaScript/TypeScript library &amp; framework for loading and rendering native Blender (<code>.blend</code>) files directly in websites.</strong><br/>
  Build interactive 3D websites and cinematic scroll-driven web experiences straight from Blender — zero GLB export, zero Blender binary.
</p>

<p align="center">
  <a href="https://www.npmjs.com/package/plugblend"><img src="https://img.shields.io/npm/v/plugblend?style=flat-square&logo=npm&logoColor=white&label=npm&color=cb3837&labelColor=121318" alt="npm version" /></a>
  <a href="https://www.npmjs.com/package/plugblend"><img src="https://img.shields.io/npm/dm/plugblend?style=flat-square&logo=npm&logoColor=white&label=downloads&color=ea7600&labelColor=121318" alt="npm downloads" /></a>
  <a href="https://github.com/HighlyK/plugblend/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/HighlyK/plugblend/ci.yml?style=flat-square&logo=github&label=CI&labelColor=121318" alt="CI" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-f7df1e?style=flat-square&labelColor=121318" alt="MIT License" /></a>
</p>

<p align="center">
  <a href="https://highlyk.github.io/plugblend/"><strong>Live Demo &amp; Drop-In Tester</strong></a> &nbsp;·&nbsp;
  <a href="./docs/DEVELOPER_GUIDE.md"><strong>Developer Guide</strong></a> &nbsp;·&nbsp;
  <a href="./docs/AI_AGENT_MANUAL.md"><strong>AI Agent Manual</strong></a> &nbsp;·&nbsp;
  <a href="./llms.txt"><strong>llms.txt</strong></a>
</p>

<p align="center">
  <a href="https://highlyk.github.io/plugblend/">
    <img src="./assets/preview.png" alt="PlugBlend live showcase rendering a 1.73M-triangle Blender 5.0 Bugatti Tourbillon natively in the browser" width="100%" />
  </a>
  <sub><em>A 1.73M-triangle Blender 5.0 Zstd <code>.blend</code> parsed directly in a Web Worker — zero <code>.glb</code> conversion. <a href="https://highlyk.github.io/plugblend/">Try it live or drop your own <code>.blend</code> file →</a></em></sub>
</p>

---

## Why PlugBlend?

If you build 3D websites with Blender and Three.js, you know the loop: tweak a bevel or paint roughness in Blender, wait for **File → Export → glTF 2.0**, overwrite `model.glb`, refresh the browser, notice your custom properties or camera settings didn't survive, and do it thirty more times before lunch.

**PlugBlend skips the export pipeline entirely.** It reads Blender's binary `DNA1` (SDNA) struct table right inside a browser Web Worker (or Node.js) and streams geometry, Principled BSDF materials, packed textures, lights, cameras, animations, and custom properties directly into GPU buffers via zero-copy `ArrayBuffer` transfers.

| Traditional glTF / GLB Workflow | With PlugBlend |
| :--- | :--- |
| Re-export `.glb` every time you edit in Blender | Hit **`Ctrl+S`** in Blender — Vite reloads your scene |
| Extra build scripts or headless Blender servers | Pure TypeScript in the browser (no Blender CLI needed) |
| Custom properties, modifiers & camera DoF get lost | Reads Blender `DNA1` structs, `ID.properties`, AgX/Filmic & modifiers natively |
| Heavy main-thread parsing stalls page load | Off-main-thread **Web Worker** + auto `InstancedMesh` batching + adaptive DPR |

---

## Quick Start (30 Seconds)

### 1. Install
```bash
npm install plugblend three
```

### 2. Add the Vite plugin (`vite.config.ts`)
```ts
import { defineConfig } from 'vite';
import { plugblend } from 'plugblend/vite';

export default defineConfig({
  plugins: [plugblend()],
});
```
*(Optional for TypeScript: add `/// <reference types="plugblend/client" />` in `src/vite-env.d.ts`.)*

### 3. Render any `.blend` file in 5 lines
```ts
import { PlugBlendScene } from 'plugblend';
import sceneUrl from './scene.blend';

const scene = new PlugBlendScene('#viewer', {
  features: { debugHUD: true },
  performance: { preset: 'auto' },
});
await scene.load(sceneUrl);
```

That's it — you get automatic camera framing, studio fallback lighting if your `.blend` has no lights, sRGB + AgX/Filmic tone mapping, damped orbit controls, responsive resizing, and off-screen pausing out of the box.

---

## Use It Your Way (Modular Entry Points)

PlugBlend is tree-shakeable (`"sideEffects": false`) and split into clean subpaths so it fits whatever stack you already use:

### Pure Three.js / React Three Fiber (`plugblend/three`)
Already have a Three.js scene? Use `BlendLoader` (`extends THREE.Loader`) — `three` is strictly a `peerDependency` and never bundled:

```ts
import { BlendLoader } from 'plugblend/three';

const loader = new BlendLoader();
const { scene, animations, cameras, lights, dispose } = await loader.loadAsync('/models/scene.blend');

threeScene.add(scene);

// When unmounting:
dispose();
loader.dispose();
```

### Engine-Agnostic Core (`plugblend/core` — Zero Three.js)
Building with **Babylon.js, PlayCanvas, raw WebGPU**, or inspecting `.blend` files in **Node.js**? `plugblend/core` has zero Three.js imports and returns plain typed arrays (`Float32Array`, `Uint16Array`/`Uint32Array`) + metadata:

```ts
import { parseBlend } from 'plugblend/core';

const buffer = await fetch('/models/scene.blend').then((r) => r.arrayBuffer());
const parsed = await parseBlend(buffer, { evaluateModifiers: true });

console.log(parsed.header, parsed.meshes, parsed.materials, parsed.scenes[0].nodes);
```

### Escape Hatches & Live Customization
`PlugBlendScene` never traps you inside a black box. Drop down to raw Three.js or wire up GSAP / Lenis whenever you want:

```ts
// Direct Three.js access
scene.scene.add(myCustomMesh);
const wheel = scene.getObject('Wheel_FL');
console.log(wheel?.userData.customProperties); // Blender ID.properties

// Tweak Blender PBR materials live
scene.setMaterial('CarPaint', { color: '#1d4ed8', metalness: 0.85, roughness: 0.16, clearcoat: 1.0 });

// Hook into every frame (GSAP, Lenis, custom shaders)
const stop = scene.onFrame(({ delta, camera, metrics }) => {
  if (wheel) wheel.rotation.x += delta * 2;
});

// Toggle subsystems or performance presets at runtime
scene.toggle('shadows', false);
scene.setPerformance({ preset: 'medium', renderMode: 'on-demand', autoScaleDPR: true });

// Clean SPA teardown (frees GPU buffers, textures, Worker & listeners)
stop();
scene.dispose();
```

---

## Feature Toggles & Performance Controls

### Runtime Toggles (`scene.toggle(feature, bool)`)
Turn subsystems on or off at init or live at runtime without restarting the render loop:

| Feature | Default | What it controls |
| :--- | :---: | :--- |
| `lighting` | `true` | Blender lights, studio fallback rig & IBL environment |
| `shadows` | `true` | Shadow map rendering and mesh cast/receive flags |
| `postProcessing` | `false` | Blender Compositor (Glare, Color Balance, Lens Distortion) & Camera DoF |
| `animations` | `true` | `THREE.AnimationMixer` playback (legacy & Blender 4.4–5.0 Slotted Actions) & Geometry Nodes `SceneTime` timelines |
| `scrollSync` | `false` | Scroll-driven animation scrubbing & Blender Curve camera rails |
| `physics` | `true` | Mantaflow/Elbeem Liquid FLIP/APIC solver, Geometry Nodes Simulation Zones, rigid-body preview & baked `PointCache` playback |
| `orbitControls` | `true` | Damped orbit, pan, and zoom camera interaction |
| `autoResize` | `true` | Throttled `ResizeObserver` canvas sizing |
| `debugHUD` | `false` | Live overlay for FPS, frame/render ms, DPR, draw calls, tris & GPU memory |

### Performance Presets (`scene.setPerformance(...)`)
- **Presets:** `'auto'` (hardware-profiled), `'low'`, `'medium'`, `'high'`, `'ultra'`
- **Granular controls:** `maxPixelRatio`, `antialias`, `shadowQuality` (`'off' | 'low' | 'medium' | 'high'`), `targetFPS`, `powerPreference`, `useWorker`, `pauseWhenOffscreen` (`IntersectionObserver` + `visibilitychange`), `autoScaleDPR` (adaptive frame-budget scaling), `renderMode` (`'continuous' | 'on-demand'`), and automatic `InstancedMesh` batching.

---

## Extension Hooks (`plugblend/extensions`)

Need custom Blender features without forking the parser? PlugBlend ships 5 typed plugin contracts:

- `MaterialNodeTranslator` — custom shader-node graphs beyond Principled BSDF
- `ModifierEvaluator` — custom modifier mesh evaluators (e.g. Bevel, Boolean)
- `AnimationRigAdapter` — custom keyframe interpolation, IK solvers, or shape-key rigs
- `WorldEnvironmentAdapter` — custom HDRI/sky domes or wide-gamut LUTs
- `GeometryNodeHook` — procedural or cached Geometry Nodes evaluation

```ts
import { registerMaterialNodeTranslator } from 'plugblend/extensions';

registerMaterialNodeTranslator({
  id: 'toon-override',
  canTranslate: ({ material }) => material.name.startsWith('Toon_'),
  translate: () => ({ handled: true, materialPatch: { roughnessFactor: 0.9, metallicFactor: 0 } }),
});
```

---

## Compatibility Matrix

PlugBlend resolves Blender structs dynamically from each file's embedded `DNA1` schema (tested across Blender 2.7x through **5.3+**, including official 321 MB / 1.73 GB production splash scenes). Here is an honest look at what works today and where fallbacks apply:

### Supported
- **Geometry & Large Files (300 MB+ / 1.7 GB+):** Legacy `MVert`/`MLoop`/`MPoly`, Blender 3.6–4.x `CustomDataLayer` SoA, Blender 5.0–5.3 `AttributeStorage` + per-ID `DATA` scoping, and paged **Seekable Zstd** virtual streaming (`SeekableZstdByteSource` with 64 MB LRU frame cache).
- **Scene Graph:** Topological world-matrix resolution (`M_parent * M_bone? * parentinv * TRS` even when `obmat` is omitted in Blender 5.2+), Collections, Collection Instances, visibility/render flags, and **Custom Properties** (`ID.properties` → `userData.customProperties`).
- **Liquid & Fluid Simulations (`FluidSolver`, `SurfaceNetsMesher` & `FluidController`):** Pure-TS dynamic `DNA1` parser for Mantaflow (`FluidModifierData`, Blender 2.82–5.3+) and legacy Elbeem (`FluidsimModifierData`, Blender 2.7x) domains, flows (`GEOMETRY`, `INFLOW` with animated `use_inflow`/`velocity_coord` F-Curves, `OUTFLOW`), and solid `EFFECTOR` obstacles. Executes a real-time 3D staggered MAC-grid **APIC & FLIP** solver (live switchable via `scene.setFluidSolver('APIC' | 'FLIP')`) with density-drift volume preservation, 6-sided border collisions, watertight Taubin-smoothed 3D Surface Nets meshing, secondary splash droplets, and native Blender liquid materials (`ShaderNodeEeveeSpecular`, Principled BSDF, physical Glass/Water).
- **Geometry Nodes VM & Physics (`GeoNodesVM` & `GeoNodesController`):** Pure-TS dynamic `DNA1` Geometry Nodes IR extractor + runtime VM executing **Repeat Zones**, live fixed-timestep **Simulation Zones** (with external `ObjectInfo` controllers & `scene.impulseSimulation()`), `CollectionInfo` (recursive Collection Instances, `Separate Children`, `Reset Children`), `DistributePointsOnFaces` (`RANDOM` + `POISSON` disk sampling with vertex-group masks), `PointsToVolume` + `VolumeToMesh` (watertight Surface Nets), `DeleteGeometry`, `IsViewport`, `RandomValue`, `RotateEuler`, `SceneTime` animations + `FloatCurve`, `CurveToMesh` sweeps + `Fill Caps` + trailing `BevelModifierData` cap fillets, `MeshGrid`/`MeshCircle`/`MeshCone`/`MeshCylinder`/`MeshLine`, `CaptureAttribute`/`StoreNamedAttribute`/`GroupOutput` custom attributes bridged directly into procedural GLSL shaders, `SampleNearest`/`SampleIndex`, `InstanceOnPoints` (`Pick Instance` / zero-clone GPU `InstancedMesh` batching), `JoinGeometry`, `SubdivisionSurface`, and recursive `GeometryNodeGroup` calls.
- **Hair & Fur Curves (`CV`, Blender 3.3–5.3+):** Pure-TS `Curves`/`CurvesGeometry` parser (`AttributeStorage` + `CustomDataLayer`) with native Hair Asset modifier evaluation (`Set Hair Curve Profile`, `Interpolate Hair Curves`, `Trim Hair Curves`, `Clump`, `Curl`, `Frizz`, `Noise`, and posed LBS `Surface Deform`), 3D rest-space vertex-group density masks, UV projection fallback, and tapered 3D ribbon tessellation with `hair_intercept`/`hair_random`/`hair_length` shader attributes.
- **Character Rigging, Skinning & Animations:** Full `bArmature` / `Bone` hierarchies with evaluated `bPoseChannel.pose_mat` poses, REST `inverseBindMatrices`, and per-mesh compact GPU skeletons (verified on Blender 5.2's 1,035-bone Rigify splash and Blender Studio's 2,166-bone CloudRig `rain_v3.4.blend`), `Mesh.vertex_group_names` + lossless `MDeformVert` skinning preserved across `Mirror` (`.L`/`.R` flip), `Solidify`, `Mask`, and `Subsurf`, non-zero rest `Shape Keys`, legacy + Blender 4.4–5.3 Slotted Action F-Curves, and standalone `AC` facial/pose library actions.
- **Materials & Procedural Shaders:** Principled BSDF, `ShaderNodeBsdfHairPrincipled` (Chiang melanin/pigment + `ShaderNodeHairInfo`), EEVEE Specular BSDF (`ShaderNodeEeveeSpecular`), single-pass Fresnel clearcoat `Glass BSDF` / `Refraction BSDF` (cornea/glass without 2× transmission render passes), `Translucent BSDF`, `Subsurface Scattering`, nested `ShaderNodeGroup` chaining, Volume-only hiding, and SSA-memoized GLSL shader compilation with exact Cycles `rgb_to_hsv`/`hsv_to_rgb` & `MixRGB` blend modes (`Math` 0..40, `VectorMath` 0..27, `VectorRotate`, `RGBCurve`, `VertexColor` / Blender 5.0+ `AttributeStorage` Color Attributes, `Gradient`, `Checker`, `Noise` 1D–4D/`WhiteNoise`/`Wave`/`Voronoi`, `ColorRamp`, `MapRange`, `Mapping` socket overrides, `Mix`/`MixRGB`, `HueSaturation`, `Invert`, `BrightContrast`, `ObjectInfo`, `NewGeometry.Backfacing` auto-DoubleSide, and generic `ShaderNodeAttribute` bridging).
- **Textures & UDIMs:** Embedded `PackedFile` **PNG, JPEG, WebP, TIFF (pure-TS 8/16-bit decoder including `Displace` height maps), HDR, OpenEXR**, and **multi-tile Blender UDIM textures (`1001`, `1002`, `1003`, ...)** composited into GPU atlases with proper `sRGB` vs `Non-Color` color spaces and automatic `maxTextureSize` downscaling.
- **Cameras, Lights & World:** Perspective/Orthographic cameras (focal length, sensor fit, clip planes, DoF) + Point, Spot, Sun, and Area (`RectAreaLight`) lights + Nishita Sky (`ShaderNodeTexSky`) PMREM & directional solar lighting + Blender `AgX`/`ACES 1.3`/`Filmic` color management.
- **Performance & Runtime:** Off-main-thread Web Worker + zero-copy Transferables, **view-dependent frustum streaming** (`StreamingManager`), **lossless close-up `THREE.LOD`** (`MeshSimplifier`), auto-instancing with global triangle budgets, Vite plugin + `.blend` HMR, 9 live toggles, performance presets, adaptive DPR, and strict `.dispose()`.

### Partial / Graceful Fallback
- **Compression:** Uncompressed (`BLENDER`), Gzip (`DecompressionStream` / `fflate`), and Zstandard / Seekable Zstandard (`fzstd` or pluggable `decompressZstd` hook). Invalid/unsupported files throw typed `PlugBlendError` subclasses with hints instead of corrupting buffers.
- **External Textures:** Un-packed external file paths log `MISSING_EXTERNAL_TEXTURE` warnings and keep base PBR colors intact.
- **Modifiers, Physics & Animations:** Evaluates `Mirror` (with `.L`/`.R` vertex group flipping), `Array`, `Solidify`, `Subsurf`, `Displace`, `SimpleDeform`, `Smooth`, `CorrectiveSmooth`, `WeightVGMix`, `Mask`, `Lattice`, `Weld`, `WeightedNormal`, `ParticleSystem` surface scattering, live Geometry Nodes Repeat Zones / Simulation Zones / Collection Scattering / Points-to-Volume / Cloth Dynamics + Tearing, and legacy + Blender 4.4–5.3 Slotted Action F-Curves. Unsupported destructive modifiers (e.g. `Boolean`, standalone `Bevel`) or unimplemented Geometry Nodes operators preserve base geometry cleanly and report grouped diagnostics.

### Roadmap (Extension Hooks Ready)
- Arbitrary Cycles/EEVEE shader node graphs (`MaterialNodeTranslator`)
- Complex destructive modifiers & simulation bakes (`ModifierEvaluator`)
- Full skeletal IK solvers, drivers & NLA blending (`AnimationRigAdapter`)
- Full procedural Geometry Nodes graphs (`GeometryNodeHook`)

---

## Documentation & Examples

Full docs ship right inside the npm package (`node_modules/plugblend/`) for both developers and AI coding assistants:

- **[Developer Guide](./docs/DEVELOPER_GUIDE.md)** — Vite/Next.js/Webpack setup, React & R3F patterns, escape hatches, Custom Properties, performance tuning, extensions, and Blender artist prep checklist.
- **[AI Agent Manual](./docs/AI_AGENT_MANUAL.md)** — Decision trees, verified templates, and troubleshooting for Antigravity, Cursor, Claude Code, Copilot, and Windsurf.
- **[`llms.txt`](./llms.txt)** — Concise LLM context index at the package root.
- **Examples in [`examples/`](./examples/):**
  - [`examples/quickstart`](./examples/quickstart/) — Minimal 5-line embed (`npm run dev:quickstart`)
  - [`examples/three-loader`](./examples/three-loader/) — Standalone Three.js `BlendLoader` (`npm run dev:three`)
  - [`examples/playground`](./examples/playground/) — Interactive showcase & drag-and-drop `.blend` testbench (`npm run dev`)

---

## Contributing & Community

Found a `.blend` file that renders weirdly, or want to build a modifier/shader extension? Check out [CONTRIBUTING.md](./CONTRIBUTING.md) or [open an issue](https://github.com/HighlyK/plugblend/issues) with your Blender version and test asset.

If PlugBlend saved you from exporting your 100th `.glb` file today, consider giving the repo a **Star** so other Blender and Three.js devs can find it!

---

## License

MIT © [BhoneMinThantZ](./LICENSE) — see [LICENSE](./LICENSE).
