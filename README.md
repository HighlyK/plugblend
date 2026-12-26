<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/logo-wordmark-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/logo-wordmark-light.png" />
    <img alt="PlugBlend — Load Native Blender .blend Files in JavaScript & Three.js, Zero GLB" src="./assets/logo-wordmark-dark.png" width="380" />
  </picture>
</p>

<h1 align="center">PlugBlend — Load Native Blender (<code>.blend</code>) Files Directly in the Browser</h1>

<p align="center">
  <strong>A pure-TypeScript JavaScript library &amp; Three.js loader for rendering native Blender (<code>.blend</code>) files directly on the web.</strong><br/>
  Zero <code>.glb</code>/<code>.gltf</code> export · Zero Blender binary · Off-main-thread Web Worker · Blender 2.7x–5.3+
</p>

<p align="center">
  <a href="https://www.npmjs.com/package/plugblend"><img src="https://img.shields.io/npm/v/plugblend?style=flat-square&logo=npm&logoColor=white&label=npm&color=cb3837&labelColor=121318" alt="npm version" /></a>
  <a href="https://www.npmjs.com/package/plugblend"><img src="https://img.shields.io/npm/dm/plugblend?style=flat-square&logo=npm&logoColor=white&label=downloads&color=ea7600&labelColor=121318" alt="npm monthly downloads" /></a>
  <a href="https://github.com/HighlyK/plugblend/stargazers"><img src="https://img.shields.io/github/stars/HighlyK/plugblend?style=flat-square&logo=github&color=eab308&labelColor=121318" alt="GitHub stars" /></a>
  <a href="https://github.com/HighlyK/plugblend/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/HighlyK/plugblend/ci.yml?style=flat-square&logo=github&label=CI&labelColor=121318" alt="CI status" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-f7df1e?style=flat-square&labelColor=121318" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Blender-2.7x%E2%80%935.3%2B-e87d0d?style=flat-square&logo=blender&logoColor=white&labelColor=121318" alt="Blender 2.7x to 5.3+ support" />
</p>

<p align="center">
  <a href="https://highlyk.github.io/plugblend/"><strong>Live Interactive Playground</strong></a> &nbsp;·&nbsp;
  <a href="#quick-start-30-seconds"><strong>Quick Start</strong></a> &nbsp;·&nbsp;
  <a href="#real-blender-demo-showcase"><strong>Showcase</strong></a> &nbsp;·&nbsp;
  <a href="#use-it-your-way-threejs-react-three-fiber--engine-agnostic"><strong>Three.js &amp; R3F</strong></a> &nbsp;·&nbsp;
  <a href="./docs/DEVELOPER_GUIDE.md"><strong>Developer Guide</strong></a> &nbsp;·&nbsp;
  <a href="./docs/AI_AGENT_MANUAL.md"><strong>AI Agent Manual</strong></a> &nbsp;·&nbsp;
  <a href="./CHANGELOG.md"><strong>Changelog</strong></a>
</p>

<p align="center">
  <a href="https://highlyk.github.io/plugblend/">
    <img src="./assets/showcase/blender-52-lion-splash.png" alt="Official Blender 5.2 Lion Splash 135MB .blend file rendered natively in WebGL with Hair Curves, Rigify pose, and Nishita Sky via PlugBlend" width="100%" />
  </a>
  <sub><em><strong>Official Blender 5.2 Lion Splash (135 MB raw <code>.blend</code>)</strong> — 9 native Hair Curve (<code>CV</code>) fur, mane &amp; whisker systems, Rigify character pose, and Nishita Sky parsed straight from binary in a browser Web Worker. <strong>Zero <code>.glb</code> conversion.</strong> <a href="https://highlyk.github.io/plugblend/">Open the live playground or drop your own <code>.blend</code> file →</a></em></sub>
</p>

---

## Real Blender Demo Showcase

Every screenshot below is an **unedited live WebGL browser capture** rendered directly from raw `.blend` files through `plugblend@1.1.0` — **no `.glb`/`.gltf` export** and **no headless Blender binary**:

<table>
  <tr>
    <td width="50%">
      <img src="./assets/showcase/bugatti-tourbillon.png" alt="Bugatti Tourbillon Blender 5.0 Zstd 1.73M triangles rendered directly in Three.js via PlugBlend" width="100%" /><br/>
      <strong>Bugatti Tourbillon (<code>scene.blend</code> · Blender 5.0 Zstd)</strong><br/>
      <sub>1.73M triangles, Principled BSDF clearcoat &amp; metallic shaders, AgX color management, animated timeline — live in the <a href="https://highlyk.github.io/plugblend/">online playground</a>.</sub>
    </td>
    <td width="50%">
      <img src="./assets/showcase/rain-v34-character-rig.png" alt="Blender Studio Rain v3.4 2166-bone CloudRig character rendered in browser via PlugBlend" width="100%" /><br/>
      <strong>Blender Studio Rain v3.4 (<code>rain_v3.4.blend</code> · Blender 5.02)</strong><br/>
      <sub>2,166-bone CloudRig, 18 skinned meshes, 3-tile packed UDIM atlas, refractive corneas, 19 facial pose actions — <strong>0 parser warnings</strong>.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="./assets/showcase/space-fabric-cloth-tear.png" alt="Space Fabric Cloth Tear Blender 5.2 Geometry Nodes and Cloth Physics in WebGL" width="100%" /><br/>
      <strong>Space Fabric Cloth Tear (Blender 5.2 · Cloth Dynamics)</strong><br/>
      <sub>Real-time Verlet cloth stretching &amp; tearing with compiled GLSL procedural shaders, packed 4K starfield &amp; ACES 1.3 tone mapping.</sub>
    </td>
    <td width="50%">
      <img src="./assets/showcase/repeat-zone-blooming-rose.png" alt="Blender 4.0 Geometry Nodes Repeat Zone Blooming Rose executing live in browser" width="100%" /><br/>
      <strong>Blooming Rose (Blender 4.0 · GeoNodes Repeat Zone)</strong><br/>
      <sub>Pure-TS Geometry Nodes VM executing Repeat Zones &amp; live <code>SceneTime</code> bloom animation across 48 procedural petals.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="./assets/showcase/tree-leaves-moss-geonodes.png" alt="Blender Geometry Nodes Oak Tree Leaves and Moss Collection Instances and Surface Nets" width="100%" /><br/>
      <strong>Oak Tree, Leaves &amp; Moss (Blender 3.0 · GeoNodes &amp; Surface Nets)</strong><br/>
      <sub>257 recursive Collection Instances, Poisson-disk foliage scatter &amp; Points-to-Volume Surface Nets moss cushions — <strong>0 warnings</strong>.</sub>
    </td>
    <td width="50%">
      <img src="./assets/showcase/cube-diorama.png" alt="Blender 3.0 Cube Diorama with 40 modifiers and 15 packed textures rendered natively" width="100%" /><br/>
      <strong>Cube Diorama (Blender 3.0 · Modifiers &amp; Packed Textures)</strong><br/>
      <sub>40+ evaluated pure-TS modifiers (Mirror, Solidify, Subsurf, Array, Displace) with 15 packed textures &amp; native Blender world lighting.</sub>
    </td>
  </tr>
</table>

---

## Why PlugBlend?

If you build 3D websites with Blender and Three.js, you know the loop: tweak a bevel or paint roughness in Blender, wait for **File → Export → glTF 2.0**, overwrite `model.glb`, refresh the browser, discover your custom properties, hair curves, modifiers, or camera settings didn't survive, and repeat thirty times a day.

**PlugBlend eliminates the `.glb` export pipeline.** It decodes Blender's embedded binary `DNA1` (SDNA) struct table inside a browser Web Worker (or Node.js) and streams geometry, Principled BSDF materials, packed textures, volumes, lights, cameras, armatures, physics, and custom properties directly into GPU buffers via zero-copy `ArrayBuffer` transfers.

| Traditional glTF / GLB Workflow | With PlugBlend (`v1.1.0`) |
| :--- | :--- |
| Manually re-export `.glb` after every edit | Press **`Ctrl+S`** in Blender — Vite hot-reloads the `.blend` directly |
| Headless Blender servers or brittle Python build scripts | 100% pure TypeScript in the browser — zero Blender binary needed |
| Custom properties, modifiers, hair curves, volumes &amp; DoF get dropped | Reads `DNA1` structs, `ID.properties`, Hair Curves, OpenVDB Volumes, Ocean/Fluid/Cloth &amp; AgX natively |
| Heavy main-thread parsing stalls page loads | Off-main-thread **Web Worker**, Seekable Zstd paging, auto `InstancedMesh` batching &amp; adaptive DPR |

---

## Quick Start (30 Seconds)

### 1. Install
```bash
npm install plugblend three
```

### 2. Enable the Vite plugin (`vite.config.ts`)
```ts
import { defineConfig } from 'vite';
import { plugblend } from 'plugblend/vite';

export default defineConfig({
  plugins: [plugblend()],
});
```
*(Optional for TypeScript: add `/// <reference types="plugblend/client" />` in `src/vite-env.d.ts`.)*

### 3. Load and render any `.blend` file in 5 lines
```ts
import { PlugBlendScene } from 'plugblend';
import sceneUrl from './scene.blend';

const scene = new PlugBlendScene('#viewer', {
  features: { debugHUD: true },
  performance: { preset: 'auto' },
});
await scene.load(sceneUrl);
```

Out of the box you get automatic camera framing, studio fallback lighting if your `.blend` has no lights, sRGB + AgX/Filmic tone mapping, damped orbit controls, responsive `ResizeObserver` sizing, and automatic off-screen pausing.

---

## Use It Your Way (Three.js, React Three Fiber & Engine-Agnostic)

PlugBlend is tree-shakeable (`"sideEffects": false`) with cleanly separated entry points (`three` is strictly a `peerDependency` and never bundled):

### Pure Three.js (`plugblend/three`)
Use `BlendLoader` (`extends THREE.Loader`) inside any existing Three.js application:

```ts
import { BlendLoader } from 'plugblend/three';

const loader = new BlendLoader();
const { scene, animations, cameras, lights, dispose } = await loader.loadAsync('/models/scene.blend');

threeScene.add(scene);

// Clean up GPU buffers, textures, and Worker on unmount:
dispose();
loader.dispose();
```

### React Three Fiber (`@react-three/fiber`)
Load `.blend` scenes directly in React & Next.js apps using `BlendLoader` and `<primitive />`:

```tsx
import { useEffect, useState } from 'react';
import { BlendLoader, type BlendLoadResult } from 'plugblend/three';

export function BlendModel({ url }: { url: string }) {
  const [loaded, setLoaded] = useState<BlendLoadResult | null>(null);

  useEffect(() => {
    const loader = new BlendLoader();
    let active = true;

    loader.loadAsync(url).then((res) => {
      if (active) setLoaded(res);
      else res.dispose();
    });

    return () => {
      active = false;
      setLoaded((prev) => { prev?.dispose(); return null; });
      loader.dispose();
    };
  }, [url]);

  return loaded ? <primitive object={loaded.scene} /> : null;
}
```

### Engine-Agnostic Parser (`plugblend/core` — Zero Three.js)
Building with **Babylon.js, PlayCanvas, raw WebGPU**, or inspecting `.blend` metadata in **Node.js**? `plugblend/core` has zero Three.js imports and returns plain typed arrays (`Float32Array`, `Uint16Array`/`Uint32Array`) plus structured scene metadata:

```ts
import { parseBlend } from 'plugblend/core';

const buffer = await fetch('/models/scene.blend').then((r) => r.arrayBuffer());
const parsed = await parseBlend(buffer, { evaluateModifiers: true });

console.log(parsed.header, parsed.meshes, parsed.materials, parsed.scenes[0].nodes);
```

### Escape Hatches & Live Customization
`PlugBlendScene` never locks you in. Reach straight into Three.js, read Blender `ID.properties`, or drive scroll choreography with GSAP / Lenis:

```ts
// Direct Three.js access
scene.scene.add(myCustomMesh);
const wheel = scene.getObject('Wheel_FL');
console.log(wheel?.userData.customProperties); // Native Blender Custom Properties

// Edit Blender PBR materials at runtime
scene.setMaterial('CarPaint', { color: '#1d4ed8', metalness: 0.85, roughness: 0.16, clearcoat: 1.0 });

// Per-frame hook (GSAP, Lenis, custom shaders)
const stop = scene.onFrame(({ delta, camera, metrics }) => {
  if (wheel) wheel.rotation.x += delta * 2;
});

// Toggle subsystems or performance presets live
scene.toggle('shadows', false);
scene.setPerformance({ preset: 'medium', renderMode: 'on-demand', autoScaleDPR: true });

// Clean SPA teardown
stop();
scene.dispose();
```

---

## Feature Toggles & Performance Controls

### Runtime Toggles (`scene.toggle(feature, enabled)`)
Toggle subsystems at init or runtime without rebuilding the scene or breaking the render loop:

| Feature | Default | What it controls |
| :--- | :---: | :--- |
| `lighting` | `true` | Blender lights, studio fallback rig &amp; IBL environment |
| `shadows` | `true` | Shadow map rendering and mesh cast/receive flags |
| `postProcessing` | `false` | Blender Compositor (Glare, Color Balance, Lens Distortion) &amp; Camera DoF bokeh |
| `animations` | `true` | `THREE.AnimationMixer` (legacy &amp; Blender 4.4–5.3 Slotted Actions, animated `Camera.lens`) &amp; GeoNodes `SceneTime` |
| `scrollSync` | `false` | Scroll-driven animation scrubbing &amp; Blender Curve camera rails |
| `physics` | `true` | Mantaflow/Elbeem Liquid FLIP/APIC, `OceanModifierData` waves, ballistic `ParticleSystem` emitters, Cloth `PointCache`/Verlet &amp; GeoNodes Simulation Zones |
| `orbitControls` | `true` | Damped orbit, pan, and zoom camera interaction |
| `autoResize` | `true` | Throttled `ResizeObserver` canvas sizing |
| `debugHUD` | `false` | Live overlay for FPS, frame/render ms, DPR, draw calls, tris &amp; GPU memory |

### Performance Presets (`scene.setPerformance(...)`)
- **Presets:** `'auto'` (hardware-profiled), `'low'`, `'medium'`, `'high'`, `'ultra'`
- **Granular controls:** `maxPixelRatio`, `antialias`, `shadowQuality` (`'off' | 'low' | 'medium' | 'high'`), `targetFPS`, `powerPreference`, `useWorker`, `pauseWhenOffscreen`, `autoScaleDPR`, `renderMode` (`'continuous' | 'on-demand'`), `lazyLoad`, `frustumStreaming`, `lodBias`, `maxTextureSize`, and automatic `InstancedMesh` + skinned crowd geometry deduplication.

---

## Extension Hooks (`plugblend/extensions`)

Extend PlugBlend with custom Blender nodes, modifiers, or rigs without forking the core parser:

- `MaterialNodeTranslator` — custom shader-node graphs beyond Principled BSDF
- `ModifierEvaluator` — custom mesh modifier evaluators (e.g., Boolean, custom procedural deformers)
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

## Compatibility Matrix (`v1.1.0`)

PlugBlend dynamically resolves Blender structs from each file's embedded `DNA1` schema (tested across **Blender 2.7x through 5.3+**, including 135 MB–321 MB official production splash scenes):

### Supported Natively
- **Geometry &amp; Large Files (300 MB+ / 1.7 GB+):** Legacy `MVert`/`MLoop`/`MPoly`, Blender 3.6–4.x `CustomDataLayer` SoA, Blender 5.0–5.3 `AttributeStorage` + per-ID `DATA` scoping, and paged **Seekable Zstd** streaming (`SeekableZstdByteSource` with 64 MB LRU cache).
- **WebGL2 3D Volumetric Raymarching (`VolumeRaymarchController`):** Native `VO` (`Volume` / OpenVDB) objects &amp; Mantaflow `GAS` fire/smoke domains with `ShaderNodeVolumePrincipled` density, scattering anisotropy, self-shadowing, and Planckian blackbody fire emission.
- **Ocean, Fluid, Cloth &amp; Ballistic Particle Physics:**
  - `OceanModifierData` live Phillips/Tessendorf Gerstner ocean waves &amp; crest foam (`OceanController`).
  - Mantaflow (`FluidModifierData`) &amp; Elbeem (`FluidsimModifierData`) real-time 3D **APIC &amp; FLIP** liquid solver + watertight Surface Nets meshing (`FluidController`).
  - `ClothModifierData` &amp; `SoftbodyModifierData` baked `PTCacheMem` playback + live Verlet wind/tearing cloth solver (`PhysicsController`).
  - Animated `ParticleSystemModifierData` (`type === 0` Emitter) GPU-instanced ballistic &amp; gravity particles (`ParticleController`) + Hair surface scattering.
- **Geometry Nodes VM (`GeoNodesVM` &amp; `GeoNodesController`):** Repeat Zones, live fixed-timestep Simulation Zones, `CollectionInfo`, `DistributePointsOnFaces` (Random + Poisson Disk), `PointsToVolume` + `VolumeToMesh`, `CurveToMesh`, `InstanceOnPoints`, `SceneTime`, `FloatCurve`, `CaptureAttribute`/`StoreNamedAttribute`, and recursive `GeometryNodeGroup` calls.
- **Hair &amp; Fur Curves (`CV`, Blender 3.3–5.3+):** Native `CurvesGeometry` extraction, Hair Asset modifiers (`Trim`, `Clump`, `Curl`, `Frizz`, `Noise`, posed LBS `Surface Deform`), exact `PARBONE` (`partype === 7`) bone-tail parenting, and `ShaderNodeBsdfHairPrincipled` Chiang melanin shading.
- **Character Rigging, Multi-Armature Animation &amp; Constraints:** Multi-armature bone isolation, `bPoseChannel.pose_mat` rest/pose reconstruction, compact per-mesh GPU skeletons + crowd `SkinnedMesh` geometry deduplication &amp; expanded frustum culling, `Shape Keys`, legacy + Blender 4.4–5.3 Slotted Actions, animated `Camera.lens` F-Curves, and `TRACK_TO` / `DAMPED_TRACK` / `COPY_*` / `FOLLOW_PATH` / `IK` / `SPLINE_IK` constraints.
- **Materials, Textures &amp; UDIMs:** Principled BSDF (including **Subsurface Scattering** wrap-lighting + **Sheen** + Clearcoat + Transmission), `ShaderNodeBsdfHairPrincipled`, `ShaderNodeEeveeSpecular`, Fresnel Glass/Refraction, compiled GLSL procedural shaders, packed **PNG, JPEG, WebP, TIFF (8/16-bit), HDR, OpenEXR**, and **multi-tile Blender UDIM atlases**.
- **Cameras, Lights &amp; World:** Perspective/Orthographic cameras + animated focal length + DoF bokeh, Point/Spot/Sun/Area (`RectAreaLight`) lights, Nishita Sky (`ShaderNodeTexSky`), and `AgX` / `ACES 1.3` / `Filmic` color management.

### Graceful Fallbacks &amp; Roadmap
- **External Unpacked Textures:** Logs `MISSING_EXTERNAL_TEXTURE` warnings and preserves base PBR values cleanly (pack textures in Blender via *File → External Data → Pack Resources*).
- **Destructive Modifiers (`Boolean`, standalone `Bevel`):** Preserves base geometry and exposes typed `ModifierEvaluator` plugin hooks.
- **Drivers &amp; NLA Track Blending:** Extensible via `AnimationRigAdapter`.

---

## Frequently Asked Questions (FAQ)

### Can I load a `.blend` file directly in Three.js without converting to `.glb` or `.gltf`?
Yes. Import `BlendLoader` from `plugblend/three` (a standard `THREE.Loader` subclass) or `PlugBlendScene` from `plugblend`, and pass any `.blend` URL, Vite import, `File`, `Blob`, or `ArrayBuffer`. PlugBlend parses the native binary `.blend` directly in a browser Web Worker — zero `.glb`/`.gltf` export required.

### Do I need Blender installed on my server, CI, or user's machine?
No. PlugBlend is 100% pure TypeScript running directly in the browser (Web Worker + WebGL2) or Node.js. It never invokes a local `blender` binary, Python script, or cloud conversion service.

### Does PlugBlend work with React Three Fiber, Next.js, Vite, and Babylon.js?
Yes. Use `plugblend/vite` for Vite hot-reloading, `plugblend/three` (`BlendLoader`) with vanilla Three.js, React Three Fiber (`@react-three/fiber`), or Next.js (client components), and `plugblend/core` (zero Three.js imports) for Babylon.js, PlayCanvas, raw WebGPU, or Node.js asset pipelines.

### How does PlugBlend handle huge (100 MB–300 MB+) `.blend` files without freezing the page?
Decompression (Uncompressed, Gzip, and Zstandard / Seekable Zstd via a 64 MB LRU block cache) and `DNA1` binary decoding run off the main thread in a dedicated Web Worker, transferring typed vertex/index buffers with zero-copy `Transferable` `ArrayBuffer`s. On the GPU side, frustum streaming, lazy hydration, automatic `InstancedMesh` batching, and adaptive DPR keep frame rates smooth.

### When should I use PlugBlend vs. exporting `.glb`?
Use **PlugBlend** when you want rapid `Ctrl+S` Blender-to-browser iteration, native Blender metadata (`ID.properties`, Collections, Hair Curves, Geometry Nodes, Ocean/Fluid/Cloth, AgX, DoF), or user-uploaded `.blend` viewers. Use **`.glb` (with Draco/Meshopt + KTX2)** if your #1 constraint is the smallest possible CDN payload over slow mobile connections for a frozen static asset.

---

## Documentation &amp; Examples

Full manuals ship directly inside the npm package (`node_modules/plugblend/`) for both developers and AI coding agents:

- **[Changelog](./CHANGELOG.md)** — Full `v1.1.0` release notes and version history.
- **[Developer Guide](./docs/DEVELOPER_GUIDE.md)** — Vite/Next.js/Webpack setup, React &amp; R3F patterns, escape hatches, Custom Properties, performance tuning, extensions, and Blender artist prep checklist.
- **[AI Agent Manual](./docs/AI_AGENT_MANUAL.md)** — Verified templates and troubleshooting for Antigravity, Cursor, Claude Code, Copilot, and Windsurf.
- **[`llms.txt`](./llms.txt)** — Concise LLM context index at the package root.
- **Examples in [`examples/`](./examples/):**
  - [`examples/playground`](./examples/playground/) — Interactive studio showcase &amp; drag-and-drop `.blend` tester (`npm run dev`)
  - [`examples/quickstart`](./examples/quickstart/) — Minimal 5-line embed (`npm run dev:quickstart`)
  - [`examples/three-loader`](./examples/three-loader/) — Standalone Three.js `BlendLoader` (`npm run dev:three`)

---

## Contributing &amp; Support the Project

Found a `.blend` file that parses strangely, or want to build a custom modifier/shader extension? Check out [CONTRIBUTING.md](./CONTRIBUTING.md) or [open an issue](https://github.com/HighlyK/plugblend/issues) with your Blender version and sample asset.

If **PlugBlend** saved you from exporting your 100th `.glb` file, **give the repo a Star** so more Blender, Three.js, and WebGL developers can discover it!

---

## License

MIT © [BhoneMinThantZ](./LICENSE) — see [LICENSE](./LICENSE).
