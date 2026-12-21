# Changelog

All notable changes to **PlugBlend** are documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- **Pure-TS Geometry Nodes VM, Repeat Zones & Live Simulation Zones (`geonodes-ir.ts`, `geonodes-vm.ts`, `GeoNodesController.ts`):**
  - Dynamic `DNA1` Geometry Nodes IR extractor decoding unavailable/muted node flags, Repeat/Simulation zone pairing by `bNode.identifier`, `multi_input_sort_id` link ordering, all `NodesModifierData.settings.properties` `IDProperty` overrides (including `Output_*_attribute_name`), and exact `bNodeSocket.type` codes (`OBJECT`, `GEOMETRY`, `COLLECTION`, `MATERIAL`, `ROTATION`).
  - Engine-agnostic `GeoNodesVM` (zero Three.js imports) evaluating Repeat Zones, fixed-timestep Simulation Zones with persistent state + per-point field attributes (`Velocity`, etc.) driven by live external `ObjectInfo` transforms, `SceneTime` + monotone cubic Hermite `FloatCurve` animations, `CurveToMesh` parallel-transport sweeps with `Fill Caps` and post-GN `BevelModifierData` cap fillets, `MeshCone`/`MeshCircle`/`MeshGrid`/`MeshCylinder`/`MeshLine`, `CaptureAttribute`/`StoreNamedAttribute`, `SampleNearest`/`SampleIndex`, `AlignEulerToVector`, `VectorRotate`, `MapRange`, `InstanceOnPoints`, `JoinGeometry`, `SubdivisionSurface`, and recursive `GeometryNodeGroup`.
  - Live `GeoNodesController` integrated into `PlugBlendScene` (`impulseSimulation()`, `resetSimulation()`, timeline play/pause/scrub, equilibrium warm-up framing, and per-frame `BufferGeometry.dispose()`), verified end-to-end with 0 warnings on official Blender demos (`repeat_zone_flower_by_MiRA.blend` and `jiggly_pudding.blend`).
- **Generic Custom Attribute Shader Bridge (`GeometryOptimizer.ts`, `webgl-shader.ts`):** Bridges arbitrary point/face-corner Geometry Nodes attributes (`uv_map`, `height`, etc.) as `aBlendAttr_<name>` vertex attributes into compiled GLSL shaders, adds `ShaderNodeTexWave` (`Distortion`, `Phase Offset`, `RINGS`/`BANDS`), 1D/4D `ShaderNodeTexNoise`, `ShaderNodeMapping` input-socket overrides with `bwRotateEulerXYZ`, `ShaderNodeMix` `SOCK_RGBA`, and automatic `THREE.DoubleSide` for `NewGeometry.Backfacing`.
- **300 MB+ / 1.73 GB Seekable Zstd Virtual Streaming (`SeekableZstdByteSource`):** Parses Blender's Zstandard Seekable Format footer (`0x8F92EAB1`) and streams massive production `.blend` files (verified on Blender 5.3's 321 MB → 1.73 GB splash file) via a 64 MB LRU frame cache without exhausting browser RAM.
- **Pure-TS TIFF & OpenEXR Texture Decoding:** Added `decodeTiffRgba` (Uncompressed / PackBits / Deflate tiled & stripped TIFFs) and `EXRLoader` material texture support with automatic `maxTextureSize` downscaling.
- **View-Dependent Frustum Streaming & Lossless Close-Up LOD (`StreamingManager` & `MeshSimplifier`):** Streams only visible in-frustum meshes within a per-frame `uploadBudgetMs` budget, dynamically culls off-screen geometry, and builds lossless close-up `THREE.LOD` chains with live `lodBias` / `maxTextureSize` / `frustumStreaming` / `lazyLoad` controls.
- **Pure-TS `SimpleDeform`, `Weld`, `WeightedNormal`, `ParticleSystem` Scatter & Live Cloth Dynamics + Tearing:** Evaluates Blender `SimpleDeform` (Twist/Bend/Taper/Stretch), `ParticleSystem` surface scattering, and Blender 5.2+ Geometry Nodes Cloth Dynamics + Collider tearing (`aBlendStretch`, `aBlendBorder`, `Group2`).
- **Clickable `npm` version badge** in the Playground studio header (`examples/playground/index.html`) and flat-square `npm` badges in `README.md`.

### Fixed
- **SSA-Memoized Blender Shader Compiler (`webgl-shader.ts`):** Eliminated exponential noise duplication and deep-chain truncation; fixed Blender `DNA_node_types.h` opcodes for `Math` (`0..40`), `VectorMath` (`0..27` incl. `REFRACT`, `WRAP`, `POWER`), `Gradient` (`RADIAL = 4`), `Mix` / `MixRGB`, `MapRange`, `ObjectInfo` (`vBlendObjPos`), backfacing `Geometry.Normal`, and `MixShader(Transparent BSDF, Emission)` double-alpha multiplication.
- **Blender 5.0–5.3 Transform & Collection Accuracy:** Fixed topological world-matrix resolution (`M_parent * M_bone? * parentinv * TRS`) when `Object.obmat` is absent in Blender 5.2+/5.3 DNA, fixed `LayerCollection` visibility filtering, hid Volume-only materials (`Emission -> Material Output.Volume`) and bare material-less Geometry Nodes carrier planes, upgraded Cycles linked `Principled BSDF.Alpha` textures to `BLEND`, and stopped stacking studio lights over native Blender scene lights.
- **Performance & Memory Hardening:** Added global triangle budgets across `autoInstance` and `geoNodesBatches`, scaled `PerformanceManager.applyShadowQuality()` by `InstancedMesh.count` to eliminate heavy shadow-pass double-rendering, and calibrated `OrthographicCamera` framing in `OrbitController`.

## [1.0.1] - 2026-12-19

### Added
- Official multi-format PlugBlend brand kit (`assets/logo.png`, `logo.webp`, `logo-192.png`, `logo-64.png`, `favicon.ico`, `logo-badge.png/.webp`, adaptive Dark/Light horizontal wordmarks, matching vector SVGs, and `1280×640` GitHub social preview).
- Complete documentation suite bundled inside the npm package: `docs/DEVELOPER_GUIDE.md`, `docs/AI_AGENT_MANUAL.md`, and `llms.txt`.
- Redesigned studio-grade Playground & drag-and-drop `.blend` testbench (`examples/playground`) featuring searchable hierarchy, inline PBR material editor, live embed code generator, and grouped diagnostics with JSON audit export.
- Open-source repository templates (`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, GitHub issue forms & PR template).

### Changed
- Upgraded `.github/workflows/publish.yml` to Node 24 (`npm 11+`) supporting npm Trusted Publishing (OIDC) with provenance.
- Updated `PerformanceHUD` inline badge icon to match the new PlugBlend brand mark.

## [1.0.0] - 2026-12-19

### Added
- Multi-entry zero-GLB architecture (`plugblend`, `plugblend/core`, `plugblend/three`, `plugblend/vite`, `plugblend/client`, `plugblend/performance`, `plugblend/controls`, `plugblend/extensions`, `plugblend/worker`).
- Pure TypeScript `.blend` binary parser supporting Blender 2.7x–5.0+ (legacy 12B & modern 17B `LargeBHead8`, per-ID `DATA` scoping, `MVert` / `CustomDataLayer` SoA / `AttributeStorage`, Gzip & Zstandard decompression, `ID.properties` Custom Properties).
- Off-main-thread Web Worker parsing with zero-copy Transferable `ArrayBuffer`s and automatic main-thread fallback.
- `PlugBlendScene` drop-in controller with 9 runtime feature toggles, performance presets (`auto`–`ultra`), EMA adaptive DPR scaling, `IntersectionObserver` / `visibilitychange` pausing, `on-demand` mode, `debugHUD`, Three.js escape hatches, and strict `.dispose()`.
- Three.js `BlendLoader` (`extends THREE.Loader`) with `three` strictly as a `peerDependency`.
- Zero-config Vite plugin (`plugblend/vite`) with `.blend` asset imports, ES worker resolution, and live `Ctrl+S` HMR.
- Five typed extension contracts (`MaterialNodeTranslator`, `ModifierEvaluator`, `AnimationRigAdapter`, `WorldEnvironmentAdapter`, `GeometryNodeHook`).
