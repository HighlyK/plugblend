# Changelog

All notable changes to **PlugBlend** (`plugblend`) are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

---

## [1.1.0] — 2026-12-26

### Added
- **WebGL2 3D Volumetric Raymarching (`VolumeRaymarchController` & `parser/volumes.ts`):**
  - Parses Blender `VO` (`Volume` / OpenVDB) datablocks, Mantaflow `GAS` (Fire/Smoke) domains, and `ShaderNodeVolumePrincipled` / `Volume Scatter` / `Volume Absorption` shader parameters (`Density`, `Color`, `Anisotropy`, `Emission Strength`, `Emission Color`, `Blackbody Intensity`, `Blackbody Tint`, `Temperature`).
  - Renders volumes natively in WebGL2 using a 32-step jittered 3D raymarching shader over a shared `32³` `THREE.Data3DTexture` curl-turbulent noise field with Beer-Lambert absorption, Henyey-Greenstein phase scattering, two-tap directional self-shadowing, and Planckian blackbody fire emission.
- **Pure-TS `OceanModifierData` Phillips-Spectrum Evaluator (`OceanController`):**
  - Parses `OceanModifierData` (`spatial_size`, `resolution`, `wind_velocity`, `wave_scale`, `chop_amount`, `wave_direction`, `wave_alignment`, `depth`, `foam_coverage`, `repeat_x/y`, `time`, `geometry_mode`).
  - Generates subdivided ocean surfaces and animates multi-directional Tessendorf/Phillips Gerstner waves, smooth normals, and crest foam in real time.
- **Live GPU-Instanced Ballistic `PARTICLE_SYSTEM` Emitters (`ParticleController`):**
  - Extracts animated Emitter (`type === 0`) `ParticleSystemModifierData` systems (`totpart`, `sta`/`end`, `lifetime`, `normfac`, `randfac`, `size`, `gravity`, `instance_object`/`instance_collection`, plus procedural geometry fallback) and drives deterministic ballistic trajectories via `THREE.InstancedMesh` with zero per-frame allocations.
- **Principled BSDF Subsurface Scattering (SSS) & Sheen Parity:**
  - Extracts `Subsurface Weight`, `Subsurface Scale`, `Subsurface Radius`, `Sheen Weight`, and `Sheen Roughness` into `THREE.MeshPhysicalMaterial` with a lightweight wrap-lighting / rim-scatter GLSL `onBeforeCompile` hook for organic skin, wax, and foliage.
- **Animated `Camera.lens` & `dof.focus_distance` F-Curves:**
  - Extracts `Camera.adt` (`bAction`) focal-length and depth-of-field F-Curves into native `THREE.NumberKeyframeTrack` (`fov`) tracks, automatically calling `camera.updateProjectionMatrix()` inside `AnimationController`.
- **`SPLINE_IK` Bone Constraint Support:**
  - Added Blender constraint code `24` (`SPLINE_IK`) parsing in `parser/constraints.ts` and real-time polyline bone-chain evaluation in `ConstraintSolver`.
- **Unbaked Wind/Gravity Cloth Flutter:**
  - Upgraded `PhysicsController` so unbaked `ClothModifierData` meshes with zero colliders simulate gentle wind/gravity Verlet cloth motion instead of remaining static.
- **Real Blender Demo Production Showcase Gallery (`assets/showcase/`):**
  - Added 7 unedited live-WebGL captures of real official & community `.blend` files (`blender-5.2-splash.blend`, `scene.blend`, `rain_v3.4.blend`, `tree_leaves_moss_geo-nodes-demo.blend`, `repeat_zone_flower_by_MiRA.blend`, `cloth_tear_space_fabric.blend`, `cube_diorama.blend`).

### Fixed
- **Critical Multi-Armature Shared Bone Name Collision (`SceneBuilder.ts` & `ConstraintSolver.ts`):**
  - Previously, bone animation tracks and bone constraints resolved bones from a single flat `objectsByName` map, causing multi-character scenes sharing identical bone names (e.g., `spine_01`, `Bone.001`) to bind every armature's animation onto only the last rig. Tracks and constraints now resolve strictly against the owning armature (`bonesByArmatureNodeId.get(targetNodeId)` / `ownerObject.getObjectByName(boneName)`), fixing multi-rig scenes cleanly.
- **Blender 5.3 `PARBONE` Parenting Enum & Bone-Tail Offset (`scene.ts` & `parseBlendScene.ts`):**
  - Fixed `OB.partype` bone-parent enum check (`7` for `BONE`, not `4` which is `PARSKEL`) and applied Blender's bone-tail child transform (`boneMat * T(0, boneLen, 0)`), locking `CV` hair curves and props accurately onto animated bones.
- **Crowd `SkinnedMesh` Geometry Deduplication & Frustum Culling (`parseBlendScene.ts` & `SceneBuilder.ts`):**
  - Identical unmodified rigged meshes sharing the same bone-name signature now share a single GPU `BufferGeometry` (cutting crowd VRAM by up to 14×).
  - Added conservative `2.5×` expanded bounding spheres on `SkinnedMesh` instances with `frustumCulled = true`, eliminating off-screen skinning overhead in multi-character scenes.
- **False `[UNAPPLIED_MODIFIER]` Warnings on `ClothModifierData` & `SoftbodyModifierData`:**
  - Cloth and SoftBody modifiers backed by `PTCacheMem` / `PhysicsController` are now marked `evaluated = true`, removing false-positive diagnostic warnings.

---

## [1.0.1] — 2026-12-19

### Added
- **Mantaflow / Elbeem 3D Liquid Physics (`FluidSolver`, `SurfaceNetsMesher`, `FluidController`):**
  - Real-time 3D staggered MAC-grid APIC & FLIP fluid solver with live runtime switching (`scene.setFluidSolver('APIC' | 'FLIP')`), solid `EFFECTOR` voxelization, animated `use_inflow`/`velocity_coord` F-Curves, watertight Taubin-smoothed Surface Nets meshing, and EEVEE Specular liquid shading.
- **Geometry Nodes VM (`GeoNodesVM`, `GeoNodesController`):**
  - Executes Blender Geometry Nodes Repeat Zones, Simulation Zones (`scene.impulseSimulation()`), `CollectionInfo`, `DistributePointsOnFaces` (Random + Poisson Disk), `PointsToVolume` + `VolumeToMesh`, `CurveToMesh`, `InstanceOnPoints`, and `SceneTime` live in WebGL.
- **Hair & Fur Curves (`CV`, Blender 3.3–5.3+):**
  - Native `CurvesGeometry` extraction with Hair Asset modifiers (`Trim`, `Clump`, `Curl`, `Frizz`, `Noise`, posed LBS `Surface Deform`) and `ShaderNodeBsdfHairPrincipled` Chiang melanin shading.
- **300 MB+ / 1.7 GB+ Seekable Zstd Virtual Streaming (`SeekableZstdByteSource`):**
  - Paged 64 MB LRU frame reader, view-dependent frustum streaming (`StreamingManager`), lossless close-up `THREE.LOD` (`MeshSimplifier`), pure-TS 8/16-bit TIFF + OpenEXR + multi-tile UDIM atlas decoding.
- **Documentation & AI Discoverability:**
  - Shipped `docs/DEVELOPER_GUIDE.md`, `docs/AI_AGENT_MANUAL.md`, `llms.txt`, and high-res brand wordmarks/favicons.

### Fixed
- Fixed Blender 5.0–5.3 `AttributeStorage` per-ID `DATA` address scoping and `obmat`-less topological world-matrix resolution.
- Fixed CloudRig / Rigify 2,000+ bone character skinning via compact per-mesh deform bone tables and rest-pose `bPoseChannel.pose_mat` reconstruction.

---

## [1.0.0] — 2026-12-18

### Added
- Initial public open-source release of **PlugBlend** (`plugblend`) — zero-GLB native `.blend` binary parser and Three.js renderer.
- Multi-entry ESM/CJS exports: `plugblend`, `plugblend/core`, `plugblend/three`, `plugblend/vite`, `plugblend/client`, `plugblend/performance`, `plugblend/controls`, `plugblend/extensions`, `plugblend/worker`.
- Off-main-thread Web Worker parser with zero-copy Transferable `ArrayBuffer`s (`fzstd` + `fflate` / `DecompressionStream`).
- Unified 9-feature runtime toggle system (`lighting`, `shadows`, `postProcessing`, `animations`, `scrollSync`, `physics`, `orbitControls`, `autoResize`, `debugHUD`), performance presets (`auto`/`low`/`medium`/`high`/`ultra`), adaptive DPR, off-screen pausing, and strict `.dispose()` cleanup.
- Interactive Playground Showcase (`examples/playground`) and Vite plugin (`plugblend/vite`) with `Ctrl+S` `.blend` hot reload.
