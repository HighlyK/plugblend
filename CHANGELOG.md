# Changelog

All notable changes to **PlugBlend** are documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/).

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
