# Contributing to PlugBlend

Thanks for taking the time to help improve **PlugBlend**! Whether you found a `.blend` file that renders unexpectedly, want to implement a modifier/shader extension, or spotted a typo in the docs, contributions are always welcome.

## Local Setup

Requires **Node.js >= 18**.

```bash
git clone https://github.com/HighlyK/plugblend.git
cd plugblend
npm install
npm test
```

### Useful Scripts
- `npm test` — Builds all ESM/CJS/Worker/`.d.ts` outputs and runs the integration suite (`test/plugblend.test.mjs`).
- `npm run typecheck` — Strict TypeScript check across the library and all 3 examples.
- `npm run dev` — Opens the interactive Playground & `.blend` testbench at `http://localhost:5173`.
- `npm run dev:quickstart` — Opens the 5-line quickstart example at `http://localhost:5174`.
- `npm run dev:three` — Opens the pure Three.js `BlendLoader` example at `http://localhost:5175`.

## Core Architectural Rules

1. **Zero GLB / Zero Blender CLI:** Never convert `.blend` to `.glb`/`.gltf`, never import `GLTFLoader`, and never shell out to a `blender` executable.
2. **Keep `plugblend/core` Engine-Agnostic:** Files under `src/core/`, `src/parser/`, `src/extensions/`, and `src/utils/` must never import `three` (enforced automatically by Test 1 in `test/plugblend.test.mjs`).
3. **Resolve Structs Dynamically via `DNA1`:** Never hardcode byte offsets into Blender structs — always read fields by name through `StructReader` so Blender 2.7x through 5.0+ stay compatible.
4. **Prefer Extension Hooks for Specialized Features:** Before expanding the core parser, check if your feature fits cleanly as a `MaterialNodeTranslator`, `ModifierEvaluator`, `AnimationRigAdapter`, `WorldEnvironmentAdapter`, or `GeometryNodeHook` under `src/extensions/`.

## Reporting `.blend` Parsing Issues

The fastest way to help us fix a rendering or parsing bug is to attach:
1. Blender version (e.g., `4.3.2`, `5.0.0`) and compression mode (`none`, `gzip`, `zstd`).
2. The JSON report exported from the **Audit → Export JSON** button in the [live demo](https://highlyk.github.io/plugblend/).
3. A small, stripped-down `.blend` reproduction file (ideally `< 5 MB`, MIT/CC0 safe to share).

## Pull Requests

1. Branch off `main` with a descriptive branch name (e.g. `fix/mirror-axis-offset` or `feat/bevel-extension`).
2. Add or update tests in `test/plugblend.test.mjs`.
3. Confirm `npm test` and `npm run typecheck` both exit with code `0`.
4. Open a PR describing the change and how you tested it.
