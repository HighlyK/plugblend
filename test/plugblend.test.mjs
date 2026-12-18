import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import * as THREE from 'three';

import {
  BlendWorkerParser,
  collectTransferables,
  decompressBlend,
  decompressBlendAsync,
  detectBlendCompression,
  parseBlend,
  PlugBlendCompressionError,
  PlugBlendExtensionRegistry,
  PlugBlendFormatError,
  PlugBlendHeaderError,
} from '../dist/core.js';
import {
  BlendLoader,
  buildThreeSceneFromParsed,
  compileProceduralShaderToTSL,
  GeometryOptimizer,
  applyProceduralShaderToStandardMaterial,
} from '../dist/three.js';
import {
  PerformanceManager,
  ResourceTracker,
} from '../dist/performance.js';
import {
  PhysicsController,
  ScrollSyncController,
} from '../dist/controls.js';
import {
  ALL_PLUGBLEND_FEATURES,
  FeatureManager,
} from '../dist/index.js';
import { plugblend as plugblendVitePlugin } from '../dist/vite.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');

function walkFiles(dir) {
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...walkFiles(full));
    else out.push(full);
  }
  return out;
}

test('1. Zero-GLB & Engine-Agnostic plugblend/core architectural audit', () => {
  const srcFiles = walkFiles(path.join(repoRoot, 'src')).filter((f) => f.endsWith('.ts'));
  assert.ok(srcFiles.length >= 35, 'Expected modular PlugBlend source tree');

  for (const file of srcFiles) {
    const text = fs.readFileSync(file, 'utf8');
    assert.ok(
      !/from\s+['"][^'"]*GLTFLoader['"]|new\s+GLTFLoader\b|buildGlb\b|export\s+.*Glb/i.test(text),
      `Forbidden GLB/GLTFLoader reference found in ${file}`,
    );
  }

  // Verify plugblend/core source directories (`src/core`, `src/parser`, `src/extensions`, `src/utils`) have ZERO Three.js imports
  const engineAgnosticDirs = ['core', 'parser', 'extensions', 'utils'];
  for (const dir of engineAgnosticDirs) {
    for (const file of walkFiles(path.join(repoRoot, 'src', dir)).filter((f) => f.endsWith('.ts'))) {
      const text = fs.readFileSync(file, 'utf8');
      assert.ok(
        !/from\s+['"]three(\/|['"])/.test(text),
        `Engine-agnostic module ${file} must NOT import 'three'`,
      );
    }
  }

  // Verify built dist/core.js & dist/core.cjs & dist/worker.js contain zero Three.js imports
  for (const builtFile of ['dist/core.js', 'dist/core.cjs', 'dist/worker.js']) {
    const full = path.join(repoRoot, builtFile);
    assert.ok(fs.existsSync(full), `Expected built artifact ${builtFile}`);
    const text = fs.readFileSync(full, 'utf8');
    assert.ok(
      !/from\s+["']three(\/|["'])|require\(["']three(\/|["'])/.test(text),
      `Built core/worker artifact ${builtFile} must NOT import 'three'`,
    );
  }
});

test('2. Compression detection, header version guards & pluggable decompressor hooks', async () => {
  // Too short
  assert.throws(() => decompressBlend(new Uint8Array([1, 2, 3])), PlugBlendFormatError);

  // HTML 404 mistake -> actionable PlugBlendCompressionError
  const htmlBytes = new TextEncoder().encode('<!doctype html><html><body>404</body></html>');
  assert.equal(detectBlendCompression(htmlBytes), 'unknown');
  assert.throws(
    () => decompressBlend(htmlBytes),
    (err) => err instanceof PlugBlendCompressionError && err.detectedFormat === 'html-or-xml',
  );

  // GLB magic -> clear reminder that PlugBlend uses native .blend
  const glbMagic = new Uint8Array([0x67, 0x6c, 0x54, 0x46, 2, 0, 0, 0, 0, 0, 0, 0]);
  assert.throws(
    () => decompressBlend(glbMagic),
    (err) => err instanceof PlugBlendCompressionError && err.detectedFormat === 'glb',
  );

  // Zstd disabled without hook -> PlugBlendCompressionError with hint
  const fakeZstd = new Uint8Array([0x28, 0xb5, 0x2f, 0xfd, 0, 0, 0, 0, 0, 0, 0, 0]);
  assert.equal(detectBlendCompression(fakeZstd), 'zstd');
  await assert.rejects(
    () => decompressBlendAsync(fakeZstd, { allowBuiltinZstd: false }),
    (err) => err instanceof PlugBlendCompressionError && err.code === 'UNSUPPORTED_COMPRESSION',
  );

  // Custom pluggable Zstd hook works cleanly
  const sentinel = new TextEncoder().encode('BLENDER-v300');
  const hooked = await decompressBlendAsync(fakeZstd, {
    decompressZstd: async () => sentinel,
  });
  assert.equal(hooked.compression, 'zstd');
  assert.equal(hooked.bytes.byteLength, sentinel.byteLength);

  // Unsupported modern Blender format version 09 -> PlugBlendHeaderError
  const futureHeader = new TextEncoder().encode('BLENDER17-09v0900EXTRA');
  await assert.rejects(
    () => parseBlend(futureHeader),
    (err) => err instanceof PlugBlendHeaderError && err.code === 'UNSUPPORTED_VERSION',
  );
});

test('3. Blender 5.0 Zstd scene.blend (Bugatti Tourbillon): plugblend/core + plugblend/three BlendLoader', async () => {
  const bytes = fs.readFileSync(path.join(repoRoot, 'scene.blend'));
  const stages = [];

  // Parse via engine-agnostic `plugblend/core`
  const parsed = await parseBlend(bytes, {
    onProgress: (ev) => stages.push(ev.stage),
  });

  assert.equal(parsed.header.format, 'modern');
  assert.equal(parsed.header.compression, 'zstd');
  assert.equal(parsed.header.version, '0500');
  assert.ok(parsed.stats.meshCount >= 70, `Expected >=70 meshes, got ${parsed.stats.meshCount}`);
  assert.ok(parsed.stats.triangleCount > 1_500_000, `Expected >1.5M tris, got ${parsed.stats.triangleCount}`);
  assert.ok(parsed.stats.evaluatedModifierCount >= 100);
  assert.ok(parsed.stats.packedImageCount >= 15);
  assert.ok(parsed.stats.customPropertyCount > 0, 'Expected extracted Blender IDProperty custom properties');
  assert.ok(stages.includes('decompressing') && stages.includes('parsing-sdna'));

  const sc = parsed.scenes[parsed.activeSceneIndex];
  assert.equal(sc.colorManagement.viewTransform, 'AgX');
  assert.ok(parsed.materials.some((m) => m.name === 'CarPaint'));
  assert.ok(parsed.materials.some((m) => m.name === 'Carbon fiber'));
  assert.ok(parsed.animations.some((a) => a.format === 'slotted'));

  // Zero-copy Transferables audit (no detached ArrayBuffer larger than decompressed file)
  const transferables = collectTransferables(parsed);
  assert.ok(transferables.length > 200);
  for (const buf of transferables) {
    assert.ok(buf.byteLength < parsed.stats.uncompressedBytes);
  }

  // Hydrate via Three.js `BlendLoader` (`extends THREE.Loader`)
  const loader = new BlendLoader(undefined, { useWorker: false });
  assert.ok(loader instanceof THREE.Loader, 'BlendLoader must extend THREE.Loader');
  const loaded = await loader.parse(bytes);

  assert.ok(loaded.scene instanceof THREE.Group);
  assert.ok(loaded.meshes.length > 50);
  assert.ok(loaded.materials.has('CarPaint'));
  assert.ok(loaded.animations.length >= 1);

  // Verify Custom Properties are attached to hydrated Three.js Object3D.userData
  const firstWithCustomProps = loaded.meshes.find(
    (m) => m.userData?.customProperties && Object.keys(m.userData.customProperties).length > 0,
  );
  assert.ok(firstWithCustomProps, 'Expected customProperties exposed on Three.js Object3D.userData');

  loaded.dispose();
  loader.dispose();
});

test('4. Blender 2.82 fixtures/test.blend: Custom Properties, Filmic CM, Camera DoF, TrackTo & Compositor', async (t) => {
  const fixturePath = path.join(repoRoot, 'fixtures/test.blend');
  if (!fs.existsSync(fixturePath)) {
    t.skip('Optional local 115MB fixture fixtures/test.blend not checked into Git');
    return;
  }
  const bytes = fs.readFileSync(fixturePath);
  const workerParser = new BlendWorkerParser({ useWorker: false });
  const { scene: parsed, meta } = await workerParser.loadWithMeta(bytes);
  workerParser.dispose();

  assert.equal(meta.usedWorker, false);
  assert.equal(parsed.header.format, 'legacy');
  assert.equal(parsed.header.version, '282');
  assert.equal(parsed.scenes.length, 2);
  assert.ok(parsed.stats.customPropertyCount >= 10, 'Expected rich Custom Properties from test.blend');

  const active = parsed.scenes[parsed.activeSceneIndex];
  assert.equal(active.colorManagement.viewTransform, 'Filmic');
  assert.ok(parsed.cameras.some((c) => c.name === 'Camera.001' && c.dof.enabled));
  assert.ok(active.constraints.some((c) => c.ownerObjectName === 'Sun' && c.type === 'TRACK_TO'));
  assert.ok(active.compositor && active.compositor.enabled);

  // Verify concrete IDProperty types decoded on `ball` (ints, floats, strings, groups)
  const ballNode = active.nodes.find((n) => n.name === 'ball');
  assert.ok(ballNode, 'Expected ball node');
  assert.equal(ballNode.customProperties.presets, 6);
  assert.equal(ballNode.customProperties.end_frame, 100);
  assert.equal(typeof ballNode.customProperties.preset_name, 'string');
  assert.ok(
    typeof ballNode.customProperties.stiffness_slider === 'number' &&
      Math.abs(ballNode.customProperties.stiffness_slider - 10) < 0.01,
    `Expected float stiffness_slider ~= 10, got ${ballNode.customProperties.stiffness_slider}`,
  );

  const tracker = new ResourceTracker();
  const built = await buildThreeSceneFromParsed(parsed, tracker, { autoInstance: true });
  assert.ok(built.cameras.length >= 1);
  assert.ok(built.lights.length >= 1);
  assert.ok(built.instancedBatches >= 1, 'Expected auto-instancing on repeated beach props');
  tracker.disposeAll();
});

test('5. Typed Extension Hooks (PlugBlendExtensionRegistry) invoke cleanly across all 5 contracts', async () => {
  const registry = new PlugBlendExtensionRegistry();
  assert.equal(registry.hasParserExtensions(), false, 'Empty registry must not disable Web Workers');
  let materialHookRan = false;
  let modifierHookRan = false;
  let animHookRan = false;

  const unsubMat = registry.registerMaterialNodeTranslator({
    id: 'test-carpaint-patch',
    priority: 10,
    canTranslate: ({ material }) => material.name === 'CarPaint',
    translate: () => {
      materialHookRan = true;
      return {
        handled: true,
        materialPatch: { roughnessFactor: 0.123 },
      };
    },
  });

  const unsubMod = registry.registerModifierEvaluator({
    id: 'test-bevel-spy',
    modifierTypes: ['BevelModifierData'],
    evaluate: () => {
      modifierHookRan = true;
      return null; // preserve base geometry
    },
  });

  const unsubAnim = registry.registerAnimationRigAdapter({
    id: 'test-anim-spy',
    supports: ({ animations }) => animations.length > 0,
    preprocessClips: ({ animations }) => {
      animHookRan = true;
      return [...animations];
    },
  });

  const unsubWorld = registry.registerWorldEnvironmentAdapter({
    id: 'test-world-adapter',
    canHandle: () => true,
    apply: () => ({ dispose: () => {} }),
  });

  const unsubGeo = registry.registerGeometryNodeHook({
    id: 'test-geo-hook',
    nodeGroups: ['*'],
    evaluate: () => null,
  });

  assert.equal(registry.hasParserExtensions(), true);
  assert.equal(registry.getWorldEnvironmentAdapters().length, 1);
  assert.equal(registry.getGeometryNodeHooks('AnyGroup').length, 1);

  const bytes = fs.readFileSync(path.join(repoRoot, 'scene.blend'));
  const parsed = await parseBlend(bytes, { extensions: registry });

  assert.equal(materialHookRan, true, 'MaterialNodeTranslator should have executed');
  assert.equal(modifierHookRan, true, 'ModifierEvaluator should have executed on BevelModifierData');
  assert.equal(animHookRan, true, 'AnimationRigAdapter.preprocessClips should have executed');

  const carPaint = parsed.materials.find((m) => m.name === 'CarPaint');
  assert.ok(carPaint && Math.abs(carPaint.roughnessFactor - 0.123) < 1e-4);

  unsubMat();
  unsubMod();
  unsubAnim();
  unsubWorld();
  unsubGeo();
  assert.equal(registry.getMaterialNodeTranslators().length, 0);
  assert.equal(registry.hasParserExtensions(), false);
});

test('6. FeatureManager (all 9 toggles), PerformanceManager (presets + adaptive DPR) & GeometryOptimizer', () => {
  // FeatureManager
  const fm = new FeatureManager({ debugHUD: true, shadows: false });
  assert.equal(ALL_PLUGBLEND_FEATURES.length, 9);
  assert.equal(fm.isEnabled('debugHUD'), true);
  assert.equal(fm.isEnabled('shadows'), false);

  const toggled = [];
  fm.onChange((f, enabled) => toggled.push(`${f}:${enabled}`));
  for (const feat of ALL_PLUGBLEND_FEATURES) {
    const before = fm.isEnabled(feat);
    const after = fm.toggle(feat);
    assert.equal(after, !before);
  }
  assert.equal(toggled.length, 9);

  // PerformanceManager presets + real adaptive DPR scaling
  const pm = new PerformanceManager({ preset: 'high', maxPixelRatio: 2, targetFPS: 60, autoScaleDPR: true });
  let lastDpr = 0;
  const fakeRenderer = {
    setPixelRatio(r) {
      lastDpr = r;
    },
    shadowMap: { enabled: false, type: THREE.PCFSoftShadowMap, needsUpdate: false },
    info: { render: { calls: 12, triangles: 50000 }, memory: { geometries: 4, textures: 2 } },
  };
  pm.attach(fakeRenderer, new THREE.Scene());
  assert.equal(pm.getSettings().shadowQuality, 'medium');

  pm.setPerformance('low');
  assert.equal(pm.getSettings().shadowQuality, 'off');
  assert.equal(pm.getSettings().targetFPS, 30);

  pm.setPerformance({ preset: 'ultra', maxPixelRatio: 2, targetFPS: 60, autoScaleDPR: true });
  // Feed sustained slow frames (45ms > 16.67ms * 1.28) to confirm adaptive DPR downscales
  const startDpr = pm.getPixelRatio();
  // Ensure cooldown is met by mocking performance.now progression via enough frames
  pm['lastDprAdjustTime'] = -5000;
  for (let i = 0; i < 30; i++) {
    pm.recordFrame(45, 22);
  }
  assert.ok(pm.getPixelRatio() <= startDpr, `Expected adaptive DPR <= ${startDpr}, got ${pm.getPixelRatio()}`);
  assert.equal(lastDpr, pm.getPixelRatio());

  // GeometryOptimizer auto-instancing 4 identical static objects -> 1 InstancedMesh batch
  const tracker = new ResourceTracker();
  const opt = new GeometryOptimizer(tracker);
  const meshMap = new Map([
    [
      0,
      {
        id: 0,
        cacheKey: 'me:cube',
        name: 'Cube',
        layout: 'modern-soa',
        vertexCount: 3,
        polygonCount: 1,
        triangleCount: 1,
        hasUVs: false,
        hasVertexColors: false,
        hasSkinning: false,
        shapeKeyNames: [],
        shapeKeyDefaults: [],
        materialIds: [0],
        primitives: [
          {
            materialSlot: 0,
            positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
            normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
            uvs: null,
            colors: null,
            joints: null,
            weights: null,
            morphTargets: [],
            indices: new Uint16Array([0, 1, 2]),
          },
        ],
      },
    ],
  ]);
  const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  const nodes = [0, 1, 2, 3].map((id) => ({
    id,
    name: `Cube_${id}`,
    blenderType: 'MESH',
    parentId: -1,
    localMatrixYUp: identity,
    meshId: 0,
    materialIds: [0],
    cameraId: null,
    lightId: null,
    armatureId: null,
    skin: null,
    collections: [],
    modifiers: [],
    hidden: false,
    visibleViewport: true,
    visibleRender: true,
    customProperties: {},
  }));
  const plan = opt.planAutoInstancing(nodes, meshMap, new Set(), 2);
  assert.equal(plan.groups.length, 1);
  assert.equal(plan.groups[0].nodes.length, 4);
  assert.equal(plan.instancedNodeIds.size, 4);
  tracker.disposeAll();
});

test('7. Controls (PhysicsController, ScrollSyncController) & Procedural Shader Compilers (WebGL + TSL)', async () => {
  const root = new THREE.Group();
  const box = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial());
  box.name = 'Crate';
  box.position.set(0, 5, 0);
  root.add(box);

  const phys = new PhysicsController(
    root,
    { gravity: [0, 0, -9.81], substepsPerFrame: 10, solverIterations: 10, timeScale: 1, enabled: true },
    [
      {
        objectName: 'Crate',
        type: 'ACTIVE',
        shape: 'BOX',
        mass: 1,
        friction: 0.5,
        restitution: 0.2,
        kinematic: false,
        enabled: true,
        linearDamping: 0.04,
        angularDamping: 0.1,
      },
    ],
    [],
    60,
  );
  phys.previewPlaying = true;
  phys.update(0.25);
  assert.ok(box.position.y < 5, 'Active rigid body should fall under gravity');

  let observedProgress = -1;
  let triggerEntered = false;
  const scroll = new ScrollSyncController({
    triggers: [
      {
        id: 'mid',
        start: 0.5,
        end: 0.8,
        onEnter: () => {
          triggerEntered = true;
        },
      },
    ],
    onProgressChange: (p) => {
      observedProgress = p;
    },
  });
  scroll.setProgress(0.65, true);
  assert.equal(observedProgress, 0.65);
  assert.equal(triggerEntered, true);
  scroll.dispose();

  const ir = {
    materialName: 'ProcNoise',
    isProcedural: true,
    nodes: [
      { id: 'n0', type: 'ShaderNodeTexCoord', label: 'TexCoord', params: {} },
      { id: 'n1', type: 'ShaderNodeTexNoise', label: 'Noise', params: { scale: 4.5, detail: 2 } },
      {
        id: 'n2',
        type: 'ShaderNodeValToRGB',
        label: 'Ramp',
        params: {
          stops: [
            { pos: 0, color: [0.05, 0.1, 0.25, 1] },
            { pos: 1, color: [0.9, 0.4, 0.1, 1] },
          ],
        },
      },
    ],
    links: [
      { fromNode: 'n0', fromSocket: 'Generated', toNode: 'n1', toSocket: 'Vector' },
      { fromNode: 'n1', fromSocket: 'Fac', toNode: 'n2', toSocket: 'Fac' },
    ],
    principledInputs: { baseColor: { nodeId: 'n2', socket: 'Color' } },
  };

  const stdMat = new THREE.MeshStandardMaterial();
  applyProceduralShaderToStandardMaterial(ir, stdMat);
  assert.equal(typeof stdMat.onBeforeCompile, 'function');
  stdMat.dispose();

  const tslMat = await compileProceduralShaderToTSL(ir);
  assert.ok(tslMat instanceof THREE.Material);
  tslMat.dispose();
  box.geometry.dispose();
  (box.material).dispose();
});

test('8. Vite Plugin (plugblend/vite) & npm dist/worker.js portable URL verification', () => {
  const plugin = plugblendVitePlugin();
  assert.equal(plugin.name, 'vite-plugin-plugblend');

  const cfg = plugin.config({}, { command: 'serve', mode: 'development' });
  assert.ok(Array.isArray(cfg.assetsInclude) && cfg.assetsInclude.includes('**/*.blend'));
  assert.equal(cfg.worker?.format, 'es');
  assert.ok(cfg.optimizeDeps?.exclude?.includes('plugblend'));
  assert.ok(cfg.optimizeDeps?.exclude?.includes('plugblend/core'));
  assert.ok(cfg.optimizeDeps?.exclude?.includes('plugblend/three'));

  // Verify `.blend` HMR sends custom `plugblend:update` + reload event
  const sent = [];
  const res = plugin.handleHotUpdate({
    file: '/project/src/car.blend',
    server: { ws: { send: (msg) => sent.push(msg) } },
  });
  assert.deepEqual(res, []);
  assert.equal(sent[0]?.event, 'plugblend:update');
  assert.equal(sent[1]?.type, 'full-reload');

  // Verify dist/BlendWorkerParser-*.js uses clean relative `./worker.js` without /* @vite-ignore */ or `/assets/`
  const workerChunk = fs
    .readdirSync(path.join(repoRoot, 'dist'))
    .find((f) => f.startsWith('BlendWorkerParser-') && f.endsWith('.js'));
  assert.ok(workerChunk, 'Expected BlendWorkerParser chunk in dist/');
  const workerChunkText = fs.readFileSync(path.join(repoRoot, 'dist', workerChunk), 'utf8');
  assert.ok(workerChunkText.includes('new URL("./worker.js", import.meta.url)'), 'Expected portable relative ./worker.js URL');
  assert.ok(!workerChunkText.includes('"/assets/blend.worker'), 'Must not emit absolute /assets/ worker path');
  assert.ok(fs.existsSync(path.join(repoRoot, 'dist/worker.js')), 'Expected dist/worker.js');
  assert.ok(fs.existsSync(path.join(repoRoot, 'dist/client.d.ts')), 'Expected dist/client.d.ts');
});
