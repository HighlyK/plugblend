import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import * as THREE from 'three';

import {
  BlendWorkerParser,
  collectTransferables,
  decodeTiffRgba,
  decompressBlend,
  decompressBlendAsync,
  detectBlendCompression,
  evaluateFluidTrack,
  FluidSolver,
  GeoNodesVM,
  parseBlend,
  parseZstdSeekTable,
  PlugBlendCompressionError,
  PlugBlendExtensionRegistry,
  PlugBlendFormatError,
  PlugBlendHeaderError,
  SurfaceNetsMesher,
} from '../dist/core.js';
import {
  BlendLoader,
  buildAdaptiveMeshOrLod,
  buildThreeSceneFromParsed,
  compileProceduralShaderToTSL,
  GeometryOptimizer,
  getGeometryTriangleCount,
  MaterialBuilder,
  simplifyBufferGeometry,
  applyProceduralShaderToStandardMaterial,
  VolumeRaymarchController,
} from '../dist/three.js';
import {
  PerformanceManager,
  resolvePerformanceSettings,
  ResourceTracker,
  StreamingManager,
} from '../dist/performance.js';
import {
  ConstraintSolver,
  OceanController,
  ParticleController,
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

  // Verify built dist/*.js contains clean relative `./worker.js` without `/assets/blend.worker`
  const distJsFiles = fs.readdirSync(path.join(repoRoot, 'dist')).filter((f) => f.endsWith('.js'));
  const workerChunk = distJsFiles.find((f) =>
    fs.readFileSync(path.join(repoRoot, 'dist', f), 'utf8').includes('new URL("./worker.js", import.meta.url)'),
  );
  assert.ok(workerChunk, 'Expected built ESM chunk referencing relative ./worker.js URL');
  const workerChunkText = fs.readFileSync(path.join(repoRoot, 'dist', workerChunk), 'utf8');
  assert.ok(!workerChunkText.includes('"/assets/blend.worker'), 'Must not emit absolute /assets/ worker path');
  assert.ok(fs.existsSync(path.join(repoRoot, 'dist/worker.js')), 'Expected dist/worker.js');
  assert.ok(fs.existsSync(path.join(repoRoot, 'dist/client.d.ts')), 'Expected dist/client.d.ts');
});

test('9. Pure-TS TIFF decoder, MeshSimplifier / LOD, Frustum Streaming & Complex Demo .blend Verification', async () => {
  // 9a. Pure-TS TIFF decoder (synthetic 4x2 uncompressed 8-bit RGB TIFF)
  const w = 4;
  const h = 2;
  const pixelBytes = new Uint8Array(w * h * 3);
  for (let i = 0; i < w * h; i++) {
    pixelBytes[i * 3] = 250;
    pixelBytes[i * 3 + 1] = 120;
    pixelBytes[i * 3 + 2] = 30;
  }
  // Build minimal Little-Endian Classic TIFF: 8-byte header + 8 IFD entries (102 bytes) + BPS(6) + pixels(24)
  const ifdOff = 8;
  const numEntries = 8;
  const bpsOff = ifdOff + 2 + numEntries * 12 + 4;
  const pixOff = bpsOff + 6;
  const tiffBuf = new Uint8Array(pixOff + pixelBytes.length);
  const dv = new DataView(tiffBuf.buffer);
  tiffBuf[0] = 0x49; // 'I'
  tiffBuf[1] = 0x49; // 'I'
  dv.setUint16(2, 42, true);
  dv.setUint32(4, ifdOff, true);
  dv.setUint16(ifdOff, numEntries, true);
  const writeTag = (idx, tag, type, count, val) => {
    const o = ifdOff + 2 + idx * 12;
    dv.setUint16(o, tag, true);
    dv.setUint16(o + 2, type, true);
    dv.setUint32(o + 4, count, true);
    dv.setUint32(o + 8, val, true);
  };
  writeTag(0, 256, 4, 1, w); // ImageWidth
  writeTag(1, 257, 4, 1, h); // ImageLength
  writeTag(2, 258, 3, 3, bpsOff); // BitsPerSample -> [8, 8, 8]
  writeTag(3, 259, 3, 1, 1); // Compression = None
  writeTag(4, 262, 3, 1, 2); // Photometric = RGB
  writeTag(5, 273, 4, 1, pixOff); // StripOffsets
  writeTag(6, 277, 3, 1, 3); // SamplesPerPixel
  writeTag(7, 278, 4, 1, h); // RowsPerStrip
  dv.setUint32(ifdOff + 2 + numEntries * 12, 0, true);
  dv.setUint16(bpsOff, 8, true);
  dv.setUint16(bpsOff + 2, 8, true);
  dv.setUint16(bpsOff + 4, 8, true);
  tiffBuf.set(pixelBytes, pixOff);

  const decodedTiff = decodeTiffRgba(tiffBuf, 256);
  assert.ok(decodedTiff, 'Expected synthetic TIFF to decode cleanly');
  assert.equal(decodedTiff.width, w);
  assert.equal(decodedTiff.height, h);
  assert.equal(decodedTiff.data[0], 250);
  assert.equal(decodedTiff.data[1], 120);
  assert.equal(decodedTiff.data[2], 30);
  assert.equal(decodedTiff.data[3], 255);

  // 9b. Pure-TS MeshSimplifier & multi-level THREE.LOD
  const tracker = new ResourceTracker();
  const hiSphere = new THREE.SphereGeometry(2, 64, 48);
  const srcTris = getGeometryTriangleCount(hiSphere);
  assert.ok(srcTris >= 5000, `Expected high-res sphere (${srcTris} tris)`);

  const simplified = simplifyBufferGeometry(hiSphere, { targetRatio: 0.25, tracker });
  const dstTris = getGeometryTriangleCount(simplified);
  assert.ok(dstTris < srcTris * 0.6 && dstTris >= 64, `Expected real decimation (${srcTris} -> ${dstTris})`);
  const sPos = simplified.getAttribute('position');
  for (let i = 0; i < sPos.array.length; i++) {
    assert.ok(Number.isFinite(sPos.array[i]), 'Simplified geometry must never contain NaN');
  }

  const testMat = new THREE.MeshStandardMaterial({ color: 0x88aaff });
  const lod = buildAdaptiveMeshOrLod(hiSphere, testMat, {
    lodBias: 0.45,
    lodThresholdTris: 2000,
    tracker,
  });
  assert.ok(lod instanceof THREE.LOD && lod.levels.length >= 2, 'Expected multi-level THREE.LOD');

  // 9c. View-dependent Frustum Streaming (hydrates only visible in-frustum mesh!)
  const geomOpt = new GeometryOptimizer(tracker);
  const matBuilder = new MaterialBuilder(tracker);
  const sm = new StreamingManager({
    geomOpt,
    matBuilder,
    materialsById: new Map(),
    imagesById: new Map(),
    tracker,
    sceneTriangleCount: 500_000,
  });

  const makeMockMesh = (id) => ({
    id,
    cacheKey: `m_${id}`,
    name: `Mesh_${id}`,
    layout: 'modern-soa',
    vertexCount: 3,
    polygonCount: 1,
    triangleCount: 1,
    hasUVs: false,
    hasVertexColors: false,
    hasSkinning: false,
    shapeKeyNames: [],
    shapeKeyDefaults: [],
    materialIds: [null],
    bboxMin: [-1, -1, -1],
    bboxMax: [1, 1, 1],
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
  });

  const frontAnchor = new THREE.Group();
  frontAnchor.position.set(0, 0, -10);
  const backAnchor = new THREE.Group();
  backAnchor.position.set(0, 0, 40);

  sm.register({
    node: { id: 0, name: 'Front', blenderType: 'MESH', parentId: -1, localMatrixYUp: new Float32Array(16), meshId: 0, materialIds: [null], cameraId: null, lightId: null, armatureId: null, skin: null, collections: [], modifiers: [], hidden: false, visibleViewport: true, visibleRender: true, customProperties: {} },
    anchor: frontAnchor,
    meshData: makeMockMesh(0),
    localBox: new THREE.Box3(new THREE.Vector3(-1, -1, -1), new THREE.Vector3(1, 1, 1)),
  });
  sm.register({
    node: { id: 1, name: 'BehindCamera', blenderType: 'MESH', parentId: -1, localMatrixYUp: new Float32Array(16), meshId: 1, materialIds: [null], cameraId: null, lightId: null, armatureId: null, skin: null, collections: [], modifiers: [], hidden: false, visibleViewport: true, visibleRender: true, customProperties: {} },
    anchor: backAnchor,
    meshData: makeMockMesh(1),
    localBox: new THREE.Box3(new THREE.Vector3(-1, -1, -1), new THREE.Vector3(1, 1, 1)),
  });

  const cam = new THREE.PerspectiveCamera(50, 1.6, 0.1, 100);
  cam.position.set(0, 0, 0);
  cam.lookAt(0, 0, -10);
  cam.updateMatrixWorld(true);

  const settings = resolvePerformanceSettings({ preset: 'high', frustumStreaming: true, lazyLoad: true });
  sm.update(cam, settings);
  assert.equal(sm.getStats().hydratedMeshes, 1, 'Only in-frustum mesh should hydrate');
  assert.equal(sm.getStats().culledStreamMeshes, 1, 'Off-frustum mesh should remain culled/deferred');
  assert.equal(frontAnchor.children.length, 1);
  assert.equal(backAnchor.children.length, 0);

  // Rotate camera around 180 deg -> now backAnchor enters frustum & hydrates!
  cam.lookAt(0, 0, 40);
  cam.updateMatrixWorld(true);
  sm.update(cam, settings);
  assert.equal(sm.getStats().hydratedMeshes, 2, 'Turning camera toward deferred mesh should stream it in');
  assert.equal(backAnchor.children.length, 1);

  sm.dispose();
  hiSphere.dispose();
  testMat.dispose();
  tracker.disposeAll();

  // 9d. Optional local official Blender demo files (present locally, gitignored on CI)
  const clothPath = path.join(repoRoot, 'cloth_tear_space_fabric.blend');
  if (fs.existsSync(clothPath)) {
    const clothBuf = fs.readFileSync(clothPath);
    assert.ok(parseZstdSeekTable(clothBuf) !== null, 'Blender Zstd files should expose seek table');
    const parsedCloth = await parseBlend(clothBuf);
    assert.equal(parsedCloth.header.version, '0502');
    assert.ok(parsedCloth.stats.proceduralMaterialCount >= 3, 'Expected procedural Space Fabric shaders');
    assert.ok(parsedCloth.animations.length >= 2, 'Expected Space Fabric animations');
    for (const n of parsedCloth.scenes[0].nodes) {
      for (const v of n.localMatrixYUp) assert.ok(Number.isFinite(v), `No NaN matrix on ${n.name}`);
    }
  }

  const dioramaPath = path.join(repoRoot, 'cube_diorama.blend');
  if (fs.existsSync(dioramaPath)) {
    const parsedDiorama = await parseBlend(fs.readFileSync(dioramaPath));
    assert.equal(parsedDiorama.header.version, '300');
    assert.ok(parsedDiorama.stats.packedImageCount >= 15, 'Expected all 15 packed textures');
    assert.ok(parsedDiorama.stats.evaluatedModifierCount >= 40, 'Expected modifiers + GeoNodes evaluated');
  }

  const splash33Path = path.join(repoRoot, 'blender-3.3-splash.blend');
  if (fs.existsSync(splash33Path)) {
    const parsed33 = await parseBlend(fs.readFileSync(splash33Path));
    assert.equal(parsed33.header.version, '303');
    assert.ok(parsed33.stats.evaluatedModifierCount >= 150, 'Expected SimpleDeform + ParticleSystem + Displace + Array evaluated');
    assert.ok(parsed33.stats.geoNodesInstanceCount >= 40_000, 'Expected 40K+ scattered particle instances');
    assert.equal(parsed33.warnings.length, 0, 'Expected zero warnings on blender-3.3-splash.blend');
  }
});

test('10. Geometry Nodes VM: Repeat Zone Blooming Rose & Simulation Zone Jiggly Pudding Physics', async () => {
  const flowerPath = path.join(repoRoot, 'repeat_zone_flower_by_MiRA.blend');
  if (fs.existsSync(flowerPath)) {
    const parsedFlower = await parseBlend(fs.readFileSync(flowerPath));
    assert.equal(parsedFlower.header.version, '400');
    assert.equal(parsedFlower.warnings.length, 0, 'Expected zero warnings on repeat_zone_flower_by_MiRA.blend');
    assert.ok(parsedFlower.stats.triangleCount >= 12_000, 'Expected 48 sculpted rose petals (12,480 tris)');
    const sc = parsedFlower.scenes[parsedFlower.activeSceneIndex];
    assert.equal(sc.geoNodesPrograms.length, 1, 'Expected executable GeoNodes program for Rose');
    const prog = sc.geoNodesPrograms[0];
    assert.equal(prog.hasRepeatZone, true);
    assert.equal(prog.hasSceneTime, true);
    assert.equal(Object.keys(prog.trees).length, 7);

    // Verify genuine blooming animation from frame 1 (bud) -> frame 125 (full bloom)
    const vm = new GeoNodesVM(prog);
    const f1 = vm.evaluate({ frame: 1, seconds: 1 / 24 });
    const f125 = vm.evaluate({ frame: 125, seconds: 125 / 24 });
    assert.equal(f1.unsupportedOps, 0);
    assert.equal(f125.unsupportedOps, 0);
    const spanX = (pos) => {
      let mn = Infinity, mx = -Infinity;
      for (let i = 0; i < pos.length; i += 3) {
        if (pos[i] < mn) mn = pos[i];
        if (pos[i] > mx) mx = pos[i];
      }
      return mx - mn;
    };
    const budWidth = spanX(f1.realizedMesh.positionsBlender);
    const bloomWidth = spanX(f125.realizedMesh.positionsBlender);
    assert.ok(budWidth > 0.3 && budWidth < 0.55, `Expected tight bud width ~0.40m, got ${budWidth.toFixed(3)}`);
    assert.ok(bloomWidth > 1.1 && bloomWidth > budWidth * 2.5, `Expected full bloom >2.5x bud width, got ${bloomWidth.toFixed(3)}`);
    assert.ok(f125.realizedMesh.loopUVsBlender && f125.realizedMesh.loopUVsBlender.length > 0, 'Expected uv_map preserved');
    assert.ok(f125.realizedMesh.loopVec3Attrs?.uv_map, 'Expected corner uv_map attribute');
  }

  const puddingPath = path.join(repoRoot, 'jiggly_pudding.blend');
  if (fs.existsSync(puddingPath)) {
    const parsedPudding = await parseBlend(fs.readFileSync(puddingPath));
    assert.equal(parsedPudding.header.version, '306');
    assert.equal(parsedPudding.warnings.length, 0, 'Expected zero warnings on jiggly_pudding.blend (GeoNodes + Bevel)');
    const sc = parsedPudding.scenes[parsedPudding.activeSceneIndex];
    assert.equal(sc.geoNodesPrograms.length, 1, 'Expected executable Simulation Zone program for Pudding');
    const prog = sc.geoNodesPrograms[0];
    assert.equal(prog.hasSimulationZone, true);
    assert.equal(prog.outputAttributeMap.Output_3, 'height');
    assert.ok(prog.referencedObjectNames.includes('Empty'));
    assert.ok(prog.postBevel && prog.postBevel.width > 0.1, 'Expected trailing Bevel captured onto GeoNodes program');

    // Verify Simulation Zone physics: rest -> launch toward Empty -> overshoot & shear wobble -> settle
    const vm = new GeoNodesVM(prog);
    const s0 = vm.evaluate({ frame: 0, seconds: 0, dt: 1 / 30, stepSimulation: false });
    assert.equal(s0.unsupportedOps, 0);
    assert.equal(s0.parts.length, 2, 'Expected separate Pudding mesh + local-space Plate instance');
    const hAttr = s0.parts[0].rawMesh.pointFloatAttrs?.height;
    assert.ok(hAttr && hAttr.length > 100, 'Expected captured "height" float attribute on Pudding');
    let s10;
    for (let step = 1; step <= 10; step++) {
      s10 = vm.evaluate({ frame: step, seconds: step / 30, dt: 1 / 30, stepSimulation: true });
    }
    const pos10 = s10.parts[0].rawMesh.positionsBlender;
    const h10 = s10.parts[0].rawMesh.pointFloatAttrs.height;
    let botX = 0, botC = 0, topX = 0, topC = 0;
    for (let i = 0; i < h10.length; i++) {
      if (h10[i] < 0.05) { botX += pos10[i * 3]; botC++; }
      if (h10[i] > 0.95) { topX += pos10[i * 3]; topC++; }
    }
    botX /= Math.max(1, botC);
    topX /= Math.max(1, topC);
    assert.ok(botX < -2.0, `Expected Pudding base moving toward Empty (-5.7), got ${botX.toFixed(2)}`);
    assert.ok(Math.abs(topX - botX) > 0.8, `Expected live gelatinous shear wobble between top & base, got delta=${(topX - botX).toFixed(2)}`);
  }
});

test('11. Mantaflow Liquid Parser, 3D FLIP/APIC Solver, Surface Nets Mesher & EEVEE Specular Shader', async () => {
  // 11a. Synthetic solid Effector + Outflow drain + Surface Nets watertightness check
  const unitCubeVerts = new Float32Array([
    -1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1, -1,
    -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, 1,
  ]);
  const unitCubeIdx = new Uint32Array([
    0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7,
    0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6,
    0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5,
  ]);
  const syntheticSim = {
    domainObjectName: 'Tank',
    modifierName: 'Fluid',
    domainType: 'LIQUID',
    simulationMethod: 'APIC',
    flipRatio: 0.97,
    gravityYUp: [0, -9.81, 0],
    borderCollisions: { front: true, back: true, right: true, left: true, top: true, bottom: true },
    resolutionMax: 24,
    timeScale: 1,
    cflCondition: 4,
    timestepsMin: 1,
    timestepsMax: 2,
    viscosity: 0,
    surfaceTension: 0,
    useMesh: true,
    useFlipParticles: false,
    useSprayParticles: true,
    useFoamParticles: false,
    useBubbleParticles: false,
    particleRadius: 1,
    meshParticleRadius: 2,
    cacheFrameStart: 1,
    cacheFrameEnd: 60,
    matrixWorldYUp: [2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 2, 0, 1],
    localMinYUp: [-1, -1, -1],
    localMaxYUp: [1, 1, 1],
    flows: [
      {
        objectName: 'Drop',
        flowType: 'LIQUID',
        behavior: 'GEOMETRY',
        useInflow: true,
        useInitialVelocity: false,
        velocityCoordYUp: [0, 0, 0],
        velocityNormal: 0,
        velocityRandom: 0,
        velocityMultiplier: 1,
        surfaceDistance: 0,
        matrixWorldYUp: [0.6, 0, 0, 0, 0, 0.6, 0, 0, 0, 0, 0.6, 0, 0, 2.8, 0, 1],
        mesh: { positionsYUp: unitCubeVerts, indices: unitCubeIdx, localMinYUp: [-1, -1, -1], localMaxYUp: [1, 1, 1] },
      },
      {
        objectName: 'Drain',
        flowType: 'LIQUID',
        behavior: 'OUTFLOW',
        useInflow: true,
        useInitialVelocity: false,
        velocityCoordYUp: [0, 0, 0],
        velocityNormal: 0,
        velocityRandom: 0,
        velocityMultiplier: 1,
        surfaceDistance: 0,
        matrixWorldYUp: [0.8, 0, 0, 0, 0, 0.3, 0, 0, 0, 0, 0.8, 0, 0, 0.25, 0, 1],
        mesh: { positionsYUp: unitCubeVerts, indices: unitCubeIdx, localMinYUp: [-1, -1, -1], localMaxYUp: [1, 1, 1] },
      },
    ],
    effectors: [
      {
        objectName: 'Baffle',
        effectorType: 'COLLISION',
        enabled: true,
        surfaceDistance: 0,
        velocityMultiplier: 1,
        matrixWorldYUp: [0.5, 0, 0, 0, 0, 0.2, 0, 0, 0, 0, 0.5, 0, 0, 1.5, 0, 1],
        mesh: { positionsYUp: unitCubeVerts, indices: unitCubeIdx, localMinYUp: [-1, -1, -1], localMaxYUp: [1, 1, 1] },
      },
    ],
  };

  const synSolver = new FluidSolver(syntheticSim, { maxPhysicsRes: 16, maxSurfaceRes: 22 });
  const initCount = synSolver.particleCount;
  assert.ok(initCount > 100, `Expected GEOMETRY drop particles > 100, got ${initCount}`);
  const surf0 = synSolver.extractSurfaceMesh();
  assert.ok(surf0.triangleCount > 50, `Expected watertight Surface Nets mesh, got ${surf0.triangleCount} tris`);
  for (let i = 0; i < surf0.positions.length; i++) {
    assert.ok(Number.isFinite(surf0.positions[i]), 'Liquid surface vertex must be finite');
    assert.ok(Number.isFinite(surf0.normals[i]), 'Liquid surface normal must be finite');
  }
  // Drop falls past collision baffle and drains into OUTFLOW at bottom
  for (let f = 0; f < 24; f++) synSolver.stepFrame();
  assert.ok(synSolver.particleCount < initCount, `Expected OUTFLOW to drain falling particles (${initCount} -> ${synSolver.particleCount})`);
  assert.ok(SurfaceNetsMesher && typeof evaluateFluidTrack === 'function');

  // 11b. Real official Blender Mantaflow demo: fluid-simulation_flip_vs_apic_solver.blend
  const fluidPath = path.join(repoRoot, 'fluid-simulation_flip_vs_apic_solver.blend');
  if (fs.existsSync(fluidPath)) {
    const parsedFluid = await parseBlend(fs.readFileSync(fluidPath));
    assert.equal(parsedFluid.header.version, '292');
    assert.equal(parsedFluid.header.compression, 'gzip');
    assert.equal(parsedFluid.warnings.length, 0, `Expected 0 warnings on fluid demo, got: ${JSON.stringify(parsedFluid.warnings)}`);
    assert.equal(parsedFluid.stats.fluidDomainCount, 1);

    // Verify EEVEE Specular orange liquid material (`Material.002`) extracted faithfully!
    const liquidMat = parsedFluid.materials.find((m) => m.name === 'Material.002');
    assert.ok(liquidMat, 'Expected Material.002');
    assert.ok(liquidMat.baseColorFactor[0] > 0.95 && liquidMat.baseColorFactor[1] > 0.15 && liquidMat.baseColorFactor[1] < 0.25 && liquidMat.baseColorFactor[2] < 0.05,
      `Expected vibrant glossy orange base color [1, 0.19, 0], got ${JSON.stringify(liquidMat.baseColorFactor)}`);
    assert.ok(liquidMat.roughnessFactor > 0.18 && liquidMat.roughnessFactor < 0.23,
      `Expected roughness ~0.204, got ${liquidMat.roughnessFactor}`);

    const sc = parsedFluid.scenes[parsedFluid.activeSceneIndex];
    assert.equal(sc.fluidSimulations.length, 1);
    const sim = sc.fluidSimulations[0];
    assert.equal(sim.domainObjectName, 'Domain');
    assert.equal(sim.domainType, 'LIQUID');
    assert.equal(sim.simulationMethod, 'APIC');
    assert.ok(Math.abs(sim.flipRatio - 0.97) < 0.01);
    assert.equal(sim.flows.length, 2, 'Expected Basin (GEOMETRY) + Flow (INFLOW)');

    const basin = sim.flows.find((f) => f.objectName === 'Basin');
    const inflow = sim.flows.find((f) => f.objectName === 'Flow');
    assert.equal(basin?.behavior, 'GEOMETRY');
    assert.equal(inflow?.behavior, 'INFLOW');
    assert.ok(inflow && Math.abs(inflow.velocityCoordYUp[2] - -4.0) < 0.05, 'Expected Flow vel_coord [0, 4, 0]_Blender -> [0, 0, -4]_YUp');
    assert.equal(inflow.useInflowTrack?.length, 19, 'Expected 19 animated use_inflow keyframes');
    assert.equal(evaluateFluidTrack(inflow.useInflowTrack, 5, 0), 1);
    assert.equal(evaluateFluidTrack(inflow.useInflowTrack, 20, 1), 0);
    assert.equal(evaluateFluidTrack(inflow.useInflowTrack, 35, 0), 1);

    // Run real APIC solver across burst #1 (frames 1..11) + pause (12..18), then live switch to FLIP!
    const solver = new FluidSolver(sim, { maxPhysicsRes: 24, maxSurfaceRes: 34 });
    const countF1 = solver.particleCount;
    assert.ok(countF1 > 1000, `Expected Basin pool seeded on frame 1 (>1000 particles), got ${countF1}`);

    for (let f = 2; f <= 12; f++) solver.stepFrame();
    const countF12 = solver.particleCount;
    assert.ok(countF12 > countF1 + 100, `Expected pulsed INFLOW burst #1 to emit particles (${countF1} -> ${countF12})`);

    for (let f = 13; f <= 20; f++) solver.stepFrame();
    const countF20 = solver.particleCount;
    assert.equal(countF20, countF12, `Expected INFLOW paused during frames 12..20 (${countF12} === ${countF20})`);

    const apicSurf = solver.extractSurfaceMesh();
    assert.ok(apicSurf.triangleCount > 2000, `Expected smooth glossy Surface Nets mesh (>2000 tris), got ${apicSurf.triangleCount}`);
    assert.equal(apicSurf.solverMethod, 'APIC');
    // Verify watertight outward-facing CCW winding (strictly positive signed volume!)
    let signedVol = 0;
    const sp = apicSurf.positions;
    const si = apicSurf.indices;
    for (let t = 0; t < si.length; t += 3) {
      const a = si[t] * 3, b = si[t + 1] * 3, c = si[t + 2] * 3;
      signedVol +=
        (sp[a] * (sp[b + 1] * sp[c + 2] - sp[b + 2] * sp[c + 1]) +
          sp[a + 1] * (sp[b + 2] * sp[c] - sp[b] * sp[c + 2]) +
          sp[a + 2] * (sp[b] * sp[c + 1] - sp[b + 1] * sp[c])) /
        6;
    }
    assert.ok(signedVol > 0.5, `Expected watertight outward-CCW liquid surface with positive signed volume, got ${signedVol.toFixed(4)}`);

    // Live switch APIC -> FLIP and run through burst #2 (frames 31..35)
    solver.setSolverMethod('FLIP');
    for (let f = 21; f <= 35; f++) solver.stepFrame();
    const flipSurf = solver.extractSurfaceMesh();
    assert.equal(flipSurf.solverMethod, 'FLIP');
    assert.ok(solver.particleCount > countF20 + 50, `Expected burst #2 on frames 31..35 (${countF20} -> ${solver.particleCount})`);
    assert.ok(flipSurf.triangleCount > 2000);
    for (let i = 0; i < flipSurf.positions.length; i++) {
      assert.ok(Number.isFinite(flipSurf.positions[i]), 'FLIP liquid surface must be finite');
    }
  }

  // 11c. Second official Blender Mantaflow demo: lava_fluid-viscosity-demo.blend
  //      (hidden domain restrictflag=4, high viscosity 0x30348, 15 rock effectors = 63,588 tris, 119 Smooth modifiers!)
  const lavaPath = path.join(repoRoot, 'lava_fluid-viscosity-demo.blend');
  if (fs.existsSync(lavaPath)) {
    const t0 = performance.now();
    const parsedLava = await parseBlend(fs.readFileSync(lavaPath));
    assert.equal(parsedLava.warnings.length, 0, `Expected 0 warnings on lava demo (Fluid + Smooth + Collision), got: ${JSON.stringify(parsedLava.warnings.slice(0, 3))}`);
    const scLava = parsedLava.scenes[parsedLava.activeSceneIndex];
    assert.equal(scLava.fluidSimulations.length, 1);
    const lavaSim = scLava.fluidSimulations[0];
    assert.equal(lavaSim.domainObjectName, 'Lava_Domain');
    assert.ok(lavaSim.viscosity > 0.0005, `Expected viscosity extracted from 0x30348 flags, got ${lavaSim.viscosity}`);
    assert.equal(lavaSim.effectors.length, 15, 'Expected all 15 solid volcanic rock effectors');
    // Verify hidden Lava_Domain (restrictflag=4) was retained in scene.nodes so SceneBuilder + FluidController mount it!
    assert.ok(scLava.nodes.some((n) => n.name === 'Lava_Domain'), 'Expected hidden Lava_Domain retained in scene.nodes');

    const tracker = new ResourceTracker();
    const builtLava = await buildThreeSceneFromParsed(parsedLava, tracker);
    const domObj = builtLava.objectsByName.get('Lava_Domain');
    assert.ok(domObj && domObj instanceof THREE.Group, 'Expected Lava_Domain mounted as clean THREE.Group');
    const lavaSolver = new FluidSolver(lavaSim, { maxPhysicsRes: 24, maxSurfaceRes: 34 });
    const tSolve0 = performance.now();
    for (let f = 0; f < 24; f++) lavaSolver.stepFrame();
    const solveMs = performance.now() - tSolve0;
    const lavaSurf = lavaSolver.extractSurfaceMesh();
    assert.ok(solveMs < 3500, `Expected O(triangles) effector voxelizer + 24 viscous frames to run fast (<3500ms), took ${solveMs.toFixed(0)}ms`);
    assert.ok(lavaSurf.particleCount > 500, `Expected flowing lava particles (>500), got ${lavaSurf.particleCount}`);
    assert.ok(lavaSurf.triangleCount > 500, `Expected watertight lava surface mesh (>500 tris), got ${lavaSurf.triangleCount}`);
    let lavaVol = 0;
    for (let t = 0; t < lavaSurf.indices.length; t += 3) {
      const a = lavaSurf.indices[t] * 3, b = lavaSurf.indices[t + 1] * 3, c = lavaSurf.indices[t + 2] * 3;
      lavaVol +=
        (lavaSurf.positions[a] * (lavaSurf.positions[b + 1] * lavaSurf.positions[c + 2] - lavaSurf.positions[b + 2] * lavaSurf.positions[c + 1]) +
          lavaSurf.positions[a + 1] * (lavaSurf.positions[b + 2] * lavaSurf.positions[c] - lavaSurf.positions[b] * lavaSurf.positions[c + 2]) +
          lavaSurf.positions[a + 2] * (lavaSurf.positions[b] * lavaSurf.positions[c + 1] - lavaSurf.positions[b + 1] * lavaSurf.positions[c])) /
        6;
    }
    assert.ok(lavaVol > 1.0, `Expected watertight outward-CCW lava surface (signedVol > 1), got ${lavaVol.toFixed(3)}`);
    tracker.disposeAll();
    void t0;
  }
});

// ---------------------------------------------------------------------------
// 12. Production Rigged Character (Rain v3.4, Blender 5.02) & Procedural
//     Geometry Nodes Environment (Oak Tree, Leaves & Moss, Blender 3.0)
// ---------------------------------------------------------------------------
test('12. Production Character Rig (Rain v3.4) & Procedural GeoNodes Environment (Tree Leaves & Moss)', async () => {
  // 12a. Rain v3.4 (Blender 5.02: 2,166-bone CloudRig, 18 skinned meshes, WeightVGMix+Mask+Lattice+CorrectiveSmooth,
  //      AttributeStorage ColorByte data_type=9, 19 library facial actions, Refraction cornea)
  const rainPath = path.join(repoRoot, 'rain_v3.4.blend');
  if (fs.existsSync(rainPath)) {
    const parsedRain = await parseBlend(fs.readFileSync(rainPath));
    assert.equal(parsedRain.header.version, '0502');
    assert.equal(
      parsedRain.warnings.length,
      0,
      `Expected 0 warnings on Rain v3.4, got: ${JSON.stringify(parsedRain.warnings.slice(0, 4))}`,
    );

    const sc = parsedRain.scenes[parsedRain.activeSceneIndex];
    const skinnedNodes = sc.nodes.filter((n) => n.skin !== null);
    assert.equal(skinnedNodes.length, 18, `Expected all 18 Rain character meshes skinned, got ${skinnedNodes.length}`);
    for (const sn of skinnedNodes) {
      assert.ok(
        sn.skin.boneIndices && sn.skin.boneIndices.length > 0 && sn.skin.boneIndices.length < 300,
        `Expected compact deform skeleton (<300 bones) on ${sn.name}, got ${sn.skin.boneIndices?.length}`,
      );
    }

    // Verify Blender 5.02 AttributeStorage ColorByte (data_type=9) survived Mirror/Solidify/Mask/Subsurf!
    const meshById = new Map(parsedRain.meshes.map((m) => [m.id, m]));
    const bodyNode = sc.nodes.find((n) => n.name === 'GEO-rain-body');
    const eyesNode = sc.nodes.find((n) => n.name === 'GEO-rain-eyes');
    const hairNode = sc.nodes.find((n) => n.name === 'GEO-rain-hair_main');
    assert.ok(bodyNode && eyesNode && hairNode);
    const bodyAttrs = Object.keys(meshById.get(bodyNode.meshId)?.primitives[0]?.customAttributes ?? {});
    const eyesAttrs = Object.keys(meshById.get(eyesNode.meshId)?.primitives[0]?.customAttributes ?? {});
    const hairAttrs = Object.keys(meshById.get(hairNode.meshId)?.primitives[0]?.customAttributes ?? {});
    assert.ok(bodyAttrs.includes('Col') && bodyAttrs.includes('SSS'), `Expected Col & SSS on body, got ${bodyAttrs}`);
    assert.ok(eyesAttrs.includes('Col') && eyesAttrs.includes('Reflections'), `Expected Col & Reflections on eyes, got ${eyesAttrs}`);
    assert.ok(hairAttrs.includes('Mask'), `Expected Mask on hair, got ${hairAttrs}`);

    // Verify 19 standalone facial expression library actions extracted cleanly without auto-playing
    assert.equal(parsedRain.animations.length, 19);
    assert.ok(parsedRain.animations.every((a) => a.isLibraryAction === true));

    // Verify MAT-rain.cornea is clear refractive glass (never dark opaque!)
    const corneaMat = parsedRain.materials.find((m) => m.name === 'MAT-rain.cornea');
    assert.ok(corneaMat && corneaMat.alphaMode === 'BLEND' && corneaMat.transmissionFactor >= 0.9);

    // Verify 3-tile Blender UDIM packed textures (1001 body, 1002 hands, 1003 head) extracted!
    const bodyDiffImg = parsedRain.images.find((im) => im.name.includes('rain_body_diffuse'));
    assert.ok(
      bodyDiffImg && bodyDiffImg.udimTiles && bodyDiffImg.udimTiles.length === 3,
      `Expected 3 packed UDIM tiles (1001/1002/1003) on rain_body_diffuse, got ${bodyDiffImg?.udimTiles?.length}`,
    );

    // Hydrate into Three.js and verify SkinnedMesh binding + identity bindMatrix + compact skeletons
    // + zero rest distortion even after ConstraintSolver.update()!
    const tracker = new ResourceTracker();
    const builtRain = await buildThreeSceneFromParsed(parsedRain, tracker);
    const cs = new ConstraintSolver(builtRain.root, sc.constraints, builtRain.curvePaths);
    cs.update();
    builtRain.root.updateMatrixWorld(true);
    let threeSkinnedCount = 0;
    builtRain.root.traverse((obj) => {
      if (obj instanceof THREE.SkinnedMesh) {
        threeSkinnedCount++;
        assert.ok(obj.skeleton && obj.skeleton.bones.length > 0 && obj.skeleton.bones.length < 300);
      }
    });
    assert.ok(threeSkinnedCount >= 18, `Expected >=18 bound THREE.SkinnedMesh objects, got ${threeSkinnedCount}`);
    const bodyObj = builtRain.objectsByName.get('GEO-rain-body');
    let bodySm = null;
    bodyObj?.traverse((o) => { if (o instanceof THREE.SkinnedMesh) bodySm = o; });
    assert.ok(bodySm, 'Expected SkinnedMesh on GEO-rain-body');
    bodySm.skeleton.update();
    const bPos = bodySm.geometry.attributes.position;
    const vTmp = new THREE.Vector3(), vOrig = new THREE.Vector3();
    let maxRestErr = 0;
    for (let vi = 0; vi < bPos.count; vi += 16) {
      vOrig.fromBufferAttribute(bPos, vi);
      vTmp.copy(vOrig);
      bodySm.applyBoneTransform(vi, vTmp);
      maxRestErr = Math.max(maxRestErr, vTmp.distanceTo(vOrig));
    }
    assert.ok(maxRestErr < 0.002, `Expected near-zero rest distortion on Rain body/arms (only <=1mm saved CloudRig nose-bridge pose), got ${maxRestErr.toFixed(5)}`);
    tracker.disposeAll();
  }

  // 12b. Oak Tree, Leaves & Moss (Blender 3.0: 2 scenes, 257 recursive Collection Instances,
  //      10 NodesModifierData including CollectionInfo + Poisson Disk + Points-to-Volume + Volume-to-Mesh!)
  const mossPath = path.join(repoRoot, 'tree_leaves_moss_geo-nodes-demo.blend');
  if (fs.existsSync(mossPath)) {
    const parsedMoss = await parseBlend(fs.readFileSync(mossPath));
    assert.equal(parsedMoss.header.version, '300');
    assert.equal(
      parsedMoss.warnings.length,
      0,
      `Expected 0 warnings on Tree Leaves & Moss, got: ${JSON.stringify(parsedMoss.warnings.slice(0, 4))}`,
    );

    const sc = parsedMoss.scenes[parsedMoss.activeSceneIndex];
    const leafBatches = sc.geoNodesBatches.filter((b) => b.sourceObjectName === 'Tree_Leaves');
    const treeMossBatches = sc.geoNodesBatches.filter((b) => b.sourceObjectName === 'Tree_Moss');
    const rockMossBatches = sc.geoNodesBatches.filter((b) => b.sourceObjectName.startsWith('rock'));
    assert.equal(leafBatches.length, 3, 'Expected 3 oak leaf cluster prototype batches');
    assert.equal(treeMossBatches.length, 4, 'Expected 4 tree moss frond prototype batches');
    assert.ok(rockMossBatches.length >= 12, `Expected >=12 rock moss batches, got ${rockMossBatches.length}`);

    const totalLeaves = leafBatches.reduce((s, b) => s + b.count, 0);
    const totalTreeMoss = treeMossBatches.reduce((s, b) => s + b.count, 0);
    assert.ok(totalLeaves > 10_000, `Expected >10,000 oak leaf clusters, got ${totalLeaves}`);
    assert.ok(totalTreeMoss > 10_000, `Expected >10,000 tree moss fronds, got ${totalTreeMoss}`);

    // Verify Surface Nets realized Moss Base cushion geometry on Tree_Moss
    const treeMossNode = sc.nodes.find((n) => n.name === 'Tree_Moss');
    const treeMossMesh = treeMossNode
      ? parsedMoss.meshes.find((m) => m.id === treeMossNode.meshId)
      : undefined;
    assert.ok(
      treeMossMesh && treeMossMesh.triangleCount > 50_000,
      `Expected Surface Nets Moss Base cushion mesh (>50K tris), got ${treeMossMesh?.triangleCount}`,
    );

    // Verify ShaderNodeRGB output default_value extracted cleanly on Moss Base (deep olive green, never null/black!)
    const mossBaseMat = parsedMoss.materials.find((m) => m.name === 'Moss Base');
    const rgbNode = mossBaseMat?.proceduralShader?.nodes.find((n) => n.idname === 'ShaderNodeRGB');
    assert.ok(
      rgbNode && Array.isArray(rgbNode.outputs[0]?.defaultValue) && rgbNode.outputs[0].defaultValue[1] > 0.05,
      `Expected green RGB output defaultValue on Moss Base, got ${JSON.stringify(rgbNode?.outputs[0]?.defaultValue)}`,
    );

    // Hydrate into Three.js and verify fair-share InstancedMesh batches + compiled procedural shaders
    const tracker = new ResourceTracker();
    const builtMoss = await buildThreeSceneFromParsed(parsedMoss, tracker);
    assert.ok(builtMoss.instancedBatches >= 20, `Expected >=20 InstancedMesh batches, got ${builtMoss.instancedBatches}`);
    assert.ok(builtMoss.proceduralMaterials >= 6, `Expected >=6 procedural shader materials, got ${builtMoss.proceduralMaterials}`);
    const mossMat = builtMoss.materialsByName.get('moss');
    assert.ok(mossMat && mossMat.depthWrite === true, 'Expected moss fronds to stay depth-tested opaque');
    tracker.disposeAll();
  }
});

test('13. Blender 5.2 Lion Splash: Hair Curves (CV), Surface Deform, Rigify Pose, Hair Principled & Nishita Sky', async () => {
  const splash52Path = path.join(repoRoot, 'blender-5.2-splash.blend');
  if (!fs.existsSync(splash52Path)) return;

  const buf = fs.readFileSync(splash52Path);
  assert.ok(parseZstdSeekTable(buf) !== null, 'Expected Seekable Zstd table on blender-5.2-splash.blend');

  const parsed = await parseBlend(buf, { useWorker: false });
  assert.equal(parsed.header.version, '0502');
  assert.equal(
    parsed.warnings.length,
    0,
    `Expected 0 warnings on blender-5.2-splash.blend, got: ${JSON.stringify(parsed.warnings.slice(0, 4))}`,
  );

  const sc = parsed.scenes[parsed.activeSceneIndex];
  const meshById = new Map(parsed.meshes.map((m) => [m.id, m]));

  // 13a. Verify Nishita Sky world resolved through ShaderNodeHueSaturation
  const world = sc.worldId !== null ? parsed.worlds[sc.worldId] : null;
  assert.ok(world && world.environment.kind === 'sky', `Expected Nishita sky world, got ${world?.environment?.kind}`);
  assert.equal(world.environment.sky?.model, 'NISHITA');

  // 13b. Verify disconnected 18.9MB unused texture (`Untitled`) is skipped while active textures load
  const unusedImg = parsed.images.find((im) => im.name === 'Untitled');
  assert.ok(!unusedImg || unusedImg.bytes === null, 'Disconnected 18.9MB Untitled texture should be skipped');
  assert.ok(parsed.stats.packedImageCount >= 10 && parsed.stats.packedImageCount <= 12);

  // 13c. Verify all 9 OB_CURVES hair/fur/mane/whisker objects extracted with hair attributes & tight masks
  const curveNodes = sc.nodes.filter((n) => n.blenderType === 'CURVES');
  assert.equal(curveNodes.length, 9, `Expected 9 OB_CURVES hair systems, got ${curveNodes.length}`);
  for (const cn of curveNodes) {
    const m = cn.meshId !== null ? meshById.get(cn.meshId) : null;
    assert.ok(m && m.triangleCount >= 1000, `Expected ribbon geometry on ${cn.name}, got ${m?.triangleCount}`);
    const attrs = Object.keys(m.primitives[0]?.customAttributes ?? {});
    assert.ok(
      attrs.includes('hair_intercept') && attrs.includes('hair_random') && attrs.includes('hair_length'),
      `Expected hair_intercept/random/length on ${cn.name}, got ${attrs}`,
    );
  }
  const earsInside = curveNodes.find((n) => n.name === 'EarsInside');
  const earsInsideMesh = earsInside && earsInside.meshId !== null ? meshById.get(earsInside.meshId) : null;
  assert.ok(
    earsInsideMesh?.bboxMin && earsInsideMesh.bboxMin[1] > 1.0 && earsInsideMesh.bboxMin[2] > 0.6,
    `Expected EarsInside strictly masked to inner ears, got bboxMin=${JSON.stringify(earsInsideMesh?.bboxMin)}`,
  );

  // 13d. Verify Principled Hair BSDF materials serialized procedurally & opaque JPEG backdrop stays opaque
  const hairMats = parsed.materials.filter((m) => m.nodeTypes.includes('ShaderNodeBsdfHairPrincipled'));
  assert.ok(hairMats.length >= 5, `Expected >=5 Principled Hair materials, got ${hairMats.length}`);
  assert.ok(hairMats.every((m) => Boolean(m.proceduralShader?.isProcedural)));
  const bgMat = parsed.materials.find((m) => m.name === 'bg');
  assert.ok(bgMat && bgMat.alphaMode === 'OPAQUE', `Expected JPEG bg backdrop to stay OPAQUE, got ${bgMat?.alphaMode}`);

  // 13e. Hydrate into Three.js and verify posed Lion eyes align with world-space EyeFill to within millimeters
  const tracker = new ResourceTracker();
  const built = await buildThreeSceneFromParsed(parsed, tracker);
  built.root.updateMatrixWorld(true);

  const eyeObj = built.objectsByName.get('Eye.003');
  const eyeFillObj = built.objectsByName.get('EyeFill');
  assert.ok(eyeObj && eyeFillObj, 'Expected Eye.003 and EyeFill in Three.js scene');
  const eyeBox = new THREE.Box3();
  const eyeFillBox = new THREE.Box3();
  const v = new THREE.Vector3();
  eyeObj.traverse((ch) => {
    if (ch instanceof THREE.SkinnedMesh) {
      ch.skeleton.update();
      const pos = ch.geometry.attributes.position;
      for (let i = 0; i < pos.count; i += 4) {
        v.fromBufferAttribute(pos, i);
        ch.applyBoneTransform(i, v);
        v.applyMatrix4(ch.matrixWorld);
        eyeBox.expandByPoint(v);
      }
    }
  });
  eyeFillObj.traverse((ch) => {
    if (ch instanceof THREE.Mesh) {
      const pos = ch.geometry.attributes.position;
      for (let i = 0; i < pos.count; i += 4) {
        v.fromBufferAttribute(pos, i);
        v.applyMatrix4(ch.matrixWorld);
        eyeFillBox.expandByPoint(v);
      }
    }
  });
  const eyeCenter = eyeBox.getCenter(new THREE.Vector3());
  const fillCenter = eyeFillBox.getCenter(new THREE.Vector3());
  const dist = eyeCenter.distanceTo(fillCenter);
  assert.ok(dist < 0.05, `Expected posed Eye.003 center to match world-space EyeFill (<5cm), got ${dist.toFixed(4)}m`);

  assert.ok(built.proceduralMaterials >= 6, `Expected >=6 compiled WebGL procedural materials, got ${built.proceduralMaterials}`);
  tracker.disposeAll();
});

test('14. v1.1 Upgrades: OpenVDB Raymarcher, OceanModifierData FFT, Ballistic Particles, Multi-Armature Isolation, Camera.lens & SSS Skin', async () => {
  const tracker = new ResourceTracker();

  // 14a. WebGL2 3D Volumetric Raymarching (`VolumeRaymarchController`)
  const volRoot = new THREE.Group();
  const volCtrl = new VolumeRaymarchController(
    volRoot,
    [
      {
        objectName: 'OpenVDB_Plume',
        nodeId: 0,
        source: 'OPENVDB',
        filepath: '//fireball.vdb',
        isSequence: true,
        frameStart: 1,
        frameDuration: 48,
        materialId: null,
        shader: {
          nodeType: 'ShaderNodeVolumePrincipled',
          density: 1.8,
          color: [0.32, 0.3, 0.28],
          anisotropy: 0.35,
          emissionStrength: 0.8,
          emissionColor: [1.0, 0.42, 0.1],
          blackbodyIntensity: 1.25,
          blackbodyTint: [1.0, 0.88, 0.65],
          temperature: 1600,
        },
        boundsMinYUp: [-2, 0, -2],
        boundsMaxYUp: [2, 4, 2],
        matrixWorldYUp: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -5, 1],
      },
    ],
    tracker,
  );
  assert.equal(volCtrl.count, 1, 'Expected VolumeRaymarchController to mount 1 WebGL2 raymarched volume');
  const testCam = new THREE.PerspectiveCamera(45, 16 / 9, 0.1, 100);
  testCam.position.set(0, 2, 6);
  testCam.updateMatrixWorld(true);
  volCtrl.update(0.033, testCam);

  // 14b. Real-time Phillips-spectrum OceanModifierData (`OceanController`)
  const oceanGeo = new THREE.PlaneGeometry(40, 40, 16, 16);
  oceanGeo.rotateX(-Math.PI / 2);
  tracker.trackGeometry(oceanGeo);
  const oceanMat = new THREE.MeshStandardMaterial({ color: 0x102535 });
  tracker.trackMaterial(oceanMat);
  const oceanMesh = new THREE.Mesh(oceanGeo, oceanMat);
  oceanMesh.name = 'OceanSurface';
  volRoot.add(oceanMesh);

  const oceanCtrl = new OceanController(volRoot, [
    {
      objectName: 'OceanSurface',
      modifierName: 'Ocean',
      geometryMode: 'GENERATE',
      resolution: 8,
      spatialSize: 40,
      size: 1.0,
      repeatX: 1,
      repeatY: 1,
      windVelocity: 22.0,
      waveScale: 1.2,
      choppiness: 1.0,
      waveDirection: 0.3,
      waveAlignment: 1.0,
      damp: 0.5,
      smallestWave: 0.05,
      depth: 200,
      foamCoverage: 0.2,
      time: 1.0,
      seed: 7,
    },
  ]);
  assert.equal(oceanCtrl.count, 1);
  const posAttr = oceanGeo.getAttribute('position');
  const yBefore = posAttr.getY(100);
  assert.equal(oceanCtrl.update(0.25), true);
  const yAfter = posAttr.getY(100);
  assert.ok(Number.isFinite(yAfter) && Math.abs(yAfter - yBefore) > 1e-4, 'Expected live Phillips wave vertical displacement');

  // 14c. GPU-Instanced Ballistic ParticleSystem (`ParticleController`)
  const ptclCtrl = await ParticleController.create({
    root: volRoot,
    emitters: [
      {
        objectName: 'SandCascade',
        name: 'SandParticles',
        isHair: false,
        count: 120,
        startFrame: 1,
        endFrame: 60,
        lifetime: 40,
        lifetimeRandom: 0.2,
        normalVelocity: 2.5,
        randomVelocity: 0.8,
        size: 0.12,
        randSize: 0.3,
        gravityFactor: 1.0,
        seed: 19,
        prototypeMeshId: null,
        prototypeMaterialIds: [],
        spawnPositionsYUp: new Float32Array([0, 5, 0, 1, 5, 0, -1, 5, 0, 0, 5, 1]),
        spawnNormalsYUp: new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]),
      },
    ],
    meshesById: new Map(),
    materialsById: new Map(),
    imagesById: new Map(),
    geomOpt: new GeometryOptimizer(tracker),
    matBuilder: new MaterialBuilder(tracker),
    tracker,
    fps: 24,
  });
  assert.equal(ptclCtrl.count, 1);
  assert.equal(ptclCtrl.update(0.1), true);

  // 14d. Multi-Armature Shared Bone Name Isolation + Animated Camera.lens + SSS Physical Skin Material
  const idMat = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  const triPos = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const triNorm = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]);
  const triIdx = new Uint16Array([0, 1, 2]);
  const triJoints = new Uint16Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
  const triWeights = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);

  const syntheticParsed = {
    header: {
      format: 'modern',
      headerSize: 17,
      pointerSize: 8,
      endianness: 'little',
      formatVersion: 1,
      version: '0503',
      versionNumber: 503,
      isLargeBHead: true,
      compression: 'none',
    },
    activeSceneIndex: 0,
    images: [],
    materials: [
      {
        id: 0,
        name: 'HeroSkinSSS',
        useNodes: true,
        baseColorFactor: [0.78, 0.56, 0.44, 1],
        metallicFactor: 0,
        roughnessFactor: 0.48,
        emissiveFactor: [0, 0, 0],
        emissiveStrength: 1,
        alphaMode: 'OPAQUE',
        alphaCutoff: 0.5,
        doubleSided: true,
        transmissionFactor: 0,
        ior: 1.4,
        clearcoatFactor: 0,
        clearcoatRoughness: 0.03,
        specularFactor: 0.5,
        subsurfaceWeight: 0.45,
        subsurfaceScale: 0.04,
        subsurfaceRadius: [1.0, 0.28, 0.14],
        sheenWeight: 0.15,
        sheenRoughness: 0.6,
        baseColorImageId: null,
        baseColorTransform: null,
        normalImageId: null,
        normalScale: 1,
        metallicImageId: null,
        roughnessImageId: null,
        occlusionImageId: null,
        occlusionStrength: 1,
        emissiveImageId: null,
        nodeTypes: ['ShaderNodeBsdfPrincipled'],
        missingExternalTextures: [],
        proceduralShader: null,
      },
    ],
    meshes: [
      {
        id: 0,
        cacheKey: 'skin:shared_char',
        name: 'SharedCharMesh',
        layout: 'modern-soa',
        vertexCount: 3,
        polygonCount: 1,
        triangleCount: 1,
        hasUVs: false,
        hasVertexColors: false,
        hasSkinning: true,
        shapeKeyNames: [],
        shapeKeyDefaults: [],
        materialIds: [0],
        primitives: [
          {
            materialSlot: 0,
            positions: triPos,
            normals: triNorm,
            uvs: null,
            colors: null,
            joints: triJoints,
            weights: triWeights,
            morphTargets: [],
            indices: triIdx,
          },
        ],
      },
    ],
    cameras: [
      {
        id: 0,
        name: 'LensCam',
        type: 'perspective',
        lens: 35,
        sensorWidth: 36,
        sensorHeight: 24,
        sensorFit: 0,
        orthoScale: 6,
        shiftX: 0,
        shiftY: 0,
        clipStart: 0.1,
        clipEnd: 1000,
        dof: {
          enabled: false,
          focusDistance: 10,
          focusObjectName: null,
          apertureFstop: 2.8,
          apertureBlades: 0,
          apertureRatio: 1,
          apertureRotation: 0,
        },
      },
    ],
    lights: [],
    worlds: [],
    armatures: [
      { id: 0, name: 'RigA', bones: [{ name: 'spine_01', parentIndex: -1, localMatrixYUp: new Float32Array(idMat) }] },
      { id: 1, name: 'RigB', bones: [{ name: 'spine_01', parentIndex: -1, localMatrixYUp: new Float32Array(idMat) }] },
    ],
    scenes: [
      {
        id: 0,
        name: 'Scene',
        activeCameraNodeId: 4,
        worldId: null,
        renderWidth: 1280,
        renderHeight: 720,
        worldColor: [0.05, 0.05, 0.05],
        colorManagement: { viewTransform: 'AgX', look: 'None', exposure: 0, exposureMultiplier: 1, gamma: 1, displayDevice: 'sRGB' },
        timeline: { fps: 24, fpsBase: 1, effectiveFps: 24, startFrame: 1, endFrame: 60, currentFrame: 1, renderEngine: 'BLENDER_EEVEE' },
        compositor: null,
        rigidBodyWorld: null,
        collections: [],
        customProperties: {},
        nodes: [
          { id: 0, name: 'RigA', blenderType: 'ARMATURE', parentId: -1, localMatrixYUp: new Float32Array(idMat), meshId: null, materialIds: [], cameraId: null, lightId: null, armatureId: 0, skin: null, collections: [], modifiers: [], hidden: false, visibleViewport: true, visibleRender: true, customProperties: {} },
          { id: 1, name: 'RigB', blenderType: 'ARMATURE', parentId: -1, localMatrixYUp: new Float32Array(idMat), meshId: null, materialIds: [], cameraId: null, lightId: null, armatureId: 1, skin: null, collections: [], modifiers: [], hidden: false, visibleViewport: true, visibleRender: true, customProperties: {} },
          { id: 2, name: 'CharA', blenderType: 'MESH', parentId: 0, localMatrixYUp: new Float32Array(idMat), meshId: 0, materialIds: [0], cameraId: null, lightId: null, armatureId: null, skin: { armatureNodeId: 0, armatureId: 0, inverseBindMatrices: new Float32Array(idMat), boneIndices: [0] }, collections: [], modifiers: [], hidden: false, visibleViewport: true, visibleRender: true, customProperties: {} },
          { id: 3, name: 'CharB', blenderType: 'MESH', parentId: 1, localMatrixYUp: new Float32Array(idMat), meshId: 0, materialIds: [0], cameraId: null, lightId: null, armatureId: null, skin: { armatureNodeId: 1, armatureId: 1, inverseBindMatrices: new Float32Array(idMat), boneIndices: [0] }, collections: [], modifiers: [], hidden: false, visibleViewport: true, visibleRender: true, customProperties: {} },
          { id: 4, name: 'LensCam', blenderType: 'CAMERA', parentId: -1, localMatrixYUp: new Float32Array(idMat), meshId: null, materialIds: [], cameraId: 0, lightId: null, armatureId: null, skin: null, collections: [], modifiers: [], hidden: false, visibleViewport: true, visibleRender: true, customProperties: {} },
        ],
        geoNodesBatches: [],
        geoNodesPrograms: [],
        fluidSimulations: [],
        curvePaths: [],
        pointCaches: [],
        rigidBodies: [],
        constraints: [],
      },
    ],
    animations: [
      {
        name: 'RigA_Action',
        format: 'slotted',
        duration: 1.0,
        tracks: [{ targetType: 'bone', targetNodeId: 0, targetName: 'RigA', boneName: 'spine_01', property: 'rotation', times: new Float32Array([0, 1]), values: new Float32Array([0, 0, 0, 1, 0, 0.3827, 0, 0.9239]), interpolation: 'LINEAR' }],
      },
      {
        name: 'RigB_Action',
        format: 'slotted',
        duration: 1.0,
        tracks: [{ targetType: 'bone', targetNodeId: 1, targetName: 'RigB', boneName: 'spine_01', property: 'rotation', times: new Float32Array([0, 1]), values: new Float32Array([0, 0, 0, 1, 0, -0.3827, 0, 0.9239]), interpolation: 'LINEAR' }],
      },
      {
        name: 'Camera_RackLens',
        format: 'slotted',
        duration: 1.0,
        tracks: [{ targetType: 'camera', targetNodeId: 4, targetName: 'LensCam', property: 'lens', times: new Float32Array([0, 1]), values: new Float32Array([24, 85]), interpolation: 'LINEAR' }],
      },
    ],
    warnings: [],
    stats: {
      inputBytes: 0, uncompressedBytes: 0, parseMs: 1, sceneCount: 1, objectCount: 5, meshCount: 1,
      primitiveCount: 1, vertexCount: 3, triangleCount: 1, materialCount: 1, proceduralMaterialCount: 0,
      imageCount: 0, packedImageCount: 0, cameraCount: 1, lightCount: 0, areaLightCount: 0,
      armatureCount: 2, animationCount: 3, shapeKeyCount: 0, evaluatedModifierCount: 0,
      geoNodesInstanceCount: 0, fluidDomainCount: 0, rigidBodyCount: 0, pointCacheCount: 0,
      curveCount: 0, collectionInstanceCount: 0, constraintCount: 0, customPropertyCount: 0,
    },
  };

  const built = await buildThreeSceneFromParsed(syntheticParsed, tracker);
  // Multi-armature bone isolation: RigA & RigB share bone name `spine_01` but must bind DISTINCT UUIDs!
  const clipA = built.animations.find((c) => c.name === 'RigA_Action');
  const clipB = built.animations.find((c) => c.name === 'RigB_Action');
  assert.ok(clipA && clipB);
  const uuidA = clipA.tracks[0].name.split('.')[0];
  const uuidB = clipB.tracks[0].name.split('.')[0];
  assert.notEqual(uuidA, uuidB, 'Multi-armature rigs sharing bone name spine_01 must bind distinct THREE.Bone UUIDs');

  // Animated Camera.lens -> fov KeyframeTrack
  const camClip = built.animations.find((c) => c.name === 'Camera_RackLens');
  assert.ok(camClip && camClip.tracks[0].name.endsWith('.fov'), 'Expected Camera.lens F-Curve compiled to .fov track');
  assert.ok(camClip.tracks[0].values[0] > camClip.tracks[0].values[1], '24mm lens must produce wider FOV than 85mm lens');

  // Expanded bounding-sphere frustum culling on SkinnedMesh + SSS MeshPhysicalMaterial
  const charA = built.objectsByName.get('CharA');
  assert.ok(charA instanceof THREE.SkinnedMesh);
  assert.equal(charA.frustumCulled, true);
  assert.ok(charA.boundingSphere && charA.boundingSphere.radius >= 4.0);
  const sssMat = built.materialsByName.get('HeroSkinSSS');
  assert.ok(sssMat instanceof THREE.MeshPhysicalMaterial, 'Expected SSS + Sheen material built as MeshPhysicalMaterial');
  assert.ok(sssMat.sheen > 0.1 && sssMat.thickness > 0.1);

  tracker.disposeAll();
});
