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
  GeoNodesVM,
  parseBlend,
  parseZstdSeekTable,
  PlugBlendCompressionError,
  PlugBlendExtensionRegistry,
  PlugBlendFormatError,
  PlugBlendHeaderError,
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
} from '../dist/three.js';
import {
  PerformanceManager,
  resolvePerformanceSettings,
  ResourceTracker,
  StreamingManager,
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
