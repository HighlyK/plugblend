import './styles.css';
import * as THREE from 'three';
import {
  PlugBlendScene,
  type LoadedBlendAsset,
  type PerformancePreset,
  type PlugBlendFeature,
  type RenderMode,
  type ShadingMode,
  type ShadowQuality,
} from 'plugblend';

// Native binary `.blend` asset URLs — ZERO `.glb` / `.gltf` conversion!
import bugattiBlendUrl from '../../../scene.blend?url';

// Optional local 115MB fixture (excluded from GitHub repo due to 100MB file limit; discovered if present locally)
const optionalFixtures = import.meta.glob<string>('../../../fixtures/test.blend', {
  query: '?url',
  import: 'default',
  eager: true,
});
const beachBlendUrl: string | null = Object.values(optionalFixtures)[0] ?? null;

const ALL_FEATURES: Array<{ key: PlugBlendFeature; label: string }> = [
  { key: 'lighting', label: 'Lighting' },
  { key: 'shadows', label: 'Shadows' },
  { key: 'postProcessing', label: 'Post-FX / DoF' },
  { key: 'animations', label: 'Animations' },
  { key: 'scrollSync', label: 'Scroll Sync' },
  { key: 'physics', label: 'Physics' },
  { key: 'orbitControls', label: 'Orbit' },
  { key: 'autoResize', label: 'Auto Resize' },
  { key: 'debugHUD', label: 'Debug HUD' },
];

// DOM references
const assetSelect = document.getElementById('asset-select') as HTMLSelectElement;
const presetSelect = document.getElementById('preset-select') as HTMLSelectElement;
const sceneSelect = document.getElementById('scene-select') as HTMLSelectElement;
const cameraSelect = document.getElementById('camera-select') as HTMLSelectElement;
const shadingSelect = document.getElementById('shading-select') as HTMLSelectElement;

const btnFit = document.getElementById('btn-fit') as HTMLButtonElement;
const btnWorld = document.getElementById('btn-world') as HTMLButtonElement;
const btnHud = document.getElementById('btn-hud') as HTMLButtonElement;
const btnToggleSidebar = document.getElementById('btn-toggle-sidebar') as HTMLButtonElement;
const fileInput = document.getElementById('file-input') as HTMLInputElement;
const sidebar = document.getElementById('sidebar') as HTMLElement;

const statusBanner = document.getElementById('status-banner') as HTMLDivElement;
const statusText = document.getElementById('status-text') as HTMLSpanElement;
const progressFill = document.getElementById('progress-fill') as HTMLDivElement;
const toastEl = document.getElementById('toast') as HTMLDivElement;
const dropOverlay = document.getElementById('drop-overlay') as HTMLDivElement;

const animBar = document.getElementById('anim-bar') as HTMLDivElement;
const btnAnimPlay = document.getElementById('btn-anim-play') as HTMLButtonElement;
const animSelect = document.getElementById('anim-select') as HTMLSelectElement;
const animScrub = document.getElementById('anim-scrub') as HTMLInputElement;
const animTime = document.getElementById('anim-time') as HTMLSpanElement;

const statFile = document.getElementById('stat-file') as HTMLDivElement;
const statBlender = document.getElementById('stat-blender') as HTMLDivElement;
const statCm = document.getElementById('stat-cm') as HTMLDivElement;
const statGeo = document.getElementById('stat-geo') as HTMLDivElement;
const statInst = document.getElementById('stat-inst') as HTMLDivElement;
const statTime = document.getElementById('stat-time') as HTMLDivElement;
const statFps = document.getElementById('stat-fps') as HTMLDivElement;

const featureTogglesEl = document.getElementById('feature-toggles') as HTMLDivElement;
const presetButtons = document.getElementById('preset-buttons') as HTMLDivElement;
const ctrlDpr = document.getElementById('ctrl-dpr') as HTMLInputElement;
const valDpr = document.getElementById('val-dpr') as HTMLElement;
const ctrlShadow = document.getElementById('ctrl-shadow') as HTMLSelectElement;
const ctrlFps = document.getElementById('ctrl-fps') as HTMLSelectElement;
const ctrlRenderMode = document.getElementById('ctrl-rendermode') as HTMLSelectElement;
const ctrlAutoDpr = document.getElementById('ctrl-autodpr') as HTMLInputElement;
const ctrlOffscreen = document.getElementById('ctrl-offscreen') as HTMLInputElement;
const ctrlWorker = document.getElementById('ctrl-worker') as HTMLInputElement;

const customMatSelect = document.getElementById('custom-mat-select') as HTMLSelectElement;
const customMatColor = document.getElementById('custom-mat-color') as HTMLInputElement;
const customMatMet = document.getElementById('custom-mat-met') as HTMLInputElement;
const valMet = document.getElementById('val-met') as HTMLElement;
const customMatRough = document.getElementById('custom-mat-rough') as HTMLInputElement;
const valRough = document.getElementById('val-rough') as HTMLElement;

const outlinerList = document.getElementById('outliner-list') as HTMLDivElement;
const selectionCard = document.getElementById('selection-card') as HTMLDivElement;
const materialsList = document.getElementById('materials-list') as HTMLDivElement;
const binaryInfo = document.getElementById('binary-info') as HTMLDivElement;
const warningsList = document.getElementById('warnings-list') as HTMLDivElement;
const warnBadge = document.getElementById('warn-badge') as HTMLSpanElement;

// ---------------------------------------------------------------------------
// 1. Initialize PlugBlendScene (Programmable Engine — Zero GLB Conversion!)
// ---------------------------------------------------------------------------
const pbScene = new PlugBlendScene('#viewport', {
  features: {
    lighting: true,
    shadows: true,
    postProcessing: false,
    animations: true,
    scrollSync: false,
    physics: true,
    orbitControls: true,
    autoResize: true,
    debugHUD: true,
  },
  performance: {
    preset: 'auto',
    useWorker: true,
    pauseWhenOffscreen: true,
    autoScaleDPR: true,
  },
  worldMode: 'studio',
  backgroundColor: '#101520',
});

// Subtle ground reference grid added directly via PlugBlendScene's `.scene` escape hatch
const gridHelper = new THREE.GridHelper(20, 20, 0x334155, 0x1e293b);
pbScene.scene.add(gridHelper);

let activeFileName = 'scene.blend';
let selectionBoxHelper: THREE.BoxHelper | null = null;
let toastTimer: number | null = null;

function showToast(msg: string): void {
  toastEl.textContent = msg;
  toastEl.classList.remove('hidden');
  if (toastTimer !== null) window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => toastEl.classList.add('hidden'), 3200);
}

function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / 1024 / 1024).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

function linearToCssHex(rgba: [number, number, number, number]): string {
  const c = new THREE.Color().setRGB(rgba[0], rgba[1], rgba[2], THREE.LinearSRGBColorSpace);
  return `#${c.getHexString()}`;
}

function clearSelection(): void {
  if (selectionBoxHelper) {
    pbScene.scene.remove(selectionBoxHelper);
    selectionBoxHelper.dispose();
    selectionBoxHelper = null;
  }
  selectionCard.classList.add('hidden');
  for (const el of outlinerList.querySelectorAll('.outliner-row.selected')) {
    el.classList.remove('selected');
  }
}

// ---------------------------------------------------------------------------
// 2. Sync Feature Toggles & Performance Controls UI
// ---------------------------------------------------------------------------
function renderFeatureToggles(): void {
  const flags = pbScene.getFeatures();
  featureTogglesEl.innerHTML = '';
  for (const f of ALL_FEATURES) {
    const btn = document.createElement('button');
    btn.className = `toggle-pill${flags[f.key] ? ' active' : ''}`;
    btn.dataset.feature = f.key;
    btn.innerHTML = `<span>${f.label}</span><span class="dot"></span>`;
    btn.addEventListener('click', () => {
      const next = pbScene.toggle(f.key);
      btn.classList.toggle('active', next);
      if (f.key === 'debugHUD') btnHud.classList.toggle('active', next);
      showToast(`${f.label}: ${next ? 'ON' : 'OFF'}`);
    });
    featureTogglesEl.appendChild(btn);
  }
}

function syncPerformanceUI(): void {
  const p = pbScene.getPerformance();
  presetSelect.value = p.preset;
  for (const btn of presetButtons.querySelectorAll<HTMLButtonElement>('button')) {
    btn.classList.toggle('active', btn.dataset.preset === p.preset);
  }
  ctrlDpr.value = String(Math.min(3, p.maxPixelRatio));
  valDpr.textContent = `${p.maxPixelRatio.toFixed(2)}x`;
  ctrlShadow.value = p.shadowQuality;
  ctrlFps.value = String(p.targetFPS);
  ctrlRenderMode.value = p.renderMode;
  ctrlAutoDpr.checked = p.autoScaleDPR;
  ctrlOffscreen.checked = p.pauseWhenOffscreen;
  ctrlWorker.checked = p.useWorker;
}

renderFeatureToggles();
syncPerformanceUI();

// ---------------------------------------------------------------------------
// 3. Lifecycle Event Hooks (Streaming Progress, Load, Telemetry Frame, Error)
// ---------------------------------------------------------------------------
pbScene.on('progress', (ev) => {
  if (ev.stage === 'complete') {
    statusBanner.classList.add('hidden');
    return;
  }
  statusBanner.classList.remove('hidden');
  statusText.textContent = ev.message;
  progressFill.style.width = `${Math.round(ev.progress * 100)}%`;
});

pbScene.on('error', (err) => {
  statusBanner.classList.add('hidden');
  showToast(`Load error: ${err.message}`);
});

pbScene.on('toggle', ({ feature, enabled }) => {
  const pill = featureTogglesEl.querySelector<HTMLButtonElement>(`button[data-feature="${feature}"]`);
  pill?.classList.toggle('active', enabled);
  if (feature === 'debugHUD') btnHud.classList.toggle('active', enabled);
  updateDebugHandle();
});

pbScene.on('performance', () => {
  syncPerformanceUI();
  updateDebugHandle();
});

let lastBarUpdate = 0;
pbScene.on('frame', ({ metrics }) => {
  if (selectionBoxHelper) selectionBoxHelper.update();

  const anim = pbScene.getAnimationController();
  if (anim && anim.playing && anim.duration > 0) {
    animScrub.value = String(anim.currentTime / anim.duration);
    animTime.textContent = `${anim.currentTime.toFixed(2)}s / ${anim.duration.toFixed(2)}s`;
  }

  const now = performance.now();
  if (now - lastBarUpdate >= 350) {
    lastBarUpdate = now;
    statFps.textContent = metrics.paused ? `PAUSED` : `${metrics.fps} FPS`;
    statGeo.textContent = `${metrics.triangles.toLocaleString()} tris · ${metrics.drawCalls} calls`;
  }
});

pbScene.on('load', (asset) => {
  clearSelection();
  onAssetLoaded(asset);
});

function onAssetLoaded(asset: LoadedBlendAsset): void {
  const { parsed, sceneIndex, root, cameras, animations, loadMs, instancedBatches } = asset;
  const sc = parsed.scenes[sceneIndex];

  // Align ground grid cleanly below scene bounding box
  root.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(root);
  if (!box.isEmpty()) gridHelper.position.y = box.min.y - 0.01;

  // Populate Scene selector
  sceneSelect.innerHTML = '';
  parsed.scenes.forEach((s, idx) => {
    const opt = document.createElement('option');
    opt.value = String(idx);
    opt.textContent = `${s.name} (${s.nodes.length} objs)`;
    sceneSelect.appendChild(opt);
  });
  sceneSelect.value = String(sceneIndex);

  // Populate Camera selector
  cameraSelect.innerHTML = '<option value="orbit">Orbit Overview</option>';
  cameras.forEach((cam, idx) => {
    const opt = document.createElement('option');
    opt.value = String(idx);
    opt.textContent = `Blend: ${cam.name || `Camera ${idx + 1}`}`;
    cameraSelect.appendChild(opt);
  });
  cameraSelect.value = 'orbit';

  // Populate Animation Bar
  const animCtrl = pbScene.getAnimationController();
  if (animCtrl && animations.length > 0) {
    animSelect.innerHTML = '';
    animations.forEach((clip, idx) => {
      const opt = document.createElement('option');
      opt.value = String(idx);
      opt.textContent = `${clip.name} (${clip.duration.toFixed(2)}s)`;
      animSelect.appendChild(opt);
    });
    btnAnimPlay.textContent = animCtrl.playing ? 'Pause' : 'Play';
    btnAnimPlay.classList.toggle('active', animCtrl.playing);
    animScrub.value = '0';
    animTime.textContent = `0.00s / ${animations[0].duration.toFixed(2)}s`;
    animBar.classList.remove('hidden');
  } else {
    animBar.classList.add('hidden');
  }

  // Populate Live Material Customizer dropdown
  customMatSelect.innerHTML = '';
  const matNames = parsed.materials.map((m) => m.name);
  const defaultMatName = matNames.includes('CarPaint') ? 'CarPaint' : matNames[0] ?? '';
  for (const m of parsed.materials) {
    const opt = document.createElement('option');
    opt.value = m.name;
    opt.textContent = m.name;
    customMatSelect.appendChild(opt);
  }
  if (defaultMatName) {
    customMatSelect.value = defaultMatName;
    syncMaterialCustomizer(defaultMatName);
  }

  // Footer pills
  statFile.textContent = `${activeFileName} (${pbScene.getPerformance().useWorker ? 'Worker' : 'Main'})`;
  statBlender.textContent = `Blender v${parsed.header.version} (${parsed.header.format}, ${parsed.header.compression})`;
  statCm.textContent = `CM: ${sc.colorManagement.viewTransform} (EV ${sc.colorManagement.exposure >= 0 ? '+' : ''}${sc.colorManagement.exposure.toFixed(1)})`;
  statInst.textContent = `${instancedBatches} instanced`;
  statTime.textContent = `parse ${parsed.stats.parseMs}ms · total ${Math.round(loadMs)}ms`;

  renderOutliner(root);
  renderMaterialsTab(asset);
  renderInspectorTab(asset);
  updateDebugHandle();
}

function syncMaterialCustomizer(matName: string): void {
  const mat = pbScene.getMaterial(matName);
  if (mat instanceof THREE.MeshStandardMaterial) {
    customMatColor.value = `#${mat.color.getHexString()}`;
    customMatMet.value = String(mat.metalness);
    valMet.textContent = mat.metalness.toFixed(2);
    customMatRough.value = String(mat.roughness);
    valRough.textContent = mat.roughness.toFixed(2);
  }
}

function renderOutliner(root: THREE.Object3D): void {
  outlinerList.innerHTML = '';
  const items: THREE.Object3D[] = [];
  root.traverse((obj) => {
    if (obj === root) return;
    if (
      obj instanceof THREE.Mesh ||
      obj instanceof THREE.Camera ||
      obj instanceof THREE.Light ||
      obj.children.length > 0
    ) {
      items.push(obj);
    }
  });

  if (items.length === 0) {
    outlinerList.innerHTML = '<div class="empty-state">No objects in scene.</div>';
    return;
  }

  for (const obj of items) {
    const row = document.createElement('div');
    row.className = 'outliner-row';

    const pill = document.createElement('span');
    if (obj instanceof THREE.Camera) {
      pill.className = 'type-pill camera';
      pill.textContent = 'CAM';
    } else if (obj instanceof THREE.Light) {
      pill.className = 'type-pill light';
      pill.textContent = obj instanceof THREE.RectAreaLight ? 'AREA' : 'LGT';
    } else if (obj instanceof THREE.InstancedMesh) {
      pill.className = 'type-pill';
      pill.textContent = `INST×${obj.count}`;
    } else if (obj instanceof THREE.SkinnedMesh) {
      pill.className = 'type-pill';
      pill.textContent = 'SKIN';
    } else if (obj instanceof THREE.Mesh) {
      pill.className = 'type-pill';
      pill.textContent = 'MSH';
    } else {
      pill.className = 'type-pill';
      pill.textContent = 'GRP';
    }

    const nameSpan = document.createElement('span');
    nameSpan.className = 'row-name';
    nameSpan.textContent = obj.name || '(unnamed)';

    const eye = document.createElement('button');
    eye.className = `eye-btn${obj.visible ? '' : ' off'}`;
    eye.textContent = obj.visible ? '●' : '○';
    eye.addEventListener('click', (e) => {
      e.stopPropagation();
      obj.visible = !obj.visible;
      eye.textContent = obj.visible ? '●' : '○';
      eye.classList.toggle('off', !obj.visible);
      pbScene.requestRender();
    });

    row.append(pill, nameSpan, eye);
    row.addEventListener('click', () => {
      clearSelection();
      row.classList.add('selected');
      if (obj instanceof THREE.Mesh || obj.children.length > 0) {
        selectionBoxHelper = new THREE.BoxHelper(obj, 0xf5792a);
        pbScene.scene.add(selectionBoxHelper);
      }
      const pos = new THREE.Vector3();
      obj.updateMatrixWorld(true);
      obj.getWorldPosition(pos);
      let tris = 0;
      obj.traverse((c) => {
        if (c instanceof THREE.Mesh) {
          const g = c.geometry;
          const mult = c instanceof THREE.InstancedMesh ? c.count : 1;
          tris += (g.index ? g.index.count / 3 : (g.attributes.position?.count ?? 0) / 3) * mult;
        }
      });
      const customProps = (obj.userData?.customProperties ?? {}) as Record<string, unknown>;
      const customKeys = Object.keys(customProps);
      selectionCard.innerHTML = `
        <div class="detail-title">${obj.name || '(unnamed)'}</div>
        <div class="detail-row"><span>Type</span><span>${obj.type}</span></div>
        <div class="detail-row"><span>World Pos</span><span>${pos.x.toFixed(2)}, ${pos.y.toFixed(2)}, ${pos.z.toFixed(2)}</span></div>
        <div class="detail-row"><span>Triangles</span><span>${Math.round(tris).toLocaleString()}</span></div>
        <div class="detail-row"><span>Custom Props</span><span>${customKeys.length > 0 ? customKeys.slice(0, 5).join(', ') : 'None'}</span></div>
      `;
      selectionCard.classList.remove('hidden');
      pbScene.requestRender();
    });
    outlinerList.appendChild(row);
  }
}

function renderMaterialsTab(asset: LoadedBlendAsset): void {
  materialsList.innerHTML = '';
  const mats = asset.parsed.materials;
  if (mats.length === 0) {
    materialsList.innerHTML = '<div class="empty-state">No materials found.</div>';
    return;
  }
  for (const m of mats) {
    const card = document.createElement('div');
    card.className = 'mat-card';
    const hex = linearToCssHex(m.baseColorFactor);
    const tags: string[] = [];
    if (m.clearcoatFactor > 0.01) tags.push(`Coat ${m.clearcoatFactor.toFixed(2)}`);
    if (m.transmissionFactor > 0.01) tags.push(`Trans ${m.transmissionFactor.toFixed(2)}`);
    if (m.baseColorImageId !== null) tags.push('ColorTex');
    if (m.normalImageId !== null) tags.push('NormalTex');
    if (m.roughnessImageId !== null) tags.push('RoughTex');

    card.innerHTML = `
      <div class="mat-head">
        <div class="swatch" style="background:${hex}"></div>
        <div class="mat-name">${m.name}</div>
        <span class="type-pill">${m.proceduralShader?.isProcedural ? 'PROC' : m.useNodes ? 'NODES' : 'BASE'}</span>
      </div>
      <div class="mat-props">
        <span>Met ${m.metallicFactor.toFixed(2)}</span>
        <span>Rough ${m.roughnessFactor.toFixed(2)}</span>
        ${tags.map((t) => `<span>${t}</span>`).join('')}
      </div>
    `;
    materialsList.appendChild(card);
  }
}

function renderInspectorTab(asset: LoadedBlendAsset): void {
  const { parsed, sceneIndex, instancedBatches, loadMs } = asset;
  const sc = parsed.scenes[sceneIndex];
  const st = parsed.stats;
  const perf = pbScene.getPerformance();

  const sections: Array<{ title: string; rows: Array<[string, string]> }> = [
    {
      title: 'Zero-GLB Native Pipeline',
      rows: [
        ['File', activeFileName],
        ['Pipeline', perf.useWorker ? 'Web Worker (Zero-Copy Transferables)' : 'Main Thread Direct'],
        ['GLB / GLTFLoader', 'None (100% Native .blend)'],
        ['Blender Version', `v${parsed.header.version} (${parsed.header.format} ${parsed.header.headerSize}B, ${parsed.header.compression})`],
        ['Binary Size', `${formatBytes(st.inputBytes)} (uncomp ${formatBytes(st.uncompressedBytes)})`],
        ['Parse / Total', `${st.parseMs}ms / ${Math.round(loadMs)}ms`],
      ],
    },
    {
      title: 'Geometry, Instancing & Modifiers',
      rows: [
        ['Meshes / Primitives', `${st.meshCount} unique / ${st.primitiveCount} prims`],
        ['Vertices / Tris', `${st.vertexCount.toLocaleString()} / ${st.triangleCount.toLocaleString()}`],
        ['Auto-Instanced Batches', String(instancedBatches)],
        ['Evaluated Modifiers', String(st.evaluatedModifierCount)],
        ['Custom Properties', String(st.customPropertyCount)],
        ['Packed Images', `${st.packedImageCount} / ${st.imageCount}`],
      ],
    },
    {
      title: 'Color, Animation, Constraints & Compositor',
      rows: [
        ['Color Management', `${sc.colorManagement.viewTransform} (${sc.colorManagement.look})`],
        ['Animations', parsed.animations.length > 0 ? parsed.animations.map((a) => `${a.name} (${a.format})`).join(', ') : '0'],
        ['Constraints', sc.constraints.length > 0 ? sc.constraints.map((c) => `${c.ownerObjectName}: ${c.type} → ${c.targetObjectName ?? ''}`).join('; ') : '0'],
        ['Camera DoF', parsed.cameras.filter((c) => c.dof.enabled).map((c) => `${c.name} f/${c.dof.apertureFstop.toFixed(1)}`).join('; ') || 'None'],
        ['Compositor', sc.compositor ? `${sc.compositor.enabled ? 'Enabled' : 'Disabled'} (${sc.compositor.nodeTypes.length} nodes)` : 'None'],
      ],
    },
  ];

  binaryInfo.innerHTML = sections
    .map(
      (sec) =>
        `<div class="kv-section">${sec.title}</div>` +
        sec.rows.map(([k, v]) => `<div class="kv-row"><span>${k}</span><span>${v}</span></div>`).join(''),
    )
    .join('');

  warnBadge.textContent = String(parsed.warnings.length);
  warningsList.innerHTML =
    parsed.warnings.length === 0
      ? '<div class="empty-state">No warnings — clean native parse!</div>'
      : parsed.warnings
          .slice(0, 30)
          .map((w) => `<div class="warn-card"><div class="warn-code">${w.code}</div><div>${w.message}</div></div>`)
          .join('');
}

function updateDebugHandle(): void {
  const asset = pbScene.getAsset();
  (window as unknown as Record<string, unknown>).__PLUGBLEND_PLAYGROUND__ = {
    loaded: Boolean(asset),
    fileName: activeFileName,
    zeroGlb: true,
    usedWorker: pbScene.usedWorkerOnLastLoad(),
    features: pbScene.getFeatures(),
    performance: pbScene.getPerformance(),
    metrics: pbScene.getMetrics(),
    stats: asset?.parsed.stats ?? null,
    instancedBatches: asset?.instancedBatches ?? 0,
    activeScene: asset?.parsed.scenes[asset.sceneIndex]?.name ?? null,
  };
}

// Hide optional beach fixture option when built on GitHub Pages without the 115MB local file
if (!beachBlendUrl) {
  const beachOpt = assetSelect.querySelector<HTMLOptionElement>('option[value="beach"]');
  beachOpt?.remove();
}

// ---------------------------------------------------------------------------
// 4. Wire UI Events -> PlugBlendScene Programmable API
// ---------------------------------------------------------------------------
async function loadNamedAsset(key: 'scene' | 'beach'): Promise<void> {
  if (key === 'beach' && beachBlendUrl) {
    activeFileName = 'fixtures/test.blend';
    await pbScene.load(beachBlendUrl);
    return;
  }
  activeFileName = 'scene.blend';
  await pbScene.load(bugattiBlendUrl);
}

assetSelect.addEventListener('change', () => {
  void loadNamedAsset(assetSelect.value === 'beach' ? 'beach' : 'scene');
});

presetSelect.addEventListener('change', () => {
  pbScene.setPerformance(presetSelect.value as PerformancePreset);
  showToast(`Performance preset: ${presetSelect.value.toUpperCase()}`);
});

presetButtons.addEventListener('click', (e) => {
  const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-preset]');
  if (!btn?.dataset.preset) return;
  pbScene.setPerformance(btn.dataset.preset as PerformancePreset);
  showToast(`Performance preset: ${btn.dataset.preset.toUpperCase()}`);
});

ctrlDpr.addEventListener('input', () => {
  const v = Number.parseFloat(ctrlDpr.value);
  valDpr.textContent = `${v.toFixed(2)}x`;
  pbScene.setPerformance({ maxPixelRatio: v });
});

ctrlShadow.addEventListener('change', () => {
  pbScene.setPerformance({ shadowQuality: ctrlShadow.value as ShadowQuality });
});

ctrlFps.addEventListener('change', () => {
  pbScene.setPerformance({ targetFPS: Number.parseInt(ctrlFps.value, 10) });
});

ctrlRenderMode.addEventListener('change', () => {
  pbScene.setPerformance({ renderMode: ctrlRenderMode.value as RenderMode });
  showToast(`Render mode: ${ctrlRenderMode.value}`);
});

ctrlAutoDpr.addEventListener('change', () => {
  pbScene.setPerformance({ autoScaleDPR: ctrlAutoDpr.checked });
});

ctrlOffscreen.addEventListener('change', () => {
  pbScene.setPerformance({ pauseWhenOffscreen: ctrlOffscreen.checked });
});

ctrlWorker.addEventListener('change', () => {
  pbScene.setPerformance({ useWorker: ctrlWorker.checked });
});

// Live Programmable Material Customizer (`scene.setMaterial(...)`)
customMatSelect.addEventListener('change', () => syncMaterialCustomizer(customMatSelect.value));
customMatColor.addEventListener('input', () => {
  if (customMatSelect.value) {
    pbScene.setMaterial(customMatSelect.value, { color: customMatColor.value });
  }
});
customMatMet.addEventListener('input', () => {
  const m = Number.parseFloat(customMatMet.value);
  valMet.textContent = m.toFixed(2);
  if (customMatSelect.value) pbScene.setMaterial(customMatSelect.value, { metalness: m });
});
customMatRough.addEventListener('input', () => {
  const r = Number.parseFloat(customMatRough.value);
  valRough.textContent = r.toFixed(2);
  if (customMatSelect.value) pbScene.setMaterial(customMatSelect.value, { roughness: r });
});

sceneSelect.addEventListener('change', () => {
  const idx = Number.parseInt(sceneSelect.value, 10);
  if (Number.isFinite(idx)) void pbScene.selectScene(idx);
});

cameraSelect.addEventListener('change', () => {
  if (cameraSelect.value === 'orbit') {
    pbScene.setCamera('orbit');
  } else {
    pbScene.setCamera(Number.parseInt(cameraSelect.value, 10));
  }
});

shadingSelect.addEventListener('change', () => {
  pbScene.setShading(shadingSelect.value as ShadingMode);
});

btnFit.addEventListener('click', () => {
  pbScene.setCamera('orbit');
  cameraSelect.value = 'orbit';
  pbScene.frameScene();
});

btnWorld.addEventListener('click', () => {
  const next = pbScene.getWorldMode() === 'studio' ? 'blender' : 'studio';
  pbScene.setWorldMode(next);
  btnWorld.classList.toggle('active', next === 'blender');
  showToast(`World mode: ${next === 'blender' ? 'Native Blender World' : 'Studio IBL'}`);
});

btnHud.addEventListener('click', () => {
  const next = pbScene.toggle('debugHUD');
  btnHud.classList.toggle('active', next);
});

btnToggleSidebar.addEventListener('click', () => {
  sidebar.classList.toggle('collapsed');
  btnToggleSidebar.classList.toggle('active', !sidebar.classList.contains('collapsed'));
  pbScene.resize();
});

btnAnimPlay.addEventListener('click', () => {
  const anim = pbScene.getAnimationController();
  if (!anim) return;
  if (anim.playing) {
    pbScene.pauseAnimations();
    btnAnimPlay.textContent = 'Play';
    btnAnimPlay.classList.remove('active');
  } else {
    pbScene.playAnimation(Number.parseInt(animSelect.value, 10) || 0);
    btnAnimPlay.textContent = 'Pause';
    btnAnimPlay.classList.add('active');
  }
});

animSelect.addEventListener('change', () => {
  pbScene.playAnimation(Number.parseInt(animSelect.value, 10) || 0);
  btnAnimPlay.textContent = 'Pause';
  btnAnimPlay.classList.add('active');
});

animScrub.addEventListener('input', () => {
  const anim = pbScene.getAnimationController();
  if (!anim || anim.duration <= 0) return;
  const t = Number.parseFloat(animScrub.value) * anim.duration;
  pbScene.seekAnimation(t);
  animTime.textContent = `${t.toFixed(2)}s / ${anim.duration.toFixed(2)}s`;
});

document.querySelectorAll('.tab').forEach((tabBtn) => {
  tabBtn.addEventListener('click', () => {
    const target = (tabBtn as HTMLElement).dataset.tab;
    document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t === tabBtn));
    document.querySelectorAll('.panel').forEach((p) => {
      p.classList.toggle('active', p.id === `panel-${target}`);
    });
  });
});

// Local .blend file picker & drag-and-drop (parsed directly in Web Worker!)
async function handleLocalFile(file: File): Promise<void> {
  activeFileName = file.name;
  await pbScene.load(file);
  showToast(`Loaded ${file.name} natively via Web Worker!`);
}

fileInput.addEventListener('change', () => {
  const f = fileInput.files?.[0];
  if (f) void handleLocalFile(f);
  fileInput.value = '';
});

window.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropOverlay.classList.remove('hidden');
});
window.addEventListener('dragleave', (e) => {
  if (e.relatedTarget === null) dropOverlay.classList.add('hidden');
});
window.addEventListener('drop', (e) => {
  e.preventDefault();
  dropOverlay.classList.add('hidden');
  const f = e.dataTransfer?.files?.[0];
  if (f && f.name.toLowerCase().endsWith('.blend')) void handleLocalFile(f);
  else if (f) showToast('Please drop a .blend file');
});

window.addEventListener('keydown', (e) => {
  if (e.key === 'f' || e.key === 'F') btnFit.click();
});

// Load user's Blender 5.0 scene.blend (Bugatti Tourbillon) by default!
void loadNamedAsset('scene');
