import './styles.css';
import * as THREE from 'three';
import {
  PlugBlendError,
  PlugBlendScene,
  type LoadedBlendAsset,
  type PerformancePreset,
  type PlugBlendFeature,
  type RenderMode,
  type ShadingMode,
  type ShadowQuality,
} from 'plugblend';

// Native binary `.blend` asset URL — ZERO `.glb` / `.gltf` conversion
import bugattiBlendUrl from '../../../scene.blend?url';

// Optional local 115MB fixture (excluded from GitHub repo due to 100MB file limit; discovered if present locally)
const optionalFixtures = import.meta.glob<string>('../../../fixtures/test.blend', {
  query: '?url',
  import: 'default',
  eager: true,
});
const beachBlendUrl: string | null = Object.values(optionalFixtures)[0] ?? null;

const FEATURE_META: Array<{ key: PlugBlendFeature; label: string }> = [
  { key: 'lighting', label: 'Lighting' },
  { key: 'shadows', label: 'Shadows' },
  { key: 'postProcessing', label: 'Post-FX / DoF' },
  { key: 'animations', label: 'Animations' },
  { key: 'scrollSync', label: 'Scroll Sync' },
  { key: 'physics', label: 'Physics' },
  { key: 'orbitControls', label: 'Orbit Controls' },
  { key: 'autoResize', label: 'Auto Resize' },
  { key: 'debugHUD', label: 'Debug HUD' },
];

// DOM references
const assetSelect = document.getElementById('asset-select') as HTMLSelectElement;
const sceneSelect = document.getElementById('scene-select') as HTMLSelectElement;
const cameraSelect = document.getElementById('camera-select') as HTMLSelectElement;
const shadingSeg = document.getElementById('shading-seg') as HTMLDivElement;
const worldSeg = document.getElementById('world-seg') as HTMLDivElement;

const btnFit = document.getElementById('btn-fit') as HTMLButtonElement;
const btnHud = document.getElementById('btn-hud') as HTMLButtonElement;
const btnToggleSidebar = document.getElementById('btn-toggle-sidebar') as HTMLButtonElement;
const fileInput = document.getElementById('file-input') as HTMLInputElement;
const sidebar = document.getElementById('sidebar') as HTMLElement;

const statusBanner = document.getElementById('status-banner') as HTMLDivElement;
const statusText = document.getElementById('status-text') as HTMLSpanElement;
const statusPct = document.getElementById('status-pct') as HTMLSpanElement;
const progressFill = document.getElementById('progress-fill') as HTMLDivElement;
const errorBanner = document.getElementById('error-banner') as HTMLDivElement;
const errorTitle = document.getElementById('error-title') as HTMLElement;
const errorMsg = document.getElementById('error-msg') as HTMLParagraphElement;
const btnErrorClose = document.getElementById('btn-error-close') as HTMLButtonElement;
const toastEl = document.getElementById('toast') as HTMLDivElement;
const dropOverlay = document.getElementById('drop-overlay') as HTMLDivElement;

const animBar = document.getElementById('anim-bar') as HTMLDivElement;
const btnAnimPlay = document.getElementById('btn-anim-play') as HTMLButtonElement;
const btnFluidSolver = document.getElementById('btn-fluid-solver') as HTMLButtonElement;
const btnSimImpulse = document.getElementById('btn-sim-impulse') as HTMLButtonElement;
const btnSimReset = document.getElementById('btn-sim-reset') as HTMLButtonElement;
const animSelect = document.getElementById('anim-select') as HTMLSelectElement;
const animScrub = document.getElementById('anim-scrub') as HTMLInputElement;
const animTime = document.getElementById('anim-time') as HTMLSpanElement;
const statSummary = document.getElementById('stat-summary') as HTMLSpanElement;

const outlinerSearch = document.getElementById('outliner-search') as HTMLInputElement;
const outlinerList = document.getElementById('outliner-list') as HTMLDivElement;
const outlinerCount = document.getElementById('outliner-count') as HTMLSpanElement;
const selectionCard = document.getElementById('selection-card') as HTMLDivElement;
const materialsList = document.getElementById('materials-list') as HTMLDivElement;
const materialsCount = document.getElementById('materials-count') as HTMLSpanElement;

const featureTogglesEl = document.getElementById('feature-toggles') as HTMLDivElement;
const presetButtons = document.getElementById('preset-buttons') as HTMLDivElement;
const perfPresetLabel = document.getElementById('perf-preset-label') as HTMLSpanElement;
const ctrlDpr = document.getElementById('ctrl-dpr') as HTMLInputElement;
const valDpr = document.getElementById('val-dpr') as HTMLElement;
const ctrlLod = document.getElementById('ctrl-lod') as HTMLInputElement;
const valLod = document.getElementById('val-lod') as HTMLElement;
const ctrlMaxTex = document.getElementById('ctrl-maxtex') as HTMLSelectElement;
const ctrlShadow = document.getElementById('ctrl-shadow') as HTMLSelectElement;
const ctrlFps = document.getElementById('ctrl-fps') as HTMLSelectElement;
const ctrlRenderMode = document.getElementById('ctrl-rendermode') as HTMLSelectElement;
const ctrlFrustum = document.getElementById('ctrl-frustum') as HTMLInputElement;
const ctrlLazy = document.getElementById('ctrl-lazy') as HTMLInputElement;
const ctrlAutoDpr = document.getElementById('ctrl-autodpr') as HTMLInputElement;
const ctrlOffscreen = document.getElementById('ctrl-offscreen') as HTMLInputElement;
const ctrlWorker = document.getElementById('ctrl-worker') as HTMLInputElement;
const codeSnippetEl = document.getElementById('code-snippet') as HTMLPreElement;
const btnCopyCode = document.getElementById('btn-copy-code') as HTMLButtonElement;

const auditKpis = document.getElementById('audit-kpis') as HTMLDivElement;
const binaryInfo = document.getElementById('binary-info') as HTMLDivElement;
const warningsList = document.getElementById('warnings-list') as HTMLDivElement;
const warnBadge = document.getElementById('warn-badge') as HTMLSpanElement;
const btnExportReport = document.getElementById('btn-export-report') as HTMLButtonElement;

// Hide optional 115MB local fixture option when deployed to GitHub Pages
if (!beachBlendUrl) {
  assetSelect.querySelector<HTMLOptionElement>('option[value="beach"]')?.remove();
}

// ---------------------------------------------------------------------------
// 1. Initialize PlugBlendScene (Zero GLB Conversion)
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
  backgroundColor: '#0b0c0f',
});

// Subtle architectural ground grid added via `.scene` escape hatch
const gridHelper = new THREE.GridHelper(24, 24, 0x242731, 0x16181f);
pbScene.scene.add(gridHelper);

let activeFileName = 'scene.blend';
let selectionBoxHelper: THREE.BoxHelper | null = null;
let toastTimer: number | null = null;
let cachedOutlinerItems: THREE.Object3D[] = [];
let expandedMaterialName: string | null = null;

function showToast(msg: string): void {
  toastEl.textContent = msg;
  toastEl.classList.remove('hidden');
  if (toastTimer !== null) window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => toastEl.classList.add('hidden'), 2600);
}

function showError(err: Error): void {
  errorTitle.textContent =
    err instanceof PlugBlendError ? `PlugBlendError (${err.code})` : 'Failed to load .blend';
  errorMsg.textContent = err.message;
  errorBanner.classList.remove('hidden');
}

function hideError(): void {
  errorBanner.classList.add('hidden');
}

function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / 1024 / 1024).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

function formatCompact(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return String(n);
}

function escapeHtml(str: string): string {
  return str
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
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
  outlinerList.querySelectorAll('.outliner-row.selected').forEach((el) => el.classList.remove('selected'));
}

// ---------------------------------------------------------------------------
// 2. Sync Controls & Embed Code Snippet
// ---------------------------------------------------------------------------
function renderFeatureToggles(): void {
  const flags = pbScene.getFeatures();
  featureTogglesEl.innerHTML = '';
  for (const f of FEATURE_META) {
    const label = document.createElement('label');
    label.className = 'switch-row';
    const span = document.createElement('span');
    span.textContent = f.label;
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.className = 'switch';
    input.dataset.feature = f.key;
    input.checked = flags[f.key];
    input.addEventListener('change', () => {
      const next = pbScene.toggle(f.key, input.checked);
      if (f.key === 'debugHUD') btnHud.classList.toggle('active', next);
      updateCodeSnippet();
    });
    label.append(span, input);
    featureTogglesEl.appendChild(label);
  }
}

function syncPerformanceUI(): void {
  const p = pbScene.getPerformance();
  perfPresetLabel.textContent = p.preset.toUpperCase();
  presetButtons.querySelectorAll<HTMLButtonElement>('button').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.preset === p.preset);
  });
  ctrlDpr.value = String(Math.min(3, p.maxPixelRatio));
  valDpr.textContent = `${p.maxPixelRatio.toFixed(2)}x`;
  ctrlLod.value = String(p.lodBias);
  valLod.textContent = `${Math.round(p.lodBias * 100)}%`;
  ctrlMaxTex.value = String(p.maxTextureSize);
  ctrlShadow.value = p.shadowQuality;
  ctrlFps.value = String(p.targetFPS);
  ctrlRenderMode.value = p.renderMode;
  ctrlFrustum.checked = p.frustumStreaming;
  ctrlLazy.checked = p.lazyLoad;
  ctrlAutoDpr.checked = p.autoScaleDPR;
  ctrlOffscreen.checked = p.pauseWhenOffscreen;
  ctrlWorker.checked = p.useWorker;
  updateCodeSnippet();
}

function updateCodeSnippet(): void {
  const f = pbScene.getFeatures();
  const p = pbScene.getPerformance();
  const filePath = `./${activeFileName.split('/').pop() ?? 'scene.blend'}`;
  codeSnippetEl.textContent = [
    `import { PlugBlendScene } from 'plugblend';`,
    `import modelUrl from '${filePath}';`,
    ``,
    `const scene = new PlugBlendScene('#viewer', {`,
    `  features: { shadows: ${f.shadows}, debugHUD: ${f.debugHUD}, postProcessing: ${f.postProcessing} },`,
    `  performance: {`,
    `    preset: '${p.preset}',`,
    `    frustumStreaming: ${p.frustumStreaming},`,
    `    lodBias: ${p.lodBias},`,
    `    maxTextureSize: ${p.maxTextureSize},`,
    `  },`,
    `});`,
    `await scene.load(modelUrl);`,
  ].join('\n');
}

renderFeatureToggles();
syncPerformanceUI();

// ---------------------------------------------------------------------------
// 3. Lifecycle Events
// ---------------------------------------------------------------------------
pbScene.on('progress', (ev) => {
  if (ev.stage === 'complete') {
    statusBanner.classList.add('hidden');
    return;
  }
  hideError();
  statusBanner.classList.remove('hidden');
  statusText.textContent = ev.message;
  const pct = Math.round(ev.progress * 100);
  statusPct.textContent = `${pct}%`;
  progressFill.style.width = `${pct}%`;
});

pbScene.on('error', (err) => {
  statusBanner.classList.add('hidden');
  showError(err);
});

pbScene.on('toggle', ({ feature, enabled }) => {
  const input = featureTogglesEl.querySelector<HTMLInputElement>(`input[data-feature="${feature}"]`);
  if (input) input.checked = enabled;
  if (feature === 'debugHUD') btnHud.classList.toggle('active', enabled);
  updateCodeSnippet();
  updateDebugHandle();
});

pbScene.on('performance', () => {
  syncPerformanceUI();
  updateDebugHandle();
});

let lastStatusUpdate = 0;
pbScene.onFrame(({ metrics }) => {
  if (selectionBoxHelper) selectionBoxHelper.update();

  const anim = pbScene.getAnimationController();
  const gn = pbScene.getGeoNodesController();
  const fl = pbScene.getFluidController();
  if (anim && anim.playing && anim.duration > 0) {
    animScrub.value = String(anim.currentTime / anim.duration);
    animTime.textContent = `${anim.currentTime.toFixed(2)}s / ${anim.duration.toFixed(2)}s`;
  } else if (gn && gn.hasSceneTimeAnimation && gn.duration > 0) {
    animScrub.value = String(gn.currentTime / gn.duration);
    animTime.textContent = `F${Math.round(gn.currentFrame)} · ${gn.currentTime.toFixed(2)}s`;
  } else if (fl && fl.domainCount > 0) {
    animTime.textContent = `F${fl.currentFrame} / ${fl.endFrame} · ${formatCompact(fl.particleCount)} pts · ${formatCompact(fl.triangleCount)} tris`;
  }

  const now = performance.now();
  if (now - lastStatusUpdate >= 400) {
    lastStatusUpdate = now;
    refreshStatusStrip(metrics.fps, metrics.paused);
  }
});

pbScene.on('load', (asset) => {
  hideError();
  clearSelection();
  onAssetLoaded(asset);
});

function refreshStatusStrip(fps?: number, paused?: boolean): void {
  const asset = pbScene.getAsset();
  if (!asset) return;
  const { parsed, sceneIndex, loadMs, usedWorker } = asset;
  const sc = parsed.scenes[sceneIndex];
  const fpsStr = paused ? 'PAUSED' : fps !== undefined ? `${fps} FPS` : '';
  const parts = [
    activeFileName,
    `Blender v${parsed.header.version} (${parsed.header.compression})`,
    usedWorker ? 'Web Worker' : 'Main Thread',
    `${formatCompact(parsed.stats.triangleCount)} tris`,
    sc.colorManagement.viewTransform,
    `${Math.round(loadMs)}ms`,
    fpsStr,
  ].filter(Boolean);
  statSummary.textContent = parts.join('  ·  ');
}

function onAssetLoaded(asset: LoadedBlendAsset): void {
  const { parsed, sceneIndex, root, cameras, animations } = asset;

  // Align subtle studio grid cleanly underneath & centered on the loaded scene bounding box
  // (Hide studio grid on scenes with giant native floors / liquid basins to avoid visual clutter)
  root.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(root);
  const flCtrlInit = pbScene.getFluidController();
  if (!box.isEmpty()) {
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const hasHugeFloor = Math.max(size.x, size.z) > 80;
    gridHelper.visible = !hasHugeFloor;
    const clearance = Math.max(0.08, size.length() * 0.015);
    gridHelper.position.set(Math.round(center.x), box.min.y - clearance, Math.round(center.z));
  } else {
    gridHelper.visible = true;
  }
  void flCtrlInit;

  // Scene selector (only shown when .blend contains multiple Blender Scenes)
  sceneSelect.innerHTML = '';
  parsed.scenes.forEach((s, idx) => {
    const opt = document.createElement('option');
    opt.value = String(idx);
    opt.textContent = `${s.name} (${s.nodes.length})`;
    sceneSelect.appendChild(opt);
  });
  sceneSelect.value = String(sceneIndex);
  sceneSelect.classList.toggle('hidden', parsed.scenes.length <= 1);

  // Camera selector
  cameraSelect.innerHTML = '<option value="orbit">Orbit Camera</option>';
  cameras.forEach((cam, idx) => {
    const opt = document.createElement('option');
    opt.value = String(idx);
    opt.textContent = cam.name || `Camera ${idx + 1}`;
    cameraSelect.appendChild(opt);
  });
  cameraSelect.value = 'orbit';

  // Animation, GeoNodes & Liquid Simulation transport dock
  const animCtrl = pbScene.getAnimationController();
  const gnCtrl = pbScene.getGeoNodesController();
  const flCtrl = pbScene.getFluidController();
  const hasSim = Boolean(gnCtrl?.hasSimulationZone);
  const hasFluid = Boolean(flCtrl && flCtrl.domainCount > 0);
  const hasGnTime = Boolean(gnCtrl?.hasSceneTimeAnimation && (gnCtrl?.duration ?? 0) > 0);

  btnSimImpulse.classList.toggle('hidden', !hasSim);
  btnFluidSolver.classList.toggle('hidden', !hasFluid);
  btnSimReset.classList.toggle('hidden', !hasSim && !hasFluid);
  if (hasFluid && flCtrl) {
    btnFluidSolver.textContent = `Solver: ${flCtrl.solverMethod}`;
  }

  if (animCtrl && animations.length > 0) {
    animSelect.classList.remove('hidden');
    animScrub.classList.remove('hidden');
    btnAnimPlay.classList.remove('hidden');
    animSelect.innerHTML = '';
    animations.forEach((clip, idx) => {
      const opt = document.createElement('option');
      opt.value = String(idx);
      opt.textContent = `${clip.name} (${clip.duration.toFixed(2)}s)`;
      animSelect.appendChild(opt);
    });
    btnAnimPlay.textContent = animCtrl.playing ? 'Pause' : 'Play';
    animScrub.value = '0';
    animTime.textContent = `0.00s / ${animations[0].duration.toFixed(2)}s`;
    animBar.classList.remove('hidden');
  } else if (hasGnTime && gnCtrl) {
    animSelect.classList.remove('hidden');
    animScrub.classList.remove('hidden');
    btnAnimPlay.classList.remove('hidden');
    animSelect.innerHTML = `<option value="0">GeoNodes SceneTime (${gnCtrl.duration.toFixed(2)}s)</option>`;
    btnAnimPlay.textContent = gnCtrl.playing ? 'Pause' : 'Play';
    animScrub.value = String(gnCtrl.currentTime / Math.max(0.001, gnCtrl.duration));
    animTime.textContent = `F${Math.round(gnCtrl.currentFrame)} · ${gnCtrl.currentTime.toFixed(2)}s`;
    animBar.classList.remove('hidden');
  } else if (hasFluid && flCtrl) {
    animSelect.classList.add('hidden');
    animScrub.classList.add('hidden');
    btnAnimPlay.classList.remove('hidden');
    btnAnimPlay.textContent = flCtrl.playing ? 'Pause' : 'Play';
    animTime.textContent = `F${flCtrl.currentFrame} / ${flCtrl.endFrame} · ${formatCompact(flCtrl.particleCount)} pts · ${formatCompact(flCtrl.triangleCount)} tris`;
    animBar.classList.remove('hidden');
  } else if (hasSim) {
    animSelect.classList.add('hidden');
    animScrub.classList.add('hidden');
    btnAnimPlay.classList.add('hidden');
    animTime.textContent = 'Live GeoNodes Physics';
    animBar.classList.remove('hidden');
  } else {
    animBar.classList.add('hidden');
  }

  // Collect outliner items
  cachedOutlinerItems = [];
  root.traverse((obj) => {
    if (obj === root) return;
    if (
      obj instanceof THREE.Mesh ||
      obj instanceof THREE.Camera ||
      obj instanceof THREE.Light ||
      obj.children.length > 0
    ) {
      cachedOutlinerItems.push(obj);
    }
  });
  outlinerSearch.value = '';
  renderOutlinerList('');
  renderMaterialsList(asset);
  renderAuditTab(asset);
  refreshStatusStrip();
  updateCodeSnippet();
  updateDebugHandle();
}

function renderOutlinerList(filter: string): void {
  outlinerList.innerHTML = '';
  const q = filter.trim().toLowerCase();
  const matches = q
    ? cachedOutlinerItems.filter((o) => (o.name || '').toLowerCase().includes(q))
    : cachedOutlinerItems;

  outlinerCount.textContent = `${matches.length}`;

  if (matches.length === 0) {
    outlinerList.innerHTML = '<div class="empty-state">No matching objects.</div>';
    return;
  }

  for (const obj of matches) {
    const row = document.createElement('div');
    row.className = 'outliner-row';

    const tag = document.createElement('span');
    if (obj instanceof THREE.Camera) {
      tag.className = 'type-tag cam';
      tag.textContent = 'CAM';
    } else if (obj instanceof THREE.Light) {
      tag.className = 'type-tag lgt';
      tag.textContent = obj instanceof THREE.RectAreaLight ? 'AREA' : 'LGT';
    } else if (obj instanceof THREE.InstancedMesh) {
      tag.className = 'type-tag inst';
      tag.textContent = `×${obj.count}`;
    } else if (obj instanceof THREE.SkinnedMesh) {
      tag.className = 'type-tag';
      tag.textContent = 'SKN';
    } else if (obj instanceof THREE.Mesh) {
      tag.className = 'type-tag';
      tag.textContent = 'MSH';
    } else {
      tag.className = 'type-tag';
      tag.textContent = 'GRP';
    }

    const nameSpan = document.createElement('span');
    nameSpan.className = 'row-name';
    nameSpan.textContent = obj.name || '(unnamed)';

    const eye = document.createElement('button');
    eye.className = `eye-btn${obj.visible ? '' : ' off'}`;
    eye.title = 'Toggle visibility';
    eye.textContent = obj.visible ? '●' : '○';
    eye.addEventListener('click', (e) => {
      e.stopPropagation();
      obj.visible = !obj.visible;
      eye.textContent = obj.visible ? '●' : '○';
      eye.classList.toggle('off', !obj.visible);
      pbScene.requestRender();
    });

    row.append(tag, nameSpan, eye);
    row.addEventListener('click', () => selectObject(obj, row));
    outlinerList.appendChild(row);
  }
}

function selectObject(obj: THREE.Object3D, rowEl: HTMLElement): void {
  clearSelection();
  rowEl.classList.add('selected');

  if (obj instanceof THREE.Mesh || obj.children.length > 0) {
    selectionBoxHelper = new THREE.BoxHelper(obj, 0xe26d2a);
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
  const propsHtml =
    customKeys.length > 0
      ? `<div class="props-block">${escapeHtml(JSON.stringify(customProps, null, 2))}</div>`
      : '';

  selectionCard.innerHTML = `
    <div class="detail-title">${escapeHtml(obj.name || '(unnamed)')}</div>
    <div class="detail-row"><span>Blender Type</span><span>${escapeHtml(String(obj.userData?.blenderType ?? obj.type))}</span></div>
    <div class="detail-row"><span>Position</span><span>${pos.x.toFixed(2)}, ${pos.y.toFixed(2)}, ${pos.z.toFixed(2)}</span></div>
    <div class="detail-row"><span>Triangles</span><span>${Math.round(tris).toLocaleString()}</span></div>
    <div class="detail-row"><span>Custom Props</span><span>${customKeys.length}</span></div>
    ${propsHtml}
  `;
  selectionCard.classList.remove('hidden');
  pbScene.requestRender();
}

function renderMaterialsList(asset: LoadedBlendAsset): void {
  materialsList.innerHTML = '';
  const mats = asset.parsed.materials;
  materialsCount.textContent = String(mats.length);

  if (mats.length === 0) {
    materialsList.innerHTML = '<div class="empty-state">No materials in file.</div>';
    return;
  }

  if (expandedMaterialName && !mats.some((m) => m.name === expandedMaterialName)) {
    expandedMaterialName = null;
  }

  for (const m of mats) {
    const item = document.createElement('div');
    item.className = 'mat-item';

    const header = document.createElement('div');
    header.className = 'mat-header';
    const liveMat = pbScene.getMaterial(m.name);
    const hex =
      liveMat instanceof THREE.MeshStandardMaterial
        ? `#${liveMat.color.getHexString()}`
        : linearToCssHex(m.baseColorFactor);

    const swatch = document.createElement('span');
    swatch.className = 'swatch';
    swatch.style.background = hex;

    const nameEl = document.createElement('span');
    nameEl.className = 'mat-name';
    nameEl.textContent = m.name;

    const tag = document.createElement('span');
    tag.className = 'type-tag';
    tag.textContent = m.proceduralShader?.isProcedural ? 'PROC' : m.useNodes ? 'BSDF' : 'BASE';

    header.append(swatch, nameEl, tag);
    item.appendChild(header);

    const editor = document.createElement('div');
    editor.className = `mat-editor${expandedMaterialName === m.name ? '' : ' hidden'}`;

    const curMet = liveMat instanceof THREE.MeshStandardMaterial ? liveMat.metalness : m.metallicFactor;
    const curRough = liveMat instanceof THREE.MeshStandardMaterial ? liveMat.roughness : m.roughnessFactor;

    editor.innerHTML = `
      <div class="form-row">
        <span>Base Color</span>
        <input type="color" value="${hex}" data-role="color" />
      </div>
      <div class="form-row">
        <span>Metalness</span>
        <div class="range-inline">
          <input type="range" min="0" max="1" step="0.02" value="${curMet}" data-role="met" />
          <span class="mono val-fixed" data-role="met-val">${curMet.toFixed(2)}</span>
        </div>
      </div>
      <div class="form-row">
        <span>Roughness</span>
        <div class="range-inline">
          <input type="range" min="0" max="1" step="0.02" value="${curRough}" data-role="rough" />
          <span class="mono val-fixed" data-role="rough-val">${curRough.toFixed(2)}</span>
        </div>
      </div>
    `;

    const colorInp = editor.querySelector<HTMLInputElement>('[data-role="color"]')!;
    const metInp = editor.querySelector<HTMLInputElement>('[data-role="met"]')!;
    const metVal = editor.querySelector<HTMLSpanElement>('[data-role="met-val"]')!;
    const roughInp = editor.querySelector<HTMLInputElement>('[data-role="rough"]')!;
    const roughVal = editor.querySelector<HTMLSpanElement>('[data-role="rough-val"]')!;

    colorInp.addEventListener('input', () => {
      swatch.style.background = colorInp.value;
      pbScene.setMaterial(m.name, { color: colorInp.value });
    });
    metInp.addEventListener('input', () => {
      const v = Number.parseFloat(metInp.value);
      metVal.textContent = v.toFixed(2);
      pbScene.setMaterial(m.name, { metalness: v });
    });
    roughInp.addEventListener('input', () => {
      const v = Number.parseFloat(roughInp.value);
      roughVal.textContent = v.toFixed(2);
      pbScene.setMaterial(m.name, { roughness: v });
    });

    header.addEventListener('click', () => {
      const isOpen = !editor.classList.contains('hidden');
      materialsList.querySelectorAll('.mat-editor').forEach((el) => el.classList.add('hidden'));
      if (!isOpen) {
        editor.classList.remove('hidden');
        expandedMaterialName = m.name;
      } else {
        expandedMaterialName = null;
      }
    });

    item.appendChild(editor);
    materialsList.appendChild(item);
  }
}

function renderAuditTab(asset: LoadedBlendAsset): void {
  const { parsed, sceneIndex, instancedBatches, loadMs, usedWorker } = asset;
  const sc = parsed.scenes[sceneIndex];
  const st = parsed.stats;
  const m = pbScene.getMetrics();

  auditKpis.innerHTML = [
    ['Parse / Load', `${Math.round(st.parseMs)} / ${Math.round(loadMs)}ms`],
    ['Triangles', formatCompact(st.triangleCount)],
    ['Worker', usedWorker ? 'Off-Thread' : 'Main Thread'],
    ['Draw Calls', String(m.drawCalls || st.primitiveCount)],
  ]
    .map(
      ([label, val]) =>
        `<div class="kpi-card"><div class="kpi-label">${label}</div><div class="kpi-val">${val}</div></div>`,
    )
    .join('');

  const rows: Array<[string, string]> = [
    ['File', activeFileName],
    ['Blender Header', `v${parsed.header.version} (${parsed.header.format} ${parsed.header.headerSize}B)`],
    ['Compression', parsed.header.compression],
    ['File Size', `${formatBytes(st.inputBytes)} → ${formatBytes(st.uncompressedBytes)}`],
    ['Color Mgmt', `${sc.colorManagement.viewTransform} (EV ${sc.colorManagement.exposure.toFixed(1)})`],
    ['Meshes / Prims', `${st.meshCount} unique / ${st.primitiveCount}`],
    ['Auto-Instanced', `${instancedBatches} batch(es)`],
    ['Modifiers Eval', String(st.evaluatedModifierCount)],
    ['Materials', `${st.materialCount} (${st.proceduralMaterialCount} proc)`],
    ['Packed Images', `${st.packedImageCount} / ${st.imageCount}`],
    ['Custom Props', String(st.customPropertyCount)],
    ['Animations', parsed.animations.length > 0 ? parsed.animations.map((a) => `${a.name} (${a.format})`).join(', ') : '0'],
    ['Cameras / Lights', `${st.cameraCount} cam / ${st.lightCount} light`],
    ['Constraints', String(sc.constraints.length)],
  ];

  binaryInfo.innerHTML = rows
    .map(([k, v]) => `<div class="kv-row"><span>${escapeHtml(k)}</span><span>${escapeHtml(v)}</span></div>`)
    .join('');

  // Group repeated diagnostics cleanly by (code + modifierType) instead of noisy duplicates
  warnBadge.textContent = String(parsed.warnings.length);
  if (parsed.warnings.length === 0) {
    warningsList.innerHTML = '<div class="empty-state">Zero warnings — 100% clean native parse.</div>';
    return;
  }

  const grouped = new Map<string, { code: string; count: number; sample: string; objects: string[] }>();
  for (const w of parsed.warnings) {
    const key = `${w.code}:${w.modifierType ?? w.imagePath ?? ''}`;
    const existing = grouped.get(key);
    if (existing) {
      existing.count++;
      if (w.objectName && existing.objects.length < 4) existing.objects.push(w.objectName);
    } else {
      grouped.set(key, {
        code: w.modifierType ? `${w.code} · ${w.modifierType}` : w.code,
        count: 1,
        sample: w.message,
        objects: w.objectName ? [w.objectName] : [],
      });
    }
  }

  warningsList.innerHTML = Array.from(grouped.values())
    .sort((a, b) => b.count - a.count)
    .map((g) => {
      const detail =
        g.count > 1 && g.objects.length > 0
          ? `Base geometry preserved on ${g.count} objects (e.g. ${g.objects.slice(0, 3).join(', ')})`
          : g.sample;
      return `
        <div class="diag-item">
          <div class="diag-head"><span>${escapeHtml(g.code)}</span><span>×${g.count}</span></div>
          <div class="diag-msg">${escapeHtml(detail)}</div>
        </div>
      `;
    })
    .join('');
}

function updateDebugHandle(): void {
  const asset = pbScene.getAsset();
  const gn = pbScene.getGeoNodesController();
  const fl = pbScene.getFluidController();
  (window as unknown as Record<string, unknown>).__PLUGBLEND_PLAYGROUND__ = {
    loaded: Boolean(asset),
    fileName: activeFileName,
    zeroGlb: true,
    usedWorker: pbScene.usedWorkerOnLastLoad(),
    features: pbScene.getFeatures(),
    performance: pbScene.getPerformance(),
    metrics: pbScene.getMetrics(),
    stats: asset?.parsed.stats ?? null,
    warnings: asset?.parsed.warnings ?? [],
    instancedBatches: asset?.instancedBatches ?? 0,
    activeScene: asset?.parsed.scenes[asset.sceneIndex]?.name ?? null,
    geoNodesPrograms: asset?.parsed.scenes[asset.sceneIndex]?.geoNodesPrograms?.length ?? 0,
    fluidDomains: asset?.parsed.scenes[asset.sceneIndex]?.fluidSimulations?.length ?? 0,
    setFrame: (f: number) => {
      gn?.pause();
      gn?.setFrame(f);
      if (fl && fl.domainCount > 0) {
        fl.pause();
        fl.stepToFrame(f);
      }
      pbScene.requestRender();
    },
    setFluidSolver: (method: 'APIC' | 'FLIP', reset = false) => pbScene.setFluidSolver(method, reset),
    impulseSimulation: (s = 3.2) => pbScene.impulseSimulation(s),
    resetSimulation: () => {
      pbScene.resetSimulation();
      pbScene.resetFluidSimulation();
    },
  };
}

// ---------------------------------------------------------------------------
// 4. Wire Interactive Controls & Drag-and-Drop Testbench
// ---------------------------------------------------------------------------
const localDemoUrls = new Map<string, { url: string; file: string; label: string }>();

async function discoverLocalDemoBlends(): Promise<void> {
  if (!import.meta.env.DEV) return;
  try {
    const res = await fetch('/__local_blends__');
    if (!res.ok) return;
    const list = (await res.json()) as Array<{ key: string; file: string; label: string; url: string }>;
    for (const item of list) {
      localDemoUrls.set(item.key, item);
      if (!assetSelect.querySelector(`option[value="${item.key}"]`)) {
        const opt = document.createElement('option');
        opt.value = item.key;
        opt.textContent = item.label;
        assetSelect.appendChild(opt);
      }
    }
  } catch {
    // Static build or offline: ignore gracefully
  }
}

async function loadNamedAsset(key: string): Promise<void> {
  if (key === 'beach' && beachBlendUrl) {
    activeFileName = 'fixtures/test.blend';
    await pbScene.load(beachBlendUrl);
    return;
  }
  const localDemo = localDemoUrls.get(key);
  if (localDemo) {
    activeFileName = localDemo.file;
    await pbScene.load(localDemo.url);
    return;
  }
  activeFileName = 'scene.blend';
  await pbScene.load(bugattiBlendUrl);
}

assetSelect.addEventListener('change', () => {
  if (assetSelect.value === 'custom') return;
  void loadNamedAsset(assetSelect.value);
});

sceneSelect.addEventListener('change', () => {
  const idx = Number.parseInt(sceneSelect.value, 10);
  if (Number.isFinite(idx)) void pbScene.selectScene(idx);
});

cameraSelect.addEventListener('change', () => {
  if (cameraSelect.value === 'orbit') pbScene.setCamera('orbit');
  else pbScene.setCamera(Number.parseInt(cameraSelect.value, 10));
});

shadingSeg.addEventListener('click', (e) => {
  const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-shading]');
  if (!btn?.dataset.shading) return;
  shadingSeg.querySelectorAll('button').forEach((b) => b.classList.toggle('active', b === btn));
  pbScene.setShading(btn.dataset.shading as ShadingMode);
});

worldSeg.addEventListener('click', (e) => {
  const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-world]');
  if (!btn?.dataset.world) return;
  worldSeg.querySelectorAll('button').forEach((b) => b.classList.toggle('active', b === btn));
  pbScene.setWorldMode(btn.dataset.world === 'blender' ? 'blender' : 'studio');
});

btnFit.addEventListener('click', () => {
  pbScene.setCamera('orbit');
  cameraSelect.value = 'orbit';
  pbScene.frameScene();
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

btnErrorClose.addEventListener('click', hideError);

outlinerSearch.addEventListener('input', () => renderOutlinerList(outlinerSearch.value));

presetButtons.addEventListener('click', (e) => {
  const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-preset]');
  if (!btn?.dataset.preset) return;
  pbScene.setPerformance(btn.dataset.preset as PerformancePreset);
  showToast(`Preset: ${btn.dataset.preset.toUpperCase()}`);
});

ctrlDpr.addEventListener('input', () => {
  const v = Number.parseFloat(ctrlDpr.value);
  valDpr.textContent = `${v.toFixed(2)}x`;
  pbScene.setPerformance({ maxPixelRatio: v });
});

ctrlLod.addEventListener('input', () => {
  const v = Number.parseFloat(ctrlLod.value);
  valLod.textContent = `${Math.round(v * 100)}%`;
  pbScene.setPerformance({ lodBias: v });
});

ctrlMaxTex.addEventListener('change', () => {
  pbScene.setPerformance({ maxTextureSize: Number.parseInt(ctrlMaxTex.value, 10) });
  showToast(`Max texture size: ${ctrlMaxTex.value}px (applied on next load)`);
});

ctrlFrustum.addEventListener('change', () => {
  pbScene.setPerformance({ frustumStreaming: ctrlFrustum.checked });
});

ctrlLazy.addEventListener('change', () => {
  pbScene.setPerformance({ lazyLoad: ctrlLazy.checked });
});

ctrlShadow.addEventListener('change', () => {
  pbScene.setPerformance({ shadowQuality: ctrlShadow.value as ShadowQuality });
});

ctrlFps.addEventListener('change', () => {
  pbScene.setPerformance({ targetFPS: Number.parseInt(ctrlFps.value, 10) });
});

ctrlRenderMode.addEventListener('change', () => {
  pbScene.setPerformance({ renderMode: ctrlRenderMode.value as RenderMode });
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

btnCopyCode.addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(codeSnippetEl.textContent ?? '');
    showToast('Snippet copied to clipboard');
  } catch {
    showToast('Select & copy snippet manually');
  }
});

btnExportReport.addEventListener('click', () => {
  const asset = pbScene.getAsset();
  if (!asset) return;
  const report = {
    file: activeFileName,
    usedWorker: asset.usedWorker,
    loadMs: asset.loadMs,
    header: asset.parsed.header,
    stats: asset.parsed.stats,
    warnings: asset.parsed.warnings,
    scenes: asset.parsed.scenes.map((s) => ({
      name: s.name,
      nodeCount: s.nodes.length,
      colorManagement: s.colorManagement,
      collections: s.collections,
    })),
  };
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${activeFileName.replace(/[^a-z0-9._-]/gi, '_')}.plugblend-audit.json`;
  a.click();
  URL.revokeObjectURL(url);
});

btnAnimPlay.addEventListener('click', () => {
  const anim = pbScene.getAnimationController();
  const gn = pbScene.getGeoNodesController();
  const fl = pbScene.getFluidController();
  const hasAnim = Boolean(anim && anim.clipCount > 0);
  const hasFluid = Boolean(fl && fl.domainCount > 0);
  const isPlaying = hasAnim ? Boolean(anim?.playing) : hasFluid ? Boolean(fl?.playing) : Boolean(gn?.playing);
  if (isPlaying) {
    pbScene.pauseAnimations();
    btnAnimPlay.textContent = 'Play';
  } else {
    if (hasAnim) pbScene.playAnimation(Number.parseInt(animSelect.value, 10) || 0);
    else pbScene.resumeAnimations();
    btnAnimPlay.textContent = 'Pause';
  }
});

btnFluidSolver.addEventListener('click', () => {
  const fl = pbScene.getFluidController();
  if (!fl || fl.domainCount === 0) return;
  const next = fl.solverMethod === 'APIC' ? 'FLIP' : 'APIC';
  pbScene.setFluidSolver(next, false);
  btnFluidSolver.textContent = `Solver: ${next}`;
  showToast(`Switched liquid solver to ${next}`);
});

btnSimImpulse.addEventListener('click', () => {
  pbScene.impulseSimulation(2.4);
  showToast('Applied impulse to Simulation Zone controller');
});

btnSimReset.addEventListener('click', () => {
  pbScene.resetSimulation();
  pbScene.resetFluidSimulation();
  showToast('Simulation reset to frame 1');
});

animSelect.addEventListener('change', () => {
  const anim = pbScene.getAnimationController();
  if (anim && anim.clipCount > 0) {
    pbScene.playAnimation(Number.parseInt(animSelect.value, 10) || 0);
  } else {
    pbScene.resumeAnimations();
  }
  btnAnimPlay.textContent = 'Pause';
});

animScrub.addEventListener('input', () => {
  const anim = pbScene.getAnimationController();
  const gn = pbScene.getGeoNodesController();
  if (anim && anim.duration > 0) {
    const t = Number.parseFloat(animScrub.value) * anim.duration;
    pbScene.seekAnimation(t);
    animTime.textContent = `${t.toFixed(2)}s / ${anim.duration.toFixed(2)}s`;
  } else if (gn && gn.duration > 0) {
    const t = Number.parseFloat(animScrub.value) * gn.duration;
    pbScene.seekAnimation(t);
    animTime.textContent = `F${Math.round(gn.currentFrame)} · ${t.toFixed(2)}s`;
  }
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

// Local .blend file picker & drag-and-drop testbench (accepts ANY file so error guards are testable too!)
async function handleLocalFile(file: File): Promise<void> {
  activeFileName = file.name;
  let customOpt = assetSelect.querySelector<HTMLOptionElement>('option[value="custom"]');
  if (!customOpt) {
    customOpt = document.createElement('option');
    customOpt.value = 'custom';
    assetSelect.prepend(customOpt);
  }
  customOpt.textContent = `Local: ${file.name}`;
  assetSelect.value = 'custom';

  try {
    const asset = await pbScene.load(file);
    showToast(`Loaded ${file.name} (${formatCompact(asset.parsed.stats.triangleCount)} tris)`);
  } catch {
    // Actionable error banner already shown by pbScene.on('error')
  }
}

fileInput.addEventListener('change', () => {
  const f = fileInput.files?.[0];
  if (f) void handleLocalFile(f);
  fileInput.value = '';
});

let dragDepth = 0;
window.addEventListener('dragenter', (e) => {
  e.preventDefault();
  dragDepth++;
  dropOverlay.classList.remove('hidden');
});
window.addEventListener('dragover', (e) => {
  e.preventDefault();
});
window.addEventListener('dragleave', (e) => {
  e.preventDefault();
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) dropOverlay.classList.add('hidden');
});
window.addEventListener('drop', (e) => {
  e.preventDefault();
  dragDepth = 0;
  dropOverlay.classList.add('hidden');
  const f = e.dataTransfer?.files?.[0];
  if (f) void handleLocalFile(f);
});

window.addEventListener('keydown', (e) => {
  if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
  if (e.key === 'f' || e.key === 'F') btnFit.click();
  else if (e.key === 'i' || e.key === 'I') btnToggleSidebar.click();
  else if (e.key === 'h' || e.key === 'H') btnHud.click();
  else if (e.key === ' ' && !animBar.classList.contains('hidden')) {
    e.preventDefault();
    btnAnimPlay.click();
  }
});

// Discover optional local demo .blend files (dev only), then boot showcase asset
void discoverLocalDemoBlends().then(() => {
  const params = new URLSearchParams(window.location.search);
  const requested = params.get('asset') ?? params.get('demo');
  if (requested && (requested === 'scene' || requested === 'beach' || localDemoUrls.has(requested))) {
    assetSelect.value = requested;
    return loadNamedAsset(requested);
  }
  return loadNamedAsset('scene');
});
