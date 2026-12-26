/**
 * @module scene/PlugBlendScene
 * High-level, programmable drop-in controller for loading and rendering native Blender
 * (`.blend`) files directly in the browser with ZERO `.glb`/`.gltf` conversion.
 *
 * Exposes Three.js escape hatches (`.scene`, `.camera`, `.renderer`, `.getObject(name)`,
 * `.onFrame(cb)`), all 9 runtime feature toggles, performance presets + adaptive DPR,
 * and strict `.dispose()` resource management.
 */
import * as THREE from 'three';
import { AnimationController, type PlayAnimationOptions } from '../controls/AnimationController.js';
import { ConstraintSolver } from '../controls/ConstraintSolver.js';
import { FluidController } from '../controls/FluidController.js';
import { GeoNodesController } from '../controls/GeoNodesController.js';
import { OceanController } from '../controls/OceanController.js';
import { OrbitController } from '../controls/OrbitController.js';
import { ParticleController } from '../controls/ParticleController.js';
import { PhysicsController } from '../controls/PhysicsController.js';
import { ResizeController } from '../controls/ResizeController.js';
import { ScrollSyncController, type ScrollSyncOptions } from '../controls/ScrollSyncController.js';
import { BlendWorkerParser } from '../core/BlendWorkerParser.js';
import { EventEmitter, type EventHandler } from '../core/EventEmitter.js';
import type {
  BlendSource,
  BlendWorkerParserOptions,
  FeatureFlags,
  FluidSolverMethod,
  LoadProgressEvent,
  ParsedBlendScene,
  PerformanceConfig,
  PerformanceMetrics,
  PerformancePreset,
  PerformanceSettings,
  PlugBlendFeature,
  ShadingMode,
  WorldMode,
} from '../core/types.js';
import type { AnimationRigRuntime } from '../extensions/AnimationRigAdapter.js';
import { defaultExtensionRegistry, type PlugBlendExtensionRegistry } from '../extensions/registry.js';
import { ResourceTracker } from '../performance/disposal.js';
import { PerformanceHUD } from '../performance/PerformanceHUD.js';
import { PerformanceManager } from '../performance/PerformanceManager.js';
import { RenderLoop } from '../performance/RenderLoop.js';
import { PostProcessingManager } from '../three/PostProcessingManager.js';
import { buildThreeSceneFromParsed, type BuiltBlendScene } from '../three/SceneBuilder.js';
import { VolumeRaymarchController } from '../three/VolumeRaymarcher.js';
import {
  applyBlenderWorld,
  applyColorManagement,
  createStudioRig,
  type StudioRig,
} from '../three/WorldBuilder.js';
import { PlugBlendError } from '../utils/errors.js';
import {
  applyDefaultRendererColorManagement,
  DEFAULT_CAMERA_OPTICS,
  DEFAULT_ENVIRONMENT_INTENSITY,
  DEFAULT_SHADING_MODE,
  DEFAULT_STUDIO_BACKGROUND,
  DEFAULT_WORLD_MODE,
} from './defaults.js';
import { FeatureManager } from './FeatureManager.js';

export interface MaterialUpdateProps {
  color?: THREE.ColorRepresentation;
  metalness?: number;
  roughness?: number;
  opacity?: number;
  transparent?: boolean;
  emissive?: THREE.ColorRepresentation;
  emissiveIntensity?: number;
  clearcoat?: number;
  clearcoatRoughness?: number;
  transmission?: number;
  ior?: number;
  wireframe?: boolean;
  side?: THREE.Side;
}

export interface LoadedBlendAsset {
  /** Parsed engine-agnostic `.blend` AST, header, scenes, materials, warnings, and stats. */
  parsed: ParsedBlendScene;
  /** Active mounted Three.js scene group. */
  root: THREE.Group;
  /** Active scene index inside `parsed.scenes`. */
  sceneIndex: number;
  /** All Three.js cameras extracted from the active Blender scene. */
  cameras: THREE.Camera[];
  /** All Three.js lights extracted from the active Blender scene. */
  lights: THREE.Light[];
  /** Native `THREE.AnimationClip`s built directly from Blender F-Curves. */
  animations: THREE.AnimationClip[];
  /** Total load + parse + build duration in milliseconds. */
  loadMs: number;
  /** Number of auto-instanced + GeoNodes `InstancedMesh` batches created. */
  instancedBatches: number;
  /** Whether binary parsing ran off-main-thread inside a Web Worker. */
  usedWorker: boolean;
}

export interface PlugBlendLoadOptions extends Omit<BlendWorkerParserOptions, 'onLoad'> {
  /** Completion callback receiving the mounted `LoadedBlendAsset` (in addition to Promise resolution). */
  onLoad?: (asset: LoadedBlendAsset) => void;
}

/** Context passed to `.onFrame(cb)` escape-hatch listeners on every rendered frame. */
export interface FrameTickContext {
  delta: number;
  elapsed: number;
  frameIntervalMs: number;
  scene: THREE.Scene;
  camera: THREE.Camera;
  renderer: THREE.WebGLRenderer;
  metrics: PerformanceMetrics;
}

export interface PlugBlendSceneOptions {
  /** Initial feature flags (all toggleable live at runtime via `scene.toggle(feature, enabled)`). */
  features?: Partial<FeatureFlags>;
  /** Initial performance preset and/or granular settings overrides. */
  performance?: PerformanceConfig | PerformancePreset;
  /** Initial scene shading mode (default: `'pbr'`). */
  shading?: ShadingMode;
  /** Initial world environment mode: `'studio'` fallback or `'blender'` native world (default: `'studio'`). */
  worldMode?: WorldMode;
  /** Optional background color hex/CSS when in studio mode (default: `'#101520'`). */
  backgroundColor?: string | number;
  /** Target procedural shader compiler (`'webgl' | 'tsl' | 'none'`, default: `'webgl'`). */
  proceduralShaderTarget?: 'webgl' | 'tsl' | 'none';
  /** Automatically frame the scene bounding box after loading (default: `true`). */
  autoFrame?: boolean;
  /** Optional isolated extension registry (defaults to `defaultExtensionRegistry`). */
  extensions?: PlugBlendExtensionRegistry;
  /** Optional parser defaults forwarded to `BlendWorkerParser`. */
  parserOptions?: Partial<BlendWorkerParserOptions>;
}

export interface PlugBlendEventMap extends Record<string, unknown> {
  progress: LoadProgressEvent;
  load: LoadedBlendAsset;
  error: Error;
  frame: FrameTickContext;
  resize: { width: number; height: number; pixelRatio: number };
  toggle: { feature: PlugBlendFeature; enabled: boolean };
  performance: PerformanceSettings;
  visibility: { visible: boolean; reason: 'offscreen' | 'hidden' | 'active' };
}

function resolveTarget(target: string | HTMLElement | HTMLCanvasElement): {
  container: HTMLElement;
  canvas: HTMLCanvasElement;
  createdCanvas: boolean;
} {
  let el: HTMLElement | null = null;
  if (typeof target === 'string') {
    if (typeof document === 'undefined') {
      throw new PlugBlendError('INVALID_INPUT', 'PlugBlendScene requires a DOM environment for string selectors.');
    }
    el = document.querySelector<HTMLElement>(target);
    if (!el) {
      throw new PlugBlendError('INVALID_INPUT', `PlugBlendScene container not found for selector "${target}".`);
    }
  } else {
    el = target;
  }

  if (typeof HTMLCanvasElement !== 'undefined' && el instanceof HTMLCanvasElement) {
    const parent = el.parentElement ?? el;
    return { container: parent, canvas: el, createdCanvas: false };
  }

  const canvas = document.createElement('canvas');
  canvas.style.width = '100%';
  canvas.style.height = '100%';
  canvas.style.display = 'block';
  el.appendChild(canvas);
  return { container: el, canvas, createdCanvas: true };
}

/**
 * Production drop-in native `.blend` 3D scene viewer & programmable controller.
 *
 * @example
 * ```ts
 * import { PlugBlendScene } from 'plugblend';
 * import sceneBlendUrl from './scene.blend?url';
 *
 * const scene = new PlugBlendScene('#viewer', {
 *   features: { debugHUD: true },
 *   performance: { preset: 'auto' },
 * });
 * await scene.load(sceneBlendUrl);
 * ```
 */
export class PlugBlendScene {
  /** Escape hatch: underlying `THREE.Scene` for adding custom lights, meshes, helpers, or shaders. */
  public readonly scene: THREE.Scene;
  /** Escape hatch: underlying `THREE.WebGLRenderer`. */
  public readonly renderer: THREE.WebGLRenderer;
  public readonly canvas: HTMLCanvasElement;
  public readonly container: HTMLElement;
  public readonly features: FeatureManager;
  public readonly performance: PerformanceManager;

  private readonly events = new EventEmitter<PlugBlendEventMap>();
  private readonly frameListeners = new Set<(ctx: FrameTickContext) => void>();
  private readonly coreTracker = new ResourceTracker();
  private assetTracker = new ResourceTracker();
  private readonly createdCanvas: boolean;

  private readonly workerParser: BlendWorkerParser;
  private readonly orbitController: OrbitController;
  private readonly resizeController: ResizeController;
  private readonly renderLoop: RenderLoop;
  private readonly hud: PerformanceHUD;
  private readonly studioRig: StudioRig;
  private readonly modelRoot: THREE.Group;
  private readonly orbitCamera: THREE.PerspectiveCamera;
  private readonly studioBg: THREE.Color;
  private readonly extensions: PlugBlendExtensionRegistry;

  private activeCamera: THREE.Camera;
  private shadingMode: ShadingMode;
  private worldMode: WorldMode;
  private proceduralShaderTarget: 'webgl' | 'tsl' | 'none';
  private autoFrame: boolean;
  private defaultParserOptions: Partial<BlendWorkerParserOptions>;

  private parsedScene: ParsedBlendScene | null = null;
  private builtScene: BuiltBlendScene | null = null;
  private lastLoadedAsset: LoadedBlendAsset | null = null;
  private animationController: AnimationController | null = null;
  private geoNodesController: GeoNodesController | null = null;
  private fluidController: FluidController | null = null;
  private oceanController: OceanController | null = null;
  private particleController: ParticleController | null = null;
  private volumeController: VolumeRaymarchController | null = null;
  private constraintSolver: ConstraintSolver | null = null;
  private physicsController: PhysicsController | null = null;
  private scrollSyncController: ScrollSyncController | null = null;
  private postProcessing: PostProcessingManager | null = null;
  private rigRuntimes: AnimationRigRuntime[] = [];
  private scrollSyncOptions: ScrollSyncOptions = {};

  private readonly clayMaterial: THREE.MeshStandardMaterial;
  private readonly normalMaterial: THREE.MeshNormalMaterial;
  private readonly originalMaterials = new WeakMap<THREE.Mesh, THREE.Material | THREE.Material[]>();
  private readonly originalLightIntensities = new WeakMap<THREE.Light, number>();
  private worldTracker = new ResourceTracker();

  private activeLoadAbort: AbortController | null = null;
  private lastUsedWorker = false;
  private disposed = false;

  constructor(
    target: string | HTMLElement | HTMLCanvasElement,
    options: PlugBlendSceneOptions = {},
  ) {
    const resolved = resolveTarget(target);
    this.container = resolved.container;
    this.canvas = resolved.canvas;
    this.createdCanvas = resolved.createdCanvas;

    this.shadingMode = options.shading ?? DEFAULT_SHADING_MODE;
    this.worldMode = options.worldMode ?? DEFAULT_WORLD_MODE;
    this.proceduralShaderTarget = options.proceduralShaderTarget ?? 'webgl';
    this.autoFrame = options.autoFrame ?? true;
    this.extensions = options.extensions ?? defaultExtensionRegistry;
    this.defaultParserOptions = options.parserOptions ?? {};
    this.studioBg = new THREE.Color(options.backgroundColor ?? DEFAULT_STUDIO_BACKGROUND);

    // 1. Initialize FeatureManager & PerformanceManager
    this.features = new FeatureManager(options.features);
    this.performance = new PerformanceManager(options.performance ?? 'auto');
    const perfSettings = this.performance.getSettings();

    // 2. Initialize WebGLRenderer with performance settings & sensible color management
    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: perfSettings.antialias,
      powerPreference: perfSettings.powerPreference,
      alpha: false,
      preserveDrawingBuffer: false,
    });
    applyDefaultRendererColorManagement(this.renderer);

    // Refresh device profile using live WebGL GPU info if preset === 'auto'
    const gl = this.renderer.getContext();
    if (gl) {
      this.performance.refreshDeviceProfile(gl);
    }

    // 3. Initialize Scene, Studio Lighting Fallback, and Default Orbit Camera
    this.scene = new THREE.Scene();
    this.scene.background = this.studioBg.clone();

    this.studioRig = createStudioRig(this.renderer, this.coreTracker);
    this.scene.add(this.studioRig.group);
    if (this.studioRig.envTexture) {
      this.scene.environment = this.studioRig.envTexture;
      this.scene.environmentIntensity = DEFAULT_ENVIRONMENT_INTENSITY;
    }

    this.modelRoot = new THREE.Group();
    this.modelRoot.name = '__PlugBlendModelRoot__';
    this.scene.add(this.modelRoot);

    this.clayMaterial = this.coreTracker.trackMaterial(
      new THREE.MeshStandardMaterial({
        name: 'PlugBlendClay',
        color: 0xcbd5e1,
        roughness: 0.72,
        metalness: 0.05,
      }),
    );
    this.normalMaterial = this.coreTracker.trackMaterial(new THREE.MeshNormalMaterial());

    const initW = Math.max(1, this.container.clientWidth || this.canvas.clientWidth || 800);
    const initH = Math.max(1, this.container.clientHeight || this.canvas.clientHeight || 600);
    this.orbitCamera = new THREE.PerspectiveCamera(
      DEFAULT_CAMERA_OPTICS.fov,
      initW / initH,
      DEFAULT_CAMERA_OPTICS.near,
      DEFAULT_CAMERA_OPTICS.far,
    );
    this.orbitCamera.name = 'PlugBlendOrbitCamera';
    this.orbitCamera.position.set(
      DEFAULT_CAMERA_OPTICS.position[0],
      DEFAULT_CAMERA_OPTICS.position[1],
      DEFAULT_CAMERA_OPTICS.position[2],
    );
    this.activeCamera = this.orbitCamera;

    // 4. Initialize Smart RenderLoop BEFORE attaching PerformanceManager
    //    so initial DPR/settings callbacks safely trigger requestRender().
    this.renderLoop = new RenderLoop(this.canvas, {
      onFrame: (delta, elapsed, frameIntervalMs) => this.stepAndRender(delta, elapsed, frameIntervalMs),
      onVisibilityChange: (visible, reason) => {
        this.events.emit('visibility', { visible, reason });
      },
    });

    // 5. Attach PerformanceManager -> WebGLRenderer + Scene
    this.performance.attach(this.renderer, this.scene, {
      onDprChange: (dpr) => {
        const w = Math.max(1, this.container.clientWidth || this.canvas.clientWidth || 1);
        const h = Math.max(1, this.container.clientHeight || this.canvas.clientHeight || 1);
        this.postProcessing?.setSize(w, h, dpr);
        this.events.emit('resize', { width: w, height: h, pixelRatio: dpr });
        this.requestRender();
      },
      onSettingsChange: (s) => {
        this.renderLoop?.configure({
          targetFPS: s.targetFPS,
          pauseWhenOffscreen: s.pauseWhenOffscreen,
          renderMode: s.renderMode,
        });
        const sm = this.builtScene?.streamingManager;
        if (sm) {
          sm.setShadowsEnabled(this.features.isEnabled('shadows') && s.shadowQuality !== 'off');
          if (!s.lazyLoad && !s.frustumStreaming) {
            sm.hydrateAll(s);
          }
        }
        this.events.emit('performance', s);
        this.requestRender();
      },
    });
    this.performance.setShadowsFeatureEnabled(this.features.isEnabled('shadows'));

    const curPerf = this.performance.getSettings();
    this.renderLoop.configure({
      targetFPS: curPerf.targetFPS,
      pauseWhenOffscreen: curPerf.pauseWhenOffscreen,
      renderMode: curPerf.renderMode,
    });

    // 6. Initialize Web Worker Parser, OrbitController, ResizeController, and HUD
    this.workerParser = new BlendWorkerParser({
      ...this.defaultParserOptions,
      extensions: this.extensions,
      useWorker: curPerf.useWorker,
    });

    this.orbitController = new OrbitController(this.orbitCamera, this.canvas, () => {
      this.requestRender();
    });
    this.orbitController.setEnabled(this.features.isEnabled('orbitControls'));

    this.resizeController = new ResizeController(this.container, {
      throttleMs: 80,
      onResize: (w, h) => this.resize(w, h),
    });

    this.hud = new PerformanceHUD();
    this.hud.mount(this.container);
    this.hud.setVisible(this.features.isEnabled('debugHUD'));

    // 7. Wire all 9 unified FeatureManager runtime toggles
    this.bindFeatureHandlers();
    this.resize(initW, initH);
    if (this.features.isEnabled('autoResize')) {
      this.resizeController.attach();
    }

    this.renderLoop.start();
  }

  // -------------------------------------------------------------------------
  // Escape Hatches (Three.js Interop)
  // -------------------------------------------------------------------------

  /** Escape hatch: active `THREE.Camera` currently rendering the scene. */
  get camera(): THREE.Camera {
    return this.activeCamera;
  }

  /**
   * Escape hatch: looks up any loaded Blender object (or custom object added to `.scene`)
   * by exact or case-insensitive name.
   */
  getObject(name: string): THREE.Object3D | null {
    if (this.builtScene) {
      const exact = this.builtScene.objectsByName.get(name);
      if (exact) return exact;
      const lower = name.toLowerCase();
      for (const [k, v] of this.builtScene.objectsByName.entries()) {
        if (k.toLowerCase() === lower) return v;
      }
    }
    return this.modelRoot.getObjectByName(name) ?? this.scene.getObjectByName(name) ?? null;
  }

  /**
   * Escape hatch: registers a per-frame callback receiving `{ delta, elapsed, scene, camera, renderer, metrics }`
   * for integrating GSAP, Lenis, custom shaders, or third-party physics.
   * Returns an unsubscribe function.
   */
  onFrame(callback: (ctx: FrameTickContext) => void): () => void {
    this.frameListeners.add(callback);
    return () => {
      this.frameListeners.delete(callback);
    };
  }

  // -------------------------------------------------------------------------
  // Public Lifecycle & Native .blend Loading API
  // -------------------------------------------------------------------------

  /**
   * Loads and mounts a native `.blend` file directly from a URL string (including Vite `?url`),
   * `URL`, `ArrayBuffer`, `Uint8Array`, `File`, or `Blob` with streaming progress and ZERO `.glb` conversion.
   * Supports both `await scene.load(src)` and callback options (`onProgress`, `onLoad`, `onError`).
   */
  async load(
    source: BlendSource,
    options: PlugBlendLoadOptions = {},
  ): Promise<LoadedBlendAsset> {
    this.assertNotDisposed();
    const t0 = performance.now();

    // Cancel any previous in-flight load cleanly
    if (this.activeLoadAbort) {
      this.activeLoadAbort.abort();
    }
    const abortCtrl = new AbortController();
    this.activeLoadAbort = abortCtrl;
    if (options.signal) {
      if (options.signal.aborted) abortCtrl.abort();
      else options.signal.addEventListener('abort', () => abortCtrl.abort(), { once: true });
    }

    const { onLoad: userOnLoad, ...restOpts } = options;

    const mergedOpts: BlendWorkerParserOptions = {
      ...this.defaultParserOptions,
      extensions: this.extensions,
      useWorker: this.performance.getSettings().useWorker,
      ...restOpts,
      signal: abortCtrl.signal,
      onProgress: (ev) => {
        options.onProgress?.(ev);
        this.events.emit('progress', ev);
      },
      onError: (err) => {
        options.onError?.(err);
        this.events.emit('error', err);
      },
    };

    try {
      const { scene: parsed, meta } = await this.workerParser.loadWithMeta(source, mergedOpts);
      if (this.disposed) {
        throw new PlugBlendError('DISPOSED', 'PlugBlendScene was disposed while loading.');
      }

      this.lastUsedWorker = meta.usedWorker;
      this.parsedScene = parsed;
      const asset = await this.mountParsedScene(parsed, parsed.activeSceneIndex, t0);
      this.activeLoadAbort = null;
      userOnLoad?.(asset);
      this.events.emit('load', asset);
      return asset;
    } catch (err) {
      this.activeLoadAbort = null;
      throw err;
    }
  }

  /**
   * Switches to a different Blender `Scene` datablock inside the currently loaded `.blend` file.
   */
  async selectScene(sceneIndex: number): Promise<LoadedBlendAsset | null> {
    if (!this.parsedScene) return null;
    const t0 = performance.now();
    return this.mountParsedScene(this.parsedScene, sceneIndex, t0);
  }

  // -------------------------------------------------------------------------
  // Unified Feature Toggles & Performance Controls
  // -------------------------------------------------------------------------

  /** Enables or disables any of the 9 PlugBlend subsystems cleanly at runtime. */
  toggle(feature: PlugBlendFeature, enabled?: boolean): boolean {
    this.assertNotDisposed();
    const next = this.features.toggle(feature, enabled);
    this.events.emit('toggle', { feature, enabled: next });
    this.requestRender();
    return next;
  }

  /** Returns `true` if `feature` is currently enabled. */
  isFeatureEnabled(feature: PlugBlendFeature): boolean {
    return this.features.isEnabled(feature);
  }

  /** Returns an immutable snapshot of all 9 feature toggle flags. */
  getFeatures(): Readonly<FeatureFlags> {
    return this.features.getAll();
  }

  /** Updates performance preset (`'auto' | 'low' | 'medium' | 'high' | 'ultra'`) or granular controls at runtime. */
  setPerformance(config: PerformanceConfig | PerformancePreset): PerformanceSettings {
    this.assertNotDisposed();
    return this.performance.setPerformance(config);
  }

  /** Returns the current live performance settings snapshot. */
  getPerformance(): Readonly<PerformanceSettings> {
    return this.performance.getSettings();
  }

  /** Alias for `getPerformance()`. */
  getPerformanceSettings(): Readonly<PerformanceSettings> {
    return this.performance.getSettings();
  }

  /** Returns the last loaded & mounted `LoadedBlendAsset`, if any. */
  getAsset(): LoadedBlendAsset | null {
    return this.lastLoadedAsset;
  }

  /** Returns live telemetry metrics (FPS, frame time, DPR, draw calls, triangles, GPU memory). */
  getMetrics(): PerformanceMetrics {
    return this.performance.getMetrics(
      this.renderLoop.isPaused(),
      this.renderLoop.getPauseReason(),
    );
  }

  // -------------------------------------------------------------------------
  // Programmable Scene Customization API
  // -------------------------------------------------------------------------

  /** Returns the parsed engine-agnostic `.blend` AST for the currently loaded file. */
  getParsedScene(): ParsedBlendScene | null {
    return this.parsedScene;
  }

  /** Returns whether the most recent `.blend` load ran off-main-thread inside a Web Worker. */
  usedWorkerOnLastLoad(): boolean {
    return this.lastUsedWorker;
  }

  /** Returns the mounted Three.js root group for the active `.blend` scene. */
  getModelRoot(): THREE.Group {
    return this.modelRoot;
  }

  /** Finds a loaded Three.js material by exact or case-insensitive Blender material name. */
  getMaterial(name: string): THREE.Material | null {
    if (!this.builtScene) return null;
    const allMats = this.builtScene.materialBuilder.getBuiltMaterials();
    const exact = allMats.get(name) ?? this.builtScene.materialsByName.get(name);
    if (exact) return exact;
    const lower = name.toLowerCase();
    for (const [k, v] of allMats.entries()) {
      if (k.toLowerCase() === lower) return v;
    }
    return null;
  }

  /** Returns all deduplicated Three.js materials built from the active `.blend` scene. */
  getMaterials(): Map<string, THREE.Material> {
    return this.builtScene ? this.builtScene.materialBuilder.getBuiltMaterials() : new Map();
  }

  /**
   * Programmatically updates PBR properties on a loaded Blender material by name
   * (or replaces a named object's material when passed a `THREE.Material`).
   */
  setMaterial(name: string, propsOrMaterial: MaterialUpdateProps | THREE.Material): boolean {
    if (propsOrMaterial instanceof THREE.Material) {
      const obj = this.getObject(name);
      if (!obj) return false;
      this.assetTracker.trackMaterial(propsOrMaterial);
      obj.traverse((child) => {
        if (child instanceof THREE.Mesh) {
          child.material = propsOrMaterial;
          this.originalMaterials.set(child, propsOrMaterial);
        }
      });
      this.requestRender();
      return true;
    }

    const mat = this.getMaterial(name);
    if (!mat) return false;
    const p = propsOrMaterial;

    if (mat instanceof THREE.MeshStandardMaterial) {
      if (p.color !== undefined) mat.color.set(p.color);
      if (p.metalness !== undefined) mat.metalness = p.metalness;
      if (p.roughness !== undefined) mat.roughness = p.roughness;
      if (p.emissive !== undefined) mat.emissive.set(p.emissive);
      if (p.emissiveIntensity !== undefined) mat.emissiveIntensity = p.emissiveIntensity;
      if (p.wireframe !== undefined) mat.wireframe = p.wireframe;
    }
    if (mat instanceof THREE.MeshPhysicalMaterial) {
      if (p.clearcoat !== undefined) mat.clearcoat = p.clearcoat;
      if (p.clearcoatRoughness !== undefined) mat.clearcoatRoughness = p.clearcoatRoughness;
      if (p.transmission !== undefined) mat.transmission = p.transmission;
      if (p.ior !== undefined) mat.ior = p.ior;
    }
    if (p.opacity !== undefined) {
      mat.opacity = p.opacity;
      if (p.opacity < 1 && p.transparent === undefined) mat.transparent = true;
    }
    if (p.transparent !== undefined) mat.transparent = p.transparent;
    if (p.side !== undefined) mat.side = p.side;
    mat.needsUpdate = true;
    this.requestRender();
    return true;
  }

  /** Returns all cameras extracted from the active `.blend` scene. */
  getCameras(): THREE.Camera[] {
    return this.builtScene ? [...this.builtScene.cameras] : [];
  }

  /** Returns the currently active `THREE.Camera` (either the built-in orbit camera or a Blender camera). */
  getCamera(): THREE.Camera {
    return this.activeCamera;
  }

  /**
   * Switches active camera to `'orbit'` (built-in interactive overview), a Blender camera name
   * or index, or a custom `THREE.Camera` instance.
   */
  setCamera(cameraOrRef: 'orbit' | string | number | THREE.Camera): THREE.Camera {
    if (cameraOrRef === 'orbit') {
      this.activeCamera = this.orbitCamera;
    } else if (cameraOrRef instanceof THREE.Camera) {
      this.activeCamera = cameraOrRef;
    } else if (typeof cameraOrRef === 'number') {
      this.activeCamera = this.builtScene?.cameras[cameraOrRef] ?? this.orbitCamera;
    } else {
      const found = this.builtScene?.cameras.find(
        (c) => c.name === cameraOrRef || c.name.toLowerCase() === cameraOrRef.toLowerCase(),
      );
      this.activeCamera = found ?? this.orbitCamera;
    }

    const w = Math.max(1, this.container.clientWidth || this.canvas.clientWidth || 1);
    const h = Math.max(1, this.container.clientHeight || this.canvas.clientHeight || 1);
    this.updateCameraAspect(w, h);
    this.orbitController.setEnabled(
      this.features.isEnabled('orbitControls') && this.activeCamera === this.orbitCamera,
    );

    if (this.postProcessing) {
      const dof = this.builtScene?.cameraDofByName.get(this.activeCamera.name) ?? null;
      this.postProcessing.setCamera(this.activeCamera, dof);
    }
    this.requestRender();
    return this.activeCamera;
  }

  /** Frames the active scene (or a specific object) using the orbit camera. */
  frameScene(target?: THREE.Object3D): THREE.Box3 {
    const extraBox = new THREE.Box3();
    if (!target || target === this.modelRoot || target === this.builtScene?.root) {
      this.builtScene?.streamingManager?.expandBounds(extraBox);
    }
    const box = this.orbitController.frameObject(target ?? this.modelRoot, extraBox);
    this.requestRender();
    return box;
  }

  /** Returns all lights extracted from the active `.blend` scene. */
  getLights(): THREE.Light[] {
    return this.builtScene ? [...this.builtScene.lights] : [];
  }

  /** Adds a custom Three.js light to the scene and applies active shadow quality settings. */
  addLight(light: THREE.Light): this {
    this.scene.add(light);
    this.performance.applyShadowQuality();
    this.requestRender();
    return this;
  }

  /** Returns all native `THREE.AnimationClip`s built from the `.blend` file. */
  getAnimations(): THREE.AnimationClip[] {
    return this.animationController?.clips ?? [];
  }

  getAnimationController(): AnimationController | null {
    return this.animationController;
  }

  playAnimation(
    nameOrIndex: string | number = 0,
    options?: PlayAnimationOptions,
  ): THREE.AnimationAction | null {
    if (!this.animationController) return null;
    const action = this.animationController.play(nameOrIndex, options);
    this.requestRender();
    return action;
  }

  pauseAnimations(): void {
    this.animationController?.pause();
    this.geoNodesController?.pause();
    this.fluidController?.pause();
  }

  resumeAnimations(): void {
    this.animationController?.resume();
    this.geoNodesController?.play();
    this.fluidController?.play();
    this.requestRender();
  }

  seekAnimation(seconds: number): void {
    this.animationController?.seek(seconds);
    this.geoNodesController?.seek(seconds);
    this.requestRender();
  }

  getGeoNodesController(): GeoNodesController | null {
    return this.geoNodesController;
  }

  getFluidController(): FluidController | null {
    return this.fluidController;
  }

  /** Switches active Blender liquid simulations between `'APIC'` and `'FLIP'` solvers live. */
  setFluidSolver(method: FluidSolverMethod, reset = false): void {
    this.fluidController?.setSolverMethod(method, reset);
    this.requestRender();
  }

  /** Resets all active liquid simulations back to frame 1. */
  resetFluidSimulation(): void {
    this.fluidController?.reset();
    this.requestRender();
  }

  /** Deterministically advances (or resets & advances) active liquid simulations to `frame`. */
  stepFluidToFrame(frame: number): void {
    this.fluidController?.stepToFrame(frame);
    this.requestRender();
  }

  /** Applies an interactive impulse to live Simulation Zone controllers (e.g. Jiggly Pudding `Empty`). */
  impulseSimulation(strength = 3.2): boolean {
    const ok = this.geoNodesController?.impulseSimulation(strength) ?? false;
    if (ok) this.requestRender();
    return ok;
  }

  /** Resets any active Geometry Nodes Simulation Zones back to frame 0. */
  resetSimulation(): void {
    this.geoNodesController?.resetSimulation();
    this.requestRender();
  }

  getConstraintSolver(): ConstraintSolver | null {
    return this.constraintSolver;
  }

  getPhysicsController(): PhysicsController | null {
    return this.physicsController;
  }

  getScrollSyncController(): ScrollSyncController | null {
    return this.scrollSyncController;
  }

  /** Configures scroll-triggered animation scrubbing, Blender Curve camera rails, and callbacks. */
  setScrollSync(options: ScrollSyncOptions): ScrollSyncController {
    this.scrollSyncOptions = options;
    this.scrollSyncController?.dispose();
    const firstCurve = this.builtScene
      ? Array.from(this.builtScene.curvePaths.values())[0]
      : undefined;

    this.scrollSyncController = new ScrollSyncController({
      animationController: this.animationController,
      camera: this.orbitCamera,
      cameraPath: options.cameraPath !== undefined ? options.cameraPath : firstCurve?.points ?? null,
      cameraPathClosed: options.cameraPathClosed ?? firstCurve?.closed ?? false,
      constraintSolver: this.constraintSolver,
      ...options,
      onProgressChange: (p) => {
        options.onProgressChange?.(p);
        this.requestRender();
      },
    });
    this.scrollSyncController.enabled = this.features.isEnabled('scrollSync');
    if (this.features.isEnabled('scrollSync')) {
      this.scrollSyncController.attach(options.target ?? undefined);
    }
    return this.scrollSyncController;
  }

  /** Switches viewport shading mode (`'pbr' | 'clay' | 'normals' | 'wireframe'`). */
  setShading(mode: ShadingMode): void {
    this.shadingMode = mode;
    this.modelRoot.traverse((obj) => {
      if (!(obj instanceof THREE.Mesh)) return;
      if (!this.originalMaterials.has(obj)) this.originalMaterials.set(obj, obj.material);
      const orig = this.originalMaterials.get(obj)!;
      if (mode === 'pbr') {
        obj.material = orig;
        this.setWireframeFlag(orig, false);
      } else if (mode === 'wireframe') {
        obj.material = orig;
        this.setWireframeFlag(orig, true);
      } else if (mode === 'clay') {
        obj.material = this.clayMaterial;
      } else if (mode === 'normals') {
        obj.material = this.normalMaterial;
      }
    });
    this.requestRender();
  }

  getShading(): ShadingMode {
    return this.shadingMode;
  }

  /** Switches between `'studio'` fallback lighting/IBL and native `'blender'` World environment. */
  setWorldMode(mode: WorldMode): void {
    this.worldMode = mode;
    this.applyEnvironmentAndLighting();
    this.requestRender();
  }

  getWorldMode(): WorldMode {
    return this.worldMode;
  }

  // -------------------------------------------------------------------------
  // Events & Render Loop Control
  // -------------------------------------------------------------------------

  on<K extends keyof PlugBlendEventMap>(
    event: K,
    handler: EventHandler<PlugBlendEventMap[K]>,
  ): () => void {
    return this.events.on(event, handler);
  }

  once<K extends keyof PlugBlendEventMap>(
    event: K,
    handler: EventHandler<PlugBlendEventMap[K]>,
  ): () => void {
    return this.events.once(event, handler);
  }

  off<K extends keyof PlugBlendEventMap>(
    event: K,
    handler: EventHandler<PlugBlendEventMap[K]>,
  ): void {
    this.events.off(event, handler);
  }

  /** Requests an immediate frame render (essential when using `renderMode: 'on-demand'`). */
  requestRender(): void {
    this.renderLoop?.requestRender();
  }

  start(): void {
    this.renderLoop.start();
  }

  stop(): void {
    this.renderLoop.stop();
  }

  /** Resizes renderer, active camera projection, and post-processing targets cleanly. */
  resize(width?: number, height?: number): void {
    if (this.disposed) return;
    const w = Math.max(1, Math.floor(width ?? (this.container.clientWidth || this.canvas.clientWidth || 1)));
    const h = Math.max(1, Math.floor(height ?? (this.container.clientHeight || this.canvas.clientHeight || 1)));
    const dpr = this.performance.getPixelRatio();
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(w, h, false);
    this.updateCameraAspect(w, h);
    this.postProcessing?.setSize(w, h, dpr);
    this.events.emit('resize', { width: w, height: h, pixelRatio: dpr });
    this.requestRender();
  }

  /**
   * Complete teardown pipeline releasing all GPU geometries, materials, textures,
   * render targets, Web Workers, observers, DOM HUD, and event listeners.
   */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    this.activeLoadAbort?.abort();
    this.activeLoadAbort = null;

    this.renderLoop.dispose();
    this.resizeController.dispose();
    this.orbitController.dispose();
    this.scrollSyncController?.dispose();
    this.scrollSyncController = null;
    this.disposeCurrentAsset();

    this.hud.dispose();
    this.workerParser.dispose();
    this.coreTracker.disposeAll();
    this.worldTracker.disposeAll();
    this.features.clearListeners();
    this.events.clear();
    this.frameListeners.clear();

    this.renderer.dispose();
    if (this.createdCanvas && this.canvas.parentElement) {
      this.canvas.parentElement.removeChild(this.canvas);
    }
  }

  // -------------------------------------------------------------------------
  // Internal Scene Mounting, Feature Wiring & Render Tick
  // -------------------------------------------------------------------------

  private assertNotDisposed(): void {
    if (this.disposed) {
      throw new PlugBlendError('DISPOSED', 'PlugBlendScene has been disposed.');
    }
  }

  private async mountParsedScene(
    parsed: ParsedBlendScene,
    sceneIndex: number,
    tStart: number,
  ): Promise<LoadedBlendAsset> {
    this.disposeCurrentAsset();
    this.assetTracker = new ResourceTracker();

    const w = Math.max(1, this.container.clientWidth || this.canvas.clientWidth || 800);
    const h = Math.max(1, this.container.clientHeight || this.canvas.clientHeight || 600);
    const perf = this.performance.getSettings();
    const shadowsActive = this.features.isEnabled('shadows') && perf.shadowQuality !== 'off';

    const built = await buildThreeSceneFromParsed(parsed, this.assetTracker, {
      sceneIndex,
      aspect: w / h,
      autoInstance: perf.autoInstance,
      autoInstanceThreshold: perf.autoInstanceThreshold,
      proceduralShaderTarget: this.proceduralShaderTarget,
      maxAnisotropy: Math.min(8, this.renderer.capabilities.getMaxAnisotropy() || 4),
      maxTextureSize: perf.maxTextureSize,
      castShadows: shadowsActive,
      lazyLoad: perf.lazyLoad,
      frustumStreaming: perf.frustumStreaming,
      lodBias: perf.lodBias,
      maxTriangles: perf.maxTriangles,
      uploadBudgetMs: perf.uploadBudgetMs,
      onMeshHydrated: (mesh) => {
        this.originalMaterials.set(mesh, mesh.material);
        if (this.shadingMode !== 'pbr') {
          if (this.shadingMode === 'clay') mesh.material = this.clayMaterial;
          else if (this.shadingMode === 'normals') mesh.material = this.normalMaterial;
          else if (this.shadingMode === 'wireframe') this.setWireframeFlag(mesh.material, true);
        }
      },
      onRequestRender: () => this.requestRender(),
      extensions: this.extensions,
    });

    this.builtScene = built;
    this.modelRoot.add(built.root);

    // Record original light intensities & materials for non-destructive toggles
    for (const light of built.lights) {
      this.originalLightIntensities.set(light, light.intensity);
    }
    built.root.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        this.originalMaterials.set(obj, obj.material);
      }
    });

    // Apply Blender ColorManagedViewSettings (AgX / Filmic / Neutral / Standard + EV)
    applyColorManagement(this.renderer, built.sceneDescriptor.colorManagement);

    // Apply lighting & World environment (with studio fallback if 0 lights)
    this.applyEnvironmentAndLighting();

    // Sync shadows & auto-fit directional shadow frustum to loaded geometry
    this.performance.setInstancedBatches(built.instancedBatches);
    this.performance.applyShadowQuality();
    this.fitStudioShadowFrustum();

    // Hydrate native AnimationController, ConstraintSolver, PhysicsController & PostProcessing
    this.animationController = new AnimationController(built.root, built.animations);
    this.animationController.enabled = this.features.isEnabled('animations');
    if (built.animations.length > 0 && this.features.isEnabled('animations')) {
      this.animationController.playAll({ loop: THREE.LoopRepeat });
    }

    this.constraintSolver = new ConstraintSolver(
      built.root,
      built.sceneDescriptor.constraints,
      built.curvePaths,
    );
    this.constraintSolver.update();

    this.physicsController = new PhysicsController(
      built.root,
      built.sceneDescriptor.rigidBodyWorld,
      built.sceneDescriptor.rigidBodies,
      built.sceneDescriptor.pointCaches,
      built.sceneDescriptor.timeline.effectiveFps,
    );
    this.physicsController.enabled = this.features.isEnabled('physics');

    // Hydrate live Geometry Nodes VM runtime controller (Repeat Zones, Simulation Zones, SceneTime!)
    const gnPrograms = built.sceneDescriptor.geoNodesPrograms ?? [];
    if (gnPrograms.length > 0) {
      const materialsById = new Map(parsed.materials.map((m) => [m.id, m]));
      const imagesById = new Map(parsed.images.map((i) => [i.id, i]));
      this.geoNodesController = await GeoNodesController.create({
        root: built.root,
        objectsByName: built.objectsByName,
        programs: gnPrograms,
        timeline: built.sceneDescriptor.timeline,
        materialBuilder: built.materialBuilder,
        materialsById,
        imagesById,
        castShadows: shadowsActive,
        onMeshesUpdated: (meshes) => {
          for (const m of meshes) {
            this.originalMaterials.set(m, m.material);
            if (this.shadingMode !== 'pbr') {
              if (this.shadingMode === 'clay') m.material = this.clayMaterial;
              else if (this.shadingMode === 'normals') m.material = this.normalMaterial;
              else if (this.shadingMode === 'wireframe') this.setWireframeFlag(m.material, true);
            }
          }
        },
      });
      this.geoNodesController.animationsEnabled = this.features.isEnabled('animations');
      this.geoNodesController.physicsEnabled = this.features.isEnabled('physics');
    }

    // Hydrate live Mantaflow / Elbeem Liquid Physics Controller (3D FLIP / APIC + Surface Nets!)
    const fluidSims = (built.sceneDescriptor.fluidSimulations ?? []).filter((s) => s.domainType === 'LIQUID');
    if (fluidSims.length > 0) {
      const materialsById = new Map(parsed.materials.map((m) => [m.id, m]));
      const imagesById = new Map(parsed.images.map((i) => [i.id, i]));
      this.fluidController = await FluidController.create({
        root: built.root,
        objectsByName: built.objectsByName,
        simulations: fluidSims,
        timeline: built.sceneDescriptor.timeline,
        materialBuilder: built.materialBuilder,
        materialsById,
        imagesById,
        castShadows: shadowsActive,
        onMeshesUpdated: (meshes) => {
          for (const m of meshes) {
            this.originalMaterials.set(m, m.material);
            if (this.shadingMode !== 'pbr') {
              if (this.shadingMode === 'clay') m.material = this.clayMaterial;
              else if (this.shadingMode === 'normals') m.material = this.normalMaterial;
              else if (this.shadingMode === 'wireframe') this.setWireframeFlag(m.material, true);
            }
          }
        },
      });
      this.fluidController.physicsEnabled = this.features.isEnabled('physics');
      this.fluidController.animationsEnabled = this.features.isEnabled('animations');
    }

    // Hydrate live Phillips-spectrum OceanModifierData surfaces
    const oceanSurfaces = built.sceneDescriptor.oceanSurfaces ?? [];
    if (oceanSurfaces.length > 0) {
      this.oceanController = new OceanController(built.root, oceanSurfaces);
      this.oceanController.enabled = this.features.isEnabled('physics');
    }

    // Hydrate WebGL2 3D Volumetric Raymarching domains (`VO` OpenVDB & Mantaflow GAS)
    const sceneVolumes = built.sceneDescriptor.volumes ?? [];
    if (sceneVolumes.length > 0) {
      this.volumeController = new VolumeRaymarchController(built.root, sceneVolumes, this.assetTracker);
    }

    // Hydrate live GPU-instanced ballistic/gravity ParticleSystem emitters
    const sceneEmitters = built.sceneDescriptor.particleEmitters ?? [];
    if (sceneEmitters.length > 0) {
      const meshesById = new Map(parsed.meshes.map((m) => [m.id, m]));
      const materialsById = new Map(parsed.materials.map((m) => [m.id, m]));
      const imagesById = new Map(parsed.images.map((i) => [i.id, i]));
      this.particleController = await ParticleController.create({
        root: built.root,
        emitters: sceneEmitters,
        meshesById,
        materialsById,
        imagesById,
        geomOpt: built.geometryOptimizer,
        matBuilder: built.materialBuilder,
        tracker: this.assetTracker,
        fps: built.sceneDescriptor.timeline.effectiveFps,
      });
      this.particleController.enabled = this.features.isEnabled('physics');
    }

    // Attach any registered AnimationRigAdapter extension runtimes
    for (const adapter of this.extensions.getAnimationRigAdapters()) {
      const ctx = {
        parsed,
        animations: parsed.animations,
        armatures: parsed.armatures,
        root: built.root,
        objectsByName: built.objectsByName,
        warnings: parsed.warnings,
      };
      if (adapter.supports(ctx) && adapter.attach) {
        const rt = adapter.attach(ctx);
        if (rt) this.rigRuntimes.push(rt);
      }
    }

    // Re-bind ScrollSync if active
    if (this.features.isEnabled('scrollSync') || Object.keys(this.scrollSyncOptions).length > 0) {
      this.setScrollSync(this.scrollSyncOptions);
    }

    // Build Compositor / Camera DoF post-processing pipeline
    const activeDof = built.activeBlendCamera
      ? built.cameraDofByName.get(built.activeBlendCamera.name) ?? null
      : null;
    this.postProcessing = new PostProcessingManager(
      this.renderer,
      this.scene,
      this.activeCamera,
      built.sceneDescriptor.compositor,
      activeDof,
    );
    this.postProcessing.setSize(w, h, this.performance.getPixelRatio());
    this.postProcessing.enabled = this.features.isEnabled('postProcessing');

    // Auto-frame bounding box with orbit camera (matching Blender's active camera composition when available!)
    if (this.autoFrame) {
      this.setCamera('orbit');
      let fullBounds = new THREE.Box3().setFromObject(built.root);
      built.streamingManager?.expandBounds(fullBounds);
      // On liquid scenes (which often include giant studio floor planes or underground dummy cubes),
      // anchor the camera pivot cleanly on the active liquid domain(s)!
      if (this.fluidController && this.fluidController.domainCount > 0) {
        const fluidBounds = new THREE.Box3();
        for (const lm of this.fluidController.getLiquidMeshes()) {
          lm.updateMatrixWorld(true);
          fluidBounds.expandByObject(lm);
        }
        if (!fluidBounds.isEmpty()) fullBounds = fluidBounds;
      }
      if (built.activeBlendCamera) {
        this.orbitController.alignToCamera(built.activeBlendCamera, fullBounds);
      } else {
        this.geoNodesController?.expandFramingBounds(fullBounds);
        this.orbitController.frameObject(built.root, fullBounds);
      }
    }

    // Kick initial frustum-visible streaming batch right away so hero objects appear immediately
    if (built.streamingManager) {
      built.streamingManager.update(this.activeCamera, perf);
      this.performance.setStreamingStats(built.streamingManager.getStats());
    } else {
      this.performance.setStreamingStats(null);
    }

    // Re-apply shading mode if non-PBR
    if (this.shadingMode !== 'pbr') {
      this.setShading(this.shadingMode);
    }

    const loadMs = +(performance.now() - tStart).toFixed(1);
    this.requestRender();

    const asset: LoadedBlendAsset = {
      parsed,
      root: built.root,
      sceneIndex: built.sceneIndex,
      cameras: built.cameras,
      lights: built.lights,
      animations: built.animations,
      loadMs,
      instancedBatches: built.instancedBatches,
      usedWorker: this.lastUsedWorker,
    };
    this.lastLoadedAsset = asset;
    return asset;
  }

  private disposeCurrentAsset(): void {
    this.lastLoadedAsset = null;
    for (const rt of this.rigRuntimes) {
      try {
        rt.dispose();
      } catch {
        // Ignore extension teardown errors
      }
    }
    this.rigRuntimes = [];
    this.animationController?.dispose();
    this.animationController = null;
    this.geoNodesController?.dispose();
    this.geoNodesController = null;
    this.fluidController?.dispose();
    this.fluidController = null;
    this.oceanController = null;
    this.particleController = null;
    this.volumeController = null;
    this.constraintSolver = null;
    this.physicsController = null;
    this.postProcessing?.dispose();
    this.postProcessing = null;

    this.builtScene?.streamingManager?.dispose();
    this.performance.setStreamingStats(null);
    while (this.modelRoot.children.length > 0) {
      this.modelRoot.remove(this.modelRoot.children[0]);
    }
    this.assetTracker.disposeAll();
    this.builtScene = null;
  }

  private bindFeatureHandlers(): void {
    this.features.onFeature('lighting', () => {
      this.applyEnvironmentAndLighting();
    });

    this.features.onFeature('shadows', (enabled) => {
      this.performance.setShadowsFeatureEnabled(enabled);
      this.geoNodesController?.setShadowsEnabled(enabled);
      this.fluidController?.setShadowsEnabled(enabled);
      this.modelRoot.traverse((obj) => {
        if (obj instanceof THREE.Mesh) {
          obj.castShadow = enabled;
          obj.receiveShadow = enabled;
        }
      });
    });

    this.features.onFeature('postProcessing', (enabled) => {
      if (this.postProcessing) {
        this.postProcessing.enabled = enabled;
      }
    });

    this.features.onFeature('animations', (enabled) => {
      if (this.animationController) {
        this.animationController.enabled = enabled;
      }
      if (this.geoNodesController) {
        this.geoNodesController.animationsEnabled = enabled;
      }
    });

    this.features.onFeature('scrollSync', (enabled) => {
      if (enabled) {
        if (!this.scrollSyncController) {
          this.setScrollSync(this.scrollSyncOptions);
        } else {
          this.scrollSyncController.enabled = true;
          this.scrollSyncController.attach(this.scrollSyncOptions.target ?? undefined);
        }
      } else if (this.scrollSyncController) {
        this.scrollSyncController.enabled = false;
        this.scrollSyncController.detach();
      }
    });

    this.features.onFeature('physics', (enabled) => {
      if (this.physicsController) {
        this.physicsController.enabled = enabled;
      }
      if (this.geoNodesController) {
        this.geoNodesController.physicsEnabled = enabled;
      }
      if (this.fluidController) {
        this.fluidController.physicsEnabled = enabled;
      }
      if (this.oceanController) {
        this.oceanController.enabled = enabled;
      }
      if (this.particleController) {
        this.particleController.enabled = enabled;
      }
    });

    this.features.onFeature('orbitControls', (enabled) => {
      this.orbitController.setEnabled(enabled && this.activeCamera === this.orbitCamera);
    });

    this.features.onFeature('autoResize', (enabled) => {
      if (enabled) this.resizeController.attach();
      else this.resizeController.detach();
    });

    this.features.onFeature('debugHUD', (enabled) => {
      this.hud.setVisible(enabled);
    });
  }

  private applyEnvironmentAndLighting(): void {
    const lightingOn = this.features.isEnabled('lighting');
    const sceneLights = this.builtScene?.lights ?? [];
    const hasSceneLights = sceneLights.length > 0;

    // 1. Toggle Blender scene lights
    for (const light of sceneLights) {
      light.visible = lightingOn;
      const orig = this.originalLightIntensities.get(light);
      if (orig !== undefined) light.intensity = lightingOn ? orig : 0;
    }

    // 2. Studio fallback rig: only add Studio 3-point lights when the .blend has NO lights of its own!
    //    (Stacking Studio lights on top of Blender scene lights overexposes interiors like Cube Diorama.)
    this.studioRig.group.visible = lightingOn && !hasSceneLights;

    // 3. Environment & Background
    this.worldTracker.disposeAll();
    this.worldTracker = new ResourceTracker();

    if (!lightingOn) {
      this.scene.environment = null;
      this.scene.background = this.studioBg.clone();
      return;
    }

    const parsed = this.parsedScene;
    const worldId = this.builtScene?.sceneDescriptor.worldId ?? null;
    const worldData =
      this.worldMode === 'blender' && parsed && worldId !== null
        ? parsed.worlds.find((w) => w.id === worldId) ?? null
        : null;

    if (worldData && parsed && this.builtScene) {
      const imagesById = new Map(parsed.images.map((i) => [i.id, i]));
      const hasExplicitSunLight = sceneLights.some((l) => l instanceof THREE.DirectionalLight);
      applyBlenderWorld(this.scene, this.renderer, worldData, imagesById, this.worldTracker, {
        colorManagement: this.builtScene.sceneDescriptor.colorManagement,
        extensions: this.extensions,
        warnings: parsed.warnings,
        hasExplicitSunLight,
      });
      if (worldData.environment.kind === 'sky') {
        this.scene.backgroundIntensity = Math.max(0.28, Math.min(1.2, worldData.environment.strength * 2.2));
      } else {
        this.scene.backgroundIntensity = 1.0;
      }
      if (!this.scene.environment && this.studioRig.envTexture) {
        this.scene.environment = this.studioRig.envTexture;
        this.scene.environmentIntensity = 0.35;
      }
    } else {
      this.scene.background = this.studioBg.clone();
      this.scene.environment = this.studioRig.envTexture;
      this.scene.environmentIntensity = hasSceneLights ? 0.22 : DEFAULT_ENVIRONMENT_INTENSITY;
    }
  }

  private fitStudioShadowFrustum(): void {
    const box = new THREE.Box3().setFromObject(this.modelRoot);
    this.builtScene?.streamingManager?.expandBounds(box);
    if (box.isEmpty()) return;
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const r = Math.max(2, size.length() * 0.65);

    this.studioRig.keyLight.position.set(center.x + r * 1.1, center.y + r * 1.6, center.z + r * 1.1);
    this.studioRig.keyLight.target.position.copy(center);
    this.studioRig.keyLight.target.updateMatrixWorld();

    const cam = this.studioRig.keyLight.shadow.camera;
    cam.left = -r;
    cam.right = r;
    cam.top = r;
    cam.bottom = -r;
    cam.near = 0.1;
    cam.far = r * 6;
    cam.updateProjectionMatrix();
  }

  private updateCameraAspect(width: number, height: number): void {
    const aspect = Math.max(0.1, width / Math.max(1, height));
    if (this.activeCamera instanceof THREE.PerspectiveCamera) {
      this.activeCamera.aspect = aspect;
      this.activeCamera.updateProjectionMatrix();
    } else if (this.activeCamera instanceof THREE.OrthographicCamera) {
      const halfW = (this.activeCamera.right - this.activeCamera.left) * 0.5;
      const halfH = halfW / aspect;
      this.activeCamera.top = halfH;
      this.activeCamera.bottom = -halfH;
      this.activeCamera.updateProjectionMatrix();
    }
  }

  private setWireframeFlag(mat: THREE.Material | THREE.Material[], wireframe: boolean): void {
    const list = Array.isArray(mat) ? mat : [mat];
    for (const m of list) {
      if ('wireframe' in m) {
        (m as THREE.MeshStandardMaterial).wireframe = wireframe;
      }
    }
  }

  private stepAndRender(delta: number, elapsed: number, frameIntervalMs: number): void {
    if (this.disposed) return;

    const tRender0 = performance.now();

    if (this.features.isEnabled('orbitControls') && this.activeCamera === this.orbitCamera) {
      this.orbitController.update();
    }

    if (this.features.isEnabled('animations') && this.animationController) {
      this.animationController.update(delta);
    }

    if (this.features.isEnabled('physics') && this.physicsController) {
      const animTime = this.animationController?.currentTime;
      this.physicsController.update(delta, animTime);
    }

    if (this.geoNodesController) {
      this.geoNodesController.update(delta);
    }

    if (this.fluidController) {
      this.fluidController.update(delta);
    }

    if (this.oceanController) {
      this.oceanController.update(delta);
    }

    if (this.particleController) {
      this.particleController.update(delta);
    }

    if (this.volumeController) {
      this.volumeController.update(delta, this.activeCamera);
    }

    if (this.rigRuntimes.length > 0 && this.features.isEnabled('animations')) {
      for (const rt of this.rigRuntimes) {
        rt.update(delta, elapsed);
      }
    }

    if (this.constraintSolver) {
      this.constraintSolver.update();
    }

    // Update live SceneTime procedural shader uniforms (`uBlendTime` / `uBlendFrame`)
    if (this.builtScene) {
      const fps = this.builtScene.sceneDescriptor.timeline.effectiveFps || 24;
      const animSec =
        this.animationController && this.animationController.clips.length > 0
          ? this.animationController.currentTime
          : elapsed;
      const frameVal = 1 + animSec * fps;
      for (const mat of this.builtScene.materialBuilder.getBuiltMaterials().values()) {
        const u = mat.userData?.plugblendUniforms as
          | { uBlendTime: { value: number }; uBlendFrame: { value: number } }
          | undefined;
        if (u) {
          u.uBlendTime.value = animSec;
          u.uBlendFrame.value = frameVal;
        }
      }

      // Run view-dependent frustum streaming & LOD updates before draw!
      if (this.builtScene.streamingManager) {
        const perf = this.performance.getSettings();
        const hydratedNew = this.builtScene.streamingManager.update(this.activeCamera, perf);
        this.performance.setStreamingStats(this.builtScene.streamingManager.getStats());
        if (hydratedNew) {
          this.requestRender();
        }
      }
    }

    if (this.postProcessing && this.postProcessing.enabled && this.features.isEnabled('postProcessing')) {
      this.postProcessing.updateFocus(this.modelRoot);
      this.postProcessing.render();
    } else {
      this.renderer.render(this.scene, this.activeCamera);
    }

    const renderTimeMs = performance.now() - tRender0;
    this.performance.recordFrame(frameIntervalMs, renderTimeMs);
    const metrics = this.performance.getMetrics(
      this.renderLoop.isPaused(),
      this.renderLoop.getPauseReason(),
    );

    if (this.features.isEnabled('debugHUD')) {
      this.hud.update(metrics, this.performance.getSettings());
    }

    const frameCtx: FrameTickContext = {
      delta,
      elapsed,
      frameIntervalMs,
      scene: this.scene,
      camera: this.activeCamera,
      renderer: this.renderer,
      metrics,
    };

    for (const cb of this.frameListeners) {
      try {
        cb(frameCtx);
      } catch (err) {
        console.error('[PlugBlend] onFrame callback error:', err);
      }
    }

    this.events.emit('frame', frameCtx);
  }
}
