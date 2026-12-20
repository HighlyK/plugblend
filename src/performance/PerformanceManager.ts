/**
 * @module performance/PerformanceManager
 * Production performance controller managing presets (`auto`, `low`, `medium`, `high`, `ultra`),
 * granular renderer settings (`maxPixelRatio`, `shadowQuality`, `targetFPS`, `antialias`,
 * `powerPreference`, `useWorker`, `pauseWhenOffscreen`, `autoScaleDPR`), and real-time
 * adaptive DPR scaling based on rolling frame-time budgets.
 */
import * as THREE from 'three';
import type {
  PerformanceConfig,
  PerformanceMetrics,
  PerformancePreset,
  PerformanceSettings,
  ShadowQuality,
} from '../core/types.js';
import { profileDevice, type DeviceProfile } from './DeviceProfiler.js';

export const SHADOW_MAP_SIZES: Record<ShadowQuality, number> = {
  off: 0,
  low: 512,
  medium: 1024,
  high: 2048,
};

export const PERFORMANCE_PRESETS: Record<
  Exclude<PerformancePreset, 'auto'>,
  Omit<PerformanceSettings, 'preset'>
> = {
  low: {
    maxPixelRatio: 1,
    antialias: false,
    shadowQuality: 'off',
    targetFPS: 30,
    powerPreference: 'low-power',
    useWorker: true,
    pauseWhenOffscreen: true,
    autoScaleDPR: true,
    renderMode: 'continuous',
    autoInstance: true,
    autoInstanceThreshold: 2,
    lazyLoad: true,
    frustumStreaming: true,
    lodBias: 0.55,
    maxTextureSize: 512,
    maxTriangles: 500_000,
    uploadBudgetMs: 4,
  },
  medium: {
    maxPixelRatio: 1.5,
    antialias: true,
    shadowQuality: 'low',
    targetFPS: 60,
    powerPreference: 'default',
    useWorker: true,
    pauseWhenOffscreen: true,
    autoScaleDPR: true,
    renderMode: 'continuous',
    autoInstance: true,
    autoInstanceThreshold: 2,
    lazyLoad: true,
    frustumStreaming: true,
    lodBias: 0.85,
    maxTextureSize: 1024,
    maxTriangles: 1_400_000,
    uploadBudgetMs: 6,
  },
  high: {
    maxPixelRatio: 2,
    antialias: true,
    shadowQuality: 'medium',
    targetFPS: 60,
    powerPreference: 'high-performance',
    useWorker: true,
    pauseWhenOffscreen: true,
    autoScaleDPR: true,
    renderMode: 'continuous',
    autoInstance: true,
    autoInstanceThreshold: 2,
    lazyLoad: true,
    frustumStreaming: true,
    lodBias: 1.0,
    maxTextureSize: 2048,
    maxTriangles: 2_500_000,
    uploadBudgetMs: 8,
  },
  ultra: {
    maxPixelRatio: 3,
    antialias: true,
    shadowQuality: 'high',
    targetFPS: 60,
    powerPreference: 'high-performance',
    useWorker: true,
    pauseWhenOffscreen: true,
    autoScaleDPR: false,
    renderMode: 'continuous',
    autoInstance: true,
    autoInstanceThreshold: 2,
    lazyLoad: true,
    frustumStreaming: true,
    lodBias: 1.0,
    maxTextureSize: 4096,
    maxTriangles: 6_000_000,
    uploadBudgetMs: 12,
  },
};

export function resolvePerformanceSettings(
  input?: PerformanceConfig | PerformancePreset,
  deviceProfile?: DeviceProfile,
): PerformanceSettings {
  const cfg: PerformanceConfig =
    typeof input === 'string' ? { preset: input } : { ...(input ?? {}) };
  const requestedPreset: PerformancePreset = cfg.preset ?? 'auto';
  const effectiveTier: Exclude<PerformancePreset, 'auto'> =
    requestedPreset === 'auto'
      ? (deviceProfile?.recommendedPreset ?? 'high')
      : requestedPreset;

  const base = PERFORMANCE_PRESETS[effectiveTier];
  return {
    preset: requestedPreset,
    maxPixelRatio: cfg.maxPixelRatio ?? base.maxPixelRatio,
    antialias: cfg.antialias ?? base.antialias,
    shadowQuality: cfg.shadowQuality ?? base.shadowQuality,
    targetFPS: Math.max(10, Math.min(240, cfg.targetFPS ?? base.targetFPS)),
    powerPreference: cfg.powerPreference ?? base.powerPreference,
    useWorker: cfg.useWorker ?? base.useWorker,
    pauseWhenOffscreen: cfg.pauseWhenOffscreen ?? base.pauseWhenOffscreen,
    autoScaleDPR: cfg.autoScaleDPR ?? base.autoScaleDPR,
    renderMode: cfg.renderMode ?? base.renderMode,
    autoInstance: cfg.autoInstance ?? base.autoInstance,
    autoInstanceThreshold: cfg.autoInstanceThreshold ?? base.autoInstanceThreshold,
    lazyLoad: cfg.lazyLoad ?? base.lazyLoad,
    frustumStreaming: cfg.frustumStreaming ?? base.frustumStreaming,
    lodBias: Math.max(0.15, Math.min(1.0, cfg.lodBias ?? base.lodBias)),
    maxTextureSize: Math.max(128, Math.min(8192, cfg.maxTextureSize ?? base.maxTextureSize)),
    maxTriangles: Math.max(50_000, cfg.maxTriangles ?? base.maxTriangles),
    uploadBudgetMs: Math.max(2, Math.min(32, cfg.uploadBudgetMs ?? base.uploadBudgetMs)),
  };
}

/**
 * Controls live WebGL quality settings, shadow map resolutions, adaptive DPR scaling,
 * and real-time GPU/FPS telemetry.
 */
export class PerformanceManager {
  private _deviceProfile: DeviceProfile;
  private settings: PerformanceSettings;
  private renderer: THREE.WebGLRenderer | null = null;
  private scene: THREE.Scene | null = null;
  private shadowsFeatureEnabled = true;

  // Adaptive DPR state
  private currentPixelRatio: number;
  private readonly minPixelRatio = 0.65;
  private emaFrameTimeMs = 16.67;
  private emaRenderTimeMs = 4.0;
  private overBudgetFrames = 0;
  private underBudgetFrames = 0;
  private lastDprAdjustTime = 0;

  // Rolling FPS window
  private fpsFrameCount = 0;
  private fpsWindowStart = 0;
  private currentFps = 0;
  private instancedBatches = 0;
  private hydratedMeshes = 0;
  private totalStreamMeshes = 0;
  private culledStreamMeshes = 0;
  private onDprChange?: (dpr: number) => void;
  private onSettingsChange?: (settings: PerformanceSettings) => void;

  constructor(
    initial?: PerformanceConfig | PerformancePreset,
    gl?: WebGLRenderingContext | WebGL2RenderingContext | null,
  ) {
    this._deviceProfile = profileDevice(gl);
    this.settings = resolvePerformanceSettings(initial, this._deviceProfile);
    this.currentPixelRatio = this.getMaxAllowedDpr();
    this.fpsWindowStart = this.now();
  }

  get deviceProfile(): DeviceProfile {
    return this._deviceProfile;
  }

  /** Binds the Three.js renderer and scene so settings apply immediately at runtime. */
  attach(
    renderer: THREE.WebGLRenderer,
    scene: THREE.Scene,
    callbacks?: {
      onDprChange?: (dpr: number) => void;
      onSettingsChange?: (settings: PerformanceSettings) => void;
    },
  ): void {
    this.renderer = renderer;
    this.scene = scene;
    this.onDprChange = callbacks?.onDprChange;
    this.onSettingsChange = callbacks?.onSettingsChange;
    this.applyAllToRenderer();
  }

  setInstancedBatches(count: number): void {
    this.instancedBatches = count;
  }

  setStreamingStats(stats: {
    hydratedMeshes: number;
    totalStreamMeshes: number;
    culledStreamMeshes: number;
  } | null): void {
    if (!stats) {
      this.hydratedMeshes = 0;
      this.totalStreamMeshes = 0;
      this.culledStreamMeshes = 0;
      return;
    }
    this.hydratedMeshes = stats.hydratedMeshes;
    this.totalStreamMeshes = stats.totalStreamMeshes;
    this.culledStreamMeshes = stats.culledStreamMeshes;
  }

  /** Re-profiles device hardware using a live WebGL context (refines `'auto'` preset). */
  refreshDeviceProfile(gl: WebGLRenderingContext | WebGL2RenderingContext | null): DeviceProfile {
    this._deviceProfile = profileDevice(gl);
    if (this.settings.preset === 'auto') {
      this.settings = resolvePerformanceSettings({ preset: 'auto' }, this._deviceProfile);
      this.currentPixelRatio = this.getMaxAllowedDpr();
      this.applyAllToRenderer();
    }
    return this._deviceProfile;
  }

  setShadowsFeatureEnabled(enabled: boolean): void {
    this.shadowsFeatureEnabled = enabled;
    this.applyShadowQuality();
  }

  getSettings(): PerformanceSettings {
    return { ...this.settings };
  }

  getPixelRatio(): number {
    return this.currentPixelRatio;
  }

  getMaxAllowedDpr(): number {
    const nativeDpr =
      typeof window !== 'undefined' && window.devicePixelRatio ? window.devicePixelRatio : 1;
    return Math.max(this.minPixelRatio, Math.min(nativeDpr, this.settings.maxPixelRatio));
  }

  /**
   * Updates performance preset or individual settings at runtime and applies them immediately.
   */
  setPerformance(update: PerformanceConfig | PerformancePreset): PerformanceSettings {
    const merged: PerformanceConfig =
      typeof update === 'string'
        ? { preset: update }
        : update.preset && update.preset !== this.settings.preset
          ? { ...update }
          : { ...this.settings, ...update };

    this.settings = resolvePerformanceSettings(merged, this.deviceProfile);
    this.currentPixelRatio = this.getMaxAllowedDpr();
    this.overBudgetFrames = 0;
    this.underBudgetFrames = 0;
    this.applyAllToRenderer();
    this.onSettingsChange?.(this.getSettings());
    return this.getSettings();
  }

  /** Applies shadow map enablement & map resolution across all shadow-casting lights in the scene. */
  applyShadowQuality(): void {
    if (!this.renderer) return;
    const effective = this.shadowsFeatureEnabled ? this.settings.shadowQuality : 'off';
    const enabled = effective !== 'off';
    const mapSize = SHADOW_MAP_SIZES[effective];

    this.renderer.shadowMap.enabled = enabled;
    this.renderer.shadowMap.type =
      effective === 'low' ? THREE.BasicShadowMap : THREE.PCFSoftShadowMap;
    this.renderer.shadowMap.needsUpdate = true;

    if (this.scene) {
      this.scene.traverse((obj) => {
        if (
          obj instanceof THREE.DirectionalLight ||
          obj instanceof THREE.SpotLight ||
          obj instanceof THREE.PointLight
        ) {
          obj.castShadow = enabled;
          if (enabled && mapSize > 0 && obj.shadow.mapSize.x !== mapSize) {
            obj.shadow.mapSize.set(mapSize, mapSize);
            if (obj.shadow.map) {
              obj.shadow.map.dispose();
              obj.shadow.map = null;
            }
          }
        } else if (obj instanceof THREE.Mesh) {
          const mat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
          const isTransparent = Boolean(mat && mat.transparent);
          const isHeavyScatter = obj.userData?.blenderType === 'GEONODES_INSTANCED_MESH';
          const idxCount = obj.geometry?.index ? obj.geometry.index.count : obj.geometry?.attributes?.position?.count ?? 0;
          const instCount = obj instanceof THREE.InstancedMesh ? obj.count : 1;
          const effectiveTris = (idxCount / 3) * instCount;
          const isUltraDense = effectiveTris > 85_000;
          obj.castShadow = enabled && !isTransparent && !isHeavyScatter && !isUltraDense;
          obj.receiveShadow = enabled && !isTransparent;
        }
      });
    }
  }

  private applyAllToRenderer(): void {
    if (!this.renderer) return;
    this.currentPixelRatio = Math.min(this.currentPixelRatio, this.getMaxAllowedDpr());
    this.renderer.setPixelRatio(this.currentPixelRatio);
    this.applyShadowQuality();
    this.onDprChange?.(this.currentPixelRatio);
  }

  /**
   * Feeds a completed frame timing sample into the telemetry tracker and
   * drives adaptive DPR scaling (`autoScaleDPR`) when enabled.
   */
  recordFrame(frameIntervalMs: number, renderDurationMs: number): void {
    const safeFrame = Math.max(1, Math.min(250, frameIntervalMs));
    const safeRender = Math.max(0, Math.min(250, renderDurationMs));
    const alpha = 0.12;
    this.emaFrameTimeMs = this.emaFrameTimeMs * (1 - alpha) + safeFrame * alpha;
    this.emaRenderTimeMs = this.emaRenderTimeMs * (1 - alpha) + safeRender * alpha;

    this.fpsFrameCount++;
    const now = this.now();
    const elapsed = now - this.fpsWindowStart;
    if (elapsed >= 500) {
      this.currentFps = Math.round((this.fpsFrameCount * 1000) / elapsed);
      this.fpsFrameCount = 0;
      this.fpsWindowStart = now;
    }

    if (!this.settings.autoScaleDPR || !this.renderer) return;

    const budgetMs = 1000 / Math.max(15, this.settings.targetFPS);
    const maxDpr = this.getMaxAllowedDpr();

    if (this.emaFrameTimeMs > budgetMs * 1.28) {
      this.overBudgetFrames++;
      this.underBudgetFrames = 0;
      if (
        this.overBudgetFrames >= 20 &&
        this.currentPixelRatio > this.minPixelRatio + 0.01 &&
        now - this.lastDprAdjustTime > 1500
      ) {
        this.currentPixelRatio = Math.max(
          this.minPixelRatio,
          +(this.currentPixelRatio - 0.15).toFixed(2),
        );
        this.renderer.setPixelRatio(this.currentPixelRatio);
        this.onDprChange?.(this.currentPixelRatio);
        this.overBudgetFrames = 0;
        this.lastDprAdjustTime = now;
      }
    } else if (this.emaFrameTimeMs < budgetMs * 0.72) {
      this.underBudgetFrames++;
      this.overBudgetFrames = 0;
      if (
        this.underBudgetFrames >= 60 &&
        this.currentPixelRatio < maxDpr - 0.01 &&
        now - this.lastDprAdjustTime > 2500
      ) {
        this.currentPixelRatio = Math.min(
          maxDpr,
          +(this.currentPixelRatio + 0.1).toFixed(2),
        );
        this.renderer.setPixelRatio(this.currentPixelRatio);
        this.onDprChange?.(this.currentPixelRatio);
        this.underBudgetFrames = 0;
        this.lastDprAdjustTime = now;
      }
    } else {
      this.overBudgetFrames = Math.max(0, this.overBudgetFrames - 1);
      this.underBudgetFrames = Math.max(0, this.underBudgetFrames - 1);
    }
  }

  /** Collects a live snapshot of FPS, frame time, DPR, draw calls, triangles, and JS memory. */
  getMetrics(
    paused: boolean,
    pauseReason: PerformanceMetrics['pauseReason'],
  ): PerformanceMetrics {
    const info = this.renderer?.info;
    let memoryMB: number | null = null;
    if (typeof performance !== 'undefined' && 'memory' in performance) {
      const mem = (performance as { memory?: { usedJSHeapSize?: number } }).memory;
      if (mem && typeof mem.usedJSHeapSize === 'number') {
        memoryMB = +(mem.usedJSHeapSize / (1024 * 1024)).toFixed(1);
      }
    }

    return {
      fps: paused ? 0 : this.currentFps,
      frameTimeMs: +this.emaFrameTimeMs.toFixed(2),
      renderTimeMs: +this.emaRenderTimeMs.toFixed(2),
      pixelRatio: +this.currentPixelRatio.toFixed(2),
      targetPixelRatio: +this.getMaxAllowedDpr().toFixed(2),
      drawCalls: info?.render.calls ?? 0,
      triangles: info?.render.triangles ?? 0,
      geometries: info?.memory.geometries ?? 0,
      textures: info?.memory.textures ?? 0,
      instancedBatches: this.instancedBatches,
      paused,
      pauseReason,
      memoryMB,
      hydratedMeshes: this.hydratedMeshes,
      totalStreamMeshes: this.totalStreamMeshes,
      culledStreamMeshes: this.culledStreamMeshes,
    };
  }

  private now(): number {
    return typeof performance !== 'undefined' && typeof performance.now === 'function'
      ? performance.now()
      : Date.now();
  }
}
