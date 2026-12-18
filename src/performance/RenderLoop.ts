/**
 * @module performance/RenderLoop
 * Smart, battery-friendly WebGL render loop featuring:
 * - Automatic offscreen pausing via `IntersectionObserver` (`pauseWhenOffscreen`)
 * - Automatic background-tab pausing via `document.visibilitychange`
 * - Frame-rate capping (`targetFPS`)
 * - On-demand rendering mode (`renderMode: 'on-demand'`) for static scenes
 */
import type { PerformanceMetrics, RenderMode } from '../core/types.js';

export interface RenderLoopCallbacks {
  onFrame: (deltaSeconds: number, elapsedSeconds: number, frameIntervalMs: number) => void;
  onVisibilityChange?: (visible: boolean, reason: 'offscreen' | 'hidden' | 'active') => void;
}

export class RenderLoop {
  private readonly element: Element | null;
  private readonly callbacks: RenderLoopCallbacks;

  private targetFPS = 60;
  private pauseWhenOffscreen = true;
  private renderMode: RenderMode = 'continuous';

  private running = false;
  private manualPause = false;
  private isIntersecting = true;
  private isTabVisible = true;
  private dirty = true;

  private rafId = 0;
  private lastTickTime = 0;
  private lastRenderTime = 0;
  private elapsedSeconds = 0;

  private intersectionObserver: IntersectionObserver | null = null;
  private visibilityListenerBound: (() => void) | null = null;
  private disposed = false;

  constructor(element: Element | null, callbacks: RenderLoopCallbacks) {
    this.element = element;
    this.callbacks = callbacks;
    this.setupObservers();
  }

  configure(opts: {
    targetFPS?: number;
    pauseWhenOffscreen?: boolean;
    renderMode?: RenderMode;
  }): void {
    if (opts.targetFPS !== undefined) {
      this.targetFPS = Math.max(10, Math.min(240, opts.targetFPS));
    }
    if (opts.pauseWhenOffscreen !== undefined) {
      this.pauseWhenOffscreen = opts.pauseWhenOffscreen;
      this.syncPauseState();
    }
    if (opts.renderMode !== undefined) {
      this.renderMode = opts.renderMode;
      this.requestRender();
    }
  }

  start(): void {
    if (this.disposed) return;
    this.manualPause = false;
    this.dirty = true;
    this.syncPauseState();
  }

  stop(): void {
    this.manualPause = true;
    this.cancelRaf();
  }

  /** Marks the scene dirty so `'on-demand'` rendering schedules an immediate frame. */
  requestRender(): void {
    if (this.disposed) return;
    this.dirty = true;
    if (!this.running && !this.isPaused()) {
      this.startRaf();
    }
  }

  isPaused(): boolean {
    if (this.manualPause) return true;
    if (!this.isTabVisible) return true;
    if (this.pauseWhenOffscreen && !this.isIntersecting) return true;
    return false;
  }

  getPauseReason(): PerformanceMetrics['pauseReason'] {
    if (this.manualPause) return 'manual';
    if (!this.isTabVisible) return 'hidden';
    if (this.pauseWhenOffscreen && !this.isIntersecting) return 'offscreen';
    if (this.renderMode === 'on-demand' && !this.dirty && !this.running) return 'idle';
    return 'none';
  }

  private setupObservers(): void {
    if (typeof document !== 'undefined') {
      this.isTabVisible = document.visibilityState !== 'hidden';
      this.visibilityListenerBound = () => {
        const vis = document.visibilityState !== 'hidden';
        if (this.isTabVisible === vis) return;
        this.isTabVisible = vis;
        this.callbacks.onVisibilityChange?.(vis && this.isIntersecting, vis ? 'active' : 'hidden');
        this.syncPauseState();
      };
      document.addEventListener('visibilitychange', this.visibilityListenerBound);
    }

    if (this.element && typeof IntersectionObserver !== 'undefined') {
      this.intersectionObserver = new IntersectionObserver(
        (entries) => {
          const entry = entries[0];
          if (!entry) return;
          const visible = entry.isIntersecting;
          if (this.isIntersecting === visible) return;
          this.isIntersecting = visible;
          this.callbacks.onVisibilityChange?.(
            visible && this.isTabVisible,
            visible ? 'active' : 'offscreen',
          );
          this.syncPauseState();
        },
        { threshold: 0.01 },
      );
      this.intersectionObserver.observe(this.element);
    }
  }

  private syncPauseState(): void {
    if (this.disposed) return;
    if (this.isPaused()) {
      this.cancelRaf();
    } else if (this.renderMode === 'continuous' || this.dirty) {
      this.startRaf();
    }
  }

  private startRaf(): void {
    if (this.running || typeof requestAnimationFrame === 'undefined') return;
    this.running = true;
    const now = performance.now();
    this.lastTickTime = now;
    this.lastRenderTime = now - 1000 / this.targetFPS;
    this.rafId = requestAnimationFrame(this.tick);
  }

  private cancelRaf(): void {
    if (this.rafId && typeof cancelAnimationFrame !== 'undefined') {
      cancelAnimationFrame(this.rafId);
    }
    this.rafId = 0;
    this.running = false;
  }

  private readonly tick = (now: number): void => {
    if (!this.running || this.disposed) return;

    if (this.isPaused()) {
      this.cancelRaf();
      return;
    }

    const minIntervalMs = 1000 / this.targetFPS;
    const sinceLastRender = now - this.lastRenderTime;

    if (sinceLastRender >= minIntervalMs - 1.2) {
      const deltaMs = Math.min(100, Math.max(0, now - this.lastTickTime));
      const deltaSec = deltaMs / 1000;
      this.lastTickTime = now;
      this.lastRenderTime = now;
      this.elapsedSeconds += deltaSec;
      this.dirty = false;

      this.callbacks.onFrame(deltaSec, this.elapsedSeconds, sinceLastRender);
    }

    if (this.renderMode === 'on-demand' && !this.dirty) {
      // Stop spinning rAF until next requestRender() call!
      this.running = false;
      this.rafId = 0;
      return;
    }

    this.rafId = requestAnimationFrame(this.tick);
  };

  dispose(): void {
    this.disposed = true;
    this.cancelRaf();
    this.intersectionObserver?.disconnect();
    this.intersectionObserver = null;
    if (this.visibilityListenerBound && typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', this.visibilityListenerBound);
      this.visibilityListenerBound = null;
    }
  }
}
