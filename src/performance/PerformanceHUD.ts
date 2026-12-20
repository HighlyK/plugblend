/**
 * @module performance/PerformanceHUD
 * Lightweight, zero-dependency, toggleable telemetry overlay showing real-time
 * FPS, frame/render time (ms), dynamic DPR, draw calls, triangles, GPU caches, and JS memory.
 */
import type { PerformanceMetrics, PerformanceSettings } from '../core/types.js';

export class PerformanceHUD {
  private rootEl: HTMLDivElement | null = null;
  private els: Record<string, HTMLElement> = {};
  private visible = false;
  private lastDomUpdate = 0;

  mount(parent: HTMLElement): void {
    if (this.rootEl || typeof document === 'undefined') return;

    const computed = typeof getComputedStyle === 'function' ? getComputedStyle(parent) : null;
    if (computed && computed.position === 'static') {
      parent.style.position = 'relative';
    }

    const el = document.createElement('div');
    el.setAttribute('data-plugblend-hud', 'true');
    el.style.cssText = [
      'position:absolute',
      'left:12px',
      'bottom:12px',
      'z-index:40',
      'min-width:214px',
      'padding:10px 12px',
      'border-radius:10px',
      'background:rgba(10,14,22,0.86)',
      'backdrop-filter:blur(10px)',
      'border:1px solid rgba(148,163,184,0.22)',
      'color:#e2e8f0',
      'font:11px/1.45 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace',
      'pointer-events:none',
      'user-select:none',
      'box-shadow:0 8px 24px rgba(0,0,0,0.35)',
      'display:none',
    ].join(';');

    el.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px;padding-bottom:5px;border-bottom:1px solid rgba(148,163,184,0.18)">
        <span style="display:inline-flex;align-items:center;gap:6px;font-weight:700;letter-spacing:0.04em;color:#f3f4f6">
          <svg width="15" height="15" viewBox="0 0 64 64" fill="none" aria-hidden="true">
            <rect x="1.5" y="1.5" width="61" height="61" rx="14.5" fill="#12141B" stroke="#2D313E" stroke-width="2"/>
            <circle cx="34.5" cy="32" r="15.5" stroke="#F07C12" stroke-width="7.2"/>
            <circle cx="34.5" cy="32" r="7.2" fill="#20B8FF"/>
            <g transform="rotate(-24 18 30)">
              <rect x="8.5" y="24.2" width="6.2" height="2.6" rx="1.3" fill="#FFA434"/>
              <rect x="8.5" y="30.2" width="6.2" height="2.6" rx="1.3" fill="#F07C12"/>
              <rect x="13.8" y="21.4" width="3.4" height="14.2" rx="1.6" fill="#FF9824"/>
              <path d="M17.2 22.8H19.4C22.2 22.8 24.4 25.0 24.4 27.8V29.2C24.4 32.0 22.2 34.2 19.4 34.2H17.2V22.8Z" fill="#F07C12"/>
            </g>
          </svg>
          PLUGBLEND HUD
        </span>
        <span data-k="preset" style="padding:1px 6px;border-radius:4px;background:rgba(234,118,0,0.18);color:#fdba74;font-size:10px">AUTO</span>
      </div>
      <div style="display:grid;grid-template-columns:1fr auto;gap:2px 12px">
        <span style="color:#94a3b8">FPS</span><span data-k="fps" style="font-weight:700">--</span>
        <span style="color:#94a3b8">Frame / Render</span><span data-k="ms">-- ms</span>
        <span style="color:#94a3b8">Pixel Ratio</span><span data-k="dpr">1.00x</span>
        <span style="color:#94a3b8">Draw Calls</span><span data-k="calls">0</span>
        <span style="color:#94a3b8">Triangles</span><span data-k="tris">0</span>
        <span style="color:#94a3b8">GPU Geom / Tex</span><span data-k="gpu">0 / 0</span>
        <span style="color:#94a3b8">Instanced</span><span data-k="inst">0</span>
        <span style="color:#94a3b8">Streamed</span><span data-k="stream">direct</span>
        <span style="color:#94a3b8">LOD / MaxTex</span><span data-k="lod">100% / 2048</span>
        <span style="color:#94a3b8">JS Heap</span><span data-k="mem">n/a</span>
      </div>
    `;

    el.querySelectorAll<HTMLElement>('[data-k]').forEach((node) => {
      const k = node.dataset.k;
      if (k) this.els[k] = node;
    });

    parent.appendChild(el);
    this.rootEl = el;
    el.style.display = this.visible ? 'block' : 'none';
  }

  setVisible(visible: boolean): void {
    this.visible = visible;
    if (this.rootEl) {
      this.rootEl.style.display = visible ? 'block' : 'none';
    }
  }

  update(metrics: PerformanceMetrics, settings: PerformanceSettings): void {
    if (!this.visible || !this.rootEl) return;
    const now = performance.now();
    if (now - this.lastDomUpdate < 200) return; // Throttle DOM writes to 5 Hz
    this.lastDomUpdate = now;

    if (this.els.preset) {
      this.els.preset.textContent = settings.preset.toUpperCase();
    }
    if (this.els.fps) {
      this.els.fps.textContent = metrics.paused
        ? `PAUSED (${metrics.pauseReason})`
        : `${metrics.fps} / ${settings.targetFPS}`;
      this.els.fps.style.color = metrics.paused
        ? '#94a3b8'
        : metrics.fps >= settings.targetFPS * 0.85
          ? '#4ade80'
          : metrics.fps >= settings.targetFPS * 0.55
            ? '#fbbf24'
            : '#f87171';
    }
    if (this.els.ms) {
      this.els.ms.textContent = `${metrics.frameTimeMs.toFixed(1)} / ${metrics.renderTimeMs.toFixed(1)} ms`;
    }
    if (this.els.dpr) {
      this.els.dpr.textContent = `${metrics.pixelRatio.toFixed(2)}x${settings.autoScaleDPR ? ' (auto)' : ''}`;
    }
    if (this.els.calls) {
      this.els.calls.textContent = String(metrics.drawCalls);
    }
    if (this.els.tris) {
      this.els.tris.textContent = metrics.triangles.toLocaleString();
    }
    if (this.els.gpu) {
      this.els.gpu.textContent = `${metrics.geometries} / ${metrics.textures}`;
    }
    if (this.els.inst) {
      this.els.inst.textContent = String(metrics.instancedBatches);
    }
    if (this.els.stream) {
      const total = metrics.totalStreamMeshes ?? 0;
      const hydrated = metrics.hydratedMeshes ?? 0;
      const culled = metrics.culledStreamMeshes ?? 0;
      this.els.stream.textContent =
        total > 0 ? `${hydrated}/${total} (${culled} culled)` : 'direct';
    }
    if (this.els.lod) {
      this.els.lod.textContent = `${Math.round(settings.lodBias * 100)}% / ${settings.maxTextureSize}px`;
    }
    if (this.els.mem) {
      this.els.mem.textContent = metrics.memoryMB !== null ? `${metrics.memoryMB.toFixed(1)} MB` : 'n/a';
    }
  }

  dispose(): void {
    if (this.rootEl && this.rootEl.parentNode) {
      this.rootEl.parentNode.removeChild(this.rootEl);
    }
    this.rootEl = null;
    this.els = {};
  }
}
