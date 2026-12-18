/**
 * @module performance/DeviceProfiler
 * Detects client CPU/RAM/GPU capabilities to select an optimal `'auto'` performance tier.
 */
import type { PerformancePreset } from '../core/types.js';

export interface DeviceProfile {
  cores: number;
  deviceMemoryGB: number | null;
  devicePixelRatio: number;
  isMobile: boolean;
  isSoftwareRenderer: boolean;
  gpuRenderer: string | null;
  maxTextureSize: number;
  recommendedPreset: Exclude<PerformancePreset, 'auto'>;
}

/**
 * Profiles current browser hardware and optional WebGL context capabilities to recommend
 * a starting quality tier (`'low' | 'medium' | 'high' | 'ultra'`).
 */
export function profileDevice(gl?: WebGLRenderingContext | WebGL2RenderingContext | null): DeviceProfile {
  const nav = typeof navigator !== 'undefined' ? navigator : null;
  const cores = nav?.hardwareConcurrency ?? 4;
  const deviceMemoryGB =
    nav && 'deviceMemory' in nav && typeof (nav as { deviceMemory?: number }).deviceMemory === 'number'
      ? (nav as { deviceMemory: number }).deviceMemory
      : null;
  const dpr = typeof window !== 'undefined' && window.devicePixelRatio ? window.devicePixelRatio : 1;
  const ua = nav?.userAgent ?? '';
  const isMobile = /Android|iPhone|iPad|iPod|Mobile/i.test(ua);

  let gpuRenderer: string | null = null;
  let maxTextureSize = 4096;
  let isSoftwareRenderer = false;

  if (gl) {
    try {
      maxTextureSize = (gl.getParameter(gl.MAX_TEXTURE_SIZE) as number) || 4096;
      const dbg = gl.getExtension('WEBGL_debug_renderer_info');
      if (dbg) {
        gpuRenderer = String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) ?? '');
      } else {
        gpuRenderer = String(gl.getParameter(gl.RENDERER) ?? '');
      }
      isSoftwareRenderer = /SwiftShader|llvmpipe|Software|Microsoft Basic Render/i.test(
        gpuRenderer ?? '',
      );
    } catch {
      // Ignore restricted WebGL debug extension
    }
  }

  let recommendedPreset: Exclude<PerformancePreset, 'auto'> = 'high';

  if (isSoftwareRenderer || cores <= 2 || (deviceMemoryGB !== null && deviceMemoryGB <= 2)) {
    recommendedPreset = 'low';
  } else if (isMobile || cores <= 4 || (deviceMemoryGB !== null && deviceMemoryGB <= 4) || maxTextureSize < 4096) {
    recommendedPreset = 'medium';
  } else if (
    cores >= 8 &&
    (deviceMemoryGB === null || deviceMemoryGB >= 8) &&
    maxTextureSize >= 8192 &&
    gpuRenderer &&
    /RTX|RX 6|RX 7|Apple M[1-4]|Quadro|Radeon Pro/i.test(gpuRenderer)
  ) {
    recommendedPreset = 'high';
  }

  return {
    cores,
    deviceMemoryGB,
    devicePixelRatio: dpr,
    isMobile,
    isSoftwareRenderer,
    gpuRenderer,
    maxTextureSize,
    recommendedPreset,
  };
}
