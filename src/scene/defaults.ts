/**
 * @module scene/defaults
 * Sensible zero-config visual defaults for `PlugBlendScene` so raw `.blend` files
 * look clean and legible immediately out of the box (color management, tone mapping,
 * fallback studio background, default camera optics, and feature flags).
 */
import * as THREE from 'three';
import type { FeatureFlags, ShadingMode, WorldMode } from '../core/types.js';

export const DEFAULT_FEATURE_FLAGS: Readonly<FeatureFlags> = Object.freeze({
  lighting: true,
  shadows: true,
  postProcessing: false,
  animations: true,
  scrollSync: false,
  physics: true,
  orbitControls: true,
  autoResize: true,
  debugHUD: false,
});

export const DEFAULT_STUDIO_BACKGROUND = 0x101520;
export const DEFAULT_ENVIRONMENT_INTENSITY = 0.72;
export const DEFAULT_SHADING_MODE: ShadingMode = 'pbr';
export const DEFAULT_WORLD_MODE: WorldMode = 'studio';

export const DEFAULT_CAMERA_OPTICS = Object.freeze({
  fov: 45,
  near: 0.05,
  far: 2000,
  position: [-6.5, 4.0, 7.0] as const,
});

/**
 * Configures sensible sRGB output, linear working color space, and ACES/Filmic
 * tone-mapping defaults before a `.blend` file's own `ColorManagedViewSettings` load.
 */
export function applyDefaultRendererColorManagement(renderer: THREE.WebGLRenderer): void {
  THREE.ColorManagement.enabled = true;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.0;
}
