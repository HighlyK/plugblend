import type { StructReader } from './sdna.js';
import type { BlendColorManagement, BlendTimelineInfo } from '../core/types.js';

/**
 * Extracts `Scene.view_settings` (`ColorManagedViewSettings`) and `Scene.display_settings`
 * (`ColorManagedDisplaySettings`) dynamically via DNA1.
 */
export function extractColorManagement(sceneReader: StructReader): BlendColorManagement {
  const vs = sceneReader.sub('view_settings');
  const ds = sceneReader.sub('display_settings');

  const viewTransform = vs?.string('view_transform') || 'Standard';
  const look = vs?.string('look') || 'None';
  const exposure = vs ? vs.float('exposure', 0) : 0;
  const gamma = vs ? vs.float('gamma', 1) : 1;
  const displayDevice = ds?.string('display_device') || 'sRGB';

  const safeExposure = Number.isFinite(exposure) ? exposure : 0;
  const safeGamma = Number.isFinite(gamma) && gamma > 0 ? gamma : 1;

  return {
    viewTransform,
    look,
    exposure: safeExposure,
    exposureMultiplier: Math.pow(2, safeExposure),
    gamma: safeGamma,
    displayDevice,
  };
}

/**
 * Extracts `Scene.r` (`RenderData`) timeline timing (FPS, frame range, render engine).
 */
export function extractTimelineInfo(sceneReader: StructReader): BlendTimelineInfo {
  const rd = sceneReader.sub('r');
  const fps = rd ? Math.max(1, rd.int('frs_sec', 24)) : 24;
  const fpsBaseRaw = rd ? rd.float('frs_sec_base', 1) : 1;
  const fpsBase = Number.isFinite(fpsBaseRaw) && fpsBaseRaw > 0 ? fpsBaseRaw : 1;
  const startFrame = rd ? rd.int('sfra', 1) : 1;
  const endFrame = rd ? rd.int('efra', 250) : 250;
  const currentFrame = rd ? rd.int('cfra', startFrame) : startFrame;
  const renderEngine = rd?.string('engine') || 'BLENDER_EEVEE';

  return {
    fps,
    fpsBase,
    effectiveFps: fps / fpsBase,
    startFrame,
    endFrame: Math.max(startFrame, endFrame),
    currentFrame,
    renderEngine,
  };
}
