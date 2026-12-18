/**
 * @module scene/index
 * High-level PlugBlend drop-in scene wrapper, feature toggles, and sensible defaults.
 */
export {
  applyDefaultRendererColorManagement,
  DEFAULT_CAMERA_OPTICS,
  DEFAULT_ENVIRONMENT_INTENSITY,
  DEFAULT_FEATURE_FLAGS,
  DEFAULT_SHADING_MODE,
  DEFAULT_STUDIO_BACKGROUND,
  DEFAULT_WORLD_MODE,
} from './defaults.js';
export {
  ALL_PLUGBLEND_FEATURES,
  FeatureManager,
  type FeatureChangeListener,
  type FeatureFlags,
  type PlugBlendFeature,
} from './FeatureManager.js';
export {
  PlugBlendScene,
  type FrameTickContext,
  type LoadedBlendAsset,
  type MaterialUpdateProps,
  type PlugBlendEventMap,
  type PlugBlendLoadOptions,
  type PlugBlendSceneOptions,
} from './PlugBlendScene.js';
