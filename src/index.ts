/**
 * PlugBlend (`plugblend`) — Plug native `.blend` files directly into the web. Zero GLB conversion.
 *
 * Main high-level entry point exporting `PlugBlendScene`, `FeatureManager`,
 * `PerformanceManager`, `BlendLoader` (Three.js adapter), `parseBlend` / `BlendWorkerParser`
 * (engine-agnostic core), controls, extension registries, and typed error classes.
 *
 * For smaller bundles or non-Three.js engines, import from dedicated subpaths:
 * - `plugblend/core`  — Engine-agnostic `.blend` parser & Web Worker (zero Three.js)
 * - `plugblend/three` — Three.js `BlendLoader` (`extends THREE.Loader`) & scene builders
 */

// 1. High-Level Drop-In Scene Wrapper & Unified Feature Toggles
export {
  ALL_PLUGBLEND_FEATURES,
  applyDefaultRendererColorManagement,
  DEFAULT_CAMERA_OPTICS,
  DEFAULT_FEATURE_FLAGS,
  FeatureManager,
  PlugBlendScene,
  type FeatureChangeListener,
  type FrameTickContext,
  type LoadedBlendAsset,
  type MaterialUpdateProps,
  type PlugBlendEventMap,
  type PlugBlendLoadOptions,
  type PlugBlendSceneOptions,
} from './scene/index.js';

// 2. Engine-Agnostic Core Parser, Web Worker & AST Types
export {
  BlendWorkerParser,
  collectTransferables,
  decompressBlend,
  decompressBlendAsync,
  detectBlendCompression,
  detachCompact,
  EventEmitter,
  parseBlend,
  parseBlendFile,
  parseBlendHeader,
  type BlendWorkerParseMeta,
  type BlendWorkerParseResult,
  type DecompressOptions,
  type DecompressResult,
  type EventHandler,
} from './core/index.js';
export type * from './core/types.js';

// 3. Three.js Adapter (`BlendLoader extends THREE.Loader` & GPU Builders)
export {
  applyBlenderWorld,
  applyColorManagement,
  applyProceduralShaderToStandardMaterial,
  BlendLoader,
  buildThreeSceneFromParsed,
  compileProceduralShaderToTSL,
  createStudioRig,
  GeometryOptimizer,
  MaterialBuilder,
  PostProcessingManager,
  type AutoInstanceGroup,
  type BlendLoadResult,
  type BuiltBlendScene,
  type BuiltPrimitiveGeometry,
  type MaterialBuildOptions,
  type SceneBuildOptions,
  type StudioRig,
  type ThreeBlendLoaderOptions,
} from './three/index.js';

// 4. Performance Engine, Presets, Adaptive DPR, Render Loop, HUD & Disposal
export {
  PERFORMANCE_PRESETS,
  PerformanceHUD,
  PerformanceManager,
  profileDevice,
  RenderLoop,
  resolvePerformanceSettings,
  ResourceTracker,
  SHADOW_MAP_SIZES,
  type DeviceProfile,
  type Disposable,
  type RenderLoopCallbacks,
} from './performance/index.js';

// 5. Interactive & Reactive Controls
export {
  AnimationController,
  ConstraintSolver,
  findObjectByBlendName,
  OrbitController,
  PhysicsController,
  ResizeController,
  samplePolyline,
  ScrollSyncController,
  type CameraKeyframe,
  type PlayAnimationOptions,
  type ResizeControllerOptions,
  type ScrollSyncOptions,
  type ScrollTriggerRange,
} from './controls/index.js';

// 6. Typed Extension Plugin Hooks & Registry
export {
  defaultExtensionRegistry,
  PlugBlendExtensionRegistry,
  registerAnimationRigAdapter,
  registerGeometryNodeHook,
  registerMaterialNodeTranslator,
  registerModifierEvaluator,
  registerWorldEnvironmentAdapter,
  type AnimationRigAdapter,
  type AnimationRigContext,
  type AnimationRigRuntime,
  type EditableMeshGeometry,
  type EditableMeshPolygon,
  type GeometryNodeContext,
  type GeometryNodeEvaluationResult,
  type GeometryNodeHook,
  type MaterialNodeTranslationContext,
  type MaterialNodeTranslationResult,
  type MaterialNodeTranslator,
  type ModifierEvaluationContext,
  type ModifierEvaluator,
  type WorldEnvironmentAdapter,
  type WorldEnvironmentContext,
  type WorldEnvironmentHandle,
} from './extensions/index.js';

// 7. Typed Errors & Logger
export {
  createLogger,
  logger,
  PlugBlendCompressionError,
  PlugBlendError,
  PlugBlendFormatError,
  PlugBlendHeaderError,
  type LogLevel,
  type PlugBlendErrorCode,
  type PlugBlendLogger,
} from './utils/index.js';
