/**
 * @module three/index
 * Public Three.js adapter entry point (`plugblend/three`).
 * Requires `three` as a peer dependency (never bundled).
 */
export {
  BlendLoader,
  type BlendLoadResult,
  type ThreeBlendLoaderOptions,
} from './BlendLoader.js';
export {
  GeometryOptimizer,
  type AutoInstanceGroup,
  type BuiltPrimitiveGeometry,
} from './GeometryOptimizer.js';
export { MaterialBuilder, type MaterialBuildOptions } from './MaterialBuilder.js';
export {
  buildAdaptiveMeshOrLod,
  getGeometryTriangleCount,
  simplifyBufferGeometry,
  type AdaptiveLodOptions,
  type SimplifyOptions,
} from './MeshSimplifier.js';
export { PostProcessingManager } from './PostProcessingManager.js';
export { VolumeRaymarchController, type BoundVolumeMesh } from './VolumeRaymarcher.js';
export {
  buildThreeSceneFromParsed,
  type BuiltBlendScene,
  type SceneBuildOptions,
} from './SceneBuilder.js';
export { compileProceduralShaderToTSL } from './tsl-compiler.js';
export { applyProceduralShaderToStandardMaterial } from './webgl-shader.js';
export {
  applyBlenderWorld,
  applyColorManagement,
  createStudioRig,
  type StudioRig,
} from './WorldBuilder.js';
