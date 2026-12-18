/**
 * @module extensions/index
 * Public extension plugin contracts & registries (`plugblend/extensions`).
 */
export type {
  AnimationRigAdapter,
  AnimationRigContext,
  AnimationRigRuntime,
} from './AnimationRigAdapter.js';
export type {
  GeometryNodeContext,
  GeometryNodeEvaluationResult,
  GeometryNodeHook,
} from './GeometryNodeHook.js';
export type {
  MaterialNodeTranslationContext,
  MaterialNodeTranslationResult,
  MaterialNodeTranslator,
} from './MaterialNodeTranslator.js';
export type {
  EditableMeshGeometry,
  EditableMeshPolygon,
  ModifierEvaluationContext,
  ModifierEvaluator,
} from './ModifierEvaluator.js';
export {
  defaultExtensionRegistry,
  PlugBlendExtensionRegistry,
  registerAnimationRigAdapter,
  registerGeometryNodeHook,
  registerMaterialNodeTranslator,
  registerModifierEvaluator,
  registerWorldEnvironmentAdapter,
} from './registry.js';
export type {
  WorldEnvironmentAdapter,
  WorldEnvironmentContext,
  WorldEnvironmentHandle,
} from './WorldEnvironmentAdapter.js';
