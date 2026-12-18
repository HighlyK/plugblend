/**
 * @module extensions/ModifierEvaluator
 * Typed plugin interface for evaluating Blender mesh modifiers (Mirror, Array,
 * Solidify, Subdivision Surface, Bevel, Boolean, Armature deform, etc.) in pure TS/WASM.
 */
import type { BlendModifierInfo, BlendWarning } from '../core/types.js';

/** Engine-agnostic mutable mesh polygon topology passed to a `ModifierEvaluator`. */
export interface EditableMeshPolygon {
  verts: number[];
  uvs: [number, number][];
  materialIndex: number;
  smooth: boolean;
}

/** Engine-agnostic editable mesh geometry consumed and returned by modifier plugins. */
export interface EditableMeshGeometry {
  positions: number[];
  polygons: EditableMeshPolygon[];
  hasUV: boolean;
}

/** Context supplied to a `ModifierEvaluator` when evaluating an object's modifier stack. */
export interface ModifierEvaluationContext {
  /** Blender object name owning the modifier. */
  readonly objectName: string;
  /** Modifier metadata (`name`, SDNA struct `type` e.g. `'BevelModifierData'`, viewport/render flags). */
  readonly modifier: BlendModifierInfo;
  /** Current evaluated mesh geometry entering this modifier stage. */
  readonly mesh: EditableMeshGeometry;
  /** Optional custom properties attached to the owning Blender object. */
  readonly customProperties: Readonly<Record<string, unknown>>;
  /** Diagnostic warning collector. */
  readonly warnings: BlendWarning[];
}

/**
 * Plugin interface for custom Blender mesh modifier evaluators.
 * Register via `PlugBlendExtensionRegistry.registerModifierEvaluator(...)`.
 */
export interface ModifierEvaluator {
  /** Unique identifier for this modifier evaluator plugin. */
  readonly id: string;
  /** Blender SDNA modifier struct names handled (e.g., `['BevelModifierData', 'BooleanModifierData']`). */
  readonly modifierTypes: readonly string[];
  /** Execution priority (higher runs first; default `0`). */
  readonly priority?: number;
  /** Evaluates the modifier and returns the updated geometry, or `null` to skip/fallback. */
  evaluate(context: ModifierEvaluationContext): EditableMeshGeometry | null;
}
