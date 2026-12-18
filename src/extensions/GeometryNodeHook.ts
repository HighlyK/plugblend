/**
 * @module extensions/GeometryNodeHook
 * Typed plugin registration contract for future v1.x–v2.0 procedural Geometry Nodes
 * evaluation and cached point-cloud / instance / attribute stream hydration.
 */
import type { BlendWarning, GeoNodesInstanceBatch } from '../core/types.js';
import type { EditableMeshGeometry } from './ModifierEvaluator.js';

/** Context provided to a `GeometryNodeHook` when an object carries a `NodesModifierData` modifier. */
export interface GeometryNodeContext {
  /** Blender object name carrying the Geometry Nodes modifier. */
  readonly objectName: string;
  /** Name of the modifier in Blender's modifier stack. */
  readonly modifierName: string;
  /** Name of the referenced Geometry Node Group (`bNodeTree`), if resolved. */
  readonly nodeGroupName: string;
  /** Base mesh geometry entering the Geometry Nodes modifier, if any. */
  readonly inputMesh?: EditableMeshGeometry;
  /** Custom properties on the owning object (often used as procedural driver inputs). */
  readonly customProperties: Readonly<Record<string, unknown>>;
  /** Diagnostic warning collector. */
  readonly warnings: BlendWarning[];
}

/** Output returned by a `GeometryNodeHook` plugin. */
export interface GeometryNodeEvaluationResult {
  /** Optional procedurally generated or modified mesh geometry. */
  mesh?: EditableMeshGeometry;
  /** Optional instanced transform batches emitted by the Geometry Nodes graph. */
  instances?: GeoNodesInstanceBatch[];
  /** Optional named point/mesh attributes emitted for downstream shader binding. */
  attributes?: Record<string, Float32Array | Int32Array>;
}

/**
 * Registration interface for procedural or cached Geometry Nodes evaluators.
 * Register via `PlugBlendExtensionRegistry.registerGeometryNodeHook(...)`.
 */
export interface GeometryNodeHook {
  /** Unique identifier for this Geometry Nodes hook. */
  readonly id: string;
  /** Optional list of node group names targeted; omit or use `['*']` to match any group. */
  readonly nodeGroups?: readonly string[];
  /** Execution priority (higher runs first; default `0`). */
  readonly priority?: number;
  /** Optional predicate returning `true` when this hook should evaluate the given modifier. */
  matches?(context: GeometryNodeContext): boolean;
  /** Evaluates the Geometry Nodes modifier and returns procedural geometry, instances, or attributes. */
  evaluate(context: GeometryNodeContext): GeometryNodeEvaluationResult | null;
}
