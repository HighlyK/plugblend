/**
 * @module extensions/AnimationRigAdapter
 * Typed plugin interface for extending keyframe interpolation (Bezier/Hermite/Bounce),
 * skeletal armature rigging/IK solvers, and shape-key morph target evaluation.
 */
import type {
  BlendWarning,
  ParsedAnimationClip,
  ParsedArmature,
  ParsedBlendScene,
} from '../core/types.js';

/** Context supplied to an `AnimationRigAdapter` when binding clips, armatures, and shape keys. */
export interface AnimationRigContext {
  /** Complete parsed engine-agnostic `.blend` scene data. */
  readonly parsed: ParsedBlendScene;
  /** Extracted animation clips (legacy `bAction` and Blender 4.4–5.0 Slotted Actions). */
  readonly animations: readonly ParsedAnimationClip[];
  /** Extracted skeletal armatures with bone hierarchy and inverse bind matrices. */
  readonly armatures: readonly ParsedArmature[];
  /** Renderer root object (e.g., `THREE.Group`) when invoked during adapter hydration. */
  readonly root?: unknown;
  /** Optional map of Blender object names to hydrated renderer objects. */
  readonly objectsByName?: ReadonlyMap<string, unknown>;
  /** Diagnostic warning collector. */
  readonly warnings: BlendWarning[];
}

/** Per-frame update handle returned by an `AnimationRigAdapter` once attached to a runtime scene. */
export interface AnimationRigRuntime {
  /** Advances custom rig / IK / morph target evaluation by `deltaSeconds`. */
  update(deltaSeconds: number, elapsedSeconds: number): void;
  /** Releases any internal buffers or listeners owned by the rig adapter. */
  dispose(): void;
}

/**
 * Plugin interface for custom animation, skeletal armature, and shape-key adapters.
 * Register via `PlugBlendExtensionRegistry.registerAnimationRigAdapter(...)`.
 */
export interface AnimationRigAdapter {
  /** Unique identifier for this animation/rig adapter plugin. */
  readonly id: string;
  /** Execution priority (higher runs first; default `0`). */
  readonly priority?: number;
  /** Returns `true` when this adapter should attach to the parsed scene's animations/armatures. */
  supports(context: AnimationRigContext): boolean;
  /** Optional hook to preprocess/resample animation clips before renderer hydration. */
  preprocessClips?(context: AnimationRigContext): ParsedAnimationClip[];
  /** Attaches runtime rig/IK/shape-key evaluation and returns an updatable/disposable handle. */
  attach?(context: AnimationRigContext): AnimationRigRuntime | null;
}
