/**
 * @module extensions/WorldEnvironmentAdapter
 * Typed plugin interface for HDRI environment lighting, procedural sky domes,
 * and wide-gamut / ACES / AgX color-management overrides.
 */
import type {
  BlendColorManagement,
  BlendWarning,
  ParsedImage,
  ParsedWorld,
} from '../core/types.js';

/** Context supplied to a `WorldEnvironmentAdapter` during environment & color-management setup. */
export interface WorldEnvironmentContext {
  /** Extracted Blender World data (background, packed HDRI/EXR, Nishita Sky, Light Path split). */
  readonly world: ParsedWorld | null;
  /** Extracted Blender `ColorManagedViewSettings` (`AgX`, `Filmic`, `Neutral`, `Standard`, exposure, gamma). */
  readonly colorManagement: BlendColorManagement;
  /** Packed/resolved images available in the `.blend` file. */
  readonly images: readonly ParsedImage[];
  /** Host renderer handle (e.g., `THREE.WebGLRenderer`) when invoked inside a renderer adapter. */
  readonly renderer?: unknown;
  /** Host scene handle (e.g., `THREE.Scene`) when invoked inside a renderer adapter. */
  readonly scene?: unknown;
  /** Diagnostic warning collector. */
  readonly warnings: BlendWarning[];
}

/** Cleanup handle returned by a `WorldEnvironmentAdapter` when it installs custom GPU environment resources. */
export interface WorldEnvironmentHandle {
  /** Disposes any PMREM textures, sky domes, or LUTs created by the adapter. */
  dispose(): void;
}

/**
 * Plugin interface for custom Blender World environment and color-management adapters.
 * Register via `PlugBlendExtensionRegistry.registerWorldEnvironmentAdapter(...)`.
 */
export interface WorldEnvironmentAdapter {
  /** Unique identifier for this world/environment adapter plugin. */
  readonly id: string;
  /** Execution priority (higher runs first; default `0`). */
  readonly priority?: number;
  /** Returns `true` when this adapter wants to handle the parsed Blender World or view transform. */
  canHandle(context: WorldEnvironmentContext): boolean;
  /** Applies custom environment/sky/tone-mapping setup and optionally returns a disposal handle. */
  apply(context: WorldEnvironmentContext): WorldEnvironmentHandle | null;
}
