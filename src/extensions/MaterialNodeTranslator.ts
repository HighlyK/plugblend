/**
 * @module extensions/MaterialNodeTranslator
 * Typed plugin interface for extending PlugBlend's material translation beyond
 * core Principled BSDF (e.g., Cycles volumetric nodes, custom NPR/toon shaders,
 * procedural texture networks, or MaterialX/OpenPBR graphs).
 */
import type { BlendWarning, ParsedImage, ParsedMaterial, ProceduralShaderIR } from '../core/types.js';

/** Context supplied to a `MaterialNodeTranslator` during material resolution. */
export interface MaterialNodeTranslationContext {
  /** Parsed material record produced by the core Principled BSDF extractor. */
  readonly material: ParsedMaterial;
  /** Optional procedural shader node graph IR extracted from the material's `bNodeTree`. */
  readonly shaderGraph?: ProceduralShaderIR;
  /** Lookup table of packed/resolved image assets referenced by index. */
  readonly images: readonly ParsedImage[];
  /** Diagnostic warning collector for non-fatal fallback notices. */
  readonly warnings: BlendWarning[];
}

/**
 * Output produced by a `MaterialNodeTranslator`.
 * Translators may patch standard PBR parameters, attach a custom shader IR,
 * or return a renderer-specific material payload (consumed by the host adapter).
 */
export interface MaterialNodeTranslationResult {
  /** Partial override merged into the parsed engine-agnostic PBR material record. */
  materialPatch?: Partial<ParsedMaterial>;
  /** Optional renderer-specific material instance (e.g., custom `THREE.ShaderMaterial` or `NodeMaterial`). */
  customMaterial?: unknown;
  /** Set `true` to indicate this translator fully handled the node graph. */
  handled: boolean;
}

/**
 * Plugin interface for custom Blender shader-node graph translators.
 * Register via `PlugBlendExtensionRegistry.registerMaterialNodeTranslator(...)`.
 */
export interface MaterialNodeTranslator {
  /** Unique identifier for this translator plugin (e.g., `'plugblend-toon-shader'`). */
  readonly id: string;
  /** Execution priority (higher runs first; default `0`). */
  readonly priority?: number;
  /** Optional fast filter returning `true` when this translator can handle the material/graph. */
  canTranslate(context: MaterialNodeTranslationContext): boolean;
  /** Translates a Blender shader node graph into patched PBR properties or a custom material payload. */
  translate(context: MaterialNodeTranslationContext): MaterialNodeTranslationResult | null;
}
