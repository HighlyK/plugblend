/**
 * @module core/parseBlend
 * Public engine-agnostic `.blend` parser entry point (`plugblend/core`).
 * Parses raw `.blend` bytes into a plain, renderer-independent `ParsedBlendScene` AST
 * with typed geometry arrays, materials, hierarchy, collections, Custom Properties,
 * lights, cameras, and animation tracks — ZERO Three.js imports.
 */
import type { ParseBlendOptions, ParsedBlendScene } from './types.js';
import { parseBlendFile, parseBlendScene } from '../parser/parseBlendScene.js';

export { parseBlendFile };

/**
 * Parses raw `.blend` binary bytes directly into a renderer-independent `ParsedBlendScene`.
 *
 * Works in browsers, Web Workers, Node.js, Deno, and Bun with zero `.glb` conversion
 * and zero renderer dependencies.
 *
 * @example
 * ```ts
 * import { parseBlend } from 'plugblend/core';
 *
 * const buffer = await fetch('/scene.blend').then((r) => r.arrayBuffer());
 * const parsed = await parseBlend(buffer, { evaluateModifiers: true });
 * console.log(parsed.meshes, parsed.materials, parsed.scenes[0].nodes);
 * ```
 */
export async function parseBlend(
  buffer: ArrayBuffer | Uint8Array,
  options: ParseBlendOptions = {},
): Promise<ParsedBlendScene> {
  return parseBlendScene(buffer, options, options.onProgress);
}
