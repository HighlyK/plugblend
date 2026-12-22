/**
 * @module core/index
 * Public engine-agnostic entry point (`plugblend/core`).
 * Contains ZERO Three.js imports so Babylon.js, PlayCanvas, or custom WebGL/WebGPU
 * renderers can consume PlugBlend's native `.blend` AST directly.
 */
export {
  BlendWorkerParser,
  type BlendWorkerParseMeta,
  type BlendWorkerParseResult,
} from './BlendWorkerParser.js';
export { EventEmitter, type EventHandler } from './EventEmitter.js';
export { parseBlend, parseBlendFile } from './parseBlend.js';
export type * from './types.js';

export {
  FlatBlendByteSource,
  SeekableZstdByteSource,
  decompressSeekableZstdFlat,
  parseZstdSeekTable,
  type BlendByteSource,
  type ZstdSeekFrame,
} from '../parser/byte-source.js';
export {
  decompressBlend,
  decompressBlendAsync,
  detectBlendCompression,
  type DecompressOptions,
  type DecompressResult,
} from '../parser/decompress.js';
export { parseBlendHeader } from '../parser/header.js';
export { buildMeshFromRaw } from '../parser/geometry.js';
export {
  FluidSolver,
  evaluateFluidTrack,
  type FluidExternalTransforms,
  type FluidSolverOptions,
  type FluidSurfaceOutput,
} from '../parser/fluid-solver.js';
export { SurfaceNetsMesher, type SurfaceNetsResult } from '../parser/surface-nets.js';
export {
  GeoNodesVM,
  type ExternalObjectTransform,
  type GeoNodesEvalPart,
  type GeoNodesVMEvalOutput,
} from '../parser/geonodes-vm.js';
export { decodeTiffRgba, type DecodedRgbaImage } from '../parser/tiff.js';
export { collectTransferables, detachCompact } from '../parser/transferable.js';

export * from '../extensions/index.js';
export * from '../utils/index.js';
