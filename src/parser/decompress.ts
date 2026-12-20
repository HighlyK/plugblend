/**
 * @module parser/decompress
 * Magic-byte detection, fast Seekable Zstandard decompression, and paged virtual
 * `BlendByteSource` creation for native `.blend` binaries (up to multi-GB uncompressed!).
 * Supports:
 * - Uncompressed (`BLENDER`)
 * - Gzip (`1F 8B`) via native `DecompressionStream('gzip')` (async) or `fflate` (sync/fallback)
 * - Zstandard (`28 B5 2F FD`) via:
 *   1. Custom `decompressZstd` hook (if supplied)
 *   2. Blender Seekable Zstd Format (`0x8F92EAB1`) -> paged `SeekableZstdByteSource` for
 *      huge files (>160MB uncompressed, e.g., 321MB -> 1.73GB!) OR pre-allocated frame-by-frame
 *      `decompressSeekableZstdFlat` (10x-30x faster, zero sliding-window copy overhead!)
 *   3. Standard `fzstd` fallback for single-frame Zstd streams.
 */
import { gunzipSync } from 'fflate';
import { decompress as fzstdDecompress } from 'fzstd';
import type { BlendCompression, BlendDecompressorHook } from '../core/types.js';
import { formatHexPreview, toUint8Array } from '../utils/binary.js';
import { PlugBlendCompressionError, PlugBlendFormatError } from '../utils/errors.js';
import {
  DEFAULT_SEEKABLE_CACHE_BYTES,
  decompressSeekableZstdFlat,
  FlatBlendByteSource,
  PAGED_ZSTD_THRESHOLD_BYTES,
  parseZstdSeekTable,
  SeekableZstdByteSource,
  type BlendByteSource,
} from './byte-source.js';

export interface DecompressResult {
  bytes: Uint8Array;
  compression: BlendCompression;
}

export interface ByteSourceResult {
  source: BlendByteSource;
  compression: BlendCompression;
  /** Flat backing Uint8Array when `source.isPaged === false`, or empty view when paged. */
  flatBytes: Uint8Array;
}

export interface DecompressOptions {
  /** Optional custom Zstandard decompressor hook (e.g., WASM or streaming decoder). */
  decompressZstd?: BlendDecompressorHook;
  /** Optional custom Gzip decompressor hook. */
  decompressGzip?: BlendDecompressorHook;
  /** Whether to fall back to the built-in `fzstd` decoder for Zstd `.blend` files (default: true). */
  allowBuiltinZstd?: boolean;
  /** LRU frame cache budget in bytes for paged Seekable Zstd streams (default: 64MB). */
  pagedCacheBytes?: number;
  /** Threshold above which seekable Zstd streams stay paged instead of flat-decompressing. */
  pagedThresholdBytes?: number;
  /** Optional normalized progress callback `[0, 1]` during frame decompression. */
  onProgress?: (ratio: number) => void;
}

/**
 * Inspects the first bytes of a raw buffer to classify `.blend` compression format
 * without performing decompression.
 */
export function detectBlendCompression(
  input: ArrayBuffer | Uint8Array,
): BlendCompression | 'unknown' {
  const raw = toUint8Array(input);
  if (raw.byteLength < 7) return 'unknown';

  // Gzip magic: 1F 8B
  if (raw[0] === 0x1f && raw[1] === 0x8b) return 'gzip';
  // Zstandard magic: 28 B5 2F FD
  if (raw[0] === 0x28 && raw[1] === 0xb5 && raw[2] === 0x2f && raw[3] === 0xfd) return 'zstd';
  // Uncompressed ASCII "BLENDER"
  if (
    raw[0] === 0x42 &&
    raw[1] === 0x4c &&
    raw[2] === 0x45 &&
    raw[3] === 0x4e &&
    raw[4] === 0x44 &&
    raw[5] === 0x45 &&
    raw[6] === 0x52
  ) {
    return 'none';
  }
  return 'unknown';
}

function buildUnknownMagicError(raw: Uint8Array): PlugBlendCompressionError {
  const hex = formatHexPreview(raw, 8);
  if (raw[0] === 0x3c /* '<' */) {
    return new PlugBlendCompressionError(
      'UNSUPPORTED_COMPRESSION',
      'html-or-xml',
      `Expected a binary .blend file, but received markup starting with [${hex}].`,
      {
        hint: 'Verify the URL points to the raw .blend asset (not an SPA index.html or 404 page).',
      },
    );
  }
  if (raw[0] === 0x50 && raw[1] === 0x4b && raw[2] === 0x03 && raw[3] === 0x04) {
    return new PlugBlendCompressionError(
      'UNSUPPORTED_COMPRESSION',
      'zip',
      `Received a ZIP archive [${hex}] instead of a raw .blend file.`,
      { hint: 'Extract the .blend file from the ZIP archive before passing it to PlugBlend.' },
    );
  }
  if (raw[0] === 0x67 && raw[1] === 0x6c && raw[2] === 0x54 && raw[3] === 0x46) {
    return new PlugBlendCompressionError(
      'UNSUPPORTED_COMPRESSION',
      'glb',
      `Received a glTF binary (.glb) [${hex}]. PlugBlend loads native .blend files directly.`,
      { hint: 'Pass the original Blender .blend file instead of an exported .glb.' },
    );
  }
  return new PlugBlendCompressionError(
    'UNSUPPORTED_COMPRESSION',
    'unknown',
    `Unrecognized .blend magic header [${hex}]. Expected "BLENDER", Gzip (1F 8B), or Zstandard (28 B5 2F FD).`,
    { hint: 'Confirm the file is a valid Blender .blend file and was not truncated during download.' },
  );
}

async function gunzipNativeStream(raw: Uint8Array): Promise<Uint8Array> {
  if (typeof DecompressionStream === 'undefined') {
    return gunzipSync(raw);
  }
  try {
    const stream = new Blob([raw as BlobPart])
      .stream()
      .pipeThrough(new DecompressionStream('gzip'));
    const ab = await new Response(stream).arrayBuffer();
    return new Uint8Array(ab);
  } catch {
    return gunzipSync(raw);
  }
}

function decompressZstdFastSync(
  raw: Uint8Array,
  onProgress?: (ratio: number) => void,
): Uint8Array {
  const seekTable = parseZstdSeekTable(raw);
  if (seekTable && seekTable.totalDecompressedSize > 0) {
    return decompressSeekableZstdFlat(raw, seekTable, onProgress);
  }
  return fzstdDecompress(raw);
}

/**
 * Opens a `BlendByteSource` synchronously (used by `parseBlendFile()`).
 * Uses `SeekableZstdByteSource` automatically when a Seekable Zstd `.blend` exceeds
 * `pagedThresholdBytes` (default 160MB uncompressed) so multi-GB `.blend` files never OOM.
 */
export function openBlendByteSourceSync(
  input: ArrayBuffer | Uint8Array,
  options: DecompressOptions = {},
): ByteSourceResult {
  const raw = toUint8Array(input);
  if (raw.byteLength < 12) {
    throw new PlugBlendFormatError(
      'INVALID_INPUT',
      `Invalid .blend file: expected at least 12 bytes, received ${raw.byteLength} bytes.`,
      { hint: 'Ensure the full .blend binary was read before invoking PlugBlend.' },
    );
  }

  const detected = detectBlendCompression(raw);
  if (detected === 'none') {
    return { source: new FlatBlendByteSource(raw), compression: 'none', flatBytes: raw };
  }

  if (detected === 'zstd' && !options.decompressZstd && options.allowBuiltinZstd !== false) {
    const seekTable = parseZstdSeekTable(raw);
    const threshold = options.pagedThresholdBytes ?? PAGED_ZSTD_THRESHOLD_BYTES;
    if (seekTable && seekTable.totalDecompressedSize > threshold) {
      const source = new SeekableZstdByteSource(
        raw,
        seekTable,
        options.pagedCacheBytes ?? DEFAULT_SEEKABLE_CACHE_BYTES,
      );
      return { source, compression: 'zstd', flatBytes: new Uint8Array(0) };
    }
  }

  const { bytes, compression } = decompressBlend(raw, options);
  return { source: new FlatBlendByteSource(bytes), compression, flatBytes: bytes };
}

/**
 * Opens a `BlendByteSource` asynchronously (used by `parseBlend()` and the Web Worker).
 * Automatically streams huge (>160MB uncompressed) Seekable Zstd `.blend` files through
 * a 64MB LRU frame cache instead of allocating multi-gigabyte ArrayBuffers!
 */
export async function openBlendByteSourceAsync(
  input: ArrayBuffer | Uint8Array,
  options: DecompressOptions = {},
): Promise<ByteSourceResult> {
  const raw = toUint8Array(input);
  if (raw.byteLength < 12) {
    throw new PlugBlendFormatError(
      'INVALID_INPUT',
      `Invalid .blend file: expected at least 12 bytes, received ${raw.byteLength} bytes.`,
      { hint: 'Ensure the full .blend binary was read before invoking PlugBlend.' },
    );
  }

  const detected = detectBlendCompression(raw);
  if (detected === 'none') {
    return { source: new FlatBlendByteSource(raw), compression: 'none', flatBytes: raw };
  }

  if (detected === 'zstd' && !options.decompressZstd && options.allowBuiltinZstd !== false) {
    const seekTable = parseZstdSeekTable(raw);
    const threshold = options.pagedThresholdBytes ?? PAGED_ZSTD_THRESHOLD_BYTES;
    if (seekTable && seekTable.totalDecompressedSize > threshold) {
      const source = new SeekableZstdByteSource(
        raw,
        seekTable,
        options.pagedCacheBytes ?? DEFAULT_SEEKABLE_CACHE_BYTES,
      );
      options.onProgress?.(1);
      return { source, compression: 'zstd', flatBytes: new Uint8Array(0) };
    }
  }

  const { bytes, compression } = await decompressBlendAsync(raw, options);
  return { source: new FlatBlendByteSource(bytes), compression, flatBytes: bytes };
}

/**
 * Synchronous `.blend` decompressor (supports Uncompressed, Gzip via `fflate`, and Zstandard
 * via seekable-accelerated `fzstd` or synchronous hook).
 */
export function decompressBlend(
  input: ArrayBuffer | Uint8Array,
  options: DecompressOptions = {},
): DecompressResult {
  const raw = toUint8Array(input);
  if (raw.byteLength < 12) {
    throw new PlugBlendFormatError(
      'INVALID_INPUT',
      `Invalid .blend file: expected at least 12 bytes, received ${raw.byteLength} bytes.`,
      { hint: 'Ensure the full .blend binary was read before invoking PlugBlend.' },
    );
  }

  const detected = detectBlendCompression(raw);

  if (detected === 'none') {
    return { bytes: raw, compression: 'none' };
  }

  if (detected === 'gzip') {
    try {
      if (options.decompressGzip) {
        const result = options.decompressGzip(raw);
        if (result instanceof Promise) {
          throw new PlugBlendCompressionError(
            'DECOMPRESSION_FAILED',
            'gzip',
            'Async decompressGzip hook cannot be used with synchronous parseBlendFile().',
            { hint: 'Use async parseBlend() instead of synchronous parseBlendFile().' },
          );
        }
        return { bytes: result, compression: 'gzip' };
      }
      return { bytes: gunzipSync(raw), compression: 'gzip' };
    } catch (err) {
      if (err instanceof PlugBlendCompressionError) throw err;
      throw new PlugBlendCompressionError(
        'DECOMPRESSION_FAILED',
        'gzip',
        `Failed to decompress Gzip-compressed .blend payload: ${err instanceof Error ? err.message : String(err)}`,
        { hint: 'The Gzip stream may be truncated or corrupted.', cause: err },
      );
    }
  }

  if (detected === 'zstd') {
    if (options.decompressZstd) {
      try {
        const result = options.decompressZstd(raw);
        if (result instanceof Promise) {
          throw new PlugBlendCompressionError(
            'DECOMPRESSION_FAILED',
            'zstd',
            'Async decompressZstd hook cannot be used with synchronous parseBlendFile().',
            { hint: 'Use async parseBlend() instead of synchronous parseBlendFile().' },
          );
        }
        return { bytes: result, compression: 'zstd' };
      } catch (err) {
        if (err instanceof PlugBlendCompressionError) throw err;
        throw new PlugBlendCompressionError(
          'DECOMPRESSION_FAILED',
          'zstd',
          `Custom Zstd decompressor failed: ${err instanceof Error ? err.message : String(err)}`,
          { cause: err },
        );
      }
    }

    if (options.allowBuiltinZstd === false) {
      throw new PlugBlendCompressionError(
        'UNSUPPORTED_COMPRESSION',
        'zstd',
        'Zstandard-compressed .blend detected (28 B5 2F FD), and built-in Zstd decompression is disabled.',
        {
          hint: 'Pass options.decompressZstd, set allowBuiltinZstd: true, or uncheck "Compress" when saving in Blender.',
        },
      );
    }

    try {
      return { bytes: decompressZstdFastSync(raw, options.onProgress), compression: 'zstd' };
    } catch (err) {
      throw new PlugBlendCompressionError(
        'DECOMPRESSION_FAILED',
        'zstd',
        `Failed to decompress Zstandard .blend payload: ${err instanceof Error ? err.message : String(err)}`,
        {
          hint: 'Verify the file is not truncated, or supply a custom options.decompressZstd decoder.',
          cause: err,
        },
      );
    }
  }

  throw buildUnknownMagicError(raw);
}

/**
 * Async `.blend` decompressor (supports native `DecompressionStream('gzip')`, seekable-accelerated
 * Zstd decompression, and async pluggable hooks).
 */
export async function decompressBlendAsync(
  input: ArrayBuffer | Uint8Array,
  options: DecompressOptions = {},
): Promise<DecompressResult> {
  const raw = toUint8Array(input);
  if (raw.byteLength < 12) {
    throw new PlugBlendFormatError(
      'INVALID_INPUT',
      `Invalid .blend file: expected at least 12 bytes, received ${raw.byteLength} bytes.`,
      { hint: 'Ensure the full .blend binary was read before invoking PlugBlend.' },
    );
  }

  const detected = detectBlendCompression(raw);

  if (detected === 'none') {
    return { bytes: raw, compression: 'none' };
  }

  if (detected === 'gzip') {
    try {
      const bytes = options.decompressGzip
        ? await options.decompressGzip(raw)
        : await gunzipNativeStream(raw);
      return { bytes, compression: 'gzip' };
    } catch (err) {
      throw new PlugBlendCompressionError(
        'DECOMPRESSION_FAILED',
        'gzip',
        `Failed to decompress Gzip-compressed .blend payload: ${err instanceof Error ? err.message : String(err)}`,
        { hint: 'The Gzip stream may be truncated or corrupted.', cause: err },
      );
    }
  }

  if (detected === 'zstd') {
    if (options.decompressZstd) {
      try {
        const bytes = await options.decompressZstd(raw);
        return { bytes, compression: 'zstd' };
      } catch (err) {
        throw new PlugBlendCompressionError(
          'DECOMPRESSION_FAILED',
          'zstd',
          `Custom Zstd decompressor failed: ${err instanceof Error ? err.message : String(err)}`,
          { cause: err },
        );
      }
    }

    if (options.allowBuiltinZstd === false) {
      throw new PlugBlendCompressionError(
        'UNSUPPORTED_COMPRESSION',
        'zstd',
        'Zstandard-compressed .blend detected (28 B5 2F FD), and built-in Zstd decompression is disabled.',
        {
          hint: 'Provide options.decompressZstd, enable allowBuiltinZstd: true, or save uncompressed in Blender.',
        },
      );
    }

    try {
      return { bytes: decompressZstdFastSync(raw, options.onProgress), compression: 'zstd' };
    } catch (err) {
      throw new PlugBlendCompressionError(
        'DECOMPRESSION_FAILED',
        'zstd',
        `Failed to decompress Zstandard .blend payload: ${err instanceof Error ? err.message : String(err)}`,
        {
          hint: 'Verify the file is not truncated, or supply a custom options.decompressZstd decoder.',
          cause: err,
        },
      );
    }
  }

  throw buildUnknownMagicError(raw);
}
