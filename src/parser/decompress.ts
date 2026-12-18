/**
 * @module parser/decompress
 * Magic-byte detection and decompression for native `.blend` binaries.
 * Supports:
 * - Uncompressed (`BLENDER`)
 * - Gzip (`1F 8B`) via native `DecompressionStream('gzip')` (async) or `fflate` (sync/fallback)
 * - Zstandard (`28 B5 2F FD`) via pluggable `decompressZstd` hook or built-in `fzstd`
 *
 * Throws actionable `PlugBlendCompressionError` / `PlugBlendFormatError` for unknown or
 * unsupported compression schemes instead of letting corrupted buffers produce NaN geometry.
 */
import { gunzipSync } from 'fflate';
import { decompress as fzstdDecompress } from 'fzstd';
import type { BlendCompression, BlendDecompressorHook } from '../core/types.js';
import { formatHexPreview, toUint8Array } from '../utils/binary.js';
import { PlugBlendCompressionError, PlugBlendFormatError } from '../utils/errors.js';

export interface DecompressResult {
  bytes: Uint8Array;
  compression: BlendCompression;
}

export interface DecompressOptions {
  /** Optional custom Zstandard decompressor hook (e.g., WASM or streaming decoder). */
  decompressZstd?: BlendDecompressorHook;
  /** Optional custom Gzip decompressor hook. */
  decompressGzip?: BlendDecompressorHook;
  /** Whether to fall back to the built-in `fzstd` decoder for Zstd `.blend` files (default: true). */
  allowBuiltinZstd?: boolean;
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
  // Friendly hints for common real-world mistakes (HTML 404 page, ZIP archive, GLB binary)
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
    // Fallback cleanly to fflate if a runtime has an incomplete DecompressionStream implementation
    return gunzipSync(raw);
  }
}

/**
 * Synchronous `.blend` decompressor used by `parseBlendFile()` (supports Uncompressed,
 * Gzip via `fflate`, and Zstandard via built-in `fzstd` or synchronous hook).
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
      return { bytes: fzstdDecompress(raw), compression: 'zstd' };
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
 * Async `.blend` decompressor used by `parseBlend()` and the Web Worker.
 * Uses native browser `DecompressionStream('gzip')` when available (with `fflate` fallback)
 * and supports async pluggable `decompressZstd` / `decompressGzip` hooks.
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
      return { bytes: fzstdDecompress(raw), compression: 'zstd' };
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
