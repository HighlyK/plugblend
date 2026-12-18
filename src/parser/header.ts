/**
 * @module parser/header
 * Parses and validates both legacy 12-byte `.blend` headers (Blender 2.x–4.x)
 * and modern 17-byte `.blend` headers (Blender 5.0+ with `LargeBHead8`), throwing
 * actionable `PlugBlendHeaderError` diagnostics on unsupported versions or corruption.
 */
import type { BlendCompression, BlendHeader } from '../core/types.js';
import { formatHexPreview, readAscii } from '../utils/binary.js';
import { PlugBlendHeaderError } from '../utils/errors.js';

const MAX_SUPPORTED_MODERN_FORMAT_VERSION = 1;

/**
 * Parses and validates the `.blend` binary header after decompression.
 */
export function parseBlendHeader(
  bytes: Uint8Array,
  compression: BlendCompression,
): BlendHeader {
  if (bytes.byteLength < 12) {
    throw new PlugBlendHeaderError(
      'INVALID_HEADER',
      `Truncated .blend header: expected at least 12 bytes, got ${bytes.byteLength}.`,
      { magicHex: formatHexPreview(bytes, 12) },
    );
  }

  const magic = readAscii(bytes, 0, 7);
  if (magic !== 'BLENDER') {
    throw new PlugBlendHeaderError(
      'INVALID_HEADER',
      `Invalid .blend magic after decompression: "${magic}".`,
      {
        magicHex: formatHexPreview(bytes, 12),
        hint: 'The decompressed stream does not start with the ASCII "BLENDER" signature.',
      },
    );
  }

  const b7 = bytes[7];
  // Legacy 12-byte header (Blender 1.x–4.x): BLENDER[_|-][v|V][3-digit version]
  if (b7 === 0x5f /* '_' */ || b7 === 0x2d /* '-' */) {
    const pointerSize: 4 | 8 = b7 === 0x5f ? 4 : 8;
    const endianChar = bytes[8];
    if (endianChar !== 0x76 /* 'v' */ && endianChar !== 0x56 /* 'V' */) {
      throw new PlugBlendHeaderError(
        'INVALID_HEADER',
        `Invalid legacy .blend endianness flag: 0x${endianChar.toString(16)}.`,
        {
          magicHex: formatHexPreview(bytes, 12),
          hint: 'Expected "v" (little-endian) or "V" (big-endian) at byte offset 8.',
        },
      );
    }
    const endianness: 'little' | 'big' = endianChar === 0x76 ? 'little' : 'big';
    const version = readAscii(bytes, 9, 3);
    const versionNumber = Number.parseInt(version, 10);
    if (!Number.isFinite(versionNumber)) {
      throw new PlugBlendHeaderError(
        'INVALID_HEADER',
        `Invalid legacy .blend version field: "${version}".`,
        { magicHex: formatHexPreview(bytes, 12) },
      );
    }

    return {
      format: 'legacy',
      headerSize: 12,
      pointerSize,
      endianness,
      formatVersion: 0,
      version,
      versionNumber,
      isLargeBHead: false,
      compression,
    };
  }

  // Modern Blender 5.0+ header: BLENDER[2-digit headerSize][ptr][2-digit formatVersion][endian][4-digit version]
  if (bytes.byteLength < 17) {
    throw new PlugBlendHeaderError(
      'INVALID_HEADER',
      `Truncated modern .blend header: expected at least 17 bytes, got ${bytes.byteLength}.`,
      { magicHex: formatHexPreview(bytes, 17) },
    );
  }

  const headerSizeStr = readAscii(bytes, 7, 2);
  const headerSize = Number.parseInt(headerSizeStr, 10);
  if (!Number.isFinite(headerSize) || headerSize < 17 || headerSize > bytes.byteLength) {
    throw new PlugBlendHeaderError(
      'UNSUPPORTED_VERSION',
      `Invalid or unsupported modern .blend header size "${headerSizeStr}".`,
      {
        magicHex: formatHexPreview(bytes, 17),
        hint: 'This file may use a newer or unrecognized Blender binary header layout.',
      },
    );
  }

  const ptrChar = bytes[9];
  if (ptrChar !== 0x5f /* '_' */ && ptrChar !== 0x2d /* '-' */) {
    throw new PlugBlendHeaderError(
      'INVALID_HEADER',
      `Invalid modern .blend pointer size flag: 0x${ptrChar.toString(16)}.`,
      { magicHex: formatHexPreview(bytes, 17) },
    );
  }
  const pointerSize: 4 | 8 = ptrChar === 0x5f ? 4 : 8;

  const formatVersionStr = readAscii(bytes, 10, 2);
  const formatVersion = Number.parseInt(formatVersionStr, 10);
  if (!Number.isFinite(formatVersion)) {
    throw new PlugBlendHeaderError(
      'INVALID_HEADER',
      `Invalid modern .blend format version "${formatVersionStr}".`,
      { magicHex: formatHexPreview(bytes, 17) },
    );
  }
  if (formatVersion > MAX_SUPPORTED_MODERN_FORMAT_VERSION) {
    throw new PlugBlendHeaderError(
      'UNSUPPORTED_VERSION',
      `Unsupported Blender binary format version ${formatVersion} (max supported: ${MAX_SUPPORTED_MODERN_FORMAT_VERSION}).`,
      {
        formatVersion,
        magicHex: formatHexPreview(bytes, 17),
        hint: 'Update PlugBlend or re-save the file from Blender 4.x / 5.0.',
      },
    );
  }

  const endianChar = bytes[12];
  if (endianChar !== 0x76 /* 'v' */ && endianChar !== 0x56 /* 'V' */) {
    throw new PlugBlendHeaderError(
      'INVALID_HEADER',
      `Invalid modern .blend endianness flag: 0x${endianChar.toString(16)}.`,
      { magicHex: formatHexPreview(bytes, 17) },
    );
  }
  const endianness: 'little' | 'big' = endianChar === 0x56 ? 'big' : 'little';
  const version = readAscii(bytes, 13, 4);
  const versionNumber = Number.parseInt(version, 10) || 0;

  return {
    format: 'modern',
    headerSize,
    pointerSize,
    endianness,
    formatVersion,
    version,
    versionNumber,
    isLargeBHead: formatVersion >= 1,
    compression,
  };
}
