import { readBlockStruct, readPointerStruct, resolveBlock } from './sdna.js';
import type { BlendFile, BlendImageData, BlendWarning } from '../core/types.js';

export type ExternalAssetResolver = (
  blenderPath: string,
  imageName: string,
) => Promise<Uint8Array | null> | Uint8Array | null;

export function detectImageMimeType(bytes: Uint8Array): { mimeType: string | null; isHdr: boolean } {
  if (bytes.byteLength < 4) return { mimeType: null, isHdr: false };
  // PNG: 89 50 4E 47
  if (bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47) {
    return { mimeType: 'image/png', isHdr: false };
  }
  // JPEG: FF D8 FF
  if (bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
    return { mimeType: 'image/jpeg', isHdr: false };
  }
  // WebP: RIFF....WEBP
  if (
    bytes.byteLength >= 12 &&
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x46 &&
    bytes[8] === 0x57 &&
    bytes[9] === 0x45 &&
    bytes[10] === 0x42 &&
    bytes[11] === 0x50
  ) {
    return { mimeType: 'image/webp', isHdr: false };
  }
  // TIFF: II*\0 (little-endian) or MM\0* (big-endian)
  if (
    (bytes[0] === 0x49 && bytes[1] === 0x49 && bytes[2] === 0x2a && bytes[3] === 0x00) ||
    (bytes[0] === 0x4d && bytes[1] === 0x4d && bytes[2] === 0x00 && bytes[3] === 0x2a)
  ) {
    return { mimeType: 'image/tiff', isHdr: false };
  }
  // Radiance HDR: "#?"
  if (bytes[0] === 0x23 && bytes[1] === 0x3f) {
    return { mimeType: 'image/vnd.radiance', isHdr: true };
  }
  // OpenEXR: 76 2F 31 01
  if (bytes[0] === 0x76 && bytes[1] === 0x2f && bytes[2] === 0x31 && bytes[3] === 0x01) {
    return { mimeType: 'image/x-exr', isHdr: true };
  }
  // GIF
  if (bytes[0] === 0x47 && bytes[1] === 0x49 && bytes[2] === 0x46) {
    return { mimeType: 'image/gif', isHdr: false };
  }
  // BMP
  if (bytes[0] === 0x42 && bytes[1] === 0x4d) {
    return { mimeType: 'image/bmp', isHdr: false };
  }
  return { mimeType: null, isHdr: false };
}

/**
 * Extracts `IM` (Image) blocks, unpacking embedded `PackedFile` / `ImagePackedFile` payloads
 * through `file.source` (compatible with paged multi-GB Seekable Zstd `.blend` files!),
 * supporting PNG, JPEG, WebP, GIF, BMP, TIFF, HDR, and OpenEXR.
 *
 * When `skipPayloadsFor` or `allowedPayloadAddrs` is provided, unreferenced huge packed
 * images keep their metadata without decompressing 100MB+ unused textures!
 */
export async function extractImages(
  file: BlendFile,
  warnings: BlendWarning[],
  resolveExternalAsset?: ExternalAssetResolver,
  allowedPayloadAddrs?: Set<bigint>,
): Promise<Map<bigint, BlendImageData>> {
  const images = new Map<bigint, BlendImageData>();
  const imageBlocks = file.blocksByCode.get('IM') ?? [];

  for (const block of imageBlocks) {
    const im = readBlockStruct(file, block);
    if (!im) continue;

    const name = im.idName(true) || `Image_${block.oldAddress.toString(16)}`;
    const filepath = im.string('name') || im.string('filepath');
    const colorspace = im.sub('colorspace_settings')?.string('name') || 'sRGB';
    const lowerPath = filepath.toLowerCase();
    let isHdr = lowerPath.endsWith('.hdr') || lowerPath.endsWith('.exr');

    const packedEntries: Array<{ addr: bigint; tileNumber: number }> = [];
    const directPf = im.ptr('packedfile');
    if (directPf !== 0n) packedEntries.push({ addr: directPf, tileNumber: 1001 });

    if (im.has('packedfiles')) {
      const pfEntries = im.listBase('packedfiles', 'ImagePackedFile');
      for (const entry of pfEntries) {
        const pfPtr = entry.ptr('packedfile');
        if (pfPtr !== 0n) {
          const tileNum = entry.int('tile_number', 1001) || 1001;
          packedEntries.push({ addr: pfPtr, tileNumber: tileNum });
        }
      }
    }

    const shouldLoadPayload =
      !allowedPayloadAddrs || allowedPayloadAddrs.has(block.oldAddress);

    let packed = false;
    let payload: Uint8Array | null = null;
    let mimeType: string | null = null;
    const udimTiles: Array<{ tileNumber: number; bytes: Uint8Array; mimeType: string }> = [];
    const seenTileNums = new Set<number>();

    for (const entry of packedEntries) {
      if (seenTileNums.has(entry.tileNumber)) continue;
      const pf = readPointerStruct(file, entry.addr, 'PackedFile', im.ownerAddress);
      if (!pf) continue;
      const size = pf.int('size', 0);
      const dataAddr = pf.ptr('data');
      const dataBlock = dataAddr !== 0n ? resolveBlock(file, dataAddr, im.ownerAddress) : undefined;
      if (dataBlock && size > 0) {
        const actualSize = Math.min(size, dataBlock.size);
        packed = true;
        // Peek only the first 16 bytes first so unsupported/unreferenced huge textures don't decompress 200MB!
        const headerBytes = file.source.readBytes(dataBlock.dataOffset, Math.min(16, actualSize));
        const detected = detectImageMimeType(headerBytes);
        if (detected.mimeType) {
          seenTileNums.add(entry.tileNumber);
          if (!mimeType) mimeType = detected.mimeType;
          isHdr = isHdr || detected.isHdr;
          if (shouldLoadPayload) {
            // Copy out cleanly when paged so LRU frame eviction never invalidates payload
            const rawSlice = file.source.readBytes(dataBlock.dataOffset, actualSize);
            const tileBytes = file.source.isPaged ? rawSlice.slice() : rawSlice;
            if (!payload || entry.tileNumber === 1001) {
              payload = tileBytes;
              mimeType = detected.mimeType;
            }
            udimTiles.push({
              tileNumber: entry.tileNumber,
              bytes: tileBytes,
              mimeType: detected.mimeType,
            });
          }
        } else if (!mimeType) {
          warnings.push({
            code: 'IMAGE_FORMAT_UNSUPPORTED',
            message: `Packed image "${name}" (${filepath}) uses an unrecognized image container and was skipped.`,
            imagePath: filepath,
          });
        }
        // Only continue extracting additional entries when multiple packed tiles exist (UDIM)
        if (packedEntries.length <= 1) break;
      }
    }
    if (udimTiles.length > 1) {
      udimTiles.sort((a, b) => a.tileNumber - b.tileNumber);
    }

    if (!payload && shouldLoadPayload && filepath && resolveExternalAsset) {
      try {
        const resolved = await resolveExternalAsset(filepath, name);
        if (resolved && resolved.byteLength > 0) {
          const detected = detectImageMimeType(resolved);
          if (detected.mimeType) {
            payload = resolved;
            mimeType = detected.mimeType;
            isHdr = isHdr || detected.isHdr;
          } else {
            warnings.push({
              code: 'IMAGE_FORMAT_UNSUPPORTED',
              message: `Resolved external image "${name}" (${filepath}) is not a supported image format.`,
              imagePath: filepath,
            });
          }
        }
      } catch {
        // Ignore resolution failures; handled downstream as missing external texture if referenced
      }
    }

    images.set(block.oldAddress, {
      name,
      address: block.oldAddress,
      filepath,
      packed,
      mimeType,
      colorspace,
      isHdr,
      bytes: payload,
      ...(udimTiles.length > 1 ? { udimTiles } : {}),
    });
  }

  return images;
}
