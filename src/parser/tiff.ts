/**
 * @module parser/tiff
 * Pure TypeScript, zero-Three.js baseline TIFF decoder supporting uncompressed (1),
 * PackBits (32773), and Deflate/Zlib (8 / 32946) stripped/tiled TIFF images with
 * 8-bit, 16-bit, or 32-bit float samples and built-in downsampling to keep large
 * studio textures (48MB-192MB .tif packed in .blend files) lightweight in WebGL.
 */
import { inflateSync } from 'fflate';

export interface DecodedRgbaImage {
  width: number;
  height: number;
  data: Uint8Array;
}

const TAG_IMAGE_WIDTH = 256;
const TAG_IMAGE_LENGTH = 257;
const TAG_BITS_PER_SAMPLE = 258;
const TAG_COMPRESSION = 259;
const TAG_PHOTOMETRIC = 262;
const TAG_STRIP_OFFSETS = 273;
const TAG_SAMPLES_PER_PIXEL = 277;
const TAG_ROWS_PER_STRIP = 278;
const TAG_STRIP_BYTE_COUNTS = 279;
const TAG_PLANAR_CONFIG = 284;
const TAG_PREDICTOR = 317;
const TAG_TILE_WIDTH = 322;
const TAG_TILE_LENGTH = 323;
const TAG_TILE_OFFSETS = 324;
const TAG_TILE_BYTE_COUNTS = 325;
const TAG_SAMPLE_FORMAT = 339;

function unpackPackBits(src: Uint8Array, expectedLen: number): Uint8Array {
  const out = new Uint8Array(expectedLen);
  let si = 0;
  let di = 0;
  while (si < src.length && di < expectedLen) {
    const n = src[si] > 127 ? src[si] - 256 : src[si];
    si++;
    if (n >= 0 && n <= 127) {
      const count = Math.min(n + 1, src.length - si, expectedLen - di);
      out.set(src.subarray(si, si + count), di);
      si += count;
      di += count;
    } else if (n >= -127 && n <= -1) {
      const val = src[si++] ?? 0;
      const count = Math.min(-n + 1, expectedLen - di);
      out.fill(val, di, di + count);
      di += count;
    }
  }
  return out;
}

function undoHorizontalPredictor(
  buf: Uint8Array,
  rowCount: number,
  width: number,
  spp: number,
  bps: number,
): void {
  if (bps === 8) {
    const stride = width * spp;
    for (let r = 0; r < rowCount; r++) {
      const rowOff = r * stride;
      for (let i = spp; i < stride && rowOff + i < buf.length; i++) {
        buf[rowOff + i] = (buf[rowOff + i] + buf[rowOff + i - spp]) & 0xff;
      }
    }
  } else if (bps === 16) {
    const stride = width * spp * 2;
    for (let r = 0; r < rowCount; r++) {
      const rowOff = r * stride;
      for (let x = 1; x < width; x++) {
        for (let c = 0; c < spp; c++) {
          const cur = rowOff + (x * spp + c) * 2;
          const prev = cur - spp * 2;
          if (cur + 1 >= buf.length) break;
          const v = (buf[cur] | (buf[cur + 1] << 8)) + (buf[prev] | (buf[prev + 1] << 8));
          buf[cur] = v & 0xff;
          buf[cur + 1] = (v >> 8) & 0xff;
        }
      }
    }
  }
}

/**
 * Decodes a TIFF buffer into an RGBA8 `Uint8Array`, automatically downsampling via
 * stride sampling when dimensions exceed `maxDimension` (default 2048).
 * Returns `null` if the TIFF uses an unsupported exotic compression (e.g. JPEG/LZW-only).
 */
export function decodeTiffRgba(bytes: Uint8Array, maxDimension = 2048): DecodedRgbaImage | null {
  if (bytes.byteLength < 16) return null;
  const b0 = bytes[0];
  const b1 = bytes[1];
  const le = b0 === 0x49 && b1 === 0x49;
  const be = b0 === 0x4d && b1 === 0x4d;
  if (!le && !be) return null;

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = view.getUint16(2, le);
  if (magic !== 42) return null; // Classic TIFF (BigTIFF 43 unsupported for now)

  const ifdOffset = view.getUint32(4, le);
  if (ifdOffset < 8 || ifdOffset + 2 > bytes.byteLength) return null;

  const entryCount = view.getUint16(ifdOffset, le);
  const tags = new Map<number, number[]>();

  const readValues = (type: number, count: number, valOff: number): number[] => {
    const typeSizes: Record<number, number> = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 11: 4, 12: 8 };
    const elemSize = typeSizes[type] ?? 1;
    const totalBytes = elemSize * count;
    const dataOff = totalBytes <= 4 ? valOff : view.getUint32(valOff, le);
    if (dataOff + totalBytes > bytes.byteLength) return [];
    const safeCount = Math.min(count, 65536);
    const out: number[] = new Array(safeCount);
    for (let i = 0; i < safeCount; i++) {
      const o = dataOff + i * elemSize;
      switch (type) {
        case 1:
        case 7:
          out[i] = bytes[o];
          break;
        case 3:
          out[i] = view.getUint16(o, le);
          break;
        case 4:
          out[i] = view.getUint32(o, le);
          break;
        case 8:
          out[i] = view.getInt16(o, le);
          break;
        case 9:
          out[i] = view.getInt32(o, le);
          break;
        case 11:
          out[i] = view.getFloat32(o, le);
          break;
        default:
          out[i] = bytes[o];
          break;
      }
    }
    return out;
  };

  for (let i = 0; i < entryCount; i++) {
    const eOff = ifdOffset + 2 + i * 12;
    if (eOff + 12 > bytes.byteLength) break;
    const tag = view.getUint16(eOff, le);
    const type = view.getUint16(eOff + 2, le);
    const count = view.getUint32(eOff + 4, le);
    tags.set(tag, readValues(type, count, eOff + 8));
  }

  const width = tags.get(TAG_IMAGE_WIDTH)?.[0] ?? 0;
  const height = tags.get(TAG_IMAGE_LENGTH)?.[0] ?? 0;
  if (width <= 0 || height <= 0 || width > 32768 || height > 32768) return null;

  const compression = tags.get(TAG_COMPRESSION)?.[0] ?? 1;
  const spp = tags.get(TAG_SAMPLES_PER_PIXEL)?.[0] ?? 1;
  const bpsArr = tags.get(TAG_BITS_PER_SAMPLE) ?? [8];
  const bps = bpsArr[0] ?? 8;
  const planar = tags.get(TAG_PLANAR_CONFIG)?.[0] ?? 1;
  const predictor = tags.get(TAG_PREDICTOR)?.[0] ?? 1;
  const photometric = tags.get(TAG_PHOTOMETRIC)?.[0] ?? 2;
  const sampleFormat = tags.get(TAG_SAMPLE_FORMAT)?.[0] ?? 1; // 1=uint, 3=float

  if (planar !== 1) return null;
  if (bps !== 8 && bps !== 16 && bps !== 32) return null;
  if (compression !== 1 && compression !== 8 && compression !== 32946 && compression !== 32773) {
    return null;
  }

  const step = Math.max(1, Math.ceil(Math.max(width, height) / Math.max(64, maxDimension)));
  const outW = Math.max(1, Math.ceil(width / step));
  const outH = Math.max(1, Math.ceil(height / step));
  const out = new Uint8Array(outW * outH * 4);
  const bytesPerSample = bps >> 3;
  const pixelBytes = spp * bytesPerSample;

  const sampleToByte = (dv: DataView, off: number): number => {
    if (bps === 8) return dv.getUint8(off);
    if (bps === 16) return dv.getUint16(off, le) >> 8;
    if (bps === 32 && sampleFormat === 3) {
      const f = dv.getFloat32(off, le);
      return Math.max(0, Math.min(255, Math.round(f * 255)));
    }
    return dv.getUint32(off, le) >>> 24;
  };

  const writePixel = (dstIdx: number, dv: DataView, srcOff: number) => {
    if (spp === 1) {
      let g = sampleToByte(dv, srcOff);
      if (photometric === 0) g = 255 - g;
      out[dstIdx] = g;
      out[dstIdx + 1] = g;
      out[dstIdx + 2] = g;
      out[dstIdx + 3] = 255;
    } else if (spp === 2) {
      const g = sampleToByte(dv, srcOff);
      const a = sampleToByte(dv, srcOff + bytesPerSample);
      out[dstIdx] = g;
      out[dstIdx + 1] = g;
      out[dstIdx + 2] = g;
      out[dstIdx + 3] = a;
    } else {
      out[dstIdx] = sampleToByte(dv, srcOff);
      out[dstIdx + 1] = sampleToByte(dv, srcOff + bytesPerSample);
      out[dstIdx + 2] = sampleToByte(dv, srcOff + bytesPerSample * 2);
      out[dstIdx + 3] = spp >= 4 ? sampleToByte(dv, srcOff + bytesPerSample * 3) : 255;
    }
  };

  const decodeChunk = (rawChunk: Uint8Array, expectedBytes: number): Uint8Array | null => {
    if (compression === 1) return rawChunk;
    if (compression === 32773) return unpackPackBits(rawChunk, expectedBytes);
    if (compression === 8 || compression === 32946) {
      try {
        return inflateSync(rawChunk);
      } catch {
        return null;
      }
    }
    return null;
  };

  const stripOffsets = tags.get(TAG_STRIP_OFFSETS);
  const stripCounts = tags.get(TAG_STRIP_BYTE_COUNTS);
  if (stripOffsets && stripOffsets.length > 0) {
    const rowsPerStrip = tags.get(TAG_ROWS_PER_STRIP)?.[0] ?? height;
    const rowBytes = width * pixelBytes;

    for (let s = 0; s < stripOffsets.length; s++) {
      const yStart = s * rowsPerStrip;
      if (yStart >= height) break;
      const stripRows = Math.min(rowsPerStrip, height - yStart);
      const off = stripOffsets[s];
      const count = stripCounts?.[s] ?? stripRows * rowBytes;
      if (off + count > bytes.byteLength) continue;

      // Skip strips that contain zero sampled rows when downscaling!
      const firstHitOffset = (step - (yStart % step)) % step;
      if (firstHitOffset >= stripRows) continue;

      const rawStrip = bytes.subarray(off, off + count);
      const decoded = decodeChunk(rawStrip, stripRows * rowBytes);
      if (!decoded) return null;

      if (predictor === 2 && (bps === 8 || bps === 16)) {
        const copy = decoded === rawStrip ? decoded.slice() : decoded;
        undoHorizontalPredictor(copy, stripRows, width, spp, bps);
        const dv = new DataView(copy.buffer, copy.byteOffset, copy.byteLength);
        for (let ry = firstHitOffset; ry < stripRows; ry += step) {
          const dy = Math.floor((yStart + ry) / step);
          if (dy >= outH) break;
          const rowOff = ry * rowBytes;
          for (let dx = 0; dx < outW; dx++) {
            const sx = Math.min(width - 1, dx * step);
            const srcOff = rowOff + sx * pixelBytes;
            if (srcOff + pixelBytes > copy.byteLength) break;
            writePixel((dy * outW + dx) * 4, dv, srcOff);
          }
        }
      } else {
        const dv = new DataView(decoded.buffer, decoded.byteOffset, decoded.byteLength);
        for (let ry = firstHitOffset; ry < stripRows; ry += step) {
          const dy = Math.floor((yStart + ry) / step);
          if (dy >= outH) break;
          const rowOff = ry * rowBytes;
          for (let dx = 0; dx < outW; dx++) {
            const sx = Math.min(width - 1, dx * step);
            const srcOff = rowOff + sx * pixelBytes;
            if (srcOff + pixelBytes > decoded.byteLength) break;
            writePixel((dy * outW + dx) * 4, dv, srcOff);
          }
        }
      }
    }
    return { width: outW, height: outH, data: out };
  }

  // Tiled TIFF fallback
  const tileOffsets = tags.get(TAG_TILE_OFFSETS);
  const tileCounts = tags.get(TAG_TILE_BYTE_COUNTS);
  const tileW = tags.get(TAG_TILE_WIDTH)?.[0] ?? 0;
  const tileH = tags.get(TAG_TILE_LENGTH)?.[0] ?? 0;
  if (tileOffsets && tileW > 0 && tileH > 0) {
    const tilesAcross = Math.ceil(width / tileW);
    const tileRowBytes = tileW * pixelBytes;
    for (let t = 0; t < tileOffsets.length; t++) {
      const tx = (t % tilesAcross) * tileW;
      const ty = Math.floor(t / tilesAcross) * tileH;
      if (ty >= height) break;
      const off = tileOffsets[t];
      const cnt = tileCounts?.[t] ?? tileRowBytes * tileH;
      if (off + cnt > bytes.byteLength) continue;
      const rawTile = bytes.subarray(off, off + cnt);
      const decoded = decodeChunk(rawTile, tileRowBytes * tileH);
      if (!decoded) return null;
      const buf = predictor === 2 ? (decoded === rawTile ? decoded.slice() : decoded) : decoded;
      if (predictor === 2 && (bps === 8 || bps === 16)) {
        undoHorizontalPredictor(buf, tileH, tileW, spp, bps);
      }
      const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
      for (let ry = 0; ry < tileH && ty + ry < height; ry++) {
        if ((ty + ry) % step !== 0) continue;
        const dy = Math.floor((ty + ry) / step);
        if (dy >= outH) break;
        for (let rx = 0; rx < tileW && tx + rx < width; rx++) {
          if ((tx + rx) % step !== 0) continue;
          const dx = Math.floor((tx + rx) / step);
          if (dx >= outW) break;
          const srcOff = ry * tileRowBytes + rx * pixelBytes;
          if (srcOff + pixelBytes > buf.byteLength) break;
          writePixel((dy * outW + dx) * 4, dv, srcOff);
        }
      }
    }
    return { width: outW, height: outH, data: out };
  }

  return null;
}
