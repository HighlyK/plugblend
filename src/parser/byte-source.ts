/**
 * @module parser/byte-source
 * Random-access binary reader abstraction supporting both contiguous `FlatBlendByteSource`
 * and Blender's Zstandard Seekable Format (`SeekableZstdByteSource`, magic `0x8F92EAB1`).
 *
 * Enables opening multi-hundred-megabyte Zstd `.blend` files (e.g., 321 MB compressed ->
 * 1.73 GB uncompressed across 2,086 independent seekable frames) in browsers and Node.js
 * without ever allocating a multi-gigabyte contiguous `ArrayBuffer` or triggering `fzstd`'s
 * sliding-window `copyWithin` slowdown.
 */
import { decompress as fzstdDecompress } from 'fzstd';

export interface ZstdSeekFrame {
  compressedOffset: number;
  compressedSize: number;
  decompressedOffset: number;
  decompressedSize: number;
}

export interface ZstdSeekTable {
  frames: ZstdSeekFrame[];
  totalCompressedSize: number;
  totalDecompressedSize: number;
  hasChecksums: boolean;
}

/** Threshold above which seekable Zstd `.blend` files stream via paged LRU frame cache (160 MB). */
export const PAGED_ZSTD_THRESHOLD_BYTES = 160 * 1024 * 1024;

/** Default LRU cache budget for paged Seekable Zstd frames (64 MB). */
export const DEFAULT_SEEKABLE_CACHE_BYTES = 64 * 1024 * 1024;

/**
 * Unified random-access byte source for `.blend` files (flat buffer OR paged seekable Zstd).
 */
export interface BlendByteSource {
  readonly byteLength: number;
  readonly isPaged: boolean;
  /** Returns a contiguous `Uint8Array` of length `length` starting at `offset`. */
  readBytes(offset: number, length: number): Uint8Array;
  /** Returns a `{ bytes, view, offset }` handle valid for `[offset, offset + length)`. */
  sliceView(offset: number, length: number): { bytes: Uint8Array; view: DataView; offset: number };
  getInt8(offset: number): number;
  getUint8(offset: number): number;
  getInt16(offset: number, le: boolean): number;
  getUint16(offset: number, le: boolean): number;
  getInt32(offset: number, le: boolean): number;
  getUint32(offset: number, le: boolean): number;
  getBigInt64(offset: number, le: boolean): bigint;
  getBigUint64(offset: number, le: boolean): bigint;
  getFloat32(offset: number, le: boolean): number;
  getFloat64(offset: number, le: boolean): number;
  /** Releases internal frame caches and references. */
  dispose(): void;
}

/**
 * Parses Blender's Zstandard Seekable Format footer skippable frame (`0x8F92EAB1`) at EOF.
 * Returns `null` if the Zstd stream is a single-frame or non-seekable stream.
 */
export function parseZstdSeekTable(raw: Uint8Array): ZstdSeekTable | null {
  const len = raw.byteLength;
  if (len < 17) return null;
  const view = new DataView(raw.buffer, raw.byteOffset, len);

  // Seekable format magic at very end: 0x8F92EAB1 (little-endian)
  const tailMagic = view.getUint32(len - 4, true);
  if (tailMagic !== 0x8f92eab1) return null;

  const descriptor = raw[len - 5];
  // Reserved bits 2..6 must be 0 per Zstd Seekable Format spec
  if ((descriptor & 0x7c) !== 0) return null;
  const hasChecksums = (descriptor & 0x80) !== 0;
  const numFrames = view.getUint32(len - 9, true);
  if (numFrames === 0 || numFrames > 2_000_000) return null;

  const entrySize = hasChecksums ? 12 : 8;
  const tableBytes = numFrames * entrySize;
  const footerSize = tableBytes + 9;
  const skippableHeaderPos = len - footerSize - 8;
  if (skippableHeaderPos < 0) return null;

  // Verify Zstd skippable frame magic (0x184D2A5E for seek table, or 0x184D2A50..5F)
  const skipMagic = view.getUint32(skippableHeaderPos, true);
  if ((skipMagic & 0xfffffff0) !== 0x184d2a50) return null;
  const skipPayloadSize = view.getUint32(skippableHeaderPos + 4, true);
  if (skipPayloadSize !== footerSize) return null;

  const tableStart = skippableHeaderPos + 8;
  const frames: ZstdSeekFrame[] = new Array(numFrames);
  let cOff = 0;
  let dOff = 0;

  for (let i = 0; i < numFrames; i++) {
    const pos = tableStart + i * entrySize;
    const cSize = view.getUint32(pos, true);
    const dSize = view.getUint32(pos + 4, true);
    if (cOff + cSize > skippableHeaderPos) return null;
    frames[i] = {
      compressedOffset: cOff,
      compressedSize: cSize,
      decompressedOffset: dOff,
      decompressedSize: dSize,
    };
    cOff += cSize;
    dOff += dSize;
  }

  return {
    frames,
    totalCompressedSize: cOff,
    totalDecompressedSize: dOff,
    hasChecksums,
  };
}

/**
 * Fast, pre-allocated flat decompression of a Seekable Zstd `.blend` stream.
 * Passing each frame's exact output slice to `fzstd.decompress(in, out)` bypasses `fzstd`'s
 * sliding-window `copyWithin` overhead (10x-30x faster) and eliminates the 2x concat copy.
 */
export function decompressSeekableZstdFlat(
  raw: Uint8Array,
  table: ZstdSeekTable,
  onFrameProgress?: (ratio: number) => void,
): Uint8Array {
  const out = new Uint8Array(table.totalDecompressedSize);
  const frames = table.frames;
  const total = frames.length;
  const progressStep = Math.max(1, Math.floor(total / 25));

  for (let i = 0; i < total; i++) {
    const f = frames[i];
    if (f.decompressedSize === 0) continue;
    const src = raw.subarray(f.compressedOffset, f.compressedOffset + f.compressedSize);
    const dst = out.subarray(f.decompressedOffset, f.decompressedOffset + f.decompressedSize);
    fzstdDecompress(src, dst);
    if (onFrameProgress && (i % progressStep === 0 || i === total - 1)) {
      onFrameProgress((i + 1) / total);
    }
  }
  return out;
}

/**
 * Zero-overhead contiguous `Uint8Array` implementation of `BlendByteSource`.
 */
export class FlatBlendByteSource implements BlendByteSource {
  readonly bytes: Uint8Array;
  readonly view: DataView;
  readonly byteLength: number;
  readonly isPaged = false;

  constructor(bytes: Uint8Array) {
    this.bytes = bytes;
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    this.byteLength = bytes.byteLength;
  }

  readBytes(offset: number, length: number): Uint8Array {
    return this.bytes.subarray(offset, offset + length);
  }

  sliceView(offset: number, _length: number): { bytes: Uint8Array; view: DataView; offset: number } {
    return { bytes: this.bytes, view: this.view, offset };
  }

  getInt8(offset: number): number {
    return this.view.getInt8(offset);
  }
  getUint8(offset: number): number {
    return this.bytes[offset];
  }
  getInt16(offset: number, le: boolean): number {
    return this.view.getInt16(offset, le);
  }
  getUint16(offset: number, le: boolean): number {
    return this.view.getUint16(offset, le);
  }
  getInt32(offset: number, le: boolean): number {
    return this.view.getInt32(offset, le);
  }
  getUint32(offset: number, le: boolean): number {
    return this.view.getUint32(offset, le);
  }
  getBigInt64(offset: number, le: boolean): bigint {
    return this.view.getBigInt64(offset, le);
  }
  getBigUint64(offset: number, le: boolean): bigint {
    return this.view.getBigUint64(offset, le);
  }
  getFloat32(offset: number, le: boolean): number {
    return this.view.getFloat32(offset, le);
  }
  getFloat64(offset: number, le: boolean): number {
    return this.view.getFloat64(offset, le);
  }

  dispose(): void {
    // Nothing owned beyond the caller's Uint8Array
  }
}

interface CachedFrame {
  bytes: Uint8Array;
  view: DataView;
  start: number;
  end: number;
}

/**
 * Virtual random-access `BlendByteSource` backed directly by a Seekable Zstd `.blend`
 * binary and a byte-budgeted LRU frame cache. Never allocates the full decompressed file
 * in RAM, enabling 300MB–1GB+ compressed (1.5GB–4GB+ uncompressed) `.blend` files to parse
 * cleanly inside a browser Web Worker.
 */
export class SeekableZstdByteSource implements BlendByteSource {
  private raw: Uint8Array | null;
  private readonly frames: ZstdSeekFrame[];
  readonly byteLength: number;
  readonly isPaged = true;
  private readonly maxCacheBytes: number;
  private cachedBytes = 0;
  private readonly lru = new Map<number, CachedFrame>();

  // Hot single-frame fast path (avoids binary search & Map lookup on sequential reads)
  private hotStart = -1;
  private hotEnd = -1;
  private hotFrame: CachedFrame | null = null;
  public framesDecompressed = 0;

  constructor(raw: Uint8Array, table: ZstdSeekTable, maxCacheBytes = DEFAULT_SEEKABLE_CACHE_BYTES) {
    this.raw = raw;
    this.frames = table.frames;
    this.byteLength = table.totalDecompressedSize;
    this.maxCacheBytes = Math.max(8 * 1024 * 1024, maxCacheBytes);
  }

  private findFrameIndex(offset: number): number {
    const frames = this.frames;
    let lo = 0;
    let hi = frames.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const f = frames[mid];
      if (offset < f.decompressedOffset) {
        hi = mid - 1;
      } else if (offset >= f.decompressedOffset + f.decompressedSize) {
        lo = mid + 1;
      } else {
        return mid;
      }
    }
    return -1;
  }

  private getFrame(idx: number): CachedFrame {
    const hit = this.lru.get(idx);
    if (hit) {
      // Refresh LRU position
      this.lru.delete(idx);
      this.lru.set(idx, hit);
      this.hotFrame = hit;
      this.hotStart = hit.start;
      this.hotEnd = hit.end;
      return hit;
    }

    if (!this.raw) {
      throw new Error('SeekableZstdByteSource has been disposed.');
    }

    const f = this.frames[idx];
    const bytes = new Uint8Array(f.decompressedSize);
    if (f.decompressedSize > 0) {
      const src = this.raw.subarray(f.compressedOffset, f.compressedOffset + f.compressedSize);
      fzstdDecompress(src, bytes);
    }
    this.framesDecompressed++;

    const entry: CachedFrame = {
      bytes,
      view: new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength),
      start: f.decompressedOffset,
      end: f.decompressedOffset + f.decompressedSize,
    };

    // Evict oldest frames if over budget (keep at least 2 frames)
    while (this.cachedBytes + f.decompressedSize > this.maxCacheBytes && this.lru.size > 2) {
      const oldestKey = this.lru.keys().next().value;
      if (oldestKey === undefined) break;
      const oldest = this.lru.get(oldestKey)!;
      this.lru.delete(oldestKey);
      this.cachedBytes -= oldest.bytes.byteLength;
    }

    this.lru.set(idx, entry);
    this.cachedBytes += f.decompressedSize;
    this.hotFrame = entry;
    this.hotStart = entry.start;
    this.hotEnd = entry.end;
    return entry;
  }

  readBytes(offset: number, length: number): Uint8Array {
    if (length <= 0) return new Uint8Array(0);
    // Hot path: completely inside last accessed frame
    if (this.hotFrame && offset >= this.hotStart && offset + length <= this.hotEnd) {
      const rel = offset - this.hotStart;
      return this.hotFrame.bytes.subarray(rel, rel + length);
    }

    const fIdx = this.findFrameIndex(offset);
    if (fIdx < 0) {
      throw new RangeError(`Offset ${offset} out of range for SeekableZstdByteSource (${this.byteLength})`);
    }
    const first = this.getFrame(fIdx);
    const rel = offset - first.start;
    if (rel + length <= first.bytes.byteLength) {
      return first.bytes.subarray(rel, rel + length);
    }

    // Spans multiple frames: stitch into a compact buffer
    const out = new Uint8Array(length);
    let written = 0;
    let curOff = offset;
    let curIdx = fIdx;
    while (written < length && curIdx < this.frames.length) {
      const frame = curIdx === fIdx ? first : this.getFrame(curIdx);
      const start = curOff - frame.start;
      const take = Math.min(length - written, frame.bytes.byteLength - start);
      if (take > 0) {
        out.set(frame.bytes.subarray(start, start + take), written);
        written += take;
        curOff += take;
      }
      curIdx++;
    }
    return out;
  }

  sliceView(offset: number, length: number): { bytes: Uint8Array; view: DataView; offset: number } {
    if (this.hotFrame && offset >= this.hotStart && offset + length <= this.hotEnd) {
      return {
        bytes: this.hotFrame.bytes,
        view: this.hotFrame.view,
        offset: offset - this.hotStart,
      };
    }

    const fIdx = this.findFrameIndex(offset);
    if (fIdx < 0) {
      throw new RangeError(`Offset ${offset} out of range (${this.byteLength})`);
    }
    const first = this.getFrame(fIdx);
    const rel = offset - first.start;
    if (rel + length <= first.bytes.byteLength) {
      return { bytes: first.bytes, view: first.view, offset: rel };
    }

    const stitched = this.readBytes(offset, length);
    return {
      bytes: stitched,
      view: new DataView(stitched.buffer, stitched.byteOffset, stitched.byteLength),
      offset: 0,
    };
  }

  getInt8(offset: number): number {
    const s = this.sliceView(offset, 1);
    return s.view.getInt8(s.offset);
  }
  getUint8(offset: number): number {
    const s = this.sliceView(offset, 1);
    return s.bytes[s.offset];
  }
  getInt16(offset: number, le: boolean): number {
    const s = this.sliceView(offset, 2);
    return s.view.getInt16(s.offset, le);
  }
  getUint16(offset: number, le: boolean): number {
    const s = this.sliceView(offset, 2);
    return s.view.getUint16(s.offset, le);
  }
  getInt32(offset: number, le: boolean): number {
    const s = this.sliceView(offset, 4);
    return s.view.getInt32(s.offset, le);
  }
  getUint32(offset: number, le: boolean): number {
    const s = this.sliceView(offset, 4);
    return s.view.getUint32(s.offset, le);
  }
  getBigInt64(offset: number, le: boolean): bigint {
    const s = this.sliceView(offset, 8);
    return s.view.getBigInt64(s.offset, le);
  }
  getBigUint64(offset: number, le: boolean): bigint {
    const s = this.sliceView(offset, 8);
    return s.view.getBigUint64(s.offset, le);
  }
  getFloat32(offset: number, le: boolean): number {
    const s = this.sliceView(offset, 4);
    return s.view.getFloat32(s.offset, le);
  }
  getFloat64(offset: number, le: boolean): number {
    const s = this.sliceView(offset, 8);
    return s.view.getFloat64(s.offset, le);
  }

  dispose(): void {
    this.lru.clear();
    this.hotFrame = null;
    this.hotStart = -1;
    this.hotEnd = -1;
    this.cachedBytes = 0;
    this.raw = null;
  }
}
