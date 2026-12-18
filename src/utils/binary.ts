/**
 * @module utils/binary
 * Low-level binary reading utilities shared across `.blend` header, block, SDNA,
 * and Custom Property extractors.
 */

const utf8Decoder = typeof TextDecoder !== 'undefined' ? new TextDecoder('utf-8', { fatal: false }) : null;

/** Converts an `ArrayBuffer` or `Uint8Array` view into a `Uint8Array` without copying. */
export function toUint8Array(input: ArrayBuffer | Uint8Array): Uint8Array {
  if (input instanceof Uint8Array) return input;
  return new Uint8Array(input);
}

/** Reads an ASCII slice of fixed `length` from `bytes` starting at `start`. */
export function readAscii(bytes: Uint8Array, start: number, length: number): string {
  const end = Math.min(bytes.byteLength, start + length);
  let out = '';
  for (let i = start; i < end; i++) {
    out += String.fromCharCode(bytes[i]);
  }
  return out;
}

/** Reads a null-terminated UTF-8 string up to `maxLength` bytes. */
export function readNullTerminatedUtf8(
  bytes: Uint8Array,
  start: number,
  maxLength: number,
): string {
  const limit = Math.min(bytes.byteLength, start + maxLength);
  let end = start;
  while (end < limit && bytes[end] !== 0) {
    end++;
  }
  if (end <= start) return '';
  const slice = bytes.subarray(start, end);
  if (utf8Decoder) return utf8Decoder.decode(slice);
  return readAscii(bytes, start, end - start);
}

/** Formats the first `count` bytes as space-separated hex for actionable diagnostics. */
export function formatHexPreview(bytes: Uint8Array, count = 8): string {
  const len = Math.min(count, bytes.byteLength);
  const parts: string[] = [];
  for (let i = 0; i < len; i++) {
    parts.push(bytes[i].toString(16).padStart(2, '0'));
  }
  return parts.join(' ');
}

/** Aligns a byte offset up to the nearest `alignment`-byte boundary (power of 2). */
export function alignOffset(offset: number, alignment = 4): number {
  const mask = alignment - 1;
  return (offset + mask) & ~mask;
}

/** Reinterprets a 32-bit signed integer as an IEEE-754 float32 (used by Blender `IDPropertyData.val`). */
export function int32BitsToFloat32(bits: number): number {
  const buf = new ArrayBuffer(4);
  const dv = new DataView(buf);
  dv.setInt32(0, bits, true);
  return dv.getFloat32(0, true);
}

/** Reinterprets two 32-bit integers (`val`, `val2`) as an IEEE-754 float64 (used by Blender `IDP_DOUBLE`). */
export function int32PairToFloat64(val1: number, val2: number, littleEndian = true): number {
  const buf = new ArrayBuffer(8);
  const dv = new DataView(buf);
  dv.setInt32(0, val1, littleEndian);
  dv.setInt32(4, val2, littleEndian);
  return dv.getFloat64(0, littleEndian);
}
