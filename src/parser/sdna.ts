import type { BlendBlock, BlendFile, BlendHeader, DnaField, DnaStruct, SdnaTable } from '../core/types.js';

const utf8Decoder = new TextDecoder('utf-8');

function readAscii(bytes: Uint8Array, start: number, len: number): string {
  let out = '';
  for (let i = 0; i < len; i++) {
    out += String.fromCharCode(bytes[start + i]);
  }
  return out;
}

/**
 * Parses the `DNA1` SDNA block into a complete runtime struct/field offset catalog.
 */
export function parseSdna(
  bytes: Uint8Array,
  dnaBlock: BlendBlock,
  header: BlendHeader,
): SdnaTable {
  const le = header.endianness === 'little';
  const ptrSize = header.pointerSize;
  const sub = bytes.subarray(dnaBlock.dataOffset, dnaBlock.dataOffset + dnaBlock.size);
  const view = new DataView(sub.buffer, sub.byteOffset, sub.byteLength);

  let pos = 0;
  const align4 = () => {
    pos = (pos + 3) & ~3;
  };
  const readTag = () => {
    const tag = readAscii(sub, pos, 4);
    pos += 4;
    return tag;
  };
  const readCString = () => {
    let end = pos;
    while (end < sub.byteLength && sub[end] !== 0) end++;
    const str = readAscii(sub, pos, end - pos);
    pos = end + 1;
    return str;
  };

  const sdnaTag = readTag();
  if (sdnaTag !== 'SDNA') {
    throw new Error(`Invalid DNA1 block: expected "SDNA", got "${sdnaTag}"`);
  }

  // NAME
  const nameTag = readTag();
  if (nameTag !== 'NAME') {
    throw new Error(`Invalid DNA1 block: expected "NAME", got "${nameTag}"`);
  }
  const numNames = view.getInt32(pos, le);
  pos += 4;
  const names: string[] = new Array(numNames);
  for (let i = 0; i < numNames; i++) {
    names[i] = readCString();
  }
  align4();

  // TYPE
  const typeTag = readTag();
  if (typeTag !== 'TYPE') {
    throw new Error(`Invalid DNA1 block: expected "TYPE", got "${typeTag}"`);
  }
  const numTypes = view.getInt32(pos, le);
  pos += 4;
  const types: string[] = new Array(numTypes);
  for (let i = 0; i < numTypes; i++) {
    types[i] = readCString();
  }
  align4();

  // TLEN
  const tlenTag = readTag();
  if (tlenTag !== 'TLEN') {
    throw new Error(`Invalid DNA1 block: expected "TLEN", got "${tlenTag}"`);
  }
  const typeLengths: number[] = new Array(numTypes);
  for (let i = 0; i < numTypes; i++) {
    typeLengths[i] = view.getInt16(pos, le);
    pos += 2;
  }
  align4();

  // STRC
  const strcTag = readTag();
  if (strcTag !== 'STRC') {
    throw new Error(`Invalid DNA1 block: expected "STRC", got "${strcTag}"`);
  }
  const numStructs = view.getInt32(pos, le);
  pos += 4;

  const structs: DnaStruct[] = new Array(numStructs);
  const structsByName = new Map<string, DnaStruct>();

  for (let i = 0; i < numStructs; i++) {
    const typeIndex = view.getInt16(pos, le);
    pos += 2;
    const fieldCount = view.getInt16(pos, le);
    pos += 2;

    const structName = types[typeIndex];
    const structSize = typeLengths[typeIndex];
    const fields: DnaField[] = new Array(fieldCount);
    const fieldMap = new Map<string, DnaField>();

    let fieldOffset = 0;
    for (let f = 0; f < fieldCount; f++) {
      const fTypeIdx = view.getInt16(pos, le);
      pos += 2;
      const fNameIdx = view.getInt16(pos, le);
      pos += 2;

      const fType = types[fTypeIdx];
      const rawName = names[fNameIdx];

      const isPointer = rawName.startsWith('*') || rawName.startsWith('(*');
      const dimensions: number[] = [];
      let bracketIdx = rawName.indexOf('[');
      while (bracketIdx !== -1) {
        const closeIdx = rawName.indexOf(']', bracketIdx + 1);
        if (closeIdx === -1) break;
        const dim = Number.parseInt(rawName.slice(bracketIdx + 1, closeIdx), 10);
        if (Number.isFinite(dim)) dimensions.push(dim);
        bracketIdx = rawName.indexOf('[', closeIdx + 1);
      }

      let arrayLength = 1;
      for (let d = 0; d < dimensions.length; d++) {
        arrayLength *= dimensions[d];
      }

      const elementSize = isPointer ? ptrSize : typeLengths[fTypeIdx];
      const fieldSize = elementSize * arrayLength;

      let cleanName = rawName;
      if (cleanName.startsWith('(*')) {
        const endParen = cleanName.indexOf(')');
        if (endParen !== -1) {
          cleanName = cleanName.slice(2, endParen);
        }
      }
      while (cleanName.startsWith('*')) {
        cleanName = cleanName.slice(1);
      }
      const firstBracket = cleanName.indexOf('[');
      if (firstBracket !== -1) {
        cleanName = cleanName.slice(0, firstBracket);
      }

      const field: DnaField = {
        name: cleanName,
        rawName,
        type: fType,
        typeIndex: fTypeIdx,
        isPointer,
        dimensions,
        arrayLength,
        elementSize,
        size: fieldSize,
        offset: fieldOffset,
      };
      fields[f] = field;
      fieldMap.set(cleanName, field);
      fieldOffset += fieldSize;
    }

    const struct: DnaStruct = {
      index: i,
      name: structName,
      size: structSize,
      fields,
      fieldMap,
    };
    structs[i] = struct;
    structsByName.set(structName, struct);
  }

  return { names, types, typeLengths, structs, structsByName };
}

/**
 * Dynamic, zero-copy DNA-driven struct reader.
 */
export class StructReader {
  readonly file: BlendFile;
  readonly struct: DnaStruct;
  readonly baseOffset: number;
  readonly ownerAddress: bigint;
  private readonly le: boolean;

  constructor(file: BlendFile, struct: DnaStruct, baseOffset: number, ownerAddress = 0n) {
    this.file = file;
    this.struct = struct;
    this.baseOffset = baseOffset;
    this.ownerAddress = ownerAddress;
    this.le = file.header.endianness === 'little';
  }

  has(fieldName: string): boolean {
    return this.struct.fieldMap.has(fieldName);
  }

  field(fieldName: string): DnaField | undefined {
    return this.struct.fieldMap.get(fieldName);
  }

  fieldOffset(fieldName: string): number {
    const f = this.struct.fieldMap.get(fieldName);
    return f ? this.baseOffset + f.offset : -1;
  }

  ptr(fieldName: string): bigint {
    const f = this.struct.fieldMap.get(fieldName);
    if (!f) return 0n;
    return readPointer(this.file, this.baseOffset + f.offset);
  }

  int(fieldName: string, fallback = 0): number {
    const f = this.struct.fieldMap.get(fieldName);
    if (!f) return fallback;
    const off = this.baseOffset + f.offset;
    const v = this.file.view;
    switch (f.type) {
      case 'char':
      case 'int8_t':
        return v.getInt8(off);
      case 'uchar':
      case 'uint8_t':
        return v.getUint8(off);
      case 'short':
      case 'int16_t':
        return v.getInt16(off, this.le);
      case 'ushort':
      case 'uint16_t':
        return v.getUint16(off, this.le);
      case 'uint':
      case 'uint32_t':
        return v.getUint32(off, this.le);
      case 'int64_t':
        return Number(v.getBigInt64(off, this.le));
      case 'uint64_t':
        return Number(v.getBigUint64(off, this.le));
      default:
        return v.getInt32(off, this.le);
    }
  }

  uint(fieldName: string, fallback = 0): number {
    const f = this.struct.fieldMap.get(fieldName);
    if (!f) return fallback;
    const off = this.baseOffset + f.offset;
    const v = this.file.view;
    switch (f.elementSize) {
      case 1:
        return v.getUint8(off);
      case 2:
        return v.getUint16(off, this.le);
      case 4:
        return v.getUint32(off, this.le);
      case 8:
        return Number(v.getBigUint64(off, this.le));
      default:
        return v.getUint32(off, this.le);
    }
  }

  float(fieldName: string, fallback = 0): number {
    const f = this.struct.fieldMap.get(fieldName);
    if (!f) return fallback;
    const off = this.baseOffset + f.offset;
    if (f.type === 'double') {
      return this.file.view.getFloat64(off, this.le);
    }
    return this.file.view.getFloat32(off, this.le);
  }

  floatArray(fieldName: string): number[] {
    const f = this.struct.fieldMap.get(fieldName);
    if (!f) return [];
    const off = this.baseOffset + f.offset;
    const out = new Array<number>(f.arrayLength);
    const v = this.file.view;
    if (f.type === 'double') {
      for (let i = 0; i < f.arrayLength; i++) {
        out[i] = v.getFloat64(off + i * 8, this.le);
      }
    } else {
      for (let i = 0; i < f.arrayLength; i++) {
        out[i] = v.getFloat32(off + i * 4, this.le);
      }
    }
    return out;
  }

  string(fieldName: string): string {
    const f = this.struct.fieldMap.get(fieldName);
    if (!f) return '';
    return readCString(this.file.bytes, this.baseOffset + f.offset, f.size);
  }

  sub(fieldName: string): StructReader | null {
    const f = this.struct.fieldMap.get(fieldName);
    if (!f || f.isPointer) return null;
    const subStruct = this.file.dna.structsByName.get(f.type);
    if (!subStruct) return null;
    return new StructReader(this.file, subStruct, this.baseOffset + f.offset, this.ownerAddress);
  }

  /** Reads `id.name` and strips Blender's 2-character ID prefix (e.g. `OBCube` -> `Cube`). */
  idName(stripPrefix = true): string {
    const id = this.sub('id');
    if (!id) return '';
    const raw = id.string('name');
    if (stripPrefix && raw.length > 2) {
      return raw.slice(2);
    }
    return raw;
  }

  /** Reads a Blender `ListBase` field (`first` / `last` pointers) following `next` pointers at offset 0. */
  listBase(fieldName: string, forcedStructName?: string): StructReader[] {
    const f = this.struct.fieldMap.get(fieldName);
    if (!f) return [];
    return readListBaseAt(
      this.file,
      this.baseOffset + f.offset,
      forcedStructName,
      this.ownerAddress,
    );
  }
}

/**
 * Resolves a `.blend` block pointer using per-ID local `DATA` block scope first
 * (matching Blender's `readfile.cc` `datamap` for Blender 5.0+ address reuse),
 * then falling back to the global `blockByAddress` table.
 */
export function resolveBlock(
  file: BlendFile,
  address: bigint,
  ownerAddress?: bigint,
): BlendBlock | undefined {
  if (address === 0n) return undefined;
  if (ownerAddress && ownerAddress !== 0n) {
    const local = file.localBlocksByOwner.get(ownerAddress)?.get(address);
    if (local) return local;
  }
  return file.blockByAddress.get(address);
}

export function readPointer(file: BlendFile, offset: number): bigint {
  const le = file.header.endianness === 'little';
  if (file.header.pointerSize === 8) {
    return file.view.getBigUint64(offset, le);
  }
  return BigInt(file.view.getUint32(offset, le));
}

export function readCString(bytes: Uint8Array, start: number, maxLength: number): string {
  const limit = Math.min(bytes.byteLength, start + maxLength);
  let end = start;
  while (end < limit && bytes[end] !== 0) {
    end++;
  }
  return utf8Decoder.decode(bytes.subarray(start, end));
}

export function readBlockStruct(
  file: BlendFile,
  block: BlendBlock,
  forcedStructName?: string,
  index = 0,
): StructReader | null {
  const struct = forcedStructName
    ? file.dna.structsByName.get(forcedStructName)
    : file.dna.structs[block.sdnaIndex];
  if (!struct) return null;
  const offset = block.dataOffset + index * struct.size;
  if (offset + struct.size > block.dataOffset + block.size) return null;
  return new StructReader(file, struct, offset, block.ownerAddress);
}

export function readPointerStruct(
  file: BlendFile,
  address: bigint,
  forcedStructName?: string,
  ownerAddress?: bigint,
): StructReader | null {
  if (address === 0n) return null;
  const block = resolveBlock(file, address, ownerAddress);
  if (!block) return null;
  return readBlockStruct(file, block, forcedStructName, 0);
}

export function readListBaseAt(
  file: BlendFile,
  listBaseOffset: number,
  forcedStructName?: string,
  ownerAddress?: bigint,
): StructReader[] {
  const results: StructReader[] = [];
  let addr = readPointer(file, listBaseOffset);
  const visited = new Set<bigint>();

  while (addr !== 0n && !visited.has(addr)) {
    visited.add(addr);
    const block = resolveBlock(file, addr, ownerAddress);
    if (!block) break;
    const reader = readBlockStruct(file, block, forcedStructName, 0);
    if (reader) {
      results.push(reader);
    }
    // In Blender, every Link-derived struct puts `next` at offset 0.
    addr = readPointer(file, block.dataOffset);
  }

  return results;
}

export function readPointerArray(
  file: BlendFile,
  arrayAddress: bigint,
  count: number,
  ownerAddress?: bigint,
): bigint[] {
  if (arrayAddress === 0n || count <= 0) return [];
  const block = resolveBlock(file, arrayAddress, ownerAddress);
  if (!block) return [];
  const ptrSize = file.header.pointerSize;
  const maxCount = Math.min(count, Math.floor(block.size / ptrSize));
  const out = new Array<bigint>(maxCount);
  for (let i = 0; i < maxCount; i++) {
    out[i] = readPointer(file, block.dataOffset + i * ptrSize);
  }
  return out;
}
