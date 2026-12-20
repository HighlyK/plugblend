/**
 * @module parser/properties
 * Extracts Blender Custom Properties (`ID.properties` -> `IDProperty` tree)
 * across Objects, Scenes, Collections, Meshes, Materials, Lights, and Cameras.
 *
 * Blender `eIDPropertyType` constants (`DNA_ID.h`):
 * - `0` (`IDP_STRING`): UTF-8 string or byte array (`data.pointer`, `len`)
 * - `1` (`IDP_INT`): 32-bit signed integer (`data.val`)
 * - `2` (`IDP_FLOAT`): 32-bit IEEE-754 float packed into `data.val`
 * - `5` (`IDP_ARRAY`): contiguous array of `subtype` (`INT`/`FLOAT`/`DOUBLE`/`BOOLEAN`)
 * - `6` (`IDP_GROUP`): nested `ListBase` of child `IDProperty` structs (`data.group`)
 * - `7` (`IDP_ID`): pointer to another `ID` datablock (`data.pointer`)
 * - `8` (`IDP_DOUBLE`): 64-bit IEEE-754 float packed across `data.val` + `data.val2`
 * - `9` (`IDP_IDPARRAY`): contiguous array of `IDProperty` structs
 * - `10` (`IDP_BOOLEAN`): boolean packed in `data.val`
 */
import type {
  BlendCustomProperties,
  BlendCustomPropertyValue,
  BlendFile,
} from '../core/types.js';
import {
  int32BitsToFloat32,
  int32PairToFloat64,
  readNullTerminatedUtf8,
} from '../utils/binary.js';
import { readPointerStruct, resolveBlock, StructReader } from './sdna.js';

const IDP_STRING = 0;
const IDP_INT = 1;
const IDP_FLOAT = 2;
const IDP_ARRAY = 5;
const IDP_GROUP = 6;
const IDP_ID = 7;
const IDP_DOUBLE = 8;
const IDP_IDPARRAY = 9;
const IDP_BOOLEAN = 10;

const MAX_PROPERTY_DEPTH = 8;
const MAX_ARRAY_PREVIEW = 1024;

function decodeIdPropertyValue(
  file: BlendFile,
  prop: StructReader,
  depth: number,
): BlendCustomPropertyValue {
  if (depth > MAX_PROPERTY_DEPTH) return null;

  const type = prop.int('type', -1);
  const subtype = prop.int('subtype', 0);
  const len = prop.int('len', 0);
  const data = prop.sub('data');
  if (!data) return null;

  const littleEndian = file.header.endianness === 'little';

  switch (type) {
    case IDP_INT:
      return data.int('val', 0);

    case IDP_BOOLEAN:
      return data.int('val', 0) !== 0;

    case IDP_FLOAT:
      return int32BitsToFloat32(data.int('val', 0));

    case IDP_DOUBLE:
      return int32PairToFloat64(data.int('val', 0), data.int('val2', 0), littleEndian);

    case IDP_STRING: {
      const ptr = data.ptr('pointer');
      if (ptr === 0n || len <= 0) return '';
      const blk = resolveBlock(file, ptr, prop.ownerAddress);
      if (!blk) return '';
      const maxLen = Math.min(len, blk.size);
      // Subtype 1 is IDP_STRING_SUB_BYTE (raw byte array); subtype 0 is UTF-8 C string
      if (subtype === 1) {
        const cap = Math.min(maxLen, MAX_ARRAY_PREVIEW);
        const slice = file.source.readBytes(blk.dataOffset, cap);
        const out: number[] = new Array(cap);
        for (let i = 0; i < cap; i++) out[i] = slice[i];
        return out;
      }
      const slice = file.source.readBytes(blk.dataOffset, maxLen);
      return readNullTerminatedUtf8(slice, 0, maxLen);
    }

    case IDP_ARRAY: {
      const ptr = data.ptr('pointer');
      if (ptr === 0n || len <= 0) return [];
      const blk = resolveBlock(file, ptr, prop.ownerAddress);
      if (!blk) return [];
      const count = Math.min(len, MAX_ARRAY_PREVIEW);
      const out: BlendCustomPropertyValue[] = [];

      if (subtype === IDP_INT) {
        const safe = Math.min(count, Math.floor(blk.size / 4));
        const { view, offset: o } = file.source.sliceView(blk.dataOffset, safe * 4);
        for (let i = 0; i < safe; i++) out.push(view.getInt32(o + i * 4, littleEndian));
      } else if (subtype === IDP_FLOAT) {
        const safe = Math.min(count, Math.floor(blk.size / 4));
        const { view, offset: o } = file.source.sliceView(blk.dataOffset, safe * 4);
        for (let i = 0; i < safe; i++) out.push(view.getFloat32(o + i * 4, littleEndian));
      } else if (subtype === IDP_DOUBLE) {
        const safe = Math.min(count, Math.floor(blk.size / 8));
        const { view, offset: o } = file.source.sliceView(blk.dataOffset, safe * 8);
        for (let i = 0; i < safe; i++) out.push(view.getFloat64(o + i * 8, littleEndian));
      } else if (subtype === IDP_BOOLEAN) {
        const safe = Math.min(count, blk.size);
        const slice = file.source.readBytes(blk.dataOffset, safe);
        for (let i = 0; i < safe; i++) out.push(slice[i] !== 0);
      }
      return out;
    }

    case IDP_GROUP: {
      const children = data.listBase('group', 'IDProperty');
      const groupObj: Record<string, BlendCustomPropertyValue> = {};
      for (const child of children) {
        const childName = child.string('name');
        if (!childName) continue;
        groupObj[childName] = decodeIdPropertyValue(file, child, depth + 1);
      }
      return groupObj;
    }

    case IDP_ID: {
      const ptr = data.ptr('pointer');
      if (ptr === 0n) return null;
      const target = readPointerStruct(file, ptr, 'ID', prop.ownerAddress);
      if (!target) return null;
      const rawName = target.string('name');
      return rawName.length > 2 ? rawName.slice(2) : rawName;
    }

    case IDP_IDPARRAY: {
      const ptr = data.ptr('pointer');
      const idpStruct = file.dna.structsByName.get('IDProperty');
      if (ptr === 0n || len <= 0 || !idpStruct || idpStruct.size <= 0) return [];
      const blk = resolveBlock(file, ptr, prop.ownerAddress);
      if (!blk) return [];
      const safe = Math.min(len, MAX_ARRAY_PREVIEW, Math.floor(blk.size / idpStruct.size));
      const out: BlendCustomPropertyValue[] = [];
      for (let i = 0; i < safe; i++) {
        const elem = new StructReader(
          file,
          idpStruct,
          blk.dataOffset + i * idpStruct.size,
          prop.ownerAddress,
        );
        out.push(decodeIdPropertyValue(file, elem, depth + 1));
      }
      return out;
    }

    default:
      return null;
  }
}

/**
 * Extracts all Custom Properties from an ID-bearing Blender struct (`Object`, `Scene`,
 * `Collection`, `Mesh`, `Material`, `Light`, `Camera`).
 * Returns a plain, structured-cloneable record safe for Web Worker postMessage.
 */
export function extractIdCustomProperties(
  file: BlendFile,
  reader: StructReader,
): BlendCustomProperties {
  const id = reader.sub('id');
  if (!id) return {};
  const propAddr = id.ptr('properties');
  if (propAddr === 0n) return {};

  const rootGroup = readPointerStruct(file, propAddr, 'IDProperty', reader.ownerAddress);
  if (!rootGroup) return {};

  const decoded = decodeIdPropertyValue(file, rootGroup, 0);
  if (decoded && typeof decoded === 'object' && !Array.isArray(decoded)) {
    return decoded as BlendCustomProperties;
  }
  return {};
}
