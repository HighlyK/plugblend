/**
 * @module parser/geonodes-ir
 * Dynamic SDNA Geometry Nodes Intermediate Representation (IR) extractor.
 * Pure TypeScript, zero Three.js imports, Web-Worker-Transferable.
 *
 * Reads `NodesModifierData` + recursively all referenced `GeometryNodeGroup` `bNodeTree`s,
 * including Blender 3.6–5.x Repeat Zones (`GeometryNodeRepeatInput`/`Output`),
 * Simulation Zones (`GeometryNodeSimulationInput`/`Output`), `CurveMapping` float curves,
 * `NodesModifierSettings` `IDProperty` inputs & output attribute bindings (`Output_*_attribute_name`).
 */
import type {
  BlendFile,
  BlendMaterialData,
  BlendObjectData,
  ColorRampStop,
  GNBaseMeshSnapshot,
  GNCollectionMemberSnapshot,
  GNCollectionRefSnapshot,
  GNLinkIR,
  GNNodeIR,
  GNNodeStorageIR,
  GNObjectRefSnapshot,
  GNSocketIR,
  GNSocketType,
  GNTreeIR,
  GNZoneItemIR,
  ParsedGeoNodesProgram,
  RawMeshData,
} from '../core/types.js';
import { mat4Multiply } from '../utils/math.js';
import {
  readCStringFromSource,
  readPointerStruct,
  resolveBlock,
  StructReader,
} from './sdna.js';

const SOCK_UNAVAIL = 0x8;
const NODE_MUTED = 0x200; // DNA_node_types.h: NODE_MUTED = 1 << 9 (0x20 is NODE_ACTIVE_ID!)

function mapGNSocketType(stype: number): GNSocketType {
  switch (stype) {
    case 0: return 'float';
    case 1: return 'vector';
    case 2: return 'rgba';
    case 4: return 'bool';
    case 6: return 'int';
    case 7: return 'string';
    case 8: return 'object';
    case 10: return 'geometry';
    case 11: return 'collection';
    case 13: return 'material';
    case 14: return 'rotation';
    default: return 'unknown';
  }
}

function readIdNameAtPtr(file: BlendFile, ptr: bigint, ownerAddress: bigint): string | null {
  if (ptr === 0n) return null;
  const blk = resolveBlock(file, ptr, ownerAddress);
  if (!blk) return null;
  const st = file.dna.structs[blk.sdnaIndex];
  if (!st) return null;
  const reader = new StructReader(file, st, blk.dataOffset, blk.oldAddress);
  const name = reader.idName(true);
  return name || null;
}

function readColorBand(
  file: BlendFile,
  addr: bigint,
  ownerAddress: bigint,
): { interpolation: number; stops: ColorRampStop[] } | undefined {
  if (addr === 0n) return undefined;
  const cb = readPointerStruct(file, addr, 'ColorBand', ownerAddress);
  if (!cb) return undefined;
  const tot = Math.max(0, Math.min(32, cb.int('tot', 0)));
  const ipotype = cb.int('ipotype', 0);
  const dataField = cb.field('data');
  const cbDataStruct = file.dna.structsByName.get('CBData');
  if (!dataField || !cbDataStruct || tot === 0) return undefined;

  const rOff = cbDataStruct.fieldMap.get('r')?.offset ?? 0;
  const gOff = cbDataStruct.fieldMap.get('g')?.offset ?? 4;
  const bOff = cbDataStruct.fieldMap.get('b')?.offset ?? 8;
  const aOff = cbDataStruct.fieldMap.get('a')?.offset ?? 12;
  const posOff = cbDataStruct.fieldMap.get('pos')?.offset ?? 16;
  const le = file.header.endianness === 'little';
  const stops: ColorRampStop[] = [];
  const { view: cbView, offset: cbBase } = file.source.sliceView(
    cb.baseOffset + dataField.offset,
    tot * cbDataStruct.size,
  );
  for (let i = 0; i < tot; i++) {
    const base = cbBase + i * cbDataStruct.size;
    stops.push({
      position: cbView.getFloat32(base + posOff, le),
      color: [
        cbView.getFloat32(base + rOff, le),
        cbView.getFloat32(base + gOff, le),
        cbView.getFloat32(base + bOff, le),
        cbView.getFloat32(base + aOff, le),
      ],
    });
  }
  stops.sort((a, b) => a.position - b.position);
  return { interpolation: ipotype, stops };
}

function readCurveMappingPoints(
  file: BlendFile,
  storagePtr: bigint,
  ownerAddress: bigint,
): Array<[number, number]> | undefined {
  if (storagePtr === 0n) return undefined;
  const cmapping = readPointerStruct(file, storagePtr, 'CurveMapping', ownerAddress);
  if (!cmapping) return undefined;
  const cmField = cmapping.field('cm');
  const cmStruct = file.dna.structsByName.get('CurveMap');
  const ptStruct = file.dna.structsByName.get('CurveMapPoint');
  if (!cmField || !cmStruct || !ptStruct) return undefined;

  const cm0 = new StructReader(file, cmStruct, cmapping.baseOffset + cmField.offset, cmapping.ownerAddress);
  const tot = Math.max(0, Math.min(256, cm0.int('totpoint', 0)));
  const curvePtr = cm0.ptr('curve');
  if (tot === 0 || curvePtr === 0n) return undefined;
  const curveBlk = resolveBlock(file, curvePtr, cmapping.ownerAddress);
  if (!curveBlk || curveBlk.size < tot * ptStruct.size) return undefined;

  const xOff = ptStruct.fieldMap.get('x')?.offset ?? 0;
  const yOff = ptStruct.fieldMap.get('y')?.offset ?? 4;
  const le = file.header.endianness === 'little';
  const { view, offset } = file.source.sliceView(curveBlk.dataOffset, tot * ptStruct.size);
  const pts: Array<[number, number]> = [];
  for (let i = 0; i < tot; i++) {
    const o = offset + i * ptStruct.size;
    pts.push([view.getFloat32(o + xOff, le), view.getFloat32(o + yOff, le)]);
  }
  pts.sort((a, b) => a[0] - b[0]);
  return pts;
}

function readZoneItems(
  file: BlendFile,
  itemsPtr: bigint,
  itemsNum: number,
  structName: 'NodeRepeatItem' | 'NodeSimulationItem',
  ownerAddress: bigint,
): GNZoneItemIR[] {
  if (itemsPtr === 0n || itemsNum <= 0) return [];
  const blk = resolveBlock(file, itemsPtr, ownerAddress);
  const st = file.dna.structsByName.get(structName);
  if (!blk || !st) return [];

  const count = Math.min(itemsNum, Math.floor(blk.size / st.size));
  const out: GNZoneItemIR[] = [];
  for (let i = 0; i < count; i++) {
    const ir = new StructReader(file, st, blk.dataOffset + i * st.size, ownerAddress);
    const namePtr = ir.ptr('name');
    let name = `Item_${i}`;
    if (namePtr !== 0n) {
      const nb = resolveBlock(file, namePtr, ownerAddress);
      if (nb) {
        const s = readCStringFromSource(file.source, nb.dataOffset, nb.size);
        if (s) name = s;
      }
    }
    out.push({
      name,
      socketType: ir.int('socket_type', 0),
      attributeDomain: ir.has('attribute_domain') ? ir.int('attribute_domain', 0) : undefined,
      identifier: ir.int('identifier', i),
    });
  }
  return out;
}

function readSocketIR(
  file: BlendFile,
  sr: StructReader,
  isInput: boolean,
  treeOwner: bigint,
  objectsByAddr: Map<bigint, BlendObjectData>,
  materialsByAddr: Map<bigint, BlendMaterialData>,
  referencedObjectAddrs: Set<bigint>,
  referencedCollectionAddrs: Set<bigint>,
): GNSocketIR {
  const stype = sr.int('type', -1);
  const name = sr.string('name');
  const identifier = sr.string('identifier') || name;
  const dv = sr.ptr('default_value');

  let defaultValue: number | boolean | number[] | string | null = null;
  let objectName: string | null | undefined;
  let collectionName: string | null | undefined;
  let materialName: string | null | undefined;

  if (isInput && dv !== 0n) {
    const dvBlk = resolveBlock(file, dv, treeOwner);
    const dvStructName = dvBlk ? file.dna.structs[dvBlk.sdnaIndex]?.name : undefined;

    if (dvStructName === 'bNodeSocketValueFloat' || stype === 0) {
      const sv = readPointerStruct(file, dv, 'bNodeSocketValueFloat', treeOwner);
      if (sv) defaultValue = sv.float('value', 0);
    } else if (dvStructName === 'bNodeSocketValueInt' || stype === 6) {
      const sv = readPointerStruct(file, dv, 'bNodeSocketValueInt', treeOwner);
      if (sv) defaultValue = sv.int('value', 0);
    } else if (dvStructName === 'bNodeSocketValueBoolean' || stype === 4) {
      const sv = readPointerStruct(file, dv, 'bNodeSocketValueBoolean', treeOwner);
      if (sv) defaultValue = sv.int('value', 0) !== 0;
    } else if (dvStructName === 'bNodeSocketValueVector' || stype === 1) {
      const sv = readPointerStruct(file, dv, 'bNodeSocketValueVector', treeOwner);
      const arr = sv?.floatArray('value') ?? [];
      if (arr.length >= 3) defaultValue = [arr[0], arr[1], arr[2]];
    } else if (dvStructName === 'bNodeSocketValueRGBA' || stype === 2) {
      const sv = readPointerStruct(file, dv, 'bNodeSocketValueRGBA', treeOwner);
      const arr = sv?.floatArray('value') ?? [];
      if (arr.length >= 4) defaultValue = [arr[0], arr[1], arr[2], arr[3]];
    } else if (dvStructName === 'bNodeSocketValueString' || stype === 7) {
      const sv = readPointerStruct(file, dv, 'bNodeSocketValueString', treeOwner);
      if (sv) defaultValue = sv.string('value');
    } else if (dvStructName === 'bNodeSocketValueRotation' || stype === 14) {
      const sv = readPointerStruct(file, dv, 'bNodeSocketValueRotation', treeOwner);
      const arr = sv?.floatArray('value_euler') ?? [];
      if (arr.length >= 3) defaultValue = [arr[0], arr[1], arr[2]];
    } else if (dvStructName === 'bNodeSocketValueObject' || stype === 8) {
      const sv = readPointerStruct(file, dv, 'bNodeSocketValueObject', treeOwner);
      const ptr = sv?.ptr('value') ?? 0n;
      if (ptr !== 0n) {
        referencedObjectAddrs.add(ptr);
        objectName = objectsByAddr.get(ptr)?.name ?? readIdNameAtPtr(file, ptr, treeOwner);
      } else {
        objectName = null;
      }
    } else if (dvStructName === 'bNodeSocketValueMaterial' || stype === 13) {
      const sv = readPointerStruct(file, dv, 'bNodeSocketValueMaterial', treeOwner);
      const ptr = sv?.ptr('value') ?? 0n;
      if (ptr !== 0n) {
        materialName = materialsByAddr.get(ptr)?.name ?? readIdNameAtPtr(file, ptr, treeOwner);
      } else {
        materialName = null;
      }
    } else if (dvStructName === 'bNodeSocketValueCollection' || stype === 11) {
      const sv = readPointerStruct(file, dv, 'bNodeSocketValueCollection', treeOwner);
      const ptr = sv?.ptr('value') ?? 0n;
      if (ptr !== 0n) referencedCollectionAddrs.add(ptr);
      collectionName = ptr !== 0n ? readIdNameAtPtr(file, ptr, treeOwner) : null;
    } else {
      // Fallback: inspect concrete struct type
      const objVal = readPointerStruct(file, dv, 'bNodeSocketValueObject', treeOwner);
      if (objVal) {
        const ptr = objVal.ptr('value');
        if (ptr !== 0n) {
          referencedObjectAddrs.add(ptr);
          objectName = objectsByAddr.get(ptr)?.name ?? readIdNameAtPtr(file, ptr, treeOwner);
        }
      }
      const matVal = readPointerStruct(file, dv, 'bNodeSocketValueMaterial', treeOwner);
      if (matVal) {
        const ptr = matVal.ptr('value');
        if (ptr !== 0n) {
          materialName = materialsByAddr.get(ptr)?.name ?? readIdNameAtPtr(file, ptr, treeOwner);
        }
      }
      const colVal = readPointerStruct(file, dv, 'bNodeSocketValueCollection', treeOwner);
      if (colVal) {
        const ptr = colVal.ptr('value');
        if (ptr !== 0n) {
          referencedCollectionAddrs.add(ptr);
          collectionName = readIdNameAtPtr(file, ptr, treeOwner);
        }
      }
    }
  } else if (!isInput && dv !== 0n) {
    // Value/Input nodes (ShaderNodeValue, FunctionNodeInputInt, etc.) store constant in output[0].default_value
    if (stype === 0) {
      defaultValue = readPointerStruct(file, dv, 'bNodeSocketValueFloat', treeOwner)?.float('value', 0) ?? null;
    } else if (stype === 6) {
      defaultValue = readPointerStruct(file, dv, 'bNodeSocketValueInt', treeOwner)?.int('value', 0) ?? null;
    } else if (stype === 4) {
      const sv = readPointerStruct(file, dv, 'bNodeSocketValueBoolean', treeOwner);
      if (sv) defaultValue = sv.int('value', 0) !== 0;
    } else if (stype === 1) {
      const arr = readPointerStruct(file, dv, 'bNodeSocketValueVector', treeOwner)?.floatArray('value') ?? [];
      if (arr.length >= 3) defaultValue = [arr[0], arr[1], arr[2]];
    } else if (stype === 2) {
      const arr = readPointerStruct(file, dv, 'bNodeSocketValueRGBA', treeOwner)?.floatArray('value') ?? [];
      if (arr.length >= 4) defaultValue = [arr[0], arr[1], arr[2], arr[3]];
    } else if (stype === 7) {
      defaultValue = readPointerStruct(file, dv, 'bNodeSocketValueString', treeOwner)?.string('value') ?? null;
    }
  }

  return {
    name,
    identifier,
    type: mapGNSocketType(stype),
    defaultValue,
    ...(objectName !== undefined ? { objectName } : {}),
    ...(collectionName !== undefined ? { collectionName } : {}),
    ...(materialName !== undefined ? { materialName } : {}),
  };
}

function readNodeStorage(
  file: BlendFile,
  idname: string,
  storagePtr: bigint,
  custom1: number,
  custom2: number,
  treeOwner: bigint,
): GNNodeStorageIR | undefined {
  const storage: GNNodeStorageIR = {};
  let hasAny = false;

  if (idname === 'ShaderNodeMapRange') {
    const mr = storagePtr !== 0n ? readPointerStruct(file, storagePtr, 'NodeMapRange', treeOwner) : null;
    storage.mapRange = {
      dataType: mr ? mr.int('data_type', 10) : 10,
      interpolation: mr ? mr.int('interpolation_type', custom2) : custom2,
      clamp: mr ? mr.int('clamp', custom1) !== 0 : custom1 !== 0,
    };
    hasAny = true;
  } else if (idname === 'GeometryNodeSwitch' && storagePtr !== 0n) {
    const sw = readPointerStruct(file, storagePtr, 'NodeSwitch', treeOwner);
    if (sw) {
      storage.switchInputType = sw.int('input_type', 0);
      hasAny = true;
    }
  } else if (
    (idname === 'GeometryNodeMeshCone' ||
      idname === 'GeometryNodeMeshCircle' ||
      idname === 'GeometryNodeMeshCylinder') &&
    storagePtr !== 0n
  ) {
    const stName =
      idname === 'GeometryNodeMeshCone'
        ? 'NodeGeometryMeshCone'
        : idname === 'GeometryNodeMeshCircle'
          ? 'NodeGeometryMeshCircle'
          : 'NodeGeometryMeshCylinder';
    const st = readPointerStruct(file, storagePtr, stName, treeOwner);
    if (st) {
      storage.fillType = st.int('fill_type', 1);
      hasAny = true;
    }
  } else if (idname === 'GeometryNodeObjectInfo' && storagePtr !== 0n) {
    const oi = readPointerStruct(file, storagePtr, 'NodeGeometryObjectInfo', treeOwner);
    if (oi) {
      storage.transformSpace = oi.int('transform_space', 0);
      hasAny = true;
    }
  } else if (idname === 'GeometryNodeCollectionInfo' && storagePtr !== 0n) {
    const ci = readPointerStruct(file, storagePtr, 'NodeGeometryCollectionInfo', treeOwner);
    if (ci) {
      storage.transformSpace = ci.int('transform_space', 0);
      hasAny = true;
    }
  } else if (idname === 'GeometryNodeDeleteGeometry' && storagePtr !== 0n) {
    const dg = readPointerStruct(file, storagePtr, 'NodeGeometryDeleteGeometry', treeOwner);
    if (dg) {
      storage.deleteDomain = dg.int('domain', 0);
      storage.deleteMode = dg.int('mode', 0);
      hasAny = true;
    }
  } else if (idname === 'FunctionNodeRandomValue' && storagePtr !== 0n) {
    const rv = readPointerStruct(file, storagePtr, 'NodeRandomValue', treeOwner);
    if (rv) {
      storage.randomDataType = rv.int('data_type', 0);
      hasAny = true;
    }
  } else if (idname === 'GeometryNodePointsToVolume' && storagePtr !== 0n) {
    const pv = readPointerStruct(file, storagePtr, 'NodeGeometryPointsToVolume', treeOwner);
    if (pv) {
      storage.pointsToVolumeResMode = pv.int('resolution_mode', 0);
      hasAny = true;
    }
  } else if (idname === 'GeometryNodeVolumeToMesh' && storagePtr !== 0n) {
    const vm = readPointerStruct(file, storagePtr, 'NodeGeometryVolumeToMesh', treeOwner);
    if (vm) {
      storage.volumeToMeshResMode = vm.int('resolution_mode', 0);
      hasAny = true;
    }
  } else if (
    (idname === 'GeometryNodeCurvePrimitiveCircle' ||
      idname === 'GeometryNodeCurvePrimitiveLine' ||
      idname === 'GeometryNodeResampleCurve' ||
      idname === 'GeometryNodeCurveToPoints') &&
    storagePtr !== 0n
  ) {
    const stName =
      idname === 'GeometryNodeCurvePrimitiveCircle'
        ? 'NodeGeometryCurvePrimitiveCircle'
        : idname === 'GeometryNodeCurvePrimitiveLine'
          ? 'NodeGeometryCurvePrimitiveLine'
          : idname === 'GeometryNodeResampleCurve'
            ? 'NodeGeometryCurveResample'
            : 'NodeGeometryCurveToPoints';
    const st = readPointerStruct(file, storagePtr, stName, treeOwner);
    if (st) {
      storage.mode = st.int('mode', 0);
      hasAny = true;
    }
  } else if (
    (idname === 'GeometryNodeCaptureAttribute' ||
      idname === 'GeometryNodeStoreNamedAttribute' ||
      idname === 'GeometryNodeSampleIndex') &&
    storagePtr !== 0n
  ) {
    const stName =
      idname === 'GeometryNodeCaptureAttribute'
        ? 'NodeGeometryAttributeCapture'
        : idname === 'GeometryNodeStoreNamedAttribute'
          ? 'NodeGeometryStoreNamedAttribute'
          : 'NodeGeometrySampleIndex';
    const st = readPointerStruct(file, storagePtr, stName, treeOwner);
    if (st) {
      storage.attributeDataType = st.int('data_type', 10);
      storage.attributeDomain = st.int('domain', 0);
      if (st.has('clamp')) storage.sampleClamp = st.int('clamp', 0) !== 0;
      hasAny = true;
    }
  } else if (idname === 'ShaderNodeFloatCurve' && storagePtr !== 0n) {
    const pts = readCurveMappingPoints(file, storagePtr, treeOwner);
    if (pts && pts.length > 0) {
      storage.floatCurvePoints = pts;
      hasAny = true;
    }
  } else if (idname === 'ShaderNodeTexNoise' && storagePtr !== 0n) {
    const ns = readPointerStruct(file, storagePtr, 'NodeTexNoise', treeOwner);
    if (ns) {
      storage.noiseDimensions = ns.int('dimensions', 3);
      hasAny = true;
    }
  } else if (idname === 'GeometryNodeRepeatInput' && storagePtr !== 0n) {
    const ri = readPointerStruct(file, storagePtr, 'NodeGeometryRepeatInput', treeOwner);
    if (ri) {
      storage.repeatOutputNodeId = ri.int('output_node_id', 0);
      hasAny = true;
    }
  } else if (idname === 'GeometryNodeRepeatOutput' && storagePtr !== 0n) {
    const ro = readPointerStruct(file, storagePtr, 'NodeGeometryRepeatOutput', treeOwner);
    if (ro) {
      const itemsNum = ro.int('items_num', 0);
      storage.repeatItems = readZoneItems(file, ro.ptr('items'), itemsNum, 'NodeRepeatItem', treeOwner);
      hasAny = true;
    }
  } else if (idname === 'GeometryNodeSimulationInput' && storagePtr !== 0n) {
    const si = readPointerStruct(file, storagePtr, 'NodeGeometrySimulationInput', treeOwner);
    if (si) {
      storage.simOutputNodeId = si.int('output_node_id', 0);
      hasAny = true;
    }
  } else if (idname === 'GeometryNodeSimulationOutput' && storagePtr !== 0n) {
    const so = readPointerStruct(file, storagePtr, 'NodeGeometrySimulationOutput', treeOwner);
    if (so) {
      const itemsNum = so.int('items_num', 0);
      storage.simItems = readZoneItems(file, so.ptr('items'), itemsNum, 'NodeSimulationItem', treeOwner);
      hasAny = true;
    }
  } else if (idname === 'ShaderNodeValToRGB' && storagePtr !== 0n) {
    const cr = readColorBand(file, storagePtr, treeOwner);
    if (cr) {
      storage.colorRamp = cr;
      hasAny = true;
    }
  } else if (idname === 'ShaderNodeMix' && storagePtr !== 0n) {
    const ms = readPointerStruct(file, storagePtr, 'NodeShaderMix', treeOwner);
    if (ms) {
      storage.mixDataType = ms.int('data_type', 0);
      storage.mixBlendType = ms.int('blend_type', 0);
      storage.mixClampResult = ms.int('clamp_result', 0) !== 0;
      hasAny = true;
    }
  } else if (idname === 'GeometryNodeSubdivisionSurface' && storagePtr !== 0n) {
    const ss = readPointerStruct(file, storagePtr, 'NodeGeometrySubdivisionSurface', treeOwner);
    if (ss) {
      storage.subdivUvSmooth = ss.int('uv_smooth', 0);
      hasAny = true;
    }
  }

  return hasAny ? storage : undefined;
}

function readModifierSettings(
  file: BlendFile,
  mod: StructReader,
  objectsByAddr: Map<bigint, BlendObjectData>,
  materialsByAddr: Map<bigint, BlendMaterialData>,
  referencedObjectAddrs: Set<bigint>,
  referencedCollectionAddrs: Set<bigint>,
): {
  modifierInputs: Record<string, number | boolean | number[] | string | null>;
  inputAttributeMap: Record<string, string>;
  outputAttributeMap: Record<string, string>;
} {
  const modifierInputs: Record<string, number | boolean | number[] | string | null> = {};
  const inputAttributeMap: Record<string, string> = {};
  const outputAttributeMap: Record<string, string> = {};

  const settings = mod.sub('settings');
  if (!settings) return { modifierInputs, inputAttributeMap, outputAttributeMap };
  const propsPtr = settings.ptr('properties');
  if (propsPtr === 0n) return { modifierInputs, inputAttributeMap, outputAttributeMap };
  const propRoot = readPointerStruct(file, propsPtr, 'IDProperty', mod.ownerAddress);
  const data = propRoot?.sub('data');
  if (!data) return { modifierInputs, inputAttributeMap, outputAttributeMap };

  const rawProps = new Map<string, number | boolean | number[] | string | null>();
  const le = file.header.endianness === 'little';
  for (const ch of data.listBase('group', 'IDProperty')) {
    const key = ch.string('name');
    if (!key) continue;
    const type = ch.int('type', -1);
    const cd = ch.sub('data');
    if (!cd) continue;

    let decoded: number | boolean | number[] | string | null | undefined;
    if (type === 0) {
      // IDP_STRING
      const ptr = cd.ptr('pointer');
      const len = ch.int('len', 0);
      if (ptr !== 0n && len > 0) {
        const blk = resolveBlock(file, ptr, mod.ownerAddress);
        if (blk) {
          decoded = readCStringFromSource(file.source, blk.dataOffset, Math.min(len, blk.size));
        }
      } else {
        decoded = '';
      }
    } else if (type === 1) {
      // IDP_INT
      decoded = cd.int('val', 0);
    } else if (type === 2) {
      // IDP_FLOAT (stored in val union int bits)
      const buf = new ArrayBuffer(4);
      new DataView(buf).setInt32(0, cd.int('val', 0), true);
      decoded = new DataView(buf).getFloat32(0, true);
    } else if (type === 5) {
      // IDP_ARRAY
      const len = ch.int('len', 0);
      const sub = ch.int('subtype', 0);
      const ptr = cd.ptr('pointer');
      if (ptr !== 0n && len > 0 && len <= 16) {
        const blk = resolveBlock(file, ptr, mod.ownerAddress);
        if (blk) {
          if (sub === 2 && blk.size >= len * 4) {
            const { view, offset } = file.source.sliceView(blk.dataOffset, len * 4);
            const arr: number[] = [];
            for (let i = 0; i < len; i++) arr.push(view.getFloat32(offset + i * 4, le));
            decoded = arr;
          } else if (sub === 1 && blk.size >= len * 4) {
            const { view, offset } = file.source.sliceView(blk.dataOffset, len * 4);
            const arr: number[] = [];
            for (let i = 0; i < len; i++) arr.push(view.getInt32(offset + i * 4, le));
            decoded = arr;
          } else if (sub === 8 && blk.size >= len * 8) {
            const { view, offset } = file.source.sliceView(blk.dataOffset, len * 8);
            const arr: number[] = [];
            for (let i = 0; i < len; i++) arr.push(view.getFloat64(offset + i * 8, le));
            decoded = arr;
          }
        }
      }
    } else if (type === 8) {
      // IDP_DOUBLE (val + val2)
      const buf = new ArrayBuffer(8);
      const dv = new DataView(buf);
      dv.setInt32(0, cd.int('val', 0), true);
      dv.setInt32(4, cd.int('val2', 0), true);
      decoded = dv.getFloat64(0, true);
    } else if (type === 7 || type === 9) {
      // IDP_ID (DNA_ID.h = 7): Material / Object / Collection datablock reference
      const ptr = cd.ptr('pointer');
      if (ptr !== 0n) {
        const mat = materialsByAddr.get(ptr);
        const ob = objectsByAddr.get(ptr);
        if (ob) referencedObjectAddrs.add(ptr);
        const targetBlk = resolveBlock(file, ptr, mod.ownerAddress);
        if (targetBlk?.code === 'GR') referencedCollectionAddrs.add(ptr);
        decoded = mat?.name ?? ob?.name ?? readIdNameAtPtr(file, ptr, mod.ownerAddress) ?? null;
      } else {
        decoded = null;
      }
    } else if (type === 10) {
      // IDP_BOOLEAN
      decoded = cd.int('val', 0) !== 0;
    }

    if (decoded !== undefined) {
      rawProps.set(key, decoded);
    }
  }

  for (const [key, decoded] of rawProps.entries()) {
    if (key.endsWith('_attribute_name')) {
      if (typeof decoded === 'string' && decoded.length > 0) {
        const baseIdent = key.slice(0, -'_attribute_name'.length);
        const useAttrKey = `${baseIdent}_use_attribute`;
        if (rawProps.has(useAttrKey)) {
          const useFlag = rawProps.get(useAttrKey);
          if (useFlag === true || (typeof useFlag === 'number' && useFlag !== 0)) {
            inputAttributeMap[baseIdent] = decoded;
          }
        } else {
          outputAttributeMap[baseIdent] = decoded;
        }
      }
    } else if (!key.endsWith('_use_attribute')) {
      modifierInputs[key] = decoded;
    }
  }

  return { modifierInputs, inputAttributeMap, outputAttributeMap };
}

export function createBaseMeshSnapshot(
  raw: RawMeshData,
  materialsByAddr: Map<bigint, BlendMaterialData>,
  vertexGroupNames?: string[],
): GNBaseMeshSnapshot {
  let pointFloatAttrs: Record<string, Float32Array> | undefined;
  if (raw.pointFloatAttrs) {
    pointFloatAttrs = {};
    for (const [k, arr] of Object.entries(raw.pointFloatAttrs)) {
      pointFloatAttrs[k] = new Float32Array(arr);
    }
  }
  const vgNames =
    raw.vertexGroupNames && raw.vertexGroupNames.length > 0
      ? raw.vertexGroupNames
      : vertexGroupNames ?? [];
  if (raw.deformWeights && vgNames.length > 0 && vgNames.length <= 32 && raw.totVert > 0) {
    const arrays: Array<Float32Array | null> = new Array(vgNames.length).fill(null);
    for (let v = 0; v < raw.totVert; v++) {
      const entries = raw.deformWeights[v];
      if (!entries) continue;
      for (const e of entries) {
        if (e.groupIndex >= 0 && e.groupIndex < vgNames.length && e.weight > 1e-6) {
          let arr = arrays[e.groupIndex];
          if (!arr) {
            arr = new Float32Array(raw.totVert);
            arrays[e.groupIndex] = arr;
          }
          arr[v] = e.weight;
        }
      }
    }
    for (let g = 0; g < vgNames.length; g++) {
      const arr = arrays[g];
      if (arr && vgNames[g]) {
        if (!pointFloatAttrs) pointFloatAttrs = {};
        pointFloatAttrs[vgNames[g]] = arr;
      }
    }
  }
  return {
    name: raw.name,
    positionsBlender: new Float32Array(raw.positionsBlender),
    loopVerts: new Int32Array(raw.loopVerts),
    polyLoopStarts: new Int32Array(raw.polyLoopStarts),
    polyLoopCounts: new Int32Array(raw.polyLoopCounts),
    polyMatIndex: new Int16Array(raw.polyMatIndex),
    polySmooth: new Uint8Array(raw.polySmooth),
    loopUVsBlender: raw.loopUVsBlender ? new Float32Array(raw.loopUVsBlender) : null,
    materialNames: raw.materialSlots.map((a) => (a ? (materialsByAddr.get(a)?.name ?? null) : null)),
    ...(pointFloatAttrs ? { pointFloatAttrs } : {}),
  };
}

/**
 * Extracts a complete, serializable, engine-agnostic `ParsedGeoNodesProgram` from a
 * `NodesModifierData` block and all of its recursively nested `GeometryNodeGroup` trees.
 */
export function extractGeoNodesProgram(
  file: BlendFile,
  mod: StructReader,
  obj: BlendObjectData,
  baseMesh: RawMeshData,
  objectsByAddr: Map<bigint, BlendObjectData>,
  materialsByAddr: Map<bigint, BlendMaterialData>,
  rawMeshesByAddr: Map<bigint, RawMeshData>,
  objectRawMeshesByAddr?: Map<bigint, RawMeshData>,
): ParsedGeoNodesProgram | null {
  const ngAddr = mod.ptr('node_group');
  if (ngAddr === 0n) return null;

  const md = mod.sub('modifier') ?? mod;
  const modifierName = md.string('name') || 'GeometryNodes';

  const trees: Record<string, GNTreeIR> = {};
  const treeIdByAddr = new Map<bigint, string>();
  const referencedObjectAddrs = new Set<bigint>();
  const referencedCollectionAddrs = new Set<bigint>();
  let hasSceneTime = false;
  let hasSimulationZone = false;
  let hasRepeatZone = false;

  const visitTree = (addr: bigint, ownerAddress: bigint, depth: number): string | null => {
    if (addr === 0n || depth > 12) return null;
    const existing = treeIdByAddr.get(addr);
    if (existing) return existing;

    const nt = readPointerStruct(file, addr, 'bNodeTree', ownerAddress);
    if (!nt) return null;
    const treeOwner = nt.ownerAddress;
    const treeName = nt.idName(true) || `GeoNodes_${addr.toString(16)}`;
    const treeId = `t_${addr.toString(16)}`;
    treeIdByAddr.set(addr, treeId);

    const nodes: GNNodeIR[] = [];
    const nodeIdByAddr = new Map<bigint, string>();
    const sockIdentByAddr = new Map<bigint, string>();
    const availSocks = new Set<bigint>();
    let nCounter = 0;

    for (const nr of nt.listBase('nodes', 'bNode')) {
      const nAddr = nr.blockAddress;
      if (!nAddr) continue;
      const idname = nr.string('idname');
      if (idname === 'NodeFrame') continue;

      const nodeId = `n${nCounter++}`;
      nodeIdByAddr.set(nAddr, nodeId);

      const nFlag = nr.int('flag', 0);
      const muted = (nFlag & NODE_MUTED) !== 0;
      const custom1 = nr.int('custom1', 0);
      const custom2 = nr.int('custom2', 0);
      const identifier = nr.int('identifier', nCounter);
      const idPtr = nr.ptr('id');
      const storagePtr = nr.ptr('storage');

      if (idname === 'GeometryNodeInputSceneTime') hasSceneTime = true;
      if (idname === 'GeometryNodeSimulationInput' || idname === 'GeometryNodeSimulationOutput') {
        hasSimulationZone = true;
      }
      if (idname === 'GeometryNodeRepeatInput' || idname === 'GeometryNodeRepeatOutput') {
        hasRepeatZone = true;
      }

      const inputs: GNSocketIR[] = [];
      for (const sr of nr.listBase('inputs', 'bNodeSocket')) {
        const sAddr = sr.blockAddress;
        if (!sAddr) continue;
        const sFlag = sr.int('flag', 0);
        if ((sFlag & SOCK_UNAVAIL) !== 0) continue;
        const sIR = readSocketIR(
          file,
          sr,
          true,
          treeOwner,
          objectsByAddr,
          materialsByAddr,
          referencedObjectAddrs,
          referencedCollectionAddrs,
        );
        availSocks.add(sAddr);
        sockIdentByAddr.set(sAddr, sIR.identifier);
        inputs.push(sIR);
      }

      const outputs: GNSocketIR[] = [];
      for (const sr of nr.listBase('outputs', 'bNodeSocket')) {
        const sAddr = sr.blockAddress;
        if (!sAddr) continue;
        const sFlag = sr.int('flag', 0);
        if ((sFlag & SOCK_UNAVAIL) !== 0) continue;
        const sIR = readSocketIR(
          file,
          sr,
          false,
          treeOwner,
          objectsByAddr,
          materialsByAddr,
          referencedObjectAddrs,
          referencedCollectionAddrs,
        );
        availSocks.add(sAddr);
        sockIdentByAddr.set(sAddr, sIR.identifier);
        outputs.push(sIR);
      }

      // FunctionNodeInput* nodes store their constant value in `bNode.storage` (not output default_value!)
      if (storagePtr !== 0n && outputs.length > 0) {
        if (idname === 'FunctionNodeInputVector') {
          const iv = readPointerStruct(file, storagePtr, 'NodeInputVector', treeOwner);
          const vec = iv?.floatArray('vector') ?? [];
          if (vec.length >= 3) outputs[0].defaultValue = [vec[0], vec[1], vec[2]];
        } else if (idname === 'FunctionNodeInputInt') {
          const ii = readPointerStruct(file, storagePtr, 'NodeInputInt', treeOwner);
          if (ii) outputs[0].defaultValue = ii.int('integer', 0);
        } else if (idname === 'FunctionNodeInputBool') {
          const ib = readPointerStruct(file, storagePtr, 'NodeInputBool', treeOwner);
          if (ib) outputs[0].defaultValue = ib.int('boolean', 0) !== 0;
        } else if (idname === 'FunctionNodeInputColor') {
          const ic = readPointerStruct(file, storagePtr, 'NodeInputColor', treeOwner);
          const col = ic?.floatArray('color') ?? [];
          if (col.length >= 4) outputs[0].defaultValue = [col[0], col[1], col[2], col[3]];
        } else if (idname === 'FunctionNodeInputString') {
          const is = readPointerStruct(file, storagePtr, 'NodeInputString', treeOwner);
          const strPtr = is?.ptr('string') ?? 0n;
          if (strPtr !== 0n) {
            const sb = resolveBlock(file, strPtr, treeOwner);
            if (sb) outputs[0].defaultValue = readCStringFromSource(file.source, sb.dataOffset, sb.size);
          }
        }
      }

      let groupTreeId: string | null | undefined;
      let objectName: string | null | undefined;
      let collectionName: string | null | undefined;

      if (idname === 'GeometryNodeGroup' && idPtr !== 0n) {
        groupTreeId = visitTree(idPtr, 0n, depth + 1);
      } else if (idname === 'GeometryNodeObjectInfo' && idPtr !== 0n) {
        referencedObjectAddrs.add(idPtr);
        objectName = objectsByAddr.get(idPtr)?.name ?? readIdNameAtPtr(file, idPtr, treeOwner);
      } else if (idname === 'GeometryNodeCollectionInfo' && idPtr !== 0n) {
        referencedCollectionAddrs.add(idPtr);
        collectionName = readIdNameAtPtr(file, idPtr, treeOwner);
      }

      const storage = readNodeStorage(file, idname, storagePtr, custom1, custom2, treeOwner);

      nodes.push({
        id: nodeId,
        identifier,
        idname,
        name: nr.string('name') || idname,
        muted,
        custom1,
        custom2,
        ...(groupTreeId !== undefined ? { groupTreeId } : {}),
        ...(objectName !== undefined ? { objectName } : {}),
        ...(collectionName !== undefined ? { collectionName } : {}),
        ...(storage ? { storage } : {}),
        inputs,
        outputs,
      });
    }

    const links: GNLinkIR[] = [];
    for (const lr of nt.listBase('links', 'bNodeLink')) {
      const fn = lr.ptr('fromnode');
      const fs = lr.ptr('fromsock');
      const tn = lr.ptr('tonode');
      const ts = lr.ptr('tosock');
      if (!availSocks.has(fs) || !availSocks.has(ts)) continue;
      const fromNode = nodeIdByAddr.get(fn);
      const toNode = nodeIdByAddr.get(tn);
      if (!fromNode || !toNode) continue;
      const lFlag = lr.int('flag', 0);
      // NODE_LINK_MUTED = 0x200
      if ((lFlag & 0x200) !== 0) continue;
      links.push({
        fromNode,
        fromSocket: sockIdentByAddr.get(fs) ?? '',
        toNode,
        toSocket: sockIdentByAddr.get(ts) ?? '',
        multiInputSortId: lr.int('multi_input_sort_id', 0),
      });
    }

    // Preserve Blender multi-input link ordering
    links.sort((a, b) => (a.multiInputSortId ?? 0) - (b.multiInputSortId ?? 0));

    trees[treeId] = { id: treeId, name: treeName, nodes, links };
    return treeId;
  };

  const rootTreeId = visitTree(ngAddr, mod.ownerAddress, 0);
  if (!rootTreeId) return null;

  const { modifierInputs, inputAttributeMap, outputAttributeMap } = readModifierSettings(
    file,
    mod,
    objectsByAddr,
    materialsByAddr,
    referencedObjectAddrs,
    referencedCollectionAddrs,
  );

  const referencedObjects: Record<string, GNObjectRefSnapshot> = {};
  const referencedObjectNames: string[] = [];
  for (const obAddr of referencedObjectAddrs) {
    const refObj = objectsByAddr.get(obAddr);
    if (!refObj) continue;
    referencedObjectNames.push(refObj.name);
    const refRaw =
      refObj.type === 'MESH'
        ? (objectRawMeshesByAddr?.get(refObj.address) ?? rawMeshesByAddr.get(refObj.dataAddress))
        : undefined;
    referencedObjects[refObj.name] = {
      name: refObj.name,
      matrixWorldBlender: [...refObj.matrixWorldBlender],
      mesh:
        refRaw && refRaw.totVert <= 50_000
          ? createBaseMeshSnapshot(refRaw, materialsByAddr, refObj.vertexGroupNames)
          : null,
    };
  }

  // Extract deduplicated Collection snapshots for `GeometryNodeCollectionInfo` (recursively resolving
  // Collection Instances & child collections — e.g. oak tree branches, oak leaves, and moss fronds!)
  const collectionMeshes: Record<string, GNBaseMeshSnapshot> = {};
  const referencedCollections: Record<string, GNCollectionRefSnapshot> = {};

  const ensureCollectionMesh = (memObj: BlendObjectData): string | null => {
    const modRaw = objectRawMeshesByAddr?.get(memObj.address);
    const raw = modRaw ?? rawMeshesByAddr.get(memObj.dataAddress);
    if (!raw || raw.totPoly <= 0) return null;
    const key = modRaw ? `ob:${memObj.address.toString(16)}` : `me:${memObj.dataAddress.toString(16)}`;
    if (!collectionMeshes[key]) {
      collectionMeshes[key] = createBaseMeshSnapshot(raw, materialsByAddr, memObj.vertexGroupNames);
    }
    return key;
  };

  const collectInstancedMembers = (
    colAddr: bigint,
    parentMatB: number[],
    out: GNCollectionMemberSnapshot[],
    depth: number,
    visited: Set<bigint>,
  ) => {
    if (colAddr === 0n || depth > 8 || visited.has(colAddr)) return;
    visited.add(colAddr);
    const col = readPointerStruct(file, colAddr, 'Collection');
    if (!col) return;
    const ofsArr = col.has('instance_offset')
      ? col.floatArray('instance_offset')
      : col.floatArray('dupli_ofs');
    const ox = ofsArr[0] ?? 0, oy = ofsArr[1] ?? 0, oz = ofsArr[2] ?? 0;
    const baseMat =
      ox !== 0 || oy !== 0 || oz !== 0
        ? mat4Multiply(parentMatB, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -ox, -oy, -oz, 1])
        : parentMatB;

    for (const go of col.listBase('gobject', 'CollectionObject')) {
      const obAddr = go.ptr('ob');
      const memObj = obAddr !== 0n ? objectsByAddr.get(obAddr) : undefined;
      if (!memObj) continue;
      const matW = mat4Multiply(baseMat, memObj.matrixWorldBlender);
      if (memObj.type === 'MESH' && memObj.dataAddress !== 0n) {
        const meshKey = ensureCollectionMesh(memObj);
        if (meshKey) {
          out.push({
            objectName: memObj.name,
            objectAddressHex: memObj.address.toString(16),
            meshKey,
            matrixBlender: matW,
          });
        }
      } else if (memObj.instanceCollectionAddress !== 0n) {
        collectInstancedMembers(memObj.instanceCollectionAddress, matW, out, depth + 1, new Set(visited));
      }
    }
    for (const ch of col.listBase('children', 'CollectionChild')) {
      collectInstancedMembers(ch.ptr('collection'), baseMat, out, depth + 1, visited);
    }
  };

  for (const colAddr of referencedCollectionAddrs) {
    const col = readPointerStruct(file, colAddr, 'Collection');
    if (!col) continue;
    const colName = col.idName(true);
    if (!colName || referencedCollections[colName]) continue;
    const ofsArr = col.has('instance_offset')
      ? col.floatArray('instance_offset')
      : col.floatArray('dupli_ofs');
    const instanceOffset: [number, number, number] = [ofsArr[0] ?? 0, ofsArr[1] ?? 0, ofsArr[2] ?? 0];
    const children: GNCollectionMemberSnapshot[][] = [];
    const ident = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

    // Direct objects (each object / Collection Instance becomes a pickable child entry!)
    for (const go of col.listBase('gobject', 'CollectionObject')) {
      const obAddr = go.ptr('ob');
      const memObj = obAddr !== 0n ? objectsByAddr.get(obAddr) : undefined;
      if (!memObj) continue;
      const group: GNCollectionMemberSnapshot[] = [];
      if (memObj.type === 'MESH' && memObj.dataAddress !== 0n) {
        const meshKey = ensureCollectionMesh(memObj);
        if (meshKey) {
          group.push({
            objectName: memObj.name,
            objectAddressHex: memObj.address.toString(16),
            meshKey,
            matrixBlender: [...memObj.matrixWorldBlender],
          });
        }
      } else if (memObj.instanceCollectionAddress !== 0n) {
        collectInstancedMembers(memObj.instanceCollectionAddress, memObj.matrixWorldBlender, group, 0, new Set());
      }
      if (group.length > 0) children.push(group);
    }

    // Child collections (each child collection becomes a child group)
    for (const ch of col.listBase('children', 'CollectionChild')) {
      const childColAddr = ch.ptr('collection');
      if (childColAddr === 0n) continue;
      const group: GNCollectionMemberSnapshot[] = [];
      collectInstancedMembers(childColAddr, ident, group, 0, new Set());
      if (group.length > 0) children.push(group);
    }

    referencedCollections[colName] = { name: colName, instanceOffset, children };
  }

  const hasCols = Object.keys(referencedCollections).length > 0;
  const hasInputAttrs = Object.keys(inputAttributeMap).length > 0;

  return {
    objectName: obj.name,
    modifierName,
    nodeGroupName: trees[rootTreeId].name,
    rootTreeId,
    trees,
    modifierInputs,
    ...(hasInputAttrs ? { inputAttributeMap } : {}),
    outputAttributeMap,
    hasSceneTime,
    hasSimulationZone,
    hasRepeatZone,
    referencedObjectNames,
    referencedObjects,
    ...(hasCols ? { referencedCollections, collectionMeshes } : {}),
    objectMatrixBlender: [...obj.matrixWorldBlender],
    baseMesh: createBaseMeshSnapshot(baseMesh, materialsByAddr, obj.vertexGroupNames),
    materialIdByName: {},
  };
}
