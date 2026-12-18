import { readBlockStruct, readPointerStruct } from './sdna.js';
import type {
  BlendFile,
  BlendImageData,
  ColorRampStop,
  ProceduralLinkIR,
  ProceduralNodeIR,
  ProceduralNodeSocketIR,
  ProceduralShaderIR,
} from '../core/types.js';

const PROCEDURAL_GENERATOR_NODES = new Set([
  'ShaderNodeTexNoise',
  'ShaderNodeTexVoronoi',
  'ShaderNodeTexWave',
  'ShaderNodeTexChecker',
  'ShaderNodeTexGradient',
  'ShaderNodeTexMagic',
  'ShaderNodeTexBrick',
  'ShaderNodeTexMusgrave',
  'ShaderNodeTexWhiteNoise',
  'ShaderNodeFresnel',
  'ShaderNodeLayerWeight',
  'ShaderNodeAmbientOcclusion',
]);

function mapSocketType(typeCode: number): ProceduralNodeSocketIR['type'] {
  switch (typeCode) {
    case 0:
      return 'float';
    case 1:
      return 'vector';
    case 2:
      return 'rgba';
    case 3:
      return 'shader';
    case 4:
      return 'boolean';
    case 6:
      return 'int';
    default:
      return 'unknown';
  }
}

function readColorBand(
  file: BlendFile,
  addr: bigint,
  ownerAddress: bigint,
): ProceduralNodeIR['colorRamp'] | undefined {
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

  for (let i = 0; i < tot; i++) {
    const base = cb.baseOffset + dataField.offset + i * cbDataStruct.size;
    stops.push({
      position: file.view.getFloat32(base + posOff, le),
      color: [
        file.view.getFloat32(base + rOff, le),
        file.view.getFloat32(base + gOff, le),
        file.view.getFloat32(base + bOff, le),
        file.view.getFloat32(base + aOff, le),
      ],
    });
  }
  stops.sort((a, b) => a.position - b.position);
  return { interpolation: ipotype, stops };
}

function readSocketDefault(
  file: BlendFile,
  socketType: number,
  defaultValAddr: bigint,
  ownerAddress: bigint,
): number | number[] | boolean | null {
  if (defaultValAddr === 0n) return null;
  switch (socketType) {
    case 0:
      return (
        readPointerStruct(file, defaultValAddr, 'bNodeSocketValueFloat', ownerAddress)?.float(
          'value',
          0,
        ) ?? null
      );
    case 1: {
      const arr =
        readPointerStruct(file, defaultValAddr, 'bNodeSocketValueVector', ownerAddress)?.floatArray(
          'value',
        ) ?? [];
      return arr.length >= 3 ? [arr[0], arr[1], arr[2]] : null;
    }
    case 2: {
      const arr =
        readPointerStruct(file, defaultValAddr, 'bNodeSocketValueRGBA', ownerAddress)?.floatArray(
          'value',
        ) ?? [];
      return arr.length >= 4 ? [arr[0], arr[1], arr[2], arr[3]] : null;
    }
    case 4: {
      const b = readPointerStruct(file, defaultValAddr, 'bNodeSocketValueBoolean', ownerAddress);
      return b ? b.int('value', 0) !== 0 : null;
    }
    case 6:
      return (
        readPointerStruct(file, defaultValAddr, 'bNodeSocketValueInt', ownerAddress)?.int(
          'value',
          0,
        ) ?? null
      );
    default:
      return null;
  }
}

/**
 * Serializes a Blender material `bNodeTree` into a clean, JSON-serializable Intermediate Representation (IR)
 * suitable for Three.js TSL `NodeMaterial` or WebGL GLSL procedural shader compilation.
 */
export function serializeProceduralShaderTree(
  file: BlendFile,
  materialName: string,
  nodeTreeAddr: bigint,
  images: Map<bigint, BlendImageData>,
  offsetToAddr: Map<number, bigint>,
  ownerAddress = 0n,
): ProceduralShaderIR | null {
  if (nodeTreeAddr === 0n) return null;
  const nt = readPointerStruct(file, nodeTreeAddr, 'bNodeTree', ownerAddress);
  if (!nt) return null;
  const treeOwner = nt.ownerAddress;

  const nodes: ProceduralNodeIR[] = [];
  const nodeIdByAddr = new Map<bigint, string>();
  const socketNameByAddr = new Map<bigint, string>();
  let outputNodeId: string | null = null;
  let hasProceduralGenerator = false;

  const nodeReaders = nt.listBase('nodes', 'bNode');
  let counter = 0;

  for (const nr of nodeReaders) {
    const addr = offsetToAddr.get(nr.baseOffset);
    if (!addr) continue;

    const id = `n${counter++}`;
    const idname = nr.string('idname');
    const name = nr.string('name') || idname;
    nodeIdByAddr.set(addr, id);

    if (idname === 'ShaderNodeOutputMaterial' && !outputNodeId) {
      outputNodeId = id;
    }
    if (PROCEDURAL_GENERATOR_NODES.has(idname)) {
      hasProceduralGenerator = true;
    }

    const readSockets = (field: 'inputs' | 'outputs'): ProceduralNodeSocketIR[] => {
      const list: ProceduralNodeSocketIR[] = [];
      for (const sr of nr.listBase(field, 'bNodeSocket')) {
        const sAddr = offsetToAddr.get(sr.baseOffset);
        const sName = sr.string('name');
        const sIdent = sr.string('identifier') || sName;
        if (sAddr) socketNameByAddr.set(sAddr, sIdent);
        const stype = sr.int('type', -1);
        list.push({
          name: sName,
          identifier: sIdent,
          type: mapSocketType(stype),
          defaultValue:
            field === 'inputs'
              ? readSocketDefault(file, stype, sr.ptr('default_value'), treeOwner)
              : null,
        });
      }
      return list;
    };

    const nodeIR: ProceduralNodeIR = {
      id,
      idname,
      name,
      custom1: nr.int('custom1', 0),
      custom2: nr.int('custom2', 0),
      inputs: readSockets('inputs'),
      outputs: readSockets('outputs'),
    };

    const idPtr = nr.ptr('id');
    if (idname === 'ShaderNodeTexImage' && idPtr !== 0n) {
      const img = images.get(idPtr);
      if (img) {
        nodeIR.imageName = img.name;
        nodeIR.imageAddress = img.address.toString(16);
      }
    }

    const storagePtr = nr.ptr('storage');
    if (idname === 'ShaderNodeValToRGB' && storagePtr !== 0n) {
      nodeIR.colorRamp = readColorBand(file, storagePtr, treeOwner);
    } else if (idname === 'ShaderNodeMapping' && storagePtr !== 0n) {
      const tm = readPointerStruct(file, storagePtr, 'TexMapping', treeOwner);
      if (tm) {
        const loc = tm.floatArray('loc');
        const rot = tm.floatArray('rot');
        const scl = tm.floatArray('size');
        nodeIR.texMapping = {
          loc: [loc[0] ?? 0, loc[1] ?? 0, loc[2] ?? 0],
          rot: [rot[0] ?? 0, rot[1] ?? 0, rot[2] ?? 0],
          scale: [scl[0] ?? 1, scl[1] ?? 1, scl[2] ?? 1],
          type: tm.int('type', 0),
        };
      }
    } else if (idname === 'ShaderNodeTexNoise' && storagePtr !== 0n) {
      const ns = readPointerStruct(file, storagePtr, 'NodeTexNoise', treeOwner);
      nodeIR.noiseDimensions = ns?.int('dimensions', 3) ?? 3;
    } else if (idname === 'ShaderNodeTexVoronoi' && storagePtr !== 0n) {
      const vs = readPointerStruct(file, storagePtr, 'NodeTexVoronoi', treeOwner);
      nodeIR.voronoiFeature = vs?.int('feature', 0) ?? 0;
      nodeIR.voronoiDistance = vs?.int('distance', 0) ?? 0;
    } else if (idname === 'ShaderNodeTexWave' && storagePtr !== 0n) {
      const ws = readPointerStruct(file, storagePtr, 'NodeTexWave', treeOwner);
      nodeIR.waveType = ws?.int('wave_type', 0) ?? 0;
      nodeIR.waveProfile = ws?.int('wave_profile', 0) ?? 0;
    }

    nodes.push(nodeIR);
  }

  const links: ProceduralLinkIR[] = [];
  for (const lr of nt.listBase('links', 'bNodeLink')) {
    const fn = lr.ptr('fromnode');
    const fs = lr.ptr('fromsock');
    const tn = lr.ptr('tonode');
    const ts = lr.ptr('tosock');
    const fromNode = nodeIdByAddr.get(fn);
    const toNode = nodeIdByAddr.get(tn);
    if (!fromNode || !toNode) continue;
    links.push({
      fromNode,
      fromSocket: socketNameByAddr.get(fs) ?? '',
      toNode,
      toSocket: socketNameByAddr.get(ts) ?? '',
    });
  }

  void readBlockStruct;

  return {
    materialName,
    isProcedural: hasProceduralGenerator,
    outputNodeId,
    nodes,
    links,
  };
}
