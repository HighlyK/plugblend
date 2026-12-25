/**
 * @module parser/hair-curves
 * Pure TypeScript, engine-agnostic parser & evaluator for Blender 3.3–5.3+
 * new-generation `CV` (`Curves` / `CurvesGeometry`) Hair & Fur systems.
 *
 * Dynamically resolves `Curves`, `CurvesGeometry`, `AttributeStorage` (Blender 5.0+)
 * and `CustomDataLayer` (Blender 3.3–4.5) via SDNA, inspects attached Hair Asset
 * `NodesModifierData` stacks (`Set Hair Curve Profile`, `Interpolate Hair Curves`,
 * `Trim Hair Curves`, `Clump`, `Curl`, `Frizz`, `Noise`, `Surface Deform`), applies
 * surface vertex-group density masks and exact LBS posed `Surface Deform`, projects
 * missing `surface_uv_coordinate` UVs onto the hero surface mesh, and builds compact
 * tapered 3D ribbon `BlendMeshData` with `hair_intercept`, `hair_random`, and
 * `hair_length` custom shader attributes for smooth 60 FPS WebGL rendering.
 */
import type {
  BlendArmatureData,
  BlendBlock,
  BlendFile,
  BlendMaterialData,
  BlendMeshData,
  BlendObjectData,
  BlendPrimitive,
  RawMeshData,
} from '../core/types.js';
import {
  mat4Identity,
  mat4Invert,
  mat4Multiply,
} from '../utils/math.js';
import { computePosedBoneMatricesBlender } from './rigging.js';
import {
  readBlockStruct,
  readCStringFromSource,
  readPointerArray,
  readPointerStruct,
  resolveBlock,
  StructReader,
} from './sdna.js';

interface ParsedCurvesDatablock {
  name: string;
  address: bigint;
  pointCount: number;
  curveCount: number;
  curveOffsets: Int32Array;
  positionsBlender: Float32Array;
  radii: Float32Array | null;
  surfaceUVs: Float32Array | null;
  surfaceNormals: Float32Array | null;
  surfaceObjectAddress: bigint;
  surfaceUvMapName: string;
  materialSlots: (bigint | null)[];
}

interface HairModifierStack {
  profileRadius: number;
  profileFactorMin: number;
  profileFactorMax: number;
  profileShape: number;
  hasInterpolate: boolean;
  interpolateDensity: number;
  densityMaskAttr: string;
  surfaceUvMapAttr: string;
  trimFactors: Array<{ factor: number; maskAttr: string; hasNoiseMask: boolean }>;
  frizzDistance: number;
  noiseDistance: number;
  curlRadius: number;
  curlFrequency: number;
  clumpFactor: number;
  hasSurfaceDeform: boolean;
}

interface SurfaceMeshCache {
  meshAddr: bigint;
  objAddr: bigint;
  uvMapName: string;
  rawMesh: RawMeshData;
  /** Per-vertex UV (length `totVert * 2`) in Blender `[0..1]` UV space. */
  vertUVs: Float32Array;
  /** Per-vertex normal in `surfaceObj` local Blender space. */
  vertNormals: Float32Array;
  /** Exact 3D spatial hash over rest-pose `rawMesh.positionsBlender` for O(1) curve-root attachment. */
  restSpatial3D: Spatial3DHash;
  /** Vertex group name -> index lookup. */
  vgIndexByName: Map<string, number>;
  /** Posed bone skinning delta matrices in `surfaceObj` local Blender space (or null if unskinned/rest). */
  skinBoneDeltasLocal: number[][] | null;
  /** Vertex group index -> armature bone index (for LBS Surface Deform). */
  vgToBone: Int32Array | null;
  /** Posed world-space vertex positions (computed lazily for nearest-3D UV projection). */
  posedWorldPositions: Float32Array | null;
}

const HOST_LITTLE_ENDIAN = new Uint8Array(new Uint32Array([0x01020304]).buffer)[0] === 0x04;

function readInt32ArrayFast(
  file: BlendFile,
  dataOffset: number,
  count: number,
  le: boolean,
): Int32Array {
  const out = new Int32Array(count);
  const byteLen = count * 4;
  if (le === HOST_LITTLE_ENDIAN) {
    const raw = file.source.readBytes(dataOffset, byteLen);
    new Uint8Array(out.buffer).set(raw);
    return out;
  }
  const { view, offset } = file.source.sliceView(dataOffset, byteLen);
  for (let i = 0; i < count; i++) out[i] = view.getInt32(offset + i * 4, le);
  return out;
}

function readFloat32ArrayFast(
  file: BlendFile,
  dataOffset: number,
  count: number,
  le: boolean,
): Float32Array {
  const out = new Float32Array(count);
  const byteLen = count * 4;
  if (le === HOST_LITTLE_ENDIAN) {
    const raw = file.source.readBytes(dataOffset, byteLen);
    new Uint8Array(out.buffer).set(raw);
    return out;
  }
  const { view, offset } = file.source.sliceView(dataOffset, byteLen);
  for (let i = 0; i < count; i++) out[i] = view.getFloat32(offset + i * 4, le);
  return out;
}

function hash01(seed: number): number {
  let x = (seed | 0) ^ 0x9e3779b9;
  x = Math.imul(x ^ (x >>> 16), 0x85ebca6b);
  x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35);
  x = (x ^ (x >>> 16)) >>> 0;
  return x / 4294967296;
}

function readSocketTypedValue(
  file: BlendFile,
  dvAddr: bigint,
  ownerAddress: bigint,
): { num?: number; bool?: boolean; str?: string } {
  if (dvAddr === 0n) return {};
  const blk = resolveBlock(file, dvAddr, ownerAddress);
  if (!blk) return {};
  const stName = file.dna.structs[blk.sdnaIndex]?.name ?? '';
  const reader = readBlockStruct(file, blk);
  if (!reader) return {};

  if (stName === 'bNodeSocketValueFloat') {
    return { num: reader.float('value', 0) };
  }
  if (stName === 'bNodeSocketValueInt') {
    return { num: reader.int('value', 0) };
  }
  if (stName === 'bNodeSocketValueBoolean') {
    return { bool: reader.int('value', 0) !== 0 };
  }
  if (stName === 'bNodeSocketValueString') {
    return { str: reader.string('value') };
  }
  return {};
}

function readIdPropertyMap(
  file: BlendFile,
  idpAddr: bigint,
  ownerAddress: bigint,
): Record<string, string | number | boolean> {
  const out: Record<string, string | number | boolean> = {};
  if (idpAddr === 0n) return out;
  const root = readPointerStruct(file, idpAddr, 'IDProperty', ownerAddress);
  if (!root) return out;
  const rootData = root.sub('data');
  if (!rootData) return out;
  const le = file.header.endianness === 'little';

  for (const prop of rootData.listBase('group', 'IDProperty')) {
    const name = prop.string('name');
    if (!name) continue;
    const type = prop.int('type', -1);
    const pd = prop.sub('data');
    if (!pd) continue;

    if (type === 0) {
      // IDP_STRING
      const sPtr = pd.ptr('pointer');
      const sBlk = resolveBlock(file, sPtr, ownerAddress);
      if (sBlk) {
        out[name] = readCStringFromSource(file.source, sBlk.dataOffset, sBlk.size);
      }
    } else if (type === 1) {
      // IDP_INT
      out[name] = pd.int('val', 0);
    } else if (type === 2) {
      // IDP_FLOAT (stored in `val` union field)
      const valField = pd.struct.fieldMap.get('val');
      if (valField) {
        out[name] = file.source.getFloat32(pd.baseOffset + valField.offset, le);
      }
    } else if (type === 8) {
      // IDP_DOUBLE
      const valField = pd.struct.fieldMap.get('val');
      if (valField) {
        out[name] = file.source.getFloat64(pd.baseOffset + valField.offset, le);
      }
    } else if (type === 10) {
      // IDP_BOOLEAN
      out[name] = pd.int('val', 0) !== 0;
    }
  }
  return out;
}

function readTreeInterfaceSocketNames(
  file: BlendFile,
  ntReader: StructReader,
): Map<string, string> {
  const map = new Map<string, string>();
  const ti = ntReader.sub('tree_interface');
  if (!ti) return map;
  const owner = ntReader.ownerAddress;

  const walkPanel = (panelAddr: bigint, depth = 0) => {
    if (panelAddr === 0n || depth > 8) return;
    const pb = resolveBlock(file, panelAddr, owner);
    if (!pb) return;
    const pr = readBlockStruct(file, pb);
    if (!pr) return;
    const count = pr.int('items_num', 0);
    const arrAddr = pr.ptr('items_array');
    if (count <= 0 || arrAddr === 0n) return;
    const itemAddrs = readPointerArray(file, arrAddr, count, owner);
    for (const ia of itemAddrs) {
      if (ia === 0n) continue;
      const ib = resolveBlock(file, ia, owner);
      if (!ib) continue;
      const stName = file.dna.structs[ib.sdnaIndex]?.name ?? '';
      if (stName === 'bNodeTreeInterfaceSocket') {
        const sr = readBlockStruct(file, ib);
        if (!sr) continue;
        const nameBlk = resolveBlock(file, sr.ptr('name'), owner);
        const idBlk = resolveBlock(file, sr.ptr('identifier'), owner);
        if (nameBlk && idBlk) {
          const name = readCStringFromSource(file.source, nameBlk.dataOffset, nameBlk.size);
          const ident = readCStringFromSource(file.source, idBlk.dataOffset, idBlk.size);
          if (ident && name) map.set(ident, name);
        }
      } else if (stName === 'bNodeTreeInterfacePanel') {
        walkPanel(ia, depth + 1);
      }
    }
  };

  walkPanel(ti.ptr('root_panel'), 0);
  return map;
}

/**
 * Checks whether a `bNodeTree` (or nested `GeometryNodeGroup`) contains a node of `targetIdname`.
 */
function nodeTreeContainsIdname(
  file: BlendFile,
  ntAddr: bigint,
  targetIdname: string,
  visited = new Set<bigint>(),
  depth = 0,
): boolean {
  if (ntAddr === 0n || depth > 5 || visited.has(ntAddr)) return false;
  visited.add(ntAddr);
  const nt = readPointerStruct(file, ntAddr, 'bNodeTree');
  if (!nt) return false;
  for (const nr of nt.listBase('nodes', 'bNode')) {
    const idn = nr.string('idname');
    if (idn === targetIdname) return true;
    if (idn === 'GeometryNodeGroup') {
      const subId = nr.ptr('id');
      if (subId !== 0n && nodeTreeContainsIdname(file, subId, targetIdname, visited, depth + 1)) {
        return true;
      }
    }
  }
  return false;
}

interface ActiveGroupCall {
  groupName: string;
  groupAddr: bigint;
  params: Record<string, { num?: number; bool?: boolean; str?: string; attrName?: string; hasNoise?: boolean }>;
}

/**
 * Traces backwards from `NodeGroupOutput` inside a wrapper node tree to extract ONLY
 * active `GeometryNodeGroup` calls along with their constant & `InputNamedAttribute` inputs.
 */
function inspectWrapperActiveGroups(
  file: BlendFile,
  ntReader: StructReader,
): ActiveGroupCall[] {
  const owner = ntReader.ownerAddress;
  interface WNode {
    addr: bigint;
    idname: string;
    idPtr: bigint;
    inputs: Array<{ addr: bigint; name: string; val: { num?: number; bool?: boolean; str?: string } }>;
  }
  const nodes = new Map<bigint, WNode>();
  let outputAddr = 0n;
  for (const nr of ntReader.listBase('nodes', 'bNode')) {
    const addr = nr.blockAddress;
    if (!addr) continue;
    const idname = nr.string('idname');
    if (idname === 'NodeGroupOutput') outputAddr = addr;
    const inputs: WNode['inputs'] = [];
    for (const sr of nr.listBase('inputs', 'bNodeSocket')) {
      const sAddr = sr.blockAddress;
      if (!sAddr) continue;
      inputs.push({
        addr: sAddr,
        name: sr.string('name'),
        val: readSocketTypedValue(file, sr.ptr('default_value'), owner),
      });
    }
    nodes.set(addr, { addr, idname, idPtr: nr.ptr('id'), inputs });
  }

  const linkByToSock = new Map<bigint, bigint>();
  for (const lr of ntReader.listBase('links', 'bNodeLink')) {
    const fn = lr.ptr('fromnode');
    const ts = lr.ptr('tosock');
    if (fn !== 0n && ts !== 0n) linkByToSock.set(ts, fn);
  }

  const findUpstreamAttrOrNoise = (
    nodeAddr: bigint,
    depth = 0,
    seen = new Set<bigint>(),
  ): { attrName?: string; hasNoise: boolean } => {
    if (depth > 8 || seen.has(nodeAddr)) return { hasNoise: false };
    seen.add(nodeAddr);
    const nd = nodes.get(nodeAddr);
    if (!nd) return { hasNoise: false };
    if (nd.idname === 'GeometryNodeInputNamedAttribute') {
      const nameSock = nd.inputs.find((s) => s.name === 'Name');
      return { attrName: nameSock?.val.str || undefined, hasNoise: false };
    }
    let hasNoise =
      nd.idname === 'ShaderNodeTexNoise' ||
      nd.idname === 'FunctionNodeRandomValue' ||
      nd.idname === 'ShaderNodeTexVoronoi';
    let attrName: string | undefined;
    for (const inp of nd.inputs) {
      const up = linkByToSock.get(inp.addr);
      if (!up) continue;
      const res = findUpstreamAttrOrNoise(up, depth + 1, seen);
      if (res.attrName && !attrName) attrName = res.attrName;
      if (res.hasNoise) hasNoise = true;
    }
    return { attrName, hasNoise };
  };

  // Walk backwards from NodeGroupOutput to collect only active reachable GeometryNodeGroup nodes
  const reachable = new Set<bigint>();
  const orderedGroups: WNode[] = [];
  const walkBack = (addr: bigint) => {
    if (reachable.has(addr)) return;
    reachable.add(addr);
    const nd = nodes.get(addr);
    if (!nd) return;
    for (const inp of nd.inputs) {
      const up = linkByToSock.get(inp.addr);
      if (up) walkBack(up);
    }
    if (nd.idname === 'GeometryNodeGroup' && nd.idPtr !== 0n) {
      orderedGroups.push(nd);
    }
  };
  if (outputAddr !== 0n) walkBack(outputAddr);

  const calls: ActiveGroupCall[] = [];
  for (const gn of orderedGroups) {
    const subNt = readPointerStruct(file, gn.idPtr, 'bNodeTree');
    const groupName = subNt?.idName(true) ?? '';
    const params: ActiveGroupCall['params'] = {};
    for (const inp of gn.inputs) {
      if (inp.name === 'Geometry' || inp.name === 'Curves' || inp.name === 'Surface') continue;
      const up = linkByToSock.get(inp.addr);
      if (up) {
        const src = nodes.get(up);
        if (src && src.idname !== 'NodeGroupInput') {
          const traced = findUpstreamAttrOrNoise(up);
          params[inp.name] = {
            ...inp.val,
            attrName: traced.attrName,
            hasNoise: traced.hasNoise,
          };
          continue;
        }
      }
      params[inp.name] = { ...inp.val };
    }
    calls.push({ groupName, groupAddr: gn.idPtr, params });
  }

  return calls;
}

/**
 * Inspects all render-enabled `NodesModifierData` modifiers on a `CV` (`Curves`) object
 * and resolves Blender's built-in Hair Asset node groups (direct or `.wrapper` form).
 */
function inspectHairModifierStack(file: BlendFile, obj: BlendObjectData): HairModifierStack {
  const stack: HairModifierStack = {
    profileRadius: 0.00025,
    profileFactorMin: 0.05,
    profileFactorMax: 1.0,
    profileShape: 0.5,
    hasInterpolate: false,
    interpolateDensity: 0,
    densityMaskAttr: '',
    surfaceUvMapAttr: '',
    trimFactors: [],
    frizzDistance: 0,
    noiseDistance: 0,
    curlRadius: 0,
    curlFrequency: 1,
    clumpFactor: 0,
    hasSurfaceDeform: false,
  };

  const obBlock = resolveBlock(file, obj.address);
  if (!obBlock) return stack;
  const obReader = readBlockStruct(file, obBlock);
  if (!obReader) return stack;

  const applyHairOp = (
    opNameLower: string,
    ntAddr: bigint,
    namedParams: Record<string, { num?: number; bool?: boolean; str?: string; attrName?: string; hasNoise?: boolean }>,
  ) => {
    if (
      opNameLower.includes('surface deform') ||
      nodeTreeContainsIdname(file, ntAddr, 'GeometryNodeDeformCurvesOnSurface')
    ) {
      stack.hasSurfaceDeform = true;
      return;
    }

    if (opNameLower.includes('profile')) {
      const r = namedParams['Radius']?.num;
      if (typeof r === 'number' && Number.isFinite(r) && r > 0) stack.profileRadius = r;
      const fMin = namedParams['Factor Min']?.num;
      if (typeof fMin === 'number' && Number.isFinite(fMin)) stack.profileFactorMin = Math.max(0.02, fMin);
      const fMax = namedParams['Factor Max']?.num;
      if (typeof fMax === 'number' && Number.isFinite(fMax) && fMax > 0) stack.profileFactorMax = fMax;
      const sh = namedParams['Shape']?.num;
      if (typeof sh === 'number' && Number.isFinite(sh)) stack.profileShape = sh;
      return;
    }

    if (opNameLower.includes('interpolate')) {
      stack.hasInterpolate = true;
      const dens = namedParams['Density']?.num;
      if (typeof dens === 'number' && Number.isFinite(dens) && dens > 0) {
        stack.interpolateDensity = Math.max(stack.interpolateDensity, dens);
      }
      const maskAttr = namedParams['Density Mask']?.attrName || namedParams['Mask']?.attrName || '';
      if (maskAttr) stack.densityMaskAttr = maskAttr;
      const uvAttr = namedParams['Surface UV Map']?.attrName || namedParams['Surface UV Map']?.str || '';
      if (uvAttr) stack.surfaceUvMapAttr = uvAttr;
      return;
    }

    if (opNameLower.includes('trim')) {
      const lf = namedParams['Length Factor']?.num;
      const maskAttr = namedParams['Mask']?.attrName || '';
      const hasNoiseMask = Boolean(namedParams['Mask']?.hasNoise);
      if (typeof lf === 'number' && Number.isFinite(lf) && lf > 0) {
        stack.trimFactors.push({ factor: lf, maskAttr, hasNoiseMask });
      }
      return;
    }

    if (opNameLower.includes('frizz')) {
      const dist = namedParams['Distance']?.num ?? 0;
      const fac = namedParams['Factor']?.num ?? 1;
      if (dist > 0 && fac > 0) {
        stack.frizzDistance = Math.min(0.02, stack.frizzDistance + dist * Math.min(1, fac));
      }
      return;
    }

    if (opNameLower.includes('noise')) {
      const dist = namedParams['Distance']?.num ?? 0;
      const fac = namedParams['Factor']?.num ?? 1;
      if (dist > 0 && fac > 0) {
        stack.noiseDistance = Math.min(0.025, stack.noiseDistance + dist * Math.min(1, fac));
      }
      return;
    }

    if (opNameLower.includes('curl')) {
      const rad = namedParams['Radius']?.num ?? 0;
      const fac = namedParams['Factor']?.num ?? 1;
      const freq = namedParams['Frequency']?.num ?? 1;
      if (rad > 0 && fac > 0) {
        stack.curlRadius = Math.max(stack.curlRadius, Math.min(0.015, rad * Math.min(1, fac)));
        stack.curlFrequency = Math.max(0.5, Math.min(8, freq));
      }
      return;
    }

    if (opNameLower.includes('clump')) {
      const fac = namedParams['Clump Factor']?.num ?? namedParams['Factor']?.num ?? 0;
      if (fac > 0) {
        stack.clumpFactor = Math.max(stack.clumpFactor, Math.min(0.75, fac));
      }
    }
  };

  let modIdx = 0;
  for (const mr of obReader.listBase('modifiers')) {
    const info = obj.modifiers[modIdx++];
    const md = mr.sub('modifier') ?? mr;
    const mode = md.int('mode', 3);
    const enabledRender = (mode & 2) !== 0;
    if (!enabledRender) {
      if (info) info.evaluated = true;
      continue;
    }

    if (mr.struct.name !== 'NodesModifierData') continue;
    const ngAddr = mr.ptr('node_group');
    if (ngAddr === 0n) continue;
    const ntReader = readPointerStruct(file, ngAddr, 'bNodeTree');
    if (!ntReader) continue;

    const ngName = ntReader.idName(true) || info?.name || '';
    const ngLower = ngName.toLowerCase();

    // Read direct NodesModifierData.settings.properties mapped through tree_interface
    const setSub = mr.sub('settings');
    const idpAddr = setSub ? setSub.ptr('properties') : mr.ptr('settings');
    const rawProps = readIdPropertyMap(file, idpAddr, obReader.ownerAddress);
    const sockNames = readTreeInterfaceSocketNames(file, ntReader);

    const directNamed: ActiveGroupCall['params'] = {};
    for (const [k, v] of Object.entries(rawProps)) {
      if (k.endsWith('_use_attribute')) continue;
      if (k.endsWith('_attribute_name')) {
        const base = k.slice(0, -'_attribute_name'.length);
        const useFlag = rawProps[`${base}_use_attribute`];
        if (useFlag && typeof v === 'string' && v.length > 0) {
          const label = sockNames.get(base) ?? base;
          directNamed[label] = { ...(directNamed[label] ?? {}), attrName: v };
        }
        continue;
      }
      const label = sockNames.get(k) ?? k;
      if (typeof v === 'number') directNamed[label] = { ...(directNamed[label] ?? {}), num: v };
      else if (typeof v === 'boolean') directNamed[label] = { ...(directNamed[label] ?? {}), bool: v };
      else if (typeof v === 'string') directNamed[label] = { ...(directNamed[label] ?? {}), str: v };
    }

    if (ngLower.includes('.wrapper') || Object.keys(rawProps).length === 0) {
      const activeCalls = inspectWrapperActiveGroups(file, ntReader);
      if (activeCalls.length > 0) {
        for (const call of activeCalls) {
          applyHairOp(call.groupName.toLowerCase(), call.groupAddr, call.params);
        }
      } else {
        applyHairOp(ngLower, ngAddr, directNamed);
      }
    } else {
      applyHairOp(ngLower, ngAddr, directNamed);
    }

    if (info) info.evaluated = true;
  }

  return stack;
}

/**
 * Reads a Blender 3.3–5.3+ `CV` (`Curves`) datablock dynamically via SDNA.
 */
function readCurvesDatablock(file: BlendFile, block: BlendBlock): ParsedCurvesDatablock | null {
  const cv = readBlockStruct(file, block);
  if (!cv) return null;

  const geom = cv.sub('geometry');
  if (!geom) return null;

  const pointCount = geom.int('point_size', geom.int('point_num', 0));
  const curveCount = geom.int('curve_size', geom.int('curve_num', 0));
  if (pointCount <= 1 || curveCount <= 0) return null;

  const owner = cv.ownerAddress;
  const le = file.header.endianness === 'little';

  const offsetsBlk = resolveBlock(file, geom.ptr('curve_offsets'), owner);
  if (!offsetsBlk || offsetsBlk.size < (curveCount + 1) * 4) return null;

  const curveOffsets = readInt32ArrayFast(file, offsetsBlk.dataOffset, curveCount + 1, le);

  // Locate `position`, `radius`, `surface_uv_coordinate`, `surface_normal` from AttributeStorage or CustomData
  let posBlock: BlendBlock | null = null;
  let radiusBlock: BlendBlock | null = null;
  let uvBlock: BlendBlock | null = null;
  let normBlock: BlendBlock | null = null;

  const storage = geom.sub('attribute_storage');
  if (storage) {
    const count = storage.int('dna_attributes_num', 0);
    const attrsAddr = storage.ptr('dna_attributes');
    const attrsBlk = count > 0 && attrsAddr !== 0n ? resolveBlock(file, attrsAddr, owner) : undefined;
    const attrSt = file.dna.structsByName.get('Attribute');
    if (attrsBlk && attrSt) {
      const actual = Math.min(count, Math.floor(attrsBlk.size / attrSt.size));
      for (let i = 0; i < actual; i++) {
        const ar = new StructReader(file, attrSt, attrsBlk.dataOffset + i * attrSt.size, owner);
        const nameBlk = resolveBlock(file, ar.ptr('name'), owner);
        const attrName = nameBlk ? readCStringFromSource(file.source, nameBlk.dataOffset, nameBlk.size) : '';
        const dataBlk = resolveBlock(file, ar.ptr('data'), owner);
        if (!dataBlk) continue;
        const dr = readBlockStruct(file, dataBlk);
        if (!dr) continue;
        const payload = resolveBlock(file, dr.ptr('data'), owner) ?? null;
        if (!payload) continue;
        if (attrName === 'position') posBlock = payload;
        else if (attrName === 'radius') radiusBlock = payload;
        else if (attrName === 'surface_uv_coordinate') uvBlock = payload;
        else if (attrName === 'surface_normal') normBlock = payload;
      }
    }
  }

  // Fallback for Blender 3.3–4.5 CustomData (`point_data` / `curve_data`)
  if (!posBlock) {
    const layerSt = file.dna.structsByName.get('CustomDataLayer');
    for (const domainField of ['point_data', 'curve_data'] as const) {
      const cd = geom.sub(domainField);
      if (!cd || !layerSt) continue;
      const tot = cd.int('totlayer', 0);
      const lBlk = resolveBlock(file, cd.ptr('layers'), owner);
      if (!lBlk || tot <= 0) continue;
      const actual = Math.min(tot, Math.floor(lBlk.size / layerSt.size));
      for (let i = 0; i < actual; i++) {
        const lr = readBlockStruct(file, lBlk, 'CustomDataLayer', i);
        if (!lr) continue;
        const lName = lr.string('name');
        const pay = resolveBlock(file, lr.ptr('data'), owner) ?? null;
        if (!pay) continue;
        if (lName === 'position' && !posBlock) posBlock = pay;
        else if (lName === 'radius' && !radiusBlock) radiusBlock = pay;
        else if (lName === 'surface_uv_coordinate' && !uvBlock) uvBlock = pay;
        else if (lName === 'surface_normal' && !normBlock) normBlock = pay;
      }
    }
  }

  if (!posBlock || posBlock.size < pointCount * 12) return null;

  const positionsBlender = readFloat32ArrayFast(file, posBlock.dataOffset, pointCount * 3, le);
  const radii: Float32Array | null = null;
  void radiusBlock;

  const surfaceUVs =
    uvBlock && uvBlock.size >= curveCount * 8
      ? readFloat32ArrayFast(file, uvBlock.dataOffset, curveCount * 2, le)
      : null;

  const surfaceNormals =
    normBlock && normBlock.size >= curveCount * 12
      ? readFloat32ArrayFast(file, normBlock.dataOffset, curveCount * 3, le)
      : null;

  const totcol = cv.int('totcol', 0);
  const rawMats = readPointerArray(file, cv.ptr('mat'), totcol, owner);
  const materialSlots: (bigint | null)[] = rawMats.map((a) => (a !== 0n ? a : null));

  const surfaceObjectAddress = cv.ptr('surface');
  let surfaceUvMapName = '';
  const uvNamePtr = cv.ptr('surface_uv_map');
  if (uvNamePtr !== 0n) {
    const uBlk = resolveBlock(file, uvNamePtr, owner);
    if (uBlk) surfaceUvMapName = readCStringFromSource(file.source, uBlk.dataOffset, uBlk.size);
  }

  return {
    name: cv.idName(true) || `Curves_${block.oldAddress.toString(16)}`,
    address: block.oldAddress,
    pointCount,
    curveCount,
    curveOffsets,
    positionsBlender,
    radii,
    surfaceUVs,
    surfaceNormals,
    surfaceObjectAddress,
    surfaceUvMapName,
    materialSlots,
  };
}

/**
 * Reads a specific named corner UV map (`UVMap`, `UVMap.001`, etc.) directly from a `Mesh` block
 * and converts it into per-vertex UVs (`totVert * 2`), falling back to `rawMesh.loopUVsBlender`.
 */
function readSurfaceVertexUVs(
  file: BlendFile,
  rawMesh: RawMeshData,
  uvMapName: string,
): Float32Array {
  const vertUVs = new Float32Array(rawMesh.totVert * 2);
  let loopUVs: Float32Array | null = null;

  if (uvMapName) {
    const meBlk = resolveBlock(file, rawMesh.address);
    const me = meBlk ? readBlockStruct(file, meBlk) : null;
    if (me) {
      const owner = me.ownerAddress;
      const le = file.header.endianness === 'little';
      const storage = me.sub('attribute_storage');
      if (storage) {
        const count = storage.int('dna_attributes_num', 0);
        const attrsBlk = resolveBlock(file, storage.ptr('dna_attributes'), owner);
        const attrSt = file.dna.structsByName.get('Attribute');
        if (attrsBlk && attrSt && count > 0) {
          const actual = Math.min(count, Math.floor(attrsBlk.size / attrSt.size));
          for (let i = 0; i < actual; i++) {
            const ar = new StructReader(file, attrSt, attrsBlk.dataOffset + i * attrSt.size, owner);
            const nb = resolveBlock(file, ar.ptr('name'), owner);
            const nm = nb ? readCStringFromSource(file.source, nb.dataOffset, nb.size) : '';
            if (nm !== uvMapName) continue;
            const db = resolveBlock(file, ar.ptr('data'), owner);
            const dr = db ? readBlockStruct(file, db) : null;
            const pay = dr ? resolveBlock(file, dr.ptr('data'), owner) : null;
            if (pay && pay.size >= rawMesh.totLoop * 8) {
              loopUVs = new Float32Array(rawMesh.totLoop * 2);
              const { view, offset } = file.source.sliceView(pay.dataOffset, rawMesh.totLoop * 8);
              for (let l = 0; l < rawMesh.totLoop * 2; l++) {
                loopUVs[l] = view.getFloat32(offset + l * 4, le);
              }
            }
            break;
          }
        }
      }
      if (!loopUVs) {
        const ldata = me.sub('ldata');
        const layerSt = file.dna.structsByName.get('CustomDataLayer');
        if (ldata && layerSt) {
          const tot = ldata.int('totlayer', 0);
          const lBlk = resolveBlock(file, ldata.ptr('layers'), owner);
          if (lBlk && tot > 0) {
            const actual = Math.min(tot, Math.floor(lBlk.size / layerSt.size));
            for (let i = 0; i < actual; i++) {
              const lr = readBlockStruct(file, lBlk, 'CustomDataLayer', i);
              if (!lr || lr.string('name') !== uvMapName) continue;
              const pay = resolveBlock(file, lr.ptr('data'), owner);
              if (pay && pay.size >= rawMesh.totLoop * 8) {
                const lType = lr.int('type', -1);
                const stride = lType === 16 ? (file.dna.structsByName.get('MLoopUV')?.size ?? 12) : 8;
                if (pay.size >= rawMesh.totLoop * stride) {
                  loopUVs = new Float32Array(rawMesh.totLoop * 2);
                  const { view, offset } = file.source.sliceView(pay.dataOffset, rawMesh.totLoop * stride);
                  for (let l = 0; l < rawMesh.totLoop; l++) {
                    loopUVs[l * 2] = view.getFloat32(offset + l * stride, le);
                    loopUVs[l * 2 + 1] = view.getFloat32(offset + l * stride + 4, le);
                  }
                }
              }
              break;
            }
          }
        }
      }
    }
  }

  const srcUV = loopUVs ?? rawMesh.loopUVsBlender;
  if (!srcUV) return vertUVs;

  const seen = new Uint8Array(rawMesh.totVert);
  for (let l = 0; l < rawMesh.totLoop; l++) {
    const v = rawMesh.loopVerts[l];
    if (v < 0 || v >= rawMesh.totVert || seen[v]) continue;
    seen[v] = 1;
    vertUVs[v * 2] = srcUV[l * 2];
    vertUVs[v * 2 + 1] = srcUV[l * 2 + 1];
  }
  return vertUVs;
}

function computeMeshVertexNormalsBlender(rawMesh: RawMeshData): Float32Array {
  const normals = new Float32Array(rawMesh.totVert * 3);
  const pos = rawMesh.positionsBlender;
  for (let p = 0; p < rawMesh.totPoly; p++) {
    const s = rawMesh.polyLoopStarts[p];
    const c = rawMesh.polyLoopCounts[p];
    if (c < 3) continue;
    const i0 = rawMesh.loopVerts[s] * 3;
    const i1 = rawMesh.loopVerts[s + 1] * 3;
    const i2 = rawMesh.loopVerts[s + 2] * 3;
    const ux = pos[i1] - pos[i0], uy = pos[i1 + 1] - pos[i0 + 1], uz = pos[i1 + 2] - pos[i0 + 2];
    const vx = pos[i2] - pos[i0], vy = pos[i2 + 1] - pos[i0 + 1], vz = pos[i2 + 2] - pos[i0 + 2];
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    for (let k = 0; k < c; k++) {
      const vi = rawMesh.loopVerts[s + k] * 3;
      normals[vi] += nx;
      normals[vi + 1] += ny;
      normals[vi + 2] += nz;
    }
  }
  for (let v = 0; v < rawMesh.totVert; v++) {
    const o = v * 3;
    const len = Math.hypot(normals[o], normals[o + 1], normals[o + 2]);
    if (len > 1e-8) {
      normals[o] /= len;
      normals[o + 1] /= len;
      normals[o + 2] /= len;
    } else {
      normals[o + 2] = 1;
    }
  }
  return normals;
}

function buildSurfaceCache(
  file: BlendFile,
  surfaceObj: BlendObjectData,
  rawMesh: RawMeshData,
  uvMapName: string,
  objectsMap: Map<bigint, BlendObjectData>,
  armaturesMap: Map<bigint, BlendArmatureData>,
): SurfaceMeshCache {
  const vertUVs = readSurfaceVertexUVs(file, rawMesh, uvMapName);
  const vertNormals = computeMeshVertexNormalsBlender(rawMesh);
  const restSpatial3D = buildSpatial3DHash(rawMesh.positionsBlender, vertUVs);

  const vgNames =
    surfaceObj.vertexGroupNames.length > 0
      ? surfaceObj.vertexGroupNames
      : rawMesh.vertexGroupNames ?? [];
  const vgIndexByName = new Map<string, number>();
  vgNames.forEach((n, idx) => vgIndexByName.set(n, idx));

  // Precompute posed bone skinning delta matrices in `surfaceObj` local Blender space
  let skinBoneDeltasLocal: number[][] | null = null;
  let vgToBone: Int32Array | null = null;
  if (surfaceObj.armatureAddress !== 0n && rawMesh.deformWeights) {
    const armObj = objectsMap.get(surfaceObj.armatureAddress);
    const arm = armObj ? armaturesMap.get(armObj.dataAddress) : undefined;
    if (armObj && arm && !arm.restPosition && armObj.poseChannels.size > 0) {
      const posedMats = computePosedBoneMatricesBlender(arm, armObj.poseChannels);
      const boneIdxByName = new Map<string, number>();
      arm.bones.forEach((b, idx) => boneIdxByName.set(b.name, idx));
      const invSurfW = mat4Invert(surfaceObj.matrixWorldBlender) ?? mat4Identity();
      const invArmW = mat4Invert(armObj.matrixWorldBlender) ?? mat4Identity();
      const armToSurf = mat4Multiply(invSurfW, armObj.matrixWorldBlender);
      const surfToArm = mat4Multiply(invArmW, surfaceObj.matrixWorldBlender);

      let hasNonIdentity = false;
      const deltas: number[][] = new Array(arm.bones.length);
      for (let bi = 0; bi < arm.bones.length; bi++) {
        const restM = arm.bones[bi].armMatrixBlender;
        const poseM = posedMats[bi];
        const invRest = mat4Invert(restM);
        if (!invRest) {
          deltas[bi] = mat4Identity();
          continue;
        }
        const deltaArm = mat4Multiply(poseM, invRest);
        const deltaSurf = mat4Multiply(armToSurf, mat4Multiply(deltaArm, surfToArm));
        deltas[bi] = deltaSurf;
        if (!hasNonIdentity) {
          for (let k = 0; k < 16; k++) {
            const expected = k % 5 === 0 ? 1 : 0;
            if (Math.abs(deltaSurf[k] - expected) > 1e-4) {
              hasNonIdentity = true;
              break;
            }
          }
        }
      }

      if (hasNonIdentity) {
        vgToBone = new Int32Array(Math.max(1, vgNames.length));
        vgToBone.fill(-1);
        for (let i = 0; i < vgNames.length; i++) {
          const bi = boneIdxByName.get(vgNames[i]);
          if (bi !== undefined) vgToBone[i] = bi;
        }
        skinBoneDeltasLocal = deltas;
      }
    }
  }

  return {
    meshAddr: rawMesh.address,
    objAddr: surfaceObj.address,
    uvMapName,
    rawMesh,
    vertUVs,
    vertNormals,
    restSpatial3D,
    vgIndexByName,
    skinBoneDeltasLocal,
    vgToBone,
    posedWorldPositions: null,
  };
}

function getVertexGroupWeight(cache: SurfaceMeshCache, vIdx: number, vgName: string): number {
  if (!vgName || vIdx < 0 || !cache.rawMesh.deformWeights) return 1.0;
  const gIdx = cache.vgIndexByName.get(vgName);
  if (gIdx === undefined) {
    // Check named point float attributes as fallback (Geometry Nodes can reference either!)
    const attr = cache.rawMesh.pointFloatAttrs?.[vgName];
    return attr && vIdx < attr.length ? attr[vIdx] : 1.0;
  }
  const entries = cache.rawMesh.deformWeights[vIdx];
  if (!entries) return 0;
  for (let i = 0; i < entries.length; i++) {
    if (entries[i].groupIndex === gIdx) return entries[i].weight;
  }
  return 0;
}

/**
 * Computes the 16-element Linear Blend Skinning 4x4 deform matrix for surface vertex `vIdx`
 * in `surfaceObj` local Blender space (column-major). Writes directly into `out`.
 */
function computeVertexLbsMatrix(cache: SurfaceMeshCache, vIdx: number, out: Float32Array): boolean {
  const deltas = cache.skinBoneDeltasLocal;
  const vgToBone = cache.vgToBone;
  const deformWeights = cache.rawMesh.deformWeights;
  if (!deltas || !vgToBone || !deformWeights || vIdx < 0 || vIdx >= deformWeights.length) {
    return false;
  }
  const entries = deformWeights[vIdx];
  if (!entries || entries.length === 0) return false;

  let wSum = 0;
  for (let i = 0; i < 16; i++) out[i] = 0;

  for (let i = 0; i < entries.length; i++) {
    const e = entries[i];
    if (e.groupIndex >= vgToBone.length) continue;
    const bi = vgToBone[e.groupIndex];
    if (bi < 0 || bi >= deltas.length || e.weight <= 1e-6) continue;
    const m = deltas[bi];
    const w = e.weight;
    wSum += w;
    for (let k = 0; k < 16; k++) out[k] += m[k] * w;
  }

  if (wSum <= 1e-6) return false;
  const invW = 1 / wSum;
  for (let k = 0; k < 16; k++) out[k] *= invW;
  return true;
}

function getOrComputePosedWorldPositions(
  cache: SurfaceMeshCache,
  surfaceObj: BlendObjectData,
): Float32Array {
  if (cache.posedWorldPositions) return cache.posedWorldPositions;
  const tot = cache.rawMesh.totVert;
  const src = cache.rawMesh.positionsBlender;
  const out = new Float32Array(tot * 3);
  const wMat = surfaceObj.matrixWorldBlender;
  const lbs = new Float32Array(16);

  for (let v = 0; v < tot; v++) {
    let lx = src[v * 3];
    let ly = src[v * 3 + 1];
    let lz = src[v * 3 + 2];
    if (computeVertexLbsMatrix(cache, v, lbs)) {
      const tx = lbs[0] * lx + lbs[4] * ly + lbs[8] * lz + lbs[12];
      const ty = lbs[1] * lx + lbs[5] * ly + lbs[9] * lz + lbs[13];
      const tz = lbs[2] * lx + lbs[6] * ly + lbs[10] * lz + lbs[14];
      lx = tx;
      ly = ty;
      lz = tz;
    }
    out[v * 3] = wMat[0] * lx + wMat[4] * ly + wMat[8] * lz + wMat[12];
    out[v * 3 + 1] = wMat[1] * lx + wMat[5] * ly + wMat[9] * lz + wMat[13];
    out[v * 3 + 2] = wMat[2] * lx + wMat[6] * ly + wMat[10] * lz + wMat[14];
  }

  cache.posedWorldPositions = out;
  return out;
}

interface Spatial3DHash {
  minX: number;
  minY: number;
  minZ: number;
  invCell: number;
  res: number;
  heads: Int32Array;
  next: Int32Array;
  positions: Float32Array;
  uvs: Float32Array;
}

function buildSpatial3DHash(positions: Float32Array, uvs: Float32Array): Spatial3DHash {
  const count = Math.floor(positions.length / 3);
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < count; i++) {
    const x = positions[i * 3], y = positions[i * 3 + 1], z = positions[i * 3 + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  const span = Math.max(1e-3, maxX - minX, maxY - minY, maxZ - minZ);
  const res = 32;
  const invCell = res / (span * 1.001);
  const heads = new Int32Array(res * res * res);
  heads.fill(-1);
  const next = new Int32Array(count);
  next.fill(-1);

  for (let i = 0; i < count; i++) {
    const gx = Math.max(0, Math.min(res - 1, Math.floor((positions[i * 3] - minX) * invCell)));
    const gy = Math.max(0, Math.min(res - 1, Math.floor((positions[i * 3 + 1] - minY) * invCell)));
    const gz = Math.max(0, Math.min(res - 1, Math.floor((positions[i * 3 + 2] - minZ) * invCell)));
    const cell = (gz * res + gy) * res + gx;
    next[i] = heads[cell];
    heads[cell] = i;
  }

  return { minX, minY, minZ, invCell, res, heads, next, positions, uvs };
}

function queryNearest3DVertexIndex(
  hash: Spatial3DHash,
  wx: number,
  wy: number,
  wz: number,
): number {
  const { minX, minY, minZ, invCell, res, heads, next, positions } = hash;
  const cx = Math.max(0, Math.min(res - 1, Math.floor((wx - minX) * invCell)));
  const cy = Math.max(0, Math.min(res - 1, Math.floor((wy - minY) * invCell)));
  const cz = Math.max(0, Math.min(res - 1, Math.floor((wz - minZ) * invCell)));

  let best = -1;
  let bestD2 = Infinity;
  for (let r = 0; r <= 3; r++) {
    const x0 = Math.max(0, cx - r), x1 = Math.min(res - 1, cx + r);
    const y0 = Math.max(0, cy - r), y1 = Math.min(res - 1, cy + r);
    const z0 = Math.max(0, cz - r), z1 = Math.min(res - 1, cz + r);
    for (let gz = z0; gz <= z1; gz++) {
      for (let gy = y0; gy <= y1; gy++) {
        for (let gx = x0; gx <= x1; gx++) {
          if (r > 0 && gx > x0 && gx < x1 && gy > y0 && gy < y1 && gz > z0 && gz < z1) continue;
          let vi = heads[(gz * res + gy) * res + gx];
          while (vi !== -1) {
            const dx = positions[vi * 3] - wx;
            const dy = positions[vi * 3 + 1] - wy;
            const dz = positions[vi * 3 + 2] - wz;
            const d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < bestD2) {
              bestD2 = d2;
              best = vi;
            }
            vi = next[vi];
          }
        }
      }
    }
    if (best !== -1) break;
  }
  return best;
}

function queryNearest3DVertexUV(
  hash: Spatial3DHash,
  wx: number,
  wy: number,
  wz: number,
): [number, number] {
  const best = queryNearest3DVertexIndex(hash, wx, wy, wz);
  return best >= 0 ? [hash.uvs[best * 2], hash.uvs[best * 2 + 1]] : [0.5, 0.5];
}

function mat4TransformPoint(m: readonly number[] | Float32Array, x: number, y: number, z: number): [number, number, number] {
  return [
    m[0] * x + m[4] * y + m[8] * z + m[12],
    m[1] * x + m[5] * y + m[9] * z + m[13],
    m[2] * x + m[6] * y + m[10] * z + m[14],
  ];
}

function mat4TransformDir(m: readonly number[] | Float32Array, x: number, y: number, z: number): [number, number, number] {
  const dx = m[0] * x + m[4] * y + m[8] * z;
  const dy = m[1] * x + m[5] * y + m[9] * z;
  const dz = m[2] * x + m[6] * y + m[10] * z;
  const len = Math.hypot(dx, dy, dz) || 1;
  return [dx / len, dy / len, dz / len];
}

/**
 * Evaluates all active `OB_CURVES` (`CV`) hair/fur systems in the `.blend` file into
 * optimized, coverage-conserving tapered 3D ribbon `BlendMeshData` (Y-up, zero Three.js).
 */
export function extractHairCurvesAsMeshes(
  file: BlendFile,
  objectsMap: Map<bigint, BlendObjectData>,
  rawMeshes: Map<bigint, RawMeshData>,
  armaturesMap: Map<bigint, BlendArmatureData>,
  materialsMap: Map<bigint, BlendMaterialData>,
  activeObjAddrs: Set<bigint>,
  includeHidden: boolean,
): Map<bigint, BlendMeshData> {
  const result = new Map<bigint, BlendMeshData>();
  const cvBlocks = file.blocksByCode.get('CV') ?? [];
  if (cvBlocks.length === 0) return result;

  // Collect active OB_CURVES objects
  const activeCurveObjs: Array<{ obj: BlendObjectData; cvBlock: BlendBlock }> = [];
  const cvBlockByAddr = new Map<bigint, BlendBlock>();
  for (const b of cvBlocks) cvBlockByAddr.set(b.oldAddress, b);

  for (const obj of objectsMap.values()) {
    if (obj.type !== 'CURVES' || obj.dataAddress === 0n) continue;
    if (!includeHidden && !activeObjAddrs.has(obj.address)) continue;
    const cvBlock = cvBlockByAddr.get(obj.dataAddress);
    if (!cvBlock) continue;
    activeCurveObjs.push({ obj, cvBlock });
  }
  if (activeCurveObjs.length === 0) return result;

  // Parse datablocks & modifier stacks first so we can allocate a fair global strand budget
  interface PreparedHairJob {
    obj: BlendObjectData;
    cv: ParsedCurvesDatablock;
    stack: HairModifierStack;
    surfaceObj: BlendObjectData | null;
    surfaceCache: SurfaceMeshCache | null;
    keptIndices: Int32Array;
    keptVertIndices: Int32Array;
    keptMaskWeights: Float32Array;
    avgLen: number;
    targetStrands: number;
  }

  const surfaceCacheByKey = new Map<string, SurfaceMeshCache>();
  const getSurfaceCache = (
    surfObj: BlendObjectData,
    uvMapName: string,
  ): SurfaceMeshCache | null => {
    const rawMesh = rawMeshes.get(surfObj.dataAddress);
    if (!rawMesh) return null;
    const key = `${surfObj.address.toString(16)}:${uvMapName}`;
    let c = surfaceCacheByKey.get(key);
    if (!c) {
      c = buildSurfaceCache(file, surfObj, rawMesh, uvMapName, objectsMap, armaturesMap);
      surfaceCacheByKey.set(key, c);
    }
    return c;
  };

  let primaryHeroSurface: { cache: SurfaceMeshCache; obj: BlendObjectData } | null = null;
  const jobs: PreparedHairJob[] = [];

  for (const { obj, cvBlock } of activeCurveObjs) {
    const cv = readCurvesDatablock(file, cvBlock);
    if (!cv) continue;
    const stack = inspectHairModifierStack(file, obj);

    const surfAddr =
      cv.surfaceObjectAddress !== 0n
        ? cv.surfaceObjectAddress
        : obj.parentAddress !== 0n && objectsMap.get(obj.parentAddress)?.type === 'MESH'
          ? obj.parentAddress
          : 0n;
    const surfaceObj = surfAddr !== 0n ? (objectsMap.get(surfAddr) ?? null) : null;
    const uvMapName = stack.surfaceUvMapAttr || cv.surfaceUvMapName || '';
    const surfaceCache = surfaceObj ? getSurfaceCache(surfaceObj, uvMapName) : null;

    if (surfaceCache && surfaceObj) {
      if (!primaryHeroSurface || surfaceCache.rawMesh.totVert > primaryHeroSurface.cache.rawMesh.totVert) {
        primaryHeroSurface = { cache: surfaceCache, obj: surfaceObj };
      }
    }

    // Pass 1: Match each curve root to its exact 3D rest-space attachment vertex on `surface`
    // and filter by `Interpolate Hair Curves` Density Mask vertex group (when present!)
    const keptList: number[] = [];
    const keptVList: number[] = [];
    const keptWList: number[] = [];
    const useMask = Boolean(surfaceCache && stack.densityMaskAttr);
    let lenSum = 0;
    let lenSamples = 0;

    // Precompute curveObj local -> surfaceObj local transform (identity when parented with identity local matrix)
    let rootToSurf: number[] | null = null;
    if (surfaceObj) {
      const invSurfW = mat4Invert(surfaceObj.matrixWorldBlender);
      if (invSurfW) {
        const m = mat4Multiply(invSurfW, obj.matrixWorldBlender);
        let isIdent = true;
        for (let k = 0; k < 16; k++) {
          if (Math.abs(m[k] - (k % 5 === 0 ? 1 : 0)) > 1e-4) {
            isIdent = false;
            break;
          }
        }
        if (!isIdent) rootToSurf = m;
      }
    }

    for (let c = 0; c < cv.curveCount; c++) {
      const pStart = cv.curveOffsets[c];
      const pEnd = cv.curveOffsets[c + 1];
      if (pEnd - pStart < 2) continue;

      let vIdx = -1;
      let maskW = 1.0;
      if (surfaceCache) {
        let rx = cv.positionsBlender[pStart * 3];
        let ry = cv.positionsBlender[pStart * 3 + 1];
        let rz = cv.positionsBlender[pStart * 3 + 2];
        if (rootToSurf) {
          [rx, ry, rz] = mat4TransformPoint(rootToSurf, rx, ry, rz);
        }
        vIdx = queryNearest3DVertexIndex(surfaceCache.restSpatial3D, rx, ry, rz);
        if (useMask) {
          maskW = vIdx >= 0 ? getVertexGroupWeight(surfaceCache, vIdx, stack.densityMaskAttr) : 0;
          if (maskW <= 0.04) continue;
        }
      }

      keptList.push(c);
      keptVList.push(vIdx);
      keptWList.push(maskW);

      if ((c & 15) === 0 || keptList.length <= 256) {
        let len = 0;
        for (let k = pStart + 1; k < pEnd; k++) {
          const dx = cv.positionsBlender[k * 3] - cv.positionsBlender[(k - 1) * 3];
          const dy = cv.positionsBlender[k * 3 + 1] - cv.positionsBlender[(k - 1) * 3 + 1];
          const dz = cv.positionsBlender[k * 3 + 2] - cv.positionsBlender[(k - 1) * 3 + 2];
          len += Math.hypot(dx, dy, dz);
        }
        lenSum += len;
        lenSamples++;
      }
    }

    if (keptList.length === 0) continue;

    jobs.push({
      obj,
      cv,
      stack,
      surfaceObj,
      surfaceCache,
      keptIndices: Int32Array.from(keptList),
      keptVertIndices: Int32Array.from(keptVList),
      keptMaskWeights: Float32Array.from(keptWList),
      avgLen: lenSamples > 0 ? lenSum / lenSamples : 0.02,
      targetStrands: 0,
    });
  }

  if (jobs.length === 0) return result;

  // Allocate fair global strand budget (~60,000 total ribbons across all fur systems -> smooth 30–60 FPS!)
  const GLOBAL_STRAND_BUDGET = 60_000;
  let totalWeight = 0;
  const weights = jobs.map((job) => {
    const kept = job.keptIndices.length;
    // Small specialized hero sets (whiskers, eyelashes) get exact 100% strand fidelity
    if (kept <= 1200 && !job.stack.hasInterpolate) return 0;
    // Sublinear density weight favoring visually prominent long mane/head coats while keeping ears/brow lush
    const densBoost = job.stack.hasInterpolate
      ? Math.sqrt(Math.max(10_000, job.stack.interpolateDensity || 250_000) / 100_000)
      : 1.0;
    const lenBoost = Math.max(0.55, Math.min(2.4, Math.sqrt(job.avgLen / 0.015)));
    const w = Math.sqrt(Math.max(200, kept)) * densBoost * lenBoost;
    totalWeight += w;
    return w;
  });

  let reservedFixed = 0;
  for (let i = 0; i < jobs.length; i++) {
    if (weights[i] === 0) {
      jobs[i].targetStrands = jobs[i].keptIndices.length;
      reservedFixed += jobs[i].targetStrands;
    }
  }
  const remainingBudget = Math.max(10_000, GLOBAL_STRAND_BUDGET - reservedFixed);
  for (let i = 0; i < jobs.length; i++) {
    if (weights[i] === 0) continue;
    const share = Math.round((weights[i] / Math.max(1e-6, totalWeight)) * remainingBudget);
    const maxCap = jobs[i].stack.hasInterpolate ? Math.max(jobs[i].keptIndices.length * 4, 24_000) : jobs[i].keptIndices.length;
    jobs[i].targetStrands = Math.max(600, Math.min(maxCap, share));
  }

  // Build lazy 3D spatial hash of the hero surface mesh for standalone world-space curves missing `surface_uv_coordinate`
  let heroSpatial3D: Spatial3DHash | null = null;
  const getHeroSpatial3D = (): Spatial3DHash | null => {
    if (heroSpatial3D) return heroSpatial3D;
    if (!primaryHeroSurface) return null;
    const posedW = getOrComputePosedWorldPositions(primaryHeroSurface.cache, primaryHeroSurface.obj);
    heroSpatial3D = buildSpatial3DHash(posedW, primaryHeroSurface.cache.vertUVs);
    return heroSpatial3D;
  };

  // Pass 2: Evaluate each hair job into a compact Y-up tapered ribbon `BlendMeshData`
  const lbsMat = new Float32Array(16);

  for (const job of jobs) {
    const { obj, cv, stack, surfaceObj, surfaceCache, keptIndices, keptVertIndices, keptMaskWeights, avgLen, targetStrands } = job;
    const keptCount = keptIndices.length;

    // Check whether this curve's material samples `surface_uv_coordinate` while the CV has no UVs
    const primaryMatAddr = obj.materialOverrides[0] ?? cv.materialSlots[0] ?? null;
    const primaryMat = primaryMatAddr ? materialsMap.get(primaryMatAddr) : undefined;
    const matNeedsSurfaceUV = Boolean(
      !cv.surfaceUVs &&
        primaryMat?.proceduralShader?.nodes.some(
          (n) =>
            n.idname === 'ShaderNodeAttribute' &&
            (n.attributeName ?? '').toLowerCase() === 'surface_uv_coordinate',
        ),
    );
    const spatial3D = matNeedsSurfaceUV ? getHeroSpatial3D() : null;

    // Choose adaptive segments per strand based on strand length
    const segs = avgLen < 0.01 ? 2 : avgLen < 0.04 ? 3 : 5;
    const ringCount = segs + 1;

    // Determine whether we subsample or spawn interpolated child strands around guides
    const emitCount = targetStrands;
    const isUpsampling = emitCount > keptCount && stack.hasInterpolate;

    // Coverage-conserving ribbon half-width (smoothly compensates for 3M offline hairs -> ~12K realtime ribbons)
    const rawDensity = stack.hasInterpolate && stack.interpolateDensity > 0 ? stack.interpolateDensity : cv.curveCount;
    const coverageBoost = Math.sqrt(Math.max(1, rawDensity / Math.max(1, emitCount)));
    const baseRadius = Math.max(0.00014, stack.profileRadius);
    const maxRibbonHalfWidth = avgLen < 0.008 ? 0.00125 : avgLen < 0.04 ? 0.00235 : 0.0032;
    const minRibbonHalfWidth = avgLen < 0.008 ? 0.00045 : 0.00075;
    const effectiveHalfWidth = Math.max(
      minRibbonHalfWidth,
      Math.min(maxRibbonHalfWidth, baseRadius * Math.min(11.0, Math.max(1.8, coverageBoost * 1.05))),
    );

    // Precompute transform between curveObj local space and surfaceObj local space (for Surface Deform)
    let curveToSurf: number[] | null = null;
    let surfToCurve: number[] | null = null;
    const doSurfaceDeform = Boolean(
      stack.hasSurfaceDeform && surfaceObj && surfaceCache?.skinBoneDeltasLocal,
    );
    if (doSurfaceDeform && surfaceObj) {
      const invSurfW = mat4Invert(surfaceObj.matrixWorldBlender);
      const invCurveW = mat4Invert(obj.matrixWorldBlender);
      if (invSurfW && invCurveW) {
        curveToSurf = mat4Multiply(invSurfW, obj.matrixWorldBlender);
        surfToCurve = mat4Multiply(invCurveW, surfaceObj.matrixWorldBlender);
      }
    }

    const totalVerts = emitCount * ringCount * 2;
    const totalTris = emitCount * segs * 2;
    const positions = new Float32Array(totalVerts * 3);
    const normals = new Float32Array(totalVerts * 3);
    const uvs = new Float32Array(totalVerts * 2);
    const hairIntercept = new Float32Array(totalVerts);
    const hairRandom = new Float32Array(totalVerts);
    const hairLength = new Float32Array(totalVerts);
    const indices =
      totalVerts > 65535 ? new Uint32Array(totalTris * 3) : new Uint16Array(totalTris * 3);

    const ptsX = new Float32Array(ringCount);
    const ptsY = new Float32Array(ringCount);
    const ptsZ = new Float32Array(ringCount);

    let vCursor = 0;
    let iCursor = 0;
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

    // Golden-ratio stride when subsampling so selection is 100% spatially uniform across the mesh!
    const phi = 0.6180339887498949;
    const objSeed = Number(obj.address & 0xffffffffn) ^ (cv.curveCount * 2654435761);

    for (let s = 0; s < emitCount; s++) {
      let keptIdx: number;
      let childIdx = 0;
      if (isUpsampling) {
        keptIdx = s % keptCount;
        childIdx = Math.floor(s / keptCount);
      } else if (emitCount >= keptCount) {
        keptIdx = s;
      } else {
        // Uniform stratified sampling across keptIndices
        const base = Math.floor((s * keptCount) / emitCount);
        const jitter = Math.floor(hash01(objSeed + s * 7919) * Math.max(1, Math.floor(keptCount / emitCount)));
        keptIdx = Math.min(keptCount - 1, base + jitter);
      }

      const cIdx = keptIndices[keptIdx];
      const vIdx = keptVertIndices[keptIdx];
      const maskW = keptMaskWeights[keptIdx];
      const pStart = cv.curveOffsets[cIdx];
      const pEnd = cv.curveOffsets[cIdx + 1];
      const srcPts = pEnd - pStart;
      if (srcPts < 2) continue;

      const strandRand = hash01(objSeed ^ (s * 1103515245 + 12345));
      const strandRand2 = hash01(objSeed ^ (s * 2246822519 + 3266489917));
      const strandRand3 = hash01(objSeed ^ (s * 3266489917 + 668265263));

      // Resample source polyline uniformly to `ringCount` points in curveObj local Blender space
      for (let r = 0; r < ringCount; r++) {
        const t = r / segs;
        const fIdx = t * (srcPts - 1);
        const k0 = Math.min(srcPts - 1, Math.floor(fIdx));
        const k1 = Math.min(srcPts - 1, k0 + 1);
        const frac = fIdx - k0;
        const a = (pStart + k0) * 3;
        const b = (pStart + k1) * 3;
        ptsX[r] = cv.positionsBlender[a] + (cv.positionsBlender[b] - cv.positionsBlender[a]) * frac;
        ptsY[r] = cv.positionsBlender[a + 1] + (cv.positionsBlender[b + 1] - cv.positionsBlender[a + 1]) * frac;
        ptsZ[r] = cv.positionsBlender[a + 2] + (cv.positionsBlender[b + 2] - cv.positionsBlender[a + 2]) * frac;
      }

      // Compute strand length & apply Trim Hair Curves modifiers cleanly:
      // In Blender's Trim Hair Curves asset, `Length Factor` only trims (clamped <= 1.0) and
      // multiple masked trims target distinct coat regions rather than compounding down to stubble.
      let minTrim = 1.0;
      for (const tr of stack.trimFactors) {
        if (tr.factor >= 0.999) continue;
        let w = 1.0;
        if (tr.maskAttr && surfaceCache && vIdx >= 0) {
          w = getVertexGroupWeight(surfaceCache, vIdx, tr.maskAttr);
        } else if (tr.hasNoiseMask) {
          w = 0.2 + 0.6 * strandRand2;
        } else {
          // Unmasked wrapper trims act softly unless backed by a vertex-group mask
          w = 0.45;
        }
        const eff = 1.0 + (Math.max(0.45, Math.min(1.0, tr.factor)) - 1.0) * Math.max(0, Math.min(1, w));
        if (eff < minTrim) minTrim = eff;
      }
      // Subtle organic per-strand length jitter while preserving lush coat length
      const lenScale = Math.max(0.48, Math.min(1.25, minTrim * (0.86 + 0.28 * strandRand2) * (0.72 + 0.28 * Math.min(1, maskW * 1.3))));

      const r0x = ptsX[0], r0y = ptsY[0], r0z = ptsZ[0];
      if (Math.abs(lenScale - 1.0) > 1e-3) {
        for (let r = 1; r < ringCount; r++) {
          ptsX[r] = r0x + (ptsX[r] - r0x) * lenScale;
          ptsY[r] = r0y + (ptsY[r] - r0y) * lenScale;
          ptsZ[r] = r0z + (ptsZ[r] - r0z) * lenScale;
        }
      }

      // Read surface normal (for child tangent-plane offset & ribbon orientation)
      let snx = 0, sny = 0, snz = 1;
      if (cv.surfaceNormals) {
        snx = cv.surfaceNormals[cIdx * 3];
        sny = cv.surfaceNormals[cIdx * 3 + 1];
        snz = cv.surfaceNormals[cIdx * 3 + 2];
      } else if (surfaceCache && vIdx >= 0) {
        snx = surfaceCache.vertNormals[vIdx * 3];
        sny = surfaceCache.vertNormals[vIdx * 3 + 1];
        snz = surfaceCache.vertNormals[vIdx * 3 + 2];
      }
      const snLen = Math.hypot(snx, sny, snz);
      if (snLen > 1e-5) { snx /= snLen; sny /= snLen; snz /= snLen; }
      else { snx = 0; sny = 0; snz = 1; }

      // Build tangent-plane basis (t1, t2) orthogonal to surface normal
      const refX = Math.abs(snz) < 0.9 ? 0 : 1;
      const refY = 0;
      const refZ = Math.abs(snz) < 0.9 ? 1 : 0;
      let t1x = sny * refZ - snz * refY;
      let t1y = snz * refX - snx * refZ;
      let t1z = snx * refY - sny * refX;
      const t1Len = Math.hypot(t1x, t1y, t1z) || 1;
      t1x /= t1Len; t1y /= t1Len; t1z /= t1Len;
      const t2x = sny * t1z - snz * t1y;
      const t2y = snz * t1x - snx * t1z;
      const t2z = snx * t1y - sny * t1x;

      // Interpolated child strand root offset in surface tangent plane (also lightly spreads
      // subsampled interpolated coats so hairs bridge guide gaps seamlessly without bald specks!)
      if (childIdx > 0 || stack.hasInterpolate) {
        const ang = (childIdx * phi * 6.2831853 + strandRand * 6.2831853);
        const spreadScale = childIdx > 0 ? 1.0 : 0.45;
        const rad =
          spreadScale *
          (0.0014 + 0.0032 * Math.sqrt(strandRand3)) *
          Math.min(1.5, Math.max(0.45, avgLen / 0.025));
        const ox = (Math.cos(ang) * t1x + Math.sin(ang) * t2x) * rad;
        const oy = (Math.cos(ang) * t1y + Math.sin(ang) * t2y) * rad;
        const oz = (Math.cos(ang) * t1z + Math.sin(ang) * t2z) * rad;
        for (let r = 0; r < ringCount; r++) {
          // Clump child tips subtly back toward the parent guide strand when Clump is active
          const clumpKeep = 1.0 - stack.clumpFactor * Math.pow(r / segs, 1.4) * 0.65;
          ptsX[r] += ox * clumpKeep;
          ptsY[r] += oy * clumpKeep;
          ptsZ[r] += oz * clumpKeep;
        }
      }

      // Deterministic Frizz / Noise / Curl displacement (strictly root-pinned at r=0!)
      const jitterAmp = Math.min(0.012, stack.frizzDistance * 0.6 + stack.noiseDistance * 0.35 + stack.curlRadius * 0.45);
      if (jitterAmp > 1e-5) {
        const phase = strandRand * 6.2831853;
        const freq = Math.max(1.2, stack.curlFrequency * 1.5);
        for (let r = 1; r < ringCount; r++) {
          const t = r / segs;
          const env = t * t * jitterAmp;
          const a = phase + t * freq * 3.14159;
          const cA = Math.cos(a) * env;
          const sA = Math.sin(a) * env;
          ptsX[r] += t1x * cA + t2x * sA;
          ptsY[r] += t1y * cA + t2y * sA;
          ptsZ[r] += t1z * cA + t2z * sA;
        }
      }

      // Apply exact LBS posed `Surface Deform` (moves head/ear/mane curves 1:1 with posed bones!)
      if (doSurfaceDeform && surfaceCache && vIdx >= 0 && curveToSurf && surfToCurve) {
        if (computeVertexLbsMatrix(surfaceCache, vIdx, lbsMat)) {
          for (let r = 0; r < ringCount; r++) {
            const [sx, sy, sz] = mat4TransformPoint(curveToSurf, ptsX[r], ptsY[r], ptsZ[r]);
            const [dx, dy, dz] = mat4TransformPoint(lbsMat, sx, sy, sz);
            const [cx, cy, cz] = mat4TransformPoint(surfToCurve, dx, dy, dz);
            ptsX[r] = cx;
            ptsY[r] = cy;
            ptsZ[r] = cz;
          }
          const [nsx, nsy, nsz] = mat4TransformDir(curveToSurf, snx, sny, snz);
          const [ndx, ndy, ndz] = mat4TransformDir(lbsMat, nsx, nsy, nsz);
          [snx, sny, snz] = mat4TransformDir(surfToCurve, ndx, ndy, ndz);
        }
      }

      // Resolve strand UV (`surface_uv_coordinate` or projected from nearest posed surface vertex!)
      let su = 0.5;
      let sv = 0.5;
      if (cv.surfaceUVs) {
        su = cv.surfaceUVs[cIdx * 2];
        sv = cv.surfaceUVs[cIdx * 2 + 1];
      } else if (spatial3D) {
        const [wx, wy, wz] = mat4TransformPoint(obj.matrixWorldBlender, ptsX[0], ptsY[0], ptsZ[0]);
        [su, sv] = queryNearest3DVertexUV(spatial3D, wx, wy, wz);
      }
      // Flip V for glTF/Three.js UV convention (so `BLENDER_UV3 = vec3(u, 1-v, 0)` recovers exact Blender UV!)
      const gltfU = su;
      const gltfV = 1.0 - sv;

      // Measure final strand length
      let finalLen = 0;
      for (let r = 1; r < ringCount; r++) {
        finalLen += Math.hypot(ptsX[r] - ptsX[r - 1], ptsY[r] - ptsY[r - 1], ptsZ[r] - ptsZ[r - 1]);
      }

      // Strand-consistent rotated normal orientation so fur looks volumetric from every camera angle
      const twistAng = strandRand * Math.PI;
      const cosT = Math.cos(twistAng);
      const sinT = Math.sin(twistAng);

      const baseVert = vCursor;
      for (let r = 0; r < ringCount; r++) {
        const t = r / segs;
        // Tangent along strand in Blender space
        const rPrev = r > 0 ? r - 1 : 0;
        const rNext = r < ringCount - 1 ? r + 1 : ringCount - 1;
        let tx = ptsX[rNext] - ptsX[rPrev];
        let ty = ptsY[rNext] - ptsY[rPrev];
        let tz = ptsZ[rNext] - ptsZ[rPrev];
        const tLen = Math.hypot(tx, ty, tz);
        if (tLen > 1e-7) { tx /= tLen; ty /= tLen; tz /= tLen; }
        else { tx = 0; ty = 0; tz = 1; }

        // Reference normal orthogonal to tangent (prefer surface normal + per-strand twist)
        const refNx = snx * 0.75 + (t1x * cosT + t2x * sinT) * 0.55;
        const refNy = sny * 0.75 + (t1y * cosT + t2y * sinT) * 0.55;
        const refNz = snz * 0.75 + (t1z * cosT + t2z * sinT) * 0.55;

        // Ribbon width axis `side = normalize(cross(tangent, refN))`
        let sx = ty * refNz - tz * refNy;
        let sy = tz * refNx - tx * refNz;
        let sz = tx * refNy - ty * refNx;
        let sLen = Math.hypot(sx, sy, sz);
        if (sLen < 1e-5) {
          // Fallback axis if tangent parallel to refN
          const ax = Math.abs(tz) < 0.9 ? 0 : 1;
          const az = Math.abs(tz) < 0.9 ? 1 : 0;
          sx = ty * az;
          sy = tz * ax - tx * az;
          sz = -ty * ax;
          sLen = Math.hypot(sx, sy, sz) || 1;
        }
        sx /= sLen; sy /= sLen; sz /= sLen;

        // Ribbon facing normal `fn = normalize(cross(side, tangent))`
        let fnx = sy * tz - sz * ty;
        let fny = sz * tx - sx * tz;
        let fnz = sx * ty - sy * tx;
        const fnLen = Math.hypot(fnx, fny, fnz) || 1;
        fnx /= fnLen; fny /= fnLen; fnz /= fnLen;

        // Smooth profile taper from root (`factorMax`) to sharp needle tip (`factorMin`)
        const taper =
          stack.profileFactorMax * (1 - t) +
          stack.profileFactorMin * t;
        const hw = effectiveHalfWidth * Math.max(0.05, Math.pow(taper, 0.75));

        const px = ptsX[r], py = ptsY[r], pz = ptsZ[r];

        // Emit Left (-side) & Right (+side) ribbon vertices directly in glTF Y-up: (x, z, -y)
        for (let sideSign = -1; sideSign <= 1; sideSign += 2) {
          const bx = px + sx * hw * sideSign;
          const by = py + sy * hw * sideSign;
          const bz = pz + sz * hw * sideSign;
          const gx = bx;
          const gy = bz;
          const gz = -by;

          // Cylindrical shading normal: blend ribbon normal with ±side for lush 3D fur sheen!
          let cnx = fnx + sx * 0.58 * sideSign;
          let cny = fny + sy * 0.58 * sideSign;
          let cnz = fnz + sz * 0.58 * sideSign;
          const cnLen = Math.hypot(cnx, cny, cnz) || 1;
          cnx /= cnLen; cny /= cnLen; cnz /= cnLen;

          const vo = vCursor * 3;
          positions[vo] = gx;
          positions[vo + 1] = gy;
          positions[vo + 2] = gz;
          normals[vo] = cnx;
          normals[vo + 1] = cnz;
          normals[vo + 2] = -cny;

          uvs[vCursor * 2] = gltfU;
          uvs[vCursor * 2 + 1] = gltfV;
          hairIntercept[vCursor] = t;
          hairRandom[vCursor] = strandRand;
          hairLength[vCursor] = finalLen;

          if (gx < minX) minX = gx; if (gx > maxX) maxX = gx;
          if (gy < minY) minY = gy; if (gy > maxY) maxY = gy;
          if (gz < minZ) minZ = gz; if (gz > maxZ) maxZ = gz;
          vCursor++;
        }
      }

      // Emit quad triangles along the ribbon
      for (let r = 0; r < segs; r++) {
        const v0 = baseVert + r * 2;
        const v1 = v0 + 1;
        const v2 = v0 + 2;
        const v3 = v0 + 3;
        indices[iCursor++] = v0;
        indices[iCursor++] = v1;
        indices[iCursor++] = v2;
        indices[iCursor++] = v1;
        indices[iCursor++] = v3;
        indices[iCursor++] = v2;
      }
    }

    if (vCursor === 0 || iCursor === 0) continue;

    const finalPos = vCursor === totalVerts ? positions : positions.slice(0, vCursor * 3);
    const finalNorm = vCursor === totalVerts ? normals : normals.slice(0, vCursor * 3);
    const finalUV = vCursor === totalVerts ? uvs : uvs.slice(0, vCursor * 2);
    const finalIdx = iCursor === totalTris * 3 ? indices : indices.slice(0, iCursor);
    const finalIntercept = vCursor === totalVerts ? hairIntercept : hairIntercept.slice(0, vCursor);
    const finalRandom = vCursor === totalVerts ? hairRandom : hairRandom.slice(0, vCursor);
    const finalLength = vCursor === totalVerts ? hairLength : hairLength.slice(0, vCursor);

    const primitive: BlendPrimitive = {
      materialSlot: 0,
      positions: finalPos,
      normals: finalNorm,
      uvs: finalUV,
      colors: null,
      joints: null,
      weights: null,
      morphTargets: [],
      indices: finalIdx,
      customAttributes: {
        hair_intercept: { itemSize: 1, array: finalIntercept },
        hair_random: { itemSize: 1, array: finalRandom },
        hair_length: { itemSize: 1, array: finalLength },
      },
      min: Number.isFinite(minX) ? [minX, minY, minZ] : [0, 0, 0],
      max: Number.isFinite(maxX) ? [maxX, maxY, maxZ] : [0, 0, 0],
    };

    const triCount = Math.floor(finalIdx.length / 3);
    result.set(obj.address, {
      name: cv.name,
      address: cv.address,
      primitives: [primitive],
      vertexCount: vCursor,
      polygonCount: Math.floor(triCount / 2),
      triangleCount: triCount,
      hasUVs: true,
      hasVertexColors: false,
      hasSkinning: false,
      shapeKeyNames: [],
      shapeKeyDefaults: [],
      layout: 'modern-soa',
      materialSlots: cv.materialSlots.length > 0 ? cv.materialSlots : obj.materialOverrides,
      keyAddress: 0n,
    });
  }

  return result;
}
