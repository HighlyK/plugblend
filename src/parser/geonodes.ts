/**
 * @module parser/geonodes
 * Pure TypeScript Geometry Nodes DAG evaluator (`NodesModifierData` -> `bNodeTree`).
 * Evaluates procedural geometry primitives, transforms, bounding boxes, joins,
 * material/smooth setters, recursive `GeometryNodeGroup` subgraphs, `NodesModifierSettings`
 * `IDProperty` parameters, point scattering, and `InstanceOnPoints` batches — with zero
 * Blender binary and zero Three.js imports.
 */
import {
  blenderMatrixToGltf,
  composeTRS,
  eulerToQuat,
  mat4Multiply,
} from '../utils/math.js';
import { readPointerStruct, type StructReader } from './sdna.js';
import { extractIdCustomProperties } from './properties.js';
import { extractGeoNodesProgram } from './geonodes-ir.js';
import { GeoNodesVM } from './geonodes-vm.js';
import type {
  BlendFile,
  BlendMaterialData,
  BlendObjectData,
  BlendTimelineInfo,
  GeoNodesInstanceBatch,
  ParsedGeoNodesProgram,
  RawMeshData,
} from '../core/types.js';

interface GNSocket {
  addr: bigint;
  name: string;
  identifier: string;
  type: number; // 0=FLOAT, 1=VECTOR, 2=RGBA, 4=BOOL, 6=INT, 8=GEOMETRY, 9=COLLECTION, 11=OBJECT
  floatVal: number | null;
  intVal: number | null;
  boolVal: boolean | null;
  vecVal: [number, number, number] | null;
  objPtr: bigint;
  colPtr: bigint;
  matPtr: bigint;
}

interface GNNode {
  addr: bigint;
  idname: string;
  name: string;
  idPtr: bigint;
  custom1: number;
  custom2: number;
  inputs: GNSocket[];
  outputs: GNSocket[];
}

interface GNTree {
  name: string;
  ownerAddress: bigint;
  nodes: Map<bigint, GNNode>;
  linkByToSock: Map<bigint, { fromNode: bigint; fromSock: bigint }>;
  multiLinksByToSock: Map<bigint, Array<{ fromNode: bigint; fromSock: bigint }>>;
  outputNode: GNNode | null;
}

interface PointSample {
  pos: [number, number, number];
  rot: [number, number, number];
  scale: [number, number, number];
}

export interface GeoNodesEvalResult {
  mesh: RawMeshData | null;
  batches: GeoNodesInstanceBatch[];
  program: ParsedGeoNodesProgram | null;
  evaluated: boolean;
}

function createEmptyRawMesh(base: RawMeshData, name: string): RawMeshData {
  return {
    ...base,
    name,
    totVert: 0,
    totLoop: 0,
    totPoly: 0,
    positionsBlender: new Float32Array(0),
    legacyNormalsBlender: null,
    loopVerts: new Int32Array(0),
    polyLoopStarts: new Int32Array(0),
    polyLoopCounts: new Int32Array(0),
    polyMatIndex: new Int16Array(0),
    polySmooth: new Uint8Array(0),
    loopUVsBlender: null,
    loopColors: null,
    deformWeights: null,
    shapeKeys: [],
  };
}

function buildPrimitiveMesh(
  base: RawMeshData,
  name: string,
  positions: number[],
  polys: number[][],
  smooth = true,
): RawMeshData {
  const totVert = Math.floor(positions.length / 3);
  const totPoly = polys.length;
  let totLoop = 0;
  for (const f of polys) totLoop += f.length;

  const loopVerts = new Int32Array(totLoop);
  const polyLoopStarts = new Int32Array(totPoly);
  const polyLoopCounts = new Int32Array(totPoly);
  const polyMatIndex = new Int16Array(totPoly);
  const polySmooth = new Uint8Array(totPoly);
  polySmooth.fill(smooth ? 1 : 0);

  let cursor = 0;
  for (let p = 0; p < totPoly; p++) {
    const f = polys[p];
    polyLoopStarts[p] = cursor;
    polyLoopCounts[p] = f.length;
    for (let k = 0; k < f.length; k++) loopVerts[cursor++] = f[k];
  }

  return {
    ...base,
    name,
    totVert,
    totLoop,
    totPoly,
    positionsBlender: new Float32Array(positions),
    legacyNormalsBlender: null,
    loopVerts,
    polyLoopStarts,
    polyLoopCounts,
    polyMatIndex,
    polySmooth,
    loopUVsBlender: null,
    loopColors: null,
    deformWeights: null,
    shapeKeys: [],
  };
}

function createMeshCube(base: RawMeshData, sx: number, sy: number, sz: number): RawMeshData {
  const hx = sx * 0.5, hy = sy * 0.5, hz = sz * 0.5;
  const pos = [
    -hx, -hy, -hz,  hx, -hy, -hz,  hx,  hy, -hz, -hx,  hy, -hz,
    -hx, -hy,  hz,  hx, -hy,  hz,  hx,  hy,  hz, -hx,  hy,  hz,
  ];
  const polys = [
    [0, 3, 2, 1], [4, 5, 6, 7],
    [0, 1, 5, 4], [2, 3, 7, 6],
    [1, 2, 6, 5], [3, 0, 4, 7],
  ];
  return buildPrimitiveMesh(base, 'GN_Cube', pos, polys, false);
}

function createMeshCylinder(
  base: RawMeshData,
  verts: number,
  radius: number,
  depth: number,
  fillType = 1,
): RawMeshData {
  const segs = Math.max(3, Math.min(128, Math.round(verts)));
  const r = Math.max(1e-5, radius);
  const hz = depth * 0.5;
  const pos: number[] = [];
  const polys: number[][] = [];

  for (let i = 0; i < segs; i++) {
    const a = (i / segs) * Math.PI * 2;
    const c = Math.cos(a) * r;
    const s = Math.sin(a) * r;
    pos.push(c, s, -hz); // bottom: 2*i
    pos.push(c, s, hz);  // top: 2*i + 1
  }

  for (let i = 0; i < segs; i++) {
    const ni = (i + 1) % segs;
    const b0 = i * 2, t0 = i * 2 + 1;
    const b1 = ni * 2, t1 = ni * 2 + 1;
    polys.push([b0, b1, t1, t0]);
  }

  if (fillType !== 0) {
    const botCenter = segs * 2;
    const topCenter = segs * 2 + 1;
    pos.push(0, 0, -hz, 0, 0, hz);
    for (let i = 0; i < segs; i++) {
      const ni = (i + 1) % segs;
      polys.push([botCenter, ni * 2, i * 2]);
      polys.push([topCenter, i * 2 + 1, ni * 2 + 1]);
    }
  }

  return buildPrimitiveMesh(base, 'GN_Cylinder', pos, polys, true);
}

function createMeshCone(
  base: RawMeshData,
  verts: number,
  radiusTop: number,
  radiusBottom: number,
  depth: number,
): RawMeshData {
  const segs = Math.max(3, Math.min(128, Math.round(verts)));
  const rT = Math.max(0, radiusTop);
  const rB = Math.max(0, radiusBottom);
  const hz = depth * 0.5;
  const pos: number[] = [];
  const polys: number[][] = [];

  for (let i = 0; i < segs; i++) {
    const a = (i / segs) * Math.PI * 2;
    const c = Math.cos(a), s = Math.sin(a);
    pos.push(c * rB, s * rB, -hz);
    pos.push(c * rT, s * rT, hz);
  }

  for (let i = 0; i < segs; i++) {
    const ni = (i + 1) % segs;
    polys.push([i * 2, ni * 2, ni * 2 + 1, i * 2 + 1]);
  }
  const botC = segs * 2;
  const topC = segs * 2 + 1;
  pos.push(0, 0, -hz, 0, 0, hz);
  if (rB > 1e-6) {
    for (let i = 0; i < segs; i++) polys.push([botC, ((i + 1) % segs) * 2, i * 2]);
  }
  if (rT > 1e-6) {
    for (let i = 0; i < segs; i++) polys.push([topC, i * 2 + 1, ((i + 1) % segs) * 2 + 1]);
  }
  return buildPrimitiveMesh(base, 'GN_Cone', pos, polys, true);
}

function createMeshUVSphere(
  base: RawMeshData,
  segments: number,
  rings: number,
  radius: number,
): RawMeshData {
  const segs = Math.max(3, Math.min(64, Math.round(segments)));
  const rngs = Math.max(2, Math.min(48, Math.round(rings)));
  const r = Math.max(1e-5, radius);
  const pos: number[] = [0, 0, r]; // north pole = 0
  const polys: number[][] = [];

  for (let ri = 1; ri < rngs; ri++) {
    const phi = (ri / rngs) * Math.PI;
    const sp = Math.sin(phi) * r;
    const cp = Math.cos(phi) * r;
    for (let si = 0; si < segs; si++) {
      const theta = (si / segs) * Math.PI * 2;
      pos.push(Math.cos(theta) * sp, Math.sin(theta) * sp, cp);
    }
  }
  const southPole = Math.floor(pos.length / 3);
  pos.push(0, 0, -r);

  // North cap
  for (let si = 0; si < segs; si++) {
    const next = (si + 1) % segs;
    polys.push([0, 1 + si, 1 + next]);
  }
  // Middle rings
  for (let ri = 0; ri < rngs - 2; ri++) {
    const r0 = 1 + ri * segs;
    const r1 = r0 + segs;
    for (let si = 0; si < segs; si++) {
      const next = (si + 1) % segs;
      polys.push([r0 + si, r1 + si, r1 + next, r0 + next]);
    }
  }
  // South cap
  const lastRing = 1 + (rngs - 2) * segs;
  for (let si = 0; si < segs; si++) {
    const next = (si + 1) % segs;
    polys.push([lastRing + si, southPole, lastRing + next]);
  }

  return buildPrimitiveMesh(base, 'GN_UVSphere', pos, polys, true);
}

function createMeshGrid(
  base: RawMeshData,
  sizeX: number,
  sizeY: number,
  vx: number,
  vy: number,
): RawMeshData {
  const nx = Math.max(2, Math.min(128, Math.round(vx)));
  const ny = Math.max(2, Math.min(128, Math.round(vy)));
  const pos: number[] = [];
  const polys: number[][] = [];
  for (let j = 0; j < ny; j++) {
    const ty = (j / (ny - 1) - 0.5) * sizeY;
    for (let i = 0; i < nx; i++) {
      const tx = (i / (nx - 1) - 0.5) * sizeX;
      pos.push(tx, ty, 0);
    }
  }
  for (let j = 0; j < ny - 1; j++) {
    for (let i = 0; i < nx - 1; i++) {
      const a = j * nx + i;
      polys.push([a, a + 1, a + nx + 1, a + nx]);
    }
  }
  return buildPrimitiveMesh(base, 'GN_Grid', pos, polys, false);
}

function transformRawMesh(
  mesh: RawMeshData,
  t: [number, number, number],
  r: [number, number, number],
  s: [number, number, number],
): RawMeshData {
  if (mesh.totVert === 0) return mesh;
  const mat = composeTRS(t, eulerToQuat(r[0], r[1], r[2], 1), s);
  const nextPos = new Float32Array(mesh.positionsBlender.length);
  const m0 = mat[0], m1 = mat[1], m2 = mat[2];
  const m4 = mat[4], m5 = mat[5], m6 = mat[6];
  const m8 = mat[8], m9 = mat[9], m10 = mat[10];
  const m12 = mat[12], m13 = mat[13], m14 = mat[14];
  for (let v = 0; v < mesh.totVert; v++) {
    const o = v * 3;
    const x = mesh.positionsBlender[o];
    const y = mesh.positionsBlender[o + 1];
    const z = mesh.positionsBlender[o + 2];
    nextPos[o] = m0 * x + m4 * y + m8 * z + m12;
    nextPos[o + 1] = m1 * x + m5 * y + m9 * z + m13;
    nextPos[o + 2] = m2 * x + m6 * y + m10 * z + m14;
  }

  // Flip polygon winding if negative determinant scale
  const det = s[0] * s[1] * s[2];
  let nextLoopVerts = mesh.loopVerts;
  if (det < 0) {
    nextLoopVerts = new Int32Array(mesh.loopVerts.length);
    for (let p = 0; p < mesh.totPoly; p++) {
      const st = mesh.polyLoopStarts[p];
      const cnt = mesh.polyLoopCounts[p];
      for (let k = 0; k < cnt; k++) {
        nextLoopVerts[st + k] = mesh.loopVerts[st + (cnt - 1 - k)];
      }
    }
  }

  return {
    ...mesh,
    positionsBlender: nextPos,
    legacyNormalsBlender: null,
    loopVerts: nextLoopVerts,
  };
}

function joinRawMeshes(meshes: RawMeshData[], fallbackBase: RawMeshData): RawMeshData {
  const valid = meshes.filter((m) => m.totVert > 0 && m.totPoly > 0);
  if (valid.length === 0) return createEmptyRawMesh(fallbackBase, fallbackBase.name);
  if (valid.length === 1) return valid[0];

  let totVert = 0, totLoop = 0, totPoly = 0;
  let allHaveUV = true;
  for (const m of valid) {
    totVert += m.totVert;
    totLoop += m.totLoop;
    totPoly += m.totPoly;
    if (!m.loopUVsBlender) allHaveUV = false;
  }

  const positionsBlender = new Float32Array(totVert * 3);
  const loopVerts = new Int32Array(totLoop);
  const polyLoopStarts = new Int32Array(totPoly);
  const polyLoopCounts = new Int32Array(totPoly);
  const polyMatIndex = new Int16Array(totPoly);
  const polySmooth = new Uint8Array(totPoly);
  const loopUVsBlender = allHaveUV ? new Float32Array(totLoop * 2) : null;

  let vOff = 0, lOff = 0, pOff = 0;
  for (const m of valid) {
    positionsBlender.set(m.positionsBlender, vOff * 3);
    for (let l = 0; l < m.totLoop; l++) loopVerts[lOff + l] = vOff + m.loopVerts[l];
    for (let p = 0; p < m.totPoly; p++) {
      polyLoopStarts[pOff + p] = lOff + m.polyLoopStarts[p];
      polyLoopCounts[pOff + p] = m.polyLoopCounts[p];
      polyMatIndex[pOff + p] = m.polyMatIndex[p];
      polySmooth[pOff + p] = m.polySmooth[p];
    }
    if (loopUVsBlender && m.loopUVsBlender) {
      loopUVsBlender.set(m.loopUVsBlender, lOff * 2);
    }
    vOff += m.totVert;
    lOff += m.totLoop;
    pOff += m.totPoly;
  }

  return {
    ...fallbackBase,
    totVert,
    totLoop,
    totPoly,
    positionsBlender,
    legacyNormalsBlender: null,
    loopVerts,
    polyLoopStarts,
    polyLoopCounts,
    polyMatIndex,
    polySmooth,
    loopUVsBlender,
    loopColors: null,
    deformWeights: null,
    shapeKeys: [],
  };
}

function computeMeshBounds(mesh: RawMeshData): {
  min: [number, number, number];
  max: [number, number, number];
} {
  if (mesh.totVert === 0) return { min: [0, 0, 0], max: [0, 0, 0] };
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  const p = mesh.positionsBlender;
  for (let i = 0; i < mesh.totVert; i++) {
    const x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2];
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  }
  return {
    min: [Number.isFinite(minX) ? minX : 0, Number.isFinite(minY) ? minY : 0, Number.isFinite(minZ) ? minZ : 0],
    max: [Number.isFinite(maxX) ? maxX : 0, Number.isFinite(maxY) ? maxY : 0, Number.isFinite(maxZ) ? maxZ : 0],
  };
}

function parseGNTree(file: BlendFile, ntAddr: bigint, ownerAddress = 0n): GNTree | null {
  if (ntAddr === 0n) return null;
  const nt = readPointerStruct(file, ntAddr, 'bNodeTree', ownerAddress);
  if (!nt) return null;
  const treeOwner = nt.ownerAddress;
  const name = nt.idName(true) || 'GeometryNodes';

  const readSocks = (nr: StructReader, field: 'inputs' | 'outputs'): GNSocket[] => {
    const out: GNSocket[] = [];
    for (const sr of nr.listBase(field, 'bNodeSocket')) {
      const addr = sr.blockAddress;
      if (!addr) continue;
      const stype = sr.int('type', -1);
      const dv = sr.ptr('default_value');
      let floatVal: number | null = null;
      let intVal: number | null = null;
      let boolVal: boolean | null = null;
      let vecVal: [number, number, number] | null = null;
      let objPtr = 0n;
      let colPtr = 0n;
      let matPtr = 0n;

      if (field === 'inputs' && dv !== 0n) {
        if (stype === 0) {
          floatVal = readPointerStruct(file, dv, 'bNodeSocketValueFloat', treeOwner)?.float('value', 0) ?? null;
        } else if (stype === 6) {
          intVal = readPointerStruct(file, dv, 'bNodeSocketValueInt', treeOwner)?.int('value', 0) ?? null;
        } else if (stype === 4) {
          const bv = readPointerStruct(file, dv, 'bNodeSocketValueBoolean', treeOwner);
          if (bv) boolVal = bv.int('value', 0) !== 0;
        } else if (stype === 1) {
          const arr = readPointerStruct(file, dv, 'bNodeSocketValueVector', treeOwner)?.floatArray('value') ?? [];
          if (arr.length >= 3) vecVal = [arr[0], arr[1], arr[2]];
        } else {
          const objVal = readPointerStruct(file, dv, 'bNodeSocketValueObject', treeOwner);
          if (objVal) objPtr = objVal.ptr('value');
          const colVal = readPointerStruct(file, dv, 'bNodeSocketValueCollection', treeOwner);
          if (colVal) colPtr = colVal.ptr('value');
          const matVal = readPointerStruct(file, dv, 'bNodeSocketValueMaterial', treeOwner);
          if (matVal) matPtr = matVal.ptr('value');
        }
      }

      out.push({
        addr,
        name: sr.string('name'),
        identifier: sr.string('identifier') || sr.string('name'),
        type: stype,
        floatVal,
        intVal,
        boolVal,
        vecVal,
        objPtr,
        colPtr,
        matPtr,
      });
    }
    return out;
  };

  const nodes = new Map<bigint, GNNode>();
  let outputNode: GNNode | null = null;
  for (const nr of nt.listBase('nodes', 'bNode')) {
    const addr = nr.blockAddress;
    if (!addr) continue;
    const idname = nr.string('idname');
    const node: GNNode = {
      addr,
      idname,
      name: nr.string('name') || idname,
      idPtr: nr.ptr('id'),
      custom1: nr.int('custom1', 0),
      custom2: nr.int('custom2', 0),
      inputs: readSocks(nr, 'inputs'),
      outputs: readSocks(nr, 'outputs'),
    };
    nodes.set(addr, node);
    if (idname === 'NodeGroupOutput' && !outputNode) outputNode = node;
  }

  const linkByToSock = new Map<bigint, { fromNode: bigint; fromSock: bigint }>();
  const multiLinksByToSock = new Map<bigint, Array<{ fromNode: bigint; fromSock: bigint }>>();
  for (const lr of nt.listBase('links', 'bNodeLink')) {
    const fromNode = lr.ptr('fromnode');
    const fromSock = lr.ptr('fromsock');
    const toSock = lr.ptr('tosock');
    if (fromNode === 0n || toSock === 0n) continue;
    if (!linkByToSock.has(toSock)) linkByToSock.set(toSock, { fromNode, fromSock });
    let arr = multiLinksByToSock.get(toSock);
    if (!arr) {
      arr = [];
      multiLinksByToSock.set(toSock, arr);
    }
    arr.push({ fromNode, fromSock });
  }

  return { name, ownerAddress: treeOwner, nodes, linkByToSock, multiLinksByToSock, outputNode };
}

function readModifierSettingsProps(file: BlendFile, mod: StructReader): Record<string, unknown> {
  const settings = mod.sub('settings');
  if (!settings) return {};
  const propsPtr = settings.ptr('properties');
  if (propsPtr === 0n) return {};
  const propRoot = readPointerStruct(file, propsPtr, 'IDProperty', mod.ownerAddress);
  if (!propRoot) return {};
  // Reuse `IDProperty` reader by wrapping or scanning children directly
  const data = propRoot.sub('data');
  if (!data) return {};
  const out: Record<string, unknown> = {};
  const fakeParent = {
    ptr: (name: string) => (name === 'properties' ? propsPtr : 0n),
    ownerAddress: mod.ownerAddress,
    sub: () => null,
  };
  void fakeParent;
  const children = data.listBase('group', 'IDProperty');
  for (const ch of children) {
    const k = ch.string('name');
    if (!k) continue;
    const type = ch.int('type', -1);
    const cd = ch.sub('data');
    if (!cd) continue;
    if (type === 1) {
      out[k] = cd.int('val', 0);
    } else if (type === 2) {
      const buf = new ArrayBuffer(4);
      new DataView(buf).setInt32(0, cd.int('val', 0), true);
      out[k] = new DataView(buf).getFloat32(0, true);
    } else if (type === 10) {
      out[k] = cd.int('val', 0) !== 0;
    } else if (type === 5) {
      const len = ch.int('len', 0);
      const sub = ch.int('subtype', 0);
      const ptr = cd.ptr('pointer');
      if (ptr !== 0n && len > 0 && len <= 16) {
        const blk = file.localBlocksByOwner.get(mod.ownerAddress)?.get(ptr) ?? file.blockByAddress.get(ptr);
        if (blk && sub === 2 && blk.size >= len * 4) {
          const le = file.header.endianness === 'little';
          const { view, offset } = file.source.sliceView(blk.dataOffset, len * 4);
          const arr: number[] = [];
          for (let i = 0; i < len; i++) arr.push(view.getFloat32(offset + i * 4, le));
          out[k] = arr;
        }
      }
    }
  }
  void extractIdCustomProperties;
  return out;
}

function evalMathOp(op: number, a: number, b: number, clamp: boolean): number {
  let r: number;
  switch (op) {
    case 0: r = a + b; break;
    case 1: r = a - b; break;
    case 2: r = a * b; break;
    case 3: r = Math.abs(b) > 1e-8 ? a / b : 0; break;
    case 4: r = Math.sin(a); break;
    case 5: r = Math.cos(a); break;
    case 6: r = Math.tan(a); break;
    case 7: r = Math.asin(Math.max(-1, Math.min(1, a))); break;
    case 8: r = Math.acos(Math.max(-1, Math.min(1, a))); break;
    case 9: r = Math.atan(a); break;
    case 10: r = Math.pow(Math.max(0, a), b); break;
    case 11: r = a > 1e-8 && b > 1e-8 ? Math.log(a) / Math.log(b) : 0; break;
    case 12: r = Math.min(a, b); break;
    case 13: r = Math.max(a, b); break;
    case 14: r = Math.round(a); break;
    case 15: r = a < b ? 1 : 0; break;
    case 16: r = a > b ? 1 : 0; break;
    case 17: r = Math.abs(b) > 1e-8 ? a % b : 0; break;
    case 18: r = Math.abs(a); break;
    case 19: r = Math.atan2(a, b); break;
    case 20: r = Math.floor(a); break;
    case 21: r = Math.ceil(a); break;
    case 22: r = a - Math.floor(a); break;
    case 23: r = Math.sqrt(Math.max(0, a)); break;
    case 24: r = a > 1e-8 ? 1 / Math.sqrt(a) : 0; break;
    case 25: r = Math.sign(a); break;
    case 26: r = Math.exp(Math.min(20, a)); break;
    default: r = a; break;
  }
  if (!Number.isFinite(r)) r = 0;
  return clamp ? Math.max(0, Math.min(1, r)) : r;
}

function evalVectorMathOp(
  op: number,
  a: [number, number, number],
  b: [number, number, number],
  scale: number,
): { vec: [number, number, number]; val: number } {
  switch (op) {
    case 0: return { vec: [a[0] + b[0], a[1] + b[1], a[2] + b[2]], val: 0 }; // ADD
    case 1: return { vec: [a[0] - b[0], a[1] - b[1], a[2] - b[2]], val: 0 }; // SUBTRACT
    case 2: return { vec: [a[0] * b[0], a[1] * b[1], a[2] * b[2]], val: 0 }; // MULTIPLY
    case 3: return {
      vec: [
        Math.abs(b[0]) > 1e-8 ? a[0] / b[0] : 0,
        Math.abs(b[1]) > 1e-8 ? a[1] / b[1] : 0,
        Math.abs(b[2]) > 1e-8 ? a[2] / b[2] : 0,
      ],
      val: 0,
    }; // DIVIDE
    case 4: return {
      vec: [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
      val: 0,
    }; // CROSS
    case 9: return { vec: [0, 0, 0], val: a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }; // DOT
    case 10: return { vec: [0, 0, 0], val: Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) }; // DISTANCE
    case 11: return { vec: [0, 0, 0], val: Math.hypot(a[0], a[1], a[2]) }; // LENGTH
    case 12: return { vec: [a[0] * scale, a[1] * scale, a[2] * scale], val: 0 }; // SCALE
    case 13: {
      const l = Math.hypot(a[0], a[1], a[2]);
      return { vec: l > 1e-8 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 0, 0], val: l };
    }
    case 19: return { vec: [Math.abs(a[0]), Math.abs(a[1]), Math.abs(a[2])], val: 0 }; // ABSOLUTE
    case 20: return { vec: [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.min(a[2], b[2])], val: 0 };
    case 21: return { vec: [Math.max(a[0], b[0]), Math.max(a[1], b[1]), Math.max(a[2], b[2])], val: 0 };
    default: return { vec: [...a], val: 0 };
  }
}

/**
 * Evaluates a `NodesModifierData` Geometry Nodes graph cleanly in pure TypeScript.
 * Handles BOTH geometry-producing/transforming graphs (e.g. `cube_diorama.blend` `book.thickness`
 * and primitive-building GeoNodes) AND point-scattering/instancing graphs!
 */
export function evaluateGeometryNodesGraph(
  file: BlendFile,
  mod: StructReader,
  sourceMesh: RawMeshData,
  sourceObj: BlendObjectData,
  objects: Map<bigint, BlendObjectData>,
  materialsMap?: Map<bigint, BlendMaterialData>,
  rawMeshesMap?: Map<bigint, RawMeshData>,
  timeline?: BlendTimelineInfo,
  postBevel?: { width: number; segments: number } | null,
  objectRawMeshesMap?: Map<bigint, RawMeshData>,
): GeoNodesEvalResult {
  const ngAddr = mod.ptr('node_group');
  if (ngAddr === 0n) return { mesh: null, batches: [], program: null, evaluated: false };

  // 0. Try full Geometry Nodes VM first (supports Repeat Zones, Simulation Zones, SceneTime,
  //    nested GeometryNodeGroups, CollectionInfo, DistributePointsOnFaces, PointsToVolume/VolumeToMesh,
  //    Curves/CurveToMesh, Fields, CaptureAttribute, StoreNamedAttribute, and GPU InstancedMesh batches!)
  if (materialsMap && rawMeshesMap) {
    try {
      const program = extractGeoNodesProgram(
        file,
        mod,
        sourceObj,
        sourceMesh,
        objects,
        materialsMap,
        rawMeshesMap,
        objectRawMeshesMap,
      );
      if (program) {
        if (postBevel) program.postBevel = postBevel;
        const matAddrByName = new Map<string, bigint>();
        for (const [addr, mat] of materialsMap.entries()) {
          if (mat.name) matAddrByName.set(mat.name, addr);
        }
        const fps = timeline?.effectiveFps || 24;
        const initFrame = timeline?.currentFrame ?? 1;
        const vm = new GeoNodesVM(program);
        const vmOut = vm.evaluate({
          frame: initFrame,
          seconds: initFrame / fps,
          dt: 1 / fps,
          stepSimulation: false, // Frame 0 rest state at parse time; runtime steps live!
          materialAddrByName: matAddrByName,
        });
        if (
          vmOut.supportedOps > 0 &&
          vmOut.unsupportedOps === 0 &&
          (vmOut.realizedMesh.totPoly > 0 || vmOut.instanceBatches.length > 0)
        ) {
          // Convert VM prototype instance batches into GPU `GeoNodesInstanceBatch[]` (world Y-up matrices!)
          const vmBatches: GeoNodesInstanceBatch[] = [];
          for (const ib of vmOut.instanceBatches) {
            let protoAddr = 0n;
            try {
              protoAddr = BigInt(`0x${ib.objectAddressHex}`);
            } catch {
              continue;
            }
            const protoObj = objects.get(protoAddr);
            if (!protoObj || protoObj.type !== 'MESH' || protoObj.dataAddress === 0n) continue;
            const matricesGltf = new Float32Array(ib.count * 16);
            for (let i = 0; i < ib.count; i++) {
              const localM = Array.from(ib.matricesBlender.subarray(i * 16, i * 16 + 16));
              const worldB = mat4Multiply(sourceObj.matrixWorldBlender, localM);
              matricesGltf.set(blenderMatrixToGltf(worldB), i * 16);
            }
            vmBatches.push({
              sourceObjectName: sourceObj.name,
              instanceObjectAddress: protoObj.address,
              instanceMeshAddress: protoObj.dataAddress,
              matricesGltf,
              count: ib.count,
              nodeGroupName: program.nodeGroupName,
            });
          }

          return {
            mesh:
              vmOut.realizedMesh.totPoly > 0
                ? {
                    ...vmOut.realizedMesh,
                    address: sourceMesh.address,
                    keyAddress: sourceMesh.keyAddress,
                  }
                : null,
            batches: vmBatches,
            program:
              program.hasSceneTime || program.hasSimulationZone || program.hasRepeatZone
                ? program
                : null,
            evaluated: true,
          };
        }
      }
    } catch {
      // Fall through cleanly to legacy scatter / static DAG evaluator
    }
  }

  const tree = parseGNTree(file, ngAddr, mod.ownerAddress);
  if (!tree) return { mesh: null, batches: [], program: null, evaluated: false };

  // Never overwrite complex experimental simulation / cloth dynamics / hair graphs with empty fallback
  for (const n of tree.nodes.values()) {
    if (
      n.idname === 'GeometryNodeSimulationInput' ||
      n.idname === 'GeometryNodeSimulationOutput' ||
      n.idname === 'NodeClosureInput' ||
      n.idname === 'GeometryNodeRepeatInput'
    ) {
      // Unsupported Simulation / Closure / Repeat zones fall back safely to baked base mesh
      return { mesh: null, batches: [], program: null, evaluated: false };
    }
  }

  const modProps = readModifierSettingsProps(file, mod);

  const resolveInputOverride = (sock: GNSocket): unknown => {
    if (sock.identifier in modProps) return modProps[sock.identifier];
    if (sock.name in modProps) return modProps[sock.name];
    return undefined;
  };

  const findSocket = (node: GNNode, names: string[], indexFallback = -1): GNSocket | null => {
    for (const nm of names) {
      const exact = node.inputs.find((s) => s.name === nm || s.identifier === nm);
      if (exact) return exact;
    }
    if (indexFallback >= 0 && indexFallback < node.inputs.length) {
      return node.inputs[indexFallback];
    }
    return null;
  };

  const evalFloat = (sock: GNSocket | null, fallback: number, depth = 0): number => {
    if (!sock || depth > 12) return fallback;
    const link = tree.linkByToSock.get(sock.addr);
    if (!link) {
      if (sock.floatVal !== null) return sock.floatVal;
      if (sock.intVal !== null) return sock.intVal;
      return fallback;
    }
    const src = tree.nodes.get(link.fromNode);
    if (!src) return fallback;
    if (src.idname === 'NodeReroute') {
      return evalFloat(src.inputs[0] ?? null, fallback, depth + 1);
    }
    if (src.idname === 'NodeGroupInput') {
      const outSock = src.outputs.find((s) => s.addr === link.fromSock);
      if (outSock) {
        const ov = resolveInputOverride(outSock);
        if (typeof ov === 'number') return ov;
      }
      return fallback;
    }
    if (src.idname === 'ShaderNodeValue' || src.idname === 'FunctionNodeInputInt') {
      return src.outputs[0]?.floatVal ?? src.outputs[0]?.intVal ?? fallback;
    }
    if (src.idname === 'ShaderNodeMath') {
      const a = evalFloat(src.inputs[0] ?? null, 0, depth + 1);
      const b = evalFloat(src.inputs[1] ?? null, 0, depth + 1);
      return evalMathOp(src.custom1, a, b, src.custom2 !== 0);
    }
    if (src.idname === 'ShaderNodeVectorMath') {
      const a = evalVec(src.inputs[0] ?? null, [0, 0, 0], depth + 1);
      const b = evalVec(src.inputs[1] ?? null, [0, 0, 0], depth + 1);
      const sc = evalFloat(findSocket(src, ['Scale'], 3), 1, depth + 1);
      return evalVectorMathOp(src.custom1, a, b, sc).val;
    }
    if (src.idname === 'ShaderNodeSeparateXYZ') {
      const v = evalVec(src.inputs[0] ?? null, [0, 0, 0], depth + 1);
      const outSock = src.outputs.find((s) => s.addr === link.fromSock);
      if (outSock?.name === 'Y') return v[1];
      if (outSock?.name === 'Z') return v[2];
      return v[0];
    }
    if (src.idname === 'ShaderNodeMapRange') {
      const val = evalFloat(findSocket(src, ['Value'], 0), 0, depth + 1);
      const fMin = evalFloat(findSocket(src, ['From Min'], 1), 0, depth + 1);
      const fMax = evalFloat(findSocket(src, ['From Max'], 2), 1, depth + 1);
      const tMin = evalFloat(findSocket(src, ['To Min'], 3), 0, depth + 1);
      const tMax = evalFloat(findSocket(src, ['To Max'], 4), 1, depth + 1);
      const span = Math.abs(fMax - fMin) > 1e-8 ? fMax - fMin : 1;
      let t = (val - fMin) / span;
      if (src.custom2 !== 0) t = Math.max(0, Math.min(1, t));
      return tMin + (tMax - tMin) * t;
    }
    return fallback;
  };

  const evalVec = (
    sock: GNSocket | null,
    fallback: [number, number, number],
    depth = 0,
  ): [number, number, number] => {
    if (!sock || depth > 12) return fallback;
    const link = tree.linkByToSock.get(sock.addr);
    if (!link) {
      return sock.vecVal ? [...sock.vecVal] : fallback;
    }
    const src = tree.nodes.get(link.fromNode);
    if (!src) return fallback;
    if (src.idname === 'NodeReroute') {
      return evalVec(src.inputs[0] ?? null, fallback, depth + 1);
    }
    if (src.idname === 'NodeGroupInput') {
      const outSock = src.outputs.find((s) => s.addr === link.fromSock);
      if (outSock) {
        const ov = resolveInputOverride(outSock);
        if (Array.isArray(ov) && ov.length >= 3) {
          return [Number(ov[0]) || 0, Number(ov[1]) || 0, Number(ov[2]) || 0];
        }
        if (typeof ov === 'number') return [ov, ov, ov];
      }
      return fallback;
    }
    if (src.idname === 'ShaderNodeCombineXYZ') {
      return [
        evalFloat(findSocket(src, ['X'], 0), 0, depth + 1),
        evalFloat(findSocket(src, ['Y'], 1), 0, depth + 1),
        evalFloat(findSocket(src, ['Z'], 2), 0, depth + 1),
      ];
    }
    if (src.idname === 'ShaderNodeVectorMath') {
      const a = evalVec(src.inputs[0] ?? null, [0, 0, 0], depth + 1);
      const b = evalVec(src.inputs[1] ?? null, [0, 0, 0], depth + 1);
      const sc = evalFloat(findSocket(src, ['Scale'], 3), 1, depth + 1);
      return evalVectorMathOp(src.custom1, a, b, sc).vec;
    }
    if (src.idname === 'GeometryNodeBoundBox') {
      const geoSock = findSocket(src, ['Geometry'], 0);
      const g = evalGeometrySocket(geoSock, depth + 1) ?? sourceMesh;
      const bounds = computeMeshBounds(g);
      const outSock = src.outputs.find((s) => s.addr === link.fromSock);
      return outSock?.name === 'Max' ? bounds.max : bounds.min;
    }
    if (src.idname === 'ShaderNodeMath') {
      const f = evalFloat(sock, fallback[0], depth);
      return [f, f, f];
    }
    return fallback;
  };

  let meshSupportedOps = 0;
  let meshUnsupportedOps = 0;

  const evalGeometryNode = (nodeAddr: bigint, depth = 0): RawMeshData | null => {
    if (depth > 12) return null;
    const n = tree.nodes.get(nodeAddr);
    if (!n) return null;

    switch (n.idname) {
      case 'NodeGroupInput':
        return sourceMesh;
      case 'NodeReroute':
        return evalGeometrySocket(n.inputs[0] ?? null, depth + 1);
      case 'GeometryNodeMeshCube': {
        meshSupportedOps++;
        const sz = evalVec(findSocket(n, ['Size'], 0), [1, 1, 1], depth + 1);
        return createMeshCube(sourceMesh, sz[0], sz[1], sz[2]);
      }
      case 'GeometryNodeMeshCylinder': {
        meshSupportedOps++;
        const verts = evalFloat(findSocket(n, ['Vertices'], 0), 32, depth + 1);
        const radius = evalFloat(findSocket(n, ['Radius'], 3), 1, depth + 1);
        const depthVal = evalFloat(findSocket(n, ['Depth'], 4), 2, depth + 1);
        return createMeshCylinder(sourceMesh, verts, radius, depthVal, n.custom1 || 1);
      }
      case 'GeometryNodeMeshCone': {
        meshSupportedOps++;
        const verts = evalFloat(findSocket(n, ['Vertices'], 0), 32, depth + 1);
        const rTop = evalFloat(findSocket(n, ['Radius Top'], 3), 0, depth + 1);
        const rBot = evalFloat(findSocket(n, ['Radius Bottom'], 4), 1, depth + 1);
        const depthVal = evalFloat(findSocket(n, ['Depth'], 5), 2, depth + 1);
        return createMeshCone(sourceMesh, verts, rTop, rBot, depthVal);
      }
      case 'GeometryNodeMeshUVSphere': {
        meshSupportedOps++;
        const segs = evalFloat(findSocket(n, ['Segments'], 0), 32, depth + 1);
        const rings = evalFloat(findSocket(n, ['Rings'], 1), 16, depth + 1);
        const radius = evalFloat(findSocket(n, ['Radius'], 2), 1, depth + 1);
        return createMeshUVSphere(sourceMesh, segs, rings, radius);
      }
      case 'GeometryNodeMeshGrid': {
        meshSupportedOps++;
        const sx = evalFloat(findSocket(n, ['Size X'], 0), 1, depth + 1);
        const sy = evalFloat(findSocket(n, ['Size Y'], 1), 1, depth + 1);
        const vx = evalFloat(findSocket(n, ['Vertices X'], 2), 3, depth + 1);
        const vy = evalFloat(findSocket(n, ['Vertices Y'], 3), 3, depth + 1);
        return createMeshGrid(sourceMesh, sx, sy, vx, vy);
      }
      case 'GeometryNodeTransform': {
        meshSupportedOps++;
        const base = evalGeometrySocket(findSocket(n, ['Geometry'], 0), depth + 1);
        if (!base) return null;
        const t = evalVec(findSocket(n, ['Translation'], 1), [0, 0, 0], depth + 1);
        const r = evalVec(findSocket(n, ['Rotation'], 2), [0, 0, 0], depth + 1);
        const s = evalVec(findSocket(n, ['Scale'], 3), [1, 1, 1], depth + 1);
        return transformRawMesh(base, t, r, s);
      }
      case 'GeometryNodeJoinGeometry': {
        meshSupportedOps++;
        const geoSock = findSocket(n, ['Geometry'], 0);
        if (!geoSock) return null;
        const multi = tree.multiLinksByToSock.get(geoSock.addr) ?? [];
        const parts: RawMeshData[] = [];
        for (const l of multi) {
          const part = evalGeometryNode(l.fromNode, depth + 1);
          if (part && part.totPoly > 0) parts.push(part);
        }
        return parts.length > 0 ? joinRawMeshes(parts, sourceMesh) : null;
      }
      case 'GeometryNodeSetShadeSmooth': {
        meshSupportedOps++;
        const base = evalGeometrySocket(findSocket(n, ['Geometry'], 0), depth + 1);
        if (!base) return null;
        const smoothSock = findSocket(n, ['Shade Smooth'], 2);
        const isSmooth = smoothSock?.boolVal !== false;
        const nextSmooth = new Uint8Array(base.totPoly);
        nextSmooth.fill(isSmooth ? 1 : 0);
        return { ...base, polySmooth: nextSmooth };
      }
      case 'GeometryNodeSetMaterialIndex': {
        meshSupportedOps++;
        const base = evalGeometrySocket(findSocket(n, ['Geometry'], 0), depth + 1);
        if (!base) return null;
        const idx = Math.max(0, Math.round(evalFloat(findSocket(n, ['Material Index'], 2), 0, depth + 1)));
        const nextMat = new Int16Array(base.totPoly);
        nextMat.fill(idx);
        return { ...base, polyMatIndex: nextMat };
      }
      case 'GeometryNodeSetMaterial': {
        meshSupportedOps++;
        const base = evalGeometrySocket(findSocket(n, ['Geometry'], 0), depth + 1);
        if (!base) return null;
        const matSock = findSocket(n, ['Material'], 2);
        const matPtr = matSock?.matPtr ?? 0n;
        if (matPtr === 0n) return base;
        const slots = [...base.materialSlots];
        let slotIdx = slots.indexOf(matPtr);
        if (slotIdx === -1) {
          slotIdx = slots.length;
          slots.push(matPtr);
        }
        const nextMat = new Int16Array(base.totPoly);
        nextMat.fill(slotIdx);
        return { ...base, materialSlots: slots, polyMatIndex: nextMat };
      }
      case 'GeometryNodeSwitch': {
        meshSupportedOps++;
        const cond = evalFloat(findSocket(n, ['Switch'], 0), 0, depth + 1) !== 0;
        const falseSock = findSocket(n, ['False'], 1);
        const trueSock = findSocket(n, ['True'], 2);
        return evalGeometrySocket(cond ? trueSock : falseSock, depth + 1);
      }
      case 'GeometryNodeSetPosition': {
        // Constant offset pass-through (preserves mesh without corrupting complex field positions)
        const base = evalGeometrySocket(findSocket(n, ['Geometry'], 0), depth + 1);
        if (!base) return null;
        const offSock = findSocket(n, ['Offset'], 3);
        const posSock = findSocket(n, ['Position'], 2);
        const hasPosLink = Boolean(posSock && tree.linkByToSock.has(posSock.addr));
        if (hasPosLink) {
          meshUnsupportedOps++;
          return null; // Field-driven SetPosition: preserve base mesh safely
        }
        const off = evalVec(offSock, [0, 0, 0], depth + 1);
        if (Math.hypot(off[0], off[1], off[2]) > 1e-6) {
          meshSupportedOps++;
          return transformRawMesh(base, off, [0, 0, 0], [1, 1, 1]);
        }
        return base;
      }
      default:
        meshUnsupportedOps++;
        return null;
    }
  };

  const evalGeometrySocket = (sock: GNSocket | null, depth = 0): RawMeshData | null => {
    if (!sock) return null;
    const link = tree.linkByToSock.get(sock.addr);
    if (!link) return null;
    return evalGeometryNode(link.fromNode, depth);
  };

  // 1. Evaluate InstanceOnPoints batches (scattering / procedural instancing)
  const evalPoints = (nodeAddr: bigint, depth = 0): PointSample[] => {
    if (depth > 8) return [];
    const n = tree.nodes.get(nodeAddr);
    if (!n) return [];
    if (n.idname === 'NodeReroute') {
      const l = n.inputs[0] ? tree.linkByToSock.get(n.inputs[0].addr) : undefined;
      return l ? evalPoints(l.fromNode, depth + 1) : [];
    }
    if (n.idname === 'NodeGroupInput') {
      const pts: PointSample[] = [];
      const limit = Math.min(sourceMesh.totVert, 5000);
      for (let i = 0; i < limit; i++) {
        pts.push({
          pos: [
            sourceMesh.positionsBlender[i * 3],
            sourceMesh.positionsBlender[i * 3 + 1],
            sourceMesh.positionsBlender[i * 3 + 2],
          ],
          rot: [0, 0, 0],
          scale: [1, 1, 1],
        });
      }
      return pts;
    }
    if (n.idname === 'GeometryNodeMeshGrid') {
      const sizeX = evalFloat(findSocket(n, ['Size X'], 0), 1, depth + 1);
      const sizeY = evalFloat(findSocket(n, ['Size Y'], 1), 1, depth + 1);
      const vx = Math.max(1, Math.min(100, Math.round(evalFloat(findSocket(n, ['Vertices X'], 2), 3, depth + 1))));
      const vy = Math.max(1, Math.min(100, Math.round(evalFloat(findSocket(n, ['Vertices Y'], 3), 3, depth + 1))));
      const pts: PointSample[] = [];
      for (let iy = 0; iy < vy; iy++) {
        const ty = vy > 1 ? iy / (vy - 1) - 0.5 : 0;
        for (let ix = 0; ix < vx; ix++) {
          const tx = vx > 1 ? ix / (vx - 1) - 0.5 : 0;
          pts.push({ pos: [tx * sizeX, ty * sizeY, 0], rot: [0, 0, 0], scale: [1, 1, 1] });
        }
      }
      return pts;
    }
    if (n.idname === 'GeometryNodeMeshLine') {
      const count = Math.max(1, Math.min(2000, Math.round(evalFloat(findSocket(n, ['Count'], 0), 10, depth + 1))));
      const start = evalVec(findSocket(n, ['Start Location'], 2), [0, 0, 0], depth + 1);
      const off = evalVec(findSocket(n, ['Offset'], 3), [0, 0, 1], depth + 1);
      const pts: PointSample[] = [];
      for (let i = 0; i < count; i++) {
        pts.push({
          pos: [start[0] + off[0] * i, start[1] + off[1] * i, start[2] + off[2] * i],
          rot: [0, 0, 0],
          scale: [1, 1, 1],
        });
      }
      return pts;
    }
    if (n.idname === 'GeometryNodeDistributePointsOnFaces') {
      const density = Math.max(0.01, Math.min(1000, evalFloat(findSocket(n, ['Density'], 3), 10, depth + 1)));
      const seed = Math.round(evalFloat(findSocket(n, ['Seed'], 6), 0, depth + 1));
      const meshSrc = evalGeometrySocket(findSocket(n, ['Mesh'], 0), depth + 1) ?? sourceMesh;
      let rngState = (seed ^ 0x9e3779b9) >>> 0;
      const rand = () => {
        rngState = (rngState * 1664525 + 1013904223) >>> 0;
        return rngState / 4294967296;
      };
      const pts: PointSample[] = [];
      const pos = meshSrc.positionsBlender;
      const maxPts = 4000;
      for (let p = 0; p < meshSrc.totPoly && pts.length < maxPts; p++) {
        const s = meshSrc.polyLoopStarts[p];
        const c = meshSrc.polyLoopCounts[p];
        if (c < 3) continue;
        const i0 = meshSrc.loopVerts[s] * 3;
        for (let k = 1; k < c - 1 && pts.length < maxPts; k++) {
          const i1 = meshSrc.loopVerts[s + k] * 3;
          const i2 = meshSrc.loopVerts[s + k + 1] * 3;
          const ax = pos[i1] - pos[i0], ay = pos[i1 + 1] - pos[i0 + 1], az = pos[i1 + 2] - pos[i0 + 2];
          const bx = pos[i2] - pos[i0], by = pos[i2 + 1] - pos[i0 + 1], bz = pos[i2 + 2] - pos[i0 + 2];
          const area = 0.5 * Math.hypot(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx);
          const expected = area * density;
          const count = Math.floor(expected) + (rand() < expected - Math.floor(expected) ? 1 : 0);
          for (let j = 0; j < count && pts.length < maxPts; j++) {
            let r1 = rand();
            let r2 = rand();
            if (r1 + r2 > 1) {
              r1 = 1 - r1;
              r2 = 1 - r2;
            }
            const r0 = 1 - r1 - r2;
            pts.push({
              pos: [
                r0 * pos[i0] + r1 * pos[i1] + r2 * pos[i2],
                r0 * pos[i0 + 1] + r1 * pos[i1 + 1] + r2 * pos[i2 + 1],
                r0 * pos[i0 + 2] + r1 * pos[i1 + 2] + r2 * pos[i2 + 2],
              ],
              rot: [0, 0, 0],
              scale: [1, 1, 1],
            });
          }
        }
      }
      return pts;
    }
    if (n.idname === 'GeometryNodeTransform') {
      const geoSock = findSocket(n, ['Geometry'], 0);
      const l = geoSock ? tree.linkByToSock.get(geoSock.addr) : undefined;
      if (!l) return [];
      const basePts = evalPoints(l.fromNode, depth + 1);
      const t = evalVec(findSocket(n, ['Translation'], 1), [0, 0, 0], depth + 1);
      const r = evalVec(findSocket(n, ['Rotation'], 2), [0, 0, 0], depth + 1);
      const sc = evalVec(findSocket(n, ['Scale'], 3), [1, 1, 1], depth + 1);
      const m = composeTRS(t, eulerToQuat(r[0], r[1], r[2], 1), sc);
      return basePts.map((pt) => {
        const [x, y, z] = pt.pos;
        return {
          pos: [
            m[0] * x + m[4] * y + m[8] * z + m[12],
            m[1] * x + m[5] * y + m[9] * z + m[13],
            m[2] * x + m[6] * y + m[10] * z + m[14],
          ],
          rot: [pt.rot[0] + r[0], pt.rot[1] + r[1], pt.rot[2] + r[2]],
          scale: [pt.scale[0] * sc[0], pt.scale[1] * sc[1], pt.scale[2] * sc[2]],
        };
      });
    }
    return [];
  };

  const resolveInstanceObject = (nodeAddr: bigint): BlendObjectData | null => {
    const n = tree.nodes.get(nodeAddr);
    if (!n) return null;
    if (n.idname === 'NodeReroute') {
      const l = n.inputs[0] ? tree.linkByToSock.get(n.inputs[0].addr) : undefined;
      return l ? resolveInstanceObject(l.fromNode) : null;
    }
    if (n.idname === 'GeometryNodeObjectInfo') {
      const objSock = findSocket(n, ['Object'], 0);
      const ptr = objSock?.objPtr || n.idPtr;
      if (ptr !== 0n) return objects.get(ptr) ?? null;
    }
    if (n.idname === 'GeometryNodeCollectionInfo') {
      const colSock = findSocket(n, ['Collection'], 0);
      const colPtr = colSock?.colPtr || n.idPtr;
      const col = colPtr !== 0n ? readPointerStruct(file, colPtr, 'Collection') : null;
      if (col) {
        const firstGo = col.listBase('gobject', 'CollectionObject')[0];
        const obPtr = firstGo?.ptr('ob') ?? 0n;
        if (obPtr !== 0n) return objects.get(obPtr) ?? null;
      }
    }
    return null;
  };

  const batches: GeoNodesInstanceBatch[] = [];
  for (const node of tree.nodes.values()) {
    if (node.idname !== 'GeometryNodeInstanceOnPoints') continue;
    const ptsSock = findSocket(node, ['Points'], 0);
    const instSock = findSocket(node, ['Instance'], 2);
    const rotSock = findSocket(node, ['Rotation'], 5);
    const scaleSock = findSocket(node, ['Scale'], 6);
    const ptsLink = ptsSock ? tree.linkByToSock.get(ptsSock.addr) : undefined;
    const instLink = instSock ? tree.linkByToSock.get(instSock.addr) : undefined;
    if (!ptsLink || !instLink) continue;

    const points = evalPoints(ptsLink.fromNode, 0);
    const targetObj = resolveInstanceObject(instLink.fromNode);
    if (!targetObj || targetObj.type !== 'MESH' || points.length === 0) continue;

    const baseRot = evalVec(rotSock, [0, 0, 0], 0);
    const baseScale = evalVec(scaleSock, [1, 1, 1], 0);
    const matricesGltf = new Float32Array(points.length * 16);

    for (let i = 0; i < points.length; i++) {
      const pt = points[i];
      const q = eulerToQuat(pt.rot[0] + baseRot[0], pt.rot[1] + baseRot[1], pt.rot[2] + baseRot[2], 1);
      const s: [number, number, number] = [
        pt.scale[0] * baseScale[0],
        pt.scale[1] * baseScale[1],
        pt.scale[2] * baseScale[2],
      ];
      const localInstB = composeTRS(pt.pos, q, s);
      const worldInstB = mat4Multiply(sourceObj.matrixWorldBlender, localInstB);
      matricesGltf.set(blenderMatrixToGltf(worldInstB), i * 16);
    }

    batches.push({
      sourceObjectName: sourceObj.name,
      instanceObjectAddress: targetObj.address,
      instanceMeshAddress: targetObj.dataAddress,
      matricesGltf,
      count: points.length,
      nodeGroupName: tree.name,
    });
  }

  // 2. Evaluate Geometry Output Mesh when graph is purely composed of supported geometry ops
  let outputMesh: RawMeshData | null = null;
  if (tree.outputNode) {
    const outGeoSock = findSocket(tree.outputNode, ['Geometry'], 0);
    const candidate = evalGeometrySocket(outGeoSock, 0);
    if (candidate && candidate.totPoly > 0 && meshSupportedOps > 0 && meshUnsupportedOps === 0) {
      outputMesh = candidate;
    }
  }

  return {
    mesh: outputMesh,
    batches,
    program: null,
    evaluated: outputMesh !== null || batches.length > 0,
  };
}
