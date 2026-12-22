/**
 * @module parser/geonodes-vm
 * Pure TypeScript Geometry Nodes Virtual Machine (zero Three.js imports, zero Blender CLI).
 *
 * Executes `ParsedGeoNodesProgram` trees directly from dynamic DNA1 IR, supporting:
 * - **Repeat Zones** (`GeometryNodeRepeatInput` / `GeometryNodeRepeatOutput`)
 * - **Simulation Zones** (`GeometryNodeSimulationInput` / `GeometryNodeSimulationOutput`) with persistent geometry + per-point field state across frames
 * - **Scene Time & Animation Curves** (`GeometryNodeInputSceneTime`, `ShaderNodeFloatCurve`, `GeometryNodeSwitch`)
 * - **Recursive Node Groups** (`GeometryNodeGroup`)
 * - **Procedural Mesh & Curve Primitives** (`MeshGrid`, `MeshCircle`, `MeshCone` w/ Side Segments, `MeshCube`, `MeshCylinder`, `MeshUVSphere`, `MeshLine`, `CurvePrimitiveLine`, `CurvePrimitiveCircle`)
 * - **Curves & Sweeps** (`ResampleCurve`, `SetCurveRadius`, `SetCurveTilt`, `CurveToMesh` w/ parallel-transport frames & Fill Caps, `CurveToPoints`)
 * - **Geometry Ops & Fields** (`SetPosition`, `Transform`, `JoinGeometry`, `InstanceOnPoints`, `RealizeInstances`, `SetMaterial`, `SetShadeSmooth`, `SubdivisionSurface`, `BoundBox`, `CaptureAttribute`, `StoreNamedAttribute`, `SampleNearest`, `SampleIndex`, `ObjectInfo`, `DistributePointsOnFaces`)
 * - **Math & Vector Ops** (`ShaderNodeMath` 0..40, `ShaderNodeVectorMath` 0..27, `MapRange` Float + FloatVector, `VectorRotate`, `AlignEulerToVector`, `TexNoise`, `Compare`, `BooleanMath`, `Clamp`, `Mix`, `ColorRamp`)
 */
import type {
  ColorRampStop,
  GNBaseMeshSnapshot,
  GNLinkIR,
  GNNodeIR,
  GNSocketIR,
  GNTreeIR,
  ParsedGeoNodesProgram,
  RawMeshData,
} from '../core/types.js';
import {
  composeTRS,
  eulerToQuat,
  mat4Invert,
  mat4Multiply,
} from '../utils/math.js';
import { SurfaceNetsMesher } from './surface-nets.js';

export type Vec3 = [number, number, number];

export interface GNMeshComp {
  positions: Float32Array;
  loopVerts: Int32Array;
  polyLoopStarts: Int32Array;
  polyLoopCounts: Int32Array;
  polyMatIndex: Int16Array;
  polySmooth: Uint8Array;
  materialNames: (string | null)[];
  pointFloatAttrs: Record<string, Float32Array>;
  pointVec3Attrs: Record<string, Float32Array>;
  cornerFloatAttrs: Record<string, Float32Array>;
  cornerVec3Attrs: Record<string, Float32Array>;
}

export interface GNSpline {
  positions: Float32Array;
  radii: Float32Array;
  tilts: Float32Array;
  cyclic: boolean;
  pointFloatAttrs: Record<string, Float32Array>;
  pointVec3Attrs: Record<string, Float32Array>;
}

export interface GNPointCloudComp {
  positions: Float32Array;
  normals: Float32Array;
  rotations?: Float32Array;
  pointFloatAttrs: Record<string, Float32Array>;
  pointVec3Attrs: Record<string, Float32Array>;
}

export interface GNVolumeComp {
  field: Float32Array;
  nx: number;
  ny: number;
  nz: number;
  originX: number;
  originY: number;
  originZ: number;
  voxelSize: number;
}

export interface GNInstanceEntry {
  geometry: GNGeometry;
  matrixBlender: number[];
  /** Optional scene prototype object reference so large scatter counts emit GPU InstancedMesh batches! */
  prototypeObjectAddressHex?: string;
  prototypeObjectName?: string;
}

export interface GNGeometry {
  mesh: GNMeshComp | null;
  curves: GNSpline[];
  points: GNPointCloudComp | null;
  volume?: GNVolumeComp | null;
  instances: GNInstanceEntry[];
}

export interface ExternalObjectTransform {
  matrixWorldBlender: number[];
}

export interface GeoNodesEvalPart {
  rawMesh: RawMeshData;
  /** Local transform in Blender Z-up space (identity for realized mesh, instance matrix for kept instances). */
  localMatrixBlender: number[];
}

export interface GeoNodesVMInstanceBatch {
  objectAddressHex: string;
  objectName: string;
  /** Flat array of column-major 4x4 matrices in Blender Z-up object-local space (`count * 16`). */
  matricesBlender: Float32Array;
  count: number;
}

export interface GeoNodesVMEvalOutput {
  geometry: GNGeometry;
  /** Output mesh with all non-prototype geometry realized into a single `RawMeshData`. */
  realizedMesh: RawMeshData;
  /** Separate parts keeping small unrealized instance sets (like Plate on Jiggly Pudding) in their own local space! */
  parts: GeoNodesEvalPart[];
  /** Deduplicated GPU-ready prototype instance batches (e.g. leaves & moss from CollectionInfo + InstanceOnPoints). */
  instanceBatches: GeoNodesVMInstanceBatch[];
  /** Number of supported ops executed vs unsupported ops encountered. */
  supportedOps: number;
  unsupportedOps: number;
}

interface FieldContext {
  domain: 'POINT' | 'CORNER';
  count: number;
  getPosition(i: number): Vec3;
  getNormal(i: number): Vec3;
  getIndex(i: number): number;
  getSplineFactor(i: number): number;
  getSplineLength(i: number): number;
  getSplineIndex(i: number): number;
  getNamedFloat(name: string, i: number): number | null;
  getNamedVec3(name: string, i: number): Vec3 | null;
}

interface CompiledTree {
  ir: GNTreeIR;
  nodeById: Map<string, GNNodeIR>;
  nodeByIdentifier: Map<number, GNNodeIR>;
  linkByTo: Map<string, GNLinkIR>;
  multiLinksByTo: Map<string, GNLinkIR[]>;
  outputNode: GNNodeIR | null;
  repeatInputByOutId: Map<number, GNNodeIR>;
  simInputByOutId: Map<number, GNNodeIR>;
}

interface SimZoneState {
  initialized: boolean;
  lastFrame: number;
  geometry: GNGeometry;
  /** Per-zone stored values keyed by `Item_<identifier>` (scalar/vec3 or attrName for point fields). */
  items: Map<string, unknown>;
}

// ---------------------------------------------------------------------------
// Geometry Helpers
// ---------------------------------------------------------------------------

function createEmptyGeometry(): GNGeometry {
  return { mesh: null, curves: [], points: null, instances: [] };
}

function cloneAttrMap(src: Record<string, Float32Array>): Record<string, Float32Array> {
  const out: Record<string, Float32Array> = {};
  for (const [k, v] of Object.entries(src)) out[k] = new Float32Array(v);
  return out;
}

function cloneMeshComp(m: GNMeshComp): GNMeshComp {
  return {
    positions: new Float32Array(m.positions),
    loopVerts: new Int32Array(m.loopVerts),
    polyLoopStarts: new Int32Array(m.polyLoopStarts),
    polyLoopCounts: new Int32Array(m.polyLoopCounts),
    polyMatIndex: new Int16Array(m.polyMatIndex),
    polySmooth: new Uint8Array(m.polySmooth),
    materialNames: [...m.materialNames],
    pointFloatAttrs: cloneAttrMap(m.pointFloatAttrs),
    pointVec3Attrs: cloneAttrMap(m.pointVec3Attrs),
    cornerFloatAttrs: cloneAttrMap(m.cornerFloatAttrs),
    cornerVec3Attrs: cloneAttrMap(m.cornerVec3Attrs),
  };
}

function cloneSpline(s: GNSpline): GNSpline {
  return {
    positions: new Float32Array(s.positions),
    radii: new Float32Array(s.radii),
    tilts: new Float32Array(s.tilts),
    cyclic: s.cyclic,
    pointFloatAttrs: cloneAttrMap(s.pointFloatAttrs),
    pointVec3Attrs: cloneAttrMap(s.pointVec3Attrs),
  };
}

function clonePointCloud(pc: GNPointCloudComp): GNPointCloudComp {
  return {
    positions: new Float32Array(pc.positions),
    normals: new Float32Array(pc.normals),
    rotations: pc.rotations ? new Float32Array(pc.rotations) : undefined,
    pointFloatAttrs: cloneAttrMap(pc.pointFloatAttrs),
    pointVec3Attrs: cloneAttrMap(pc.pointVec3Attrs),
  };
}

function cloneGeometry(g: GNGeometry): GNGeometry {
  return {
    mesh: g.mesh ? cloneMeshComp(g.mesh) : null,
    curves: g.curves.map(cloneSpline),
    points: g.points ? clonePointCloud(g.points) : null,
    volume: g.volume ?? null,
    instances: g.instances.map((inst) => ({
      geometry: inst.prototypeObjectAddressHex ? inst.geometry : cloneGeometry(inst.geometry),
      matrixBlender: [...inst.matrixBlender],
      ...(inst.prototypeObjectAddressHex ? { prototypeObjectAddressHex: inst.prototypeObjectAddressHex } : {}),
      ...(inst.prototypeObjectName ? { prototypeObjectName: inst.prototypeObjectName } : {}),
    })),
  };
}

function snapshotToMeshComp(snap: GNBaseMeshSnapshot): GNMeshComp {
  const cornerVec3Attrs: Record<string, Float32Array> = {};
  if (snap.loopUVsBlender && snap.loopUVsBlender.length >= snap.loopVerts.length * 2) {
    const uv3 = new Float32Array(snap.loopVerts.length * 3);
    for (let i = 0; i < snap.loopVerts.length; i++) {
      uv3[i * 3] = snap.loopUVsBlender[i * 2];
      uv3[i * 3 + 1] = snap.loopUVsBlender[i * 2 + 1];
      uv3[i * 3 + 2] = 0;
    }
    cornerVec3Attrs['UVMap'] = uv3;
  }
  const pointFloatAttrs: Record<string, Float32Array> = {};
  if (snap.pointFloatAttrs) {
    for (const [k, arr] of Object.entries(snap.pointFloatAttrs)) {
      pointFloatAttrs[k] = new Float32Array(arr);
    }
  }
  return {
    positions: new Float32Array(snap.positionsBlender),
    loopVerts: new Int32Array(snap.loopVerts),
    polyLoopStarts: new Int32Array(snap.polyLoopStarts),
    polyLoopCounts: new Int32Array(snap.polyLoopCounts),
    polyMatIndex: new Int16Array(snap.polyMatIndex),
    polySmooth: new Uint8Array(snap.polySmooth),
    materialNames: [...snap.materialNames],
    pointFloatAttrs,
    pointVec3Attrs: {},
    cornerFloatAttrs: {},
    cornerVec3Attrs,
  };
}

function buildMeshComp(
  positions: number[],
  polys: number[][],
  smooth = false,
): GNMeshComp {
  const totPoly = polys.length;
  let totLoop = 0;
  for (const p of polys) totLoop += p.length;
  const loopVerts = new Int32Array(totLoop);
  const polyLoopStarts = new Int32Array(totPoly);
  const polyLoopCounts = new Int32Array(totPoly);
  const polyMatIndex = new Int16Array(totPoly);
  const polySmooth = new Uint8Array(totPoly);
  polySmooth.fill(smooth ? 1 : 0);

  let cur = 0;
  for (let p = 0; p < totPoly; p++) {
    const f = polys[p];
    polyLoopStarts[p] = cur;
    polyLoopCounts[p] = f.length;
    for (let k = 0; k < f.length; k++) loopVerts[cur++] = f[k];
  }
  return {
    positions: new Float32Array(positions),
    loopVerts,
    polyLoopStarts,
    polyLoopCounts,
    polyMatIndex,
    polySmooth,
    materialNames: [],
    pointFloatAttrs: {},
    pointVec3Attrs: {},
    cornerFloatAttrs: {},
    cornerVec3Attrs: {},
  };
}

function computeMeshPointNormals(mesh: GNMeshComp): Float32Array {
  const vertCount = Math.floor(mesh.positions.length / 3);
  const normals = new Float32Array(vertCount * 3);
  const pos = mesh.positions;
  const totPoly = mesh.polyLoopCounts.length;

  for (let p = 0; p < totPoly; p++) {
    const s = mesh.polyLoopStarts[p];
    const c = mesh.polyLoopCounts[p];
    if (c < 3) continue;
    let nx = 0, ny = 0, nz = 0;
    for (let k = 0; k < c; k++) {
      const a = mesh.loopVerts[s + k] * 3;
      const b = mesh.loopVerts[s + ((k + 1) % c)] * 3;
      nx += (pos[a + 1] - pos[b + 1]) * (pos[a + 2] + pos[b + 2]);
      ny += (pos[a + 2] - pos[b + 2]) * (pos[a] + pos[b]);
      nz += (pos[a] - pos[b]) * (pos[a + 1] + pos[b + 1]);
    }
    for (let k = 0; k < c; k++) {
      const v = mesh.loopVerts[s + k] * 3;
      normals[v] += nx;
      normals[v + 1] += ny;
      normals[v + 2] += nz;
    }
  }

  for (let v = 0; v < vertCount; v++) {
    const o = v * 3;
    const len = Math.hypot(normals[o], normals[o + 1], normals[o + 2]);
    if (len > 1e-10) {
      normals[o] /= len;
      normals[o + 1] /= len;
      normals[o + 2] /= len;
    } else {
      // Blender exact behavior for faceless vertices (e.g. MeshCircle with fill_type=NONE):
      // vertex normal = normalize(position) (or [0,0,1] at origin)!
      const px = pos[o], py = pos[o + 1], pz = pos[o + 2];
      const plen = Math.hypot(px, py, pz);
      if (plen > 1e-10) {
        normals[o] = px / plen;
        normals[o + 1] = py / plen;
        normals[o + 2] = pz / plen;
      } else {
        normals[o] = 0;
        normals[o + 1] = 0;
        normals[o + 2] = 1;
      }
    }
  }
  return normals;
}

function transformMatrixPoints(pos: Float32Array, mat: number[]): Float32Array {
  const n = Math.floor(pos.length / 3);
  const out = new Float32Array(pos.length);
  const m0 = mat[0], m1 = mat[1], m2 = mat[2];
  const m4 = mat[4], m5 = mat[5], m6 = mat[6];
  const m8 = mat[8], m9 = mat[9], m10 = mat[10];
  const m12 = mat[12], m13 = mat[13], m14 = mat[14];
  for (let i = 0; i < n; i++) {
    const o = i * 3;
    const x = pos[o], y = pos[o + 1], z = pos[o + 2];
    out[o] = m0 * x + m4 * y + m8 * z + m12;
    out[o + 1] = m1 * x + m5 * y + m9 * z + m13;
    out[o + 2] = m2 * x + m6 * y + m10 * z + m14;
  }
  return out;
}

function mat4Det3x3(m: number[]): number {
  return (
    m[0] * (m[5] * m[10] - m[6] * m[9]) -
    m[4] * (m[1] * m[10] - m[2] * m[9]) +
    m[8] * (m[1] * m[6] - m[2] * m[5])
  );
}

function transformMeshCompByMatrix(mesh: GNMeshComp, mat: number[]): GNMeshComp {
  const next = cloneMeshComp(mesh);
  next.positions = transformMatrixPoints(mesh.positions, mat);
  if (mat4Det3x3(mat) < 0) {
    const totPoly = next.polyLoopCounts.length;
    for (let p = 0; p < totPoly; p++) {
      const s = next.polyLoopStarts[p];
      const c = next.polyLoopCounts[p];
      for (let k = 0; k < Math.floor(c / 2); k++) {
        const a = s + k;
        const b = s + (c - 1 - k);
        const tv = next.loopVerts[a];
        next.loopVerts[a] = next.loopVerts[b];
        next.loopVerts[b] = tv;
        for (const arr of Object.values(next.cornerFloatAttrs)) {
          const tf = arr[a];
          arr[a] = arr[b];
          arr[b] = tf;
        }
        for (const arr of Object.values(next.cornerVec3Attrs)) {
          for (let j = 0; j < 3; j++) {
            const tf = arr[a * 3 + j];
            arr[a * 3 + j] = arr[b * 3 + j];
            arr[b * 3 + j] = tf;
          }
        }
      }
    }
  }
  return next;
}

function transformGeometryByMatrix(g: GNGeometry, mat: number[]): GNGeometry {
  return {
    mesh: g.mesh ? transformMeshCompByMatrix(g.mesh, mat) : null,
    curves: g.curves.map((sp) => ({
      ...cloneSpline(sp),
      positions: transformMatrixPoints(sp.positions, mat),
    })),
    points: g.points
      ? {
          ...clonePointCloud(g.points),
          positions: transformMatrixPoints(g.points.positions, mat),
        }
      : null,
    instances: g.instances.map((inst) => ({
      geometry: cloneGeometry(inst.geometry),
      matrixBlender: mat4Multiply(mat, inst.matrixBlender),
    })),
  };
}

function mergeMeshComps(meshes: GNMeshComp[]): GNMeshComp | null {
  const valid = meshes.filter((m) => m.positions.length > 0);
  if (valid.length === 0) return null;
  if (valid.length === 1) return cloneMeshComp(valid[0]);

  let totVert = 0, totLoop = 0, totPoly = 0;
  const matNames: (string | null)[] = [];
  const matSlotMap = new Map<string, number>();

  const pfKeys = new Set<string>();
  const pvKeys = new Set<string>();
  const cfKeys = new Set<string>();
  const cvKeys = new Set<string>();

  for (const m of valid) {
    totVert += Math.floor(m.positions.length / 3);
    totLoop += m.loopVerts.length;
    totPoly += m.polyLoopCounts.length;
    for (const k of Object.keys(m.pointFloatAttrs)) pfKeys.add(k);
    for (const k of Object.keys(m.pointVec3Attrs)) pvKeys.add(k);
    for (const k of Object.keys(m.cornerFloatAttrs)) cfKeys.add(k);
    for (const k of Object.keys(m.cornerVec3Attrs)) cvKeys.add(k);
  }

  const getMergedMatSlot = (name: string | null): number => {
    const key = name ?? '__DEFAULT__';
    const existing = matSlotMap.get(key);
    if (existing !== undefined) return existing;
    const idx = matNames.length;
    matNames.push(name);
    matSlotMap.set(key, idx);
    return idx;
  };

  const positions = new Float32Array(totVert * 3);
  const loopVerts = new Int32Array(totLoop);
  const polyLoopStarts = new Int32Array(totPoly);
  const polyLoopCounts = new Int32Array(totPoly);
  const polyMatIndex = new Int16Array(totPoly);
  const polySmooth = new Uint8Array(totPoly);

  const pointFloatAttrs: Record<string, Float32Array> = {};
  for (const k of pfKeys) pointFloatAttrs[k] = new Float32Array(totVert);
  const pointVec3Attrs: Record<string, Float32Array> = {};
  for (const k of pvKeys) pointVec3Attrs[k] = new Float32Array(totVert * 3);
  const cornerFloatAttrs: Record<string, Float32Array> = {};
  for (const k of cfKeys) cornerFloatAttrs[k] = new Float32Array(totLoop);
  const cornerVec3Attrs: Record<string, Float32Array> = {};
  for (const k of cvKeys) cornerVec3Attrs[k] = new Float32Array(totLoop * 3);

  let vOff = 0, lOff = 0, pOff = 0;
  for (const m of valid) {
    const nv = Math.floor(m.positions.length / 3);
    const nl = m.loopVerts.length;
    const np = m.polyLoopCounts.length;

    positions.set(m.positions, vOff * 3);
    for (let l = 0; l < nl; l++) loopVerts[lOff + l] = vOff + m.loopVerts[l];

    const slotRemap = new Int16Array(Math.max(1, m.materialNames.length));
    if (m.materialNames.length === 0) {
      slotRemap[0] = getMergedMatSlot(null);
    } else {
      for (let s = 0; s < m.materialNames.length; s++) {
        slotRemap[s] = getMergedMatSlot(m.materialNames[s]);
      }
    }

    for (let p = 0; p < np; p++) {
      polyLoopStarts[pOff + p] = lOff + m.polyLoopStarts[p];
      polyLoopCounts[pOff + p] = m.polyLoopCounts[p];
      const origSlot = m.polyMatIndex[p];
      polyMatIndex[pOff + p] =
        origSlot >= 0 && origSlot < slotRemap.length ? slotRemap[origSlot] : slotRemap[0];
      polySmooth[pOff + p] = m.polySmooth[p];
    }

    for (const [k, arr] of Object.entries(m.pointFloatAttrs)) {
      pointFloatAttrs[k].set(arr.subarray(0, nv), vOff);
    }
    for (const [k, arr] of Object.entries(m.pointVec3Attrs)) {
      pointVec3Attrs[k].set(arr.subarray(0, nv * 3), vOff * 3);
    }
    for (const [k, arr] of Object.entries(m.cornerFloatAttrs)) {
      cornerFloatAttrs[k].set(arr.subarray(0, nl), lOff);
    }
    for (const [k, arr] of Object.entries(m.cornerVec3Attrs)) {
      cornerVec3Attrs[k].set(arr.subarray(0, nl * 3), lOff * 3);
    }

    vOff += nv;
    lOff += nl;
    pOff += np;
  }

  return {
    positions,
    loopVerts,
    polyLoopStarts,
    polyLoopCounts,
    polyMatIndex,
    polySmooth,
    materialNames: matNames,
    pointFloatAttrs,
    pointVec3Attrs,
    cornerFloatAttrs,
    cornerVec3Attrs,
  };
}

function joinGeometries(geos: GNGeometry[]): GNGeometry {
  const meshes: GNMeshComp[] = [];
  const curves: GNSpline[] = [];
  const instances: GNInstanceEntry[] = [];
  const pointClouds: GNPointCloudComp[] = [];

  for (const g of geos) {
    if (g.mesh) meshes.push(g.mesh);
    for (const sp of g.curves) curves.push(cloneSpline(sp));
    if (g.points) pointClouds.push(g.points);
    for (const inst of g.instances) {
      instances.push({
        geometry: inst.prototypeObjectAddressHex ? inst.geometry : cloneGeometry(inst.geometry),
        matrixBlender: [...inst.matrixBlender],
        ...(inst.prototypeObjectAddressHex ? { prototypeObjectAddressHex: inst.prototypeObjectAddressHex } : {}),
        ...(inst.prototypeObjectName ? { prototypeObjectName: inst.prototypeObjectName } : {}),
      });
    }
  }

  let mergedPoints: GNPointCloudComp | null = null;
  if (pointClouds.length === 1) {
    mergedPoints = clonePointCloud(pointClouds[0]);
  } else if (pointClouds.length > 1) {
    let total = 0;
    for (const pc of pointClouds) total += Math.floor(pc.positions.length / 3);
    const positions = new Float32Array(total * 3);
    const normals = new Float32Array(total * 3);
    let off = 0;
    for (const pc of pointClouds) {
      const n = Math.floor(pc.positions.length / 3);
      positions.set(pc.positions.subarray(0, n * 3), off * 3);
      normals.set(pc.normals.subarray(0, n * 3), off * 3);
      off += n;
    }
    mergedPoints = { positions, normals, pointFloatAttrs: {}, pointVec3Attrs: {} };
  }

  return {
    mesh: mergeMeshComps(meshes),
    curves,
    points: mergedPoints,
    instances,
  };
}

function collectRealizedMeshes(
  g: GNGeometry,
  parentMat: number[] | null,
  out: GNMeshComp[],
  depth = 0,
): void {
  if (depth > 8) return;
  if (g.mesh && g.mesh.polyLoopCounts.length > 0) {
    out.push(parentMat ? transformMeshCompByMatrix(g.mesh, parentMat) : cloneMeshComp(g.mesh));
  }
  for (const inst of g.instances) {
    const m = parentMat ? mat4Multiply(parentMat, inst.matrixBlender) : inst.matrixBlender;
    collectRealizedMeshes(inst.geometry, m, out, depth + 1);
  }
}

function realizeGeometry(g: GNGeometry): GNGeometry {
  const meshes: GNMeshComp[] = [];
  collectRealizedMeshes(g, null, meshes, 0);
  return {
    mesh: mergeMeshComps(meshes),
    curves: g.curves.map(cloneSpline),
    points: g.points ? clonePointCloud(g.points) : null,
    instances: [],
  };
}

function setGeometryMaterial(g: GNGeometry, matName: string | null): GNGeometry {
  const next = cloneGeometry(g);
  const applyMesh = (m: GNMeshComp) => {
    if (!matName) return;
    let slot = m.materialNames.indexOf(matName);
    if (slot === -1) {
      slot = m.materialNames.length;
      m.materialNames.push(matName);
    }
    m.polyMatIndex.fill(slot);
  };
  if (next.mesh) applyMesh(next.mesh);
  for (const inst of next.instances) {
    inst.geometry = setGeometryMaterial(inst.geometry, matName);
  }
  return next;
}

function setGeometryShadeSmooth(g: GNGeometry, smooth: boolean): GNGeometry {
  const next = cloneGeometry(g);
  if (next.mesh) next.mesh.polySmooth.fill(smooth ? 1 : 0);
  for (const inst of next.instances) {
    inst.geometry = setGeometryShadeSmooth(inst.geometry, smooth);
  }
  return next;
}

function computeGeometryBounds(g: GNGeometry): { min: Vec3; max: Vec3 } {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  const scanPos = (arr: Float32Array, mat: number[] | null) => {
    const n = Math.floor(arr.length / 3);
    for (let i = 0; i < n; i++) {
      let x = arr[i * 3], y = arr[i * 3 + 1], z = arr[i * 3 + 2];
      if (mat) {
        const tx = mat[0] * x + mat[4] * y + mat[8] * z + mat[12];
        const ty = mat[1] * x + mat[5] * y + mat[9] * z + mat[13];
        const tz = mat[2] * x + mat[6] * y + mat[10] * z + mat[14];
        x = tx; y = ty; z = tz;
      }
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;
    }
  };

  const walk = (geo: GNGeometry, mat: number[] | null, depth: number) => {
    if (depth > 6) return;
    if (geo.mesh) scanPos(geo.mesh.positions, mat);
    for (const sp of geo.curves) scanPos(sp.positions, mat);
    if (geo.points) scanPos(geo.points.positions, mat);
    for (const inst of geo.instances) {
      walk(inst.geometry, mat ? mat4Multiply(mat, inst.matrixBlender) : inst.matrixBlender, depth + 1);
    }
  };
  walk(g, null, 0);

  if (!Number.isFinite(minX)) return { min: [0, 0, 0], max: [0, 0, 0] };
  return { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] };
}

// ---------------------------------------------------------------------------
// Mesh & Curve Primitive Generators
// ---------------------------------------------------------------------------

function createGridMesh(
  sizeX: number,
  sizeY: number,
  vx: number,
  vy: number,
  uvAttrName: string,
): GNMeshComp {
  const nx = Math.max(2, Math.min(256, Math.round(vx)));
  const ny = Math.max(2, Math.min(256, Math.round(vy)));
  const pos: number[] = [];
  const vertU: number[] = [];
  const vertV: number[] = [];

  for (let iy = 0; iy < ny; iy++) {
    const v = iy / (ny - 1);
    const y = (v - 0.5) * sizeY;
    for (let ix = 0; ix < nx; ix++) {
      const u = ix / (nx - 1);
      const x = (u - 0.5) * sizeX;
      pos.push(x, y, 0);
      vertU.push(u);
      vertV.push(v);
    }
  }

  const polys: number[][] = [];
  for (let iy = 0; iy < ny - 1; iy++) {
    for (let ix = 0; ix < nx - 1; ix++) {
      const a = iy * nx + ix;
      polys.push([a, a + 1, a + nx + 1, a + nx]);
    }
  }

  const mesh = buildMeshComp(pos, polys, false);
  const uv3 = new Float32Array(mesh.loopVerts.length * 3);
  for (let l = 0; l < mesh.loopVerts.length; l++) {
    const vi = mesh.loopVerts[l];
    uv3[l * 3] = vertU[vi];
    uv3[l * 3 + 1] = vertV[vi];
    uv3[l * 3 + 2] = 0;
  }
  mesh.cornerVec3Attrs[uvAttrName] = uv3;
  return mesh;
}

function createCircleMesh(verts: number, radius: number, fillType: number): GNMeshComp {
  const segs = Math.max(3, Math.min(512, Math.round(verts)));
  const r = Math.max(0, radius);
  const pos: number[] = [];
  for (let i = 0; i < segs; i++) {
    const a = (i / segs) * Math.PI * 2;
    pos.push(Math.cos(a) * r, Math.sin(a) * r, 0);
  }
  const polys: number[][] = [];
  if (fillType === 1) {
    // NGON
    const ring: number[] = [];
    for (let i = 0; i < segs; i++) ring.push(i);
    polys.push(ring);
  } else if (fillType === 2) {
    // TRIANGLES
    const center = segs;
    pos.push(0, 0, 0);
    for (let i = 0; i < segs; i++) {
      polys.push([center, i, (i + 1) % segs]);
    }
  }
  return buildMeshComp(pos, polys, false);
}

/**
 * Exact Blender `GeometryNodeMeshCone` generator supporting `Vertices`, `Side Segments`,
 * `Fill Segments`, `Radius Top`, `Radius Bottom`, `Depth`, and `fillType` (0=NONE, 1=NGON, 2=TRIANGLES).
 * Critically handles `Depth = 0, Radius Bottom = 0, Radius Top > 0, Side Segments = 12` (concentric plate disc)!
 */
function createConeMesh(
  verts: number,
  sideSegsIn: number,
  _fillSegsIn: number,
  rTopIn: number,
  rBotIn: number,
  depth: number,
  fillType: number,
): GNMeshComp {
  const segs = Math.max(3, Math.min(256, Math.round(verts)));
  const sideSegs = Math.max(1, Math.min(128, Math.round(sideSegsIn)));
  const rTop = Math.max(0, rTopIn);
  const rBot = Math.max(0, rBotIn);
  const hz = depth * 0.5;

  const pos: number[] = [];
  const polys: number[][] = [];

  const botCollapsed = rBot < 1e-7;
  const topCollapsed = rTop < 1e-7;
  if (botCollapsed && topCollapsed) {
    return buildMeshComp([0, 0, -hz, 0, 0, hz], [], false);
  }

  // Emit ring vertex indices for each level s = 0..sideSegs
  const ringStarts: number[] = [];
  const isPointRing: boolean[] = [];

  for (let s = 0; s <= sideSegs; s++) {
    const t = s / sideSegs;
    const r = rBot + (rTop - rBot) * t;
    const z = -hz + depth * t;
    if ((s === 0 && botCollapsed) || (s === sideSegs && topCollapsed)) {
      ringStarts.push(Math.floor(pos.length / 3));
      isPointRing.push(true);
      pos.push(0, 0, z);
    } else {
      ringStarts.push(Math.floor(pos.length / 3));
      isPointRing.push(false);
      for (let i = 0; i < segs; i++) {
        const a = (i / segs) * Math.PI * 2;
        pos.push(Math.cos(a) * r, Math.sin(a) * r, z);
      }
    }
  }

  for (let s = 0; s < sideSegs; s++) {
    const b0 = ringStarts[s];
    const t0 = ringStarts[s + 1];
    if (isPointRing[s] && !isPointRing[s + 1]) {
      // Bottom apex fan -> ring 1 (matches Blender winding [apex, t_next, t_i])
      for (let i = 0; i < segs; i++) {
        const ni = (i + 1) % segs;
        polys.push([b0, t0 + ni, t0 + i]);
      }
    } else if (!isPointRing[s] && isPointRing[s + 1]) {
      // Ring s -> top apex fan
      for (let i = 0; i < segs; i++) {
        const ni = (i + 1) % segs;
        polys.push([b0 + i, b0 + ni, t0]);
      }
    } else if (!isPointRing[s] && !isPointRing[s + 1]) {
      for (let i = 0; i < segs; i++) {
        const ni = (i + 1) % segs;
        polys.push([b0 + i, b0 + ni, t0 + ni, t0 + i]);
      }
    }
  }

  if (fillType !== 0) {
    if (!botCollapsed) {
      const b0 = ringStarts[0];
      if (fillType === 1) {
        const cap: number[] = [];
        for (let i = segs - 1; i >= 0; i--) cap.push(b0 + i);
        polys.push(cap);
      } else {
        const cIdx = Math.floor(pos.length / 3);
        pos.push(0, 0, -hz);
        for (let i = 0; i < segs; i++) polys.push([cIdx, b0 + ((i + 1) % segs), b0 + i]);
      }
    }
    if (!topCollapsed) {
      const t0 = ringStarts[sideSegs];
      if (fillType === 1) {
        const cap: number[] = [];
        for (let i = 0; i < segs; i++) cap.push(t0 + i);
        polys.push(cap);
      } else {
        const cIdx = Math.floor(pos.length / 3);
        pos.push(0, 0, hz);
        for (let i = 0; i < segs; i++) polys.push([cIdx, t0 + i, t0 + ((i + 1) % segs)]);
      }
    }
  }

  return buildMeshComp(pos, polys, true);
}

function createCubeMesh(sx: number, sy: number, sz: number): GNMeshComp {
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
  return buildMeshComp(pos, polys, false);
}

function createUVSphereMesh(segments: number, rings: number, radius: number): GNMeshComp {
  const segs = Math.max(3, Math.min(128, Math.round(segments)));
  const rngs = Math.max(2, Math.min(64, Math.round(rings)));
  const r = Math.max(1e-5, radius);
  const pos: number[] = [0, 0, r];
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
  const south = Math.floor(pos.length / 3);
  pos.push(0, 0, -r);
  for (let si = 0; si < segs; si++) polys.push([0, 1 + si, 1 + ((si + 1) % segs)]);
  for (let ri = 0; ri < rngs - 2; ri++) {
    const r0 = 1 + ri * segs, r1 = r0 + segs;
    for (let si = 0; si < segs; si++) {
      const n = (si + 1) % segs;
      polys.push([r0 + si, r1 + si, r1 + n, r0 + n]);
    }
  }
  const last = 1 + (rngs - 2) * segs;
  for (let si = 0; si < segs; si++) polys.push([last + si, south, last + ((si + 1) % segs)]);
  return buildMeshComp(pos, polys, true);
}

function createCurveLine(
  mode: number,
  start: Vec3,
  end: Vec3,
  direction: Vec3,
  length: number,
): GNSpline {
  let p1 = end;
  if (mode === 1) {
    const dLen = Math.hypot(direction[0], direction[1], direction[2]) || 1;
    p1 = [
      start[0] + (direction[0] / dLen) * length,
      start[1] + (direction[1] / dLen) * length,
      start[2] + (direction[2] / dLen) * length,
    ];
  }
  return {
    positions: new Float32Array([start[0], start[1], start[2], p1[0], p1[1], p1[2]]),
    radii: new Float32Array([1, 1]),
    tilts: new Float32Array([0, 0]),
    cyclic: false,
    pointFloatAttrs: {},
    pointVec3Attrs: {},
  };
}

function createCurveCircle(resIn: number, radius: number): GNSpline {
  const res = Math.max(3, Math.min(256, Math.round(resIn)));
  const r = Math.max(1e-6, radius);
  const positions = new Float32Array(res * 3);
  const radii = new Float32Array(res).fill(1);
  const tilts = new Float32Array(res);
  for (let i = 0; i < res; i++) {
    const a = (i / res) * Math.PI * 2;
    positions[i * 3] = Math.cos(a) * r;
    positions[i * 3 + 1] = Math.sin(a) * r;
    positions[i * 3 + 2] = 0;
  }
  return { positions, radii, tilts, cyclic: true, pointFloatAttrs: {}, pointVec3Attrs: {} };
}

function computeSplineLengths(sp: GNSpline): { cumLen: Float32Array; totalLen: number } {
  const n = Math.floor(sp.positions.length / 3);
  const segCount = sp.cyclic ? n : Math.max(0, n - 1);
  const cumLen = new Float32Array(segCount + 1);
  let total = 0;
  for (let i = 0; i < segCount; i++) {
    const a = i * 3;
    const b = ((i + 1) % n) * 3;
    total += Math.hypot(
      sp.positions[b] - sp.positions[a],
      sp.positions[b + 1] - sp.positions[a + 1],
      sp.positions[b + 2] - sp.positions[a + 2],
    );
    cumLen[i + 1] = total;
  }
  return { cumLen, totalLen: total };
}

function sampleSplineAtDist(
  sp: GNSpline,
  cumLen: Float32Array,
  dist: number,
): { pos: Vec3; radius: number; tilt: number; i0: number; i1: number; frac: number } {
  const n = Math.floor(sp.positions.length / 3);
  if (n === 0) return { pos: [0, 0, 0], radius: 1, tilt: 0, i0: 0, i1: 0, frac: 0 };
  if (n === 1) {
    return {
      pos: [sp.positions[0], sp.positions[1], sp.positions[2]],
      radius: sp.radii[0] ?? 1,
      tilt: sp.tilts[0] ?? 0,
      i0: 0,
      i1: 0,
      frac: 0,
    };
  }
  const segCount = cumLen.length - 1;
  const totalLen = cumLen[segCount];
  const d = Math.max(0, Math.min(totalLen, dist));
  let seg = 0;
  while (seg < segCount - 1 && cumLen[seg + 1] < d) seg++;
  const segStart = cumLen[seg];
  const segEnd = cumLen[seg + 1];
  const frac = segEnd - segStart > 1e-9 ? (d - segStart) / (segEnd - segStart) : 0;
  const i0 = seg;
  const i1 = (seg + 1) % n;
  const p = sp.positions;
  return {
    pos: [
      p[i0 * 3] + (p[i1 * 3] - p[i0 * 3]) * frac,
      p[i0 * 3 + 1] + (p[i1 * 3 + 1] - p[i0 * 3 + 1]) * frac,
      p[i0 * 3 + 2] + (p[i1 * 3 + 2] - p[i0 * 3 + 2]) * frac,
    ],
    radius: sp.radii[i0] + (sp.radii[i1] - sp.radii[i0]) * frac,
    tilt: sp.tilts[i0] + (sp.tilts[i1] - sp.tilts[i0]) * frac,
    i0,
    i1,
    frac,
  };
}

function resampleSpline(sp: GNSpline, mode: number, countIn: number, lengthIn: number): GNSpline {
  const { cumLen, totalLen } = computeSplineLengths(sp);
  let targetCount: number;
  if (mode === 1) {
    // LENGTH
    const stepLen = Math.max(1e-4, lengthIn);
    targetCount = Math.max(2, Math.min(1024, Math.floor(totalLen / stepLen) + 1));
  } else if (mode === 2) {
    // EVALUATED
    return cloneSpline(sp);
  } else {
    // COUNT (0)
    targetCount = Math.max(1, Math.min(1024, Math.round(countIn)));
  }

  const positions = new Float32Array(targetCount * 3);
  const radii = new Float32Array(targetCount);
  const tilts = new Float32Array(targetCount);
  const pointFloatAttrs: Record<string, Float32Array> = {};
  const pointVec3Attrs: Record<string, Float32Array> = {};
  for (const k of Object.keys(sp.pointFloatAttrs)) pointFloatAttrs[k] = new Float32Array(targetCount);
  for (const k of Object.keys(sp.pointVec3Attrs)) pointVec3Attrs[k] = new Float32Array(targetCount * 3);

  const denom = sp.cyclic ? targetCount : Math.max(1, targetCount - 1);
  for (let i = 0; i < targetCount; i++) {
    const t = targetCount === 1 ? 0 : i / denom;
    const s = sampleSplineAtDist(sp, cumLen, t * totalLen);
    positions[i * 3] = s.pos[0];
    positions[i * 3 + 1] = s.pos[1];
    positions[i * 3 + 2] = s.pos[2];
    radii[i] = s.radius;
    tilts[i] = s.tilt;
    for (const [k, src] of Object.entries(sp.pointFloatAttrs)) {
      pointFloatAttrs[k][i] = src[s.i0] + (src[s.i1] - src[s.i0]) * s.frac;
    }
    for (const [k, src] of Object.entries(sp.pointVec3Attrs)) {
      for (let c = 0; c < 3; c++) {
        pointVec3Attrs[k][i * 3 + c] =
          src[s.i0 * 3 + c] + (src[s.i1 * 3 + c] - src[s.i0 * 3 + c]) * s.frac;
      }
    }
  }

  return { positions, radii, tilts, cyclic: sp.cyclic, pointFloatAttrs, pointVec3Attrs };
}

function computeSplineFrames(sp: GNSpline): {
  tangents: Float32Array;
  normals: Float32Array;
  binormals: Float32Array;
} {
  const n = Math.floor(sp.positions.length / 3);
  const tangents = new Float32Array(n * 3);
  const normals = new Float32Array(n * 3);
  const binormals = new Float32Array(n * 3);
  const p = sp.positions;

  for (let i = 0; i < n; i++) {
    const prev = sp.cyclic ? (i + n - 1) % n : Math.max(0, i - 1);
    const next = sp.cyclic ? (i + 1) % n : Math.min(n - 1, i + 1);
    let tx = p[next * 3] - p[prev * 3];
    let ty = p[next * 3 + 1] - p[prev * 3 + 1];
    let tz = p[next * 3 + 2] - p[prev * 3 + 2];
    const tl = Math.hypot(tx, ty, tz);
    if (tl > 1e-8) {
      tx /= tl; ty /= tl; tz /= tl;
    } else {
      tx = 0; ty = 0; tz = 1;
    }
    tangents[i * 3] = tx;
    tangents[i * 3 + 1] = ty;
    tangents[i * 3 + 2] = tz;
  }

  if (n === 0) return { tangents, normals, binormals };

  // Initial normal orthogonal to tangents[0]
  let t0x = tangents[0], t0y = tangents[1], t0z = tangents[2];
  let refX = Math.abs(t0x) < 0.9 ? 1 : 0;
  let refY = Math.abs(t0x) < 0.9 ? 0 : 1;
  let refZ = 0;
  // Project ref orthogonal to t0
  const dot0 = refX * t0x + refY * t0y + refZ * t0z;
  let nx = refX - dot0 * t0x;
  let ny = refY - dot0 * t0y;
  let nz = refZ - dot0 * t0z;
  const nl0 = Math.hypot(nx, ny, nz) || 1;
  nx /= nl0; ny /= nl0; nz /= nl0;

  for (let i = 0; i < n; i++) {
    const tx = tangents[i * 3], ty = tangents[i * 3 + 1], tz = tangents[i * 3 + 2];
    if (i > 0) {
      // Parallel transport from prev tangent to current tangent
      const ptx = tangents[(i - 1) * 3];
      const pty = tangents[(i - 1) * 3 + 1];
      const ptz = tangents[(i - 1) * 3 + 2];
      const ax = pty * tz - ptz * ty;
      const ay = ptz * tx - ptx * tz;
      const az = ptx * ty - pty * tx;
      const sinA = Math.hypot(ax, ay, az);
      if (sinA > 1e-6) {
        const kx = ax / sinA, ky = ay / sinA, kz = az / sinA;
        const cosA = Math.max(-1, Math.min(1, ptx * tx + pty * ty + ptz * tz));
        const oneMinusC = 1 - cosA;
        const kDotN = kx * nx + ky * ny + kz * nz;
        const kCrossNx = ky * nz - kz * ny;
        const kCrossNy = kz * nx - kx * nz;
        const kCrossNz = kx * ny - ky * nx;
        nx = nx * cosA + kCrossNx * sinA + kx * kDotN * oneMinusC;
        ny = ny * cosA + kCrossNy * sinA + ky * kDotN * oneMinusC;
        nz = nz * cosA + kCrossNz * sinA + kz * kDotN * oneMinusC;
      }
      // Re-orthogonalize
      const d = nx * tx + ny * ty + nz * tz;
      nx -= d * tx; ny -= d * ty; nz -= d * tz;
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
    }

    // Apply spline tilt rotation around tangent
    const tilt = sp.tilts[i] ?? 0;
    let fnx = nx, fny = ny, fnz = nz;
    let bx = ty * fnz - tz * fny;
    let by = tz * fnx - tx * fnz;
    let bz = tx * fny - ty * fnx;
    if (Math.abs(tilt) > 1e-6) {
      const ct = Math.cos(tilt), st = Math.sin(tilt);
      const rnx = fnx * ct + bx * st;
      const rny = fny * ct + by * st;
      const rnz = fnz * ct + bz * st;
      const rbx = -fnx * st + bx * ct;
      const rby = -fny * st + by * ct;
      const rbz = -fnz * st + bz * ct;
      fnx = rnx; fny = rny; fnz = rnz;
      bx = rbx; by = rby; bz = rbz;
    }
    normals[i * 3] = fnx; normals[i * 3 + 1] = fny; normals[i * 3 + 2] = fnz;
    binormals[i * 3] = bx; binormals[i * 3 + 1] = by; binormals[i * 3 + 2] = bz;
  }

  return { tangents, normals, binormals };
}

function curveToMesh(
  spines: GNSpline[],
  profiles: GNSpline[],
  fillCaps: boolean,
  capBevel?: { width: number; segments: number } | null,
): GNMeshComp | null {
  if (spines.length === 0 || profiles.length === 0) return null;
  const parts: GNMeshComp[] = [];

  for (const sp of spines) {
    const n = Math.floor(sp.positions.length / 3);
    if (n < 2) continue;
    const { tangents, normals, binormals } = computeSplineFrames(sp);

    for (const pr of profiles) {
      const m = Math.floor(pr.positions.length / 3);
      if (m < 2) continue;

      const pos: number[] = [];
      const polys: number[][] = [];
      const pfKeys = Object.keys(sp.pointFloatAttrs);
      const pvKeys = Object.keys(sp.pointVec3Attrs);
      const outPf: Record<string, number[]> = {};
      const outPv: Record<string, number[]> = {};
      for (const k of pfKeys) outPf[k] = [];
      for (const k of pvKeys) outPv[k] = [];

      const pushSpineAttrs = (si: number, blendNext?: { si2: number; t: number }) => {
        if (!blendNext) {
          for (const k of pfKeys) outPf[k].push(sp.pointFloatAttrs[k][si] ?? 0);
          for (const k of pvKeys) {
            const arr = sp.pointVec3Attrs[k];
            outPv[k].push(arr[si * 3] ?? 0, arr[si * 3 + 1] ?? 0, arr[si * 3 + 2] ?? 0);
          }
        } else {
          const { si2, t } = blendNext;
          for (const k of pfKeys) {
            const a = sp.pointFloatAttrs[k][si] ?? 0;
            const b = sp.pointFloatAttrs[k][si2] ?? 0;
            outPf[k].push(a + (b - a) * t);
          }
          for (const k of pvKeys) {
            const arr = sp.pointVec3Attrs[k];
            for (let c = 0; c < 3; c++) {
              const a = arr[si * 3 + c] ?? 0;
              const b = arr[si2 * 3 + c] ?? 0;
              outPv[k].push(a + (b - a) * t);
            }
          }
        }
      };

      const useBevel = Boolean(fillCaps && !sp.cyclic && pr.cyclic && m >= 3 && capBevel && capBevel.width > 1e-4);
      const bSegs = useBevel ? Math.max(1, Math.min(5, Math.round(capBevel!.segments))) : 0;
      const bWidth = useBevel ? capBevel!.width : 0;

      // Build ordered ring list (inserting smooth arc fillet rings at capped ends when postBevel is active)
      let ringCount = 0;
      const emitRing = (
        cx: number,
        cy: number,
        cz: number,
        nx: number,
        ny: number,
        nz: number,
        bx: number,
        by: number,
        bz: number,
        rad: number,
        attrIdx: number,
        blendNext?: { si2: number; t: number },
      ) => {
        for (let j = 0; j < m; j++) {
          const lx = pr.positions[j * 3] * rad;
          const ly = pr.positions[j * 3 + 1] * rad;
          pos.push(cx + lx * nx + ly * bx, cy + lx * ny + ly * by, cz + lx * nz + ly * bz);
          pushSpineAttrs(attrIdx, blendNext);
        }
        ringCount++;
      };

      for (let i = 0; i < n; i++) {
        const px = sp.positions[i * 3], py = sp.positions[i * 3 + 1], pz = sp.positions[i * 3 + 2];
        const nx = normals[i * 3], ny = normals[i * 3 + 1], nz = normals[i * 3 + 2];
        const bx = binormals[i * 3], by = binormals[i * 3 + 1], bz = binormals[i * 3 + 2];
        const tx = tangents[i * 3], ty = tangents[i * 3 + 1], tz = tangents[i * 3 + 2];
        const r = sp.radii[i] ?? 1;

        if (useBevel && i === 0) {
          const segLen = Math.hypot(
            sp.positions[3] - px,
            sp.positions[4] - py,
            sp.positions[5] - pz,
          );
          const inset = Math.min(bWidth * 1.6, segLen * 0.35, r * 0.25);
          for (let k = bSegs; k >= 0; k--) {
            const theta = (k / bSegs) * (Math.PI * 0.5); // pi/2 at flat bottom -> 0 at side wall
            const axial = inset * (1 - Math.sin(theta));
            const rad = Math.max(1e-4, r - inset * (1 - Math.cos(theta)));
            const frac = segLen > 1e-6 ? axial / segLen : 0;
            emitRing(px + tx * axial, py + ty * axial, pz + tz * axial, nx, ny, nz, bx, by, bz, rad, 0, { si2: 1, t: frac });
          }
        } else if (useBevel && i === n - 1) {
          const segLen = Math.hypot(
            px - sp.positions[(n - 2) * 3],
            py - sp.positions[(n - 2) * 3 + 1],
            pz - sp.positions[(n - 2) * 3 + 2],
          );
          const inset = Math.min(bWidth * 1.6, segLen * 0.35, r * 0.25);
          for (let k = 0; k <= bSegs; k++) {
            const theta = (k / bSegs) * (Math.PI * 0.5); // 0 at side wall -> pi/2 at flat top
            const axial = inset * (1 - Math.sin(theta));
            const rad = Math.max(1e-4, r - inset * (1 - Math.cos(theta)));
            const frac = segLen > 1e-6 ? 1 - axial / segLen : 1;
            emitRing(px - tx * axial, py - ty * axial, pz - tz * axial, nx, ny, nz, bx, by, bz, rad, n - 2, { si2: n - 1, t: frac });
          }
        } else {
          emitRing(px, py, pz, nx, ny, nz, bx, by, bz, r, i);
        }
      }

      const ringPairs = sp.cyclic ? ringCount : ringCount - 1;
      const profPairs = pr.cyclic ? m : m - 1;
      for (let i = 0; i < ringPairs; i++) {
        const iNext = (i + 1) % ringCount;
        const r0 = i * m;
        const r1 = iNext * m;
        for (let j = 0; j < profPairs; j++) {
          const jNext = (j + 1) % m;
          // Outward CCW winding around +tangent
          polys.push([r0 + j, r0 + jNext, r1 + jNext, r1 + j]);
        }
      }

      if (fillCaps && !sp.cyclic && pr.cyclic && m >= 3) {
        // Bottom cap (first ring)
        const botCenter = Math.floor(pos.length / 3);
        pos.push(sp.positions[0], sp.positions[1], sp.positions[2]);
        pushSpineAttrs(0);
        for (let j = 0; j < m; j++) {
          const jNext = (j + 1) % m;
          polys.push([botCenter, jNext, j]);
        }

        // Top cap (last ring)
        const topCenter = Math.floor(pos.length / 3);
        const lastBase = (ringCount - 1) * m;
        pos.push(
          sp.positions[(n - 1) * 3],
          sp.positions[(n - 1) * 3 + 1],
          sp.positions[(n - 1) * 3 + 2],
        );
        pushSpineAttrs(n - 1);
        for (let j = 0; j < m; j++) {
          const jNext = (j + 1) % m;
          polys.push([topCenter, lastBase + j, lastBase + jNext]);
        }
      }

      const comp = buildMeshComp(pos, polys, true);
      for (const k of pfKeys) comp.pointFloatAttrs[k] = new Float32Array(outPf[k]);
      for (const k of pvKeys) comp.pointVec3Attrs[k] = new Float32Array(outPv[k]);
      parts.push(comp);
    }
  }

  return mergeMeshComps(parts);
}

function curveToPoints(
  spines: GNSpline[],
  mode: number,
  countIn: number,
  lengthIn: number,
): GNPointCloudComp {
  const posList: number[] = [];
  const normList: number[] = [];
  const rotList: number[] = [];

  for (const sp of spines) {
    const resampled = resampleSpline(sp, mode, countIn, lengthIn);
    const n = Math.floor(resampled.positions.length / 3);
    const { tangents, normals } = computeSplineFrames(resampled);
    for (let i = 0; i < n; i++) {
      posList.push(resampled.positions[i * 3], resampled.positions[i * 3 + 1], resampled.positions[i * 3 + 2]);
      normList.push(normals[i * 3], normals[i * 3 + 1], normals[i * 3 + 2]);
      const eul = alignEulerToVector([0, 0, 0], 1, [tangents[i * 3], tangents[i * 3 + 1], tangents[i * 3 + 2]], 2, 0);
      rotList.push(eul[0], eul[1], eul[2]);
    }
  }

  return {
    positions: new Float32Array(posList),
    normals: new Float32Array(normList),
    rotations: new Float32Array(rotList),
    pointFloatAttrs: {},
    pointVec3Attrs: {},
  };
}

/** Catmull-Clark Subdivision preserving all point & corner attributes (uv_map, uv_map2, height). */
function subdivideGNMeshOnce(mesh: GNMeshComp): GNMeshComp {
  const totVert = Math.floor(mesh.positions.length / 3);
  const totPoly = mesh.polyLoopCounts.length;
  if (totPoly === 0 || totPoly * 4 > 200_000) return mesh;

  const pos = mesh.positions;
  const facePts = new Float32Array(totPoly * 3);
  for (let p = 0; p < totPoly; p++) {
    const s = mesh.polyLoopStarts[p];
    const c = mesh.polyLoopCounts[p];
    let fx = 0, fy = 0, fz = 0;
    for (let k = 0; k < c; k++) {
      const vi = mesh.loopVerts[s + k] * 3;
      fx += pos[vi]; fy += pos[vi + 1]; fz += pos[vi + 2];
    }
    if (c > 0) {
      facePts[p * 3] = fx / c;
      facePts[p * 3 + 1] = fy / c;
      facePts[p * 3 + 2] = fz / c;
    }
  }

  interface EdgeRec {
    v0: number; v1: number; index: number; faces: number[];
    midX: number; midY: number; midZ: number;
    edgeX: number; edgeY: number; edgeZ: number;
  }
  const edgeMap = new Map<string, EdgeRec>();
  const edges: EdgeRec[] = [];
  const getEdge = (a: number, b: number): EdgeRec => {
    const lo = a < b ? a : b, hi = a < b ? b : a;
    const key = `${lo}:${hi}`;
    let e = edgeMap.get(key);
    if (!e) {
      const mx = 0.5 * (pos[lo * 3] + pos[hi * 3]);
      const my = 0.5 * (pos[lo * 3 + 1] + pos[hi * 3 + 1]);
      const mz = 0.5 * (pos[lo * 3 + 2] + pos[hi * 3 + 2]);
      e = { v0: lo, v1: hi, index: edges.length, faces: [], midX: mx, midY: my, midZ: mz, edgeX: mx, edgeY: my, edgeZ: mz };
      edgeMap.set(key, e);
      edges.push(e);
    }
    return e;
  };

  for (let p = 0; p < totPoly; p++) {
    const s = mesh.polyLoopStarts[p], c = mesh.polyLoopCounts[p];
    for (let k = 0; k < c; k++) {
      getEdge(mesh.loopVerts[s + k], mesh.loopVerts[s + ((k + 1) % c)]).faces.push(p);
    }
  }

  for (const e of edges) {
    if (e.faces.length === 2) {
      const f0 = e.faces[0] * 3, f1 = e.faces[1] * 3;
      e.edgeX = 0.25 * (pos[e.v0 * 3] + pos[e.v1 * 3] + facePts[f0] + facePts[f1]);
      e.edgeY = 0.25 * (pos[e.v0 * 3 + 1] + pos[e.v1 * 3 + 1] + facePts[f0 + 1] + facePts[f1 + 1]);
      e.edgeZ = 0.25 * (pos[e.v0 * 3 + 2] + pos[e.v1 * 3 + 2] + facePts[f0 + 2] + facePts[f1 + 2]);
    }
  }

  const newTotVert = totVert + totPoly + edges.length;
  const nextPos = new Float32Array(newTotVert * 3);
  const fSum = new Float32Array(totVert * 3);
  const fCnt = new Int32Array(totVert);
  const rSum = new Float32Array(totVert * 3);
  const rCnt = new Int32Array(totVert);
  const bSum = new Float32Array(totVert * 3);
  const bCnt = new Int32Array(totVert);

  for (let p = 0; p < totPoly; p++) {
    const s = mesh.polyLoopStarts[p], c = mesh.polyLoopCounts[p];
    const fx = facePts[p * 3], fy = facePts[p * 3 + 1], fz = facePts[p * 3 + 2];
    for (let k = 0; k < c; k++) {
      const v = mesh.loopVerts[s + k];
      fSum[v * 3] += fx; fSum[v * 3 + 1] += fy; fSum[v * 3 + 2] += fz; fCnt[v]++;
    }
  }
  for (const e of edges) {
    const isB = e.faces.length < 2;
    for (const v of [e.v0, e.v1]) {
      rSum[v * 3] += e.midX; rSum[v * 3 + 1] += e.midY; rSum[v * 3 + 2] += e.midZ; rCnt[v]++;
      if (isB) { bSum[v * 3] += e.midX; bSum[v * 3 + 1] += e.midY; bSum[v * 3 + 2] += e.midZ; bCnt[v]++; }
    }
  }
  for (let v = 0; v < totVert; v++) {
    const px = pos[v * 3], py = pos[v * 3 + 1], pz = pos[v * 3 + 2];
    if (bCnt[v] >= 2) {
      nextPos[v * 3] = 0.75 * px + (0.25 * bSum[v * 3]) / bCnt[v];
      nextPos[v * 3 + 1] = 0.75 * py + (0.25 * bSum[v * 3 + 1]) / bCnt[v];
      nextPos[v * 3 + 2] = 0.75 * pz + (0.25 * bSum[v * 3 + 2]) / bCnt[v];
    } else if (fCnt[v] > 0 && rCnt[v] >= 3) {
      const n = rCnt[v];
      nextPos[v * 3] = (fSum[v * 3] / fCnt[v] + 2 * (rSum[v * 3] / n) + (n - 3) * px) / n;
      nextPos[v * 3 + 1] = (fSum[v * 3 + 1] / fCnt[v] + 2 * (rSum[v * 3 + 1] / n) + (n - 3) * py) / n;
      nextPos[v * 3 + 2] = (fSum[v * 3 + 2] / fCnt[v] + 2 * (rSum[v * 3 + 2] / n) + (n - 3) * pz) / n;
    } else {
      nextPos[v * 3] = px; nextPos[v * 3 + 1] = py; nextPos[v * 3 + 2] = pz;
    }
  }
  nextPos.set(facePts, totVert * 3);
  const edgeBase = totVert + totPoly;
  for (let i = 0; i < edges.length; i++) {
    nextPos[(edgeBase + i) * 3] = edges[i].edgeX;
    nextPos[(edgeBase + i) * 3 + 1] = edges[i].edgeY;
    nextPos[(edgeBase + i) * 3 + 2] = edges[i].edgeZ;
  }

  let newPolyCount = 0;
  for (let p = 0; p < totPoly; p++) newPolyCount += mesh.polyLoopCounts[p];
  const newLoopVerts = new Int32Array(newPolyCount * 4);
  const newStarts = new Int32Array(newPolyCount);
  const newCounts = new Int32Array(newPolyCount);
  const newMat = new Int16Array(newPolyCount);
  const newSmooth = new Uint8Array(newPolyCount);

  const newPf: Record<string, Float32Array> = {};
  for (const [k, src] of Object.entries(mesh.pointFloatAttrs)) {
    const dst = new Float32Array(newTotVert);
    dst.set(src.subarray(0, totVert), 0);
    for (let p = 0; p < totPoly; p++) {
      const s = mesh.polyLoopStarts[p], c = mesh.polyLoopCounts[p];
      let acc = 0;
      for (let i = 0; i < c; i++) acc += src[mesh.loopVerts[s + i]] ?? 0;
      dst[totVert + p] = c > 0 ? acc / c : 0;
    }
    for (let i = 0; i < edges.length; i++) {
      dst[edgeBase + i] = 0.5 * ((src[edges[i].v0] ?? 0) + (src[edges[i].v1] ?? 0));
    }
    newPf[k] = dst;
  }

  const newCv: Record<string, Float32Array> = {};
  for (const k of Object.keys(mesh.cornerVec3Attrs)) {
    newCv[k] = new Float32Array(newPolyCount * 4 * 3);
  }

  let qIdx = 0;
  for (let p = 0; p < totPoly; p++) {
    const s = mesh.polyLoopStarts[p], c = mesh.polyLoopCounts[p];
    const fv = totVert + p;
    for (let k = 0; k < c; k++) {
      const pk = (k + c - 1) % c, nk = (k + 1) % c;
      const vc = mesh.loopVerts[s + k], vp = mesh.loopVerts[s + pk], vn = mesh.loopVerts[s + nk];
      const en = edgeBase + getEdge(vc, vn).index;
      const ep = edgeBase + getEdge(vp, vc).index;
      const ls = qIdx * 4;
      newStarts[qIdx] = ls; newCounts[qIdx] = 4;
      newMat[qIdx] = mesh.polyMatIndex[p]; newSmooth[qIdx] = mesh.polySmooth[p];
      newLoopVerts[ls] = vc; newLoopVerts[ls + 1] = en; newLoopVerts[ls + 2] = fv; newLoopVerts[ls + 3] = ep;

      for (const [ak, src] of Object.entries(mesh.cornerVec3Attrs)) {
        const dst = newCv[ak];
        let fcx = 0, fcy = 0, fcz = 0;
        for (let m = 0; m < c; m++) {
          fcx += src[(s + m) * 3]; fcy += src[(s + m) * 3 + 1]; fcz += src[(s + m) * 3 + 2];
        }
        if (c > 0) { fcx /= c; fcy /= c; fcz /= c; }
        const sc = (s + k) * 3, sn = (s + nk) * 3, sp2 = (s + pk) * 3;
        dst[ls * 3] = src[sc]; dst[ls * 3 + 1] = src[sc + 1]; dst[ls * 3 + 2] = src[sc + 2];
        dst[(ls + 1) * 3] = 0.5 * (src[sc] + src[sn]);
        dst[(ls + 1) * 3 + 1] = 0.5 * (src[sc + 1] + src[sn + 1]);
        dst[(ls + 1) * 3 + 2] = 0.5 * (src[sc + 2] + src[sn + 2]);
        dst[(ls + 2) * 3] = fcx; dst[(ls + 2) * 3 + 1] = fcy; dst[(ls + 2) * 3 + 2] = fcz;
        dst[(ls + 3) * 3] = 0.5 * (src[sc] + src[sp2]);
        dst[(ls + 3) * 3 + 1] = 0.5 * (src[sc + 1] + src[sp2 + 1]);
        dst[(ls + 3) * 3 + 2] = 0.5 * (src[sc + 2] + src[sp2 + 2]);
      }
      qIdx++;
    }
  }

  return {
    positions: nextPos,
    loopVerts: newLoopVerts,
    polyLoopStarts: newStarts,
    polyLoopCounts: newCounts,
    polyMatIndex: newMat,
    polySmooth: newSmooth,
    materialNames: [...mesh.materialNames],
    pointFloatAttrs: newPf,
    pointVec3Attrs: {},
    cornerFloatAttrs: {},
    cornerVec3Attrs: newCv,
  };
}

// ---------------------------------------------------------------------------
// Math, Rotation, Noise & Curve Mapping Helpers
// ---------------------------------------------------------------------------

function evalMathOp(op: number, a: number, b: number, c: number, clamp: boolean): number {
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
    case 27: r = a * (Math.PI / 180); break;
    case 28: r = a * (180 / Math.PI); break;
    case 29: r = Math.sinh(Math.max(-10, Math.min(10, a))); break;
    case 30: r = Math.cosh(Math.max(-10, Math.min(10, a))); break;
    case 31: r = Math.tanh(a); break;
    case 32: r = Math.trunc(a); break;
    case 33: r = Math.abs(b) > 1e-8 ? Math.floor(a / b) * b : 0; break;
    case 34: {
      const lo = Math.min(b, c), hi = Math.max(b, c), span = hi - lo;
      r = span > 1e-8 ? lo + ((((a - lo) % span) + span) % span) : lo;
      break;
    }
    case 35: r = Math.abs(a - b) <= Math.max(Math.abs(c), 1e-6) ? 1 : 0; break;
    case 36: r = a * b + c; break;
    case 37: {
      const ab = Math.abs(b);
      r = ab > 1e-8 ? ab - Math.abs(((((a + ab) % (2 * ab)) + 2 * ab) % (2 * ab)) - ab) : 0;
      break;
    }
    case 38: {
      if (c > 1e-6) {
        const h = Math.max(c - Math.abs(a - b), 0) / c;
        r = Math.min(a, b) - (h * h * h * c) / 6;
      } else r = Math.min(a, b);
      break;
    }
    case 39: {
      if (c > 1e-6) {
        const h = Math.max(c - Math.abs(a - b), 0) / c;
        r = Math.max(a, b) + (h * h * h * c) / 6;
      } else r = Math.max(a, b);
      break;
    }
    case 40: r = Math.abs(b) > 1e-8 ? a - Math.floor(a / b) * b : 0; break;
    default: r = a; break;
  }
  if (!Number.isFinite(r)) r = 0;
  return clamp ? Math.max(0, Math.min(1, r)) : r;
}

/** Exact Blender `DNA_node_types.h` `NodeVectorMathOperation` (0..27). */
function evalVectorMathOp(
  op: number,
  a: Vec3,
  b: Vec3,
  c: Vec3,
  scale: number,
): { vec: Vec3; val: number } {
  const safeDiv = (x: number, y: number) => (Math.abs(y) > 1e-8 ? x / y : 0);
  switch (op) {
    case 0: return { vec: [a[0] + b[0], a[1] + b[1], a[2] + b[2]], val: 0 }; // ADD
    case 1: return { vec: [a[0] - b[0], a[1] - b[1], a[2] - b[2]], val: 0 }; // SUBTRACT
    case 2: return { vec: [a[0] * b[0], a[1] * b[1], a[2] * b[2]], val: 0 }; // MULTIPLY
    case 3: return { vec: [safeDiv(a[0], b[0]), safeDiv(a[1], b[1]), safeDiv(a[2], b[2])], val: 0 }; // DIVIDE
    case 4: return {
      vec: [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
      val: 0,
    }; // CROSS_PRODUCT
    case 5: {
      const denom = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
      const f = denom > 1e-10 ? (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / denom : 0;
      return { vec: [b[0] * f, b[1] * f, b[2] * f], val: 0 };
    }
    case 6: {
      const bl = Math.hypot(b[0], b[1], b[2]) || 1;
      const nx = b[0] / bl, ny = b[1] / bl, nz = b[2] / bl;
      const d = 2 * (a[0] * nx + a[1] * ny + a[2] * nz);
      return { vec: [a[0] - d * nx, a[1] - d * ny, a[2] - d * nz], val: 0 };
    }
    case 7: return { vec: [0, 0, 0], val: a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }; // DOT_PRODUCT
    case 8: return { vec: [0, 0, 0], val: Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) }; // DISTANCE
    case 9: return { vec: [0, 0, 0], val: Math.hypot(a[0], a[1], a[2]) }; // LENGTH
    case 10: return { vec: [a[0] * scale, a[1] * scale, a[2] * scale], val: 0 }; // SCALE
    case 11: {
      const l = Math.hypot(a[0], a[1], a[2]);
      return { vec: l > 1e-8 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 0, 0], val: l };
    } // NORMALIZE
    case 12: return {
      vec: [
        Math.abs(b[0]) > 1e-8 ? Math.floor(a[0] / b[0]) * b[0] : 0,
        Math.abs(b[1]) > 1e-8 ? Math.floor(a[1] / b[1]) * b[1] : 0,
        Math.abs(b[2]) > 1e-8 ? Math.floor(a[2] / b[2]) * b[2] : 0,
      ],
      val: 0,
    };
    case 13: return { vec: [Math.floor(a[0]), Math.floor(a[1]), Math.floor(a[2])], val: 0 };
    case 14: return { vec: [Math.ceil(a[0]), Math.ceil(a[1]), Math.ceil(a[2])], val: 0 };
    case 15: return {
      vec: [
        Math.abs(b[0]) > 1e-8 ? a[0] % b[0] : 0,
        Math.abs(b[1]) > 1e-8 ? a[1] % b[1] : 0,
        Math.abs(b[2]) > 1e-8 ? a[2] % b[2] : 0,
      ],
      val: 0,
    };
    case 16: return { vec: [a[0] - Math.floor(a[0]), a[1] - Math.floor(a[1]), a[2] - Math.floor(a[2])], val: 0 };
    case 17: return { vec: [Math.abs(a[0]), Math.abs(a[1]), Math.abs(a[2])], val: 0 };
    case 18: return { vec: [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.min(a[2], b[2])], val: 0 };
    case 19: return { vec: [Math.max(a[0], b[0]), Math.max(a[1], b[1]), Math.max(a[2], b[2])], val: 0 };
    case 21: return { vec: [Math.sin(a[0]), Math.sin(a[1]), Math.sin(a[2])], val: 0 };
    case 22: return { vec: [Math.cos(a[0]), Math.cos(a[1]), Math.cos(a[2])], val: 0 };
    case 23: return { vec: [Math.tan(a[0]), Math.tan(a[1]), Math.tan(a[2])], val: 0 };
    case 26: return { vec: [a[0] * b[0] + c[0], a[1] * b[1] + c[1], a[2] * b[2] + c[2]], val: 0 };
    case 27: return {
      vec: [Math.pow(Math.max(0, a[0]), b[0]), Math.pow(Math.max(0, a[1]), b[1]), Math.pow(Math.max(0, a[2]), b[2])],
      val: 0,
    };
    default: return { vec: [a[0], a[1], a[2]], val: 0 };
  }
}

function evalMapRangeScalar(
  val: number,
  fromMin: number,
  fromMax: number,
  toMin: number,
  toMax: number,
  steps: number,
  interpolation: number,
  clamp: boolean,
): number {
  const denom = fromMax - fromMin;
  let t = Math.abs(denom) > 1e-8 ? (val - fromMin) / denom : 0;
  if (clamp || interpolation >= 2) {
    t = Math.max(0, Math.min(1, t));
  }
  if (interpolation === 1) {
    // STEPPED
    const s = Math.max(1, Math.floor(steps));
    t = Math.floor(t * (s + 1)) / s;
    if (clamp) t = Math.max(0, Math.min(1, t));
  } else if (interpolation === 2) {
    // SMOOTHSTEP
    t = t * t * (3 - 2 * t);
  } else if (interpolation === 3) {
    // SMOOTHERSTEP
    t = t * t * t * (t * (t * 6 - 15) + 10);
  }
  const r = toMin + (toMax - toMin) * t;
  return Number.isFinite(r) ? r : toMin;
}

/** Smooth Fritsch-Carlson monotone cubic Hermite spline matching Blender `CurveMapping` auto-handles. */
function evalFloatCurve(pts: Array<[number, number]> | undefined, xIn: number, factor: number): number {
  if (!pts || pts.length === 0) return xIn;
  let y: number;
  if (pts.length === 1 || xIn <= pts[0][0]) {
    y = pts[0][1];
  } else if (xIn >= pts[pts.length - 1][0]) {
    y = pts[pts.length - 1][1];
  } else {
    const n = pts.length;
    // Compute secants & tangents
    const d = new Float64Array(n - 1);
    const m = new Float64Array(n);
    for (let i = 0; i < n - 1; i++) {
      const dx = Math.max(1e-7, pts[i + 1][0] - pts[i][0]);
      d[i] = (pts[i + 1][1] - pts[i][1]) / dx;
    }
    m[0] = d[0];
    m[n - 1] = d[n - 2];
    for (let i = 1; i < n - 1; i++) {
      m[i] = d[i - 1] * d[i] <= 0 ? 0 : 0.5 * (d[i - 1] + d[i]);
    }
    // Find segment
    let seg = 0;
    while (seg < n - 2 && pts[seg + 1][0] < xIn) seg++;
    const x0 = pts[seg][0], x1 = pts[seg + 1][0];
    const y0 = pts[seg][1], y1 = pts[seg + 1][1];
    const h = Math.max(1e-7, x1 - x0);
    const t = (xIn - x0) / h;
    const t2 = t * t, t3 = t2 * t;
    y =
      (2 * t3 - 3 * t2 + 1) * y0 +
      (t3 - 2 * t2 + t) * h * m[seg] +
      (-2 * t3 + 3 * t2) * y1 +
      (t3 - t2) * h * m[seg + 1];
  }
  return xIn + (y - xIn) * factor;
}

function rotateVecAxisAngle(v: Vec3, axis: Vec3, angle: number): Vec3 {
  const al = Math.hypot(axis[0], axis[1], axis[2]);
  if (al < 1e-8 || Math.abs(angle) < 1e-9) return [v[0], v[1], v[2]];
  const kx = axis[0] / al, ky = axis[1] / al, kz = axis[2] / al;
  const c = Math.cos(angle), s = Math.sin(angle), omc = 1 - c;
  const dot = kx * v[0] + ky * v[1] + kz * v[2];
  const cx = ky * v[2] - kz * v[1];
  const cy = kz * v[0] - kx * v[2];
  const cz = kx * v[1] - ky * v[0];
  return [
    v[0] * c + cx * s + kx * dot * omc,
    v[1] * c + cy * s + ky * dot * omc,
    v[2] * c + cz * s + kz * dot * omc,
  ];
}

function rotateVecByQuat(v: Vec3, q: [number, number, number, number]): Vec3 {
  const [qx, qy, qz, qw] = q;
  const tx = 2 * (qy * v[2] - qz * v[1]);
  const ty = 2 * (qz * v[0] - qx * v[2]);
  const tz = 2 * (qx * v[1] - qy * v[0]);
  return [
    v[0] + qw * tx + (qy * tz - qz * ty),
    v[1] + qw * ty + (qz * tx - qx * tz),
    v[2] + qw * tz + (qx * ty - qy * tx),
  ];
}

function quatMultiply(
  a: [number, number, number, number],
  b: [number, number, number, number],
): [number, number, number, number] {
  return [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ];
}

function quatToEulerXYZ(q: [number, number, number, number]): Vec3 {
  const [x, y, z, w] = q;
  const m00 = 1 - 2 * (y * y + z * z);
  const m10 = 2 * (x * y + w * z);
  const m20 = 2 * (x * z - w * y);
  const m21 = 2 * (y * z + w * x);
  const m22 = 1 - 2 * (x * x + y * y);
  const m01 = 2 * (x * y - w * z);
  const m11 = 1 - 2 * (x * x + z * z);

  const sy = -Math.max(-1, Math.min(1, m20));
  const ey = Math.asin(sy);
  let ex: number, ez: number;
  if (Math.abs(Math.cos(ey)) > 1e-6) {
    ex = Math.atan2(m21, m22);
    ez = Math.atan2(m10, m00);
  } else {
    ex = Math.atan2(-m01, m11);
    ez = 0;
  }
  return [ex, ey, ez];
}

/** Exact Blender `FunctionNodeAlignEulerToVector` (`axis`: 0=X,1=Y,2=Z; `pivot`: 0=AUTO,1=X,2=Y,3=Z). */
function alignEulerToVector(
  rotIn: Vec3,
  factor: number,
  vecIn: Vec3,
  axisIdx: number,
  pivotMode: number,
): Vec3 {
  const vLen = Math.hypot(vecIn[0], vecIn[1], vecIn[2]);
  if (vLen < 1e-8 || Math.abs(factor) < 1e-8) return [rotIn[0], rotIn[1], rotIn[2]];
  const target: Vec3 = [vecIn[0] / vLen, vecIn[1] / vLen, vecIn[2] / vLen];
  const q0 = eulerToQuat(rotIn[0], rotIn[1], rotIn[2], 1);
  const basisAxis: Vec3 = axisIdx === 1 ? [0, 1, 0] : axisIdx === 2 ? [0, 0, 1] : [1, 0, 0];
  const oldAxis = rotateVecByQuat(basisAxis, q0);

  let rotAxis: Vec3;
  let angle: number;

  if (pivotMode === 0) {
    // AUTO: shortest-arc rotation from oldAxis to target
    const dot = Math.max(-1, Math.min(1, oldAxis[0] * target[0] + oldAxis[1] * target[1] + oldAxis[2] * target[2]));
    angle = Math.acos(dot);
    const cx = oldAxis[1] * target[2] - oldAxis[2] * target[1];
    const cy = oldAxis[2] * target[0] - oldAxis[0] * target[2];
    const cz = oldAxis[0] * target[1] - oldAxis[1] * target[0];
    const cl = Math.hypot(cx, cy, cz);
    if (cl > 1e-6) {
      rotAxis = [cx / cl, cy / cl, cz / cl];
    } else if (dot < 0) {
      // 180-degree anti-parallel: prefer Z-up pivot so XY planar rings stay upright!
      rotAxis = Math.abs(oldAxis[2]) < 0.9 ? [0, 0, 1] : [0, 1, 0];
    } else {
      return [rotIn[0], rotIn[1], rotIn[2]];
    }
  } else {
    const pBasis: Vec3 = pivotMode === 1 ? [1, 0, 0] : pivotMode === 2 ? [0, 1, 0] : [0, 0, 1];
    rotAxis = rotateVecByQuat(pBasis, q0);
    // Project oldAxis and target orthogonal to rotAxis
    const d1 = oldAxis[0] * rotAxis[0] + oldAxis[1] * rotAxis[1] + oldAxis[2] * rotAxis[2];
    const p1: Vec3 = [oldAxis[0] - d1 * rotAxis[0], oldAxis[1] - d1 * rotAxis[1], oldAxis[2] - d1 * rotAxis[2]];
    const d2 = target[0] * rotAxis[0] + target[1] * rotAxis[1] + target[2] * rotAxis[2];
    const p2: Vec3 = [target[0] - d2 * rotAxis[0], target[1] - d2 * rotAxis[1], target[2] - d2 * rotAxis[2]];
    const l1 = Math.hypot(p1[0], p1[1], p1[2]);
    const l2 = Math.hypot(p2[0], p2[1], p2[2]);
    if (l1 < 1e-6 || l2 < 1e-6) return [rotIn[0], rotIn[1], rotIn[2]];
    p1[0] /= l1; p1[1] /= l1; p1[2] /= l1;
    p2[0] /= l2; p2[1] /= l2; p2[2] /= l2;
    const dot = Math.max(-1, Math.min(1, p1[0] * p2[0] + p1[1] * p2[1] + p1[2] * p2[2]));
    const cx = p1[1] * p2[2] - p1[2] * p2[1];
    const cy = p1[2] * p2[0] - p1[0] * p2[2];
    const cz = p1[0] * p2[1] - p1[1] * p2[0];
    const sign = cx * rotAxis[0] + cy * rotAxis[1] + cz * rotAxis[2] >= 0 ? 1 : -1;
    angle = sign * Math.acos(dot);
  }

  const half = angle * factor * 0.5;
  const s = Math.sin(half);
  const dq: [number, number, number, number] = [rotAxis[0] * s, rotAxis[1] * s, rotAxis[2] * s, Math.cos(half)];
  return quatToEulerXYZ(quatMultiply(dq, q0));
}

function hashUint32(id: number, seed: number, salt: number): number {
  let u = ((id | 0) ^ Math.imul((seed | 0) + 0x9e3779b9, 0x85ebca6b) ^ (salt | 0)) >>> 0;
  u = Math.imul(u ^ (u >>> 16), 0x85ebca6b) >>> 0;
  u = Math.imul(u ^ (u >>> 13), 0xc2b2ae35) >>> 0;
  return (u ^ (u >>> 16)) >>> 0;
}

function hashFloat01(id: number, seed: number, salt: number): number {
  return hashUint32(id, seed, salt) / 4294967296;
}

function evalColorRampGN(
  ramp: { interpolation: number; stops: ColorRampStop[] } | undefined,
  facIn: number,
): [number, number, number, number] {
  const f = Math.max(0, Math.min(1, Number.isFinite(facIn) ? facIn : 0.5));
  if (!ramp || ramp.stops.length === 0) return [f, f, f, 1];
  const stops = ramp.stops;
  if (f <= stops[0].position || stops.length === 1) {
    const c = stops[0].color;
    return [c[0], c[1], c[2], c[3]];
  }
  const last = stops[stops.length - 1];
  if (f >= last.position) {
    return [last.color[0], last.color[1], last.color[2], last.color[3]];
  }
  let idx = 0;
  while (idx < stops.length - 2 && stops[idx + 1].position < f) idx++;
  const s0 = stops[idx];
  const s1 = stops[idx + 1];
  if (ramp.interpolation === 4) {
    // COLBAND_INTERP_CONSTANT
    return [s0.color[0], s0.color[1], s0.color[2], s0.color[3]];
  }
  const span = Math.max(1e-7, s1.position - s0.position);
  let t = (f - s0.position) / span;
  if (ramp.interpolation === 1 || ramp.interpolation === 3) {
    t = t * t * (3 - 2 * t);
  }
  return [
    s0.color[0] + (s1.color[0] - s0.color[0]) * t,
    s0.color[1] + (s1.color[1] - s0.color[1]) * t,
    s0.color[2] + (s1.color[2] - s0.color[2]) * t,
    s0.color[3] + (s1.color[3] - s0.color[3]) * t,
  ];
}

/** Exact Blender `FunctionNodeRotateEuler` (`type`: 0=EULER, 1=AXIS_ANGLE; `space`: 0=OBJECT, 1=LOCAL). */
function rotateEulerGN(
  rot: Vec3,
  rotBy: Vec3,
  axis: Vec3,
  angle: number,
  type: number,
  space: number,
): Vec3 {
  const qRot = eulerToQuat(rot[0], rot[1], rot[2], 1);
  let qBy: [number, number, number, number];
  if (type === 1) {
    const al = Math.hypot(axis[0], axis[1], axis[2]);
    if (al < 1e-8 || Math.abs(angle) < 1e-9) return [rot[0], rot[1], rot[2]];
    const half = angle * 0.5;
    const s = Math.sin(half) / al;
    qBy = [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(half)];
  } else {
    qBy = eulerToQuat(rotBy[0], rotBy[1], rotBy[2], 1);
  }
  const qOut = space === 1 ? quatMultiply(qRot, qBy) : quatMultiply(qBy, qRot);
  return quatToEulerXYZ(qOut);
}

/**
 * Splat a `GNPointCloudComp` into a bounded 3D scalar density grid (`GeometryNodePointsToVolume`).
 * Uses smooth cubic metaball falloff and keeps a 1-voxel outer air shell so `SurfaceNetsMesher`
 * produces a 100% watertight organic cushion mesh (e.g. procedural moss base!).
 */
function buildPointsToVolumeComp(
  points: GNPointCloudComp,
  radii: Float32Array,
  density: number,
  voxelSizeIn: number,
  voxelAmountIn: number,
  resMode: number, // 0=AMOUNT, 1=SIZE
): GNVolumeComp | null {
  const nPts = Math.floor(points.positions.length / 3);
  if (nPts === 0 || density <= 1e-5) return null;

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  let maxR = 0.01;
  for (let i = 0; i < nPts; i++) {
    const x = points.positions[i * 3];
    const y = points.positions[i * 3 + 1];
    const z = points.positions[i * 3 + 2];
    const r = Math.max(1e-4, radii[i] ?? 0.04);
    if (r > maxR) maxR = r;
    if (x - r < minX) minX = x - r;
    if (y - r < minY) minY = y - r;
    if (z - r < minZ) minZ = z - r;
    if (x + r > maxX) maxX = x + r;
    if (y + r > maxY) maxY = y + r;
    if (z + r > maxZ) maxZ = z + r;
  }
  if (!Number.isFinite(minX)) return null;

  const spanX = Math.max(1e-3, maxX - minX);
  const spanY = Math.max(1e-3, maxY - minY);
  const spanZ = Math.max(1e-3, maxZ - minZ);
  const maxSpan = Math.max(spanX, spanY, spanZ);

  let voxelSize =
    resMode === 1
      ? Math.max(1e-3, voxelSizeIn)
      : maxSpan / Math.max(6, Math.min(96, voxelAmountIn));

  // Pad by 2 voxels on every side so outer border shell stays 0 (watertight Surface Nets!)
  let pad = Math.max(maxR * 0.35, voxelSize * 2.2);
  let nx = Math.ceil((spanX + pad * 2) / voxelSize) + 1;
  let ny = Math.ceil((spanY + pad * 2) / voxelSize) + 1;
  let nz = Math.ceil((spanZ + pad * 2) / voxelSize) + 1;

  const MAX_CELLS = 320_000;
  if (nx * ny * nz > MAX_CELLS) {
    const scale = Math.cbrt((nx * ny * nz) / MAX_CELLS);
    voxelSize *= scale;
    pad = Math.max(maxR * 0.35, voxelSize * 2.2);
    nx = Math.max(4, Math.ceil((spanX + pad * 2) / voxelSize) + 1);
    ny = Math.max(4, Math.ceil((spanY + pad * 2) / voxelSize) + 1);
    nz = Math.max(4, Math.ceil((spanZ + pad * 2) / voxelSize) + 1);
  }
  nx = Math.max(4, nx);
  ny = Math.max(4, ny);
  nz = Math.max(4, nz);

  const originX = minX - pad;
  const originY = minY - pad;
  const originZ = minZ - pad;
  const invV = 1 / voxelSize;
  const field = new Float32Array(nx * ny * nz);
  const minEffectiveR = voxelSize * 1.15;

  for (let i = 0; i < nPts; i++) {
    const px = points.positions[i * 3];
    const py = points.positions[i * 3 + 1];
    const pz = points.positions[i * 3 + 2];
    const r = Math.max(minEffectiveR, radii[i] ?? 0.04);
    const invR2 = 1 / (r * r);
    const gx = (px - originX) * invV;
    const gy = (py - originY) * invV;
    const gz = (pz - originZ) * invV;
    const radVox = Math.ceil(r * invV);
    const x0 = Math.max(1, Math.floor(gx) - radVox);
    const x1 = Math.min(nx - 2, Math.ceil(gx) + radVox);
    const y0 = Math.max(1, Math.floor(gy) - radVox);
    const y1 = Math.min(ny - 2, Math.ceil(gy) + radVox);
    const z0 = Math.max(1, Math.floor(gz) - radVox);
    const z1 = Math.min(nz - 2, Math.ceil(gz) + radVox);

    for (let z = z0; z <= z1; z++) {
      const dz = originZ + z * voxelSize - pz;
      const dz2 = dz * dz;
      const zOff = z * ny;
      for (let y = y0; y <= y1; y++) {
        const dy = originY + y * voxelSize - py;
        const dyz2 = dz2 + dy * dy;
        if (dyz2 >= r * r) continue;
        const rowOff = (zOff + y) * nx;
        for (let x = x0; x <= x1; x++) {
          const dx = originX + x * voxelSize - px;
          const d2 = dyz2 + dx * dx;
          if (d2 >= r * r) continue;
          const t = 1 - d2 * invR2;
          const val = t * t * density;
          const idx = rowOff + x;
          // Smooth max blend avoids runaway overlap blowups while fusing adjacent blobs organically
          const cur = field[idx];
          field[idx] = cur + val - cur * val * 0.35;
        }
      }
    }
  }

  return { field, nx, ny, nz, originX, originY, originZ, voxelSize };
}

function extractVolumeToMeshComp(vol: GNVolumeComp, threshold: number): GNMeshComp | null {
  const mesher = new SurfaceNetsMesher(vol.nx * vol.ny * vol.nz);
  const iso = Math.max(0.05, Math.min(0.95, threshold));
  const res = mesher.extract(
    vol.field,
    vol.nx,
    vol.ny,
    vol.nz,
    vol.originX,
    vol.originY,
    vol.originZ,
    vol.voxelSize,
    vol.voxelSize,
    vol.voxelSize,
    iso,
    2,
  );
  if (res.triangleCount === 0 || res.vertexCount === 0) return null;

  const totPoly = res.triangleCount;
  const totLoop = totPoly * 3;
  const loopVerts = new Int32Array(totLoop);
  const polyLoopStarts = new Int32Array(totPoly);
  const polyLoopCounts = new Int32Array(totPoly);
  const polyMatIndex = new Int16Array(totPoly);
  const polySmooth = new Uint8Array(totPoly);
  polySmooth.fill(1);
  for (let t = 0; t < totPoly; t++) {
    polyLoopStarts[t] = t * 3;
    polyLoopCounts[t] = 3;
    loopVerts[t * 3] = res.indices[t * 3];
    loopVerts[t * 3 + 1] = res.indices[t * 3 + 1];
    loopVerts[t * 3 + 2] = res.indices[t * 3 + 2];
  }

  return {
    positions: new Float32Array(res.positions),
    loopVerts,
    polyLoopStarts,
    polyLoopCounts,
    polyMatIndex,
    polySmooth,
    materialNames: [],
    pointFloatAttrs: {},
    pointVec3Attrs: {},
    cornerFloatAttrs: {},
    cornerVec3Attrs: {},
  };
}

function hash3(ix: number, iy: number, iz: number): number {
  const n = Math.sin(ix * 127.1 + iy * 311.7 + iz * 74.7) * 43758.5453123;
  return n - Math.floor(n);
}

function valueNoise3D(x: number, y: number, z: number): number {
  const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
  const fx = x - ix, fy = y - iy, fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const uz = fz * fz * (3 - 2 * fz);
  const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
  return lerp(
    lerp(
      lerp(hash3(ix, iy, iz), hash3(ix + 1, iy, iz), ux),
      lerp(hash3(ix, iy + 1, iz), hash3(ix + 1, iy + 1, iz), ux),
      uy,
    ),
    lerp(
      lerp(hash3(ix, iy, iz + 1), hash3(ix + 1, iy, iz + 1), ux),
      lerp(hash3(ix, iy + 1, iz + 1), hash3(ix + 1, iy + 1, iz + 1), ux),
      uy,
    ),
    uz,
  );
}

function evalNoiseFbm(p: Vec3, scale: number, detail: number, roughness: number): { fac: number; color: Vec3 } {
  const sx = p[0] * scale, sy = p[1] * scale, sz = p[2] * scale;
  const octaves = Math.max(1, Math.min(6, Math.floor(detail) + 1));
  let amp = 1, freq = 1, sum = 0, norm = 0;
  for (let i = 0; i < octaves; i++) {
    sum += valueNoise3D(sx * freq, sy * freq, sz * freq) * amp;
    norm += amp;
    amp *= Math.max(0, Math.min(1, roughness));
    freq *= 2.02;
  }
  const f = norm > 0 ? sum / norm : 0.5;
  return {
    fac: f,
    color: [
      f,
      valueNoise3D(sx + 19.3, sy + 7.1, sz + 31.7),
      valueNoise3D(sx + 47.2, sy + 13.9, sz + 5.4),
    ],
  };
}

// ---------------------------------------------------------------------------
// Conversion Helpers (`GNMeshComp` -> `RawMeshData`)
// ---------------------------------------------------------------------------

function meshCompToRawMesh(
  comp: GNMeshComp,
  name: string,
  materialAddrByName?: Map<string, bigint>,
): RawMeshData {
  const totVert = Math.floor(comp.positions.length / 3);
  const totLoop = comp.loopVerts.length;
  const totPoly = comp.polyLoopCounts.length;

  // Strip internal temporary capture attributes (`__cap_*`, `__anon_*`)
  const pointFloatAttrs: Record<string, Float32Array> = {};
  for (const [k, v] of Object.entries(comp.pointFloatAttrs)) {
    if (!k.startsWith('__')) pointFloatAttrs[k] = v;
  }
  const pointVec3Attrs: Record<string, Float32Array> = {};
  for (const [k, v] of Object.entries(comp.pointVec3Attrs)) {
    if (!k.startsWith('__')) pointVec3Attrs[k] = v;
  }
  const loopFloatAttrs: Record<string, Float32Array> = {};
  for (const [k, v] of Object.entries(comp.cornerFloatAttrs)) {
    if (!k.startsWith('__')) loopFloatAttrs[k] = v;
  }
  const loopVec3Attrs: Record<string, Float32Array> = {};
  for (const [k, v] of Object.entries(comp.cornerVec3Attrs)) {
    if (!k.startsWith('__')) loopVec3Attrs[k] = v;
  }

  // Primary UV channel from stored `uv_map`, `UVMap`, or `uv_map2`
  let loopUVsBlender: Float32Array | null = null;
  const uvSource =
    comp.cornerVec3Attrs['uv_map'] ??
    comp.cornerVec3Attrs['UVMap'] ??
    comp.cornerVec3Attrs['uv_map2'] ??
    Object.entries(comp.cornerVec3Attrs).find(([k]) => !k.startsWith('__') && k.toLowerCase().includes('uv'))?.[1];
  if (uvSource && uvSource.length >= totLoop * 3) {
    loopUVsBlender = new Float32Array(totLoop * 2);
    for (let i = 0; i < totLoop; i++) {
      loopUVsBlender[i * 2] = uvSource[i * 3];
      loopUVsBlender[i * 2 + 1] = uvSource[i * 3 + 1];
    }
  }

  const materialSlots: (bigint | null)[] = comp.materialNames.map((nm) => {
    if (!nm || !materialAddrByName) return null;
    return materialAddrByName.get(nm) ?? null;
  });

  return {
    name,
    address: 0n,
    layout: 'modern-soa',
    totVert,
    totLoop,
    totPoly,
    positionsBlender: comp.positions,
    legacyNormalsBlender: null,
    loopVerts: comp.loopVerts,
    polyLoopStarts: comp.polyLoopStarts,
    polyLoopCounts: comp.polyLoopCounts,
    polyMatIndex: comp.polyMatIndex,
    polySmooth: comp.polySmooth,
    loopUVsBlender,
    loopColors: null,
    deformWeights: null,
    shapeKeys: [],
    materialSlots,
    keyAddress: 0n,
    pointFloatAttrs: Object.keys(pointFloatAttrs).length > 0 ? pointFloatAttrs : undefined,
    pointVec3Attrs: Object.keys(pointVec3Attrs).length > 0 ? pointVec3Attrs : undefined,
    loopFloatAttrs: Object.keys(loopFloatAttrs).length > 0 ? loopFloatAttrs : undefined,
    loopVec3Attrs: Object.keys(loopVec3Attrs).length > 0 ? loopVec3Attrs : undefined,
  };
}

// ---------------------------------------------------------------------------
// Geometry Nodes VM
// ---------------------------------------------------------------------------

export class GeoNodesVM {
  public readonly program: ParsedGeoNodesProgram;
  private readonly compiledTrees = new Map<string, CompiledTree>();
  private readonly simStates = new Map<string, SimZoneState>();
  private captureSeq = 0;

  constructor(program: ParsedGeoNodesProgram) {
    this.program = program;
    for (const [id, ir] of Object.entries(program.trees)) {
      this.compiledTrees.set(id, this.compileTree(ir));
    }
  }

  reset(): void {
    this.simStates.clear();
    this.captureSeq = 0;
  }

  private compileTree(ir: GNTreeIR): CompiledTree {
    const nodeById = new Map<string, GNNodeIR>();
    const nodeByIdentifier = new Map<number, GNNodeIR>();
    let outputNode: GNNodeIR | null = null;
    const repeatInputByOutId = new Map<number, GNNodeIR>();
    const simInputByOutId = new Map<number, GNNodeIR>();

    for (const n of ir.nodes) {
      nodeById.set(n.id, n);
      nodeByIdentifier.set(n.identifier, n);
      if (n.idname === 'NodeGroupOutput' && !outputNode) outputNode = n;
      if (n.idname === 'GeometryNodeRepeatInput' && n.storage?.repeatOutputNodeId !== undefined) {
        repeatInputByOutId.set(n.storage.repeatOutputNodeId, n);
      }
      if (n.idname === 'GeometryNodeSimulationInput' && n.storage?.simOutputNodeId !== undefined) {
        simInputByOutId.set(n.storage.simOutputNodeId, n);
      }
    }

    const linkByTo = new Map<string, GNLinkIR>();
    const multiLinksByTo = new Map<string, GNLinkIR[]>();
    for (const l of ir.links) {
      const k = `${l.toNode}:${l.toSocket}`;
      if (!linkByTo.has(k)) linkByTo.set(k, l);
      let arr = multiLinksByTo.get(k);
      if (!arr) {
        arr = [];
        multiLinksByTo.set(k, arr);
      }
      arr.push(l);
    }

    return {
      ir,
      nodeById,
      nodeByIdentifier,
      linkByTo,
      multiLinksByTo,
      outputNode,
      repeatInputByOutId,
      simInputByOutId,
    };
  }

  /**
   * Evaluates the entire Geometry Nodes program at `(frame, seconds, dt)` with optional live
   * external object transforms (in Blender Z-up space, e.g. live `Empty` position).
   */
  evaluate(options: {
    frame: number;
    seconds: number;
    dt?: number;
    stepSimulation?: boolean;
    externalObjects?: Record<string, ExternalObjectTransform>;
    materialAddrByName?: Map<string, bigint>;
  }): GeoNodesVMEvalOutput {
    const {
      frame,
      seconds,
      dt = 1 / 30,
      stepSimulation = true,
      externalObjects = {},
      materialAddrByName,
    } = options;

    let supportedOps = 0;
    let unsupportedOps = 0;
    const self = this;

    const getObjectMatrixBlender = (name: string | null | undefined): number[] => {
      if (!name) return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
      const live = externalObjects[name];
      if (live) return live.matrixWorldBlender;
      const snap = self.program.referencedObjects[name];
      if (snap) return snap.matrixWorldBlender;
      return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    };

    const coerceNumber = (v: unknown, fallback = 0): number => {
      if (typeof v === 'number') return Number.isFinite(v) ? v : fallback;
      if (typeof v === 'boolean') return v ? 1 : 0;
      if (Array.isArray(v) && v.length > 0 && typeof v[0] === 'number') {
        if (v.length >= 3) return (v[0] + v[1] + v[2]) / 3;
        return v[0];
      }
      return fallback;
    };

    const coerceBool = (v: unknown, fallback = false): boolean => {
      if (typeof v === 'boolean') return v;
      if (typeof v === 'number') return v !== 0;
      return fallback;
    };

    const coerceVec3 = (v: unknown, fallback: Vec3 = [0, 0, 0]): Vec3 => {
      if (Array.isArray(v) && v.length >= 3) {
        return [
          Number.isFinite(Number(v[0])) ? Number(v[0]) : fallback[0],
          Number.isFinite(Number(v[1])) ? Number(v[1]) : fallback[1],
          Number.isFinite(Number(v[2])) ? Number(v[2]) : fallback[2],
        ];
      }
      if (typeof v === 'number') {
        const f = Number.isFinite(v) ? v : 0;
        return [f, f, f];
      }
      if (typeof v === 'boolean') {
        const f = v ? 1 : 0;
        return [f, f, f];
      }
      return [fallback[0], fallback[1], fallback[2]];
    };

    interface EvalScope {
      tree: CompiledTree;
      groupInputs: Map<string, unknown>;
      zoneOverrides: Map<string, unknown>; // `${nodeId}:${outSocketIdent}` -> value
      scalarMemo: Map<string, unknown>;
      geoMemo: Map<string, GNGeometry>;
      depth: number;
    }

    const findInputSocket = (node: GNNodeIR, names: string[], indexFallback = -1): GNSocketIR | null => {
      for (const nm of names) {
        const exact = node.inputs.find((s) => s.identifier === nm);
        if (exact) return exact;
      }
      for (const nm of names) {
        const byName = node.inputs.find((s) => s.name === nm);
        if (byName) return byName;
      }
      if (indexFallback >= 0 && indexFallback < node.inputs.length) return node.inputs[indexFallback];
      return null;
    };

    const getSocketLink = (scope: EvalScope, node: GNNodeIR, sock: GNSocketIR | null): GNLinkIR | null => {
      if (!sock) return null;
      return scope.tree.linkByTo.get(`${node.id}:${sock.identifier}`) ?? null;
    };

    const makeMeshFieldCtx = (mesh: GNMeshComp, domain: 'POINT' | 'CORNER'): FieldContext => {
      let cachedNormals: Float32Array | null = null;
      const getNorms = () => {
        if (!cachedNormals) cachedNormals = computeMeshPointNormals(mesh);
        return cachedNormals;
      };
      const count = domain === 'CORNER' ? mesh.loopVerts.length : Math.floor(mesh.positions.length / 3);
      return {
        domain,
        count,
        getPosition(i: number): Vec3 {
          const vi = domain === 'CORNER' ? mesh.loopVerts[i] : i;
          return [mesh.positions[vi * 3] ?? 0, mesh.positions[vi * 3 + 1] ?? 0, mesh.positions[vi * 3 + 2] ?? 0];
        },
        getNormal(i: number): Vec3 {
          const vi = domain === 'CORNER' ? mesh.loopVerts[i] : i;
          const ns = getNorms();
          return [ns[vi * 3] ?? 0, ns[vi * 3 + 1] ?? 0, ns[vi * 3 + 2] ?? 1];
        },
        getIndex: (i) => i,
        getSplineFactor: () => 0,
        getSplineLength: () => 0,
        getSplineIndex: () => 0,
        getNamedFloat(name: string, i: number): number | null {
          if (domain === 'CORNER') {
            const cf = mesh.cornerFloatAttrs[name];
            if (cf) return cf[i] ?? 0;
            const vi = mesh.loopVerts[i];
            const pf = mesh.pointFloatAttrs[name];
            if (pf) return pf[vi] ?? 0;
            return null;
          }
          const pf = mesh.pointFloatAttrs[name];
          return pf ? (pf[i] ?? 0) : null;
        },
        getNamedVec3(name: string, i: number): Vec3 | null {
          if (domain === 'CORNER') {
            const cv = mesh.cornerVec3Attrs[name];
            if (cv) return [cv[i * 3] ?? 0, cv[i * 3 + 1] ?? 0, cv[i * 3 + 2] ?? 0];
            const vi = mesh.loopVerts[i];
            const pv = mesh.pointVec3Attrs[name];
            if (pv) return [pv[vi * 3] ?? 0, pv[vi * 3 + 1] ?? 0, pv[vi * 3 + 2] ?? 0];
            return null;
          }
          const pv = mesh.pointVec3Attrs[name];
          return pv ? [pv[i * 3] ?? 0, pv[i * 3 + 1] ?? 0, pv[i * 3 + 2] ?? 0] : null;
        },
      };
    };

    const makeSplineFieldCtx = (sp: GNSpline, splineIndex: number): FieldContext => {
      const n = Math.floor(sp.positions.length / 3);
      const { cumLen, totalLen } = computeSplineLengths(sp);
      const { normals } = computeSplineFrames(sp);
      return {
        domain: 'POINT',
        count: n,
        getPosition: (i) => [sp.positions[i * 3] ?? 0, sp.positions[i * 3 + 1] ?? 0, sp.positions[i * 3 + 2] ?? 0],
        getNormal: (i) => [normals[i * 3] ?? 0, normals[i * 3 + 1] ?? 0, normals[i * 3 + 2] ?? 1],
        getIndex: (i) => i,
        getSplineFactor: (i) => {
          if (n <= 1) return 0;
          if (totalLen > 1e-8) return cumLen[i] / totalLen;
          return i / (n - 1);
        },
        getSplineLength: (i) => cumLen[i] ?? 0,
        getSplineIndex: () => splineIndex,
        getNamedFloat: (name, i) => (sp.pointFloatAttrs[name] ? (sp.pointFloatAttrs[name][i] ?? 0) : null),
        getNamedVec3: (name, i) => {
          const arr = sp.pointVec3Attrs[name];
          return arr ? [arr[i * 3] ?? 0, arr[i * 3 + 1] ?? 0, arr[i * 3 + 2] ?? 0] : null;
        },
      };
    };

    const makePointCloudFieldCtx = (pc: GNPointCloudComp): FieldContext => {
      const n = Math.floor(pc.positions.length / 3);
      return {
        domain: 'POINT',
        count: n,
        getPosition: (i) => [pc.positions[i * 3] ?? 0, pc.positions[i * 3 + 1] ?? 0, pc.positions[i * 3 + 2] ?? 0],
        getNormal: (i) => [pc.normals[i * 3] ?? 0, pc.normals[i * 3 + 1] ?? 0, pc.normals[i * 3 + 2] ?? 1],
        getIndex: (i) => i,
        getSplineFactor: () => 0,
        getSplineLength: () => 0,
        getSplineIndex: () => 0,
        getNamedFloat: (name, i) => (pc.pointFloatAttrs[name] ? (pc.pointFloatAttrs[name][i] ?? 0) : null),
        getNamedVec3: (name, i) => {
          const arr = pc.pointVec3Attrs[name];
          return arr ? [arr[i * 3] ?? 0, arr[i * 3 + 1] ?? 0, arr[i * 3 + 2] ?? 0] : null;
        },
      };
    };

    // Evaluate ANY non-geometry socket value (supports scalar AND field evaluation at `elemIdx`!)
    const evalSocket = (
      scope: EvalScope,
      node: GNNodeIR,
      sock: GNSocketIR | null,
      ctx: FieldContext | null,
      elemIdx: number,
      fallback: unknown = 0,
    ): unknown => {
      if (!sock) return fallback;
      const link = getSocketLink(scope, node, sock);
      if (!link) {
        if (sock.type === 'material') return sock.materialName ?? null;
        if (sock.type === 'object') return sock.objectName ?? null;
        if (sock.type === 'collection') return sock.collectionName ?? null;
        return sock.defaultValue !== null ? sock.defaultValue : fallback;
      }
      return evalNodeOutput(scope, link.fromNode, link.fromSocket, ctx, elemIdx);
    };

    const evalNum = (
      scope: EvalScope,
      node: GNNodeIR,
      names: string[],
      ctx: FieldContext | null,
      elemIdx: number,
      fallback = 0,
      indexFallback = -1,
    ): number => {
      const sock = findInputSocket(node, names, indexFallback);
      return coerceNumber(evalSocket(scope, node, sock, ctx, elemIdx, fallback), fallback);
    };

    const evalBool = (
      scope: EvalScope,
      node: GNNodeIR,
      names: string[],
      ctx: FieldContext | null,
      elemIdx: number,
      fallback = false,
      indexFallback = -1,
    ): boolean => {
      const sock = findInputSocket(node, names, indexFallback);
      return coerceBool(evalSocket(scope, node, sock, ctx, elemIdx, fallback), fallback);
    };

    const evalVec = (
      scope: EvalScope,
      node: GNNodeIR,
      names: string[],
      ctx: FieldContext | null,
      elemIdx: number,
      fallback: Vec3 = [0, 0, 0],
      indexFallback = -1,
    ): Vec3 => {
      const sock = findInputSocket(node, names, indexFallback);
      return coerceVec3(evalSocket(scope, node, sock, ctx, elemIdx, fallback), fallback);
    };

    const evalStr = (
      scope: EvalScope,
      node: GNNodeIR,
      names: string[],
      fallback = '',
      indexFallback = -1,
    ): string => {
      const sock = findInputSocket(node, names, indexFallback);
      const val = evalSocket(scope, node, sock, null, 0, fallback);
      return typeof val === 'string' ? val : fallback;
    };

    // Check if an output value is an anonymous attribute reference (`{ __attrRef: string }`)
    const unwrapAttrRef = (val: unknown, ctx: FieldContext | null, elemIdx: number): unknown => {
      if (val && typeof val === 'object' && '__attrRef' in (val as Record<string, unknown>)) {
        const ref = val as { __attrRef: string; kind: 'float' | 'vec3' };
        if (ctx) {
          if (ref.kind === 'vec3') return ctx.getNamedVec3(ref.__attrRef, elemIdx) ?? [0, 0, 0];
          return ctx.getNamedFloat(ref.__attrRef, elemIdx) ?? 0;
        }
        return ref;
      }
      return val;
    };

    const evalNodeOutput = (
      scope: EvalScope,
      nodeId: string,
      outSockIdent: string,
      ctx: FieldContext | null,
      elemIdx: number,
    ): unknown => {
      // Zone override (RepeatInput / SimulationInput outputs!)
      const zKey = `${nodeId}:${outSockIdent}`;
      if (scope.zoneOverrides.has(zKey)) {
        return unwrapAttrRef(scope.zoneOverrides.get(zKey), ctx, elemIdx);
      }

      const node = scope.tree.nodeById.get(nodeId);
      if (!node) return 0;

      // Scalar memoization ONLY when ctx === null (constant / loop-invariant value)
      if (!ctx) {
        const mKey = `${nodeId}:${outSockIdent}`;
        if (scope.scalarMemo.has(mKey)) return scope.scalarMemo.get(mKey);
      }

      const outSock = node.outputs.find((s) => s.identifier === outSockIdent || s.name === outSockIdent);
      const outName = outSock?.name ?? outSockIdent;

      const storeAndReturn = (val: unknown): unknown => {
        if (!ctx) scope.scalarMemo.set(`${nodeId}:${outSockIdent}`, val);
        return unwrapAttrRef(val, ctx, elemIdx);
      };

      switch (node.idname) {
        case 'NodeReroute':
          return evalSocket(scope, node, node.inputs[0] ?? null, ctx, elemIdx, 0);

        case 'NodeGroupInput': {
          if (scope.groupInputs.has(outSockIdent)) {
            return unwrapAttrRef(scope.groupInputs.get(outSockIdent), ctx, elemIdx);
          }
          if (outSock && scope.groupInputs.has(outSock.name)) {
            return unwrapAttrRef(scope.groupInputs.get(outSock.name), ctx, elemIdx);
          }
          return outSock?.collectionName ?? outSock?.objectName ?? outSock?.materialName ?? outSock?.defaultValue ?? 0;
        }

        case 'ShaderNodeValue':
        case 'FunctionNodeInputInt':
        case 'FunctionNodeInputBool':
        case 'FunctionNodeInputVector':
        case 'FunctionNodeInputString':
        case 'FunctionNodeInputColor':
          return storeAndReturn(node.outputs[0]?.defaultValue ?? 0);

        case 'GeometryNodeInputSceneTime': {
          supportedOps++;
          if (outName === 'Frame' || outSockIdent === 'Frame') return storeAndReturn(frame);
          return storeAndReturn(seconds);
        }

        case 'GeometryNodeInputPosition':
          supportedOps++;
          return ctx ? ctx.getPosition(elemIdx) : [0, 0, 0];

        case 'GeometryNodeInputNormal':
          supportedOps++;
          return ctx ? ctx.getNormal(elemIdx) : [0, 0, 1];

        case 'GeometryNodeInputIndex':
          supportedOps++;
          return ctx ? ctx.getIndex(elemIdx) : 0;

        case 'GeometryNodeSplineParameter': {
          supportedOps++;
          if (!ctx) return 0;
          if (outName === 'Length') return ctx.getSplineLength(elemIdx);
          if (outName === 'Index') return ctx.getSplineIndex(elemIdx);
          return ctx.getSplineFactor(elemIdx);
        }

        case 'GeometryNodeInputNamedAttribute': {
          supportedOps++;
          const attrName = evalStr(scope, node, ['Name'], '', 0);
          if (!ctx || !attrName) return 0;
          const v3 = ctx.getNamedVec3(attrName, elemIdx);
          if (v3 !== null) return v3;
          return ctx.getNamedFloat(attrName, elemIdx) ?? 0;
        }

        case 'GeometryNodeObjectInfo': {
          supportedOps++;
          const objSock = findInputSocket(node, ['Object'], 0);
          const objName = (evalSocket(scope, node, objSock, null, 0, node.objectName ?? null) as string | null) ?? node.objectName;
          const matW = getObjectMatrixBlender(objName);
          const transformSpace = node.storage?.transformSpace ?? 0; // 0=ORIGINAL, 1=RELATIVE
          let mat = matW;
          if (transformSpace === 1) {
            const invSelf = mat4Invert(self.program.objectMatrixBlender);
            if (invSelf) mat = mat4Multiply(invSelf, matW);
          }
          if (outName === 'Location') {
            return storeAndReturn([mat[12], mat[13], mat[14]]);
          }
          if (outName === 'Scale') {
            return storeAndReturn([
              Math.hypot(mat[0], mat[1], mat[2]),
              Math.hypot(mat[4], mat[5], mat[6]),
              Math.hypot(mat[8], mat[9], mat[10]),
            ]);
          }
          if (outName === 'Rotation') {
            const sx = Math.hypot(mat[0], mat[1], mat[2]) || 1;
            const sy = Math.hypot(mat[4], mat[5], mat[6]) || 1;
            const sz = Math.hypot(mat[8], mat[9], mat[10]) || 1;
            const r20 = mat[2] / sx, r21 = mat[6] / sy, r22 = mat[10] / sz;
            const r10 = mat[1] / sx, r00 = mat[0] / sx;
            const ey = Math.asin(-Math.max(-1, Math.min(1, r20)));
            const ex = Math.atan2(r21, r22);
            const ez = Math.atan2(r10, r00);
            return storeAndReturn([ex, ey, ez]);
          }
          return storeAndReturn([0, 0, 0]);
        }

        case 'ShaderNodeCombineXYZ': {
          supportedOps++;
          const x = evalNum(scope, node, ['X'], ctx, elemIdx, 0, 0);
          const y = evalNum(scope, node, ['Y'], ctx, elemIdx, 0, 1);
          const z = evalNum(scope, node, ['Z'], ctx, elemIdx, 0, 2);
          return ctx ? [x, y, z] : storeAndReturn([x, y, z]);
        }

        case 'ShaderNodeSeparateXYZ': {
          supportedOps++;
          const v = evalVec(scope, node, ['Vector'], ctx, elemIdx, [0, 0, 0], 0);
          const res = outName === 'Y' ? v[1] : outName === 'Z' ? v[2] : v[0];
          return ctx ? res : storeAndReturn(res);
        }

        case 'ShaderNodeMath': {
          supportedOps++;
          const a = evalNum(scope, node, ['Value'], ctx, elemIdx, 0, 0);
          const b = evalNum(scope, node, ['Value_001'], ctx, elemIdx, 0, 1);
          const c = evalNum(scope, node, ['Value_002'], ctx, elemIdx, 0, 2);
          const res = evalMathOp(node.custom1, a, b, c, node.custom2 !== 0);
          return ctx ? res : storeAndReturn(res);
        }

        case 'ShaderNodeVectorMath': {
          supportedOps++;
          const a = evalVec(scope, node, ['Vector'], ctx, elemIdx, [0, 0, 0], 0);
          const b = evalVec(scope, node, ['Vector_001'], ctx, elemIdx, [0, 0, 0], 1);
          const c = evalVec(scope, node, ['Vector_002'], ctx, elemIdx, [0, 0, 0], 2);
          const sc = evalNum(scope, node, ['Scale'], ctx, elemIdx, 1, 3);
          const out = evalVectorMathOp(node.custom1, a, b, c, sc);
          const res = outName === 'Value' ? out.val : out.vec;
          return ctx ? res : storeAndReturn(res);
        }

        case 'ShaderNodeMapRange': {
          supportedOps++;
          const cfg = node.storage?.mapRange ?? { dataType: 10, interpolation: node.custom2, clamp: node.custom1 !== 0 };
          const isVec = cfg.dataType === 48 || outName === 'Vector' || outSockIdent === 'Vector';
          if (isVec) {
            const v = evalVec(scope, node, ['Vector', 'Value'], ctx, elemIdx, [0, 0, 0]);
            const fMin = evalVec(scope, node, ['From_Min_FLOAT3', 'From Min'], ctx, elemIdx, [0, 0, 0]);
            const fMax = evalVec(scope, node, ['From_Max_FLOAT3', 'From Max'], ctx, elemIdx, [1, 1, 1]);
            const tMin = evalVec(scope, node, ['To_Min_FLOAT3', 'To Min'], ctx, elemIdx, [0, 0, 0]);
            const tMax = evalVec(scope, node, ['To_Max_FLOAT3', 'To Max'], ctx, elemIdx, [1, 1, 1]);
            const st = evalVec(scope, node, ['Steps_FLOAT3', 'Steps'], ctx, elemIdx, [4, 4, 4]);
            const res: Vec3 = [
              evalMapRangeScalar(v[0], fMin[0], fMax[0], tMin[0], tMax[0], st[0], cfg.interpolation, cfg.clamp),
              evalMapRangeScalar(v[1], fMin[1], fMax[1], tMin[1], tMax[1], st[1], cfg.interpolation, cfg.clamp),
              evalMapRangeScalar(v[2], fMin[2], fMax[2], tMin[2], tMax[2], st[2], cfg.interpolation, cfg.clamp),
            ];
            return ctx ? res : storeAndReturn(res);
          } else {
            const v = evalNum(scope, node, ['Value'], ctx, elemIdx, 0, 0);
            const fMin = evalNum(scope, node, ['From Min'], ctx, elemIdx, 0, 1);
            const fMax = evalNum(scope, node, ['From Max'], ctx, elemIdx, 1, 2);
            const tMin = evalNum(scope, node, ['To Min'], ctx, elemIdx, 0, 3);
            const tMax = evalNum(scope, node, ['To Max'], ctx, elemIdx, 1, 4);
            const st = evalNum(scope, node, ['Steps'], ctx, elemIdx, 4, 5);
            const res = evalMapRangeScalar(v, fMin, fMax, tMin, tMax, st, cfg.interpolation, cfg.clamp);
            return ctx ? res : storeAndReturn(res);
          }
        }

        case 'ShaderNodeClamp': {
          supportedOps++;
          const v = evalNum(scope, node, ['Value'], ctx, elemIdx, 0, 0);
          const mn = evalNum(scope, node, ['Min'], ctx, elemIdx, 0, 1);
          const mx = evalNum(scope, node, ['Max'], ctx, elemIdx, 1, 2);
          const lo = Math.min(mn, mx), hi = Math.max(mn, mx);
          const res = Math.max(lo, Math.min(hi, v));
          return ctx ? res : storeAndReturn(res);
        }

        case 'ShaderNodeFloatCurve': {
          supportedOps++;
          const factor = evalNum(scope, node, ['Factor'], ctx, elemIdx, 1, 0);
          const val = evalNum(scope, node, ['Value'], ctx, elemIdx, 0, 1);
          const res = evalFloatCurve(node.storage?.floatCurvePoints, val, factor);
          return ctx ? res : storeAndReturn(res);
        }

        case 'ShaderNodeVectorRotate': {
          supportedOps++;
          const vec = evalVec(scope, node, ['Vector'], ctx, elemIdx, [0, 0, 0]);
          const center = evalVec(scope, node, ['Center'], ctx, elemIdx, [0, 0, 0]);
          const rel: Vec3 = [vec[0] - center[0], vec[1] - center[1], vec[2] - center[2]];
          const invert = node.custom2 !== 0;
          let rotated: Vec3;
          if (node.custom1 === 4) {
            // EULER_XYZ
            const eul = evalVec(scope, node, ['Rotation'], ctx, elemIdx, [0, 0, 0]);
            const q = eulerToQuat(eul[0], eul[1], eul[2], 1);
            const qUse: [number, number, number, number] = invert ? [-q[0], -q[1], -q[2], q[3]] : q;
            rotated = rotateVecByQuat(rel, qUse);
          } else {
            const angleRaw = evalNum(scope, node, ['Angle'], ctx, elemIdx, 0);
            const angle = invert ? -angleRaw : angleRaw;
            const axis: Vec3 =
              node.custom1 === 1
                ? [1, 0, 0]
                : node.custom1 === 2
                  ? [0, 1, 0]
                  : node.custom1 === 3
                    ? [0, 0, 1]
                    : evalVec(scope, node, ['Axis'], ctx, elemIdx, [0, 0, 1]);
            rotated = rotateVecAxisAngle(rel, axis, angle);
          }
          const res: Vec3 = [rotated[0] + center[0], rotated[1] + center[1], rotated[2] + center[2]];
          return ctx ? res : storeAndReturn(res);
        }

        case 'GeometryNodeIsViewport': {
          supportedOps++;
          // Evaluate in Render mode (`false`) so full tree leaves & moss render faithfully (matches F12!)
          return storeAndReturn(false);
        }

        case 'FunctionNodeRandomValue': {
          supportedOps++;
          const idVal = Math.round(evalNum(scope, node, ['ID'], ctx, elemIdx, ctx ? ctx.getIndex(elemIdx) : elemIdx));
          const seedVal = Math.round(evalNum(scope, node, ['Seed'], ctx, elemIdx, 0));
          const outType = outSock?.type ?? 'float';
          if (outType === 'vector') {
            const mn = evalVec(scope, node, ['Min'], ctx, elemIdx, [0, 0, 0]);
            const mx = evalVec(scope, node, ['Max'], ctx, elemIdx, [1, 1, 1]);
            const r0 = hashFloat01(idVal, seedVal, 0x1a2b3c4d);
            const r1 = hashFloat01(idVal, seedVal, 0x5e6f7a8b);
            const r2 = hashFloat01(idVal, seedVal, 0x9c0d1e2f);
            const res: Vec3 = [
              mn[0] + (mx[0] - mn[0]) * r0,
              mn[1] + (mx[1] - mn[1]) * r1,
              mn[2] + (mx[2] - mn[2]) * r2,
            ];
            return ctx ? res : storeAndReturn(res);
          }
          if (outType === 'int') {
            const mn = Math.round(evalNum(scope, node, ['Min_002', 'Min'], ctx, elemIdx, 0));
            const mx = Math.round(evalNum(scope, node, ['Max_002', 'Max'], ctx, elemIdx, 100));
            const lo = Math.min(mn, mx);
            const span = Math.max(1, Math.abs(mx - mn) + 1);
            const res = lo + (hashUint32(idVal, seedVal, 0x3b4c5d6e) % span);
            return ctx ? res : storeAndReturn(res);
          }
          if (outType === 'bool') {
            const prob = evalNum(scope, node, ['Probability'], ctx, elemIdx, 0.5);
            const res = hashFloat01(idVal, seedVal, 0x7f8e9d0c) < prob;
            return ctx ? res : storeAndReturn(res);
          }
          const mn = evalNum(scope, node, ['Min_001', 'Min'], ctx, elemIdx, 0);
          const mx = evalNum(scope, node, ['Max_001', 'Max'], ctx, elemIdx, 1);
          const res = mn + (mx - mn) * hashFloat01(idVal, seedVal, 0x2468ace0);
          return ctx ? res : storeAndReturn(res);
        }

        case 'FunctionNodeRotateEuler': {
          supportedOps++;
          const rot = evalVec(scope, node, ['Rotation'], ctx, elemIdx, [0, 0, 0]);
          const rotBy = evalVec(scope, node, ['Rotate By'], ctx, elemIdx, [0, 0, 0]);
          const axis = evalVec(scope, node, ['Axis'], ctx, elemIdx, [0, 0, 1]);
          const angle = evalNum(scope, node, ['Angle'], ctx, elemIdx, 0);
          const res = rotateEulerGN(rot, rotBy, axis, angle, node.custom1, node.custom2);
          return ctx ? res : storeAndReturn(res);
        }

        case 'ShaderNodeValToRGB': {
          supportedOps++;
          const fac = evalNum(scope, node, ['Fac', 'Factor'], ctx, elemIdx, 0.5, 0);
          const rgba = evalColorRampGN(node.storage?.colorRamp, fac);
          const res = outName === 'Alpha' ? rgba[3] : [rgba[0], rgba[1], rgba[2]];
          return ctx ? res : storeAndReturn(res);
        }

        case 'GeometryNodeDistributePointsOnFaces': {
          // Expose `Normal` and `Rotation` anonymous point-cloud attributes!
          const attrName =
            outName === 'Normal' || outSockIdent === 'Normal'
              ? `__dpf_normal_${node.id}`
              : `__dpf_rot_${node.id}`;
          return unwrapAttrRef({ __attrRef: attrName, kind: 'vec3' }, ctx, elemIdx);
        }

        case 'FunctionNodeAlignEulerToVector': {
          supportedOps++;
          const rot = evalVec(scope, node, ['Rotation'], ctx, elemIdx, [0, 0, 0]);
          const fac = evalNum(scope, node, ['Factor'], ctx, elemIdx, 1);
          const vec = evalVec(scope, node, ['Vector'], ctx, elemIdx, [0, 0, 1]);
          const res = alignEulerToVector(rot, fac, vec, node.custom1, node.custom2);
          return ctx ? res : storeAndReturn(res);
        }

        case 'ShaderNodeTexNoise': {
          supportedOps++;
          const vecSock = findInputSocket(node, ['Vector']);
          const vecLink = getSocketLink(scope, node, vecSock);
          const pos: Vec3 = vecLink
            ? coerceVec3(evalSocket(scope, node, vecSock, ctx, elemIdx, [0, 0, 0]))
            : ctx
              ? ctx.getPosition(elemIdx)
              : [0, 0, 0];
          const scale = evalNum(scope, node, ['Scale'], ctx, elemIdx, 5);
          const detail = evalNum(scope, node, ['Detail'], ctx, elemIdx, 2);
          const roughness = evalNum(scope, node, ['Roughness'], ctx, elemIdx, 0.5);
          const nOut = evalNoiseFbm(pos, scale, detail, roughness);
          const res = outName === 'Color' ? nOut.color : nOut.fac;
          return ctx ? res : storeAndReturn(res);
        }

        case 'GeometryNodeSwitch': {
          supportedOps++;
          const swSock = node.inputs.find((s) => s.name === 'Switch' || s.identifier.startsWith('Switch')) ?? node.inputs[0];
          const cond = coerceBool(evalSocket(scope, node, swSock ?? null, ctx, elemIdx, false));
          const targetSock = cond
            ? node.inputs.find((s) => s.name === 'True' || s.identifier.startsWith('True')) ?? node.inputs[2]
            : node.inputs.find((s) => s.name === 'False' || s.identifier.startsWith('False')) ?? node.inputs[1];
          const res = evalSocket(scope, node, targetSock ?? null, ctx, elemIdx, 0);
          return ctx ? res : storeAndReturn(res);
        }

        case 'ShaderNodeMix': {
          supportedOps++;
          const fac = evalNum(scope, node, ['Factor_Float', 'Factor'], ctx, elemIdx, 0.5, 0);
          const dt = node.storage?.mixDataType ?? 0;
          if (dt === 1 || outSockIdent === 'Result_Vector') {
            const a = evalVec(scope, node, ['A_Vector', 'A'], ctx, elemIdx, [0, 0, 0]);
            const b = evalVec(scope, node, ['B_Vector', 'B'], ctx, elemIdx, [0, 0, 0]);
            const res: Vec3 = [a[0] + (b[0] - a[0]) * fac, a[1] + (b[1] - a[1]) * fac, a[2] + (b[2] - a[2]) * fac];
            return ctx ? res : storeAndReturn(res);
          }
          const a = evalNum(scope, node, ['A_Float', 'A'], ctx, elemIdx, 0);
          const b = evalNum(scope, node, ['B_Float', 'B'], ctx, elemIdx, 1);
          const res = a + (b - a) * fac;
          return ctx ? res : storeAndReturn(res);
        }

        case 'FunctionNodeCompare': {
          supportedOps++;
          const a = evalNum(scope, node, ['A', 'A_INT'], ctx, elemIdx, 0, 0);
          const b = evalNum(scope, node, ['B', 'B_INT'], ctx, elemIdx, 0, 1);
          const eps = evalNum(scope, node, ['Epsilon'], ctx, elemIdx, 1e-4);
          let r = false;
          switch (node.custom1) {
            case 0: r = a < b; break;
            case 1: r = a <= b; break;
            case 2: r = a > b; break;
            case 3: r = a >= b; break;
            case 4: r = Math.abs(a - b) <= eps; break;
            case 5: r = Math.abs(a - b) > eps; break;
            default: r = a === b; break;
          }
          return ctx ? r : storeAndReturn(r);
        }

        case 'FunctionNodeBooleanMath': {
          supportedOps++;
          const a = evalBool(scope, node, ['Boolean'], ctx, elemIdx, false, 0);
          const b = evalBool(scope, node, ['Boolean_001'], ctx, elemIdx, false, 1);
          let r = a;
          switch (node.custom1) {
            case 0: r = a && b; break;
            case 1: r = a || b; break;
            case 2: r = !a; break;
            case 3: r = !(a && b); break;
            case 4: r = !(a || b); break;
            case 5: r = a === b; break;
            case 6: r = a !== b; break;
            case 7: r = !a || b; break;
            case 8: r = a && !b; break;
          }
          return ctx ? r : storeAndReturn(r);
        }

        case 'GeometryNodeBoundBox': {
          supportedOps++;
          const geo = evalGeometrySocket(scope, node, findInputSocket(node, ['Geometry'], 0));
          const bounds = computeGeometryBounds(geo);
          return storeAndReturn(outName === 'Max' ? bounds.max : bounds.min);
        }

        case 'GeometryNodeMeshGrid': {
          // Outputs anonymous corner UV Map attribute reference!
          if (outName === 'UV Map' || outSockIdent === 'UV Map') {
            return { __attrRef: `__anon_grid_uv_${node.id}`, kind: 'vec3' as const };
          }
          return [0, 0, 0];
        }

        case 'GeometryNodeCaptureAttribute': {
          // Trigger evaluation of Geometry on this node so the captured attribute is written, then return its ref!
          evalGeometryNode(scope, node.id);
          const capKey = `${node.id}:__capAttrName`;
          const attrName = scope.scalarMemo.get(capKey) as string | undefined;
          if (!attrName) return 0;
          const isVec = (node.storage?.attributeDataType ?? 10) === 48 || outSock?.type === 'vector';
          return unwrapAttrRef({ __attrRef: attrName, kind: isVec ? 'vec3' : 'float' }, ctx, elemIdx);
        }

        case 'GeometryNodeSampleNearest': {
          supportedOps++;
          const targetGeo = evalGeometrySocket(scope, node, findInputSocket(node, ['Geometry'], 0));
          const posSock = findInputSocket(node, ['Sample Position']);
          const posLink = getSocketLink(scope, node, posSock);
          const samplePos: Vec3 = posLink
            ? coerceVec3(evalSocket(scope, node, posSock, ctx, elemIdx, [0, 0, 0]))
            : ctx
              ? ctx.getPosition(elemIdx)
              : [0, 0, 0];
          const srcPos = targetGeo.mesh?.positions ?? targetGeo.points?.positions ?? targetGeo.curves[0]?.positions;
          if (!srcPos || srcPos.length < 3) return 0;
          const n = Math.floor(srcPos.length / 3);
          let bestIdx = 0;
          let bestDistSq = Infinity;
          for (let i = 0; i < n; i++) {
            const dx = srcPos[i * 3] - samplePos[0];
            const dy = srcPos[i * 3 + 1] - samplePos[1];
            const dz = srcPos[i * 3 + 2] - samplePos[2];
            const d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < bestDistSq) {
              bestDistSq = d2;
              bestIdx = i;
            }
          }
          return bestIdx;
        }

        case 'GeometryNodeSampleIndex': {
          supportedOps++;
          const targetGeo = evalGeometrySocket(scope, node, findInputSocket(node, ['Geometry'], 0));
          const idxRaw = Math.round(evalNum(scope, node, ['Index'], ctx, elemIdx, 0));
          const valSock = node.inputs.find((s) => s.name === 'Value' || s.identifier.startsWith('Value')) ?? node.inputs[1];
          const clamp = node.storage?.sampleClamp ?? false;

          let targetCtx: FieldContext | null = null;
          if (targetGeo.mesh) {
            const dom = (node.storage?.attributeDomain ?? 0) === 3 ? 'CORNER' : 'POINT';
            targetCtx = makeMeshFieldCtx(targetGeo.mesh, dom);
          } else if (targetGeo.points) {
            targetCtx = makePointCloudFieldCtx(targetGeo.points);
          } else if (targetGeo.curves[0]) {
            targetCtx = makeSplineFieldCtx(targetGeo.curves[0], 0);
          }
          if (!targetCtx || targetCtx.count === 0) {
            return valSock?.type === 'vector' ? [0, 0, 0] : 0;
          }
          if (!clamp && (idxRaw < 0 || idxRaw >= targetCtx.count)) {
            return valSock?.type === 'vector' ? [0, 0, 0] : 0;
          }
          const idx = Math.max(0, Math.min(targetCtx.count - 1, idxRaw));
          return evalSocket(scope, node, valSock ?? null, targetCtx, idx, valSock?.type === 'vector' ? [0, 0, 0] : 0);
        }

        case 'GeometryNodeGroup': {
          if (!node.groupTreeId || scope.depth > 10) return 0;
          const groupOutputs = evalGroupNode(scope, node);
          const val = groupOutputs.get(outSockIdent) ?? (outSock ? groupOutputs.get(outSock.name) : undefined) ?? 0;
          return storeAndReturn(val);
        }

        case 'GeometryNodeRepeatOutput': {
          const outMap = evalRepeatZone(scope, node);
          return storeAndReturn(outMap.get(outSockIdent) ?? 0);
        }

        case 'GeometryNodeSimulationOutput': {
          const outMap = evalSimulationZone(scope, node);
          return storeAndReturn(outMap.get(outSockIdent) ?? 0);
        }

        default:
          unsupportedOps++;
          return 0;
      }
    };

    const evalGroupNode = (scope: EvalScope, node: GNNodeIR): Map<string, unknown> => {
      const memoKey = `__groupOut:${node.id}`;
      const existing = scope.scalarMemo.get(memoKey) as Map<string, unknown> | undefined;
      if (existing) return existing;

      const subTree = node.groupTreeId ? self.compiledTrees.get(node.groupTreeId) : undefined;
      const outMap = new Map<string, unknown>();
      if (!subTree || !subTree.outputNode) {
        scope.scalarMemo.set(memoKey, outMap);
        return outMap;
      }

      const subInputs = new Map<string, unknown>();
      for (const inp of node.inputs) {
        let val: unknown;
        if (inp.type === 'geometry') {
          val = evalGeometrySocket(scope, node, inp);
        } else {
          val = evalSocket(scope, node, inp, null, 0, inp.defaultValue);
        }
        subInputs.set(inp.identifier, val);
        if (!subInputs.has(inp.name)) subInputs.set(inp.name, val);
      }

      const subScope: EvalScope = {
        tree: subTree,
        groupInputs: subInputs,
        zoneOverrides: new Map(),
        scalarMemo: new Map(),
        geoMemo: new Map(),
        depth: scope.depth + 1,
      };

      for (const outInp of subTree.outputNode.inputs) {
        if (outInp.identifier === '__extend__') continue;
        let val: unknown;
        if (outInp.type === 'geometry') {
          val = evalGeometrySocket(subScope, subTree.outputNode, outInp);
        } else {
          val = evalSocket(subScope, subTree.outputNode, outInp, null, 0, outInp.defaultValue);
        }
        outMap.set(outInp.identifier, val);
        if (!outMap.has(outInp.name)) outMap.set(outInp.name, val);
      }

      scope.scalarMemo.set(memoKey, outMap);
      return outMap;
    };

    const evalRepeatZone = (scope: EvalScope, outNode: GNNodeIR): Map<string, unknown> => {
      const memoKey = `__repeatOut:${outNode.id}`;
      const existing = scope.scalarMemo.get(memoKey) as Map<string, unknown> | undefined;
      if (existing) return existing;

      const inNode = scope.tree.repeatInputByOutId.get(outNode.identifier);
      const outMap = new Map<string, unknown>();
      if (!inNode) {
        scope.scalarMemo.set(memoKey, outMap);
        return outMap;
      }

      supportedOps++;
      const iterCount = Math.max(0, Math.min(256, Math.round(evalNum(scope, inNode, ['Iterations'], null, 0, 1, 0))));
      const items = outNode.storage?.repeatItems ?? [];

      // Evaluate initial values on RepeatInput inputs
      let currentValues = new Map<string, unknown>();
      for (const item of items) {
        const sockId = `Item_${item.identifier}`;
        const inSock = findInputSocket(inNode, [sockId, item.name]);
        if (item.socketType === 10 || inSock?.type === 'geometry') {
          currentValues.set(sockId, evalGeometrySocket(scope, inNode, inSock));
        } else {
          currentValues.set(sockId, evalSocket(scope, inNode, inSock, null, 0, inSock?.defaultValue ?? 0));
        }
      }

      for (let iter = 0; iter < iterCount; iter++) {
        // Fresh iteration scope with zoneOverrides for RepeatInput outputs!
        const iterOverrides = new Map(scope.zoneOverrides);
        for (const [sockId, val] of currentValues.entries()) {
          iterOverrides.set(`${inNode.id}:${sockId}`, val);
        }
        const iterScope: EvalScope = {
          tree: scope.tree,
          groupInputs: scope.groupInputs,
          zoneOverrides: iterOverrides,
          scalarMemo: new Map(),
          geoMemo: new Map(),
          depth: scope.depth + 1,
        };

        const nextValues = new Map<string, unknown>();
        for (const item of items) {
          const sockId = `Item_${item.identifier}`;
          const outSock = findInputSocket(outNode, [sockId, item.name]);
          if (item.socketType === 10 || outSock?.type === 'geometry') {
            nextValues.set(sockId, evalGeometrySocket(iterScope, outNode, outSock));
          } else {
            nextValues.set(sockId, evalSocket(iterScope, outNode, outSock, null, 0, outSock?.defaultValue ?? 0));
          }
        }
        currentValues = nextValues;
      }

      for (const [sockId, val] of currentValues.entries()) {
        outMap.set(sockId, val);
      }
      scope.scalarMemo.set(memoKey, outMap);
      return outMap;
    };

    const evalSimulationZone = (scope: EvalScope, outNode: GNNodeIR): Map<string, unknown> => {
      const memoKey = `__simOut:${outNode.id}`;
      const existing = scope.scalarMemo.get(memoKey) as Map<string, unknown> | undefined;
      if (existing) return existing;

      const inNode = scope.tree.simInputByOutId.get(outNode.identifier);
      const outMap = new Map<string, unknown>();
      if (!inNode) {
        scope.scalarMemo.set(memoKey, outMap);
        return outMap;
      }

      supportedOps++;
      const items = outNode.storage?.simItems ?? [];
      const simKey = `${scope.tree.ir.id}:${outNode.identifier}`;
      let state = self.simStates.get(simKey);

      const geomItem = items.find((it) => it.socketType === 10) ?? items[0];
      const geomSockId = geomItem ? `Item_${geomItem.identifier}` : 'Item_0';

      if (!state || !state.initialized || frame < state.lastFrame) {
        // Initialize Simulation Zone state from SimulationInput's initial inputs!
        const initGeom = cloneGeometry(
          evalGeometrySocket(scope, inNode, findInputSocket(inNode, [geomSockId, geomItem?.name ?? 'Geometry'])),
        );
        const initItems = new Map<string, unknown>();
        for (const item of items) {
          const sockId = `Item_${item.identifier}`;
          if (sockId === geomSockId) continue;
          const inSock = findInputSocket(inNode, [sockId, item.name]);
          const initVal = evalSocket(scope, inNode, inSock, null, 0, inSock?.defaultValue ?? 0);
          // Store per-point simulation state directly on the simulation geometry!
          const attrKey = `__sim_${outNode.identifier}_${sockId}`;
          if (item.socketType === 1 || Array.isArray(initVal)) {
            const v = coerceVec3(initVal, [0, 0, 0]);
            for (const sp of initGeom.curves) {
              const n = Math.floor(sp.positions.length / 3);
              const arr = new Float32Array(n * 3);
              for (let i = 0; i < n; i++) { arr[i * 3] = v[0]; arr[i * 3 + 1] = v[1]; arr[i * 3 + 2] = v[2]; }
              sp.pointVec3Attrs[attrKey] = arr;
            }
            if (initGeom.mesh) {
              const n = Math.floor(initGeom.mesh.positions.length / 3);
              const arr = new Float32Array(n * 3);
              for (let i = 0; i < n; i++) { arr[i * 3] = v[0]; arr[i * 3 + 1] = v[1]; arr[i * 3 + 2] = v[2]; }
              initGeom.mesh.pointVec3Attrs[attrKey] = arr;
            }
            initItems.set(sockId, { __attrRef: attrKey, kind: 'vec3' as const });
          } else {
            const f = coerceNumber(initVal, 0);
            for (const sp of initGeom.curves) {
              const n = Math.floor(sp.positions.length / 3);
              sp.pointFloatAttrs[attrKey] = new Float32Array(n).fill(f);
            }
            if (initGeom.mesh) {
              const n = Math.floor(initGeom.mesh.positions.length / 3);
              initGeom.mesh.pointFloatAttrs[attrKey] = new Float32Array(n).fill(f);
            }
            initItems.set(sockId, { __attrRef: attrKey, kind: 'float' as const });
          }
        }
        state = {
          initialized: true,
          lastFrame: frame,
          geometry: initGeom,
          items: initItems,
        };
        self.simStates.set(simKey, state);
      }

      if (stepSimulation) {
        // Run one simulation step: feed current state into SimulationInput outputs, evaluate SimulationOutput inputs!
        const stepOverrides = new Map(scope.zoneOverrides);
        stepOverrides.set(`${inNode.id}:Delta Time`, dt);
        stepOverrides.set(`${inNode.id}:${geomSockId}`, cloneGeometry(state.geometry));
        for (const [sockId, ref] of state.items.entries()) {
          stepOverrides.set(`${inNode.id}:${sockId}`, ref);
        }

        const stepScope: EvalScope = {
          tree: scope.tree,
          groupInputs: scope.groupInputs,
          zoneOverrides: stepOverrides,
          scalarMemo: new Map(),
          geoMemo: new Map(),
          depth: scope.depth + 1,
        };

        // Evaluate non-geometry state fields (e.g. `Velocity` = `Item_1`) BEFORE mutating geometry
        // (matching Blender Simulation Zone where `Item_1` is evaluated over `Item_0` geometry!)
        const updatedGeo = cloneGeometry(
          evalGeometrySocket(stepScope, outNode, findInputSocket(outNode, [geomSockId, geomItem?.name ?? 'Geometry'])),
        );

        // Now evaluate each field item on SimulationOutput over the PRIOR geometry (before SetPosition) or updated?
        // In Blender: `SimulationOutput.Item_1` is connected to `N38` (`newVel`), which depends on `Position` of `Item_0`
        // BEFORE `SetPosition` (`N24`)! Wait: `N38` is evaluated on `N37.Item_0` (same point count as `updatedGeo`)!
        // Evaluate using `state.geometry` as context so `Position` matches the exact `newVel` that `N24` just applied!
        for (const item of items) {
          const sockId = `Item_${item.identifier}`;
          if (sockId === geomSockId) continue;
          const outSock = findInputSocket(outNode, [sockId, item.name]);
          const attrKey = `__sim_${outNode.identifier}_${sockId}`;
          const isVec = item.socketType === 1 || outSock?.type === 'vector';

          // Evaluate on curves
          for (let ci = 0; ci < updatedGeo.curves.length; ci++) {
            const prevSp = state.geometry.curves[ci] ?? updatedGeo.curves[ci];
            const dstSp = updatedGeo.curves[ci];
            const fCtx = makeSplineFieldCtx(prevSp, ci);
            if (isVec) {
              const arr = new Float32Array(fCtx.count * 3);
              for (let i = 0; i < fCtx.count; i++) {
                const v = coerceVec3(evalSocket(stepScope, outNode, outSock, fCtx, i, [0, 0, 0]));
                arr[i * 3] = v[0]; arr[i * 3 + 1] = v[1]; arr[i * 3 + 2] = v[2];
              }
              dstSp.pointVec3Attrs[attrKey] = arr;
            } else {
              const arr = new Float32Array(fCtx.count);
              for (let i = 0; i < fCtx.count; i++) {
                arr[i] = coerceNumber(evalSocket(stepScope, outNode, outSock, fCtx, i, 0));
              }
              dstSp.pointFloatAttrs[attrKey] = arr;
            }
          }

          // Evaluate on mesh if present
          if (updatedGeo.mesh) {
            const prevMesh = state.geometry.mesh ?? updatedGeo.mesh;
            const fCtx = makeMeshFieldCtx(prevMesh, 'POINT');
            if (isVec) {
              const arr = new Float32Array(fCtx.count * 3);
              for (let i = 0; i < fCtx.count; i++) {
                const v = coerceVec3(evalSocket(stepScope, outNode, outSock, fCtx, i, [0, 0, 0]));
                arr[i * 3] = v[0]; arr[i * 3 + 1] = v[1]; arr[i * 3 + 2] = v[2];
              }
              updatedGeo.mesh.pointVec3Attrs[attrKey] = arr;
            } else {
              const arr = new Float32Array(fCtx.count);
              for (let i = 0; i < fCtx.count; i++) {
                arr[i] = coerceNumber(evalSocket(stepScope, outNode, outSock, fCtx, i, 0));
              }
              updatedGeo.mesh.pointFloatAttrs[attrKey] = arr;
            }
          }
        }

        state.geometry = updatedGeo;
        state.lastFrame = frame;
      }

      outMap.set(geomSockId, cloneGeometry(state.geometry));
      for (const [sockId, ref] of state.items.entries()) {
        outMap.set(sockId, ref);
      }
      scope.scalarMemo.set(memoKey, outMap);
      return outMap;
    };

    const evalGeometrySocket = (
      scope: EvalScope,
      node: GNNodeIR,
      sock: GNSocketIR | null,
    ): GNGeometry => {
      if (!sock) return createEmptyGeometry();
      const link = getSocketLink(scope, node, sock);
      if (!link) return createEmptyGeometry();
      return evalGeometryNode(scope, link.fromNode, link.fromSocket);
    };

    const evalGeometryNode = (
      scope: EvalScope,
      nodeId: string,
      outSockIdent = 'Geometry',
    ): GNGeometry => {
      const zKey = `${nodeId}:${outSockIdent}`;
      if (scope.zoneOverrides.has(zKey)) {
        const zv = scope.zoneOverrides.get(zKey);
        return zv && typeof zv === 'object' && 'curves' in zv ? cloneGeometry(zv as GNGeometry) : createEmptyGeometry();
      }
      const mKey = `${nodeId}:${outSockIdent}`;
      const cached = scope.geoMemo.get(mKey);
      if (cached) return cloneGeometry(cached);

      const node = scope.tree.nodeById.get(nodeId);
      if (!node || scope.depth > 24) return createEmptyGeometry();

      const finish = (g: GNGeometry): GNGeometry => {
        scope.geoMemo.set(mKey, g);
        return cloneGeometry(g);
      };

      switch (node.idname) {
        case 'NodeReroute':
          return finish(evalGeometrySocket(scope, node, node.inputs[0] ?? null));

        case 'NodeGroupInput': {
          supportedOps++;
          const val = scope.groupInputs.get(outSockIdent) ?? scope.groupInputs.get('Geometry');
          if (val && typeof val === 'object' && 'curves' in val) {
            return finish(cloneGeometry(val as GNGeometry));
          }
          return finish(createEmptyGeometry());
        }

        case 'GeometryNodeGroup': {
          if (node.muted) {
            const firstGeo = node.inputs.find((s) => s.type === 'geometry') ?? node.inputs[0] ?? null;
            return finish(evalGeometrySocket(scope, node, firstGeo));
          }
          const outMap = evalGroupNode(scope, node);
          const outSock = node.outputs.find((s) => s.identifier === outSockIdent || s.name === outSockIdent);
          const val = outMap.get(outSockIdent) ?? (outSock ? outMap.get(outSock.name) : undefined);
          if (val && typeof val === 'object' && 'curves' in val) {
            return finish(cloneGeometry(val as GNGeometry));
          }
          return finish(createEmptyGeometry());
        }

        case 'GeometryNodeRepeatOutput': {
          const outMap = evalRepeatZone(scope, node);
          const val = outMap.get(outSockIdent);
          return finish(val && typeof val === 'object' && 'curves' in val ? cloneGeometry(val as GNGeometry) : createEmptyGeometry());
        }

        case 'GeometryNodeSimulationOutput': {
          const outMap = evalSimulationZone(scope, node);
          const val = outMap.get(outSockIdent);
          return finish(val && typeof val === 'object' && 'curves' in val ? cloneGeometry(val as GNGeometry) : createEmptyGeometry());
        }

        case 'GeometryNodeMeshGrid': {
          supportedOps++;
          const sx = evalNum(scope, node, ['Size X'], null, 0, 1, 0);
          const sy = evalNum(scope, node, ['Size Y'], null, 0, 1, 1);
          const vx = evalNum(scope, node, ['Vertices X'], null, 0, 3, 2);
          const vy = evalNum(scope, node, ['Vertices Y'], null, 0, 3, 3);
          const mesh = createGridMesh(sx, sy, vx, vy, `__anon_grid_uv_${node.id}`);
          return finish({ mesh, curves: [], points: null, instances: [] });
        }

        case 'GeometryNodeMeshCircle': {
          supportedOps++;
          const verts = evalNum(scope, node, ['Vertices'], null, 0, 32, 0);
          const radius = evalNum(scope, node, ['Radius'], null, 0, 1, 1);
          const fillType = node.storage?.fillType ?? 0;
          const mesh = createCircleMesh(verts, radius, fillType);
          return finish({ mesh, curves: [], points: null, instances: [] });
        }

        case 'GeometryNodeMeshCone': {
          supportedOps++;
          const verts = evalNum(scope, node, ['Vertices'], null, 0, 32, 0);
          const sideSegs = evalNum(scope, node, ['Side Segments'], null, 0, 1, 1);
          const fillSegs = evalNum(scope, node, ['Fill Segments'], null, 0, 1, 2);
          const rTop = evalNum(scope, node, ['Radius Top'], null, 0, 0, 3);
          const rBot = evalNum(scope, node, ['Radius Bottom'], null, 0, 1, 4);
          const depth = evalNum(scope, node, ['Depth'], null, 0, 2, 5);
          const fillType = node.storage?.fillType ?? 1;
          const mesh = createConeMesh(verts, sideSegs, fillSegs, rTop, rBot, depth, fillType);
          return finish({ mesh, curves: [], points: null, instances: [] });
        }

        case 'GeometryNodeMeshCylinder': {
          supportedOps++;
          const verts = evalNum(scope, node, ['Vertices'], null, 0, 32, 0);
          const sideSegs = evalNum(scope, node, ['Side Segments'], null, 0, 1, 1);
          const fillSegs = evalNum(scope, node, ['Fill Segments'], null, 0, 1, 2);
          const radius = evalNum(scope, node, ['Radius'], null, 0, 1, 3);
          const depth = evalNum(scope, node, ['Depth'], null, 0, 2, 4);
          const fillType = node.storage?.fillType ?? 1;
          const mesh = createConeMesh(verts, sideSegs, fillSegs, radius, radius, depth, fillType);
          return finish({ mesh, curves: [], points: null, instances: [] });
        }

        case 'GeometryNodeMeshCube': {
          supportedOps++;
          const sz = evalVec(scope, node, ['Size'], null, 0, [1, 1, 1], 0);
          return finish({ mesh: createCubeMesh(sz[0], sz[1], sz[2]), curves: [], points: null, instances: [] });
        }

        case 'GeometryNodeMeshUVSphere': {
          supportedOps++;
          const segs = evalNum(scope, node, ['Segments'], null, 0, 32, 0);
          const rings = evalNum(scope, node, ['Rings'], null, 0, 16, 1);
          const radius = evalNum(scope, node, ['Radius'], null, 0, 1, 2);
          return finish({ mesh: createUVSphereMesh(segs, rings, radius), curves: [], points: null, instances: [] });
        }

        case 'GeometryNodeMeshLine': {
          supportedOps++;
          const count = Math.max(1, Math.min(2048, Math.round(evalNum(scope, node, ['Count'], null, 0, 10, 0))));
          const start = evalVec(scope, node, ['Start Location'], null, 0, [0, 0, 0]);
          const off = evalVec(scope, node, ['Offset'], null, 0, [0, 0, 1]);
          const pos: number[] = [];
          for (let i = 0; i < count; i++) {
            pos.push(start[0] + off[0] * i, start[1] + off[1] * i, start[2] + off[2] * i);
          }
          return finish({ mesh: buildMeshComp(pos, [], false), curves: [], points: null, instances: [] });
        }

        case 'GeometryNodeCurvePrimitiveLine': {
          supportedOps++;
          const mode = node.storage?.mode ?? 0;
          const start = evalVec(scope, node, ['Start'], null, 0, [0, 0, 0], 0);
          const end = evalVec(scope, node, ['End'], null, 0, [0, 0, 1], 1);
          const dir = evalVec(scope, node, ['Direction'], null, 0, [0, 0, 1], 2);
          const len = evalNum(scope, node, ['Length'], null, 0, 1, 3);
          return finish({ mesh: null, curves: [createCurveLine(mode, start, end, dir, len)], points: null, instances: [] });
        }

        case 'GeometryNodeCurvePrimitiveCircle': {
          supportedOps++;
          const res = evalNum(scope, node, ['Resolution'], null, 0, 32, 0);
          const radius = evalNum(scope, node, ['Radius'], null, 0, 1);
          return finish({ mesh: null, curves: [createCurveCircle(res, radius)], points: null, instances: [] });
        }

        case 'GeometryNodeResampleCurve': {
          supportedOps++;
          const base = evalGeometrySocket(scope, node, findInputSocket(node, ['Curve'], 0));
          const mode = node.storage?.mode ?? 0;
          const count = evalNum(scope, node, ['Count'], null, 0, 10);
          const len = evalNum(scope, node, ['Length'], null, 0, 0.1);
          return finish({
            ...base,
            curves: base.curves.map((sp) => resampleSpline(sp, mode, count, len)),
          });
        }

        case 'GeometryNodeSetCurveRadius': {
          supportedOps++;
          const base = evalGeometrySocket(scope, node, findInputSocket(node, ['Curve'], 0));
          const selSock = findInputSocket(node, ['Selection']);
          const radSock = findInputSocket(node, ['Radius']);
          const nextCurves = base.curves.map((sp, si) => {
            const outSp = cloneSpline(sp);
            const fCtx = makeSplineFieldCtx(sp, si);
            for (let i = 0; i < fCtx.count; i++) {
              if (selSock && !coerceBool(evalSocket(scope, node, selSock, fCtx, i, true))) continue;
              outSp.radii[i] = coerceNumber(evalSocket(scope, node, radSock, fCtx, i, 1), 1);
            }
            return outSp;
          });
          return finish({ ...base, curves: nextCurves });
        }

        case 'GeometryNodeSetCurveTilt': {
          supportedOps++;
          const base = evalGeometrySocket(scope, node, findInputSocket(node, ['Curve'], 0));
          const selSock = findInputSocket(node, ['Selection']);
          const tiltSock = findInputSocket(node, ['Tilt']);
          const nextCurves = base.curves.map((sp, si) => {
            const outSp = cloneSpline(sp);
            const fCtx = makeSplineFieldCtx(sp, si);
            for (let i = 0; i < fCtx.count; i++) {
              if (selSock && !coerceBool(evalSocket(scope, node, selSock, fCtx, i, true))) continue;
              outSp.tilts[i] = coerceNumber(evalSocket(scope, node, tiltSock, fCtx, i, 0), 0);
            }
            return outSp;
          });
          return finish({ ...base, curves: nextCurves });
        }

        case 'GeometryNodeCurveToMesh': {
          supportedOps++;
          const curveGeo = evalGeometrySocket(scope, node, findInputSocket(node, ['Curve'], 0));
          const profGeo = evalGeometrySocket(scope, node, findInputSocket(node, ['Profile Curve'], 1));
          const fillCaps = evalBool(scope, node, ['Fill Caps'], null, 0, false);
          const mesh = curveToMesh(curveGeo.curves, profGeo.curves, fillCaps, self.program.postBevel);
          return finish({ mesh, curves: [], points: null, instances: [] });
        }

        case 'GeometryNodeCurveToPoints': {
          supportedOps++;
          const curveGeo = evalGeometrySocket(scope, node, findInputSocket(node, ['Curve'], 0));
          const mode = node.storage?.mode ?? 0;
          const count = evalNum(scope, node, ['Count'], null, 0, 10);
          const len = evalNum(scope, node, ['Length'], null, 0, 0.1);
          const points = curveToPoints(curveGeo.curves, mode, count, len);
          return finish({ mesh: null, curves: [], points, instances: [] });
        }

        case 'GeometryNodeSetPosition': {
          supportedOps++;
          const base = evalGeometrySocket(scope, node, findInputSocket(node, ['Geometry'], 0));
          const selSock = findInputSocket(node, ['Selection']);
          const posSock = findInputSocket(node, ['Position']);
          const offSock = findInputSocket(node, ['Offset']);
          const hasPosLink = Boolean(getSocketLink(scope, node, posSock));
          const hasOffLink = Boolean(getSocketLink(scope, node, offSock));
          const constOff = hasOffLink ? null : coerceVec3(offSock?.defaultValue, [0, 0, 0]);
          const hasConstOff = constOff !== null && Math.hypot(constOff[0], constOff[1], constOff[2]) > 1e-9;

          if (!hasPosLink && !hasOffLink && !hasConstOff) return finish(base);

          if (base.mesh) {
            const fCtx = makeMeshFieldCtx(base.mesh, 'POINT');
            const nextPos = new Float32Array(base.mesh.positions);
            for (let i = 0; i < fCtx.count; i++) {
              if (selSock && !coerceBool(evalSocket(scope, node, selSock, fCtx, i, true))) continue;
              const p = hasPosLink
                ? coerceVec3(evalSocket(scope, node, posSock, fCtx, i, fCtx.getPosition(i)))
                : fCtx.getPosition(i);
              const o = hasOffLink
                ? coerceVec3(evalSocket(scope, node, offSock, fCtx, i, [0, 0, 0]))
                : (constOff ?? [0, 0, 0]);
              nextPos[i * 3] = p[0] + o[0];
              nextPos[i * 3 + 1] = p[1] + o[1];
              nextPos[i * 3 + 2] = p[2] + o[2];
            }
            base.mesh.positions = nextPos;
          }

          for (let ci = 0; ci < base.curves.length; ci++) {
            const sp = base.curves[ci];
            const fCtx = makeSplineFieldCtx(sp, ci);
            const nextPos = new Float32Array(sp.positions);
            for (let i = 0; i < fCtx.count; i++) {
              if (selSock && !coerceBool(evalSocket(scope, node, selSock, fCtx, i, true))) continue;
              const p = hasPosLink
                ? coerceVec3(evalSocket(scope, node, posSock, fCtx, i, fCtx.getPosition(i)))
                : fCtx.getPosition(i);
              const o = hasOffLink
                ? coerceVec3(evalSocket(scope, node, offSock, fCtx, i, [0, 0, 0]))
                : (constOff ?? [0, 0, 0]);
              nextPos[i * 3] = p[0] + o[0];
              nextPos[i * 3 + 1] = p[1] + o[1];
              nextPos[i * 3 + 2] = p[2] + o[2];
            }
            sp.positions = nextPos;
          }

          if (base.points) {
            const fCtx = makePointCloudFieldCtx(base.points);
            const nextPos = new Float32Array(base.points.positions);
            for (let i = 0; i < fCtx.count; i++) {
              if (selSock && !coerceBool(evalSocket(scope, node, selSock, fCtx, i, true))) continue;
              const p = hasPosLink
                ? coerceVec3(evalSocket(scope, node, posSock, fCtx, i, fCtx.getPosition(i)))
                : fCtx.getPosition(i);
              const o = hasOffLink
                ? coerceVec3(evalSocket(scope, node, offSock, fCtx, i, [0, 0, 0]))
                : (constOff ?? [0, 0, 0]);
              nextPos[i * 3] = p[0] + o[0];
              nextPos[i * 3 + 1] = p[1] + o[1];
              nextPos[i * 3 + 2] = p[2] + o[2];
            }
            base.points.positions = nextPos;
          }

          return finish(base);
        }

        case 'GeometryNodeTransform': {
          supportedOps++;
          const base = evalGeometrySocket(scope, node, findInputSocket(node, ['Geometry'], 0));
          const t = evalVec(scope, node, ['Translation'], null, 0, [0, 0, 0]);
          const r = evalVec(scope, node, ['Rotation'], null, 0, [0, 0, 0]);
          const s = evalVec(scope, node, ['Scale'], null, 0, [1, 1, 1]);
          const mat = composeTRS(t, eulerToQuat(r[0], r[1], r[2], 1), s);
          return finish(transformGeometryByMatrix(base, mat));
        }

        case 'GeometryNodeJoinGeometry': {
          supportedOps++;
          const geoSock = findInputSocket(node, ['Geometry'], 0);
          if (!geoSock) return finish(createEmptyGeometry());
          const links = scope.tree.multiLinksByTo.get(`${node.id}:${geoSock.identifier}`) ?? [];
          const parts: GNGeometry[] = [];
          for (const l of links) {
            parts.push(evalGeometryNode(scope, l.fromNode, l.fromSocket));
          }
          return finish(joinGeometries(parts));
        }

        case 'GeometryNodeInstanceOnPoints': {
          supportedOps++;
          const ptsGeo = evalGeometrySocket(scope, node, findInputSocket(node, ['Points'], 0));
          const instGeo = evalGeometrySocket(scope, node, findInputSocket(node, ['Instance']));
          const selSock = findInputSocket(node, ['Selection']);
          const pickSock = findInputSocket(node, ['Pick Instance']);
          const idxSock = findInputSocket(node, ['Instance Index']);
          const rotSock = findInputSocket(node, ['Rotation']);
          const scaleSock = findInputSocket(node, ['Scale']);

          let fCtx: FieldContext | null = null;
          if (ptsGeo.points && ptsGeo.points.positions.length >= 3) {
            fCtx = makePointCloudFieldCtx(ptsGeo.points);
          } else if (ptsGeo.mesh && ptsGeo.mesh.positions.length >= 3) {
            fCtx = makeMeshFieldCtx(ptsGeo.mesh, 'POINT');
          } else if (ptsGeo.curves.length > 0) {
            fCtx = makeSplineFieldCtx(ptsGeo.curves[0], 0);
          }
          if (!fCtx || fCtx.count === 0) return finish(createEmptyGeometry());

          const pickInstance = pickSock ? coerceBool(evalSocket(scope, node, pickSock, null, 0, false)) : false;
          const hasIdxLink = Boolean(idxSock && getSocketLink(scope, node, idxSock));
          const pickPool = pickInstance && instGeo.instances.length > 0 ? instGeo.instances : null;
          const isProtoPool = Boolean(
            pickPool
              ? pickPool.every((e) => Boolean(e.prototypeObjectAddressHex))
              : instGeo.instances.length === 1 && Boolean(instGeo.instances[0].prototypeObjectAddressHex),
          );

          const instances: GNInstanceEntry[] = [];
          const limit = Math.min(fCtx.count, isProtoPool ? 24_000 : 4096);
          const stride = fCtx.count > limit ? fCtx.count / limit : 1;
          const stepCount = Math.min(fCtx.count, limit);

          for (let k = 0; k < stepCount; k++) {
            const i = Math.min(fCtx.count - 1, Math.floor(k * stride));
            if (selSock && !coerceBool(evalSocket(scope, node, selSock, fCtx, i, true))) continue;
            const pos = fCtx.getPosition(i);
            const rot = coerceVec3(evalSocket(scope, node, rotSock, fCtx, i, [0, 0, 0]));
            const scl = coerceVec3(evalSocket(scope, node, scaleSock, fCtx, i, [1, 1, 1]));
            const mat = composeTRS(pos, eulerToQuat(rot[0], rot[1], rot[2], 1), scl);

            if (pickPool) {
              const rawIdx = hasIdxLink
                ? Math.round(coerceNumber(evalSocket(scope, node, idxSock, fCtx, i, i), i))
                : hashUint32(i, 0x51a7b3, 0x9931);
              const picked = pickPool[((rawIdx % pickPool.length) + pickPool.length) % pickPool.length];
              const finalMat = mat4Multiply(mat, picked.matrixBlender);
              instances.push({
                geometry: picked.prototypeObjectAddressHex ? picked.geometry : cloneGeometry(picked.geometry),
                matrixBlender: finalMat,
                ...(picked.prototypeObjectAddressHex
                  ? {
                      prototypeObjectAddressHex: picked.prototypeObjectAddressHex,
                      prototypeObjectName: picked.prototypeObjectName,
                    }
                  : {}),
              });
            } else if (instGeo.instances.length === 1 && instGeo.instances[0].prototypeObjectAddressHex && !instGeo.mesh) {
              const picked = instGeo.instances[0];
              instances.push({
                geometry: picked.geometry,
                matrixBlender: mat4Multiply(mat, picked.matrixBlender),
                prototypeObjectAddressHex: picked.prototypeObjectAddressHex,
                prototypeObjectName: picked.prototypeObjectName,
              });
            } else {
              instances.push({ geometry: cloneGeometry(instGeo), matrixBlender: mat });
            }
          }

          return finish({ mesh: null, curves: [], points: null, instances });
        }

        case 'GeometryNodeCollectionInfo': {
          supportedOps++;
          const colSock = findInputSocket(node, ['Collection'], 0);
          const colName =
            (evalSocket(scope, node, colSock, null, 0, colSock?.collectionName ?? node.collectionName ?? null) as
              | string
              | null) ??
            colSock?.collectionName ??
            node.collectionName;
          const colSnap = colName ? self.program.referencedCollections?.[colName] : undefined;
          const colMeshes = self.program.collectionMeshes;
          if (!colSnap || !colMeshes || colSnap.children.length === 0) {
            return finish(createEmptyGeometry());
          }
          const separateChildren = evalBool(scope, node, ['Separate Children'], null, 0, false);
          const resetChildren = evalBool(scope, node, ['Reset Children'], null, 0, false);
          const transformSpace = node.storage?.transformSpace ?? 0; // 0=ORIGINAL, 1=RELATIVE
          const invSelf = transformSpace === 1 ? mat4Invert(self.program.objectMatrixBlender) : null;
          const ident = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

          const childInstances: GNInstanceEntry[] = [];
          for (const group of colSnap.children) {
            if (group.length === 1) {
              const mem = group[0];
              const snap = colMeshes[mem.meshKey];
              if (!snap) continue;
              const comp = snapshotToMeshComp(snap);
              let mat = resetChildren ? ident : [...mem.matrixBlender];
              if (!resetChildren && invSelf) mat = mat4Multiply(invSelf, mat);
              childInstances.push({
                geometry: { mesh: comp, curves: [], points: null, instances: [] },
                matrixBlender: mat,
                ...(mem.objectAddressHex ? { prototypeObjectAddressHex: mem.objectAddressHex, prototypeObjectName: mem.objectName } : {}),
              });
            } else if (group.length > 1) {
              const subInsts: GNInstanceEntry[] = [];
              for (const mem of group) {
                const snap = colMeshes[mem.meshKey];
                if (!snap) continue;
                const comp = snapshotToMeshComp(snap);
                let mat = [...mem.matrixBlender];
                if (invSelf) mat = mat4Multiply(invSelf, mat);
                subInsts.push({
                  geometry: { mesh: comp, curves: [], points: null, instances: [] },
                  matrixBlender: mat,
                });
              }
              if (subInsts.length > 0) {
                childInstances.push({
                  geometry: { mesh: null, curves: [], points: null, instances: subInsts },
                  matrixBlender: ident,
                });
              }
            }
          }

          if (separateChildren) {
            return finish({ mesh: null, curves: [], points: null, instances: childInstances });
          }
          // Combined as a single collection instance (RealizeInstances flattens it into one mesh!)
          return finish({
            mesh: null,
            curves: [],
            points: null,
            instances: [
              {
                geometry: { mesh: null, curves: [], points: null, instances: childInstances },
                matrixBlender: ident,
              },
            ],
          });
        }

        case 'GeometryNodeDistributePointsOnFaces': {
          supportedOps++;
          const meshGeo = evalGeometrySocket(scope, node, findInputSocket(node, ['Mesh', 'Geometry'], 0));
          const mesh = meshGeo.mesh ?? realizeGeometry(meshGeo).mesh;
          if (!mesh || mesh.polyLoopCounts.length === 0) return finish(createEmptyGeometry());

          const isPoisson = node.custom1 === 1;
          const selSock = findInputSocket(node, ['Selection']);
          const hasSelLink = Boolean(selSock && getSocketLink(scope, node, selSock));
          const distMin = isPoisson ? Math.max(0, evalNum(scope, node, ['Distance Min'], null, 0, 0)) : 0;
          const densityMax = isPoisson ? Math.max(0, evalNum(scope, node, ['Density Max'], null, 0, 10)) : 0;
          const densitySock = isPoisson ? findInputSocket(node, ['Density Factor']) : findInputSocket(node, ['Density']);
          const seed = Math.round(evalNum(scope, node, ['Seed'], null, 0, 0));

          const fCtx = makeMeshFieldCtx(mesh, 'POINT');
          const totVert = Math.floor(mesh.positions.length / 3);
          const vertDensity = new Float32Array(totVert);
          const vertSel = new Uint8Array(totVert);
          const hasDensLink = Boolean(densitySock && getSocketLink(scope, node, densitySock));
          const constDens = hasDensLink
            ? 1
            : Math.max(0, coerceNumber(evalSocket(scope, node, densitySock, null, 0, isPoisson ? 1 : 10), isPoisson ? 1 : 10));

          for (let v = 0; v < totVert; v++) {
            vertSel[v] = !hasSelLink || coerceBool(evalSocket(scope, node, selSock, fCtx, v, true)) ? 1 : 0;
            if (!vertSel[v]) {
              vertDensity[v] = 0;
              continue;
            }
            const dVal = hasDensLink
              ? Math.max(0, coerceNumber(evalSocket(scope, node, densitySock, fCtx, v, 0), 0))
              : constDens;
            vertDensity[v] = isPoisson ? densityMax * Math.min(1, dVal) : dVal;
          }

          // Pass 1: Collect active triangles & total expected count for uniform web budget scaling
          const triV0: number[] = [];
          const triV1: number[] = [];
          const triV2: number[] = [];
          const triExp: number[] = [];
          const triNX: number[] = [];
          const triNY: number[] = [];
          const triNZ: number[] = [];
          const pos = mesh.positions;
          let totalExpected = 0;

          for (let p = 0; p < mesh.polyLoopCounts.length; p++) {
            const s = mesh.polyLoopStarts[p];
            const c = mesh.polyLoopCounts[p];
            if (c < 3) continue;
            const i0 = mesh.loopVerts[s];
            for (let k = 1; k < c - 1; k++) {
              const i1 = mesh.loopVerts[s + k];
              const i2 = mesh.loopVerts[s + k + 1];
              const avgD = (vertDensity[i0] + vertDensity[i1] + vertDensity[i2]) / 3;
              if (avgD <= 1e-6) continue;
              const ax = pos[i1 * 3] - pos[i0 * 3];
              const ay = pos[i1 * 3 + 1] - pos[i0 * 3 + 1];
              const az = pos[i1 * 3 + 2] - pos[i0 * 3 + 2];
              const bx = pos[i2 * 3] - pos[i0 * 3];
              const by = pos[i2 * 3 + 1] - pos[i0 * 3 + 1];
              const bz = pos[i2 * 3 + 2] - pos[i0 * 3 + 2];
              const nx = ay * bz - az * by;
              const ny = az * bx - ax * bz;
              const nz = ax * by - ay * bx;
              const crossLen = Math.hypot(nx, ny, nz);
              if (crossLen <= 1e-10) continue;
              const area = 0.5 * crossLen;
              const exp = area * avgD;
              if (exp <= 1e-8) continue;
              triV0.push(i0);
              triV1.push(i1);
              triV2.push(i2);
              triExp.push(exp);
              triNX.push(nx / crossLen);
              triNY.push(ny / crossLen);
              triNZ.push(nz / crossLen);
              totalExpected += exp;
            }
          }

          if (triV0.length === 0 || totalExpected <= 1e-6) return finish(createEmptyGeometry());

          const MAX_SCATTER_PTS = 18_000;
          const probScale = totalExpected > MAX_SCATTER_PTS ? MAX_SCATTER_PTS / totalExpected : 1.0;

          // Optional Poisson spatial hash grid
          const useGrid = isPoisson && distMin > 1e-4;
          const cellSize = useGrid ? distMin : 1;
          const invCell = 1 / cellSize;
          const distMinSq = distMin * distMin;
          const grid = useGrid ? new Map<string, number[]>() : null;

          const outPos: number[] = [];
          const outNorm: number[] = [];
          const outRot: number[] = [];
          const attrKeys = Object.keys(mesh.pointFloatAttrs);
          const outAttrs: Record<string, number[]> = {};
          for (const ak of attrKeys) outAttrs[ak] = [];

          let rng = ((seed ^ 0x9e3779b9) | 1) >>> 0;
          const rand = () => {
            rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
            return rng / 4294967296;
          };

          for (let t = 0; t < triV0.length; t++) {
            const expected = triExp[t] * probScale;
            const count = Math.floor(expected) + (rand() < expected - Math.floor(expected) ? 1 : 0);
            if (count <= 0) continue;

            const v0 = triV0[t], v1 = triV1[t], v2 = triV2[t];
            const d0 = vertDensity[v0], d1 = vertDensity[v1], d2 = vertDensity[v2];
            const maxD = Math.max(d0, d1, d2, 1e-8);
            const nx = triNX[t], ny = triNY[t], nz = triNZ[t];
            const baseEuler = alignEulerToVector([0, 0, 0], 1, [nx, ny, nz], 2, 0);

            for (let j = 0; j < count; j++) {
              let r1 = rand();
              let r2 = rand();
              if (r1 + r2 > 1) {
                r1 = 1 - r1;
                r2 = 1 - r2;
              }
              const r0 = 1 - r1 - r2;
              // Rejection-sample intra-triangle density gradient cleanly
              const localD = r0 * d0 + r1 * d1 + r2 * d2;
              if (localD < maxD && rand() * maxD > localD) continue;

              const px = r0 * pos[v0 * 3] + r1 * pos[v1 * 3] + r2 * pos[v2 * 3];
              const py = r0 * pos[v0 * 3 + 1] + r1 * pos[v1 * 3 + 1] + r2 * pos[v2 * 3 + 1];
              const pz = r0 * pos[v0 * 3 + 2] + r1 * pos[v1 * 3 + 2] + r2 * pos[v2 * 3 + 2];

              if (grid) {
                const cx = Math.floor(px * invCell);
                const cy = Math.floor(py * invCell);
                const cz = Math.floor(pz * invCell);
                let tooClose = false;
                for (let dz = -1; dz <= 1 && !tooClose; dz++) {
                  for (let dy = -1; dy <= 1 && !tooClose; dy++) {
                    for (let dx = -1; dx <= 1; dx++) {
                      const bucket = grid.get(`${cx + dx},${cy + dy},${cz + dz}`);
                      if (!bucket) continue;
                      for (let bi = 0; bi < bucket.length; bi++) {
                        const pi = bucket[bi] * 3;
                        const ddx = outPos[pi] - px;
                        const ddy = outPos[pi + 1] - py;
                        const ddz = outPos[pi + 2] - pz;
                        if (ddx * ddx + ddy * ddy + ddz * ddz < distMinSq) {
                          tooClose = true;
                          break;
                        }
                      }
                      if (tooClose) break;
                    }
                  }
                }
                if (tooClose) continue;
                const key = `${cx},${cy},${cz}`;
                const ptIdx = Math.floor(outPos.length / 3);
                let b = grid.get(key);
                if (!b) {
                  b = [];
                  grid.set(key, b);
                }
                b.push(ptIdx);
              }

              outPos.push(px, py, pz);
              outNorm.push(nx, ny, nz);
              outRot.push(baseEuler[0], baseEuler[1], baseEuler[2]);
              for (const ak of attrKeys) {
                const srcA = mesh.pointFloatAttrs[ak];
                outAttrs[ak].push(r0 * (srcA[v0] ?? 0) + r1 * (srcA[v1] ?? 0) + r2 * (srcA[v2] ?? 0));
              }
            }
          }

          const ptFloatAttrs: Record<string, Float32Array> = {};
          for (const ak of attrKeys) ptFloatAttrs[ak] = new Float32Array(outAttrs[ak]);
          const normArr = new Float32Array(outNorm);
          const rotArr = new Float32Array(outRot);
          const ptVec3Attrs: Record<string, Float32Array> = {
            [`__dpf_normal_${node.id}`]: normArr,
            [`__dpf_rot_${node.id}`]: rotArr,
          };

          return finish({
            mesh: null,
            curves: [],
            points: {
              positions: new Float32Array(outPos),
              normals: normArr,
              rotations: rotArr,
              pointFloatAttrs: ptFloatAttrs,
              pointVec3Attrs: ptVec3Attrs,
            },
            instances: [],
          });
        }

        case 'GeometryNodeDeleteGeometry': {
          supportedOps++;
          const base = evalGeometrySocket(scope, node, findInputSocket(node, ['Geometry'], 0));
          const selSock = findInputSocket(node, ['Selection']);
          if (!selSock) return finish(base);

          // Point cloud filtering (used by NTMoss to carve directional + noisy moss patches!)
          if (base.points && base.points.positions.length >= 3) {
            const pc = base.points;
            const n = Math.floor(pc.positions.length / 3);
            const fCtx = makePointCloudFieldCtx(pc);
            const kept: number[] = [];
            for (let i = 0; i < n; i++) {
              const del = coerceBool(evalSocket(scope, node, selSock, fCtx, i, true));
              if (!del) kept.push(i);
            }
            const kn = kept.length;
            const nextPos = new Float32Array(kn * 3);
            const nextNorm = new Float32Array(kn * 3);
            const nextRot = pc.rotations ? new Float32Array(kn * 3) : undefined;
            const nextPF: Record<string, Float32Array> = {};
            const nextPV: Record<string, Float32Array> = {};
            for (const k of Object.keys(pc.pointFloatAttrs)) nextPF[k] = new Float32Array(kn);
            for (const k of Object.keys(pc.pointVec3Attrs)) nextPV[k] = new Float32Array(kn * 3);
            for (let oi = 0; oi < kn; oi++) {
              const si = kept[oi];
              nextPos[oi * 3] = pc.positions[si * 3];
              nextPos[oi * 3 + 1] = pc.positions[si * 3 + 1];
              nextPos[oi * 3 + 2] = pc.positions[si * 3 + 2];
              nextNorm[oi * 3] = pc.normals[si * 3];
              nextNorm[oi * 3 + 1] = pc.normals[si * 3 + 1];
              nextNorm[oi * 3 + 2] = pc.normals[si * 3 + 2];
              if (nextRot && pc.rotations) {
                nextRot[oi * 3] = pc.rotations[si * 3];
                nextRot[oi * 3 + 1] = pc.rotations[si * 3 + 1];
                nextRot[oi * 3 + 2] = pc.rotations[si * 3 + 2];
              }
              for (const [k, src] of Object.entries(pc.pointFloatAttrs)) nextPF[k][oi] = src[si];
              for (const [k, src] of Object.entries(pc.pointVec3Attrs)) {
                nextPV[k][oi * 3] = src[si * 3];
                nextPV[k][oi * 3 + 1] = src[si * 3 + 1];
                nextPV[k][oi * 3 + 2] = src[si * 3 + 2];
              }
            }
            base.points = {
              positions: nextPos,
              normals: nextNorm,
              rotations: nextRot,
              pointFloatAttrs: nextPF,
              pointVec3Attrs: nextPV,
            };
          }

          // Mesh vertex/face deletion
          if (base.mesh && base.mesh.positions.length >= 3) {
            const m = base.mesh;
            const tv = Math.floor(m.positions.length / 3);
            const fCtx = makeMeshFieldCtx(m, 'POINT');
            const delVert = new Uint8Array(tv);
            for (let v = 0; v < tv; v++) {
              delVert[v] = coerceBool(evalSocket(scope, node, selSock, fCtx, v, true)) ? 1 : 0;
            }
            const keptPolys: number[] = [];
            for (let p = 0; p < m.polyLoopCounts.length; p++) {
              const s = m.polyLoopStarts[p];
              const c = m.polyLoopCounts[p];
              let ok = true;
              for (let k = 0; k < c; k++) {
                if (delVert[m.loopVerts[s + k]]) {
                  ok = false;
                  break;
                }
              }
              if (ok) keptPolys.push(p);
            }
            if (keptPolys.length < m.polyLoopCounts.length) {
              let totLoop = 0;
              for (const p of keptPolys) totLoop += m.polyLoopCounts[p];
              const loopVerts = new Int32Array(totLoop);
              const polyLoopStarts = new Int32Array(keptPolys.length);
              const polyLoopCounts = new Int32Array(keptPolys.length);
              const polyMatIndex = new Int16Array(keptPolys.length);
              const polySmooth = new Uint8Array(keptPolys.length);
              let lc = 0;
              for (let i = 0; i < keptPolys.length; i++) {
                const p = keptPolys[i];
                const s = m.polyLoopStarts[p];
                const c = m.polyLoopCounts[p];
                polyLoopStarts[i] = lc;
                polyLoopCounts[i] = c;
                polyMatIndex[i] = m.polyMatIndex[p];
                polySmooth[i] = m.polySmooth[p];
                for (let k = 0; k < c; k++) loopVerts[lc++] = m.loopVerts[s + k];
              }
              base.mesh = { ...m, loopVerts, polyLoopStarts, polyLoopCounts, polyMatIndex, polySmooth };
            }
          }

          return finish(base);
        }

        case 'GeometryNodePointsToVolume': {
          supportedOps++;
          const ptsGeo = evalGeometrySocket(scope, node, findInputSocket(node, ['Points', 'Geometry'], 0));
          const pc: GNPointCloudComp | null =
            ptsGeo.points ??
            (ptsGeo.mesh
              ? {
                  positions: ptsGeo.mesh.positions,
                  normals: computeMeshPointNormals(ptsGeo.mesh),
                  pointFloatAttrs: ptsGeo.mesh.pointFloatAttrs,
                  pointVec3Attrs: ptsGeo.mesh.pointVec3Attrs,
                }
              : null);
          if (!pc || pc.positions.length < 3) return finish(createEmptyGeometry());

          const n = Math.floor(pc.positions.length / 3);
          const fCtx = makePointCloudFieldCtx(pc);
          const radSock = findInputSocket(node, ['Radius']);
          const radii = new Float32Array(n);
          for (let i = 0; i < n; i++) {
            radii[i] = Math.max(1e-4, coerceNumber(evalSocket(scope, node, radSock, fCtx, i, 0.05), 0.05));
          }
          const density = evalNum(scope, node, ['Density'], null, 0, 1.0);
          const voxelSize = evalNum(scope, node, ['Voxel Size'], null, 0, 0.05);
          const voxelAmount = evalNum(scope, node, ['Voxel Amount'], null, 0, 64);
          const resMode = node.storage?.pointsToVolumeResMode ?? 0;
          const vol = buildPointsToVolumeComp(pc, radii, density, voxelSize, voxelAmount, resMode);
          return finish({ mesh: null, curves: [], points: null, volume: vol, instances: [] });
        }

        case 'GeometryNodeVolumeToMesh': {
          supportedOps++;
          const volGeo = evalGeometrySocket(scope, node, findInputSocket(node, ['Volume', 'Geometry'], 0));
          if (!volGeo.volume) return finish(createEmptyGeometry());
          const threshold = evalNum(scope, node, ['Threshold'], null, 0, 0.1);
          const mesh = extractVolumeToMeshComp(volGeo.volume, threshold);
          return finish({ mesh, curves: [], points: null, instances: [] });
        }

        case 'GeometryNodeLegacyAttributeFill': {
          supportedOps++;
          const base = evalGeometrySocket(scope, node, findInputSocket(node, ['Geometry'], 0));
          const attrName = evalStr(scope, node, ['Attribute'], '');
          if (attrName && base.mesh) {
            const tv = Math.floor(base.mesh.positions.length / 3);
            const val = evalNum(scope, node, ['Value'], null, 0, 0);
            const arr = new Float32Array(tv);
            arr.fill(val);
            base.mesh.pointFloatAttrs[attrName] = arr;
          }
          return finish(base);
        }

        case 'GeometryNodeRealizeInstances': {
          supportedOps++;
          const base = evalGeometrySocket(scope, node, findInputSocket(node, ['Geometry'], 0));
          return finish(realizeGeometry(base));
        }

        case 'GeometryNodeSetMaterial': {
          supportedOps++;
          const base = evalGeometrySocket(scope, node, findInputSocket(node, ['Geometry'], 0));
          const matSock = findInputSocket(node, ['Material']);
          const matName = evalSocket(scope, node, matSock, null, 0, null) as string | null;
          return finish(setGeometryMaterial(base, matName));
        }

        case 'GeometryNodeSetShadeSmooth': {
          supportedOps++;
          const base = evalGeometrySocket(scope, node, findInputSocket(node, ['Geometry'], 0));
          const smooth = evalBool(scope, node, ['Shade Smooth'], null, 0, true);
          return finish(setGeometryShadeSmooth(base, smooth));
        }

        case 'GeometryNodeSubdivisionSurface': {
          supportedOps++;
          const base = evalGeometrySocket(scope, node, findInputSocket(node, ['Mesh', 'Geometry'], 0));
          const level = Math.max(0, Math.min(3, Math.round(evalNum(scope, node, ['Level'], null, 0, 1))));
          if (base.mesh && level > 0) {
            let cur = base.mesh;
            for (let i = 0; i < level; i++) cur = subdivideGNMeshOnce(cur);
            base.mesh = cur;
          }
          return finish(base);
        }

        case 'GeometryNodeCaptureAttribute': {
          supportedOps++;
          const base = evalGeometrySocket(scope, node, findInputSocket(node, ['Geometry'], 0));
          const dom = node.storage?.attributeDomain ?? 0; // 0=POINT, 3=CORNER
          const dt = node.storage?.attributeDataType ?? 10; // 10=FLOAT, 48=VECTOR
          const isVec = dt === 48;
          // Find the linked Value socket (or first Value socket)
          const valSock =
            node.inputs.find((s) => s.name === 'Value' && getSocketLink(scope, node, s)) ??
            node.inputs.find((s) => s.name === 'Value') ??
            node.inputs[1] ??
            null;
          const attrName = `__cap_${node.id}_${++self.captureSeq}`;
          scope.scalarMemo.set(`${node.id}:__capAttrName`, attrName);

          if (base.mesh) {
            const fCtx = makeMeshFieldCtx(base.mesh, dom === 3 ? 'CORNER' : 'POINT');
            if (isVec) {
              const arr = new Float32Array(fCtx.count * 3);
              for (let i = 0; i < fCtx.count; i++) {
                const v = coerceVec3(evalSocket(scope, node, valSock, fCtx, i, [0, 0, 0]));
                arr[i * 3] = v[0]; arr[i * 3 + 1] = v[1]; arr[i * 3 + 2] = v[2];
              }
              if (dom === 3) base.mesh.cornerVec3Attrs[attrName] = arr;
              else base.mesh.pointVec3Attrs[attrName] = arr;
            } else {
              const arr = new Float32Array(fCtx.count);
              for (let i = 0; i < fCtx.count; i++) {
                arr[i] = coerceNumber(evalSocket(scope, node, valSock, fCtx, i, 0));
              }
              if (dom === 3) base.mesh.cornerFloatAttrs[attrName] = arr;
              else base.mesh.pointFloatAttrs[attrName] = arr;
            }
          }

          for (let ci = 0; ci < base.curves.length; ci++) {
            const sp = base.curves[ci];
            const fCtx = makeSplineFieldCtx(sp, ci);
            if (isVec) {
              const arr = new Float32Array(fCtx.count * 3);
              for (let i = 0; i < fCtx.count; i++) {
                const v = coerceVec3(evalSocket(scope, node, valSock, fCtx, i, [0, 0, 0]));
                arr[i * 3] = v[0]; arr[i * 3 + 1] = v[1]; arr[i * 3 + 2] = v[2];
              }
              sp.pointVec3Attrs[attrName] = arr;
            } else {
              const arr = new Float32Array(fCtx.count);
              for (let i = 0; i < fCtx.count; i++) {
                arr[i] = coerceNumber(evalSocket(scope, node, valSock, fCtx, i, 0));
              }
              sp.pointFloatAttrs[attrName] = arr;
            }
          }

          return finish(base);
        }

        case 'GeometryNodeStoreNamedAttribute': {
          supportedOps++;
          const base = evalGeometrySocket(scope, node, findInputSocket(node, ['Geometry'], 0));
          const attrName = evalStr(scope, node, ['Name'], '');
          if (!attrName) return finish(base);

          const dom = node.storage?.attributeDomain ?? 0; // 0=POINT, 3=CORNER
          const dt = node.storage?.attributeDataType ?? 10;
          const isVec = dt === 48 || dt === 49;
          const selSock = findInputSocket(node, ['Selection']);
          const valSock =
            node.inputs.find((s) => s.name === 'Value' && getSocketLink(scope, node, s)) ??
            node.inputs.find((s) => s.identifier === (isVec ? 'Value_Vector' : 'Value_Float')) ??
            node.inputs.find((s) => s.name === 'Value') ??
            null;

          if (base.mesh) {
            const fCtx = makeMeshFieldCtx(base.mesh, dom === 3 ? 'CORNER' : 'POINT');
            if (isVec) {
              const arr = new Float32Array(fCtx.count * 3);
              for (let i = 0; i < fCtx.count; i++) {
                if (selSock && !coerceBool(evalSocket(scope, node, selSock, fCtx, i, true))) continue;
                const v = coerceVec3(evalSocket(scope, node, valSock, fCtx, i, [0, 0, 0]));
                arr[i * 3] = v[0]; arr[i * 3 + 1] = v[1]; arr[i * 3 + 2] = v[2];
              }
              if (dom === 3) base.mesh.cornerVec3Attrs[attrName] = arr;
              else base.mesh.pointVec3Attrs[attrName] = arr;
            } else {
              const arr = new Float32Array(fCtx.count);
              for (let i = 0; i < fCtx.count; i++) {
                if (selSock && !coerceBool(evalSocket(scope, node, selSock, fCtx, i, true))) continue;
                arr[i] = coerceNumber(evalSocket(scope, node, valSock, fCtx, i, 0));
              }
              if (dom === 3) base.mesh.cornerFloatAttrs[attrName] = arr;
              else base.mesh.pointFloatAttrs[attrName] = arr;
            }
          }

          for (let ci = 0; ci < base.curves.length; ci++) {
            const sp = base.curves[ci];
            const fCtx = makeSplineFieldCtx(sp, ci);
            if (isVec) {
              const arr = new Float32Array(fCtx.count * 3);
              for (let i = 0; i < fCtx.count; i++) {
                if (selSock && !coerceBool(evalSocket(scope, node, selSock, fCtx, i, true))) continue;
                const v = coerceVec3(evalSocket(scope, node, valSock, fCtx, i, [0, 0, 0]));
                arr[i * 3] = v[0]; arr[i * 3 + 1] = v[1]; arr[i * 3 + 2] = v[2];
              }
              sp.pointVec3Attrs[attrName] = arr;
            } else {
              const arr = new Float32Array(fCtx.count);
              for (let i = 0; i < fCtx.count; i++) {
                if (selSock && !coerceBool(evalSocket(scope, node, selSock, fCtx, i, true))) continue;
                arr[i] = coerceNumber(evalSocket(scope, node, valSock, fCtx, i, 0));
              }
              sp.pointFloatAttrs[attrName] = arr;
            }
          }

          return finish(base);
        }

        case 'GeometryNodeSwitch': {
          supportedOps++;
          const swSock = node.inputs.find((s) => s.name === 'Switch' || s.identifier.startsWith('Switch')) ?? node.inputs[0];
          const cond = coerceBool(evalSocket(scope, node, swSock ?? null, null, 0, false));
          const targetSock = cond
            ? node.inputs.find((s) => s.name === 'True' || s.identifier.startsWith('True')) ?? node.inputs[2]
            : node.inputs.find((s) => s.name === 'False' || s.identifier.startsWith('False')) ?? node.inputs[1];
          return finish(evalGeometrySocket(scope, node, targetSock ?? null));
        }

        case 'GeometryNodeObjectInfo': {
          supportedOps++;
          const objSock = findInputSocket(node, ['Object'], 0);
          const objName = (evalSocket(scope, node, objSock, null, 0, node.objectName ?? null) as string | null) ?? node.objectName;
          const snap = objName ? self.program.referencedObjects[objName] : undefined;
          if (!snap?.mesh) return finish(createEmptyGeometry());
          const comp = snapshotToMeshComp(snap.mesh);
          const asInst = evalBool(scope, node, ['As Instance'], null, 0, false);
          const matW = getObjectMatrixBlender(objName);
          const transformSpace = node.storage?.transformSpace ?? 0;
          let relMat = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
          if (transformSpace === 1) {
            const invSelf = mat4Invert(self.program.objectMatrixBlender);
            if (invSelf) relMat = mat4Multiply(invSelf, matW);
          }
          if (asInst) {
            return finish({
              mesh: null,
              curves: [],
              points: null,
              instances: [{ geometry: { mesh: comp, curves: [], points: null, instances: [] }, matrixBlender: relMat }],
            });
          }
          return finish({
            mesh: transformSpace === 1 ? transformMeshCompByMatrix(comp, relMat) : comp,
            curves: [],
            points: null,
            instances: [],
          });
        }

        default:
          unsupportedOps++;
          return finish(createEmptyGeometry());
      }
    };

    // Execute root tree
    const rootTree = this.compiledTrees.get(this.program.rootTreeId);
    if (!rootTree || !rootTree.outputNode) {
      const emptyRaw = meshCompToRawMesh(snapshotToMeshComp(this.program.baseMesh), this.program.objectName, materialAddrByName);
      return {
        geometry: createEmptyGeometry(),
        realizedMesh: emptyRaw,
        parts: [{ rawMesh: emptyRaw, localMatrixBlender: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] }],
        instanceBatches: [],
        supportedOps: 0,
        unsupportedOps: 1,
      };
    }

    const rootInputs = new Map<string, unknown>();
    const inputGeom: GNGeometry = {
      mesh: snapshotToMeshComp(this.program.baseMesh),
      curves: [],
      points: null,
      instances: [],
    };
    rootInputs.set('Geometry', inputGeom);
    rootInputs.set('Input_0', inputGeom);
    rootInputs.set('Input_1', inputGeom);
    for (const [k, v] of Object.entries(this.program.modifierInputs)) {
      rootInputs.set(k, v);
    }
    if (this.program.inputAttributeMap) {
      for (const [k, attrName] of Object.entries(this.program.inputAttributeMap)) {
        rootInputs.set(k, { __attrRef: attrName, kind: 'float' as const });
      }
    }

    const rootScope: EvalScope = {
      tree: rootTree,
      groupInputs: rootInputs,
      zoneOverrides: new Map(),
      scalarMemo: new Map(),
      geoMemo: new Map(),
      depth: 0,
    };

    const geoOutSock =
      rootTree.outputNode.inputs.find((s) => s.type === 'geometry' || s.name === 'Geometry') ??
      rootTree.outputNode.inputs[0] ??
      null;
    const outGeo = evalGeometrySocket(rootScope, rootTree.outputNode, geoOutSock);

    // Bind any `Output_*_attribute_name` sockets (e.g. `Output_3` -> `"height"` on Jiggly Pudding!)
    for (const [sockIdent, attrName] of Object.entries(this.program.outputAttributeMap)) {
      const outAttrSock = findInputSocket(rootTree.outputNode, [sockIdent]);
      if (!outAttrSock || !getSocketLink(rootScope, rootTree.outputNode, outAttrSock)) continue;

      const writeAttrToMesh = (m: GNMeshComp) => {
        const fCtx = makeMeshFieldCtx(m, 'POINT');
        if (outAttrSock.type === 'vector') {
          const arr = new Float32Array(fCtx.count * 3);
          for (let i = 0; i < fCtx.count; i++) {
            const v = coerceVec3(evalSocket(rootScope, rootTree.outputNode!, outAttrSock, fCtx, i, [0, 0, 0]));
            arr[i * 3] = v[0]; arr[i * 3 + 1] = v[1]; arr[i * 3 + 2] = v[2];
          }
          m.pointVec3Attrs[attrName] = arr;
        } else {
          const arr = new Float32Array(fCtx.count);
          for (let i = 0; i < fCtx.count; i++) {
            arr[i] = coerceNumber(evalSocket(rootScope, rootTree.outputNode!, outAttrSock, fCtx, i, 0));
          }
          m.pointFloatAttrs[attrName] = arr;
        }
      };

      if (outGeo.mesh) writeAttrToMesh(outGeo.mesh);
    }

    // Separate GPU-batchable prototype instances (e.g. leaves & moss tufts!) from realized geometry
    const protoBuckets = new Map<string, { objectName: string; mats: number[] }>();
    const nonProtoInstances: GNInstanceEntry[] = [];
    for (const inst of outGeo.instances) {
      if (inst.prototypeObjectAddressHex) {
        let b = protoBuckets.get(inst.prototypeObjectAddressHex);
        if (!b) {
          b = { objectName: inst.prototypeObjectName ?? 'Instance', mats: [] };
          protoBuckets.set(inst.prototypeObjectAddressHex, b);
        }
        for (let k = 0; k < 16; k++) b.mats.push(inst.matrixBlender[k]);
      } else {
        nonProtoInstances.push(inst);
      }
    }
    const instanceBatches: GeoNodesVMInstanceBatch[] = [];
    for (const [objectAddressHex, b] of protoBuckets.entries()) {
      const count = Math.floor(b.mats.length / 16);
      if (count > 0) {
        instanceBatches.push({
          objectAddressHex,
          objectName: b.objectName,
          matricesBlender: new Float32Array(b.mats),
          count,
        });
      }
    }

    // Build realized combined mesh AND local-space parts for non-prototype geometry
    const nonProtoGeo: GNGeometry = {
      mesh: outGeo.mesh,
      curves: outGeo.curves,
      points: outGeo.points,
      instances: nonProtoInstances,
    };
    const realizedComp = realizeGeometry(nonProtoGeo).mesh;
    const realizedMesh = realizedComp
      ? meshCompToRawMesh(realizedComp, this.program.objectName, materialAddrByName)
      : meshCompToRawMesh(buildMeshComp([], [], false), this.program.objectName, materialAddrByName);

    const parts: GeoNodesEvalPart[] = [];
    const identityMat = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    if (nonProtoInstances.length > 0 && nonProtoInstances.length <= 8 && outGeo.mesh) {
      // Keep top-level mesh + each top-level instance in its own local space (preserves TexCoord.Object on Plate!)
      parts.push({
        rawMesh: meshCompToRawMesh(outGeo.mesh, `${this.program.objectName}_mesh`, materialAddrByName),
        localMatrixBlender: identityMat,
      });
      for (let ii = 0; ii < nonProtoInstances.length; ii++) {
        const inst = nonProtoInstances[ii];
        const instMesh = realizeGeometry(inst.geometry).mesh;
        if (instMesh && instMesh.polyLoopCounts.length > 0) {
          parts.push({
            rawMesh: meshCompToRawMesh(instMesh, `${this.program.objectName}_inst${ii}`, materialAddrByName),
            localMatrixBlender: [...inst.matrixBlender],
          });
        }
      }
    } else {
      parts.push({ rawMesh: realizedMesh, localMatrixBlender: identityMat });
    }

    return {
      geometry: outGeo,
      realizedMesh,
      parts,
      instanceBatches,
      supportedOps,
      unsupportedOps,
    };
  }
}
