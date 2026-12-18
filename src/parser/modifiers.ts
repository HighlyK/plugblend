import {
  blenderMatrixToGltf,
  composeTRS,
  eulerToQuat,
  mat4Invert,
  mat4Multiply,
} from '../utils/math.js';
import { readBlockStruct, readPointerStruct, type StructReader } from './sdna.js';
import type {
  BlendFile,
  BlendObjectData,
  BlendWarning,
  GeoNodesInstanceBatch,
  RawMeshData,
} from '../core/types.js';
import type { EditableMeshGeometry, EditableMeshPolygon } from '../extensions/ModifierEvaluator.js';
import { defaultExtensionRegistry, type PlugBlendExtensionRegistry } from '../extensions/registry.js';

function rawMeshToEditable(mesh: RawMeshData): EditableMeshGeometry {
  const polygons: EditableMeshPolygon[] = [];
  for (let p = 0; p < mesh.totPoly; p++) {
    const start = mesh.polyLoopStarts[p];
    const count = mesh.polyLoopCounts[p];
    const verts: number[] = [];
    const uvs: [number, number][] = [];
    for (let k = 0; k < count; k++) {
      const l = start + k;
      verts.push(mesh.loopVerts[l]);
      if (mesh.loopUVsBlender) {
        uvs.push([mesh.loopUVsBlender[l * 2], mesh.loopUVsBlender[l * 2 + 1]]);
      }
    }
    polygons.push({
      verts,
      uvs,
      materialIndex: mesh.polyMatIndex[p],
      smooth: mesh.polySmooth[p] !== 0,
    });
  }
  return {
    positions: Array.from(mesh.positionsBlender),
    polygons,
    hasUV: mesh.loopUVsBlender !== null,
  };
}

function editableToRawMesh(base: RawMeshData, editable: EditableMeshGeometry): RawMeshData {
  const totVert = Math.floor(editable.positions.length / 3);
  const totPoly = editable.polygons.length;
  let totLoop = 0;
  for (const poly of editable.polygons) totLoop += poly.verts.length;

  const positionsBlender = new Float32Array(editable.positions);
  const loopVerts = new Int32Array(totLoop);
  const polyLoopStarts = new Int32Array(totPoly);
  const polyLoopCounts = new Int32Array(totPoly);
  const polyMatIndex = new Int16Array(totPoly);
  const polySmooth = new Uint8Array(totPoly);
  const loopUVsBlender = editable.hasUV ? new Float32Array(totLoop * 2) : null;

  let cursor = 0;
  for (let p = 0; p < totPoly; p++) {
    const poly = editable.polygons[p];
    polyLoopStarts[p] = cursor;
    polyLoopCounts[p] = poly.verts.length;
    polyMatIndex[p] = poly.materialIndex;
    polySmooth[p] = poly.smooth ? 1 : 0;
    for (let k = 0; k < poly.verts.length; k++) {
      loopVerts[cursor] = poly.verts[k];
      if (loopUVsBlender) {
        const uv = poly.uvs[k];
        loopUVsBlender[cursor * 2] = uv ? uv[0] : 0;
        loopUVsBlender[cursor * 2 + 1] = uv ? uv[1] : 0;
      }
      cursor++;
    }
  }

  return {
    ...base,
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

function computeBlenderVertexNormals(mesh: RawMeshData): Float32Array {
  const { totVert, totPoly, totLoop, positionsBlender, loopVerts, polyLoopStarts, polyLoopCounts } = mesh;
  const normals = new Float32Array(totVert * 3);

  for (let p = 0; p < totPoly; p++) {
    const start = polyLoopStarts[p];
    const count = polyLoopCounts[p];
    if (count < 3 || start < 0 || start + count > totLoop) continue;

    let nx = 0, ny = 0, nz = 0;
    for (let k = 0; k < count; k++) {
      const c = loopVerts[start + k] * 3;
      const n = loopVerts[start + ((k + 1) % count)] * 3;
      const cx = positionsBlender[c], cy = positionsBlender[c + 1], cz = positionsBlender[c + 2];
      const dx = positionsBlender[n], dy = positionsBlender[n + 1], dz = positionsBlender[n + 2];
      nx += (cy - dy) * (cz + dz);
      ny += (cz - dz) * (cx + dx);
      nz += (cx - dx) * (cy + dy);
    }

    for (let k = 0; k < count; k++) {
      const vi = loopVerts[start + k] * 3;
      normals[vi] += nx;
      normals[vi + 1] += ny;
      normals[vi + 2] += nz;
    }
  }

  for (let v = 0; v < totVert; v++) {
    const o = v * 3;
    const len = Math.hypot(normals[o], normals[o + 1], normals[o + 2]);
    if (len > 1e-10) {
      normals[o] /= len;
      normals[o + 1] /= len;
      normals[o + 2] /= len;
    } else {
      normals[o + 2] = 1;
    }
  }
  return normals;
}

function getVertexGroupMask(
  mesh: RawMeshData,
  obj: BlendObjectData,
  groupName: string,
): Float32Array | null {
  if (!groupName || !mesh.deformWeights) return null;
  const groupIdx = obj.vertexGroupNames.indexOf(groupName);
  if (groupIdx === -1) return null;

  const mask = new Float32Array(mesh.totVert);
  for (let v = 0; v < mesh.totVert; v++) {
    const entries = mesh.deformWeights[v];
    if (!entries) continue;
    for (const e of entries) {
      if (e.groupIndex === groupIdx) {
        mask[v] = e.weight;
        break;
      }
    }
  }
  return mask;
}

/**
 * Pure-TS Mirror Modifier (`MirrorModifierData`).
 * Mirrors geometry across enabled X/Y/Z axes (honoring Blender's real `MOD_MIR_AXIS_X/Y/Z`
 * bits `8/16/32` AND `mirror_ob` target object transforms!), reversing mirrored polygon winding.
 */
function applyMirrorModifier(
  mesh: RawMeshData,
  mod: StructReader,
  obj: BlendObjectData,
  objects: Map<bigint, BlendObjectData>,
): RawMeshData {
  const flag = mod.int('flag', 0);
  const axisField = mod.int('axis', 0);
  // Blender DNA_modifier_types.h:
  // MOD_MIR_CLIPPING=1, MOD_MIR_MIRROR_U=2, MOD_MIR_MIRROR_V=4,
  // MOD_MIR_AXIS_X=8, MOD_MIR_AXIS_Y=16, MOD_MIR_AXIS_Z=32, MOD_MIR_VGROUP=64
  const axes: number[] = [];
  if ((flag & (8 | 16 | 32)) !== 0) {
    if ((flag & 8) !== 0) axes.push(0);
    if ((flag & 16) !== 0) axes.push(1);
    if ((flag & 32) !== 0) axes.push(2);
  } else if (flag === 0 && axisField >= 0 && axisField <= 2) {
    axes.push(axisField);
  } else if (flag > 0 && flag < 8) {
    // Minimal synthetic / legacy fallback
    if ((flag & 1) !== 0) axes.push(0);
    if ((flag & 2) !== 0) axes.push(1);
    if ((flag & 4) !== 0) axes.push(2);
  }
  if (axes.length === 0) return mesh;

  // Resolve optional mirror target object (`mirror_ob`), e.g. mirroring wheels/bolts about `body`
  const mirrorObAddr = mod.ptr('mirror_ob');
  const mirrorOb = mirrorObAddr !== 0n ? objects.get(mirrorObAddr) : undefined;
  let toMirror: number[] | null = null;
  let fromMirror: number[] | null = null;
  if (mirrorOb) {
    const invMirror = mat4Invert(mirrorOb.matrixWorldBlender);
    const invObj = mat4Invert(obj.matrixWorldBlender);
    if (invMirror && invObj) {
      toMirror = mat4Multiply(invMirror, obj.matrixWorldBlender);
      fromMirror = mat4Multiply(invObj, mirrorOb.matrixWorldBlender);
    }
  }

  const uvOff = mod.floatArray('uv_offset');
  const uvOffU = uvOff[0] ?? 0;
  const uvOffV = uvOff[1] ?? 0;

  let current = mesh;
  for (const axis of axes) {
    const tv = current.totVert;
    const tl = current.totLoop;
    const tp = current.totPoly;

    // Precompute local reflection matrix when `mirror_ob` is set
    let reflMat: number[] | null = null;
    if (toMirror && fromMirror) {
      const sMat = [
        axis === 0 ? -1 : 1, 0, 0, 0,
        0, axis === 1 ? -1 : 1, 0, 0,
        0, 0, axis === 2 ? -1 : 1, 0,
        0, 0, 0, 1,
      ];
      reflMat = mat4Multiply(fromMirror, mat4Multiply(sMat, toMirror));
    }

    const nextPos = new Float32Array(tv * 2 * 3);
    nextPos.set(current.positionsBlender, 0);
    if (reflMat) {
      const m0 = reflMat[0], m1 = reflMat[1], m2 = reflMat[2];
      const m4 = reflMat[4], m5 = reflMat[5], m6 = reflMat[6];
      const m8 = reflMat[8], m9 = reflMat[9], m10 = reflMat[10];
      const m12 = reflMat[12], m13 = reflMat[13], m14 = reflMat[14];
      for (let v = 0; v < tv; v++) {
        const s = v * 3;
        const d = (tv + v) * 3;
        const x = current.positionsBlender[s];
        const y = current.positionsBlender[s + 1];
        const z = current.positionsBlender[s + 2];
        nextPos[d] = m0 * x + m4 * y + m8 * z + m12;
        nextPos[d + 1] = m1 * x + m5 * y + m9 * z + m13;
        nextPos[d + 2] = m2 * x + m6 * y + m10 * z + m14;
      }
    } else {
      for (let v = 0; v < tv; v++) {
        const s = v * 3;
        const d = (tv + v) * 3;
        nextPos[d] = axis === 0 ? -current.positionsBlender[s] : current.positionsBlender[s];
        nextPos[d + 1] = axis === 1 ? -current.positionsBlender[s + 1] : current.positionsBlender[s + 1];
        nextPos[d + 2] = axis === 2 ? -current.positionsBlender[s + 2] : current.positionsBlender[s + 2];
      }
    }

    const nextLoopVerts = new Int32Array(tl * 2);
    nextLoopVerts.set(current.loopVerts, 0);

    const nextStarts = new Int32Array(tp * 2);
    const nextCounts = new Int32Array(tp * 2);
    const nextMat = new Int16Array(tp * 2);
    const nextSmooth = new Uint8Array(tp * 2);

    nextStarts.set(current.polyLoopStarts, 0);
    nextCounts.set(current.polyLoopCounts, 0);
    nextMat.set(current.polyMatIndex, 0);
    nextSmooth.set(current.polySmooth, 0);

    const nextUVs = current.loopUVsBlender ? new Float32Array(tl * 2 * 2) : null;
    if (nextUVs && current.loopUVsBlender) nextUVs.set(current.loopUVsBlender, 0);

    const nextColors = current.loopColors ? new Uint8Array(tl * 2 * 4) : null;
    if (nextColors && current.loopColors) nextColors.set(current.loopColors, 0);

    // Reverse loop order on mirrored polygons to maintain outward face normals
    for (let p = 0; p < tp; p++) {
      const s = current.polyLoopStarts[p];
      const c = current.polyLoopCounts[p];
      nextStarts[tp + p] = tl + s;
      nextCounts[tp + p] = c;
      nextMat[tp + p] = current.polyMatIndex[p];
      nextSmooth[tp + p] = current.polySmooth[p];

      for (let k = 0; k < c; k++) {
        const srcLoop = s + (c - 1 - k);
        const dstLoop = tl + s + k;
        nextLoopVerts[dstLoop] = tv + current.loopVerts[srcLoop];
        if (nextUVs && current.loopUVsBlender) {
          nextUVs[dstLoop * 2] = current.loopUVsBlender[srcLoop * 2] + uvOffU;
          nextUVs[dstLoop * 2 + 1] = current.loopUVsBlender[srcLoop * 2 + 1] + uvOffV;
        }
        if (nextColors && current.loopColors) {
          nextColors[dstLoop * 4] = current.loopColors[srcLoop * 4];
          nextColors[dstLoop * 4 + 1] = current.loopColors[srcLoop * 4 + 1];
          nextColors[dstLoop * 4 + 2] = current.loopColors[srcLoop * 4 + 2];
          nextColors[dstLoop * 4 + 3] = current.loopColors[srcLoop * 4 + 3];
        }
      }
    }

    current = {
      ...current,
      totVert: tv * 2,
      totLoop: tl * 2,
      totPoly: tp * 2,
      positionsBlender: nextPos,
      legacyNormalsBlender: null,
      loopVerts: nextLoopVerts,
      polyLoopStarts: nextStarts,
      polyLoopCounts: nextCounts,
      polyMatIndex: nextMat,
      polySmooth: nextSmooth,
      loopUVsBlender: nextUVs,
      loopColors: nextColors,
      deformWeights: current.deformWeights ? [...current.deformWeights, ...current.deformWeights] : null,
      shapeKeys: [],
    };
  }

  return current;
}

/**
 * Pure-TS Array Modifier (`ArrayModifierData`).
 * Supports Constant Offset, Relative Offset (bounding-box scaled), and Object Offset.
 */
function applyArrayModifier(
  mesh: RawMeshData,
  mod: StructReader,
  obj: BlendObjectData,
  objects: Map<bigint, BlendObjectData>,
): RawMeshData {
  const count = Math.max(1, Math.min(512, mod.int('count', 2)));
  if (count <= 1) return mesh;

  const offsetType = mod.int('offset_type', 2); // 1=CONSTANT, 2=RELATIVE, 4=OBJECT
  const constOffset = mod.floatArray('offset');
  const relScale = mod.floatArray('scale');
  const uvOff = mod.floatArray('uv_offset');

  // Compute local bounding box for relative offset
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let v = 0; v < mesh.totVert; v++) {
    const x = mesh.positionsBlender[v * 3];
    const y = mesh.positionsBlender[v * 3 + 1];
    const z = mesh.positionsBlender[v * 3 + 2];
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  }
  const sizeX = Number.isFinite(maxX - minX) ? maxX - minX : 0;
  const sizeY = Number.isFinite(maxY - minY) ? maxY - minY : 0;
  const sizeZ = Number.isFinite(maxZ - minZ) ? maxZ - minZ : 0;

  let dx = 0, dy = 0, dz = 0;
  if ((offsetType & 1) !== 0) {
    dx += constOffset[0] ?? 0;
    dy += constOffset[1] ?? 0;
    dz += constOffset[2] ?? 0;
  }
  if ((offsetType & 2) !== 0) {
    dx += sizeX * (relScale[0] ?? 1);
    dy += sizeY * (relScale[1] ?? 0);
    dz += sizeZ * (relScale[2] ?? 0);
  }

  let objDeltaMat: number[] | null = null;
  if ((offsetType & 4) !== 0) {
    const offsetObAddr = mod.ptr('offset_ob');
    const offsetOb = offsetObAddr !== 0n ? objects.get(offsetObAddr) : undefined;
    if (offsetOb) {
      const invObj = mat4Invert(obj.matrixWorldBlender);
      if (invObj) {
        objDeltaMat = mat4Multiply(invObj, offsetOb.matrixWorldBlender);
      }
    }
  }

  // Build step matrix
  let stepMat = [
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    dx, dy, dz, 1,
  ];
  if (objDeltaMat) {
    stepMat = mat4Multiply(stepMat, objDeltaMat);
  }

  const tv = mesh.totVert;
  const tl = mesh.totLoop;
  const tp = mesh.totPoly;

  const nextPos = new Float32Array(tv * count * 3);
  const nextLoopVerts = new Int32Array(tl * count);
  const nextStarts = new Int32Array(tp * count);
  const nextCounts = new Int32Array(tp * count);
  const nextMat = new Int16Array(tp * count);
  const nextSmooth = new Uint8Array(tp * count);
  const nextUVs = mesh.loopUVsBlender ? new Float32Array(tl * count * 2) : null;
  const nextColors = mesh.loopColors ? new Uint8Array(tl * count * 4) : null;

  let accumMat = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  const uvU = uvOff[0] ?? 0;
  const uvV = uvOff[1] ?? 0;

  for (let c = 0; c < count; c++) {
    const vBase = c * tv;
    const lBase = c * tl;
    const pBase = c * tp;

    for (let v = 0; v < tv; v++) {
      const x = mesh.positionsBlender[v * 3];
      const y = mesh.positionsBlender[v * 3 + 1];
      const z = mesh.positionsBlender[v * 3 + 2];
      const d = (vBase + v) * 3;
      nextPos[d] = accumMat[0] * x + accumMat[4] * y + accumMat[8] * z + accumMat[12];
      nextPos[d + 1] = accumMat[1] * x + accumMat[5] * y + accumMat[9] * z + accumMat[13];
      nextPos[d + 2] = accumMat[2] * x + accumMat[6] * y + accumMat[10] * z + accumMat[14];
    }

    for (let l = 0; l < tl; l++) {
      nextLoopVerts[lBase + l] = vBase + mesh.loopVerts[l];
      if (nextUVs && mesh.loopUVsBlender) {
        nextUVs[(lBase + l) * 2] = mesh.loopUVsBlender[l * 2] + uvU * c;
        nextUVs[(lBase + l) * 2 + 1] = mesh.loopUVsBlender[l * 2 + 1] + uvV * c;
      }
      if (nextColors && mesh.loopColors) {
        nextColors[(lBase + l) * 4] = mesh.loopColors[l * 4];
        nextColors[(lBase + l) * 4 + 1] = mesh.loopColors[l * 4 + 1];
        nextColors[(lBase + l) * 4 + 2] = mesh.loopColors[l * 4 + 2];
        nextColors[(lBase + l) * 4 + 3] = mesh.loopColors[l * 4 + 3];
      }
    }

    for (let p = 0; p < tp; p++) {
      nextStarts[pBase + p] = lBase + mesh.polyLoopStarts[p];
      nextCounts[pBase + p] = mesh.polyLoopCounts[p];
      nextMat[pBase + p] = mesh.polyMatIndex[p];
      nextSmooth[pBase + p] = mesh.polySmooth[p];
    }

    accumMat = mat4Multiply(accumMat, stepMat);
  }

  return {
    ...mesh,
    totVert: tv * count,
    totLoop: tl * count,
    totPoly: tp * count,
    positionsBlender: nextPos,
    legacyNormalsBlender: null,
    loopVerts: nextLoopVerts,
    polyLoopStarts: nextStarts,
    polyLoopCounts: nextCounts,
    polyMatIndex: nextMat,
    polySmooth: nextSmooth,
    loopUVsBlender: nextUVs,
    loopColors: nextColors,
    deformWeights: null,
    shapeKeys: [],
  };
}

/**
 * Pure-TS Solidify Modifier (`SolidifyModifierData`).
 * Extrudes an inner & outer shell along vertex normals and bridges open boundary edges with rim quads.
 */
function applySolidifyModifier(
  mesh: RawMeshData,
  mod: StructReader,
  obj: BlendObjectData,
): RawMeshData {
  const offset = mod.float('offset', -0.01);
  if (Math.abs(offset) < 1e-7) return mesh;

  const offsetFac = mod.float('offset_fac', -1.0);
  const flag = mod.int('flag', 1);
  const fillRim = (flag & 1) !== 0; // MOD_SOLIDIFY_RIM
  const flipNormals = (flag & 16) !== 0; // MOD_SOLIDIFY_FLIP
  const matOfs = mod.int('mat_ofs', 0);
  const matOfsRim = mod.int('mat_ofs_rim', 0);
  const defgrpName = mod.string('defgrp_name');

  const tv = mesh.totVert;
  const tl = mesh.totLoop;
  const tp = mesh.totPoly;

  const vNormals = computeBlenderVertexNormals(mesh);
  const vgMask = getVertexGroupMask(mesh, obj, defgrpName);

  // Blender solidify offset convention:
  // offset_fac = -1 -> original shell at 0, extruded shell at `offset` along normal
  // offset_fac =  0 -> shells at -offset/2 and +offset/2
  const dOrig = -offset * (offsetFac + 1) * 0.5;
  const dNew = offset * (1 - offsetFac) * 0.5;

  const nextPos = new Float32Array(tv * 2 * 3);
  for (let v = 0; v < tv; v++) {
    const w = vgMask ? vgMask[v] : 1.0;
    const nx = vNormals[v * 3];
    const ny = vNormals[v * 3 + 1];
    const nz = vNormals[v * 3 + 2];
    const x = mesh.positionsBlender[v * 3];
    const y = mesh.positionsBlender[v * 3 + 1];
    const z = mesh.positionsBlender[v * 3 + 2];

    nextPos[v * 3] = x + nx * dOrig * w;
    nextPos[v * 3 + 1] = y + ny * dOrig * w;
    nextPos[v * 3 + 2] = z + nz * dOrig * w;

    const d = (tv + v) * 3;
    nextPos[d] = x + nx * dNew * w;
    nextPos[d + 1] = y + ny * dNew * w;
    nextPos[d + 2] = z + nz * dNew * w;
  }

  // Find boundary directed half-edges for rim generation
  interface BoundaryEdge {
    a: number;
    b: number;
    mat: number;
    smooth: number;
    loopA: number;
    loopB: number;
  }
  const boundaryEdges: BoundaryEdge[] = [];
  if (fillRim) {
    const directedCounts = new Map<string, number>();
    for (let p = 0; p < tp; p++) {
      const s = mesh.polyLoopStarts[p];
      const c = mesh.polyLoopCounts[p];
      for (let k = 0; k < c; k++) {
        const a = mesh.loopVerts[s + k];
        const b = mesh.loopVerts[s + ((k + 1) % c)];
        const key = `${a}:${b}`;
        directedCounts.set(key, (directedCounts.get(key) ?? 0) + 1);
      }
    }
    for (let p = 0; p < tp; p++) {
      const s = mesh.polyLoopStarts[p];
      const c = mesh.polyLoopCounts[p];
      for (let k = 0; k < c; k++) {
        const la = s + k;
        const lb = s + ((k + 1) % c);
        const a = mesh.loopVerts[la];
        const b = mesh.loopVerts[lb];
        if (!directedCounts.has(`${b}:${a}`)) {
          boundaryEdges.push({
            a,
            b,
            mat: mesh.polyMatIndex[p],
            smooth: mesh.polySmooth[p],
            loopA: la,
            loopB: lb,
          });
        }
      }
    }
  }

  const rimCount = boundaryEdges.length;
  const totalPolys = tp * 2 + rimCount;
  const totalLoops = tl * 2 + rimCount * 4;
  const slotMax = Math.max(0, mesh.materialSlots.length - 1);
  const clampSlot = (s: number) => Math.max(0, Math.min(slotMax, s));

  const nextLoopVerts = new Int32Array(totalLoops);
  const nextStarts = new Int32Array(totalPolys);
  const nextCounts = new Int32Array(totalPolys);
  const nextMat = new Int16Array(totalPolys);
  const nextSmooth = new Uint8Array(totalPolys);
  const nextUVs = mesh.loopUVsBlender ? new Float32Array(totalLoops * 2) : null;
  const nextColors = mesh.loopColors ? new Uint8Array(totalLoops * 4) : null;

  // Determine which shell faces outward based on sign of (dNew - dOrig) = offset
  const newIsOuter = (dNew - dOrig) > 0;
  const flipOrig = newIsOuter !== flipNormals;
  const flipNew = !flipOrig;

  // 1. Original shell
  for (let p = 0; p < tp; p++) {
    const s = mesh.polyLoopStarts[p];
    const c = mesh.polyLoopCounts[p];
    nextStarts[p] = s;
    nextCounts[p] = c;
    nextMat[p] = mesh.polyMatIndex[p];
    nextSmooth[p] = mesh.polySmooth[p];
    for (let k = 0; k < c; k++) {
      const srcL = flipOrig ? s + (c - 1 - k) : s + k;
      const dstL = s + k;
      nextLoopVerts[dstL] = mesh.loopVerts[srcL];
      if (nextUVs && mesh.loopUVsBlender) {
        nextUVs[dstL * 2] = mesh.loopUVsBlender[srcL * 2];
        nextUVs[dstL * 2 + 1] = mesh.loopUVsBlender[srcL * 2 + 1];
      }
      if (nextColors && mesh.loopColors) {
        nextColors[dstL * 4] = mesh.loopColors[srcL * 4];
        nextColors[dstL * 4 + 1] = mesh.loopColors[srcL * 4 + 1];
        nextColors[dstL * 4 + 2] = mesh.loopColors[srcL * 4 + 2];
        nextColors[dstL * 4 + 3] = mesh.loopColors[srcL * 4 + 3];
      }
    }
  }

  // 2. Extruded shell
  for (let p = 0; p < tp; p++) {
    const s = mesh.polyLoopStarts[p];
    const c = mesh.polyLoopCounts[p];
    nextStarts[tp + p] = tl + s;
    nextCounts[tp + p] = c;
    nextMat[tp + p] = clampSlot(mesh.polyMatIndex[p] + matOfs);
    nextSmooth[tp + p] = mesh.polySmooth[p];
    for (let k = 0; k < c; k++) {
      const srcL = flipNew ? s + (c - 1 - k) : s + k;
      const dstL = tl + s + k;
      nextLoopVerts[dstL] = tv + mesh.loopVerts[srcL];
      if (nextUVs && mesh.loopUVsBlender) {
        nextUVs[dstL * 2] = mesh.loopUVsBlender[srcL * 2];
        nextUVs[dstL * 2 + 1] = mesh.loopUVsBlender[srcL * 2 + 1];
      }
      if (nextColors && mesh.loopColors) {
        nextColors[dstL * 4] = mesh.loopColors[srcL * 4];
        nextColors[dstL * 4 + 1] = mesh.loopColors[srcL * 4 + 1];
        nextColors[dstL * 4 + 2] = mesh.loopColors[srcL * 4 + 2];
        nextColors[dstL * 4 + 3] = mesh.loopColors[srcL * 4 + 3];
      }
    }
  }

  // 3. Rim quads along boundary edges
  let loopCursor = tl * 2;
  for (let i = 0; i < rimCount; i++) {
    const edge = boundaryEdges[i];
    const pIdx = tp * 2 + i;
    nextStarts[pIdx] = loopCursor;
    nextCounts[pIdx] = 4;
    nextMat[pIdx] = clampSlot(edge.mat + matOfsRim);
    nextSmooth[pIdx] = 0; // crisp rim edge normals

    const quadVerts = flipOrig
      ? [edge.a, edge.b, tv + edge.b, tv + edge.a]
      : [edge.b, edge.a, tv + edge.a, tv + edge.b];
    const quadSrcLoops = flipOrig
      ? [edge.loopA, edge.loopB, edge.loopB, edge.loopA]
      : [edge.loopB, edge.loopA, edge.loopA, edge.loopB];

    for (let k = 0; k < 4; k++) {
      const dstL = loopCursor + k;
      nextLoopVerts[dstL] = quadVerts[k];
      if (nextUVs && mesh.loopUVsBlender) {
        const sl = quadSrcLoops[k];
        nextUVs[dstL * 2] = mesh.loopUVsBlender[sl * 2];
        nextUVs[dstL * 2 + 1] = mesh.loopUVsBlender[sl * 2 + 1];
      }
      if (nextColors && mesh.loopColors) {
        const sl = quadSrcLoops[k];
        nextColors[dstL * 4] = mesh.loopColors[sl * 4];
        nextColors[dstL * 4 + 1] = mesh.loopColors[sl * 4 + 1];
        nextColors[dstL * 4 + 2] = mesh.loopColors[sl * 4 + 2];
        nextColors[dstL * 4 + 3] = mesh.loopColors[sl * 4 + 3];
      }
    }
    loopCursor += 4;
  }

  return {
    ...mesh,
    totVert: tv * 2,
    totLoop: totalLoops,
    totPoly: totalPolys,
    positionsBlender: nextPos,
    legacyNormalsBlender: null,
    loopVerts: nextLoopVerts,
    polyLoopStarts: nextStarts,
    polyLoopCounts: nextCounts,
    polyMatIndex: nextMat,
    polySmooth: nextSmooth,
    loopUVsBlender: nextUVs,
    loopColors: nextColors,
    deformWeights: null,
    shapeKeys: [],
  };
}

/**
 * Pure-TS Subdivision Surface Modifier (`SubsurfModifierData`) implementing
 * genuine Catmull-Clark (`subdivType === 0`) and Simple (`subdivType === 1`) subdivision.
 */
function applySubsurfModifier(mesh: RawMeshData, mod: StructReader): RawMeshData {
  const levels = Math.min(3, Math.max(0, mod.int('levels', mod.int('renderLevels', 1))));
  const isSimple = mod.int('subdivType', 0) === 1;
  if (levels === 0) return mesh;

  let cur = mesh;
  for (let iter = 0; iter < levels; iter++) {
    // Safety cap to prevent OOM on ultra-high-poly meshes
    if (cur.totPoly * 4 > 250_000) break;
    cur = subdivideOnce(cur, isSimple);
  }
  return cur;
}

function subdivideOnce(mesh: RawMeshData, simple: boolean): RawMeshData {
  const { totVert, totPoly, positionsBlender, loopVerts, polyLoopStarts, polyLoopCounts } = mesh;

  // 1. Face points (average of each face's vertices)
  const facePts = new Float32Array(totPoly * 3);
  for (let p = 0; p < totPoly; p++) {
    const s = polyLoopStarts[p];
    const c = polyLoopCounts[p];
    let fx = 0, fy = 0, fz = 0;
    for (let k = 0; k < c; k++) {
      const vi = loopVerts[s + k] * 3;
      fx += positionsBlender[vi];
      fy += positionsBlender[vi + 1];
      fz += positionsBlender[vi + 2];
    }
    if (c > 0) {
      facePts[p * 3] = fx / c;
      facePts[p * 3 + 1] = fy / c;
      facePts[p * 3 + 2] = fz / c;
    }
  }

  // 2. Build unique undirected edge table
  interface EdgeRec {
    v0: number;
    v1: number;
    index: number;
    faces: number[];
    midX: number;
    midY: number;
    midZ: number;
    edgePtX: number;
    edgePtY: number;
    edgePtZ: number;
  }
  const edgeMap = new Map<string, EdgeRec>();
  const edges: EdgeRec[] = [];

  const getEdge = (a: number, b: number): EdgeRec => {
    const lo = a < b ? a : b;
    const hi = a < b ? b : a;
    const key = `${lo}:${hi}`;
    let e = edgeMap.get(key);
    if (!e) {
      const mx = 0.5 * (positionsBlender[lo * 3] + positionsBlender[hi * 3]);
      const my = 0.5 * (positionsBlender[lo * 3 + 1] + positionsBlender[hi * 3 + 1]);
      const mz = 0.5 * (positionsBlender[lo * 3 + 2] + positionsBlender[hi * 3 + 2]);
      e = {
        v0: lo,
        v1: hi,
        index: edges.length,
        faces: [],
        midX: mx,
        midY: my,
        midZ: mz,
        edgePtX: mx,
        edgePtY: my,
        edgePtZ: mz,
      };
      edgeMap.set(key, e);
      edges.push(e);
    }
    return e;
  };

  for (let p = 0; p < totPoly; p++) {
    const s = polyLoopStarts[p];
    const c = polyLoopCounts[p];
    for (let k = 0; k < c; k++) {
      const e = getEdge(loopVerts[s + k], loopVerts[s + ((k + 1) % c)]);
      e.faces.push(p);
    }
  }

  // Compute Catmull-Clark edge points
  if (!simple) {
    for (const e of edges) {
      if (e.faces.length === 2) {
        const f0 = e.faces[0] * 3;
        const f1 = e.faces[1] * 3;
        e.edgePtX = 0.25 * (positionsBlender[e.v0 * 3] + positionsBlender[e.v1 * 3] + facePts[f0] + facePts[f1]);
        e.edgePtY = 0.25 * (positionsBlender[e.v0 * 3 + 1] + positionsBlender[e.v1 * 3 + 1] + facePts[f0 + 1] + facePts[f1 + 1]);
        e.edgePtZ = 0.25 * (positionsBlender[e.v0 * 3 + 2] + positionsBlender[e.v1 * 3 + 2] + facePts[f0 + 2] + facePts[f1 + 2]);
      }
    }
  }

  // 3. New vertex positions: [updated original verts | face points | edge points]
  const newTotVert = totVert + totPoly + edges.length;
  const nextPos = new Float32Array(newTotVert * 3);

  if (simple) {
    nextPos.set(positionsBlender, 0);
  } else {
    // Accumulate incident face averages F and incident edge midpoint averages R per vertex
    const fSum = new Float32Array(totVert * 3);
    const fCnt = new Int32Array(totVert);
    const rSum = new Float32Array(totVert * 3);
    const rCnt = new Int32Array(totVert);
    const bSum = new Float32Array(totVert * 3);
    const bCnt = new Int32Array(totVert);

    for (let p = 0; p < totPoly; p++) {
      const s = polyLoopStarts[p];
      const c = polyLoopCounts[p];
      const fx = facePts[p * 3], fy = facePts[p * 3 + 1], fz = facePts[p * 3 + 2];
      for (let k = 0; k < c; k++) {
        const v = loopVerts[s + k];
        fSum[v * 3] += fx;
        fSum[v * 3 + 1] += fy;
        fSum[v * 3 + 2] += fz;
        fCnt[v]++;
      }
    }

    for (const e of edges) {
      const isBoundary = e.faces.length < 2;
      for (const v of [e.v0, e.v1]) {
        rSum[v * 3] += e.midX;
        rSum[v * 3 + 1] += e.midY;
        rSum[v * 3 + 2] += e.midZ;
        rCnt[v]++;
        if (isBoundary) {
          bSum[v * 3] += e.midX;
          bSum[v * 3 + 1] += e.midY;
          bSum[v * 3 + 2] += e.midZ;
          bCnt[v]++;
        }
      }
    }

    for (let v = 0; v < totVert; v++) {
      const px = positionsBlender[v * 3];
      const py = positionsBlender[v * 3 + 1];
      const pz = positionsBlender[v * 3 + 2];
      if (bCnt[v] >= 2) {
        // Boundary crease rule: (3/4)*P + (1/8)*(M1 + M2)
        nextPos[v * 3] = 0.75 * px + (0.25 * bSum[v * 3]) / bCnt[v];
        nextPos[v * 3 + 1] = 0.75 * py + (0.25 * bSum[v * 3 + 1]) / bCnt[v];
        nextPos[v * 3 + 2] = 0.75 * pz + (0.25 * bSum[v * 3 + 2]) / bCnt[v];
      } else if (fCnt[v] > 0 && rCnt[v] >= 3) {
        const n = rCnt[v];
        const fx = fSum[v * 3] / fCnt[v];
        const fy = fSum[v * 3 + 1] / fCnt[v];
        const fz = fSum[v * 3 + 2] / fCnt[v];
        const rx = rSum[v * 3] / n;
        const ry = rSum[v * 3 + 1] / n;
        const rz = rSum[v * 3 + 2] / n;
        nextPos[v * 3] = (fx + 2 * rx + (n - 3) * px) / n;
        nextPos[v * 3 + 1] = (fy + 2 * ry + (n - 3) * py) / n;
        nextPos[v * 3 + 2] = (fz + 2 * rz + (n - 3) * pz) / n;
      } else {
        nextPos[v * 3] = px;
        nextPos[v * 3 + 1] = py;
        nextPos[v * 3 + 2] = pz;
      }
    }
  }

  // Copy face points and edge points
  nextPos.set(facePts, totVert * 3);
  const edgeBase = totVert + totPoly;
  for (let i = 0; i < edges.length; i++) {
    const o = (edgeBase + i) * 3;
    nextPos[o] = edges[i].edgePtX;
    nextPos[o + 1] = edges[i].edgePtY;
    nextPos[o + 2] = edges[i].edgePtZ;
  }

  // 4. Emit subdivided quads: each corner of each original polygon produces 1 quad
  let newPolyCount = 0;
  for (let p = 0; p < totPoly; p++) newPolyCount += polyLoopCounts[p];

  const newLoopVerts = new Int32Array(newPolyCount * 4);
  const newStarts = new Int32Array(newPolyCount);
  const newCounts = new Int32Array(newPolyCount);
  const newMat = new Int16Array(newPolyCount);
  const newSmooth = new Uint8Array(newPolyCount);
  const newUVs = mesh.loopUVsBlender ? new Float32Array(newPolyCount * 4 * 2) : null;

  let qIdx = 0;
  for (let p = 0; p < totPoly; p++) {
    const s = polyLoopStarts[p];
    const c = polyLoopCounts[p];
    const faceVert = totVert + p;
    const mat = mesh.polyMatIndex[p];
    const smooth = mesh.polySmooth[p];

    // Face center UV
    let fcU = 0, fcV = 0;
    if (mesh.loopUVsBlender && c > 0) {
      for (let k = 0; k < c; k++) {
        fcU += mesh.loopUVsBlender[(s + k) * 2];
        fcV += mesh.loopUVsBlender[(s + k) * 2 + 1];
      }
      fcU /= c;
      fcV /= c;
    }

    for (let k = 0; k < c; k++) {
      const prevK = (k + c - 1) % c;
      const nextK = (k + 1) % c;
      const vCurr = loopVerts[s + k];
      const vPrev = loopVerts[s + prevK];
      const vNext = loopVerts[s + nextK];
      const eNext = edgeBase + getEdge(vCurr, vNext).index;
      const ePrev = edgeBase + getEdge(vPrev, vCurr).index;

      const lStart = qIdx * 4;
      newStarts[qIdx] = lStart;
      newCounts[qIdx] = 4;
      newMat[qIdx] = mat;
      newSmooth[qIdx] = smooth;
      newLoopVerts[lStart] = vCurr;
      newLoopVerts[lStart + 1] = eNext;
      newLoopVerts[lStart + 2] = faceVert;
      newLoopVerts[lStart + 3] = ePrev;

      if (newUVs && mesh.loopUVsBlender) {
        const uC = mesh.loopUVsBlender[(s + k) * 2];
        const vC = mesh.loopUVsBlender[(s + k) * 2 + 1];
        const uN = mesh.loopUVsBlender[(s + nextK) * 2];
        const vN = mesh.loopUVsBlender[(s + nextK) * 2 + 1];
        const uP = mesh.loopUVsBlender[(s + prevK) * 2];
        const vP = mesh.loopUVsBlender[(s + prevK) * 2 + 1];
        newUVs[lStart * 2] = uC;
        newUVs[lStart * 2 + 1] = vC;
        newUVs[(lStart + 1) * 2] = 0.5 * (uC + uN);
        newUVs[(lStart + 1) * 2 + 1] = 0.5 * (vC + vN);
        newUVs[(lStart + 2) * 2] = fcU;
        newUVs[(lStart + 2) * 2 + 1] = fcV;
        newUVs[(lStart + 3) * 2] = 0.5 * (uC + uP);
        newUVs[(lStart + 3) * 2 + 1] = 0.5 * (vC + vP);
      }

      qIdx++;
    }
  }

  return {
    ...mesh,
    totVert: newTotVert,
    totLoop: newPolyCount * 4,
    totPoly: newPolyCount,
    positionsBlender: nextPos,
    legacyNormalsBlender: null,
    loopVerts: newLoopVerts,
    polyLoopStarts: newStarts,
    polyLoopCounts: newCounts,
    polyMatIndex: newMat,
    polySmooth: newSmooth,
    loopUVsBlender: newUVs,
    loopColors: null,
    deformWeights: null,
    shapeKeys: [],
  };
}

/** Deterministic 3D smooth value noise in [0, 1] for pure-TS Displace modifier evaluation. */
function noise3D(x: number, y: number, z: number): number {
  const hash = (ix: number, iy: number, iz: number) => {
    const n = Math.sin(ix * 127.1 + iy * 311.7 + iz * 74.7) * 43758.5453123;
    return n - Math.floor(n);
  };
  const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
  const fx = x - ix, fy = y - iy, fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const uz = fz * fz * (3 - 2 * fz);
  const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
  return lerp(
    lerp(
      lerp(hash(ix, iy, iz), hash(ix + 1, iy, iz), ux),
      lerp(hash(ix, iy + 1, iz), hash(ix + 1, iy + 1, iz), ux),
      uy,
    ),
    lerp(
      lerp(hash(ix, iy, iz + 1), hash(ix + 1, iy, iz + 1), ux),
      lerp(hash(ix, iy + 1, iz + 1), hash(ix + 1, iy + 1, iz + 1), ux),
      uy,
    ),
    uz,
  );
}

/**
 * Pure-TS Displace Modifier (`DisplaceModifierData`).
 */
function applyDisplaceModifier(
  file: BlendFile,
  mesh: RawMeshData,
  mod: StructReader,
  obj: BlendObjectData,
): RawMeshData {
  const strength = mod.float('strength', 1.0);
  if (Math.abs(strength) < 1e-7) return mesh;

  const midlevel = mod.float('midlevel', 0.5);
  const direction = mod.int('direction', 3); // 0=X, 1=Y, 2=Z, 3=NORMAL
  const defgrpName = mod.string('defgrp_name');

  const texAddr = mod.ptr('texture');
  const texReader = texAddr !== 0n ? readPointerStruct(file, texAddr, 'Tex') : null;
  const noiseScale = texReader ? Math.max(0.01, texReader.float('noisesize', 0.25)) : 0.5;
  const freq = 1.0 / noiseScale;

  const vNormals = direction === 3 ? computeBlenderVertexNormals(mesh) : null;
  const vgMask = getVertexGroupMask(mesh, obj, defgrpName);
  const nextPos = new Float32Array(mesh.positionsBlender);

  for (let v = 0; v < mesh.totVert; v++) {
    const x = mesh.positionsBlender[v * 3];
    const y = mesh.positionsBlender[v * 3 + 1];
    const z = mesh.positionsBlender[v * 3 + 2];
    const sample = texReader
      ? noise3D(x * freq, y * freq, z * freq)
      : 1.0; // constant uniform offset when no texture assigned (matches Blender!)
    const weight = vgMask ? vgMask[v] : 1.0;
    const delta = (sample - midlevel) * strength * weight;

    if (direction === 0) nextPos[v * 3] += delta;
    else if (direction === 1) nextPos[v * 3 + 1] += delta;
    else if (direction === 2) nextPos[v * 3 + 2] += delta;
    else if (vNormals) {
      nextPos[v * 3] += vNormals[v * 3] * delta;
      nextPos[v * 3 + 1] += vNormals[v * 3 + 1] * delta;
      nextPos[v * 3 + 2] += vNormals[v * 3 + 2] * delta;
    }
  }

  return {
    ...mesh,
    positionsBlender: nextPos,
    legacyNormalsBlender: null,
  };
}

/**
 * Evaluates Geometry Nodes (`NodesModifierData` -> `node_group`) for point scattering
 * and instancing (`GeometryNodeInstanceOnPoints`, `GeometryNodeDistributePointsOnFaces`,
 * `GeometryNodeMeshGrid`, `GeometryNodeMeshLine`, `GeometryNodeObjectInfo`,
 * `GeometryNodeCollectionInfo`, `GeometryNodeTransform`) into `GeoNodesInstanceBatch[]`.
 */
function evaluateGeometryNodesModifier(
  file: BlendFile,
  mod: StructReader,
  sourceMesh: RawMeshData,
  sourceObj: BlendObjectData,
  objects: Map<bigint, BlendObjectData>,
): GeoNodesInstanceBatch[] {
  const ngAddr = mod.ptr('node_group');
  if (ngAddr === 0n) return [];
  const nt = readPointerStruct(file, ngAddr, 'bNodeTree');
  if (!nt) return [];

  const groupName = nt.idName(true) || 'GeometryNodes';
  const offsetMap = new Map<number, bigint>();
  for (const blk of file.blocks) offsetMap.set(blk.dataOffset, blk.oldAddress);

  interface GNNode {
    addr: bigint;
    idname: string;
    idPtr: bigint;
    inputs: Array<{
      addr: bigint;
      name: string;
      type: number;
      floatVal: number | null;
      intVal: number | null;
      vecVal: [number, number, number] | null;
      objPtr: bigint;
      colPtr: bigint;
    }>;
  }

  const nodes = new Map<bigint, GNNode>();
  for (const nr of nt.listBase('nodes', 'bNode')) {
    const addr = offsetMap.get(nr.baseOffset);
    if (!addr) continue;
    const inputs = [];
    for (const sr of nr.listBase('inputs', 'bNodeSocket')) {
      const sAddr = offsetMap.get(sr.baseOffset);
      if (!sAddr) continue;
      const stype = sr.int('type', -1);
      const dv = sr.ptr('default_value');
      let floatVal: number | null = null;
      let intVal: number | null = null;
      let vecVal: [number, number, number] | null = null;
      let objPtr = 0n;
      let colPtr = 0n;

      if (dv !== 0n) {
        if (stype === 0) {
          floatVal = readPointerStruct(file, dv, 'bNodeSocketValueFloat')?.float('value', 0) ?? null;
        } else if (stype === 6) {
          intVal = readPointerStruct(file, dv, 'bNodeSocketValueInt')?.int('value', 0) ?? null;
        } else if (stype === 1) {
          const arr = readPointerStruct(file, dv, 'bNodeSocketValueVector')?.floatArray('value') ?? [];
          if (arr.length >= 3) vecVal = [arr[0], arr[1], arr[2]];
        } else {
          // Object / Collection socket values (bNodeSocketValueObject / bNodeSocketValueCollection)
          const objVal = readPointerStruct(file, dv, 'bNodeSocketValueObject');
          if (objVal) objPtr = objVal.ptr('value');
          const colVal = readPointerStruct(file, dv, 'bNodeSocketValueCollection');
          if (colVal) colPtr = colVal.ptr('value');
        }
      }

      inputs.push({
        addr: sAddr,
        name: sr.string('name'),
        type: stype,
        floatVal,
        intVal,
        vecVal,
        objPtr,
        colPtr,
      });
    }
    nodes.set(addr, { addr, idname: nr.string('idname'), idPtr: nr.ptr('id'), inputs });
  }

  const linkByTo = new Map<bigint, bigint>();
  for (const lr of nt.listBase('links', 'bNodeLink')) {
    const fn = lr.ptr('fromnode');
    const ts = lr.ptr('tosock');
    if (fn !== 0n && ts !== 0n) linkByTo.set(ts, fn);
  }

  interface PointSample {
    pos: [number, number, number];
    rot: [number, number, number];
    scale: [number, number, number];
  }

  const evalPoints = (nodeAddr: bigint, depth = 0): PointSample[] => {
    if (depth > 8) return [];
    const n = nodes.get(nodeAddr);
    if (!n) return [];

    if (n.idname === 'NodeGroupInput') {
      // Emit source mesh vertices as points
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
      const sizeX = n.inputs.find((s) => s.name === 'Size X')?.floatVal ?? 1;
      const sizeY = n.inputs.find((s) => s.name === 'Size Y')?.floatVal ?? 1;
      const vx = Math.max(1, Math.min(100, n.inputs.find((s) => s.name === 'Vertices X')?.intVal ?? 3));
      const vy = Math.max(1, Math.min(100, n.inputs.find((s) => s.name === 'Vertices Y')?.intVal ?? 3));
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
      const count = Math.max(1, Math.min(2000, n.inputs.find((s) => s.name === 'Count')?.intVal ?? 10));
      const start = n.inputs.find((s) => s.name === 'Start Location')?.vecVal ?? [0, 0, 0];
      const off = n.inputs.find((s) => s.name === 'Offset')?.vecVal ?? [0, 0, 1];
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
      const density = Math.max(0.01, Math.min(1000, n.inputs.find((s) => s.name === 'Density')?.floatVal ?? 10));
      const seed = n.inputs.find((s) => s.name === 'Seed')?.intVal ?? 0;
      let rngState = (seed ^ 0x9e3779b9) >>> 0;
      const rand = () => {
        rngState = (rngState * 1664525 + 1013904223) >>> 0;
        return rngState / 4294967296;
      };

      const pts: PointSample[] = [];
      const pos = sourceMesh.positionsBlender;
      const maxPts = 4000;
      for (let p = 0; p < sourceMesh.totPoly && pts.length < maxPts; p++) {
        const s = sourceMesh.polyLoopStarts[p];
        const c = sourceMesh.polyLoopCounts[p];
        if (c < 3) continue;
        const i0 = sourceMesh.loopVerts[s] * 3;
        for (let k = 1; k < c - 1 && pts.length < maxPts; k++) {
          const i1 = sourceMesh.loopVerts[s + k] * 3;
          const i2 = sourceMesh.loopVerts[s + k + 1] * 3;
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
      const geoSock = n.inputs.find((s) => s.name === 'Geometry');
      const srcAddr = geoSock ? linkByTo.get(geoSock.addr) : undefined;
      if (!srcAddr) return [];
      const basePts = evalPoints(srcAddr, depth + 1);
      const t = n.inputs.find((s) => s.name === 'Translation')?.vecVal ?? [0, 0, 0];
      const r = n.inputs.find((s) => s.name === 'Rotation')?.vecVal ?? [0, 0, 0];
      const sc = n.inputs.find((s) => s.name === 'Scale')?.vecVal ?? [1, 1, 1];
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
    const n = nodes.get(nodeAddr);
    if (!n) return null;
    if (n.idname === 'GeometryNodeObjectInfo') {
      const objSock = n.inputs.find((s) => s.name === 'Object');
      const ptr = objSock?.objPtr || n.idPtr;
      if (ptr !== 0n) return objects.get(ptr) ?? null;
    }
    if (n.idname === 'GeometryNodeCollectionInfo') {
      const colSock = n.inputs.find((s) => s.name === 'Collection');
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

  for (const node of nodes.values()) {
    if (node.idname !== 'GeometryNodeInstanceOnPoints') continue;
    const ptsSock = node.inputs.find((s) => s.name === 'Points');
    const instSock = node.inputs.find((s) => s.name === 'Instance');
    const rotSock = node.inputs.find((s) => s.name === 'Rotation');
    const scaleSock = node.inputs.find((s) => s.name === 'Scale');

    const ptsSrc = ptsSock ? linkByTo.get(ptsSock.addr) : undefined;
    const instSrc = instSock ? linkByTo.get(instSock.addr) : undefined;
    if (!ptsSrc || !instSrc) continue;

    const points = evalPoints(ptsSrc, 0);
    const targetObj = resolveInstanceObject(instSrc);
    if (!targetObj || targetObj.type !== 'MESH' || points.length === 0) continue;

    const baseRot = rotSock?.vecVal ?? [0, 0, 0];
    const baseScale = scaleSock?.vecVal ?? [1, 1, 1];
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
      const worldInstG = blenderMatrixToGltf(worldInstB);
      matricesGltf.set(worldInstG, i * 16);
    }

    batches.push({
      sourceObjectName: sourceObj.name,
      instanceObjectAddress: targetObj.address,
      instanceMeshAddress: targetObj.dataAddress,
      matricesGltf,
      count: points.length,
      nodeGroupName: groupName,
    });
  }

  return batches;
}

/**
 * Evaluates all enabled pure-TS modifiers on an object (`Mirror`, `Array`, `Solidify`,
 * `Subsurf`, `Displace`, and `NodesModifierData` Geometry Nodes instancing).
 */
export function evaluateObjectModifiers(
  file: BlendFile,
  obj: BlendObjectData,
  baseMesh: RawMeshData,
  objects: Map<bigint, BlendObjectData>,
  warnings: BlendWarning[],
  extensions: PlugBlendExtensionRegistry = defaultExtensionRegistry,
): {
  mesh: RawMeshData;
  modified: boolean;
  evaluatedCount: number;
  geoNodesBatches: GeoNodesInstanceBatch[];
} {
  const obBlock = file.blockByAddress.get(obj.address);
  if (!obBlock) return { mesh: baseMesh, modified: false, evaluatedCount: 0, geoNodesBatches: [] };
  const obReader = readBlockStruct(file, obBlock);
  if (!obReader) return { mesh: baseMesh, modified: false, evaluatedCount: 0, geoNodesBatches: [] };

  const modReaders = obReader.listBase('modifiers');
  if (modReaders.length === 0) {
    return { mesh: baseMesh, modified: false, evaluatedCount: 0, geoNodesBatches: [] };
  }

  let current = baseMesh;
  let modified = false;
  let evaluatedCount = 0;
  const geoNodesBatches: GeoNodesInstanceBatch[] = [];

  for (let i = 0; i < modReaders.length; i++) {
    const mr = modReaders[i];
    const md = mr.sub('modifier') ?? mr;
    const mode = md.int('mode', 3);
    const enabled = (mode & 1) !== 0 || (mode & 2) !== 0; // Realtime or Render
    if (!enabled) continue;

    const structName = mr.struct.name;
    const modName = md.string('name') || structName;
    const modInfo = obj.modifiers[i];

    // Check registered custom ModifierEvaluator plugins first (higher priority overrides built-ins)
    const pluginEvaluators = extensions.getModifierEvaluators(structName);
    let handledByPlugin = false;
    for (const plugin of pluginEvaluators) {
      const updated = plugin.evaluate({
        objectName: obj.name,
        modifier: modInfo ?? {
          name: modName,
          type: structName,
          enabledViewport: (mode & 1) !== 0,
          enabledRender: (mode & 2) !== 0,
          evaluated: false,
        },
        mesh: rawMeshToEditable(current),
        customProperties: obj.customProperties,
        warnings,
      });
      if (updated) {
        current = editableToRawMesh(current, updated);
        modified = true;
        evaluatedCount++;
        if (modInfo) modInfo.evaluated = true;
        handledByPlugin = true;
        break;
      }
    }
    if (handledByPlugin) continue;

    switch (structName) {
      case 'MirrorModifierData':
        current = applyMirrorModifier(current, mr, obj, objects);
        modified = true;
        evaluatedCount++;
        if (modInfo) modInfo.evaluated = true;
        break;
      case 'ArrayModifierData':
        current = applyArrayModifier(current, mr, obj, objects);
        modified = true;
        evaluatedCount++;
        if (modInfo) modInfo.evaluated = true;
        break;
      case 'SolidifyModifierData':
        current = applySolidifyModifier(current, mr, obj);
        modified = true;
        evaluatedCount++;
        if (modInfo) modInfo.evaluated = true;
        break;
      case 'SubsurfModifierData':
        current = applySubsurfModifier(current, mr);
        modified = true;
        evaluatedCount++;
        if (modInfo) modInfo.evaluated = true;
        break;
      case 'DisplaceModifierData':
        current = applyDisplaceModifier(file, current, mr, obj);
        modified = true;
        evaluatedCount++;
        if (modInfo) modInfo.evaluated = true;
        break;
      case 'NodesModifierData': {
        const ngAddr = mr.ptr('node_group');
        const ngReader = ngAddr !== 0n ? readPointerStruct(file, ngAddr, 'bNodeTree', mr.ownerAddress) : null;
        const nodeGroupName = ngReader?.idName(true) ?? modName;

        // Invoke registered GeometryNodeHook plugins if present
        let handledByGeoHook = false;
        const geoHooks = extensions.getGeometryNodeHooks(nodeGroupName);
        for (const hook of geoHooks) {
          const ctx = {
            objectName: obj.name,
            modifierName: modName,
            nodeGroupName,
            inputMesh: rawMeshToEditable(current),
            customProperties: obj.customProperties,
            warnings,
          };
          if (hook.matches && !hook.matches(ctx)) continue;
          const res = hook.evaluate(ctx);
          if (res) {
            if (res.mesh) {
              current = editableToRawMesh(current, res.mesh);
              modified = true;
            }
            if (res.instances && res.instances.length > 0) {
              geoNodesBatches.push(...res.instances);
            }
            evaluatedCount++;
            if (modInfo) modInfo.evaluated = true;
            handledByGeoHook = true;
            break;
          }
        }
        if (handledByGeoHook) break;

        const batches = evaluateGeometryNodesModifier(file, mr, current, obj, objects);
        if (batches.length > 0) {
          geoNodesBatches.push(...batches);
          evaluatedCount++;
          if (modInfo) modInfo.evaluated = true;
        } else {
          warnings.push({
            code: 'UNAPPLIED_MODIFIER',
            message: `Object "${obj.name}" uses Geometry Nodes group "${nodeGroupName}" without a matching GeometryNodeHook; base mesh preserved.`,
            objectName: obj.name,
            modifierType: structName,
          });
        }
        break;
      }
      case 'ArmatureModifierData':
        // Handled natively via skin bindings + inverseBindMatrices
        if (modInfo) modInfo.evaluated = true;
        break;
      default:
        warnings.push({
          code: 'UNAPPLIED_MODIFIER',
          message: `Object "${obj.name}" has modifier "${modName}" (${structName}) not evaluated in pure TS; base geometry preserved.`,
          objectName: obj.name,
          modifierType: structName,
        });
        break;
    }
  }

  return { mesh: current, modified, evaluatedCount, geoNodesBatches };
}
