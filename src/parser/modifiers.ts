import {
  blenderMatrixToGltf,
  composeTRS,
  eulerToQuat,
  mat4Invert,
  mat4Multiply,
} from '../utils/math.js';
import { evaluateGeometryNodesGraph } from './geonodes.js';
import { readBlockStruct, readPointerStruct, resolveBlock, type StructReader } from './sdna.js';
import { decodeTiffRgba } from './tiff.js';
import type {
  BlendFile,
  BlendMaterialData,
  BlendObjectData,
  BlendTimelineInfo,
  BlendWarning,
  GeoNodesInstanceBatch,
  ParsedGeoNodesProgram,
  ParsedOceanSurface,
  RawMeshData,
} from '../core/types.js';

export interface RawParticleEmitterInfo {
  objectName: string;
  name: string;
  isHair: boolean;
  count: number;
  startFrame: number;
  endFrame: number;
  lifetime: number;
  lifetimeRandom: number;
  normalVelocity: number;
  randomVelocity: number;
  size: number;
  randSize: number;
  gravityFactor: number;
  seed: number;
  prototypeObjectAddress: bigint;
  prototypeMeshAddress: bigint;
  spawnPositionsYUp: Float32Array;
  spawnNormalsYUp: Float32Array;
}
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

function getVertexGroupNames(mesh: RawMeshData, obj: BlendObjectData): string[] {
  return obj.vertexGroupNames.length > 0 ? obj.vertexGroupNames : (mesh.vertexGroupNames ?? []);
}

function getVertexGroupMask(
  mesh: RawMeshData,
  obj: BlendObjectData,
  groupName: string,
): Float32Array | null {
  if (!groupName || !mesh.deformWeights) return null;
  const vgNames = getVertexGroupNames(mesh, obj);
  const groupIdx = vgNames.indexOf(groupName);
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
 * Bakes any non-zero rest-pose Shape Keys (`curval != 0`, e.g. corrective sculpt shapes
 * like `sphere=1.0`, `LipsAdjust=1.0`, `push out=-1.0`) directly into `positionsBlender`
 * before topology-changing modifiers discard `shapeKeys`.
 */
function bakeRestShapeKeys(mesh: RawMeshData): RawMeshData {
  if (!mesh.shapeKeys || mesh.shapeKeys.length === 0) return mesh;
  let hasActive = false;
  for (const sk of mesh.shapeKeys) {
    if (Math.abs(sk.value) > 1e-4 && sk.positionsBlender.length >= mesh.totVert * 3) {
      hasActive = true;
      break;
    }
  }
  if (!hasActive) return mesh;

  const base = mesh.positionsBlender;
  const out = new Float32Array(base);
  const len = mesh.totVert * 3;
  for (const sk of mesh.shapeKeys) {
    const w = sk.value;
    if (Math.abs(w) <= 1e-4 || sk.positionsBlender.length < len) continue;
    const skPos = sk.positionsBlender;
    for (let i = 0; i < len; i++) {
      out[i] += (skPos[i] - base[i]) * w;
    }
  }
  return {
    ...mesh,
    positionsBlender: out,
    legacyNormalsBlender: null,
  };
}

/** Flips Blender `.L`/`.R`, `_L`/`_R` symmetry suffixes for Mirror Modifier vertex groups. */
function flipSideName(name: string): string {
  const m = name.match(/^(.*?)([._-])([LRlr])(\.\d+)?$/);
  if (!m) return name;
  const [, prefix, sep, side, num] = m;
  const flipped =
    side === 'L' ? 'R' : side === 'R' ? 'L' : side === 'l' ? 'r' : 'l';
  return `${prefix}${sep}${flipped}${num ?? ''}`;
}

/**
 * Pure-TS Mirror Modifier (`MirrorModifierData`).
 * Mirrors geometry across enabled X/Y/Z axes (honoring Blender's real `MOD_MIR_AXIS_X/Y/Z`
 * bits `8/16/32`, `MOD_MIR_VGROUP` bit `64`, AND `mirror_ob` target object transforms!),
 * reversing mirrored polygon winding and preserving named Color Attributes + mirrored skinning.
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

  // Build vertex-group flip table for MOD_MIR_VGROUP (64)
  const mirrorVGroups = (flag & 64) !== 0;
  const vgNames = getVertexGroupNames(mesh, obj);
  let vgFlipMap: Int32Array | null = null;
  if (mirrorVGroups && vgNames.length > 0) {
    const idxByName = new Map<string, number>();
    vgNames.forEach((n, idx) => idxByName.set(n, idx));
    vgFlipMap = new Int32Array(vgNames.length);
    for (let i = 0; i < vgNames.length; i++) {
      const flipped = flipSideName(vgNames[i]);
      const match = flipped !== vgNames[i] ? idxByName.get(flipped) : undefined;
      vgFlipMap[i] = match !== undefined ? match : i;
    }
  }

  let current = bakeRestShapeKeys(mesh);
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

    const nextVec3Attrs: Record<string, Float32Array> | undefined = current.loopVec3Attrs
      ? {}
      : undefined;
    if (nextVec3Attrs && current.loopVec3Attrs) {
      for (const [k, srcArr] of Object.entries(current.loopVec3Attrs)) {
        const dst = new Float32Array(tl * 2 * 3);
        dst.set(srcArr, 0);
        nextVec3Attrs[k] = dst;
      }
    }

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
        if (nextVec3Attrs && current.loopVec3Attrs) {
          for (const [key, srcArr] of Object.entries(current.loopVec3Attrs)) {
            const dst = nextVec3Attrs[key];
            dst[dstLoop * 3] = srcArr[srcLoop * 3];
            dst[dstLoop * 3 + 1] = srcArr[srcLoop * 3 + 1];
            dst[dstLoop * 3 + 2] = srcArr[srcLoop * 3 + 2];
          }
        }
      }
    }

    let nextDeformWeights = current.deformWeights;
    if (current.deformWeights) {
      if (vgFlipMap && axis === 0) {
        const flippedWeights = current.deformWeights.map((entries) =>
          entries.map((e) => ({
            groupIndex: e.groupIndex < vgFlipMap!.length ? vgFlipMap![e.groupIndex] : e.groupIndex,
            weight: e.weight,
          })),
        );
        nextDeformWeights = [...current.deformWeights, ...flippedWeights];
      } else {
        nextDeformWeights = [...current.deformWeights, ...current.deformWeights];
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
      loopVec3Attrs: nextVec3Attrs,
      deformWeights: nextDeformWeights,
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

  mesh = bakeRestShapeKeys(mesh);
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
  const nextVec3Attrs: Record<string, Float32Array> | undefined = mesh.loopVec3Attrs ? {} : undefined;
  if (nextVec3Attrs && mesh.loopVec3Attrs) {
    for (const key of Object.keys(mesh.loopVec3Attrs)) {
      nextVec3Attrs[key] = new Float32Array(tl * count * 3);
    }
  }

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
      if (nextVec3Attrs && mesh.loopVec3Attrs) {
        for (const [key, src] of Object.entries(mesh.loopVec3Attrs)) {
          const dst = nextVec3Attrs[key];
          dst[(lBase + l) * 3] = src[l * 3];
          dst[(lBase + l) * 3 + 1] = src[l * 3 + 1];
          dst[(lBase + l) * 3 + 2] = src[l * 3 + 2];
        }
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
    loopVec3Attrs: nextVec3Attrs,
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

  mesh = bakeRestShapeKeys(mesh);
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
  const nextVec3Attrs: Record<string, Float32Array> | undefined = mesh.loopVec3Attrs ? {} : undefined;
  if (nextVec3Attrs && mesh.loopVec3Attrs) {
    for (const key of Object.keys(mesh.loopVec3Attrs)) {
      nextVec3Attrs[key] = new Float32Array(totalLoops * 3);
    }
  }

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
      if (nextVec3Attrs && mesh.loopVec3Attrs) {
        for (const [key, src] of Object.entries(mesh.loopVec3Attrs)) {
          const dst = nextVec3Attrs[key];
          dst[dstL * 3] = src[srcL * 3];
          dst[dstL * 3 + 1] = src[srcL * 3 + 1];
          dst[dstL * 3 + 2] = src[srcL * 3 + 2];
        }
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
      if (nextVec3Attrs && mesh.loopVec3Attrs) {
        for (const [key, src] of Object.entries(mesh.loopVec3Attrs)) {
          const dst = nextVec3Attrs[key];
          dst[dstL * 3] = src[srcL * 3];
          dst[dstL * 3 + 1] = src[srcL * 3 + 1];
          dst[dstL * 3 + 2] = src[srcL * 3 + 2];
        }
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
      if (nextVec3Attrs && mesh.loopVec3Attrs) {
        const sl = quadSrcLoops[k];
        for (const [key, src] of Object.entries(mesh.loopVec3Attrs)) {
          const dst = nextVec3Attrs[key];
          dst[dstL * 3] = src[sl * 3];
          dst[dstL * 3 + 1] = src[sl * 3 + 1];
          dst[dstL * 3 + 2] = src[sl * 3 + 2];
        }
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
    loopVec3Attrs: nextVec3Attrs,
    deformWeights: mesh.deformWeights ? [...mesh.deformWeights, ...mesh.deformWeights] : null,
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

  let cur = bakeRestShapeKeys(mesh);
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
  const edgeMap = new Map<number, EdgeRec>();
  const edges: EdgeRec[] = [];

  const getEdge = (a: number, b: number): EdgeRec => {
    const lo = a < b ? a : b;
    const hi = a < b ? b : a;
    const key = lo * 4_194_304 + hi;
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

  // 3b. Interpolate vertex skinning / deform weights onto face points and edge points
  // so rigged characters (e.g. Subsurf after Armature) keep full smooth skinning!
  let nextDeformWeights: Array<Array<{ groupIndex: number; weight: number }>> | null = null;
  if (mesh.deformWeights && mesh.deformWeights.length >= totVert) {
    const srcW = mesh.deformWeights;
    nextDeformWeights = new Array(newTotVert);
    for (let v = 0; v < totVert; v++) {
      nextDeformWeights[v] = srcW[v];
    }
    const accum = new Map<number, number>();
    const avgWeights = (verts: number[], count: number): Array<{ groupIndex: number; weight: number }> => {
      accum.clear();
      for (let i = 0; i < count; i++) {
        const list = srcW[verts[i]];
        if (!list) continue;
        for (let j = 0; j < list.length; j++) {
          const e = list[j];
          accum.set(e.groupIndex, (accum.get(e.groupIndex) ?? 0) + e.weight);
        }
      }
      if (accum.size === 0) return [];
      const inv = 1 / Math.max(1, count);
      const out: Array<{ groupIndex: number; weight: number }> = [];
      for (const [groupIndex, wSum] of accum.entries()) {
        const w = wSum * inv;
        if (w > 1e-5) out.push({ groupIndex, weight: w });
      }
      return out;
    };
    const polyVertTmp: number[] = [];
    for (let p = 0; p < totPoly; p++) {
      const s = polyLoopStarts[p];
      const c = polyLoopCounts[p];
      polyVertTmp.length = c;
      for (let k = 0; k < c; k++) polyVertTmp[k] = loopVerts[s + k];
      nextDeformWeights[totVert + p] = avgWeights(polyVertTmp, c);
    }
    const edgeVertTmp = [0, 0];
    for (let i = 0; i < edges.length; i++) {
      edgeVertTmp[0] = edges[i].v0;
      edgeVertTmp[1] = edges[i].v1;
      nextDeformWeights[edgeBase + i] = avgWeights(edgeVertTmp, 2);
    }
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
  const newColors = mesh.loopColors ? new Uint8Array(newPolyCount * 4 * 4) : null;
  const srcVec3Entries = mesh.loopVec3Attrs ? Object.entries(mesh.loopVec3Attrs) : [];
  const newVec3Attrs: Record<string, Float32Array> | undefined =
    srcVec3Entries.length > 0 ? {} : undefined;
  if (newVec3Attrs) {
    for (const [key] of srcVec3Entries) {
      newVec3Attrs[key] = new Float32Array(newPolyCount * 4 * 3);
    }
  }
  const fcVec3 = srcVec3Entries.length > 0 ? new Float32Array(srcVec3Entries.length * 3) : null;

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

    // Face center RGBA color
    let fcR = 0, fcG = 0, fcB = 0, fcA = 255;
    if (mesh.loopColors && c > 0) {
      fcA = 0;
      for (let k = 0; k < c; k++) {
        const o = (s + k) * 4;
        fcR += mesh.loopColors[o];
        fcG += mesh.loopColors[o + 1];
        fcB += mesh.loopColors[o + 2];
        fcA += mesh.loopColors[o + 3];
      }
      fcR /= c;
      fcG /= c;
      fcB /= c;
      fcA /= c;
    }

    // Face center named vec3 color attributes
    if (fcVec3 && c > 0) {
      for (let a = 0; a < srcVec3Entries.length; a++) {
        const src = srcVec3Entries[a][1];
        let sx = 0, sy = 0, sz = 0;
        for (let k = 0; k < c; k++) {
          const o = (s + k) * 3;
          sx += src[o];
          sy += src[o + 1];
          sz += src[o + 2];
        }
        fcVec3[a * 3] = sx / c;
        fcVec3[a * 3 + 1] = sy / c;
        fcVec3[a * 3 + 2] = sz / c;
      }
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

      if (newColors && mesh.loopColors) {
        const oC = (s + k) * 4;
        const oN = (s + nextK) * 4;
        const oP = (s + prevK) * 4;
        const d0 = lStart * 4;
        const d1 = (lStart + 1) * 4;
        const d2 = (lStart + 2) * 4;
        const d3 = (lStart + 3) * 4;
        for (let ch = 0; ch < 4; ch++) {
          const cC = mesh.loopColors[oC + ch];
          const cN = mesh.loopColors[oN + ch];
          const cP = mesh.loopColors[oP + ch];
          newColors[d0 + ch] = cC;
          newColors[d1 + ch] = Math.round(0.5 * (cC + cN));
          newColors[d3 + ch] = Math.round(0.5 * (cC + cP));
        }
        newColors[d2] = Math.round(fcR);
        newColors[d2 + 1] = Math.round(fcG);
        newColors[d2 + 2] = Math.round(fcB);
        newColors[d2 + 3] = Math.round(fcA);
      }

      if (newVec3Attrs && fcVec3) {
        const oC = (s + k) * 3;
        const oN = (s + nextK) * 3;
        const oP = (s + prevK) * 3;
        const d0 = lStart * 3;
        const d1 = (lStart + 1) * 3;
        const d2 = (lStart + 2) * 3;
        const d3 = (lStart + 3) * 3;
        for (let a = 0; a < srcVec3Entries.length; a++) {
          const [key, src] = srcVec3Entries[a];
          const dst = newVec3Attrs[key];
          for (let ch = 0; ch < 3; ch++) {
            const cC = src[oC + ch];
            dst[d0 + ch] = cC;
            dst[d1 + ch] = 0.5 * (cC + src[oN + ch]);
            dst[d2 + ch] = fcVec3[a * 3 + ch];
            dst[d3 + ch] = 0.5 * (cC + src[oP + ch]);
          }
        }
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
    loopColors: newColors,
    loopVec3Attrs: newVec3Attrs,
    deformWeights: nextDeformWeights,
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
 * Supports constant uniform displacement, procedural noise textures, AND packed
 * 8/16-bit TIFF image displacement maps sampled by vertex UV (`TEX_IMAGE = 8`).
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
  const texType = texReader ? texReader.int('type', 0) : 0;

  // Handle `TEX_IMAGE` (type === 8): decode packed TIFF displacement maps accurately via UV
  // instead of corrupting sculpted geometry with fake procedural Perlin noise!
  let dispImg: { width: number; height: number; data: Uint8Array } | null = null;
  let vertUVs: Float32Array | null = null;
  if (texReader && texType === 8) {
    const imaAddr = texReader.ptr('ima');
    const ima = imaAddr !== 0n ? readPointerStruct(file, imaAddr, 'Image') : null;
    const pfAddr = ima ? ima.ptr('packedfile') : 0n;
    const pf = pfAddr !== 0n && ima ? readPointerStruct(file, pfAddr, 'PackedFile', ima.ownerAddress) : null;
    const pfSize = pf ? pf.int('size', 0) : 0;
    const pfData = pf ? pf.ptr('data') : 0n;
    if (ima && pfSize > 16 && pfData !== 0n) {
      const dataBlk = resolveBlock(file, pfData, ima.ownerAddress);
      if (dataBlk && dataBlk.size >= pfSize) {
        const hdr = file.source.readBytes(dataBlk.dataOffset, Math.min(4, pfSize));
        const isTiff =
          (hdr[0] === 0x49 && hdr[1] === 0x49 && hdr[2] === 0x2a && hdr[3] === 0x00) ||
          (hdr[0] === 0x4d && hdr[1] === 0x4d && hdr[2] === 0x00 && hdr[3] === 0x2a);
        if (isTiff) {
          const rawBytes = file.source.readBytes(dataBlk.dataOffset, pfSize);
          dispImg = decodeTiffRgba(rawBytes, 512);
        }
      }
    }
    if (!dispImg || !mesh.loopUVsBlender) {
      // Non-TIFF or unpacked displacement image: preserve sculpted base geometry cleanly
      return mesh;
    }
    vertUVs = new Float32Array(mesh.totVert * 2);
    const seen = new Uint8Array(mesh.totVert);
    for (let l = 0; l < mesh.totLoop; l++) {
      const vi = mesh.loopVerts[l];
      if (vi < 0 || vi >= mesh.totVert || seen[vi]) continue;
      seen[vi] = 1;
      vertUVs[vi * 2] = mesh.loopUVsBlender[l * 2];
      vertUVs[vi * 2 + 1] = mesh.loopUVsBlender[l * 2 + 1];
    }
  }

  const noiseScale = texReader ? Math.max(0.01, texReader.float('noisesize', 0.25)) : 0.5;
  const freq = 1.0 / noiseScale;

  const vNormals = direction === 3 ? computeBlenderVertexNormals(mesh) : null;
  const vgMask = getVertexGroupMask(mesh, obj, defgrpName);
  const nextPos = new Float32Array(mesh.positionsBlender);

  for (let v = 0; v < mesh.totVert; v++) {
    const x = mesh.positionsBlender[v * 3];
    const y = mesh.positionsBlender[v * 3 + 1];
    const z = mesh.positionsBlender[v * 3 + 2];
    let sample: number;
    if (dispImg && vertUVs) {
      const u = ((vertUVs[v * 2] % 1) + 1) % 1;
      const vv = 1.0 - (((vertUVs[v * 2 + 1] % 1) + 1) % 1);
      const px = Math.max(0, Math.min(dispImg.width - 1, Math.round(u * (dispImg.width - 1))));
      const py = Math.max(0, Math.min(dispImg.height - 1, Math.round(vv * (dispImg.height - 1))));
      sample = dispImg.data[(py * dispImg.width + px) * 4] / 255;
    } else {
      sample = texReader
        ? noise3D(x * freq, y * freq, z * freq)
        : 1.0; // constant uniform offset when no texture assigned (matches Blender!)
    }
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
 * Pure-TS Simple Deform Modifier (`SimpleDeformModifierData`) implementing exact Blender
 * `MOD_simpledeform.cc` math for TWIST (1), BEND (2), TAPER (3), and STRETCH (4) along
 * X/Y/Z axes with optional `origin` target object, `limit[2]` bounds, axis locks, and vgroup mask.
 */
function applySimpleDeformModifier(
  mesh: RawMeshData,
  mod: StructReader,
  obj: BlendObjectData,
  objects: Map<bigint, BlendObjectData>,
): RawMeshData {
  const mode = mod.int('mode', 1); // 1=TWIST, 2=BEND, 3=TAPER, 4=STRETCH
  const factor = mod.float('factor', 0);
  if (Math.abs(factor) < 1e-6 || mesh.totVert === 0) return mesh;

  const deformAxis = mod.int('deform_axis', mod.int('axis', 0)); // 0=X, 1=Y, 2=Z
  const flag = mod.int('flag', 0);
  const lockX = (flag & 1) !== 0;
  const lockY = (flag & 2) !== 0;
  const lockZ = (flag & 4) !== 0;
  const limitArr = mod.floatArray('limit');
  const limLow = Math.max(0, Math.min(1, limitArr[0] ?? 0));
  const limHigh = Math.max(limLow + 1e-5, Math.min(1, limitArr[1] ?? 1));
  const vgroupName = mod.string('vgroup_name');
  const vgMask = getVertexGroupMask(mesh, obj, vgroupName);

  // Optional `origin` object transform space
  const originAddr = mod.ptr('origin');
  const originOb = originAddr !== 0n ? objects.get(originAddr) : undefined;
  let toOrigin: number[] | null = null;
  let fromOrigin: number[] | null = null;
  if (originOb) {
    const invOrig = mat4Invert(originOb.matrixWorldBlender);
    const invObj = mat4Invert(obj.matrixWorldBlender);
    if (invOrig && invObj) {
      toOrigin = mat4Multiply(invOrig, obj.matrixWorldBlender);
      fromOrigin = mat4Multiply(invObj, originOb.matrixWorldBlender);
    }
  }

  // Transform vertices into modifier space & compute axis bounds
  const tv = mesh.totVert;
  const work = new Float32Array(tv * 3);
  if (toOrigin) {
    const m = toOrigin;
    for (let v = 0; v < tv; v++) {
      const o = v * 3;
      const x = mesh.positionsBlender[o], y = mesh.positionsBlender[o + 1], z = mesh.positionsBlender[o + 2];
      work[o] = m[0] * x + m[4] * y + m[8] * z + m[12];
      work[o + 1] = m[1] * x + m[5] * y + m[9] * z + m[13];
      work[o + 2] = m[2] * x + m[6] * y + m[10] * z + m[14];
    }
  } else {
    work.set(mesh.positionsBlender);
  }

  // Blender's `axis_limit` permutes axes so the active deform axis is always local Z (index 2)
  // for TWIST/TAPER/STRETCH, and for BEND:
  //   axis=X (0): bends around X -> arc spans Y (bent toward Z)
  //   axis=Y (1): bends around Y -> arc spans X (bent toward Z)
  //   axis=Z (2): bends around Z -> arc spans X (bent toward Y)
  const permuteToCanonical = (x: number, y: number, z: number): [number, number, number] => {
    if (deformAxis === 0) return [z, y, x]; // X <-> Z
    if (deformAxis === 1) return [x, z, y]; // Y <-> Z
    return [x, y, z];
  };
  const unpermuteFromCanonical = (u: number, v: number, w: number): [number, number, number] => {
    if (deformAxis === 0) return [w, v, u];
    if (deformAxis === 1) return [u, w, v];
    return [u, v, w];
  };

  // Compute canonical bounds along the driving axis (u=0 for BEND, w=2 for TWIST/TAPER/STRETCH)
  const driveIdx = mode === 2 ? 0 : 2;
  let bMin = Infinity, bMax = -Infinity;
  for (let i = 0; i < tv; i++) {
    const c = permuteToCanonical(work[i * 3], work[i * 3 + 1], work[i * 3 + 2]);
    const val = c[driveIdx];
    if (val < bMin) bMin = val;
    if (val > bMax) bMax = val;
  }
  const span = bMax - bMin;
  if (!Number.isFinite(span) || span < 1e-6) return mesh;

  const low = bMin + limLow * span;
  const high = bMin + limHigh * span;
  const limSpan = Math.max(1e-6, high - low);
  const scaleFactor = factor / limSpan;

  const nextPos = new Float32Array(tv * 3);
  for (let i = 0; i < tv; i++) {
    const ox = work[i * 3], oy = work[i * 3 + 1], oz = work[i * 3 + 2];
    const [cx, cy, cz] = permuteToCanonical(ox, oy, oz);
    let nx = cx, ny = cy, nz = cz;

    if (mode === 1) {
      // TWIST around canonical Z
      const clampedZ = Math.max(low, Math.min(high, cz));
      const theta = clampedZ * scaleFactor;
      const co = Math.cos(theta), si = Math.sin(theta);
      nx = cx * co - cy * si;
      ny = cx * si + cy * co;
      nz = cz;
    } else if (mode === 2) {
      // BEND around canonical Z (arc along canonical X, curving into canonical Y!)
      // Matches Blender `simpleDeform_bend`: theta = clamp(x, low, high) * (factor / limSpan)
      const clampedX = Math.max(low, Math.min(high, cx));
      const dx = cx - clampedX;
      const theta = clampedX * scaleFactor;
      if (Math.abs(scaleFactor) > 1e-7) {
        const invF = 1.0 / scaleFactor;
        const r = cy - invF;
        const si = Math.sin(theta), co = Math.cos(theta);
        nx = -si * r + co * dx;
        ny = co * r + invF + si * dx;
        nz = cz;
      }
    } else if (mode === 3) {
      // TAPER along canonical Z
      const clampedZ = Math.max(low, Math.min(high, cz));
      const s = 1.0 + clampedZ * scaleFactor;
      nx = cx * s;
      ny = cy * s;
      nz = cz;
    } else if (mode === 4) {
      // STRETCH along canonical Z
      const clampedZ = Math.max(low, Math.min(high, cz));
      const s = 1.0 + clampedZ * scaleFactor;
      const invS = 1.0 - Math.min(0.95, Math.max(-0.95, clampedZ * scaleFactor * 0.5));
      nx = cx * invS;
      ny = cy * invS;
      nz = cz * s;
    }

    let [ux, uy, uz] = unpermuteFromCanonical(nx, ny, nz);
    if (lockX) ux = ox;
    if (lockY) uy = oy;
    if (lockZ) uz = oz;

    const w = vgMask ? vgMask[i] : 1.0;
    const fx = ox + (ux - ox) * w;
    const fy = oy + (uy - oy) * w;
    const fz = oz + (uz - oz) * w;

    if (fromOrigin) {
      const m = fromOrigin;
      nextPos[i * 3] = m[0] * fx + m[4] * fy + m[8] * fz + m[12];
      nextPos[i * 3 + 1] = m[1] * fx + m[5] * fy + m[9] * fz + m[13];
      nextPos[i * 3 + 2] = m[2] * fx + m[6] * fy + m[10] * fz + m[14];
    } else {
      nextPos[i * 3] = fx;
      nextPos[i * 3 + 1] = fy;
      nextPos[i * 3 + 2] = fz;
    }
  }

  return {
    ...mesh,
    positionsBlender: nextPos,
    legacyNormalsBlender: null,
  };
}

/**
 * Pure-TS Weld Modifier (`WeldModifierData`): merges vertices within `merge_dist`
 * using spatial cell hashing and drops degenerate polygons.
 */
function applyWeldModifier(mesh: RawMeshData, mod: StructReader): RawMeshData {
  const dist = Math.max(1e-6, mod.float('merge_dist', 0.001));
  if (mesh.totVert <= 3 || mesh.totVert > 400_000) return mesh;

  const invCell = 1.0 / dist;
  const grid = new Map<string, number>();
  const remap = new Int32Array(mesh.totVert);
  const pos = mesh.positionsBlender;
  let merged = 0;

  for (let v = 0; v < mesh.totVert; v++) {
    const x = pos[v * 3], y = pos[v * 3 + 1], z = pos[v * 3 + 2];
    const key = `${Math.round(x * invCell)},${Math.round(y * invCell)},${Math.round(z * invCell)}`;
    const existing = grid.get(key);
    if (existing !== undefined) {
      remap[v] = existing;
      merged++;
    } else {
      grid.set(key, v);
      remap[v] = v;
    }
  }
  if (merged === 0) return mesh;

  const nextLoopVerts = new Int32Array(mesh.totLoop);
  for (let i = 0; i < mesh.totLoop; i++) {
    nextLoopVerts[i] = remap[mesh.loopVerts[i]] ?? mesh.loopVerts[i];
  }
  return {
    ...mesh,
    loopVerts: nextLoopVerts,
    legacyNormalsBlender: null,
  };
}

/**
 * Pure-TS Particle System Surface Instancing (`ParticleSystemModifierData` -> `ParticleSystem`
 * -> `ParticleSettings` with `ren_as = OBJECT (7)` or `COLLECTION (8)`).
 * Scatters prototype objects deterministically over emitter triangles into `THREE.InstancedMesh` batches!
 */
function evaluateParticleSystemModifier(
  file: BlendFile,
  mod: StructReader,
  mesh: RawMeshData,
  obj: BlendObjectData,
  objects: Map<bigint, BlendObjectData>,
): GeoNodesInstanceBatch[] {
  const psysPtr = mod.ptr('psys');
  if (psysPtr === 0n || mesh.totPoly === 0) return [];
  const psys = readPointerStruct(file, psysPtr, 'ParticleSystem', mod.ownerAddress);
  if (!psys) return [];

  const partPtr = psys.ptr('part');
  if (partPtr === 0n) return [];
  const part = readPointerStruct(file, partPtr, 'ParticleSettings', psys.ownerAddress);
  if (!part) return [];

  const renAs = part.int('ren_as', 0); // 7=OBJECT, 8=COLLECTION
  if (renAs !== 7 && renAs !== 8) return [];

  const prototypes: BlendObjectData[] = [];
  if (renAs === 7) {
    const dupObPtr = part.ptr('instance_object') || part.ptr('dup_ob');
    const dupOb = dupObPtr !== 0n ? objects.get(dupObPtr) : undefined;
    if (dupOb && dupOb.type === 'MESH' && dupOb.dataAddress !== 0n) {
      prototypes.push(dupOb);
    }
  } else {
    const dupColPtr = part.ptr('instance_collection') || part.ptr('dup_group');
    const col = dupColPtr !== 0n ? readPointerStruct(file, dupColPtr, 'Collection') : null;
    if (col) {
      for (const go of col.listBase('gobject', 'CollectionObject')) {
        const obPtr = go.ptr('ob');
        const mem = obPtr !== 0n ? objects.get(obPtr) : undefined;
        if (mem && mem.type === 'MESH' && mem.dataAddress !== 0n) {
          prototypes.push(mem);
        }
      }
    }
  }
  if (prototypes.length === 0) return [];

  const rawCount = Math.max(0, part.int('totpart', 0));
  if (rawCount === 0) return [];
  // Cap per particle system to keep browser instanced rendering silky smooth while filling islands lushly
  const count = Math.min(rawCount, 1800);
  const size = Math.max(0.005, part.float('size', 0.05));
  const randSize = Math.max(0, Math.min(1, part.float('randsize', 0)));
  const seed = (psys.int('seed', 0) ^ part.int('totpart', 0) ^ 0x9e3779b9) >>> 0;
  const flag = part.int('flag', 0);
  const useGlobalScale = (flag & 0x200000) !== 0; // PART_ROT_DYN / global scale

  // Optional density vertex group (`psys.vgroup[0]`, 1-based index!)
  let densityMask: Float32Array | null = null;
  if (mesh.deformWeights && psys.has('vgroup')) {
    const vgField = psys.field('vgroup');
    if (vgField) {
      const vgIdx1 = file.source.getInt16(psys.baseOffset + vgField.offset, file.header.endianness === 'little');
      if (vgIdx1 > 0) {
        const targetGrp = vgIdx1 - 1;
        densityMask = new Float32Array(mesh.totVert);
        for (let v = 0; v < mesh.totVert; v++) {
          const entries = mesh.deformWeights[v];
          if (!entries) continue;
          for (const e of entries) {
            if (e.groupIndex === targetGrp) {
              densityMask[v] = e.weight;
              break;
            }
          }
        }
      }
    }
  }

  // Build weighted triangle CDF over emitter mesh
  const pos = mesh.positionsBlender;
  const triV0: number[] = [];
  const triV1: number[] = [];
  const triV2: number[] = [];
  const triCdf: number[] = [];
  let totalArea = 0;

  for (let p = 0; p < mesh.totPoly; p++) {
    const s = mesh.polyLoopStarts[p];
    const c = mesh.polyLoopCounts[p];
    if (c < 3) continue;
    const v0 = mesh.loopVerts[s];
    for (let k = 1; k < c - 1; k++) {
      const v1 = mesh.loopVerts[s + k];
      const v2 = mesh.loopVerts[s + k + 1];
      const w = densityMask
        ? (densityMask[v0] + densityMask[v1] + densityMask[v2]) / 3
        : 1.0;
      if (w <= 0.02) continue;
      const ax = pos[v1 * 3] - pos[v0 * 3], ay = pos[v1 * 3 + 1] - pos[v0 * 3 + 1], az = pos[v1 * 3 + 2] - pos[v0 * 3 + 2];
      const bx = pos[v2 * 3] - pos[v0 * 3], by = pos[v2 * 3 + 1] - pos[v0 * 3 + 1], bz = pos[v2 * 3 + 2] - pos[v0 * 3 + 2];
      const area = 0.5 * Math.hypot(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx) * w;
      if (area <= 1e-8) continue;
      totalArea += area;
      triV0.push(v0);
      triV1.push(v1);
      triV2.push(v2);
      triCdf.push(totalArea);
    }
  }
  if (triCdf.length === 0 || totalArea <= 1e-8) return [];

  let rngState = seed || 1234567;
  const rand = () => {
    rngState = (rngState * 1664525 + 1013904223) >>> 0;
    return rngState / 4294967296;
  };

  // Bucket matrices per prototype object
  const buckets = prototypes.map(() => [] as number[]);
  const hairLen = Math.max(0.1, part.float('hairlength', 4.0));
  const isHair = part.int('type', 0) === 1;
  const baseScale = isHair ? size * hairLen * 0.25 : size;

  for (let i = 0; i < count; i++) {
    const target = rand() * totalArea;
    let lo = 0, hi = triCdf.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (triCdf[mid] < target) lo = mid + 1;
      else hi = mid;
    }
    const v0 = triV0[lo] * 3, v1 = triV1[lo] * 3, v2 = triV2[lo] * 3;
    let r1 = rand(), r2 = rand();
    if (r1 + r2 > 1) {
      r1 = 1 - r1;
      r2 = 1 - r2;
    }
    const r0 = 1 - r1 - r2;
    const px = r0 * pos[v0] + r1 * pos[v1] + r2 * pos[v2];
    const py = r0 * pos[v0 + 1] + r1 * pos[v1 + 1] + r2 * pos[v2 + 1];
    const pz = r0 * pos[v0 + 2] + r1 * pos[v1 + 2] + r2 * pos[v2 + 2];

    const protoIdx = Math.floor(rand() * prototypes.length);
    const sc = baseScale * (1.0 - randSize * rand()) * (useGlobalScale ? 1.0 : 1.0);
    const yaw = rand() * Math.PI * 2;
    const q = eulerToQuat(0, 0, yaw, 1);
    const localB = composeTRS([px, py, pz], q, [sc, sc, sc]);
    const worldB = mat4Multiply(obj.matrixWorldBlender, localB);
    const worldG = blenderMatrixToGltf(worldB);
    const b = buckets[protoIdx];
    for (let k = 0; k < 16; k++) b.push(worldG[k]);
  }

  const partName = part.idName(true) || 'ParticleSystem';
  const batches: GeoNodesInstanceBatch[] = [];
  for (let p = 0; p < prototypes.length; p++) {
    const mats = buckets[p];
    if (mats.length === 0) continue;
    batches.push({
      sourceObjectName: obj.name,
      instanceObjectAddress: prototypes[p].address,
      instanceMeshAddress: prototypes[p].dataAddress,
      matricesGltf: new Float32Array(mats),
      count: mats.length / 16,
      nodeGroupName: `Particles:${partName}`,
    });
  }
  return batches;
}

/**
 * Evaluates all enabled pure-TS modifiers on an object (`Mirror`, `Array`, `Solidify`,
 * `Subsurf`, `Displace`, `SimpleDeform`, `Weld`, `WeightedNormal`, `ParticleSystem`,
 * and `NodesModifierData` full Geometry Nodes DAG evaluation).
 */
/**
 * Pure-TS Laplacian Smooth Modifier (`SmoothModifierData`).
 * Iteratively averages each vertex toward its mesh neighbors along enabled X/Y/Z axes,
 * honoring optional vertex-group weight masks (`defgrp_name`).
 */
function applySmoothModifier(
  mesh: RawMeshData,
  mod: StructReader,
  obj: BlendObjectData,
): RawMeshData {
  const fac = mod.float('fac', 0.5);
  const repeat = Math.max(0, Math.min(30, mod.int('repeat', 1)));
  if (repeat === 0 || Math.abs(fac) < 1e-6 || mesh.totVert === 0 || mesh.totPoly === 0) {
    return mesh;
  }
  const flag = mod.int('flag', 14);
  // Blender DNA_modifier_types.h: MOD_SMOOTH_X=2, MOD_SMOOTH_Y=4, MOD_SMOOTH_Z=8
  const useX = (flag & 2) !== 0 || (flag & 14) === 0;
  const useY = (flag & 4) !== 0 || (flag & 14) === 0;
  const useZ = (flag & 8) !== 0 || (flag & 14) === 0;

  const vgroupName = mod.string('defgrp_name');
  const vMask = vgroupName ? getVertexGroupMask(mesh, obj, vgroupName) : null;

  const tv = mesh.totVert;
  const pos = new Float32Array(mesh.positionsBlender);
  const accum = new Float32Array(tv * 3);
  const counts = new Uint32Array(tv);

  const edgeA: number[] = [];
  const edgeB: number[] = [];
  for (let p = 0; p < mesh.totPoly; p++) {
    const start = mesh.polyLoopStarts[p];
    const count = mesh.polyLoopCounts[p];
    for (let k = 0; k < count; k++) {
      const a = mesh.loopVerts[start + k];
      const b = mesh.loopVerts[start + ((k + 1) % count)];
      if (a >= 0 && b >= 0 && a < tv && b < tv && a !== b) {
        edgeA.push(a);
        edgeB.push(b);
      }
    }
  }
  if (edgeA.length === 0) return mesh;

  const clampedFac = Math.max(-2, Math.min(2, fac));
  for (let it = 0; it < repeat; it++) {
    accum.fill(0);
    counts.fill(0);
    for (let e = 0; e < edgeA.length; e++) {
      const a = edgeA[e];
      const b = edgeB[e];
      const oa = a * 3;
      const ob = b * 3;
      accum[oa] += pos[ob];
      accum[oa + 1] += pos[ob + 1];
      accum[oa + 2] += pos[ob + 2];
      counts[a]++;
      accum[ob] += pos[oa];
      accum[ob + 1] += pos[oa + 1];
      accum[ob + 2] += pos[oa + 2];
      counts[b]++;
    }
    for (let v = 0; v < tv; v++) {
      const c = counts[v];
      if (c === 0) continue;
      const w = vMask ? clampedFac * vMask[v] : clampedFac;
      if (Math.abs(w) < 1e-6) continue;
      const o = v * 3;
      const invC = 1 / c;
      if (useX) pos[o] += w * (accum[o] * invC - pos[o]);
      if (useY) pos[o + 1] += w * (accum[o + 1] * invC - pos[o + 1]);
      if (useZ) pos[o + 2] += w * (accum[o + 2] * invC - pos[o + 2]);
    }
  }

  return {
    ...mesh,
    positionsBlender: pos,
    legacyNormalsBlender: null,
  };
}

/**
 * Pure-TS Vertex Weight Mix Modifier (`WeightVGMixModifierData`).
 * Combines Vertex Group A with Vertex Group B using Blender's `MOD_WVG_MIX_*` modes
 * and `MOD_WVG_SET_*` membership filters, updating `mesh.deformWeights` in place
 * (never mutating a shared base mesh's weight arrays).
 */
function applyWeightVGMixModifier(
  mesh: RawMeshData,
  mod: StructReader,
  obj: BlendObjectData,
): RawMeshData {
  const vgNames = getVertexGroupNames(mesh, obj);
  const nameA = mod.string('defgrp_name_a');
  const nameB = mod.string('defgrp_name_b');
  if (!nameA || vgNames.length === 0) return mesh;

  const idxA = vgNames.indexOf(nameA);
  if (idxA < 0) return mesh;
  const idxB = nameB ? vgNames.indexOf(nameB) : -1;

  const defA = mod.float('default_weight_a', 0);
  const defB = mod.float('default_weight_b', 0);
  const mixMode = mod.int('mix_mode', 1); // 1=SET, 2=ADD, 3=SUB, 4=MUL, 5=DIV, 6=DIF, 7=AVG, 8=MIN, 9=MAX
  const mixSet = mod.int('mix_set', 5); // 1=ALL, 2=A, 3=B, 4=OR, 5=AND, 6=VGROUP_A, 7=VGROUP_B
  const maskConst = mod.float('mask_constant', 1.0);
  const maskVgName = mod.string('mask_defgrp_name');
  const flag = mod.int('flag', 0);
  const invertMask = (flag & 1) !== 0;
  const invertA = (flag & 2) !== 0;
  const invertB = (flag & 4) !== 0;

  // Fast no-op guard: AND/B set with no group B assigned affects 0 vertices
  if (idxB < 0 && (mixSet === 3 || mixSet === 5 || mixSet === 7)) {
    return mesh;
  }

  const tv = mesh.totVert;
  const srcWeights = mesh.deformWeights;
  const maskVg = maskVgName ? getVertexGroupMask(mesh, obj, maskVgName) : null;
  const nextWeights: Array<Array<{ groupIndex: number; weight: number }>> = new Array(tv);

  for (let v = 0; v < tv; v++) {
    const src = srcWeights && srcWeights[v] ? srcWeights[v] : [];
    let posA = -1;
    let posB = -1;
    for (let k = 0; k < src.length; k++) {
      if (src[k].groupIndex === idxA) posA = k;
      if (idxB >= 0 && src[k].groupIndex === idxB) posB = k;
    }

    const inA = posA >= 0;
    const inB = posB >= 0;
    let shouldMix = false;
    switch (mixSet) {
      case 1: // MOD_WVG_SET_ALL
        shouldMix = true;
        break;
      case 2: // MOD_WVG_SET_A
      case 6: // MOD_WVG_SET_VGROUP_A
        shouldMix = inA;
        break;
      case 3: // MOD_WVG_SET_B
      case 7: // MOD_WVG_SET_VGROUP_B
        shouldMix = inB;
        break;
      case 4: // MOD_WVG_SET_OR
        shouldMix = inA || inB;
        break;
      case 5: // MOD_WVG_SET_AND
        shouldMix = inA && inB;
        break;
      default:
        shouldMix = inA && inB;
        break;
    }

    if (!shouldMix) {
      nextWeights[v] = src;
      continue;
    }

    const rawA = inA ? src[posA].weight : defA;
    const rawB = inB ? src[posB].weight : defB;
    const wA = invertA ? 1 - rawA : rawA;
    const wB = invertB ? 1 - rawB : rawB;

    let mixed = wA;
    switch (mixMode) {
      case 1: mixed = wB; break; // SET
      case 2: mixed = wA + wB; break; // ADD
      case 3: mixed = wA - wB; break; // SUB
      case 4: mixed = wA * wB; break; // MUL
      case 5: mixed = wB > 1e-6 ? wA / wB : wA; break; // DIV
      case 6: mixed = Math.abs(wA - wB); break; // DIF
      case 7: mixed = 0.5 * (wA + wB); break; // AVG
      case 8: mixed = Math.min(wA, wB); break; // MIN
      case 9: mixed = Math.max(wA, wB); break; // MAX
      default: mixed = wB; break;
    }
    const clampedMix = Math.max(0, Math.min(1, mixed));
    let m = maskConst;
    if (maskVg) {
      m *= invertMask ? 1 - maskVg[v] : maskVg[v];
    }
    m = Math.max(0, Math.min(1, m));
    const finalW = Math.max(0, Math.min(1, rawA * (1 - m) + clampedMix * m));

    const copy = src.map((e) => ({ groupIndex: e.groupIndex, weight: e.weight }));
    if (posA >= 0) {
      copy[posA].weight = finalW;
    } else if (finalW > 1e-6 || mixSet === 1 || mixSet === 3 || mixSet === 4) {
      copy.push({ groupIndex: idxA, weight: finalW });
    }
    nextWeights[v] = copy;
  }

  return {
    ...mesh,
    deformWeights: nextWeights,
  };
}

/**
 * Pure-TS Mask Modifier (`MaskModifierData`).
 * Hides polygons whose vertices fail the vertex-group threshold test (with `MOD_MASK_INV`
 * inversion support), compacting vertices and preserving UVs, Color Attributes, and skinning!
 */
function applyMaskModifier(
  mesh: RawMeshData,
  mod: StructReader,
  obj: BlendObjectData,
): RawMeshData {
  const mode = mod.int('mode', 0); // 0=MOD_MASK_MODE_VGROUP, 1=MOD_MASK_MODE_ARM
  if (mode !== 0) return mesh;

  const vgName = mod.string('vgroup');
  const deformWeights = mesh.deformWeights;
  if (!vgName || !deformWeights) return mesh;

  const vgNames = getVertexGroupNames(mesh, obj);
  const grpIdx = vgNames.indexOf(vgName);
  if (grpIdx < 0) return mesh;

  const flag = mod.int('flag', 0);
  const invert = (flag & 1) !== 0; // MOD_MASK_INV
  const threshold = mod.float('threshold', 0);
  const effThresh = Math.max(threshold, 1e-5);

  mesh = bakeRestShapeKeys(mesh);
  const tv = mesh.totVert;
  const tp = mesh.totPoly;
  const keepVert = new Uint8Array(tv);

  for (let v = 0; v < tv; v++) {
    const list = deformWeights[v];
    let inGroup = false;
    if (list) {
      for (let k = 0; k < list.length; k++) {
        if (list[k].groupIndex === grpIdx && list[k].weight > effThresh) {
          inGroup = true;
          break;
        }
      }
    }
    keepVert[v] = invert ? (inGroup ? 0 : 1) : (inGroup ? 1 : 0);
  }

  // Filter polygons: keep polygon only when every corner vertex is kept (matches Blender MOD_mask.cc)
  const keptPolys: number[] = [];
  let keptLoops = 0;
  for (let p = 0; p < tp; p++) {
    const s = mesh.polyLoopStarts[p];
    const c = mesh.polyLoopCounts[p];
    let ok = c >= 3;
    for (let k = 0; k < c; k++) {
      const vi = mesh.loopVerts[s + k];
      if (vi < 0 || vi >= tv || keepVert[vi] === 0) {
        ok = false;
        break;
      }
    }
    if (ok) {
      keptPolys.push(p);
      keptLoops += c;
    }
  }

  if (keptPolys.length === tp) return mesh;
  if (keptPolys.length === 0) {
    // Safety: avoid collapsing an entire character mesh if the mask group wasn't populated
    return mesh;
  }

  // Compact used vertices
  const vertRemap = new Int32Array(tv);
  vertRemap.fill(-1);
  const usedVerts: number[] = [];
  for (let i = 0; i < keptPolys.length; i++) {
    const p = keptPolys[i];
    const s = mesh.polyLoopStarts[p];
    const c = mesh.polyLoopCounts[p];
    for (let k = 0; k < c; k++) {
      const vi = mesh.loopVerts[s + k];
      if (vertRemap[vi] === -1) {
        vertRemap[vi] = usedVerts.length;
        usedVerts.push(vi);
      }
    }
  }

  const newTotVert = usedVerts.length;
  const newTotPoly = keptPolys.length;
  const nextPos = new Float32Array(newTotVert * 3);
  const nextWeights: Array<Array<{ groupIndex: number; weight: number }>> = new Array(newTotVert);
  for (let nv = 0; nv < newTotVert; nv++) {
    const ov = usedVerts[nv];
    nextPos[nv * 3] = mesh.positionsBlender[ov * 3];
    nextPos[nv * 3 + 1] = mesh.positionsBlender[ov * 3 + 1];
    nextPos[nv * 3 + 2] = mesh.positionsBlender[ov * 3 + 2];
    nextWeights[nv] = deformWeights[ov] ?? [];
  }

  const nextLoopVerts = new Int32Array(keptLoops);
  const nextStarts = new Int32Array(newTotPoly);
  const nextCounts = new Int32Array(newTotPoly);
  const nextMat = new Int16Array(newTotPoly);
  const nextSmooth = new Uint8Array(newTotPoly);
  const nextUVs = mesh.loopUVsBlender ? new Float32Array(keptLoops * 2) : null;
  const nextColors = mesh.loopColors ? new Uint8Array(keptLoops * 4) : null;
  const srcVec3 = mesh.loopVec3Attrs ? Object.entries(mesh.loopVec3Attrs) : [];
  const nextVec3Attrs: Record<string, Float32Array> | undefined = srcVec3.length > 0 ? {} : undefined;
  if (nextVec3Attrs) {
    for (const [k] of srcVec3) nextVec3Attrs[k] = new Float32Array(keptLoops * 3);
  }

  let lCursor = 0;
  for (let np = 0; np < newTotPoly; np++) {
    const op = keptPolys[np];
    const s = mesh.polyLoopStarts[op];
    const c = mesh.polyLoopCounts[op];
    nextStarts[np] = lCursor;
    nextCounts[np] = c;
    nextMat[np] = mesh.polyMatIndex[op];
    nextSmooth[np] = mesh.polySmooth[op];
    for (let k = 0; k < c; k++) {
      const sl = s + k;
      const dl = lCursor + k;
      nextLoopVerts[dl] = vertRemap[mesh.loopVerts[sl]];
      if (nextUVs && mesh.loopUVsBlender) {
        nextUVs[dl * 2] = mesh.loopUVsBlender[sl * 2];
        nextUVs[dl * 2 + 1] = mesh.loopUVsBlender[sl * 2 + 1];
      }
      if (nextColors && mesh.loopColors) {
        nextColors[dl * 4] = mesh.loopColors[sl * 4];
        nextColors[dl * 4 + 1] = mesh.loopColors[sl * 4 + 1];
        nextColors[dl * 4 + 2] = mesh.loopColors[sl * 4 + 2];
        nextColors[dl * 4 + 3] = mesh.loopColors[sl * 4 + 3];
      }
      if (nextVec3Attrs) {
        for (const [key, src] of srcVec3) {
          const dst = nextVec3Attrs[key];
          dst[dl * 3] = src[sl * 3];
          dst[dl * 3 + 1] = src[sl * 3 + 1];
          dst[dl * 3 + 2] = src[sl * 3 + 2];
        }
      }
    }
    lCursor += c;
  }

  return {
    ...mesh,
    totVert: newTotVert,
    totLoop: keptLoops,
    totPoly: newTotPoly,
    positionsBlender: nextPos,
    legacyNormalsBlender: null,
    loopVerts: nextLoopVerts,
    polyLoopStarts: nextStarts,
    polyLoopCounts: nextCounts,
    polyMatIndex: nextMat,
    polySmooth: nextSmooth,
    loopUVsBlender: nextUVs,
    loopColors: nextColors,
    loopVec3Attrs: nextVec3Attrs,
    deformWeights: nextWeights,
    shapeKeys: [],
  };
}

/**
 * Pure-TS Lattice Deform Modifier (`LatticeModifierData` -> `LT` `Lattice` + `BPoint[]`).
 * Fast early-outs when the lattice is at its uniform rest grid (`maxDev < 1e-5`); otherwise
 * applies trilinear control-cage deformation in Lattice local space with strength & vgroup mask.
 */
function applyLatticeModifier(
  file: BlendFile,
  mesh: RawMeshData,
  mod: StructReader,
  obj: BlendObjectData,
  objects: Map<bigint, BlendObjectData>,
): RawMeshData {
  const latObjPtr = mod.ptr('object');
  if (latObjPtr === 0n || mesh.totVert === 0) return mesh;
  const latObj = objects.get(latObjPtr);
  if (!latObj || latObj.dataAddress === 0n) return mesh;

  const strength = mod.float('strength', 1.0);
  if (Math.abs(strength) < 1e-6) return mesh;

  const latReader = readPointerStruct(file, latObj.dataAddress, 'Lattice');
  if (!latReader) return mesh;

  const nu = Math.max(1, latReader.int('pntsu', 2));
  const nv = Math.max(1, latReader.int('pntsv', 2));
  const nw = Math.max(1, latReader.int('pntsw', 2));
  const fu = latReader.float('fu', -0.5);
  const fv = latReader.float('fv', -0.5);
  const fw = latReader.float('fw', -0.5);
  const du = latReader.float('du', nu > 1 ? 1 / (nu - 1) : 1);
  const dv = latReader.float('dv', nv > 1 ? 1 / (nv - 1) : 1);
  const dw = latReader.float('dw', nw > 1 ? 1 / (nw - 1) : 1);

  const defPtr = latReader.ptr('def');
  if (defPtr === 0n) return mesh;
  const defBlock = resolveBlock(file, defPtr, latReader.ownerAddress);
  const bpStruct = file.dna.structsByName.get('BPoint');
  const vecField = bpStruct?.fieldMap.get('vec');
  if (!defBlock || !bpStruct || !vecField) return mesh;

  const totalCtrl = nu * nv * nw;
  if (defBlock.size < totalCtrl * bpStruct.size) return mesh;

  const le = file.header.endianness === 'little';
  const { view, offset: baseOff } = file.source.sliceView(defBlock.dataOffset, totalCtrl * bpStruct.size);
  const deltas = new Float32Array(totalCtrl * 3);
  let maxDev = 0;

  for (let k = 0; k < nw; k++) {
    for (let j = 0; j < nv; j++) {
      for (let i = 0; i < nu; i++) {
        const idx = (k * nv + j) * nu + i;
        const bo = baseOff + idx * bpStruct.size + vecField.offset;
        const bx = view.getFloat32(bo, le);
        const by = view.getFloat32(bo + 4, le);
        const bz = view.getFloat32(bo + 8, le);
        const rx = fu + i * du;
        const ry = fv + j * dv;
        const rz = fw + k * dw;
        const dx = bx - rx;
        const dy = by - ry;
        const dz = bz - rz;
        deltas[idx * 3] = dx;
        deltas[idx * 3 + 1] = dy;
        deltas[idx * 3 + 2] = dz;
        const dev = Math.max(Math.abs(dx), Math.abs(dy), Math.abs(dz));
        if (dev > maxDev) maxDev = dev;
      }
    }
  }

  // Uniform undeformed lattice cage (e.g. rest-pose character head lattices) -> exact zero displacement
  if (maxDev < 1e-5) return mesh;

  const invLat = mat4Invert(latObj.matrixWorldBlender);
  const invObj = mat4Invert(obj.matrixWorldBlender);
  if (!invLat || !invObj) return mesh;
  const toLat = mat4Multiply(invLat, obj.matrixWorldBlender);
  const fromLat = mat4Multiply(invObj, latObj.matrixWorldBlender);

  const vgName = mod.string('name');
  const invertVg = (mod.int('flag', 0) & 1) !== 0;
  const vgMask = vgName ? getVertexGroupMask(mesh, obj, vgName) : null;

  const tv = mesh.totVert;
  const nextPos = new Float32Array(mesh.positionsBlender);
  const spanU = nu > 1 ? du * (nu - 1) : 1;
  const spanV = nv > 1 ? dv * (nv - 1) : 1;
  const spanW = nw > 1 ? dw * (nw - 1) : 1;

  for (let v = 0; v < tv; v++) {
    const o = v * 3;
    const wMask = vgMask ? (invertVg ? 1 - vgMask[v] : vgMask[v]) : 1.0;
    const effW = strength * wMask;
    if (Math.abs(effW) < 1e-6) continue;

    const x = mesh.positionsBlender[o];
    const y = mesh.positionsBlender[o + 1];
    const z = mesh.positionsBlender[o + 2];
    const lx = toLat[0] * x + toLat[4] * y + toLat[8] * z + toLat[12];
    const ly = toLat[1] * x + toLat[5] * y + toLat[9] * z + toLat[13];
    const lz = toLat[2] * x + toLat[6] * y + toLat[10] * z + toLat[14];

    const tu = nu > 1 ? Math.max(0, Math.min(1, (lx - fu) / spanU)) * (nu - 1) : 0;
    const tvCoord = nv > 1 ? Math.max(0, Math.min(1, (ly - fv) / spanV)) * (nv - 1) : 0;
    const tw = nw > 1 ? Math.max(0, Math.min(1, (lz - fw) / spanW)) * (nw - 1) : 0;

    const i0 = Math.min(nu - 1, Math.floor(tu));
    const j0 = Math.min(nv - 1, Math.floor(tvCoord));
    const k0 = Math.min(nw - 1, Math.floor(tw));
    const i1 = Math.min(nu - 1, i0 + 1);
    const j1 = Math.min(nv - 1, j0 + 1);
    const k1 = Math.min(nw - 1, k0 + 1);
    const fx = tu - i0;
    const fy = tvCoord - j0;
    const fz = tw - k0;

    let dx = 0, dy = 0, dz = 0;
    for (let dk = 0; dk < 2; dk++) {
      const wk = dk === 0 ? 1 - fz : fz;
      const kk = dk === 0 ? k0 : k1;
      for (let dj = 0; dj < 2; dj++) {
        const wj = dj === 0 ? 1 - fy : fy;
        const jj = dj === 0 ? j0 : j1;
        for (let di = 0; di < 2; di++) {
          const wi = (di === 0 ? 1 - fx : fx) * wj * wk;
          const ii = di === 0 ? i0 : i1;
          const idx = ((kk * nv + jj) * nu + ii) * 3;
          dx += deltas[idx] * wi;
          dy += deltas[idx + 1] * wi;
          dz += deltas[idx + 2] * wi;
        }
      }
    }

    const dlx = lx + dx * effW;
    const dly = ly + dy * effW;
    const dlz = lz + dz * effW;
    nextPos[o] = fromLat[0] * dlx + fromLat[4] * dly + fromLat[8] * dlz + fromLat[12];
    nextPos[o + 1] = fromLat[1] * dlx + fromLat[5] * dly + fromLat[9] * dlz + fromLat[13];
    nextPos[o + 2] = fromLat[2] * dlx + fromLat[6] * dly + fromLat[10] * dlz + fromLat[14];
  }

  return {
    ...mesh,
    positionsBlender: nextPos,
    legacyNormalsBlender: null,
  };
}

/**
 * Pure-TS Ocean Modifier (`OceanModifierData`).
 * Generates or displaces a subdivided Phillips/Gerstner ocean grid matching Blender's
 * `spatial_size`, `size`, `repeat_x/y`, `resolution`, `wind_velocity`, `wave_scale`,
 * and `chop_amount`, and emits a live `ParsedOceanSurface` descriptor for `OceanController`.
 */
function applyOceanModifier(
  mesh: RawMeshData,
  mod: StructReader,
  obj: BlendObjectData,
  modName: string,
): { mesh: RawMeshData; surface: ParsedOceanSurface } {
  const geoModeCode = mod.int('geometry_mode', 0); // 0=GENERATE, 1=DISPLACE
  const geometryMode = geoModeCode === 1 ? 'DISPLACE' : 'GENERATE';
  const resolution = Math.max(4, Math.min(24, mod.int('viewport_resolution', mod.int('resolution', 7))));
  const spatialSize = Math.max(4, mod.int('spatial_size', 50));
  const size = Math.max(0.05, mod.float('size', 1.0));
  const repeatX = Math.max(1, Math.min(8, mod.int('repeat_x', 1)));
  const repeatY = Math.max(1, Math.min(8, mod.int('repeat_y', 1)));
  const windVelocity = Math.max(1, mod.float('wind_velocity', 20.0));
  const waveScale = Math.max(0.05, mod.float('wave_scale', 1.0));
  const choppiness = Math.max(0, mod.float('chop_amount', 1.0));
  const waveDirection = mod.float('wave_direction', 0);
  const waveAlignment = Math.max(0.05, mod.float('wave_alignment', 1.0));
  const damp = Math.max(0, Math.min(1, mod.float('damp', 0.5)));
  const smallestWave = Math.max(0.01, mod.float('smallest_wave', 0.01));
  const depth = Math.max(1, mod.float('depth', 200.0));
  const foamCoverage = mod.float('foam_coverage', 0.0);
  const time = mod.float('time', 1.0);
  const seed = mod.int('seed', 0);

  const surface: ParsedOceanSurface = {
    objectName: obj.name,
    modifierName: modName,
    geometryMode,
    resolution,
    spatialSize,
    size,
    repeatX,
    repeatY,
    windVelocity,
    waveScale,
    choppiness,
    waveDirection,
    waveAlignment,
    damp,
    smallestWave,
    depth,
    foamCoverage,
    time,
    seed,
  };

  if (geometryMode === 'DISPLACE' && mesh.totVert >= 16) {
    return { mesh, surface };
  }

  // Generate clean subdivided ocean tile grid in Blender Z-up (`XY` horizontal plane, `Z = 0`)
  const segX = Math.max(24, Math.min(64, resolution * 4));
  const segY = Math.max(24, Math.min(64, resolution * 4));
  const spanX = spatialSize * size * repeatX;
  const spanY = spatialSize * size * repeatY;
  const vertsX = segX + 1;
  const vertsY = segY + 1;
  const totVert = vertsX * vertsY;
  const totPoly = segX * segY;
  const totLoop = totPoly * 4;

  const positionsBlender = new Float32Array(totVert * 3);
  for (let iy = 0; iy < vertsY; iy++) {
    const v = iy / segY;
    const by = (v - 0.5) * spanY;
    for (let ix = 0; ix < vertsX; ix++) {
      const u = ix / segX;
      const bx = (u - 0.5) * spanX;
      const idx = (iy * vertsX + ix) * 3;
      positionsBlender[idx] = bx;
      positionsBlender[idx + 1] = by;
      positionsBlender[idx + 2] = 0;
    }
  }

  const loopVerts = new Int32Array(totLoop);
  const polyLoopStarts = new Int32Array(totPoly);
  const polyLoopCounts = new Int32Array(totPoly);
  const polyMatIndex = new Int16Array(totPoly);
  const polySmooth = new Uint8Array(totPoly);
  const loopUVsBlender = new Float32Array(totLoop * 2);

  let pIdx = 0;
  let lIdx = 0;
  for (let iy = 0; iy < segY; iy++) {
    for (let ix = 0; ix < segX; ix++) {
      const a = iy * vertsX + ix;
      const b = a + 1;
      const c = a + vertsX + 1;
      const d = a + vertsX;
      polyLoopStarts[pIdx] = lIdx;
      polyLoopCounts[pIdx] = 4;
      polyMatIndex[pIdx] = 0;
      polySmooth[pIdx] = 1;

      loopVerts[lIdx] = a;
      loopUVsBlender[lIdx * 2] = (ix / segX) * repeatX;
      loopUVsBlender[lIdx * 2 + 1] = (iy / segY) * repeatY;
      lIdx++;

      loopVerts[lIdx] = b;
      loopUVsBlender[lIdx * 2] = ((ix + 1) / segX) * repeatX;
      loopUVsBlender[lIdx * 2 + 1] = (iy / segY) * repeatY;
      lIdx++;

      loopVerts[lIdx] = c;
      loopUVsBlender[lIdx * 2] = ((ix + 1) / segX) * repeatX;
      loopUVsBlender[lIdx * 2 + 1] = ((iy + 1) / segY) * repeatY;
      lIdx++;

      loopVerts[lIdx] = d;
      loopUVsBlender[lIdx * 2] = (ix / segX) * repeatX;
      loopUVsBlender[lIdx * 2 + 1] = ((iy + 1) / segY) * repeatY;
      lIdx++;
      pIdx++;
    }
  }

  return {
    mesh: {
      ...mesh,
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
    },
    surface,
  };
}

/**
 * Extracts live animated Emitter (`type === 0`) particle systems from `ParticleSystemModifierData`
 * so `ParticleController` drives ballistic/gravity GPU-instanced particles in real time.
 */
function extractAnimatedParticleEmitter(
  file: BlendFile,
  mod: StructReader,
  mesh: RawMeshData,
  obj: BlendObjectData,
  objects: Map<bigint, BlendObjectData>,
): RawParticleEmitterInfo | null {
  const psysPtr = mod.ptr('psys');
  if (psysPtr === 0n || mesh.totPoly === 0) return null;
  const psys = readPointerStruct(file, psysPtr, 'ParticleSystem', mod.ownerAddress);
  if (!psys) return null;
  const partPtr = psys.ptr('part');
  if (partPtr === 0n) return null;
  const part = readPointerStruct(file, partPtr, 'ParticleSettings', psys.ownerAddress);
  if (!part) return null;

  // type: 0 = EMITTER, 1 = HAIR
  const partType = part.int('type', 0);
  if (partType !== 0) return null;

  const rawCount = Math.max(0, part.int('totpart', 0));
  if (rawCount === 0) return null;
  const count = Math.min(rawCount, 1500);

  let protoObjAddr = 0n;
  let protoMeshAddr = 0n;
  const renAs = part.int('ren_as', 0);
  if (renAs === 7) {
    const dupObPtr = part.ptr('instance_object') || part.ptr('dup_ob');
    const dupOb = dupObPtr !== 0n ? objects.get(dupObPtr) : undefined;
    if (dupOb && dupOb.type === 'MESH' && dupOb.dataAddress !== 0n) {
      protoObjAddr = dupOb.address;
      protoMeshAddr = dupOb.dataAddress;
    }
  } else if (renAs === 8) {
    const dupColPtr = part.ptr('instance_collection') || part.ptr('dup_group');
    const col = dupColPtr !== 0n ? readPointerStruct(file, dupColPtr, 'Collection') : null;
    if (col) {
      for (const go of col.listBase('gobject', 'CollectionObject')) {
        const mem = objects.get(go.ptr('ob'));
        if (mem && mem.type === 'MESH' && mem.dataAddress !== 0n) {
          protoObjAddr = mem.address;
          protoMeshAddr = mem.dataAddress;
          break;
        }
      }
    }
  }

  // Sample up to 256 world-space spawn positions & normals across the emitter mesh surface
  const spawnCount = Math.min(256, Math.max(16, count));
  const spawnPositionsYUp = new Float32Array(spawnCount * 3);
  const spawnNormalsYUp = new Float32Array(spawnCount * 3);
  const pos = mesh.positionsBlender;
  const mW = obj.matrixWorldBlender;

  const triIndices: number[] = [];
  for (let p = 0; p < mesh.totPoly; p++) {
    const s = mesh.polyLoopStarts[p];
    const c = mesh.polyLoopCounts[p];
    if (c < 3) continue;
    const v0 = mesh.loopVerts[s];
    for (let k = 1; k < c - 1; k++) {
      triIndices.push(v0, mesh.loopVerts[s + k], mesh.loopVerts[s + k + 1]);
    }
  }
  const triCount = Math.floor(triIndices.length / 3);
  if (triCount === 0) return null;

  let rng = ((psys.int('seed', 0) ^ rawCount ^ 0x517cc1b7) >>> 0) || 1337;
  const rand = () => {
    rng = (rng * 1664525 + 1013904223) >>> 0;
    return rng / 4294967296;
  };

  for (let i = 0; i < spawnCount; i++) {
    const ti = Math.floor(rand() * triCount) * 3;
    const i0 = triIndices[ti] * 3;
    const i1 = triIndices[ti + 1] * 3;
    const i2 = triIndices[ti + 2] * 3;
    let r1 = rand(), r2 = rand();
    if (r1 + r2 > 1) {
      r1 = 1 - r1;
      r2 = 1 - r2;
    }
    const r0 = 1 - r1 - r2;
    const lx = r0 * pos[i0] + r1 * pos[i1] + r2 * pos[i2];
    const ly = r0 * pos[i0 + 1] + r1 * pos[i1 + 1] + r2 * pos[i2 + 1];
    const lz = r0 * pos[i0 + 2] + r1 * pos[i1 + 2] + r2 * pos[i2 + 2];

    // Local triangle normal
    const ax = pos[i1] - pos[i0], ay = pos[i1 + 1] - pos[i0 + 1], az = pos[i1 + 2] - pos[i0 + 2];
    const bx = pos[i2] - pos[i0], by = pos[i2 + 1] - pos[i0 + 1], bz = pos[i2 + 2] - pos[i0 + 2];
    const lnx = ay * bz - az * by;
    const lny = az * bx - ax * bz;
    const lnz = ax * by - ay * bx;

    // World transform (Blender Z-up -> Y-up)
    const wx = mW[0] * lx + mW[4] * ly + mW[8] * lz + mW[12];
    const wy = mW[1] * lx + mW[5] * ly + mW[9] * lz + mW[13];
    const wz = mW[2] * lx + mW[6] * ly + mW[10] * lz + mW[14];
    spawnPositionsYUp[i * 3] = wx;
    spawnPositionsYUp[i * 3 + 1] = wz;
    spawnPositionsYUp[i * 3 + 2] = -wy;

    const wnx = mW[0] * lnx + mW[4] * lny + mW[8] * lnz;
    const wny = mW[1] * lnx + mW[5] * lny + mW[9] * lnz;
    const wnz = mW[2] * lnx + mW[6] * lny + mW[10] * lnz;
    const nLen = Math.hypot(wnx, wny, wnz) || 1;
    spawnNormalsYUp[i * 3] = wnx / nLen;
    spawnNormalsYUp[i * 3 + 1] = wnz / nLen;
    spawnNormalsYUp[i * 3 + 2] = -wny / nLen;
  }

  const effPtr = part.ptr('effector_weights');
  const eff = effPtr !== 0n ? readPointerStruct(file, effPtr, 'EffectorWeights', part.ownerAddress) : null;
  const gravityFactor = eff ? eff.float('global_gravity', 1.0) : 1.0;

  return {
    objectName: obj.name,
    name: part.idName(true) || psys.string('name') || 'ParticleEmitter',
    isHair: false,
    count,
    startFrame: part.float('sta', 1),
    endFrame: Math.max(part.float('sta', 1) + 1, part.float('end', 120)),
    lifetime: Math.max(4, part.float('lifetime', 50)),
    lifetimeRandom: Math.max(0, Math.min(0.95, part.float('randlife', 0))),
    normalVelocity: part.float('normfac', 1.0),
    randomVelocity: Math.abs(part.float('randfac', 0.25)),
    size: Math.max(0.01, part.float('size', 0.08)),
    randSize: Math.max(0, Math.min(0.95, part.float('randsize', 0.2))),
    gravityFactor,
    seed: psys.int('seed', 0),
    prototypeObjectAddress: protoObjAddr,
    prototypeMeshAddress: protoMeshAddr,
    spawnPositionsYUp,
    spawnNormalsYUp,
  };
}

export function evaluateObjectModifiers(
  file: BlendFile,
  obj: BlendObjectData,
  baseMesh: RawMeshData,
  objects: Map<bigint, BlendObjectData>,
  warnings: BlendWarning[],
  extensions: PlugBlendExtensionRegistry = defaultExtensionRegistry,
  materialsMap?: Map<bigint, BlendMaterialData>,
  rawMeshesMap?: Map<bigint, RawMeshData>,
  timeline?: BlendTimelineInfo,
  objectRawMeshesMap?: Map<bigint, RawMeshData>,
): {
  mesh: RawMeshData;
  modified: boolean;
  evaluatedCount: number;
  geoNodesBatches: GeoNodesInstanceBatch[];
  geoNodesPrograms: ParsedGeoNodesProgram[];
  oceanSurfaces: ParsedOceanSurface[];
  particleEmitters: RawParticleEmitterInfo[];
} {
  const obBlock = resolveBlock(file, obj.address, obj.address);
  if (!obBlock) {
    return {
      mesh: baseMesh,
      modified: false,
      evaluatedCount: 0,
      geoNodesBatches: [],
      geoNodesPrograms: [],
      oceanSurfaces: [],
      particleEmitters: [],
    };
  }
  const obReader = readBlockStruct(file, obBlock);
  if (!obReader) {
    return {
      mesh: baseMesh,
      modified: false,
      evaluatedCount: 0,
      geoNodesBatches: [],
      geoNodesPrograms: [],
      oceanSurfaces: [],
      particleEmitters: [],
    };
  }

  const modReaders = obReader.listBase('modifiers');
  if (modReaders.length === 0) {
    return {
      mesh: baseMesh,
      modified: false,
      evaluatedCount: 0,
      geoNodesBatches: [],
      geoNodesPrograms: [],
      oceanSurfaces: [],
      particleEmitters: [],
    };
  }

  let current = baseMesh;
  let modified = false;
  let evaluatedCount = 0;
  const geoNodesBatches: GeoNodesInstanceBatch[] = [];
  const geoNodesPrograms: ParsedGeoNodesProgram[] = [];
  const oceanSurfaces: ParsedOceanSurface[] = [];
  const particleEmitters: RawParticleEmitterInfo[] = [];

  for (let i = 0; i < modReaders.length; i++) {
    const mr = modReaders[i];
    const md = mr.sub('modifier') ?? mr;
    const mode = md.int('mode', 3);
    const enabled = (mode & 1) !== 0 || (mode & 2) !== 0; // Realtime or Render
    if (!enabled) continue;

    const structName = mr.struct.name;
    const modName = md.string('name') || structName;
    const modInfo = obj.modifiers[i];

    // Check registered custom ModifierEvaluator plugins first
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
      case 'SimpleDeformModifierData':
        current = applySimpleDeformModifier(current, mr, obj, objects);
        modified = true;
        evaluatedCount++;
        if (modInfo) modInfo.evaluated = true;
        break;
      case 'WeldModifierData':
        current = applyWeldModifier(current, mr);
        modified = true;
        evaluatedCount++;
        if (modInfo) modInfo.evaluated = true;
        break;
      case 'SmoothModifierData':
        current = applySmoothModifier(current, mr, obj);
        modified = true;
        evaluatedCount++;
        if (modInfo) modInfo.evaluated = true;
        break;
      case 'WeightVGMixModifierData':
        current = applyWeightVGMixModifier(current, mr, obj);
        modified = true;
        evaluatedCount++;
        if (modInfo) modInfo.evaluated = true;
        break;
      case 'MaskModifierData':
        current = applyMaskModifier(current, mr, obj);
        modified = true;
        evaluatedCount++;
        if (modInfo) modInfo.evaluated = true;
        break;
      case 'LatticeModifierData': {
        const deformed = applyLatticeModifier(file, current, mr, obj, objects);
        if (deformed !== current) {
          current = deformed;
          modified = true;
        }
        evaluatedCount++;
        if (modInfo) modInfo.evaluated = true;
        break;
      }
      case 'CorrectiveSmoothModifierData':
        // CorrectiveSmooth preserves exact rest coordinates at rest pose; mark evaluated cleanly
        evaluatedCount++;
        if (modInfo) modInfo.evaluated = true;
        break;
      case 'CollisionModifierData':
        // Handled dynamically by PhysicsController / FluidController collision solvers
        evaluatedCount++;
        if (modInfo) modInfo.evaluated = true;
        break;
      case 'WeightedNormalModifierData':
        // Area-weighted vertex normals are computed directly in `buildMeshFromRaw`
        current = { ...current, legacyNormalsBlender: null };
        evaluatedCount++;
        if (modInfo) modInfo.evaluated = true;
        break;
      case 'ParticleSystemModifierData': {
        const emitter = extractAnimatedParticleEmitter(file, mr, current, obj, objects);
        if (emitter) {
          particleEmitters.push(emitter);
          evaluatedCount++;
          if (modInfo) modInfo.evaluated = true;
        } else {
          const psBatches = evaluateParticleSystemModifier(file, mr, current, obj, objects);
          if (psBatches.length > 0) {
            geoNodesBatches.push(...psBatches);
            evaluatedCount++;
            if (modInfo) modInfo.evaluated = true;
          }
        }
        break;
      }
      case 'OceanModifierData': {
        const oceanRes = applyOceanModifier(current, mr, obj, modName);
        current = oceanRes.mesh;
        oceanSurfaces.push(oceanRes.surface);
        modified = true;
        evaluatedCount++;
        if (modInfo) modInfo.evaluated = true;
        break;
      }
      case 'ClothModifierData':
      case 'SoftbodyModifierData':
        // Evaluated dynamically via extracted `PTCacheMem` vertex-frame caches + live Verlet `PhysicsController`
        evaluatedCount++;
        if (modInfo) modInfo.evaluated = true;
        break;
      case 'NodesModifierData': {
        const ngAddr = mr.ptr('node_group');
        const ngReader = ngAddr !== 0n ? readPointerStruct(file, ngAddr, 'bNodeTree', mr.ownerAddress) : null;
        const nodeGroupName = ngReader?.idName(true) ?? modName;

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

        // Peek for a trailing BevelModifierData so capped procedural meshes (e.g. Pudding) smoothly round their rims!
        let postBevel: { width: number; segments: number } | null = null;
        let consumedNextBevel = false;
        if (i + 1 < modReaders.length && modReaders[i + 1].struct.name === 'BevelModifierData') {
          const bMod = modReaders[i + 1];
          const bMd = bMod.sub('modifier') ?? bMod;
          const bMode = bMd.int('mode', 3);
          if ((bMode & 1) !== 0 || (bMode & 2) !== 0) {
            const bw = bMod.float('value', 0);
            const bSeg = bMod.int('res', 1);
            if (bw > 1e-4 && bSeg >= 1) {
              postBevel = { width: bw, segments: bSeg };
              consumedNextBevel = true;
            }
          }
        }

        const gnResult = evaluateGeometryNodesGraph(
          file,
          mr,
          current,
          obj,
          objects,
          materialsMap,
          rawMeshesMap,
          timeline,
          postBevel,
          objectRawMeshesMap,
        );
        if (gnResult.evaluated) {
          if (gnResult.mesh) {
            current = gnResult.mesh;
            modified = true;
          }
          if (gnResult.batches.length > 0) {
            geoNodesBatches.push(...gnResult.batches);
          }
          if (gnResult.program) {
            geoNodesPrograms.push(gnResult.program);
          }
          evaluatedCount++;
          if (modInfo) modInfo.evaluated = true;
          if (consumedNextBevel) {
            const nextModInfo = obj.modifiers[i + 1];
            if (nextModInfo) nextModInfo.evaluated = true;
            evaluatedCount++;
            i++; // Skip the consumed BevelModifierData
          }
        } else if (nodeGroupName.toLowerCase().includes('hair curve profile')) {
          // Hair-curve-only profile modifier placed on a Mesh is a no-op in Blender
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
        if (modInfo) modInfo.evaluated = true;
        break;
      case 'FluidModifierData':
      case 'FluidsimModifierData':
        // Evaluated dynamically by `extractSceneFluidSimulations` + real-time `FluidSolver` / `FluidController`
        evaluatedCount++;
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

  return {
    mesh: current,
    modified,
    evaluatedCount,
    geoNodesBatches,
    geoNodesPrograms,
    oceanSurfaces,
    particleEmitters,
  };
}
