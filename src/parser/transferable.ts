/**
 * @module parser/transferable
 * Compacts TypedArray views that share a larger parent buffer (such as the raw decompressed
 * `.blend` ArrayBuffer) and collects every unique `ArrayBuffer` inside `ParsedBlendScene`
 * for zero-copy Web Worker `postMessage(payload, transferables)`.
 */
import type { ParsedBlendScene } from '../core/types.js';

type TypedArray =
  | Float32Array
  | Uint8Array
  | Uint16Array
  | Uint32Array
  | Int16Array
  | Int32Array;

/**
 * Ensures a TypedArray owns its exact byte range in a standalone `ArrayBuffer`
 * so transferring it never drags along the multi-megabyte source `.blend` buffer.
 */
export function detachCompact<T extends TypedArray>(arr: T): T {
  if (arr.byteOffset === 0 && arr.byteLength === arr.buffer.byteLength) {
    return arr;
  }
  return arr.slice() as T;
}

/**
 * Compacts all buffers inside `scene` (in-place) and returns a deduplicated array
 * of `Transferable` `ArrayBuffer` objects ready for `worker.postMessage(msg, transferables)`.
 */
export function collectTransferables(scene: ParsedBlendScene): Transferable[] {
  const seen = new Set<ArrayBuffer>();
  const add = (arr: TypedArray | null | undefined): void => {
    if (!arr || arr.byteLength === 0) return;
    if (arr.buffer instanceof ArrayBuffer) {
      seen.add(arr.buffer);
    }
  };

  for (const img of scene.images) {
    if (img.bytes) {
      img.bytes = detachCompact(img.bytes);
      add(img.bytes);
    }
    if (img.udimTiles) {
      for (const tile of img.udimTiles) {
        tile.bytes = detachCompact(tile.bytes);
        add(tile.bytes);
      }
    }
  }

  for (const mesh of scene.meshes) {
    for (const prim of mesh.primitives) {
      prim.positions = detachCompact(prim.positions);
      prim.normals = detachCompact(prim.normals);
      prim.indices = detachCompact(prim.indices);
      add(prim.positions);
      add(prim.normals);
      add(prim.indices);
      if (prim.uvs) {
        prim.uvs = detachCompact(prim.uvs);
        add(prim.uvs);
      }
      if (prim.colors) {
        prim.colors = detachCompact(prim.colors);
        add(prim.colors);
      }
      if (prim.joints) {
        prim.joints = detachCompact(prim.joints);
        add(prim.joints);
      }
      if (prim.weights) {
        prim.weights = detachCompact(prim.weights);
        add(prim.weights);
      }
      for (const mt of prim.morphTargets) {
        mt.positionDeltas = detachCompact(mt.positionDeltas);
        add(mt.positionDeltas);
      }
      if (prim.customAttributes) {
        for (const attr of Object.values(prim.customAttributes)) {
          attr.array = detachCompact(attr.array);
          add(attr.array);
        }
      }
    }
  }

  for (const arm of scene.armatures) {
    for (const bone of arm.bones) {
      bone.localMatrixYUp = detachCompact(bone.localMatrixYUp);
      add(bone.localMatrixYUp);
    }
  }

  for (const sc of scene.scenes) {
    for (const node of sc.nodes) {
      node.localMatrixYUp = detachCompact(node.localMatrixYUp);
      add(node.localMatrixYUp);
      if (node.skin) {
        node.skin.inverseBindMatrices = detachCompact(node.skin.inverseBindMatrices);
        add(node.skin.inverseBindMatrices);
      }
    }
    for (const batch of sc.geoNodesBatches) {
      batch.matricesYUp = detachCompact(batch.matricesYUp);
      add(batch.matricesYUp);
    }
    for (const prog of sc.geoNodesPrograms ?? []) {
      const compactSnap = (snap: typeof prog.baseMesh | null | undefined) => {
        if (!snap) return;
        snap.positionsBlender = detachCompact(snap.positionsBlender);
        snap.loopVerts = detachCompact(snap.loopVerts);
        snap.polyLoopStarts = detachCompact(snap.polyLoopStarts);
        snap.polyLoopCounts = detachCompact(snap.polyLoopCounts);
        snap.polyMatIndex = detachCompact(snap.polyMatIndex);
        snap.polySmooth = detachCompact(snap.polySmooth);
        add(snap.positionsBlender);
        add(snap.loopVerts);
        add(snap.polyLoopStarts);
        add(snap.polyLoopCounts);
        add(snap.polyMatIndex);
        add(snap.polySmooth);
        if (snap.loopUVsBlender) {
          snap.loopUVsBlender = detachCompact(snap.loopUVsBlender);
          add(snap.loopUVsBlender);
        }
        if (snap.pointFloatAttrs) {
          for (const [k, arr] of Object.entries(snap.pointFloatAttrs)) {
            const c = detachCompact(arr);
            snap.pointFloatAttrs[k] = c;
            add(c);
          }
        }
      };
      compactSnap(prog.baseMesh);
      for (const ref of Object.values(prog.referencedObjects)) {
        compactSnap(ref.mesh);
      }
      if (prog.collectionMeshes) {
        for (const cm of Object.values(prog.collectionMeshes)) {
          compactSnap(cm);
        }
      }
    }
    for (const sim of sc.fluidSimulations ?? []) {
      for (const fl of sim.flows) {
        fl.mesh.positionsYUp = detachCompact(fl.mesh.positionsYUp);
        fl.mesh.indices = detachCompact(fl.mesh.indices);
        add(fl.mesh.positionsYUp);
        add(fl.mesh.indices);
      }
      for (const ef of sim.effectors) {
        ef.mesh.positionsYUp = detachCompact(ef.mesh.positionsYUp);
        ef.mesh.indices = detachCompact(ef.mesh.indices);
        add(ef.mesh.positionsYUp);
        add(ef.mesh.indices);
      }
    }
    for (const cp of sc.curvePaths) {
      cp.pointsYUp = detachCompact(cp.pointsYUp);
      add(cp.pointsYUp);
    }
    for (const pc of sc.pointCaches) {
      pc.positionsYUp = detachCompact(pc.positionsYUp);
      add(pc.positionsYUp);
    }
    for (const em of sc.particleEmitters ?? []) {
      em.spawnPositionsYUp = detachCompact(em.spawnPositionsYUp);
      em.spawnNormalsYUp = detachCompact(em.spawnNormalsYUp);
      add(em.spawnPositionsYUp);
      add(em.spawnNormalsYUp);
    }
    for (const vol of sc.volumes ?? []) {
      if (vol.densityGrid) {
        vol.densityGrid = detachCompact(vol.densityGrid);
        add(vol.densityGrid);
      }
      if (vol.temperatureGrid) {
        vol.temperatureGrid = detachCompact(vol.temperatureGrid);
        add(vol.temperatureGrid);
      }
    }
  }

  for (const clip of scene.animations) {
    for (const tr of clip.tracks) {
      tr.times = detachCompact(tr.times);
      tr.values = detachCompact(tr.values);
      add(tr.times);
      add(tr.values);
    }
  }

  return Array.from(seen);
}
