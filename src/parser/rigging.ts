import {
  blenderMatrixToGltf,
  isValidAffineMatrix,
  mat4Identity,
  mat4Invert,
  mat4Multiply,
} from '../utils/math.js';
import { readBlockStruct, readPointerStruct, resolveBlock, type StructReader } from './sdna.js';
import type {
  BlendArmatureData,
  BlendBoneData,
  BlendDeformWeightEntry,
  BlendFile,
  BlendObjectData,
  BlendPoseChannelData,
  BlendShapeKeyInfo,
  RawMeshData,
} from '../core/types.js';

function buildBoneFallbackMatrix(
  head: [number, number, number],
  tail: [number, number, number],
): number[] {
  const dx = tail[0] - head[0];
  const dy = tail[1] - head[1];
  const dz = tail[2] - head[2];
  const len = Math.hypot(dx, dy, dz);
  if (len < 1e-6) {
    return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, head[0], head[1], head[2], 1];
  }
  // Y axis points from head to tail (Blender bone convention)
  const yx = dx / len;
  const yy = dy / len;
  const yz = dz / len;
  // Choose non-collinear reference vector
  const refX = Math.abs(yy) < 0.99 ? 0 : 1;
  const refY = Math.abs(yy) < 0.99 ? 1 : 0;
  const refZ = 0;
  // X = normalize(cross(Y, ref))
  let xx = yy * refZ - yz * refY;
  let xy = yz * refX - yx * refZ;
  let xz = yx * refY - yy * refX;
  const xLen = Math.hypot(xx, xy, xz) || 1;
  xx /= xLen;
  xy /= xLen;
  xz /= xLen;
  // Z = cross(X, Y)
  const zx = xy * yz - xz * yy;
  const zy = xz * yx - xx * yz;
  const zz = xx * yy - xy * yx;
  return [
    xx, xy, xz, 0,
    yx, yy, yz, 0,
    zx, zy, zz, 0,
    head[0], head[1], head[2], 1,
  ];
}

/**
 * Extracts all `AR` (`bArmature`) blocks and builds topological parent-before-child `Bone` trees.
 */
export function extractArmatures(file: BlendFile): Map<bigint, BlendArmatureData> {
  const armatures = new Map<bigint, BlendArmatureData>();
  const arBlocks = file.blocksByCode.get('AR') ?? [];

  for (const block of arBlocks) {
    const ar = readBlockStruct(file, block);
    if (!ar) continue;

    const name = ar.idName(true) || `Armature_${block.oldAddress.toString(16)}`;
    const bones: BlendBoneData[] = [];

    const walkBone = (boneReader: StructReader, parent: BlendBoneData | null) => {
      const bName = boneReader.string('name') || `Bone_${bones.length}`;
      const headArr = boneReader.floatArray('arm_head');
      const tailArr = boneReader.floatArray('arm_tail');
      const localHeadArr = boneReader.floatArray('head');
      const localTailArr = boneReader.floatArray('tail');

      const headBlender: [number, number, number] =
        headArr.length >= 3
          ? [headArr[0], headArr[1], headArr[2]]
          : [localHeadArr[0] ?? 0, localHeadArr[1] ?? 0, localHeadArr[2] ?? 0];
      const tailBlender: [number, number, number] =
        tailArr.length >= 3
          ? [tailArr[0], tailArr[1], tailArr[2]]
          : [localTailArr[0] ?? 0, localTailArr[1] ?? 1, localTailArr[2] ?? 0];

      const rawArmMat = boneReader.floatArray('arm_mat');
      const armMatrixBlender = isValidAffineMatrix(rawArmMat)
        ? rawArmMat
        : buildBoneFallbackMatrix(headBlender, tailBlender);

      let localMatrixBlender = armMatrixBlender;
      if (parent) {
        const invParent = mat4Invert(parent.armMatrixBlender);
        if (invParent) {
          localMatrixBlender = mat4Multiply(invParent, armMatrixBlender);
        }
      }

      const length = Math.max(
        1e-4,
        boneReader.float('length', 0) ||
          Math.hypot(
            tailBlender[0] - headBlender[0],
            tailBlender[1] - headBlender[1],
            tailBlender[2] - headBlender[2],
          ),
      );

      const boneData: BlendBoneData = {
        name: bName,
        parentName: parent ? parent.name : null,
        headBlender,
        tailBlender,
        armMatrixBlender,
        localMatrixBlender,
        length,
      };
      bones.push(boneData);

      for (const child of boneReader.listBase('childbase', 'Bone')) {
        walkBone(child, boneData);
      }
    };

    for (const rootBone of ar.listBase('bonebase', 'Bone')) {
      walkBone(rootBone, null);
    }

    const restPosition = (ar.int('flag', 0) & 1) !== 0;

    armatures.set(block.oldAddress, {
      name,
      address: block.oldAddress,
      bones,
      restPosition,
    });
  }

  return armatures;
}

/**
 * Resolves each bone's evaluated armature-space 4x4 matrix in Blender Z-up space,
 * honoring saved `bPoseChannel.pose_mat` unless the armature has `ARM_RESTPOS` set
 * or the pose channel matrix is absent/singular.
 */
export function computePosedBoneMatricesBlender(
  armature: BlendArmatureData,
  poseChannels?: Map<string, BlendPoseChannelData>,
): number[][] {
  const usePose = !armature.restPosition && Boolean(poseChannels && poseChannels.size > 0);
  return armature.bones.map((b) => {
    if (usePose) {
      const ch = poseChannels!.get(b.name);
      if (ch && ch.hasValidPoseMatrix && isValidAffineMatrix(ch.poseMatrixBlender)) {
        return ch.poseMatrixBlender;
      }
    }
    return b.armMatrixBlender;
  });
}

/**
 * Computes parent-relative local bone matrices in Blender Z-up space from evaluated
 * `bPoseChannel.pose_mat` so Three.js `Bone` hierarchies start in the exact Blender
 * saved pose (including Rigify/CloudRig IK, constraints, and drivers) while keeping
 * `inverseBindMatrices` computed from rest-pose `Bone.arm_mat`.
 */
export function computePosedBoneLocalMatricesBlender(
  armature: BlendArmatureData,
  poseChannels?: Map<string, BlendPoseChannelData>,
): number[][] {
  const posedArmMats = computePosedBoneMatricesBlender(armature, poseChannels);
  const idxByName = new Map<string, number>();
  armature.bones.forEach((b, i) => idxByName.set(b.name, i));

  return armature.bones.map((b, i) => {
    const curMat = posedArmMats[i];
    if (b.parentName === null) return curMat;
    const pIdx = idxByName.get(b.parentName);
    if (pIdx === undefined) return curMat;
    const invParent = mat4Invert(posedArmMats[pIdx]);
    if (!invParent) return b.localMatrixBlender;
    return mat4Multiply(invParent, curMat);
  });
}

/**
 * Extracts `Object.pose` -> `bPose.chanbase` (`bPoseChannel`) transforms.
 */
export function extractPoseChannels(
  file: BlendFile,
  objectReader: StructReader,
): Map<string, BlendPoseChannelData> {
  const result = new Map<string, BlendPoseChannelData>();
  const poseAddr = objectReader.ptr('pose');
  if (poseAddr === 0n) return result;
  const pose = readPointerStruct(file, poseAddr, 'bPose', objectReader.ownerAddress);
  if (!pose) return result;

  for (const ch of pose.listBase('chanbase', 'bPoseChannel')) {
    const boneName = ch.string('name');
    if (!boneName) continue;
    const loc = ch.floatArray('loc');
    const quat = ch.floatArray('quat');
    const eul = ch.floatArray('eul');
    const size = ch.floatArray('size');
    const poseMat = ch.floatArray('pose_mat');
    const hasValidPoseMatrix = isValidAffineMatrix(poseMat);

    result.set(boneName, {
      boneName,
      loc: [loc[0] ?? 0, loc[1] ?? 0, loc[2] ?? 0],
      quat: [quat[0] ?? 1, quat[1] ?? 0, quat[2] ?? 0, quat[3] ?? 0],
      eul: [eul[0] ?? 0, eul[1] ?? 0, eul[2] ?? 0],
      scale: [size[0] ?? 1, size[1] ?? 1, size[2] ?? 1],
      rotMode: ch.int('rotmode', 0),
      poseMatrixBlender: hasValidPoseMatrix ? poseMat : mat4Identity(),
      hasValidPoseMatrix,
    });
  }

  return result;
}

/**
 * Extracts `MDeformVert` / `MDeformWeight` per-vertex skinning weights from `Mesh.dvert`
 * or `vdata` `CD_MDEFORMVERT` (type 2).
 */
export function extractMeshDeformWeights(
  file: BlendFile,
  meshReader: StructReader,
  totVert: number,
  vdataDeformAddr: bigint,
): BlendDeformWeightEntry[][] | null {
  const dvertAddr = vdataDeformAddr !== 0n ? vdataDeformAddr : meshReader.ptr('dvert');
  if (dvertAddr === 0n || totVert <= 0) return null;

  const dvBlock = resolveBlock(file, dvertAddr, meshReader.ownerAddress);
  const dvStruct = file.dna.structsByName.get('MDeformVert');
  const dwStruct = file.dna.structsByName.get('MDeformWeight');
  if (!dvBlock || !dvStruct || !dwStruct) return null;

  const count = Math.min(totVert, Math.floor(dvBlock.size / dvStruct.size));
  if (count <= 0) return null;

  const le = file.header.endianness === 'little';
  const ptrSize = file.header.pointerSize;
  const dwPtrOff = dvStruct.fieldMap.get('dw')?.offset ?? 0;
  const totWeightOff = dvStruct.fieldMap.get('totweight')?.offset ?? ptrSize;
  const defNrOff = dwStruct.fieldMap.get('def_nr')?.offset ?? 0;
  const weightOff = dwStruct.fieldMap.get('weight')?.offset ?? 4;
  const dwStride = dwStruct.size;

  const weightsPerVert: BlendDeformWeightEntry[][] = new Array(totVert);
  let hasAnyWeight = false;
  const owner = meshReader.ownerAddress;
  const { view: dvView, offset: dvBase } = file.source.sliceView(dvBlock.dataOffset, count * dvStruct.size);

  for (let v = 0; v < totVert; v++) {
    if (v >= count) {
      weightsPerVert[v] = [];
      continue;
    }
    const base = dvBase + v * dvStruct.size;
    const dwAddr =
      ptrSize === 8
        ? dvView.getBigUint64(base + dwPtrOff, le)
        : BigInt(dvView.getUint32(base + dwPtrOff, le));
    const totWeight = dvView.getInt32(base + totWeightOff, le);

    if (dwAddr === 0n || totWeight <= 0) {
      weightsPerVert[v] = [];
      continue;
    }

    const dwBlock = resolveBlock(file, dwAddr, owner);
    if (!dwBlock) {
      weightsPerVert[v] = [];
      continue;
    }

    const actualW = Math.min(totWeight, Math.floor(dwBlock.size / dwStride));
    const { view: dwView, offset: dwBase } = file.source.sliceView(dwBlock.dataOffset, actualW * dwStride);
    const entries: BlendDeformWeightEntry[] = [];
    for (let k = 0; k < actualW; k++) {
      const wo = dwBase + k * dwStride;
      const groupIndex = dwView.getInt32(wo + defNrOff, le);
      const weight = dwView.getFloat32(wo + weightOff, le);
      if (groupIndex >= 0 && weight > 1e-6) {
        entries.push({ groupIndex, weight });
        hasAnyWeight = true;
      }
    }
    weightsPerVert[v] = entries;
  }

  return hasAnyWeight ? weightsPerVert : null;
}

/**
 * Extracts `Key` -> `KeyBlock` Shape Keys (morph targets) from a Mesh's `key` pointer.
 * Skips the Basis (reference) keyblock and returns all relative/absolute target keyblocks.
 */
export function extractMeshShapeKeys(
  file: BlendFile,
  keyAddr: bigint,
  totVert: number,
): BlendShapeKeyInfo[] {
  if (keyAddr === 0n || totVert <= 0) return [];
  const key = readPointerStruct(file, keyAddr, 'Key');
  if (!key) return [];

  const refKeyAddr = key.ptr('refkey');
  const keyBlocks = key.listBase('block', 'KeyBlock');
  if (keyBlocks.length <= 1) return [];

  const le = file.header.endianness === 'little';
  const results: BlendShapeKeyInfo[] = [];

  for (let i = 0; i < keyBlocks.length; i++) {
    const kb = keyBlocks[i];
    const kbAddr = kb.blockAddress;
    // Skip reference/basis keyblock (either matching refkey or index 0 when refkey is null)
    if ((refKeyAddr !== 0n && kbAddr === refKeyAddr) || (refKeyAddr === 0n && i === 0)) {
      continue;
    }

    const dataAddr = kb.ptr('data');
    const totelem = kb.int('totelem', 0);
    if (dataAddr === 0n || totelem <= 0) continue;

    const dataBlock = resolveBlock(file, dataAddr, key.ownerAddress);
    if (!dataBlock || dataBlock.size < Math.min(totVert, totelem) * 12) continue;

    const positionsBlender = new Float32Array(totVert * 3);
    const copyVerts = Math.min(totVert, totelem);
    const { view: skView, offset: skBase } = file.source.sliceView(dataBlock.dataOffset, copyVerts * 12);
    for (let v = 0; v < copyVerts; v++) {
      const o = skBase + v * 12;
      positionsBlender[v * 3] = skView.getFloat32(o, le);
      positionsBlender[v * 3 + 1] = skView.getFloat32(o + 4, le);
      positionsBlender[v * 3 + 2] = skView.getFloat32(o + 8, le);
    }

    results.push({
      name: kb.string('name') || `Key_${results.length + 1}`,
      value: kb.float('curval', 0),
      sliderMin: kb.float('slidermin', 0),
      sliderMax: kb.float('slidermax', 1),
      relative: kb.int('relative', 1) !== 0,
      positionsBlender,
    });
  }

  return results;
}

/**
 * Computes per-vertex top-4 normalized `JOINTS_0` (Uint16) and `WEIGHTS_0` (Float32)
 * matching an object's vertex group names to an armature's bone indices, compacting
 * joint indices to ONLY the used deform bones (`usedBoneIndices`) so 2,000+ bone
 * CloudRig/Rigify characters stay fast and compatible on every WebGL GPU!
 */
export function computeVertexSkinData(
  rawMesh: RawMeshData,
  object: BlendObjectData,
  armature: BlendArmatureData,
): { joints: Uint16Array; weights: Float32Array; usedBoneIndices: number[] } | null {
  if (!rawMesh.deformWeights || armature.bones.length === 0) return null;

  const boneIndexByName = new Map<string, number>();
  armature.bones.forEach((b, idx) => boneIndexByName.set(b.name, idx));

  const vgNames =
    object.vertexGroupNames.length > 0
      ? object.vertexGroupNames
      : rawMesh.vertexGroupNames ?? [];
  const groupToBone = new Int32Array(Math.max(1, vgNames.length));
  groupToBone.fill(-1);
  let matchedGroups = 0;
  for (let i = 0; i < vgNames.length; i++) {
    const bi = boneIndexByName.get(vgNames[i]);
    if (bi !== undefined) {
      groupToBone[i] = bi;
      matchedGroups++;
    }
  }
  if (matchedGroups === 0) return null;

  const totVert = rawMesh.totVert;
  const joints = new Uint16Array(totVert * 4);
  const weights = new Float32Array(totVert * 4);

  // Compact mapping: armatureBoneIdx -> localJointIdx (0..usedBoneIndices.length-1)
  const usedBoneIndices: number[] = [];
  const localByArmBone = new Map<number, number>();
  const getLocalJoint = (armBoneIdx: number): number => {
    let loc = localByArmBone.get(armBoneIdx);
    if (loc === undefined) {
      loc = usedBoneIndices.length;
      usedBoneIndices.push(armBoneIdx);
      localByArmBone.set(armBoneIdx, loc);
    }
    return loc;
  };

  for (let v = 0; v < totVert; v++) {
    const entries = rawMesh.deformWeights[v];
    if (!entries || entries.length === 0) {
      // Fallback: bind cleanly to root bone with weight 1.0 (glTF spec requires sum == 1)
      joints[v * 4] = getLocalJoint(0);
      weights[v * 4] = 1;
      continue;
    }

    const mapped: Array<{ bone: number; w: number }> = [];
    for (const e of entries) {
      const bone = e.groupIndex < groupToBone.length ? groupToBone[e.groupIndex] : -1;
      if (bone >= 0 && e.weight > 1e-6) {
        mapped.push({ bone, w: e.weight });
      }
    }

    if (mapped.length === 0) {
      joints[v * 4] = getLocalJoint(0);
      weights[v * 4] = 1;
      continue;
    }

    mapped.sort((a, b) => b.w - a.w);
    const top = mapped.slice(0, 4);
    let sum = 0;
    for (const item of top) sum += item.w;
    const invSum = sum > 1e-8 ? 1 / sum : 1;

    for (let k = 0; k < top.length; k++) {
      joints[v * 4 + k] = getLocalJoint(top[k].bone);
      weights[v * 4 + k] = top[k].w * invSum;
    }
  }

  return { joints, weights, usedBoneIndices };
}

/**
 * Computes glTF 2.0 `inverseBindMatrices` (`Float32Array` of `count * 16`)
 * in glTF Y-up space: `IBM_gltf_j = C * (inv(armWorldB * bone.armMatB) * meshWorldB) * C^-1`.
 */
export function computeInverseBindMatricesGltf(
  armature: BlendArmatureData,
  meshWorldBlender: readonly number[],
  armWorldBlender: readonly number[],
  boneIndices?: readonly number[],
): Float32Array {
  const count = boneIndices ? boneIndices.length : armature.bones.length;
  const out = new Float32Array(count * 16);

  for (let i = 0; i < count; i++) {
    const boneIdx = boneIndices ? boneIndices[i] : i;
    const bone = armature.bones[boneIdx];
    if (!bone) continue;
    const jointWorldB = mat4Multiply(armWorldBlender, bone.armMatrixBlender);
    const invJointB = mat4Invert(jointWorldB) ?? mat4Identity();
    const ibmBlender = mat4Multiply(invJointB, meshWorldBlender);
    const ibmGltf = blenderMatrixToGltf(ibmBlender);
    out.set(ibmGltf, i * 16);
  }

  return out;
}
