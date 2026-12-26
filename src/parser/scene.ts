import { extractCompositor } from './cameras.js';
import { extractExcludedCollections, readCollectionTree } from './collections.js';
import { extractColorManagement, extractTimelineInfo } from './color-management.js';
import {
  composeBlenderLocalMatrix,
  isValidAffineMatrix,
  mat4Identity,
  mat4Invert,
  mat4Multiply,
} from '../utils/math.js';
import { extractSceneRigidBodyWorld } from './physics.js';
import { extractIdCustomProperties } from './properties.js';
import { extractPoseChannels } from './rigging.js';
import { readBlockStruct, readPointerArray, readPointerStruct, resolveBlock } from './sdna.js';
import type {
  BlendArmatureData,
  BlendCollectionInfo,
  BlendFile,
  BlendModifierInfo,
  BlendObjectData,
  BlendSceneData,
  BlendWorldData,
} from '../core/types.js';

const OBJECT_TYPE_MAP: Record<number, string> = {
  0: 'EMPTY',
  1: 'MESH',
  2: 'CURVE',
  3: 'SURF',
  4: 'FONT',
  5: 'MBALL',
  10: 'LIGHT',
  11: 'CAMERA',
  12: 'SPEAKER',
  13: 'LIGHTPROBE',
  22: 'LATTICE',
  25: 'ARMATURE',
  26: 'GPENCIL',
  27: 'CURVES',
  28: 'POINTCLOUD',
  29: 'VOLUME',
  30: 'GREASE_PENCIL',
};

const OB_HIDE_VIEWPORT = 1;
const OB_HIDE_RENDER = 4;
const OB_HIDE_CAMERA = 8;
const PARBONE = 7;

function isNonZeroVec3(v: number[]): boolean {
  return v.length === 3 && (Math.abs(v[0]) > 1e-8 || Math.abs(v[1]) > 1e-8 || Math.abs(v[2]) > 1e-8);
}

/**
 * Extracts all `OB` blocks and computes exact Blender world & local matrices across
 * all Blender versions (2.4x–5.3+), including Blender 5.2+ where `Object.obmat` was
 * removed from DNA and world transforms MUST be resolved via `M_parent * parentinv * TRS`.
 */
export function extractObjects(
  file: BlendFile,
  armatures?: Map<bigint, BlendArmatureData>,
): Map<bigint, BlendObjectData> {
  const objects = new Map<bigint, BlendObjectData>();
  const obBlocks = file.blocksByCode.get('OB') ?? [];

  for (const block of obBlocks) {
    const ob = readBlockStruct(file, block);
    if (!ob) continue;

    const name = ob.idName(true) || `Object_${block.oldAddress.toString(16)}`;
    const typeCode = ob.int('type', 0);
    const type = OBJECT_TYPE_MAP[typeCode] ?? `TYPE_${typeCode}`;
    const dataAddress = ob.ptr('data');
    const parentAddress = ob.ptr('parent');
    const partype = ob.int('partype', 0) & 0xf;
    const parsubstr = ob.string('parsubstr');
    const transflag = ob.int('transflag', 0);
    const instanceCollectionAddress = ob.ptr('instance_collection') || ob.ptr('dup_group');

    const loc = ob.floatArray('loc');
    const dloc = ob.floatArray('dloc');
    const rot = ob.floatArray('rot');
    const drot = ob.floatArray('drot');
    const quat = ob.floatArray('quat');
    const dquat = ob.floatArray('dquat');
    const rotAxis = ob.floatArray('rotAxis');
    const rotAngle = ob.float('rotAngle', 0);
    const rotMode = ob.int('rotmode', 1);
    const rawScale = ob.has('scale') ? ob.floatArray('scale') : ob.floatArray('size');
    const rawDscale = ob.has('dscale')
      ? ob.floatArray('dscale')
      : ob.has('dsize')
        ? ob.floatArray('dsize')
        : [1, 1, 1];
    // Guard against uninitialized zero `dscale` in legacy files
    const dscale = isNonZeroVec3(rawDscale) ? rawDscale : [1, 1, 1];

    const composedLocal = composeBlenderLocalMatrix({
      loc: loc.length === 3 ? loc : [0, 0, 0],
      dloc: dloc.length === 3 ? dloc : [0, 0, 0],
      rot: rot.length === 3 ? rot : [0, 0, 0],
      drot: drot.length === 3 ? drot : [0, 0, 0],
      quat: quat.length === 4 ? quat : [1, 0, 0, 0],
      dquat: dquat.length === 4 ? dquat : [1, 0, 0, 0],
      rotAxis: rotAxis.length === 3 ? rotAxis : [0, 0, 1],
      rotAngle,
      rotMode,
      scale: rawScale.length === 3 ? rawScale : [1, 1, 1],
      dscale,
    });

    const rawParentInv = ob.floatArray('parentinv');
    const hasValidParentInv = isValidAffineMatrix(rawParentInv);
    const parentInvBlender = hasValidParentInv ? rawParentInv : mat4Identity();

    const rawObmat = ob.has('obmat') ? ob.floatArray('obmat') : [];
    const hasValidObmat = isValidAffineMatrix(rawObmat);
    const matrixWorldBlender = hasValidObmat ? rawObmat : composedLocal;

    const totcol = ob.int('totcol', 0);
    const matAddrs = readPointerArray(file, ob.ptr('mat'), totcol, ob.ownerAddress);
    const materialOverrides: (bigint | null)[] = matAddrs.map((a) => (a !== 0n ? a : null));
    const materialBits: number[] = [];
    const matbitsAddr = ob.ptr('matbits');
    if (matbitsAddr !== 0n && totcol > 0) {
      const mbBlock = resolveBlock(file, matbitsAddr, ob.ownerAddress);
      if (mbBlock) {
        const count = Math.min(totcol, mbBlock.size);
        const mbSlice = file.source.readBytes(mbBlock.dataOffset, count);
        for (let i = 0; i < count; i++) materialBits.push(mbSlice[i]);
      }
    }

    const visFlag = ob.has('visibility_flag')
      ? ob.uint('visibility_flag', 0)
      : ob.uint('restrictflag', 0);
    const visibleViewport = (visFlag & OB_HIDE_VIEWPORT) === 0;
    const visibleRender = (visFlag & OB_HIDE_RENDER) === 0;
    const hiddenFromCamera =
      (type === 'MESH' || type === 'CURVE' || type === 'CURVES' || type === 'FONT' || type === 'SURF') &&
      (visFlag & OB_HIDE_CAMERA) !== 0;
    // Hide objects disabled for render, hidden in both viewport & render, or camera-invisible guide/blocker meshes
    const hidden = !visibleRender || (!visibleViewport && !visibleRender) || hiddenFromCamera;
    const customProperties = extractIdCustomProperties(file, ob);

    let vertexGroupNames = ob
      .listBase('defbase', 'bDeformGroup')
      .map((g) => g.string('name'));
    // Blender 3.0–5.3 moved vertex group names from `Object.defbase` onto `Mesh.vertex_group_names`
    if (vertexGroupNames.length === 0 && type === 'MESH' && dataAddress !== 0n) {
      const meReader = readPointerStruct(file, dataAddress, 'Mesh');
      if (meReader && meReader.has('vertex_group_names')) {
        vertexGroupNames = meReader
          .listBase('vertex_group_names', 'bDeformGroup')
          .map((g) => g.string('name'));
      }
    }

    let actionAddress = 0n;
    let actionSlotHandle = 0;
    const adtAddr = ob.ptr('adt');
    if (adtAddr !== 0n) {
      const adt = readPointerStruct(file, adtAddr, 'AnimData', ob.ownerAddress);
      if (adt) {
        actionAddress = adt.ptr('action');
        actionSlotHandle = adt.int('slot_handle', 0);
      }
    }

    const poseChannels = extractPoseChannels(file, ob);

    const modifiers: BlendModifierInfo[] = [];
    let armatureAddress = 0n;
    for (const mr of ob.listBase('modifiers')) {
      const md = mr.sub('modifier') ?? mr;
      const structName = mr.struct.name;
      const modName = md.string('name') || structName;
      const mode = md.int('mode', 3);
      modifiers.push({
        name: modName,
        type: structName,
        enabledViewport: (mode & 1) !== 0,
        enabledRender: (mode & 2) !== 0,
        evaluated: false,
      });
      if (structName === 'ArmatureModifierData') {
        const armObjAddr = mr.ptr('object');
        if (armObjAddr !== 0n) armatureAddress = armObjAddr;
      }
    }

    objects.set(block.oldAddress, {
      name,
      address: block.oldAddress,
      type,
      typeCode,
      dataAddress,
      parentAddress,
      parentInvBlender,
      hasValidParentInv,
      partype,
      parsubstr,
      transflag,
      armatureAddress,
      instanceCollectionAddress,
      matrixWorldBlender,
      matrixLocalBlender: composedLocal,
      composedLocalBlender: composedLocal,
      hasValidObmat,
      materialOverrides,
      materialBits,
      vertexGroupNames,
      poseChannels,
      actionAddress,
      actionSlotHandle,
      modifiers,
      hidden,
      visibleViewport,
      visibleRender,
      collections: [],
      customProperties,
    });
  }

  // Pass 2: Topological exact Blender world-matrix resolution for Blender 5.2+ (no saved `obmat`)
  // and any object missing a valid `obmat`. Formula: M_world = M_parent_world * M_bone? * parentinv * TRS_local
  const resolvedWorld = new Map<bigint, number[]>();
  const visiting = new Set<bigint>();

  const resolveWorldMatrix = (addr: bigint): number[] => {
    const cached = resolvedWorld.get(addr);
    if (cached) return cached;
    const obj = objects.get(addr);
    if (!obj) return mat4Identity();

    if (obj.hasValidObmat) {
      resolvedWorld.set(addr, obj.matrixWorldBlender);
      return obj.matrixWorldBlender;
    }

    if (obj.parentAddress === 0n || visiting.has(addr)) {
      resolvedWorld.set(addr, obj.composedLocalBlender);
      return obj.composedLocalBlender;
    }

    const parent = objects.get(obj.parentAddress);
    if (!parent) {
      resolvedWorld.set(addr, obj.composedLocalBlender);
      return obj.composedLocalBlender;
    }

    visiting.add(addr);
    let parentWorld = resolveWorldMatrix(obj.parentAddress);
    visiting.delete(addr);

    // Handle bone parenting (`partype === PARBONE` = 7): Blender parents to bone TAIL (`boneMat * T(0, len, 0)`)
    if (obj.partype === PARBONE && obj.parsubstr && parent.type === 'ARMATURE') {
      const poseCh = parent.poseChannels.get(obj.parsubstr);
      const arm = armatures?.get(parent.dataAddress);
      const bone = arm?.bones.find((b) => b.name === obj.parsubstr);
      const baseBoneMat =
        poseCh && isValidAffineMatrix(poseCh.poseMatrixBlender)
          ? poseCh.poseMatrixBlender
          : bone && isValidAffineMatrix(bone.armMatrixBlender)
            ? bone.armMatrixBlender
            : null;
      if (baseBoneMat) {
        const boneLen = bone
          ? Math.hypot(
              bone.tailBlender[0] - bone.headBlender[0],
              bone.tailBlender[1] - bone.headBlender[1],
              bone.tailBlender[2] - bone.headBlender[2],
            )
          : 0;
        const boneTailMat =
          boneLen > 1e-6
            ? mat4Multiply(baseBoneMat, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, boneLen, 0, 1])
            : baseBoneMat;
        parentWorld = mat4Multiply(parentWorld, boneTailMat);
      }
    }

    const localWithInv = obj.hasValidParentInv
      ? mat4Multiply(obj.parentInvBlender, obj.composedLocalBlender)
      : obj.composedLocalBlender;
    const world = mat4Multiply(parentWorld, localWithInv);
    resolvedWorld.set(addr, world);
    return world;
  };

  for (const obj of objects.values()) {
    if (obj.armatureAddress === 0n && obj.parentAddress !== 0n) {
      const parent = objects.get(obj.parentAddress);
      if (parent?.type === 'ARMATURE') {
        obj.armatureAddress = parent.address;
      }
    }

    obj.matrixWorldBlender = resolveWorldMatrix(obj.address);

    if (obj.parentAddress !== 0n) {
      const parent = objects.get(obj.parentAddress);
      if (parent) {
        const parentWorld = resolveWorldMatrix(parent.address);
        const invParent = mat4Invert(parentWorld);
        if (invParent) {
          obj.matrixLocalBlender = mat4Multiply(invParent, obj.matrixWorldBlender);
        } else if (obj.hasValidParentInv) {
          obj.matrixLocalBlender = mat4Multiply(obj.parentInvBlender, obj.composedLocalBlender);
        }
      }
    } else {
      obj.matrixLocalBlender = obj.matrixWorldBlender;
    }
  }

  return objects;
}

export function extractScenes(
  file: BlendFile,
  objects: Map<bigint, BlendObjectData>,
  worlds: Map<bigint, BlendWorldData>,
): { scenes: BlendSceneData[]; activeSceneIndex: number } {
  const sceneBlocks = file.blocksByCode.get('SC') ?? [];

  let activeSceneAddr = 0n;
  for (const wmb of file.blocksByCode.get('WM') ?? []) {
    const wm = readBlockStruct(file, wmb);
    if (!wm) continue;
    for (const win of wm.listBase('windows', 'wmWindow')) {
      const scAddr = win.ptr('scene');
      if (scAddr !== 0n) {
        activeSceneAddr = scAddr;
        break;
      }
    }
    if (activeSceneAddr !== 0n) break;
  }

  const scenes: BlendSceneData[] = [];
  let activeSceneIndex = 0;

  for (let i = 0; i < sceneBlocks.length; i++) {
    const sb = sceneBlocks[i];
    const sc = readBlockStruct(file, sb);
    if (!sc) continue;

    if (sb.oldAddress === activeSceneAddr) activeSceneIndex = scenes.length;

    const name = sc.idName(true) || `Scene_${i}`;
    const activeCameraAddress = sc.ptr('camera');
    const worldAddress = sc.ptr('world');
    const colorManagement = extractColorManagement(sc);
    const timeline = extractTimelineInfo(sc);
    const compositor = extractCompositor(file, sc);
    const rigidBodyWorld = extractSceneRigidBodyWorld(file, sc);
    const customProperties = extractIdCustomProperties(file, sc);

    let renderWidth = 1920;
    let renderHeight = 1080;
    const rd = sc.sub('r');
    if (rd) {
      const xsch = rd.int('xsch', 1920);
      const ysch = rd.int('ysch', 1080);
      if (xsch > 0 && ysch > 0) {
        renderWidth = xsch;
        renderHeight = ysch;
      }
    }

    const world = worlds.get(worldAddress);
    const worldColor: [number, number, number] = world
      ? [...world.environment.color]
      : [0.05, 0.05, 0.05];

    const objectSet = new Set<bigint>();
    const collections: BlendCollectionInfo[] = [];
    const excludedCols = extractExcludedCollections(file, sc);

    const masterColAddr = sc.ptr('master_collection');
    if (masterColAddr !== 0n) {
      const master = readCollectionTree(file, masterColAddr, objects, excludedCols, objectSet);
      if (master) collections.push(master);
    }

    if (objectSet.size === 0 && sc.has('base')) {
      for (const base of sc.listBase('base', 'Base')) {
        const obAddr = base.ptr('object');
        if (obAddr !== 0n && objects.has(obAddr)) objectSet.add(obAddr);
      }
    }

    scenes.push({
      name,
      address: sb.oldAddress,
      activeCameraAddress,
      worldAddress,
      renderWidth,
      renderHeight,
      objectAddresses: Array.from(objectSet),
      collections,
      worldColor,
      colorManagement,
      timeline,
      compositor,
      rigidBodyWorld,
      customProperties,
    });
  }

  if (scenes.length === 0 && objects.size > 0) {
    scenes.push({
      name: 'Scene',
      address: 0n,
      activeCameraAddress: 0n,
      worldAddress: 0n,
      renderWidth: 1920,
      renderHeight: 1080,
      objectAddresses: Array.from(objects.keys()),
      collections: [],
      worldColor: [0.05, 0.05, 0.05],
      colorManagement: {
        viewTransform: 'Standard',
        look: 'None',
        exposure: 0,
        exposureMultiplier: 1,
        gamma: 1,
        displayDevice: 'sRGB',
      },
      timeline: {
        fps: 24,
        fpsBase: 1,
        effectiveFps: 24,
        startFrame: 1,
        endFrame: 250,
        currentFrame: 1,
        renderEngine: 'BLENDER_EEVEE',
      },
      compositor: null,
      rigidBodyWorld: null,
      customProperties: {},
    });
  }

  return { scenes, activeSceneIndex };
}
