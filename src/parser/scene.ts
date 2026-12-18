import { extractCompositor } from './cameras.js';
import { extractExcludedCollections, readCollectionTree } from './collections.js';
import { extractColorManagement, extractTimelineInfo } from './color-management.js';
import {
  composeBlenderLocalMatrix,
  isValidAffineMatrix,
  mat4Invert,
  mat4Multiply,
} from '../utils/math.js';
import { extractSceneRigidBodyWorld } from './physics.js';
import { extractIdCustomProperties } from './properties.js';
import { extractPoseChannels } from './rigging.js';
import { readBlockStruct, readPointerArray, readPointerStruct, resolveBlock } from './sdna.js';
import type {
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
  22: 'LATTICE',
  25: 'ARMATURE',
  26: 'GPENCIL',
  27: 'LIGHTPROBE',
  28: 'CURVES',
  29: 'POINTCLOUD',
  30: 'VOLUME',
};

export function extractObjects(file: BlendFile): Map<bigint, BlendObjectData> {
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
    const scale = ob.has('scale') ? ob.floatArray('scale') : ob.floatArray('size');
    const dscale = ob.has('dscale') ? ob.floatArray('dscale') : [1, 1, 1];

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
      scale: scale.length === 3 ? scale : [1, 1, 1],
      dscale: dscale.length === 3 ? dscale : [1, 1, 1],
    });

    const rawObmat = ob.floatArray('obmat');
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
        for (let i = 0; i < count; i++) materialBits.push(file.bytes[mbBlock.dataOffset + i]);
      }
    }

    const visFlag = ob.has('visibility_flag')
      ? ob.uint('visibility_flag', 0)
      : ob.uint('restrictflag', 0);
    const visibleViewport = (visFlag & 1) === 0;
    const visibleRender = (visFlag & 4) === 0;
    const hidden = !visibleViewport && !visibleRender;
    const customProperties = extractIdCustomProperties(file, ob);

    const vertexGroupNames = ob
      .listBase('defbase', 'bDeformGroup')
      .map((g) => g.string('name'));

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
      armatureAddress,
      instanceCollectionAddress,
      matrixWorldBlender,
      matrixLocalBlender: composedLocal,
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

  for (const obj of objects.values()) {
    if (obj.armatureAddress === 0n && obj.parentAddress !== 0n) {
      const parent = objects.get(obj.parentAddress);
      if (parent?.type === 'ARMATURE') {
        obj.armatureAddress = parent.address;
      }
    }

    if (obj.parentAddress !== 0n) {
      const parent = objects.get(obj.parentAddress);
      if (parent && obj.hasValidObmat && parent.hasValidObmat) {
        const invParent = mat4Invert(parent.matrixWorldBlender);
        if (invParent) {
          obj.matrixLocalBlender = mat4Multiply(invParent, obj.matrixWorldBlender);
        }
      }
    } else if (obj.hasValidObmat) {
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
