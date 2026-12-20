import { readBlockStruct, readPointer, readPointerStruct, resolveBlock, type StructReader } from './sdna.js';
import type {
  BlendFile,
  BlendObjectData,
  BlendPointCacheTrack,
  BlendRigidBodyObject,
  BlendRigidBodyWorld,
  RigidBodyShape,
  RigidBodyType,
} from '../core/types.js';

const RB_SHAPES: Record<number, RigidBodyShape> = {
  0: 'BOX',
  1: 'SPHERE',
  2: 'CAPSULE',
  3: 'CYLINDER',
  4: 'CONE',
  5: 'CONVEX_HULL',
  6: 'MESH',
};

// Blender BPHYS_DATA_* slot index inside PTCacheMem.data[8]
const BPHYS_DATA_LOCATION = 1;

/**
 * Extracts `Scene.rigidbody_world` + `Scene.physics_settings.gravity` in glTF Y-up coordinates.
 */
export function extractSceneRigidBodyWorld(
  file: BlendFile,
  sceneReader: StructReader,
): BlendRigidBodyWorld | null {
  const rbwAddr = sceneReader.ptr('rigidbody_world');
  if (rbwAddr === 0n) return null;
  const rbw = readPointerStruct(file, rbwAddr, 'RigidBodyWorld');
  if (!rbw) return null;

  // Gravity lives on Scene.physics_settings.gravity (Blender Z-up [0, 0, -9.81] -> glTF Y-up [0, -9.81, 0])
  const phys = sceneReader.sub('physics_settings');
  const gArr = phys?.floatArray('gravity') ?? [0, 0, -9.81];
  const gx = gArr[0] ?? 0;
  const gy = gArr[1] ?? 0;
  const gz = gArr[2] ?? -9.81;

  const substeps = rbw.has('substeps_per_frame')
    ? rbw.int('substeps_per_frame', 10)
    : rbw.int('steps_per_second', 60);
  const solverIters = rbw.has('solver_iterations')
    ? rbw.int('solver_iterations', 10)
    : rbw.int('num_solver_iterations', 10);
  const timeScale = rbw.float('time_scale', 1.0);
  const flag = rbw.int('flag', 0);
  const bodyCount = rbw.int('numbodies', 0);

  return {
    enabled: (flag & 1) === 0, // RBW_FLAG_MUTED = 1 << 0 (0 = active, 1 = muted)
    gravityGltf: [gx, gz, -gy],
    substepsPerFrame: Math.max(1, substeps),
    solverIterations: Math.max(1, solverIters),
    timeScale: Number.isFinite(timeScale) && timeScale > 0 ? timeScale : 1.0,
    bodyCount,
  };
}

/**
 * Extracts baked `PTCacheMem` vertex/point frames from a Blender `PointCache` struct.
 */
function readPointCacheTrack(
  file: BlendFile,
  ptCacheAddr: bigint,
  objectName: string,
  objectAddress: bigint,
  source: BlendPointCacheTrack['source'],
): BlendPointCacheTrack | null {
  if (ptCacheAddr === 0n) return null;
  const pc = readPointerStruct(file, ptCacheAddr, 'PointCache');
  if (!pc) return null;

  const memFrames = pc.listBase('mem_cache', 'PTCacheMem');
  if (memFrames.length === 0) return null;

  const le = file.header.endianness === 'little';
  const ptrSize = file.header.pointerSize;
  const frameEntries: Array<{ frame: number; points: Float32Array; count: number }> = [];

  for (const pm of memFrames) {
    const frameNum = pm.int('frame', 0);
    const totpoint = pm.int('totpoint', 0);
    const dataField = pm.field('data');
    if (totpoint <= 0 || !dataField) continue;

    // PTCacheMem.data[8]: slot 1 = BPHYS_DATA_LOCATION (float[3] per point in Blender Z-up)
    const locPtr = readPointer(file, pm.baseOffset + dataField.offset + BPHYS_DATA_LOCATION * ptrSize);
    if (locPtr === 0n) continue;
    const locBlock = resolveBlock(file, locPtr, pc.ownerAddress);
    if (!locBlock || locBlock.size < totpoint * 12) continue;

    const ptsGltf = new Float32Array(totpoint * 3);
    const { view, offset: base } = file.source.sliceView(locBlock.dataOffset, totpoint * 12);
    for (let i = 0; i < totpoint; i++) {
      const o = base + i * 12;
      const bx = view.getFloat32(o, le);
      const by = view.getFloat32(o + 4, le);
      const bz = view.getFloat32(o + 8, le);
      // Blender Z-up -> glTF Y-up
      ptsGltf[i * 3] = bx;
      ptsGltf[i * 3 + 1] = bz;
      ptsGltf[i * 3 + 2] = -by;
    }

    frameEntries.push({ frame: frameNum, points: ptsGltf, count: totpoint });
  }

  if (frameEntries.length === 0) return null;
  frameEntries.sort((a, b) => a.frame - b.frame);

  const pointCount = frameEntries[0].count;
  const validFrames = frameEntries.filter((f) => f.count === pointCount);
  const packed = new Float32Array(validFrames.length * pointCount * 3);
  const frames: number[] = [];

  for (let i = 0; i < validFrames.length; i++) {
    frames.push(validFrames[i].frame);
    packed.set(validFrames[i].points, i * pointCount * 3);
  }

  return {
    objectName,
    objectAddress,
    cacheName: pc.string('name') || `${objectName}_${source}`,
    source,
    startFrame: pc.int('startframe', frames[0] ?? 1),
    endFrame: pc.int('endframe', frames[frames.length - 1] ?? 1),
    step: Math.max(1, pc.int('step', 1)),
    pointCount,
    frames,
    positionsGltf: packed,
  };
}

/**
 * Extracts `RigidBodyOb` physics descriptors and baked `PointCache` vertex-frame caches
 * (Cloth modifiers, SoftBody, RigidBodyWorld) across all objects.
 */
export function extractPhysics(
  file: BlendFile,
  objects: Map<bigint, BlendObjectData>,
): {
  rigidBodies: BlendRigidBodyObject[];
  pointCaches: BlendPointCacheTrack[];
} {
  const rigidBodies: BlendRigidBodyObject[] = [];
  const pointCaches: BlendPointCacheTrack[] = [];

  for (const obj of objects.values()) {
    const obBlock = file.blockByAddress.get(obj.address);
    if (!obBlock) continue;
    const ob = readBlockStruct(file, obBlock);
    if (!ob) continue;

    // 1. RigidBodyOb
    const rboAddr = ob.ptr('rigidbody_object');
    if (rboAddr !== 0n) {
      const rbo = readPointerStruct(file, rboAddr, 'RigidBodyOb');
      if (rbo) {
        const typeCode = rbo.int('type', 0);
        const type: RigidBodyType = typeCode === 1 ? 'PASSIVE' : 'ACTIVE';
        const shapeCode = rbo.int('shape', 0);
        const shape: RigidBodyShape = RB_SHAPES[shapeCode] ?? 'CONVEX_HULL';
        const flag = rbo.int('flag', 1);

        rigidBodies.push({
          objectName: obj.name,
          objectAddress: obj.address,
          type,
          shape,
          mass: Math.max(0.001, rbo.float('mass', 1.0)),
          friction: Math.max(0, rbo.float('friction', 0.5)),
          restitution: Math.max(0, rbo.float('restitution', 0.0)),
          margin: Math.max(0, rbo.float('margin', 0.04)),
          linearDamping: Math.max(0, Math.min(1, rbo.float('lin_damping', 0.04))),
          angularDamping: Math.max(0, Math.min(1, rbo.float('ang_damping', 0.1))),
          kinematic: (flag & 2) !== 0, // RBO_FLAG_KINEMATIC = 2
          enabled: (flag & 1) !== 0, // RBO_FLAG_ENABLED = 1 (or active by default)
        });
      }
    }

    // 2. SoftBody PointCache
    const softAddr = ob.ptr('soft');
    if (softAddr !== 0n) {
      const sb = readPointerStruct(file, softAddr, 'SoftBody');
      if (sb) {
        const track = readPointCacheTrack(file, sb.ptr('pointcache'), obj.name, obj.address, 'SOFT_BODY');
        if (track) pointCaches.push(track);
      }
    }

    // 3. ClothModifierData PointCache
    for (const mr of ob.listBase('modifiers')) {
      if (mr.struct.name === 'ClothModifierData') {
        const track = readPointCacheTrack(file, mr.ptr('point_cache'), obj.name, obj.address, 'CLOTH');
        if (track) pointCaches.push(track);
      }
    }
  }

  return { rigidBodies, pointCaches };
}
