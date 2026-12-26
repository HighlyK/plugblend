import { readBlockStruct, readPointerStruct, resolveBlock, type StructReader } from './sdna.js';
import type {
  BlendConstraintIR,
  BlendConstraintType,
  BlendFile,
  BlendObjectData,
} from '../core/types.js';

// Blender eBConstraint_Types enum constants
const CONSTRAINT_TYPE_MAP: Record<number, BlendConstraintType> = {
  2: 'TRACK_TO',
  3: 'IK',
  4: 'FOLLOW_PATH',
  8: 'COPY_ROTATION',
  9: 'COPY_LOCATION',
  10: 'COPY_SCALE',
  13: 'LOCKED_TRACK',
  14: 'LIMIT_LOCATION',
  15: 'LIMIT_ROTATION',
  20: 'MAINTAIN_VOLUME',
  22: 'DAMPED_TRACK',
  24: 'SPLINE_IK',
};

const TRACK_AXIS_NAMES: Record<number, string> = {
  0: 'X',
  1: 'Y',
  2: 'Z',
  3: '-X',
  4: '-Y',
  5: '-Z',
};

const UP_AXIS_NAMES: Record<number, string> = {
  0: 'X',
  1: 'Y',
  2: 'Z',
};

function parseConstraintList(
  file: BlendFile,
  constraints: StructReader[],
  ownerType: 'object' | 'bone',
  ownerObj: BlendObjectData,
  objects: Map<bigint, BlendObjectData>,
  ownerBoneName?: string,
): BlendConstraintIR[] {
  const out: BlendConstraintIR[] = [];

  for (const con of constraints) {
    const typeCode = con.int('type', 0);
    const type: BlendConstraintType = CONSTRAINT_TYPE_MAP[typeCode] ?? 'OTHER';
    const name = con.string('name') || type;
    const flag = con.int('flag', 0);
    const enabled = (flag & 64) === 0; // CONSTRAINT_OFF = 1 << 6 = 64
    const influence = Math.max(0, Math.min(1, con.float('enforce', 1.0)));

    const dataAddr = con.ptr('data');
    const dataBlock = dataAddr !== 0n ? resolveBlock(file, dataAddr, con.ownerAddress) : undefined;
    const dataReader = dataBlock ? readBlockStruct(file, dataBlock) : null;

    const targetAddr = dataReader?.ptr('tar') ?? 0n;
    const targetObj = targetAddr !== 0n ? objects.get(targetAddr) : undefined;
    const targetName =
      targetObj?.name ??
      (targetAddr !== 0n ? readPointerStruct(file, targetAddr)?.idName(true) ?? null : null);
    const subtarget = dataReader?.string('subtarget') || undefined;

    const ir: BlendConstraintIR = {
      ownerType,
      ownerObjectName: ownerObj.name,
      ownerObjectAddress: ownerObj.address,
      ownerBoneName,
      name,
      type,
      blenderTypeCode: typeCode,
      enabled,
      influence,
      targetObjectAddress: targetAddr,
      targetObjectName: targetName,
      subtarget,
    };

    if (dataReader) {
      if (type === 'TRACK_TO' || type === 'DAMPED_TRACK' || type === 'LOCKED_TRACK') {
        const trackCode = dataReader.int('reserved1', dataReader.int('trackflag', 5));
        const upCode = dataReader.int('reserved2', dataReader.int('upflag', 1));
        ir.trackAxis = TRACK_AXIS_NAMES[trackCode] ?? '-Z';
        ir.upAxis = UP_AXIS_NAMES[upCode] ?? 'Y';
      } else if (type === 'COPY_LOCATION' || type === 'COPY_ROTATION') {
        const f = dataReader.int('flag', 7);
        ir.useX = (f & 1) !== 0;
        ir.useY = (f & 2) !== 0;
        ir.useZ = (f & 4) !== 0;
        ir.invertX = (f & 8) !== 0;
        ir.invertY = (f & 16) !== 0;
        ir.invertZ = (f & 32) !== 0;
        ir.useOffset = (f & 128) !== 0;
      } else if (type === 'MAINTAIN_VOLUME') {
        const axisCode = dataReader.int('flag', 1);
        ir.freeAxis = axisCode === 0 ? 'X' : axisCode === 2 ? 'Z' : 'Y';
        ir.volume = dataReader.float('volume', 1.0);
      } else if (type === 'FOLLOW_PATH') {
        const ff = dataReader.int('followflag', 0);
        ir.offset = dataReader.float('offset', 0);
        ir.offsetFactor = dataReader.float('offset_fac', 0);
        ir.followCurve = (ff & 1) !== 0; // FOLLOWPATH_FOLLOW = 1
        ir.trackAxis = TRACK_AXIS_NAMES[dataReader.int('trackflag', 1)] ?? 'Y';
        ir.upAxis = UP_AXIS_NAMES[dataReader.int('upflag', 2)] ?? 'Z';
      } else if (type === 'IK') {
        const poleAddr = dataReader.ptr('poletar');
        ir.poleTargetName =
          poleAddr !== 0n
            ? objects.get(poleAddr)?.name ?? readPointerStruct(file, poleAddr)?.idName(true) ?? null
            : null;
        ir.poleAngle = dataReader.float('poleangle', 0);
        ir.chainLength = dataReader.int('rootbone', 0);
        ir.iterations = Math.max(1, dataReader.int('iterations', 50));
        ir.weight = dataReader.float('weight', 1.0);
        ir.orientWeight = dataReader.float('orientweight', 0.0);
      } else if (type === 'SPLINE_IK') {
        ir.chainLength = Math.max(1, dataReader.int('chainlen', 4));
      }
    }

    out.push(ir);
  }

  return out;
}

/**
 * Extracts Object-level (`Object.constraints`) and Pose Bone-level (`bPoseChannel.constraints`)
 * constraints across all objects into `BlendConstraintIR[]`.
 */
export function extractConstraints(
  file: BlendFile,
  objects: Map<bigint, BlendObjectData>,
): BlendConstraintIR[] {
  const results: BlendConstraintIR[] = [];

  for (const obj of objects.values()) {
    const obBlock = file.blockByAddress.get(obj.address);
    if (!obBlock) continue;
    const ob = readBlockStruct(file, obBlock);
    if (!ob) continue;

    // 1. Object constraints
    const objCons = ob.listBase('constraints', 'bConstraint');
    if (objCons.length > 0) {
      results.push(...parseConstraintList(file, objCons, 'object', obj, objects));
    }

    // 2. Armature Pose Bone constraints
    const poseAddr = ob.ptr('pose');
    if (poseAddr !== 0n) {
      const pose = readPointerStruct(file, poseAddr, 'bPose');
      if (pose) {
        for (const pchan of pose.listBase('chanbase', 'bPoseChannel')) {
          const boneName = pchan.string('name');
          const bCons = pchan.listBase('constraints', 'bConstraint');
          if (bCons.length > 0) {
            results.push(...parseConstraintList(file, bCons, 'bone', obj, objects, boneName));
          }
        }
      }
    }
  }

  return results;
}
