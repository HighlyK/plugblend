import {
  blenderCameraOrLightMatrixToGltf,
  blenderMatrixToGltf,
  composeTRS,
  eulerToQuat,
  mat4Multiply,
  normalizeQuat,
  QUAT_BLENDER_TO_GLTF,
  quatMultiply,
  tryDecomposeTRS,
  type Quat,
} from '../utils/math.js';
import {
  readBlockStruct,
  readCStringFromSource,
  readPointerArray,
  readPointerStruct,
  resolveBlock,
  type StructReader,
} from './sdna.js';
import type {
  BlendAnimationClip,
  BlendArmatureData,
  BlendFile,
  BlendKeyframeChannel,
  BlendMeshData,
  BlendObjectData,
} from '../core/types.js';

interface BezKey {
  hlx: number;
  hly: number;
  px: number;
  py: number;
  hrx: number;
  hry: number;
  ipo: number; // 0=CONSTANT, 1=LINEAR, 2=BEZIER
}

interface ParsedFCurve {
  rnaPath: string;
  arrayIndex: number;
  keys: BezKey[];
}

function readFCurve(file: BlendFile, fc: StructReader): ParsedFCurve | null {
  const pathAddr = fc.ptr('rna_path');
  if (pathAddr === 0n) return null;
  const pathBlock = resolveBlock(file, pathAddr, fc.ownerAddress);
  if (!pathBlock) return null;

  const rnaPath = readCStringFromSource(file.source, pathBlock.dataOffset, pathBlock.size);
  if (!rnaPath) return null;

  const arrayIndex = fc.int('array_index', 0);
  const totvert = fc.int('totvert', 0);
  const beztAddr = fc.ptr('bezt');
  if (totvert <= 0 || beztAddr === 0n) return null;

  const beztBlock = resolveBlock(file, beztAddr, fc.ownerAddress);
  const beztStruct = file.dna.structsByName.get('BezTriple');
  if (!beztBlock || !beztStruct) return null;

  const vecOff = beztStruct.fieldMap.get('vec')?.offset ?? 0;
  const ipoOff = beztStruct.fieldMap.get('ipo')?.offset ?? 48;
  const stride = beztStruct.size;
  const count = Math.min(totvert, Math.floor(beztBlock.size / stride));
  if (count <= 0) return null;

  const le = file.header.endianness === 'little';
  const keys: BezKey[] = new Array(count);
  const { bytes: bzBytes, view: bzView, offset: bzBase } = file.source.sliceView(
    beztBlock.dataOffset,
    count * stride,
  );

  for (let i = 0; i < count; i++) {
    const base = bzBase + i * stride;
    const vo = base + vecOff;
    keys[i] = {
      hlx: bzView.getFloat32(vo, le),
      hly: bzView.getFloat32(vo + 4, le),
      px: bzView.getFloat32(vo + 12, le),
      py: bzView.getFloat32(vo + 16, le),
      hrx: bzView.getFloat32(vo + 24, le),
      hry: bzView.getFloat32(vo + 28, le),
      ipo: bzBytes[base + ipoOff],
    };
  }

  keys.sort((a, b) => a.px - b.px);
  return { rnaPath, arrayIndex, keys };
}

/**
 * Evaluates a cubic 2D Bezier segment (Blender FCurve) at `x` by solving B_x(t) = x
 * with Newton-Raphson + bisection fallback, then returning B_y(t).
 */
function evalCubicBezierSegment(k0: BezKey, k1: BezKey, x: number): number {
  const x0 = k0.px;
  const y0 = k0.py;
  let x1 = k0.hrx;
  const y1 = k0.hry;
  let x2 = k1.hlx;
  const y2 = k1.hly;
  const x3 = k1.px;
  const y3 = k1.py;

  // Clamp handles to [x0, x3] to keep x(t) monotonic (Blender's BKE_fcurve_correct_bezpart)
  const dx = x3 - x0;
  if (dx <= 1e-8) return y0;
  if (x1 < x0) x1 = x0;
  if (x2 > x3) x2 = x3;
  const len1 = x1 - x0;
  const len2 = x3 - x2;
  if (len1 + len2 > dx) {
    const scale = dx / (len1 + len2);
    x1 = x0 + len1 * scale;
    x2 = x3 - len2 * scale;
  }

  const evalX = (t: number) => {
    const u = 1 - t;
    return u * u * u * x0 + 3 * u * u * t * x1 + 3 * u * t * t * x2 + t * t * t * x3;
  };
  const evalDX = (t: number) => {
    const u = 1 - t;
    return 3 * u * u * (x1 - x0) + 6 * u * t * (x2 - x1) + 3 * t * t * (x3 - x2);
  };

  let lo = 0;
  let hi = 1;
  let t = (x - x0) / dx;
  for (let iter = 0; iter < 10; iter++) {
    const err = evalX(t) - x;
    if (Math.abs(err) < 1e-6) break;
    if (err < 0) lo = t;
    else hi = t;
    const deriv = evalDX(t);
    const next = Math.abs(deriv) > 1e-6 ? t - err / deriv : 0.5 * (lo + hi);
    t = next > lo && next < hi ? next : 0.5 * (lo + hi);
  }

  const u = 1 - t;
  return u * u * u * y0 + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t * t * t * y3;
}

export function evaluateFCurveAtFrame(curve: ParsedFCurve, frame: number): number {
  const keys = curve.keys;
  if (keys.length === 0) return 0;
  if (keys.length === 1 || frame <= keys[0].px) return keys[0].py;
  if (frame >= keys[keys.length - 1].px) return keys[keys.length - 1].py;

  // Binary search segment [k0, k1] containing frame
  let lo = 0;
  let hi = keys.length - 2;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (frame < keys[mid].px) hi = mid - 1;
    else if (frame > keys[mid + 1].px) lo = mid + 1;
    else {
      lo = mid;
      break;
    }
  }

  const k0 = keys[lo];
  const k1 = keys[lo + 1];
  if (k0.ipo === 0) return k0.py; // CONSTANT
  if (k0.ipo === 1) {
    // LINEAR
    const span = k1.px - k0.px;
    const f = span > 1e-8 ? (frame - k0.px) / span : 0;
    return k0.py + (k1.py - k0.py) * f;
  }
  return evalCubicBezierSegment(k0, k1, frame);
}

/**
 * Extracts all FCurves from a `bAction`, supporting BOTH:
 * - Legacy Blender 2.7x–4.3: `bAction.curves` (`ListBase` of `FCurve`)
 * - Modern Blender 4.4–5.x **Slotted Actions**: `bAction.layers` -> `ActionLayer.strips` ->
 *   `ActionStrip.channelbags` (matched by `slot_handle`!) -> `ActionChannelbag.fcurves`
 */
function extractActionFCurves(
  file: BlendFile,
  actionReader: StructReader,
  slotHandle: number | null,
): { format: 'legacy' | 'slotted'; fcurves: ParsedFCurve[] } {
  const fcurves: ParsedFCurve[] = [];
  const owner = actionReader.ownerAddress;

  // 1a. Blender 5.0+ Slotted Actions (`strip_keyframe_data_array` -> `ActionStripKeyframeData` -> `ActionChannelBag` -> `fcurve_array`)
  const stripKfNum = actionReader.int('strip_keyframe_data_array_num', 0);
  const stripKfPtr = actionReader.ptr('strip_keyframe_data_array');
  if (stripKfNum > 0 && stripKfPtr !== 0n) {
    const kfAddrs = readPointerArray(file, stripKfPtr, stripKfNum, owner);
    for (const kfAddr of kfAddrs) {
      const kf = readPointerStruct(file, kfAddr, 'ActionStripKeyframeData', owner);
      if (!kf) continue;
      const cbNum = kf.int('channelbag_array_num', 0);
      const cbAddrs = readPointerArray(
        file,
        kf.ptr('channelbag_array') || kf.ptr('channelbags'),
        cbNum,
        owner,
      );
      for (const cbAddr of cbAddrs) {
        const cb =
          readPointerStruct(file, cbAddr, 'ActionChannelBag', owner) ??
          readPointerStruct(file, cbAddr, 'ActionChannelbag', owner);
        if (!cb) continue;
        const cbSlot = cb.int('slot_handle', 0);
        if (slotHandle !== null && slotHandle !== 0 && cbSlot !== 0 && cbSlot !== slotHandle) {
          continue;
        }
        const fcNum = cb.int('fcurve_array_num', 0);
        const fcAddrs = readPointerArray(
          file,
          cb.ptr('fcurve_array') || cb.ptr('fcurves'),
          fcNum,
          owner,
        );
        for (const fcAddr of fcAddrs) {
          const fcReader = readPointerStruct(file, fcAddr, 'FCurve', owner);
          if (!fcReader) continue;
          const parsed = readFCurve(file, fcReader);
          if (parsed) fcurves.push(parsed);
        }
      }
    }
    if (fcurves.length > 0) {
      return { format: 'slotted', fcurves };
    }
  }

  // 1b. Blender 4.4–4.5 Slotted Action layers (`layers` -> `ActionLayer.strips` -> `ActionKeyframeStrip.channelbags` -> `ActionChannelbag.fcurves`)
  const layerNum = actionReader.int('layer_array_num', 0);
  const layersPtr = actionReader.ptr('layers') || actionReader.ptr('layer_array');
  if (layerNum > 0 && layersPtr !== 0n) {
    const layerAddrs = readPointerArray(file, layersPtr, layerNum, owner);
    for (const lAddr of layerAddrs) {
      const layer = readPointerStruct(file, lAddr, 'ActionLayer', owner);
      if (!layer) continue;
      const stripNum = layer.int('strip_array_num', 0);
      const stripAddrs = readPointerArray(
        file,
        layer.ptr('strips') || layer.ptr('strip_array'),
        stripNum,
        owner,
      );
      for (const sAddr of stripAddrs) {
        const strip =
          readPointerStruct(file, sAddr, 'ActionKeyframeStrip', owner) ??
          readPointerStruct(file, sAddr, 'ActionStrip', owner);
        if (!strip) continue;
        const cbNum = strip.int('channelbag_array_num', 0);
        const cbAddrs = readPointerArray(
          file,
          strip.ptr('channelbags') || strip.ptr('channelbag_array'),
          cbNum,
          owner,
        );
        for (const cbAddr of cbAddrs) {
          const cb =
            readPointerStruct(file, cbAddr, 'ActionChannelbag', owner) ??
            readPointerStruct(file, cbAddr, 'ActionChannelBag', owner);
          if (!cb) continue;
          const cbSlot = cb.int('slot_handle', 0);
          if (slotHandle !== null && slotHandle !== 0 && cbSlot !== 0 && cbSlot !== slotHandle) {
            continue;
          }
          const fcNum = cb.int('fcurve_array_num', 0);
          const fcAddrs = readPointerArray(
            file,
            cb.ptr('fcurves') || cb.ptr('fcurve_array'),
            fcNum,
            owner,
          );
          for (const fcAddr of fcAddrs) {
            const fcReader = readPointerStruct(file, fcAddr, 'FCurve', owner);
            if (!fcReader) continue;
            const parsed = readFCurve(file, fcReader);
            if (parsed) fcurves.push(parsed);
          }
        }
      }
    }
    if (fcurves.length > 0) {
      return { format: 'slotted', fcurves };
    }
  }

  // 2. Legacy bAction.curves ListBase
  for (const fcReader of actionReader.listBase('curves', 'FCurve')) {
    const parsed = readFCurve(file, fcReader);
    if (parsed) fcurves.push(parsed);
  }

  return { format: 'legacy', fcurves };
}

function buildSampleFrames(curves: ParsedFCurve[], maxSamples = 600): number[] {
  let minF = Infinity;
  let maxF = -Infinity;
  let hasBezier = false;
  const exactFrames = new Set<number>();

  for (const c of curves) {
    for (const k of c.keys) {
      if (k.px < minF) minF = k.px;
      if (k.px > maxF) maxF = k.px;
      exactFrames.add(k.px);
      if (k.ipo === 2) hasBezier = true;
    }
  }

  if (!Number.isFinite(minF) || !Number.isFinite(maxF)) return [];
  if (Math.abs(maxF - minF) < 1e-6) return [minF];

  if (!hasBezier) {
    return Array.from(exactFrames).sort((a, b) => a - b);
  }

  // Densely resample Bezier segments at 1-frame step (capped at maxSamples) while preserving exact keys
  const span = maxF - minF;
  const step = Math.max(1, span / Math.min(maxSamples, Math.max(2, Math.ceil(span))));
  for (let f = minF; f < maxF; f += step) {
    exactFrames.add(f);
  }
  exactFrames.add(maxF);
  return Array.from(exactFrames).sort((a, b) => a - b);
}

function blenderQuatToGltf(q: Quat): Quat {
  // Similarity transform q_C * q_b * q_C^-1 for C = Rx(-90 deg) maps (x, y, z, w) -> (x, z, -y, w)
  return normalizeQuat([q[0], q[2], -q[1], q[3]]);
}

function parsePoseBonePath(rnaPath: string): { boneName: string; prop: string } | null {
  const m = rnaPath.match(/^pose\.bones\["([^"]+)"\]\.(.+)$/);
  if (!m) return null;
  return { boneName: m[1], prop: m[2] };
}

function parseShapeKeyPath(rnaPath: string): string | null {
  const m = rnaPath.match(/^key_blocks\["([^"]+)"\]\.value$/);
  return m ? m[1] : null;
}

/**
 * Extracts animations from `AnimData` bindings on Objects, Armatures, and Shape Keys (`Key`),
 * supporting both legacy `bAction.curves` and Blender 4.4+ Slotted Actions, with exact cubic
 * Bezier F-Curve resampling into glTF-ready keyframe tracks.
 */
export function extractAnimations(
  file: BlendFile,
  objects: Map<bigint, BlendObjectData>,
  meshes: Map<bigint, BlendMeshData>,
  armatures: Map<bigint, BlendArmatureData>,
  effectiveFps: number,
): BlendAnimationClip[] {
  const fps = Math.max(1, effectiveFps || 24);
  const clips: BlendAnimationClip[] = [];
  const emittedPairs = new Set<string>();

  // 1. Object & Armature Pose Actions (`Object.adt`)
  for (const obj of objects.values()) {
    if (obj.actionAddress === 0n) continue;
    const pairKey = `OB:${obj.address.toString(16)}:${obj.actionAddress.toString(16)}:${obj.actionSlotHandle}`;
    if (emittedPairs.has(pairKey)) continue;
    emittedPairs.add(pairKey);

    const actReader = readPointerStruct(file, obj.actionAddress, 'bAction');
    if (!actReader) continue;

    const actName = actReader.idName(true) || `Action_${clips.length}`;
    const { format, fcurves } = extractActionFCurves(
      file,
      actReader,
      obj.actionSlotHandle || null,
    );
    if (fcurves.length === 0) continue;

    const channels: BlendKeyframeChannel[] = [];
    const isCameraOrLight = obj.type === 'CAMERA' || obj.type === 'LIGHT';

    // Group object-level TRS curves
    const locCurves: Array<ParsedFCurve | undefined> = [];
    const rotEulCurves: Array<ParsedFCurve | undefined> = [];
    const rotQuatCurves: Array<ParsedFCurve | undefined> = [];
    const scaleCurves: Array<ParsedFCurve | undefined> = [];

    // Group pose bone curves by boneName
    const boneCurves = new Map<
      string,
      {
        loc: Array<ParsedFCurve | undefined>;
        eul: Array<ParsedFCurve | undefined>;
        quat: Array<ParsedFCurve | undefined>;
        scale: Array<ParsedFCurve | undefined>;
      }
    >();

    for (const fc of fcurves) {
      if (fc.rnaPath === 'location' && fc.arrayIndex >= 0 && fc.arrayIndex < 3) {
        locCurves[fc.arrayIndex] = fc;
      } else if (fc.rnaPath === 'rotation_euler' && fc.arrayIndex >= 0 && fc.arrayIndex < 3) {
        rotEulCurves[fc.arrayIndex] = fc;
      } else if (fc.rnaPath === 'rotation_quaternion' && fc.arrayIndex >= 0 && fc.arrayIndex < 4) {
        rotQuatCurves[fc.arrayIndex] = fc;
      } else if (fc.rnaPath === 'scale' && fc.arrayIndex >= 0 && fc.arrayIndex < 3) {
        scaleCurves[fc.arrayIndex] = fc;
      } else {
        const bp = parsePoseBonePath(fc.rnaPath);
        if (bp) {
          let entry = boneCurves.get(bp.boneName);
          if (!entry) {
            entry = { loc: [], eul: [], quat: [], scale: [] };
            boneCurves.set(bp.boneName, entry);
          }
          if (bp.prop === 'location' && fc.arrayIndex < 3) entry.loc[fc.arrayIndex] = fc;
          else if (bp.prop === 'rotation_euler' && fc.arrayIndex < 3) entry.eul[fc.arrayIndex] = fc;
          else if (bp.prop === 'rotation_quaternion' && fc.arrayIndex < 4) entry.quat[fc.arrayIndex] = fc;
          else if (bp.prop === 'scale' && fc.arrayIndex < 3) entry.scale[fc.arrayIndex] = fc;
        }
      }
    }

    // Read base local TRS of object in Blender space for missing channel defaults
    const obBlock = file.blockByAddress.get(obj.address);
    const obReader = obBlock ? readBlockStruct(file, obBlock) : null;
    const baseLoc = obReader?.floatArray('loc') ?? [0, 0, 0];
    const baseDloc = obReader?.floatArray('dloc') ?? [0, 0, 0];
    const baseRot = obReader?.floatArray('rot') ?? [0, 0, 0];
    const baseQuat = obReader?.floatArray('quat') ?? [1, 0, 0, 0];
    const baseScale = obReader?.has('scale')
      ? obReader.floatArray('scale')
      : obReader?.floatArray('size') ?? [1, 1, 1];
    const baseDscale = obReader?.has('dscale') ? obReader.floatArray('dscale') : [1, 1, 1];
    const rotMode = obReader?.int('rotmode', 1) ?? 1;

    // Check whether this object has a non-identity `parentinv` that must be baked into animated local TRS
    // so parented objects (e.g., `cube_diorama.blend` / Blender 5.3) never teleport away when animated!
    const hasNonIdentityParentInv = (() => {
      if (obj.parentAddress === 0n || !obj.hasValidParentInv) return false;
      const m = obj.parentInvBlender;
      for (let i = 0; i < 16; i++) {
        const exp = i % 5 === 0 ? 1 : 0;
        if (Math.abs(m[i] - exp) > 1e-4) return true;
      }
      return false;
    })();

    const activeLoc = locCurves.filter((c): c is ParsedFCurve => Boolean(c));
    const activeQuat = rotQuatCurves.filter((c): c is ParsedFCurve => Boolean(c));
    const activeEul = rotEulCurves.filter((c): c is ParsedFCurve => Boolean(c));
    const activeScale = scaleCurves.filter((c): c is ParsedFCurve => Boolean(c));

    if (
      hasNonIdentityParentInv &&
      (activeLoc.length > 0 || activeQuat.length > 0 || activeEul.length > 0 || activeScale.length > 0)
    ) {
      const allObjCurves = [...activeLoc, ...activeQuat, ...activeEul, ...activeScale];
      const frames = buildSampleFrames(allObjCurves);
      const startF = frames[0] ?? 0;
      const times = new Float32Array(frames.length);
      const tVals = new Float32Array(frames.length * 3);
      const rVals = new Float32Array(frames.length * 4);
      const sVals = new Float32Array(frames.length * 3);
      const useQuat = activeQuat.length > 0 || rotMode === 0;
      const safeDscale =
        baseDscale.length === 3 &&
        (Math.abs(baseDscale[0]) > 1e-8 || Math.abs(baseDscale[1]) > 1e-8 || Math.abs(baseDscale[2]) > 1e-8)
          ? baseDscale
          : [1, 1, 1];

      for (let i = 0; i < frames.length; i++) {
        const f = frames[i];
        times[i] = Math.max(0, (f - startF) / fps);
        const bx = (locCurves[0] ? evaluateFCurveAtFrame(locCurves[0], f) : baseLoc[0] ?? 0) + (baseDloc[0] ?? 0);
        const by = (locCurves[1] ? evaluateFCurveAtFrame(locCurves[1], f) : baseLoc[1] ?? 0) + (baseDloc[1] ?? 0);
        const bz = (locCurves[2] ? evaluateFCurveAtFrame(locCurves[2], f) : baseLoc[2] ?? 0) + (baseDloc[2] ?? 0);
        const sx = (scaleCurves[0] ? evaluateFCurveAtFrame(scaleCurves[0], f) : baseScale[0] ?? 1) * safeDscale[0];
        const sy = (scaleCurves[1] ? evaluateFCurveAtFrame(scaleCurves[1], f) : baseScale[1] ?? 1) * safeDscale[1];
        const sz = (scaleCurves[2] ? evaluateFCurveAtFrame(scaleCurves[2], f) : baseScale[2] ?? 1) * safeDscale[2];

        let qB: Quat;
        if (useQuat) {
          const w = rotQuatCurves[0] ? evaluateFCurveAtFrame(rotQuatCurves[0], f) : baseQuat[0] ?? 1;
          const x = rotQuatCurves[1] ? evaluateFCurveAtFrame(rotQuatCurves[1], f) : baseQuat[1] ?? 0;
          const y = rotQuatCurves[2] ? evaluateFCurveAtFrame(rotQuatCurves[2], f) : baseQuat[2] ?? 0;
          const z = rotQuatCurves[3] ? evaluateFCurveAtFrame(rotQuatCurves[3], f) : baseQuat[3] ?? 0;
          qB = normalizeQuat([x, y, z, w]);
        } else {
          const rx = rotEulCurves[0] ? evaluateFCurveAtFrame(rotEulCurves[0], f) : baseRot[0] ?? 0;
          const ry = rotEulCurves[1] ? evaluateFCurveAtFrame(rotEulCurves[1], f) : baseRot[1] ?? 0;
          const rz = rotEulCurves[2] ? evaluateFCurveAtFrame(rotEulCurves[2], f) : baseRot[2] ?? 0;
          qB = eulerToQuat(rx, ry, rz, rotMode > 0 ? rotMode : 1);
        }

        const localB = mat4Multiply(obj.parentInvBlender, composeTRS([bx, by, bz], qB, [sx, sy, sz]));
        const localG = isCameraOrLight
          ? blenderCameraOrLightMatrixToGltf(localB)
          : blenderMatrixToGltf(localB);
        const trs = tryDecomposeTRS(localG);
        if (trs) {
          tVals[i * 3] = trs.translation[0];
          tVals[i * 3 + 1] = trs.translation[1];
          tVals[i * 3 + 2] = trs.translation[2];
          rVals[i * 4] = trs.rotation[0];
          rVals[i * 4 + 1] = trs.rotation[1];
          rVals[i * 4 + 2] = trs.rotation[2];
          rVals[i * 4 + 3] = trs.rotation[3];
          sVals[i * 3] = trs.scale[0];
          sVals[i * 3 + 1] = trs.scale[1];
          sVals[i * 3 + 2] = trs.scale[2];
        }
      }
      const interp = allObjCurves.every((c) => c.keys.every((k) => k.ipo === 0)) ? 'STEP' : 'LINEAR';
      channels.push(
        { targetType: 'object', targetObjectAddress: obj.address, targetName: obj.name, property: 'translation', times, values: tVals, interpolation: interp },
        { targetType: 'object', targetObjectAddress: obj.address, targetName: obj.name, property: 'rotation', times, values: rVals, interpolation: interp },
        { targetType: 'object', targetObjectAddress: obj.address, targetName: obj.name, property: 'scale', times, values: sVals, interpolation: interp },
      );
    } else {
      // Emit Object translation channel
      if (activeLoc.length > 0) {
        const frames = buildSampleFrames(activeLoc);
        const startF = frames[0] ?? 0;
        const times = new Float32Array(frames.length);
        const values = new Float32Array(frames.length * 3);
        for (let i = 0; i < frames.length; i++) {
          const f = frames[i];
          times[i] = Math.max(0, (f - startF) / fps);
          const bx = (locCurves[0] ? evaluateFCurveAtFrame(locCurves[0], f) : baseLoc[0] ?? 0) + (baseDloc[0] ?? 0);
          const by = (locCurves[1] ? evaluateFCurveAtFrame(locCurves[1], f) : baseLoc[1] ?? 0) + (baseDloc[1] ?? 0);
          const bz = (locCurves[2] ? evaluateFCurveAtFrame(locCurves[2], f) : baseLoc[2] ?? 0) + (baseDloc[2] ?? 0);
          // Blender Z-up -> glTF Y-up: (x, z, -y)
          values[i * 3] = bx;
          values[i * 3 + 1] = bz;
          values[i * 3 + 2] = -by;
        }
        channels.push({
          targetType: 'object',
          targetObjectAddress: obj.address,
          targetName: obj.name,
          property: 'translation',
          times,
          values,
          interpolation: activeLoc.every((c) => c.keys.every((k) => k.ipo === 0)) ? 'STEP' : 'LINEAR',
        });
      }

      // Emit Object rotation channel (quaternion or euler)
      if (activeQuat.length > 0 || activeEul.length > 0) {
        const useQuat = activeQuat.length > 0;
        const src = useQuat ? activeQuat : activeEul;
        const frames = buildSampleFrames(src);
        const startF = frames[0] ?? 0;
        const times = new Float32Array(frames.length);
        const values = new Float32Array(frames.length * 4);
        for (let i = 0; i < frames.length; i++) {
          const f = frames[i];
          times[i] = Math.max(0, (f - startF) / fps);
          let qB: Quat;
          if (useQuat) {
            const w = rotQuatCurves[0] ? evaluateFCurveAtFrame(rotQuatCurves[0], f) : baseQuat[0] ?? 1;
            const x = rotQuatCurves[1] ? evaluateFCurveAtFrame(rotQuatCurves[1], f) : baseQuat[1] ?? 0;
            const y = rotQuatCurves[2] ? evaluateFCurveAtFrame(rotQuatCurves[2], f) : baseQuat[2] ?? 0;
            const z = rotQuatCurves[3] ? evaluateFCurveAtFrame(rotQuatCurves[3], f) : baseQuat[3] ?? 0;
            qB = normalizeQuat([x, y, z, w]);
          } else {
            const rx = rotEulCurves[0] ? evaluateFCurveAtFrame(rotEulCurves[0], f) : baseRot[0] ?? 0;
            const ry = rotEulCurves[1] ? evaluateFCurveAtFrame(rotEulCurves[1], f) : baseRot[1] ?? 0;
            const rz = rotEulCurves[2] ? evaluateFCurveAtFrame(rotEulCurves[2], f) : baseRot[2] ?? 0;
            qB = eulerToQuat(rx, ry, rz, rotMode > 0 ? rotMode : 1);
          }
          let qG = blenderQuatToGltf(qB);
          if (isCameraOrLight) {
            qG = normalizeQuat(quatMultiply(qG, QUAT_BLENDER_TO_GLTF));
          }
          values[i * 4] = qG[0];
          values[i * 4 + 1] = qG[1];
          values[i * 4 + 2] = qG[2];
          values[i * 4 + 3] = qG[3];
        }
        channels.push({
          targetType: 'object',
          targetObjectAddress: obj.address,
          targetName: obj.name,
          property: 'rotation',
          times,
          values,
          interpolation: src.every((c) => c.keys.every((k) => k.ipo === 0)) ? 'STEP' : 'LINEAR',
        });
      }

      // Emit Object scale channel
      if (activeScale.length > 0) {
        const frames = buildSampleFrames(activeScale);
        const startF = frames[0] ?? 0;
        const times = new Float32Array(frames.length);
        const values = new Float32Array(frames.length * 3);
        const safeDscale =
          baseDscale.length === 3 &&
          (Math.abs(baseDscale[0]) > 1e-8 || Math.abs(baseDscale[1]) > 1e-8 || Math.abs(baseDscale[2]) > 1e-8)
            ? baseDscale
            : [1, 1, 1];
        for (let i = 0; i < frames.length; i++) {
          const f = frames[i];
          times[i] = Math.max(0, (f - startF) / fps);
          const sx = (scaleCurves[0] ? evaluateFCurveAtFrame(scaleCurves[0], f) : baseScale[0] ?? 1) * safeDscale[0];
          const sy = (scaleCurves[1] ? evaluateFCurveAtFrame(scaleCurves[1], f) : baseScale[1] ?? 1) * safeDscale[1];
          const sz = (scaleCurves[2] ? evaluateFCurveAtFrame(scaleCurves[2], f) : baseScale[2] ?? 1) * safeDscale[2];
          values[i * 3] = sx;
          values[i * 3 + 1] = sz;
          values[i * 3 + 2] = sy;
        }
        channels.push({
          targetType: 'object',
          targetObjectAddress: obj.address,
          targetName: obj.name,
          property: 'scale',
          times,
          values,
          interpolation: activeScale.every((c) => c.keys.every((k) => k.ipo === 0)) ? 'STEP' : 'LINEAR',
        });
      }
    }

    // Emit Armature Pose Bone channels
    const armature = obj.type === 'ARMATURE' ? armatures.get(obj.dataAddress) : undefined;
    if (armature && boneCurves.size > 0) {
      const boneByName = new Map(armature.bones.map((b) => [b.name, b]));
      for (const [boneName, bc] of boneCurves.entries()) {
        const bone = boneByName.get(boneName);
        if (!bone) continue;
        const poseCh = obj.poseChannels.get(boneName);
        const allBoneCurves = [
          ...bc.loc,
          ...bc.eul,
          ...bc.quat,
          ...bc.scale,
        ].filter((c): c is ParsedFCurve => Boolean(c));
        if (allBoneCurves.length === 0) continue;

        const frames = buildSampleFrames(allBoneCurves);
        const startF = frames[0] ?? 0;
        const times = new Float32Array(frames.length);
        const tVals = new Float32Array(frames.length * 3);
        const rVals = new Float32Array(frames.length * 4);
        const sVals = new Float32Array(frames.length * 3);

        const hasLoc = bc.loc.some(Boolean);
        const hasRot = bc.quat.some(Boolean) || bc.eul.some(Boolean);
        const hasScl = bc.scale.some(Boolean);
        const useQuat = bc.quat.some(Boolean);
        const bRotMode = poseCh?.rotMode ?? 0;

        for (let i = 0; i < frames.length; i++) {
          const f = frames[i];
          times[i] = Math.max(0, (f - startF) / fps);

          const lx = bc.loc[0] ? evaluateFCurveAtFrame(bc.loc[0], f) : poseCh?.loc[0] ?? 0;
          const ly = bc.loc[1] ? evaluateFCurveAtFrame(bc.loc[1], f) : poseCh?.loc[1] ?? 0;
          const lz = bc.loc[2] ? evaluateFCurveAtFrame(bc.loc[2], f) : poseCh?.loc[2] ?? 0;

          const sx = bc.scale[0] ? evaluateFCurveAtFrame(bc.scale[0], f) : poseCh?.scale[0] ?? 1;
          const sy = bc.scale[1] ? evaluateFCurveAtFrame(bc.scale[1], f) : poseCh?.scale[1] ?? 1;
          const sz = bc.scale[2] ? evaluateFCurveAtFrame(bc.scale[2], f) : poseCh?.scale[2] ?? 1;

          let qPose: Quat;
          if (useQuat) {
            const w = bc.quat[0] ? evaluateFCurveAtFrame(bc.quat[0], f) : poseCh?.quat[0] ?? 1;
            const x = bc.quat[1] ? evaluateFCurveAtFrame(bc.quat[1], f) : poseCh?.quat[1] ?? 0;
            const y = bc.quat[2] ? evaluateFCurveAtFrame(bc.quat[2], f) : poseCh?.quat[2] ?? 0;
            const z = bc.quat[3] ? evaluateFCurveAtFrame(bc.quat[3], f) : poseCh?.quat[3] ?? 0;
            qPose = normalizeQuat([x, y, z, w]);
          } else if (bc.eul.some(Boolean)) {
            const rx = bc.eul[0] ? evaluateFCurveAtFrame(bc.eul[0], f) : poseCh?.eul[0] ?? 0;
            const ry = bc.eul[1] ? evaluateFCurveAtFrame(bc.eul[1], f) : poseCh?.eul[1] ?? 0;
            const rz = bc.eul[2] ? evaluateFCurveAtFrame(bc.eul[2], f) : poseCh?.eul[2] ?? 0;
            qPose = eulerToQuat(rx, ry, rz, bRotMode > 0 ? bRotMode : 1);
          } else {
            qPose = [0, 0, 0, 1];
          }

          // Pose delta in bone-local space composed on top of bone rest local matrix
          const poseDeltaB = composeTRS([lx, ly, lz], qPose, [sx, sy, sz]);
          const animLocalB = mat4Multiply(bone.localMatrixBlender, poseDeltaB);
          const animLocalG = blenderMatrixToGltf(animLocalB);
          const trs = tryDecomposeTRS(animLocalG);

          if (trs) {
            tVals[i * 3] = trs.translation[0];
            tVals[i * 3 + 1] = trs.translation[1];
            tVals[i * 3 + 2] = trs.translation[2];
            rVals[i * 4] = trs.rotation[0];
            rVals[i * 4 + 1] = trs.rotation[1];
            rVals[i * 4 + 2] = trs.rotation[2];
            rVals[i * 4 + 3] = trs.rotation[3];
            sVals[i * 3] = trs.scale[0];
            sVals[i * 3 + 1] = trs.scale[1];
            sVals[i * 3 + 2] = trs.scale[2];
          }
        }

        if (hasLoc) {
          channels.push({
            targetType: 'bone',
            targetObjectAddress: obj.address,
            targetName: obj.name,
            boneName,
            property: 'translation',
            times,
            values: tVals,
            interpolation: 'LINEAR',
          });
        }
        if (hasRot) {
          channels.push({
            targetType: 'bone',
            targetObjectAddress: obj.address,
            targetName: obj.name,
            boneName,
            property: 'rotation',
            times,
            values: rVals,
            interpolation: 'LINEAR',
          });
        }
        if (hasScl) {
          channels.push({
            targetType: 'bone',
            targetObjectAddress: obj.address,
            targetName: obj.name,
            boneName,
            property: 'scale',
            times,
            values: sVals,
            interpolation: 'LINEAR',
          });
        }
      }
    }

    if (channels.length > 0) {
      let duration = 0;
      for (const ch of channels) {
        if (ch.times.length > 0) {
          const last = ch.times[ch.times.length - 1];
          if (last > duration) duration = last;
        }
      }
      clips.push({
        name: actName,
        actionAddress: obj.actionAddress,
        slotHandle: obj.actionSlotHandle || null,
        format,
        duration,
        channels,
      });
    }
  }

  // 2. Shape Key Actions (`Key.adt`)
  for (const obj of objects.values()) {
    if (obj.type !== 'MESH') continue;
    const mesh = meshes.get(obj.dataAddress);
    if (!mesh || mesh.keyAddress === 0n || mesh.shapeKeyNames.length === 0) continue;

    const keyReader = readPointerStruct(file, mesh.keyAddress, 'Key');
    const adtAddr = keyReader?.ptr('adt') ?? 0n;
    if (adtAddr === 0n) continue;
    const adt = readPointerStruct(file, adtAddr, 'AnimData');
    const actAddr = adt?.ptr('action') ?? 0n;
    if (actAddr === 0n) continue;

    const slotHandle = adt?.int('slot_handle', 0) ?? 0;
    const actReader = readPointerStruct(file, actAddr, 'bAction');
    if (!actReader) continue;

    const { format, fcurves } = extractActionFCurves(file, actReader, slotHandle || null);
    const keyCurves = new Map<string, ParsedFCurve>();
    for (const fc of fcurves) {
      const kName = parseShapeKeyPath(fc.rnaPath);
      if (kName && mesh.shapeKeyNames.includes(kName)) {
        keyCurves.set(kName, fc);
      }
    }
    if (keyCurves.size === 0) continue;

    const allCurves = Array.from(keyCurves.values());
    const frames = buildSampleFrames(allCurves);
    const startF = frames[0] ?? 0;
    const numTargets = mesh.shapeKeyNames.length;
    const times = new Float32Array(frames.length);
    const values = new Float32Array(frames.length * numTargets);

    for (let i = 0; i < frames.length; i++) {
      const f = frames[i];
      times[i] = Math.max(0, (f - startF) / fps);
      for (let t = 0; t < numTargets; t++) {
        const kName = mesh.shapeKeyNames[t];
        const curve = keyCurves.get(kName);
        values[i * numTargets + t] = curve
          ? evaluateFCurveAtFrame(curve, f)
          : mesh.shapeKeyDefaults[t] ?? 0;
      }
    }

    const duration = times.length > 0 ? times[times.length - 1] : 0;
    clips.push({
      name: actReader.idName(true) || `${obj.name}_ShapeKeys`,
      actionAddress: actAddr,
      slotHandle: slotHandle || null,
      format,
      duration,
      channels: [
        {
          targetType: 'shapekey',
          targetObjectAddress: obj.address,
          targetName: obj.name,
          property: 'weights',
          times,
          values,
          interpolation: 'LINEAR',
        },
      ],
    });
  }

  // 2b. Camera Data Actions (`Camera.adt` -> animated `lens` focal length & `dof.focus_distance`)
  for (const obj of objects.values()) {
    if (obj.type !== 'CAMERA' || obj.dataAddress === 0n) continue;
    const camReader = readPointerStruct(file, obj.dataAddress, 'Camera');
    const adtAddr = camReader?.ptr('adt') ?? 0n;
    if (adtAddr === 0n) continue;
    const adt = readPointerStruct(file, adtAddr, 'AnimData', camReader?.ownerAddress ?? 0n);
    const actAddr = adt?.ptr('action') ?? 0n;
    if (actAddr === 0n) continue;
    const slotHandle = adt?.int('slot_handle', 0) ?? 0;
    const actReader = readPointerStruct(file, actAddr, 'bAction');
    if (!actReader) continue;

    const { format, fcurves } = extractActionFCurves(file, actReader, slotHandle || null);
    const lensCurve = fcurves.find((fc) => fc.rnaPath === 'lens');
    const dofCurve = fcurves.find((fc) => fc.rnaPath === 'dof.focus_distance');
    if (!lensCurve && !dofCurve) continue;

    const camChannels: BlendKeyframeChannel[] = [];
    if (lensCurve) {
      const frames = buildSampleFrames([lensCurve]);
      const startF = frames[0] ?? 0;
      const times = new Float32Array(frames.length);
      const values = new Float32Array(frames.length);
      for (let i = 0; i < frames.length; i++) {
        times[i] = Math.max(0, (frames[i] - startF) / fps);
        values[i] = Math.max(1, evaluateFCurveAtFrame(lensCurve, frames[i]));
      }
      camChannels.push({
        targetType: 'camera',
        targetObjectAddress: obj.address,
        targetName: obj.name,
        property: 'lens',
        times,
        values,
        interpolation: lensCurve.keys.every((k) => k.ipo === 0) ? 'STEP' : 'LINEAR',
      });
    }
    if (dofCurve) {
      const frames = buildSampleFrames([dofCurve]);
      const startF = frames[0] ?? 0;
      const times = new Float32Array(frames.length);
      const values = new Float32Array(frames.length);
      for (let i = 0; i < frames.length; i++) {
        times[i] = Math.max(0, (frames[i] - startF) / fps);
        values[i] = Math.max(0.05, evaluateFCurveAtFrame(dofCurve, frames[i]));
      }
      camChannels.push({
        targetType: 'camera',
        targetObjectAddress: obj.address,
        targetName: obj.name,
        property: 'dofFocusDistance',
        times,
        values,
        interpolation: dofCurve.keys.every((k) => k.ipo === 0) ? 'STEP' : 'LINEAR',
      });
    }

    if (camChannels.length > 0) {
      // Merge into existing object clip for this camera if one exists so scroll/playback scrubs lens together!
      const existingClip = clips.find((c) =>
        c.channels.some((ch) => ch.targetObjectAddress === obj.address && ch.targetType === 'object'),
      );
      if (existingClip) {
        existingClip.channels.push(...camChannels);
        for (const ch of camChannels) {
          if (ch.times.length > 0 && ch.times[ch.times.length - 1] > existingClip.duration) {
            existingClip.duration = ch.times[ch.times.length - 1];
          }
        }
      } else {
        let duration = 0;
        for (const ch of camChannels) {
          if (ch.times.length > 0 && ch.times[ch.times.length - 1] > duration) {
            duration = ch.times[ch.times.length - 1];
          }
        }
        clips.push({
          name: actReader.idName(true) || `${obj.name}_LensAction`,
          actionAddress: actAddr,
          slotHandle: slotHandle || null,
          format,
          duration,
          channels: camChannels,
        });
      }
    }
  }

  // 3. Standalone / Library Armature `bAction` blocks (`AC`) not directly bound to `Object.adt.action`
  //    (e.g. Blender Studio Rain's 19 facial expression / Action-Constraint pose actions).
  //    Marked `isLibraryAction: true` so they appear in clip pickers without auto-playing over rest pose!
  const emittedActionAddrs = new Set<bigint>(clips.map((c) => c.actionAddress));
  const armatureObjects: Array<{ obj: BlendObjectData; armature: BlendArmatureData; boneByName: Map<string, BlendArmatureData['bones'][number]> }> = [];
  for (const obj of objects.values()) {
    if (obj.type !== 'ARMATURE') continue;
    const arm = armatures.get(obj.dataAddress);
    if (!arm || arm.bones.length === 0) continue;
    armatureObjects.push({
      obj,
      armature: arm,
      boneByName: new Map(arm.bones.map((b) => [b.name, b])),
    });
  }

  if (armatureObjects.length > 0) {
    for (const acBlk of file.blocksByCode.get('AC') ?? []) {
      if (emittedActionAddrs.has(acBlk.oldAddress)) continue;
      const actReader = readBlockStruct(file, acBlk);
      if (!actReader) continue;
      const { format, fcurves } = extractActionFCurves(file, actReader, null);
      if (fcurves.length === 0) continue;

      const boneCurves = new Map<
        string,
        {
          loc: Array<ParsedFCurve | undefined>;
          eul: Array<ParsedFCurve | undefined>;
          quat: Array<ParsedFCurve | undefined>;
          scale: Array<ParsedFCurve | undefined>;
        }
      >();
      for (const fc of fcurves) {
        const bp = parsePoseBonePath(fc.rnaPath);
        if (!bp) continue;
        let entry = boneCurves.get(bp.boneName);
        if (!entry) {
          entry = { loc: [], eul: [], quat: [], scale: [] };
          boneCurves.set(bp.boneName, entry);
        }
        if (bp.prop === 'location' && fc.arrayIndex < 3) entry.loc[fc.arrayIndex] = fc;
        else if (bp.prop === 'rotation_euler' && fc.arrayIndex < 3) entry.eul[fc.arrayIndex] = fc;
        else if (bp.prop === 'rotation_quaternion' && fc.arrayIndex < 4) entry.quat[fc.arrayIndex] = fc;
        else if (bp.prop === 'scale' && fc.arrayIndex < 3) entry.scale[fc.arrayIndex] = fc;
      }
      if (boneCurves.size === 0) continue;

      // Pick the armature with the most matching bone names
      let bestArm = armatureObjects[0];
      let bestMatches = 0;
      for (const cand of armatureObjects) {
        let m = 0;
        for (const bn of boneCurves.keys()) {
          if (cand.boneByName.has(bn)) m++;
        }
        if (m > bestMatches) {
          bestMatches = m;
          bestArm = cand;
        }
      }
      if (bestMatches === 0) continue;

      const channels: BlendKeyframeChannel[] = [];
      for (const [boneName, bc] of boneCurves.entries()) {
        const bone = bestArm.boneByName.get(boneName);
        if (!bone) continue;
        const poseCh = bestArm.obj.poseChannels.get(boneName);
        const allBoneCurves = [...bc.loc, ...bc.eul, ...bc.quat, ...bc.scale].filter(
          (c): c is ParsedFCurve => Boolean(c),
        );
        if (allBoneCurves.length === 0) continue;
        const frames = buildSampleFrames(allBoneCurves, 120);
        const startF = frames[0] ?? 0;
        const times = new Float32Array(frames.length);
        const tVals = new Float32Array(frames.length * 3);
        const rVals = new Float32Array(frames.length * 4);
        const sVals = new Float32Array(frames.length * 3);

        const hasLoc = bc.loc.some(Boolean);
        const hasRot = bc.quat.some(Boolean) || bc.eul.some(Boolean);
        const hasScl = bc.scale.some(Boolean);
        const useQuat = bc.quat.some(Boolean);
        const bRotMode = poseCh?.rotMode ?? 0;

        for (let i = 0; i < frames.length; i++) {
          const f = frames[i];
          times[i] = Math.max(0, (f - startF) / fps);
          const lx = bc.loc[0] ? evaluateFCurveAtFrame(bc.loc[0], f) : poseCh?.loc[0] ?? 0;
          const ly = bc.loc[1] ? evaluateFCurveAtFrame(bc.loc[1], f) : poseCh?.loc[1] ?? 0;
          const lz = bc.loc[2] ? evaluateFCurveAtFrame(bc.loc[2], f) : poseCh?.loc[2] ?? 0;
          const sx = bc.scale[0] ? evaluateFCurveAtFrame(bc.scale[0], f) : poseCh?.scale[0] ?? 1;
          const sy = bc.scale[1] ? evaluateFCurveAtFrame(bc.scale[1], f) : poseCh?.scale[1] ?? 1;
          const sz = bc.scale[2] ? evaluateFCurveAtFrame(bc.scale[2], f) : poseCh?.scale[2] ?? 1;

          let qPose: Quat;
          if (useQuat) {
            const w = bc.quat[0] ? evaluateFCurveAtFrame(bc.quat[0], f) : poseCh?.quat[0] ?? 1;
            const x = bc.quat[1] ? evaluateFCurveAtFrame(bc.quat[1], f) : poseCh?.quat[1] ?? 0;
            const y = bc.quat[2] ? evaluateFCurveAtFrame(bc.quat[2], f) : poseCh?.quat[2] ?? 0;
            const z = bc.quat[3] ? evaluateFCurveAtFrame(bc.quat[3], f) : poseCh?.quat[3] ?? 0;
            qPose = normalizeQuat([x, y, z, w]);
          } else if (bc.eul.some(Boolean)) {
            const rx = bc.eul[0] ? evaluateFCurveAtFrame(bc.eul[0], f) : poseCh?.eul[0] ?? 0;
            const ry = bc.eul[1] ? evaluateFCurveAtFrame(bc.eul[1], f) : poseCh?.eul[1] ?? 0;
            const rz = bc.eul[2] ? evaluateFCurveAtFrame(bc.eul[2], f) : poseCh?.eul[2] ?? 0;
            qPose = eulerToQuat(rx, ry, rz, bRotMode > 0 ? bRotMode : 1);
          } else {
            qPose = [0, 0, 0, 1];
          }

          const poseDeltaB = composeTRS([lx, ly, lz], qPose, [sx, sy, sz]);
          const animLocalB = mat4Multiply(bone.localMatrixBlender, poseDeltaB);
          const trs = tryDecomposeTRS(blenderMatrixToGltf(animLocalB));
          if (trs) {
            tVals[i * 3] = trs.translation[0];
            tVals[i * 3 + 1] = trs.translation[1];
            tVals[i * 3 + 2] = trs.translation[2];
            rVals[i * 4] = trs.rotation[0];
            rVals[i * 4 + 1] = trs.rotation[1];
            rVals[i * 4 + 2] = trs.rotation[2];
            rVals[i * 4 + 3] = trs.rotation[3];
            sVals[i * 3] = trs.scale[0];
            sVals[i * 3 + 1] = trs.scale[1];
            sVals[i * 3 + 2] = trs.scale[2];
          }
        }

        if (hasLoc) {
          channels.push({
            targetType: 'bone',
            targetObjectAddress: bestArm.obj.address,
            targetName: bestArm.obj.name,
            boneName,
            property: 'translation',
            times,
            values: tVals,
            interpolation: 'LINEAR',
          });
        }
        if (hasRot) {
          channels.push({
            targetType: 'bone',
            targetObjectAddress: bestArm.obj.address,
            targetName: bestArm.obj.name,
            boneName,
            property: 'rotation',
            times,
            values: rVals,
            interpolation: 'LINEAR',
          });
        }
        if (hasScl) {
          channels.push({
            targetType: 'bone',
            targetObjectAddress: bestArm.obj.address,
            targetName: bestArm.obj.name,
            boneName,
            property: 'scale',
            times,
            values: sVals,
            interpolation: 'LINEAR',
          });
        }
      }

      if (channels.length > 0) {
        let duration = 0;
        for (const ch of channels) {
          if (ch.times.length > 0 && ch.times[ch.times.length - 1] > duration) {
            duration = ch.times[ch.times.length - 1];
          }
        }
        clips.push({
          name: actReader.idName(true) || `Action_${clips.length}`,
          actionAddress: acBlk.oldAddress,
          slotHandle: null,
          format,
          duration,
          channels,
          isLibraryAction: true,
        });
      }
    }
  }

  return clips;
}
