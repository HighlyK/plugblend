import { readBlockStruct, readPointerStruct, type StructReader } from './sdna.js';
import type {
  BlendCameraData,
  BlendCompositorColorBalance,
  BlendCompositorDefocus,
  BlendCompositorGlare,
  BlendCompositorIR,
  BlendCompositorLensDistortion,
  BlendFile,
} from '../core/types.js';

const GLARE_TYPES: Record<number, BlendCompositorGlare['type']> = {
  0: 'GHOSTS',
  1: 'STREAKS',
  2: 'FOG_GLOW',
  3: 'SIMPLE_STAR',
};

/**
 * Extracts all `CA` (`Camera`) blocks with full optical parameters and `CameraDOFSettings`
 * (`flag`, `focus_distance`, `focus_object`, `aperture_fstop`, blades/ratio/rotation).
 */
export function extractCameras(file: BlendFile): Map<bigint, BlendCameraData> {
  const cameras = new Map<bigint, BlendCameraData>();
  const blocks = file.blocksByCode.get('CA') ?? [];

  for (const block of blocks) {
    const ca = readBlockStruct(file, block);
    if (!ca) continue;

    const name = ca.idName(true) || `Camera_${block.oldAddress.toString(16)}`;
    const typeCode = ca.int('type', 0);
    const clipStart = Math.max(0.001, ca.float('clip_start', ca.float('clipsta', 0.1)));
    const clipEnd = Math.max(clipStart + 1, ca.float('clip_end', ca.float('clipend', 1000)));
    const lens = Math.max(1, ca.float('lens', 50));
    const sensorWidth = Math.max(1, ca.float('sensor_x', 36));
    const sensorHeight = Math.max(1, ca.float('sensor_y', 24));
    const sensorFit = ca.int('sensor_fit', 0);
    const orthoScale = Math.max(0.01, ca.float('ortho_scale', 6));
    const shiftX = ca.float('shiftx', 0);
    const shiftY = ca.float('shifty', 0);

    // Depth of Field (`CameraDOFSettings dof` in Blender 2.8+, fallback to legacy `YF_dofdist` / `dof_ob`)
    const dofSub = ca.sub('dof');
    const dofFlag = dofSub ? dofSub.int('flag', 0) : 0;
    const focusObjAddr = dofSub?.ptr('focus_object') || ca.ptr('dof_ob') || 0n;
    const focusObjName =
      focusObjAddr !== 0n ? readPointerStruct(file, focusObjAddr)?.idName(true) ?? null : null;
    const focusDistance = Math.max(
      0.01,
      dofSub ? dofSub.float('focus_distance', 10) : ca.float('YF_dofdist', 10),
    );
    const apertureFstop = Math.max(
      0.1,
      dofSub ? dofSub.float('aperture_fstop', 2.8) : ca.sub('gpu_dof')?.float('fstop', 2.8) ?? 2.8,
    );

    cameras.set(block.oldAddress, {
      name,
      address: block.oldAddress,
      type: typeCode === 1 ? 'orthographic' : 'perspective',
      lens,
      sensorWidth,
      sensorHeight,
      sensorFit,
      orthoScale,
      shiftX,
      shiftY,
      clipStart,
      clipEnd,
      dof: {
        enabled: (dofFlag & 1) !== 0, // CAM_DOF_ENABLED = 1
        focusDistance,
        focusObjectAddress: focusObjAddr,
        focusObjectName: focusObjName,
        apertureFstop,
        apertureBlades: dofSub ? dofSub.int('aperture_blades', 0) : 0,
        apertureRatio: dofSub ? Math.max(0.1, dofSub.float('aperture_ratio', 1)) : 1,
        apertureRotation: dofSub ? dofSub.float('aperture_rotation', 0) : 0,
      },
    });
  }

  return cameras;
}

/**
 * Extracts `Scene.use_nodes` + `Scene.nodetree` Compositor post-processing graph into
 * typed `BlendCompositorIR` (`CompositorNodeGlare`, `CompositorNodeColorBalance`,
 * `CompositorNodeLensdist`, `CompositorNodeDefocus`).
 */
export function extractCompositor(
  file: BlendFile,
  sceneReader: StructReader,
): BlendCompositorIR | null {
  const useNodes = sceneReader.int('use_nodes', 0) !== 0;
  const ntAddr = sceneReader.ptr('nodetree');
  if (ntAddr === 0n) return null;

  const nt = readPointerStruct(file, ntAddr, 'bNodeTree');
  if (!nt) return null;

  const nodeReaders = nt.listBase('nodes', 'bNode');
  if (nodeReaders.length === 0) return null;

  const nodeTypes: string[] = [];
  let bloom: BlendCompositorGlare | null = null;
  let colorBalance: BlendCompositorColorBalance | null = null;
  let lensDistortion: BlendCompositorLensDistortion | null = null;
  let defocus: BlendCompositorDefocus | null = null;

  for (const nr of nodeReaders) {
    const idname = nr.string('idname');
    const flag = nr.int('flag', 0);
    const muted = (flag & 0x200) !== 0; // NODE_MUTED = 1 << 9 (DNA_node_types.h)
    nodeTypes.push(idname);
    if (muted) continue;

    const storAddr = nr.ptr('storage');

    if (idname === 'CompositorNodeGlare') {
      const ng = storAddr !== 0n ? readPointerStruct(file, storAddr, 'NodeGlare') : null;
      let threshold = ng ? ng.float('threshold', 1.0) : 1.0;
      let mix = ng ? ng.float('mix', 0.0) : 0.0;
      let size = ng ? ng.int('size', 7) : 7;
      let fade = ng ? ng.float('fade', 0.9) : 0.9;
      let streaks = ng ? ng.int('streaks', 4) : 4;
      let type = ng ? (GLARE_TYPES[ng.int('type', 2)] ?? 'FOG_GLOW') : 'FOG_GLOW';
      // Blender 4.4–5.x moved Glare parameters onto input sockets (Threshold, Strength, Size, etc.)
      for (const s of nr.listBase('inputs', 'bNodeSocket')) {
        const sn = s.string('name');
        const dv = s.ptr('default_value');
        if (dv === 0n) continue;
        const stype = s.int('type', -1);
        if (stype === 0) {
          const v = readPointerStruct(file, dv, 'bNodeSocketValueFloat')?.float('value', NaN);
          if (v !== undefined && Number.isFinite(v)) {
            if (sn === 'Threshold') threshold = Math.max(0.05, v);
            else if (sn === 'Strength') mix = Math.min(0.6, Math.max(-0.8, v - 1.0));
            else if (sn === 'Size') size = Math.max(1, Math.round(v * 9));
            else if (sn === 'Fade') fade = v;
          }
        } else if (stype === 6) {
          const iv = readPointerStruct(file, dv, 'bNodeSocketValueInt')?.int('value', NaN);
          if (iv !== undefined && Number.isFinite(iv)) {
            if (sn === 'Streaks') streaks = iv;
            else if (sn === 'Size') size = iv;
          }
        }
      }
      bloom = {
        type,
        quality: ng ? ng.int('quality', 1) : 1,
        threshold: Math.max(0.05, threshold),
        mix,
        size,
        fade,
        streaks,
      };
    } else if (idname === 'CompositorNodeColorBalance' && storAddr !== 0n) {
      const cb = readPointerStruct(file, storAddr, 'NodeColorBalance');
      if (cb) {
        const lift = cb.floatArray('lift');
        const gamma = cb.floatArray('gamma');
        const gain = cb.floatArray('gain');
        const slope = cb.floatArray('slope');
        const offset = cb.floatArray('offset');
        const power = cb.floatArray('power');
        colorBalance = {
          lift: [lift[0] ?? 1, lift[1] ?? 1, lift[2] ?? 1],
          gamma: [gamma[0] ?? 1, gamma[1] ?? 1, gamma[2] ?? 1],
          gain: [gain[0] ?? 1, gain[1] ?? 1, gain[2] ?? 1],
          slope: [slope[0] ?? 1, slope[1] ?? 1, slope[2] ?? 1],
          offset: [offset[0] ?? 0, offset[1] ?? 0, offset[2] ?? 0],
          power: [power[0] ?? 1, power[1] ?? 1, power[2] ?? 1],
        };
      }
    } else if (idname === 'CompositorNodeLensdist') {
      const ld = storAddr !== 0n ? readPointerStruct(file, storAddr, 'NodeLensDist') : null;
      let distortion = 0;
      let dispersion = 0;
      for (const s of nr.listBase('inputs', 'bNodeSocket')) {
        const sn = s.string('name');
        const dv = s.ptr('default_value');
        if (dv !== 0n && s.int('type', -1) === 0) {
          const v = readPointerStruct(file, dv, 'bNodeSocketValueFloat')?.float('value', 0) ?? 0;
          if (sn === 'Distort' || sn === 'Distortion') distortion = v;
          if (sn === 'Dispersion') dispersion = v;
        }
      }
      lensDistortion = {
        distortion,
        dispersion,
        jitter: (ld?.int('jit', 0) ?? 0) !== 0,
        projector: (ld?.int('proj', 0) ?? 0) !== 0,
        fit: (ld?.int('fit', 0) ?? 0) !== 0,
      };
    } else if (idname === 'CompositorNodeDefocus' && storAddr !== 0n) {
      const df = readPointerStruct(file, storAddr, 'NodeDefocus');
      if (df) {
        defocus = {
          fstop: Math.max(0.1, df.float('fstop', 128)),
          maxBlur: Math.max(0, df.float('maxblur', 16)),
          threshold: Math.max(0, df.float('bthresh', 1)),
          useZBuffer: df.int('no_zbuf', 0) === 0,
        };
      }
    }
  }

  return {
    enabled: useNodes,
    nodeTypes: Array.from(new Set(nodeTypes)),
    bloom,
    colorBalance,
    lensDistortion,
    defocus,
  };
}
