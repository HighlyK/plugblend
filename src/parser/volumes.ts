/**
 * @module parser/volumes
 * Extracts Blender `VO` (`Volume` / OpenVDB) datablocks and Mantaflow GAS domains
 * with their `Principled Volume` shader parameters and Y-up bounding volumes so
 * `plugblend/three` can render them natively via WebGL2 3D volumetric raymarching.
 */
import type {
  BlendFile,
  BlendMaterialData,
  BlendObjectData,
  BlendVolumeShaderParams,
  ParsedFluidSimulation,
  ParsedVolumeObject,
} from '../core/types.js';
import { blenderMatrixToYUp } from '../utils/math.js';
import { readBlockStruct, readPointerArray, readPointerStruct } from './sdna.js';

export interface BlendVolumeDatablock {
  name: string;
  address: bigint;
  filepath: string;
  isSequence: boolean;
  frameStart: number;
  frameDuration: number;
  materialAddress: bigint | null;
  densityScale: number;
  hasPackedFile: boolean;
}

const DEFAULT_VOLUME_SHADER: BlendVolumeShaderParams = {
  nodeType: 'ShaderNodeVolumePrincipled',
  density: 1.0,
  color: [0.68, 0.65, 0.6],
  anisotropy: 0.25,
  emissionStrength: 0.0,
  emissionColor: [1.0, 0.45, 0.12],
  blackbodyIntensity: 0.0,
  blackbodyTint: [1.0, 0.85, 0.6],
  temperature: 1000.0,
};

/**
 * Extracts all `VO` (`Volume`) datablocks directly from `.blend` DNA1 blocks.
 */
export function extractVolumes(file: BlendFile): Map<bigint, BlendVolumeDatablock> {
  const volumes = new Map<bigint, BlendVolumeDatablock>();
  const voBlocks = file.blocksByCode.get('VO') ?? [];

  for (const blk of voBlocks) {
    const vo = readBlockStruct(file, blk);
    if (!vo) continue;
    const name = vo.idName(true) || `Volume_${blk.oldAddress.toString(16)}`;
    const filepath = vo.string('filepath');
    const isSequence = vo.int('is_sequence', 0) !== 0;
    const frameStart = vo.int('frame_start', 1);
    const frameDuration = Math.max(1, vo.int('frame_duration', 1));
    const totcol = vo.int('totcol', 0);
    const matAddrs = readPointerArray(file, vo.ptr('mat'), totcol, vo.ownerAddress);
    const materialAddress = matAddrs[0] && matAddrs[0] !== 0n ? matAddrs[0] : null;
    const displaySub = vo.sub('display');
    const densityScale = Math.max(0.05, displaySub?.float('density', 1.0) ?? 1.0);
    const hasPackedFile = vo.ptr('packedfile') !== 0n;

    volumes.set(blk.oldAddress, {
      name,
      address: blk.oldAddress,
      filepath,
      isSequence,
      frameStart,
      frameDuration,
      materialAddress,
      densityScale,
      hasPackedFile,
    });
  }

  return volumes;
}

/**
 * Builds engine-agnostic `ParsedVolumeObject` descriptors for both native `VO` OpenVDB
 * Volume objects and Mantaflow `GAS` (Fire/Smoke) fluid domains in a scene.
 */
export function buildSceneVolumes(
  file: BlendFile,
  sceneObjectAddresses: readonly bigint[],
  objectsMap: Map<bigint, BlendObjectData>,
  volumesMap: Map<bigint, BlendVolumeDatablock>,
  materialsMap: Map<bigint, BlendMaterialData>,
  materialIdByAddr: Map<bigint, number>,
  nodeIdByObjAddr: Map<bigint, number>,
  fluidSimulations: readonly ParsedFluidSimulation[],
): ParsedVolumeObject[] {
  const results: ParsedVolumeObject[] = [];
  const emittedObjAddrs = new Set<bigint>();

  // 1. Native Blender `VOLUME` (`VO`) objects (OpenVDB / OpenEmber sequences)
  for (const addr of sceneObjectAddresses) {
    const obj = objectsMap.get(addr);
    if (!obj || obj.type !== 'VOLUME' || obj.hidden) continue;

    const voData = volumesMap.get(obj.dataAddress);
    const matAddr =
      (obj.materialOverrides[0] && obj.materialOverrides[0] !== 0n ? obj.materialOverrides[0] : null) ??
      voData?.materialAddress ??
      null;
    const mat = matAddr ? materialsMap.get(matAddr) : undefined;
    const shader: BlendVolumeShaderParams = mat?.volumeShader
      ? {
          ...mat.volumeShader,
          density: mat.volumeShader.density * (voData?.densityScale ?? 1.0),
        }
      : {
          ...DEFAULT_VOLUME_SHADER,
          density: voData?.densityScale ?? 1.0,
          // Infer fire/smoke style cleanly from filepath or object/material name when shader uses default socket links
          blackbodyIntensity:
            /fire|explos|burn|flame|ember/i.test(`${obj.name} ${voData?.filepath ?? ''} ${mat?.name ?? ''}`)
              ? 1.15
              : 0.0,
        };

    // Blender OpenVDB / OpenEmber domains typically span `[0..2.16]^3` in positive local octant
    // unless centered; read Object.boundbox if present in legacy files, else use standard [0..2.16]^3
    // (or centered [-1..1]^3 when filepath doesn't look like an OpenEmber octant cache).
    let boundsMinYUp: [number, number, number] = [-1.0, -1.0, -1.0];
    let boundsMaxYUp: [number, number, number] = [1.0, 1.0, 1.0];
    const obBlock = file.blockByAddress.get(obj.address);
    const obReader = obBlock ? readBlockStruct(file, obBlock) : null;
    const bbPtr = obReader?.ptr('runtime') ? 0n : (obReader?.ptr('bb') ?? 0n);
    if (bbPtr !== 0n) {
      const bb = readPointerStruct(file, bbPtr, 'BoundBox', obReader?.ownerAddress ?? 0n);
      const vec = bb?.floatArray('vec');
      if (vec && vec.length >= 24) {
        let minX = Infinity, minY = Infinity, minZ = Infinity;
        let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
        for (let i = 0; i < 8; i++) {
          const bx = vec[i * 3];
          const by = vec[i * 3 + 1];
          const bz = vec[i * 3 + 2];
          // Blender Z-up -> Y-up
          const yx = bx, yy = bz, yz = -by;
          if (yx < minX) minX = yx;
          if (yy < minY) minY = yy;
          if (yz < minZ) minZ = yz;
          if (yx > maxX) maxX = yx;
          if (yy > maxY) maxY = maxY > yy ? maxY : yy;
          if (yz > maxZ) maxZ = yz;
        }
        if (Number.isFinite(minX) && maxX - minX > 1e-4) {
          boundsMinYUp = [minX, minY, minZ];
          boundsMaxYUp = [maxX, maxY, maxZ];
        }
      }
    } else if (/openember|fireball|rolling-smoke/i.test(`${obj.name} ${voData?.filepath ?? ''}`)) {
      // OpenEmber v0.33 VDB grids occupy local Blender [0..2.16]^3 -> Y-up [0..2.16, 0..2.16, -2.16..0]
      boundsMinYUp = [0, 0, -2.16];
      boundsMaxYUp = [2.16, 2.16, 0];
    }

    results.push({
      objectName: obj.name,
      nodeId: nodeIdByObjAddr.get(obj.address) ?? -1,
      source: 'OPENVDB',
      filepath: voData?.filepath ?? '',
      isSequence: voData?.isSequence ?? false,
      frameStart: voData?.frameStart ?? 1,
      frameDuration: voData?.frameDuration ?? 1,
      materialId: matAddr ? (materialIdByAddr.get(matAddr) ?? null) : null,
      shader,
      boundsMinYUp,
      boundsMaxYUp,
      matrixWorldYUp: blenderMatrixToYUp(obj.matrixWorldBlender),
    });
    emittedObjAddrs.add(obj.address);
  }

  // 2. Mantaflow GAS (Smoke / Fire) Fluid Domains
  for (const sim of fluidSimulations) {
    if (sim.domainType !== 'GAS') continue;
    const domObj = Array.from(objectsMap.values()).find((o) => o.name === sim.domainObjectName);
    if (!domObj || emittedObjAddrs.has(domObj.address)) continue;

    const matAddr = domObj.materialOverrides[0] ?? null;
    const mat = matAddr ? materialsMap.get(matAddr) : undefined;
    const hasFireFlow = sim.flows.some((f) => f.flowType === 'FIRE' || f.flowType === 'BOTH');
    const shader: BlendVolumeShaderParams = mat?.volumeShader
      ? { ...mat.volumeShader }
      : {
          ...DEFAULT_VOLUME_SHADER,
          density: 1.4,
          blackbodyIntensity: hasFireFlow ? 1.35 : 0.0,
          emissionStrength: hasFireFlow ? 1.2 : 0.0,
        };

    results.push({
      objectName: sim.domainObjectName,
      nodeId: nodeIdByObjAddr.get(domObj.address) ?? -1,
      source: 'MANTAFLOW_GAS',
      filepath: '',
      isSequence: true,
      frameStart: sim.cacheFrameStart,
      frameDuration: Math.max(1, sim.cacheFrameEnd - sim.cacheFrameStart),
      materialId: matAddr ? (materialIdByAddr.get(matAddr) ?? null) : null,
      shader,
      boundsMinYUp: sim.localMinYUp,
      boundsMaxYUp: sim.localMaxYUp,
      matrixWorldYUp: sim.matrixWorldYUp,
    });
    emittedObjAddrs.add(domObj.address);
  }

  return results;
}
