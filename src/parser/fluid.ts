/**
 * @module parser/fluid
 * Engine-agnostic dynamic `DNA1` extractor for Blender Liquid & Fluid simulations:
 * - Modern Mantaflow (`FluidModifierData`: `FluidDomainSettings`, `FluidFlowSettings`, `FluidEffectorSettings`, Blender 2.82–5.3+)
 * - Legacy Elbeem (`FluidsimModifierData`: `FluidsimSettings`, Blender 2.7x)
 * - Animated Flow F-Curves (`use_inflow`, `velocity_coord` — legacy `bAction.curves` & Blender 4.4+ Slotted Actions)
 * - Exact local-space Y-up triangulated mesh snapshots for every Flow & Effector object (even when hidden from render!)
 */
import type {
  BlendFile,
  BlendObjectData,
  FluidBorderCollisions,
  FluidFlowBehavior,
  FluidFlowType,
  FluidKeyframe,
  ParsedFluidEffector,
  ParsedFluidFlow,
  ParsedFluidMeshSnapshot,
  ParsedFluidSimulation,
  RawMeshData,
} from '../core/types.js';
import {
  readBlockStruct,
  readPointerArray,
  readPointerStruct,
  resolveBlock,
  type StructReader,
} from './sdna.js';
import { blenderMatrixToYUp } from '../utils/math.js';

function readCStringAtPointer(file: BlendFile, addr: bigint, ownerAddress?: bigint): string {
  if (addr === 0n) return '';
  const blk = resolveBlock(file, addr, ownerAddress);
  if (!blk || blk.size <= 0) return '';
  const { view, offset } = file.source.sliceView(blk.dataOffset, blk.size);
  const bytes = new Uint8Array(view.buffer, view.byteOffset + offset, blk.size);
  const nul = bytes.indexOf(0);
  return new TextDecoder().decode(nul >= 0 ? bytes.subarray(0, nul) : bytes);
}

// Blender DNA_fluid_types.h constants (empirically verified against Mantaflow 2.82–5.3+)
const MOD_FLUID_TYPE_DOMAIN = 1;
const MOD_FLUID_TYPE_FLOW = 2;
const MOD_FLUID_TYPE_EFFECTOR = 4;

const FLUID_DOMAIN_TYPE_LIQUID = 1;

const FLUID_DOMAIN_METHOD_APIC = 1 << 1; // 2 (FLIP = 1 << 0 = 1)

const FLUID_DOMAIN_BORDER_FRONT = 1 << 1;
const FLUID_DOMAIN_BORDER_BACK = 1 << 2;
const FLUID_DOMAIN_BORDER_RIGHT = 1 << 3;
const FLUID_DOMAIN_BORDER_LEFT = 1 << 4;
const FLUID_DOMAIN_BORDER_TOP = 1 << 5;
const FLUID_DOMAIN_BORDER_BOTTOM = 1 << 6;

const FLUID_DOMAIN_USE_MESH = 1 << 6;
// Blender 2.82–5.3+ viscosity flags: legacy USE_DIFFUSION (1<<10) + Mantaflow USE_VISCOSITY (1<<16 | 1<<17)
const FLUID_DOMAIN_USE_VISCOSITY = (1 << 10) | (1 << 16) | (1 << 17);

const FLUID_DOMAIN_PARTICLE_FLIP = 1 << 0;
const FLUID_DOMAIN_PARTICLE_SPRAY = 1 << 1;
const FLUID_DOMAIN_PARTICLE_BUBBLE = 1 << 2;
const FLUID_DOMAIN_PARTICLE_FOAM = 1 << 3;

const FLUID_FLOW_TYPE_SMOKE = 1;
const FLUID_FLOW_TYPE_FIRE = 2;
const FLUID_FLOW_TYPE_SMOKEFIRE = 3;
const FLUID_FLOW_TYPE_LIQUID = 4;

const FLUID_FLOW_BEHAVIOR_INFLOW = 0;
const FLUID_FLOW_BEHAVIOR_OUTFLOW = 1;
const FLUID_FLOW_BEHAVIOR_GEOMETRY = 2;

const FLUID_FLOW_INITVELOCITY = 1 << 2;
const FLUID_FLOW_USE_INFLOW = 1 << 5;

const FLUID_EFFECTOR_TYPE_GUIDE = 1;
const FLUID_EFFECTOR_USE_ENABLE = 1 << 1;

/** Converts a `RawMeshData` (Blender Z-up) into a compact Y-up triangulated snapshot for fluid voxelization & SDF collision. */
function buildFluidMeshSnapshot(raw: RawMeshData | undefined): ParsedFluidMeshSnapshot {
  if (!raw || raw.totVert === 0 || raw.totPoly === 0) {
    // Fallback unit cube [-1..1]^3
    const verts = new Float32Array([
      -1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1, -1,
      -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, 1,
    ]);
    const idx = new Uint32Array([
      0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7,
      0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6,
      0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5,
    ]);
    return {
      positionsYUp: verts,
      indices: idx,
      localMinYUp: [-1, -1, -1],
      localMaxYUp: [1, 1, 1],
    };
  }

  const positionsYUp = new Float32Array(raw.totVert * 3);
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (let i = 0; i < raw.totVert; i++) {
    const o = i * 3;
    const bx = raw.positionsBlender[o];
    const by = raw.positionsBlender[o + 1];
    const bz = raw.positionsBlender[o + 2];
    // Blender Z-up -> Three.js Y-up: (x, z, -y)
    const x = bx;
    const y = bz;
    const z = -by;
    positionsYUp[o] = x;
    positionsYUp[o + 1] = y;
    positionsYUp[o + 2] = z;
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  }

  // Count triangles via fan triangulation of polygons
  let triCount = 0;
  for (let p = 0; p < raw.totPoly; p++) {
    const c = raw.polyLoopCounts[p];
    if (c >= 3) triCount += c - 2;
  }

  const indices = new Uint32Array(triCount * 3);
  let cursor = 0;
  for (let p = 0; p < raw.totPoly; p++) {
    const start = raw.polyLoopStarts[p];
    const count = raw.polyLoopCounts[p];
    if (count < 3) continue;
    const v0 = raw.loopVerts[start];
    for (let k = 1; k < count - 1; k++) {
      indices[cursor++] = v0;
      indices[cursor++] = raw.loopVerts[start + k];
      indices[cursor++] = raw.loopVerts[start + k + 1];
    }
  }

  return {
    positionsYUp,
    indices,
    localMinYUp: Number.isFinite(minX) ? [minX, minY, minZ] : [-1, -1, -1],
    localMaxYUp: Number.isFinite(maxX) ? [maxX, maxY, maxZ] : [1, 1, 1],
  };
}

/** Collects all object addresses belonging to a Blender `Collection` recursively (for `fluid_group` / `effector_group`). */
function collectCollectionObjectAddrs(file: BlendFile, colAddr: bigint, out: Set<bigint>, visited = new Set<bigint>()): void {
  if (colAddr === 0n || visited.has(colAddr)) return;
  visited.add(colAddr);
  const col = readPointerStruct(file, colAddr, 'Collection');
  if (!col) return;
  for (const go of col.listBase('gobject', 'CollectionObject')) {
    const obPtr = go.ptr('ob');
    if (obPtr !== 0n) out.add(obPtr);
  }
  for (const ch of col.listBase('children', 'CollectionChild')) {
    const childCol = ch.ptr('collection');
    if (childCol !== 0n) collectCollectionObjectAddrs(file, childCol, out, visited);
  }
}

/** Reads F-Curves from an object's `AnimData` (supporting both legacy `bAction.curves` and Blender 4.4+ Slotted Actions). */
function readObjectFCurves(file: BlendFile, obReader: StructReader): StructReader[] {
  const adtPtr = obReader.ptr('adt');
  if (adtPtr === 0n) return [];
  const adt = readPointerStruct(file, adtPtr, 'AnimData', obReader.ownerAddress);
  if (!adt) return [];
  const actPtr = adt.ptr('action');
  if (actPtr === 0n) return [];
  const act = readPointerStruct(file, actPtr, 'bAction');
  if (!act) return [];

  const curves: StructReader[] = [];
  // 1. Legacy bAction.curves
  for (const fc of act.listBase('curves', 'FCurve')) {
    curves.push(fc);
  }

  // 2. Blender 4.4+ Slotted Actions (`layers` -> `ActionLayer` -> `strips` -> `ActionStrip` -> `channelbags` -> `ActionChannelbag` -> `fcurves`)
  if (curves.length === 0 && act.has('layer_array')) {
    const layerCount = act.int('layer_array_num', 0);
    const layerArrPtr = act.ptr('layer_array');
    const slotHandle = adt.int('slot_handle', 0);
    for (const layerPtr of readPointerArray(file, layerArrPtr, layerCount, act.ownerAddress)) {
      const layer = readPointerStruct(file, layerPtr, 'ActionLayer', act.ownerAddress);
      if (!layer) continue;
      for (const stripPtr of readPointerArray(file, layer.ptr('strip_array'), layer.int('strip_array_num', 0), act.ownerAddress)) {
        const strip = readPointerStruct(file, stripPtr, 'ActionStrip', act.ownerAddress);
        if (!strip) continue;
        for (const bagPtr of readPointerArray(file, strip.ptr('channelbag_array'), strip.int('channelbag_array_num', 0), act.ownerAddress)) {
          const bag = readPointerStruct(file, bagPtr, 'ActionChannelbag', act.ownerAddress);
          if (!bag) continue;
          if (slotHandle !== 0 && bag.int('slot_handle', 0) !== slotHandle) continue;
          for (const fcPtr of readPointerArray(file, bag.ptr('fcurve_array'), bag.int('fcurve_array_num', 0), act.ownerAddress)) {
            const fc = readPointerStruct(file, fcPtr, 'FCurve', act.ownerAddress);
            if (fc) curves.push(fc);
          }
        }
      }
    }
  }
  return curves;
}

/** Extracts sorted keyframes from a single Blender `FCurve`. */
function extractFCurveKeyframes(file: BlendFile, fc: StructReader): FluidKeyframe[] {
  const totvert = fc.int('totvert', 0);
  const beztPtr = fc.ptr('bezt');
  if (totvert <= 0 || beztPtr === 0n) return [];
  const bzBlk = resolveBlock(file, beztPtr, fc.ownerAddress);
  if (!bzBlk) return [];

  const keys: FluidKeyframe[] = [];
  const n = Math.min(totvert, bzBlk.count);
  for (let i = 0; i < n; i++) {
    const bz = readBlockStruct(file, bzBlk, 'BezTriple', i);
    if (!bz) continue;
    const vec = bz.floatArray('vec');
    if (vec.length < 5) continue;
    const ipo = bz.int('ipo', 0);
    const interpolation: FluidKeyframe['interpolation'] =
      ipo === 0 ? 'CONSTANT' : ipo === 1 ? 'LINEAR' : 'BEZIER';
    keys.push({ frame: vec[3], value: vec[4], interpolation });
  }
  keys.sort((a, b) => a.frame - b.frame);
  return keys;
}

/** Extracts Flow-specific animated F-Curves (`use_inflow`, `velocity_coord`) on a Flow object. */
function extractFlowAnimationTracks(
  file: BlendFile,
  obReader: StructReader,
): {
  useInflowTrack?: FluidKeyframe[];
  velocityTrackBlenderX?: FluidKeyframe[];
  velocityTrackBlenderY?: FluidKeyframe[];
  velocityTrackBlenderZ?: FluidKeyframe[];
} {
  const fcurves = readObjectFCurves(file, obReader);
  const result: {
    useInflowTrack?: FluidKeyframe[];
    velocityTrackBlenderX?: FluidKeyframe[];
    velocityTrackBlenderY?: FluidKeyframe[];
    velocityTrackBlenderZ?: FluidKeyframe[];
  } = {};

  for (const fc of fcurves) {
    const rnaPath = readCStringAtPointer(file, fc.ptr('rna_path'), fc.ownerAddress);
    if (!rnaPath) continue;
    if (rnaPath.includes('use_inflow') || rnaPath.includes('use_flow')) {
      const keys = extractFCurveKeyframes(file, fc);
      if (keys.length > 0) result.useInflowTrack = keys;
    } else if (rnaPath.includes('velocity_coord')) {
      const idx = fc.int('array_index', 0);
      const keys = extractFCurveKeyframes(file, fc);
      if (keys.length > 0) {
        if (idx === 0) result.velocityTrackBlenderX = keys;
        else if (idx === 1) result.velocityTrackBlenderY = keys;
        else if (idx === 2) result.velocityTrackBlenderZ = keys;
      }
    }
  }
  return result;
}

interface ExtractedDomainEntry {
  obj: BlendObjectData;
  modifierName: string;
  sim: ParsedFluidSimulation;
  fluidGroupAddrs: Set<bigint> | null;
  effectorGroupAddrs: Set<bigint> | null;
}

/**
 * Extracts all Blender Mantaflow (`FluidModifierData`) & legacy Elbeem (`FluidsimModifierData`)
 * liquid/fluid simulation domains, flows, and effectors for a scene.
 * Scans ALL objects in `sceneObjectAddresses` (including hidden flow/effector objects).
 */
export function extractSceneFluidSimulations(
  file: BlendFile,
  sceneObjectAddresses: bigint[],
  objectsMap: Map<bigint, BlendObjectData>,
  rawMeshesMap: Map<bigint, RawMeshData>,
  sceneGravityBlender: [number, number, number] = [0, 0, -9.81],
): {
  simulations: ParsedFluidSimulation[];
  /** Addresses of all Flow & Effector objects whose meshes should be hidden when `restrictflag` hides render. */
  domainObjectAddresses: Set<bigint>;
} {
  const domains: ExtractedDomainEntry[] = [];
  const allFlows: Array<{ addr: bigint; flow: ParsedFluidFlow }> = [];
  const allEffectors: Array<{ addr: bigint; effector: ParsedFluidEffector }> = [];
  const domainObjectAddresses = new Set<bigint>();

  for (const objAddr of sceneObjectAddresses) {
    const obj = objectsMap.get(objAddr);
    if (!obj) continue;
    const obBlk = file.blockByAddress.get(objAddr);
    if (!obBlk) continue;
    const obReader = readBlockStruct(file, obBlk);
    if (!obReader) continue;

    const modReaders = obReader.listBase('modifiers');
    for (const mr of modReaders) {
      const structName = mr.struct.name;
      const md = mr.sub('modifier') ?? mr;
      const modName = md.string('name') || structName;
      const mode = md.int('mode', 3);
      if ((mode & 1) === 0 && (mode & 2) === 0) continue;

      // 1. Modern Mantaflow (`FluidModifierData`, Blender 2.82–5.3+)
      if (structName === 'FluidModifierData') {
        const fluidType = mr.int('type', 0);

        if (fluidType === MOD_FLUID_TYPE_DOMAIN) {
          const domPtr = mr.ptr('domain');
          const dom = domPtr !== 0n ? readPointerStruct(file, domPtr, 'FluidDomainSettings', mr.ownerAddress) : null;
          if (!dom) continue;

          const domTypeCode = dom.int('type', 0);
          const domainType = domTypeCode === FLUID_DOMAIN_TYPE_LIQUID ? 'LIQUID' : 'GAS';
          const simMethodCode = dom.int('simulation_method', 1);
          const simulationMethod = (simMethodCode & FLUID_DOMAIN_METHOD_APIC) !== 0 ? 'APIC' : 'FLIP';
          const flipRatio = Math.max(0, Math.min(1, dom.float('flip_ratio', 0.97)));

          const gArr = dom.floatArray('gravity');
          let gx = gArr[0] ?? 0;
          let gy = gArr[1] ?? 0;
          let gz = gArr[2] ?? 0;
          if (Math.hypot(gx, gy, gz) < 1e-4) {
            gx = sceneGravityBlender[0];
            gy = sceneGravityBlender[1];
            gz = sceneGravityBlender[2];
          }
          // Blender Z-up -> Y-up: (x, z, -y)
          const gravityYUp: [number, number, number] = [gx, gz, -gy];

          const borderBits = dom.int('border_collisions', 126);
          const borderCollisions: FluidBorderCollisions = {
            front: (borderBits & FLUID_DOMAIN_BORDER_FRONT) !== 0,
            back: (borderBits & FLUID_DOMAIN_BORDER_BACK) !== 0,
            right: (borderBits & FLUID_DOMAIN_BORDER_RIGHT) !== 0,
            left: (borderBits & FLUID_DOMAIN_BORDER_LEFT) !== 0,
            top: (borderBits & FLUID_DOMAIN_BORDER_TOP) !== 0,
            bottom: (borderBits & FLUID_DOMAIN_BORDER_BOTTOM) !== 0,
          };

          const flags = dom.int('flags', 0);
          const pTypes = dom.int('particle_type', 0);
          const useViscosity = (flags & FLUID_DOMAIN_USE_VISCOSITY) !== 0;
          const viscBase = dom.float('viscosity_base', 1);
          const viscExp = dom.int('viscosity_exponent', 6);
          const viscVal = dom.float('viscosity_value', 0);
          const viscosity = useViscosity
            ? Math.max(viscVal > 0 ? viscVal : 0, viscBase * Math.pow(10, -Math.max(0, viscExp)))
            : 0;

          const rawMesh = obj.dataAddress !== 0n ? rawMeshesMap.get(obj.dataAddress) : undefined;
          const domSnap = buildFluidMeshSnapshot(rawMesh);

          const fluidGroupPtr = dom.ptr('fluid_group');
          let fluidGroupAddrs: Set<bigint> | null = null;
          if (fluidGroupPtr !== 0n) {
            fluidGroupAddrs = new Set<bigint>();
            collectCollectionObjectAddrs(file, fluidGroupPtr, fluidGroupAddrs);
          }

          const effGroupPtr = dom.ptr('effector_group');
          let effectorGroupAddrs: Set<bigint> | null = null;
          if (effGroupPtr !== 0n) {
            effectorGroupAddrs = new Set<bigint>();
            collectCollectionObjectAddrs(file, effGroupPtr, effectorGroupAddrs);
          }

          domainObjectAddresses.add(objAddr);
          domains.push({
            obj,
            modifierName: modName,
            fluidGroupAddrs,
            effectorGroupAddrs,
            sim: {
              domainObjectName: obj.name,
              modifierName: modName,
              domainType,
              simulationMethod,
              flipRatio,
              gravityYUp,
              borderCollisions,
              resolutionMax: Math.max(8, dom.int('maxres', 64)),
              timeScale: Math.max(0.05, dom.float('time_scale', 1.0)),
              cflCondition: Math.max(0.5, dom.float('cfl_condition', 4.0)),
              timestepsMin: Math.max(1, dom.int('timesteps_minimum', 1)),
              timestepsMax: Math.max(1, dom.int('timesteps_maximum', 4)),
              viscosity,
              surfaceTension: Math.max(0, dom.float('surface_tension', 0)),
              useMesh: (flags & FLUID_DOMAIN_USE_MESH) !== 0 || domainType === 'LIQUID',
              useFlipParticles: (pTypes & FLUID_DOMAIN_PARTICLE_FLIP) !== 0,
              useSprayParticles: (pTypes & FLUID_DOMAIN_PARTICLE_SPRAY) !== 0,
              useFoamParticles: (pTypes & FLUID_DOMAIN_PARTICLE_FOAM) !== 0,
              useBubbleParticles: (pTypes & FLUID_DOMAIN_PARTICLE_BUBBLE) !== 0,
              particleRadius: Math.max(0.5, dom.float('particle_radius', 1.0)),
              meshParticleRadius: Math.max(0.5, dom.float('mesh_particle_radius', 2.0)),
              cacheFrameStart: dom.int('cache_frame_start', 1),
              cacheFrameEnd: Math.max(2, dom.int('cache_frame_end', 250)),
              matrixWorldYUp: blenderMatrixToYUp(obj.matrixWorldBlender),
              localMinYUp: domSnap.localMinYUp,
              localMaxYUp: domSnap.localMaxYUp,
              flows: [],
              effectors: [],
            },
          });
        } else if (fluidType === MOD_FLUID_TYPE_FLOW) {
          const flwPtr = mr.ptr('flow');
          const flw = flwPtr !== 0n ? readPointerStruct(file, flwPtr, 'FluidFlowSettings', mr.ownerAddress) : null;
          if (!flw) continue;

          const fTypeCode = flw.int('type', FLUID_FLOW_TYPE_LIQUID);
          const flowType: FluidFlowType =
            fTypeCode === FLUID_FLOW_TYPE_LIQUID
              ? 'LIQUID'
              : fTypeCode === FLUID_FLOW_TYPE_FIRE
                ? 'FIRE'
                : fTypeCode === FLUID_FLOW_TYPE_SMOKEFIRE
                  ? 'BOTH'
                  : fTypeCode === FLUID_FLOW_TYPE_SMOKE
                    ? 'SMOKE'
                    : 'SMOKE';

          const behCode = flw.int('behavior', FLUID_FLOW_BEHAVIOR_GEOMETRY);
          const behavior: FluidFlowBehavior =
            behCode === FLUID_FLOW_BEHAVIOR_INFLOW
              ? 'INFLOW'
              : behCode === FLUID_FLOW_BEHAVIOR_OUTFLOW
                ? 'OUTFLOW'
                : 'GEOMETRY';

          const flags = flw.int('flags', FLUID_FLOW_USE_INFLOW);
          const useInflow = (flags & FLUID_FLOW_USE_INFLOW) !== 0;
          const useInitialVelocity = (flags & FLUID_FLOW_INITVELOCITY) !== 0;

          const vc = flw.floatArray('vel_coord');
          const vxB = vc[0] ?? 0;
          const vyB = vc[1] ?? 0;
          const vzB = vc[2] ?? 0;
          // Blender Z-up -> Y-up: (vx, vz, -vy)
          const velocityCoordYUp: [number, number, number] = [vxB, vzB, -vyB];

          const rawMesh = obj.dataAddress !== 0n ? rawMeshesMap.get(obj.dataAddress) : undefined;
          const mesh = buildFluidMeshSnapshot(rawMesh);
          const tracks = extractFlowAnimationTracks(file, obReader);

          allFlows.push({
            addr: objAddr,
            flow: {
              objectName: obj.name,
              flowType,
              behavior,
              useInflow,
              useInitialVelocity,
              velocityCoordYUp,
              velocityNormal: flw.float('vel_normal', 0),
              velocityRandom: flw.float('vel_random', 0),
              velocityMultiplier: flw.float('vel_multi', 1),
              surfaceDistance: flw.float('surface_distance', 0),
              matrixWorldYUp: blenderMatrixToYUp(obj.matrixWorldBlender),
              mesh,
              ...tracks,
            },
          });
        } else if (fluidType === MOD_FLUID_TYPE_EFFECTOR) {
          const effPtr = mr.ptr('effector');
          const eff = effPtr !== 0n ? readPointerStruct(file, effPtr, 'FluidEffectorSettings', mr.ownerAddress) : null;
          if (!eff) continue;

          const effTypeCode = eff.int('type', 0);
          const flags = eff.int('flags', FLUID_EFFECTOR_USE_ENABLE);
          const enabled = flags === 0 ? true : (flags & FLUID_EFFECTOR_USE_ENABLE) !== 0;
          const rawMesh = obj.dataAddress !== 0n ? rawMeshesMap.get(obj.dataAddress) : undefined;

          allEffectors.push({
            addr: objAddr,
            effector: {
              objectName: obj.name,
              effectorType: effTypeCode === FLUID_EFFECTOR_TYPE_GUIDE ? 'GUIDE' : 'COLLISION',
              enabled,
              surfaceDistance: Math.max(0, eff.float('surface_distance', 0)),
              velocityMultiplier: eff.float('vel_multi', 1),
              matrixWorldYUp: blenderMatrixToYUp(obj.matrixWorldBlender),
              mesh: buildFluidMeshSnapshot(rawMesh),
            },
          });
        }
      } else if (structName === 'FluidsimModifierData') {
        // 2. Legacy Elbeem Fluid (`FluidsimModifierData`, Blender 2.7x)
        const fssPtr = mr.ptr('fss');
        const fss = fssPtr !== 0n ? readPointerStruct(file, fssPtr, 'FluidsimSettings', mr.ownerAddress) : null;
        if (!fss) continue;
        const fsType = fss.int('type', 0);
        const rawMesh = obj.dataAddress !== 0n ? rawMeshesMap.get(obj.dataAddress) : undefined;

        if (fsType === 1) {
          // OB_FLUIDSIM_DOMAIN = 1
          const domSnap = buildFluidMeshSnapshot(rawMesh);
          const gx = fss.float('gravx', sceneGravityBlender[0]);
          const gy = fss.float('gravy', sceneGravityBlender[1]);
          const gz = fss.float('gravz', sceneGravityBlender[2]);
          domainObjectAddresses.add(objAddr);
          domains.push({
            obj,
            modifierName: modName,
            fluidGroupAddrs: null,
            effectorGroupAddrs: null,
            sim: {
              domainObjectName: obj.name,
              modifierName: modName,
              domainType: 'LIQUID',
              simulationMethod: 'APIC',
              flipRatio: 0.95,
              gravityYUp: [gx, gz, -gy],
              borderCollisions: { front: true, back: true, right: true, left: true, top: true, bottom: true },
              resolutionMax: Math.max(16, fss.int('resolutionxyz', 65)),
              timeScale: 1.0,
              cflCondition: 4.0,
              timestepsMin: 1,
              timestepsMax: 4,
              viscosity: fss.float('viscosityValue', 0) * Math.pow(10, -Math.max(0, fss.int('viscosityExponent', 6))),
              surfaceTension: 0,
              useMesh: true,
              useFlipParticles: false,
              useSprayParticles: false,
              useFoamParticles: false,
              useBubbleParticles: false,
              particleRadius: 1.0,
              meshParticleRadius: 2.0,
              cacheFrameStart: 1,
              cacheFrameEnd: 250,
              matrixWorldYUp: blenderMatrixToYUp(obj.matrixWorldBlender),
              localMinYUp: domSnap.localMinYUp,
              localMaxYUp: domSnap.localMaxYUp,
              flows: [],
              effectors: [],
            },
          });
        } else if (fsType === 2 || fsType === 8 || fsType === 16) {
          // 2=FLUID (GEOMETRY), 8=INFLOW, 16=OUTFLOW
          const vx = fss.float('iniVelx', 0);
          const vy = fss.float('iniVely', 0);
          const vz = fss.float('iniVelz', 0);
          allFlows.push({
            addr: objAddr,
            flow: {
              objectName: obj.name,
              flowType: 'LIQUID',
              behavior: fsType === 8 ? 'INFLOW' : fsType === 16 ? 'OUTFLOW' : 'GEOMETRY',
              useInflow: true,
              useInitialVelocity: Math.hypot(vx, vy, vz) > 1e-4,
              velocityCoordYUp: [vx, vz, -vy],
              velocityNormal: 0,
              velocityRandom: 0,
              velocityMultiplier: 1,
              surfaceDistance: 0,
              matrixWorldYUp: blenderMatrixToYUp(obj.matrixWorldBlender),
              mesh: buildFluidMeshSnapshot(rawMesh),
            },
          });
        } else if (fsType === 4) {
          // 4=OBSTACLE (COLLISION)
          allEffectors.push({
            addr: objAddr,
            effector: {
              objectName: obj.name,
              effectorType: 'COLLISION',
              enabled: true,
              surfaceDistance: 0,
              velocityMultiplier: 1,
              matrixWorldYUp: blenderMatrixToYUp(obj.matrixWorldBlender),
              mesh: buildFluidMeshSnapshot(rawMesh),
            },
          });
        }
      }
    }
  }

  // Pair compatible Flows & Effectors to each Domain (respecting optional fluid_group / effector_group collections!)
  const simulations: ParsedFluidSimulation[] = [];
  for (const dom of domains) {
    for (const fl of allFlows) {
      if (dom.fluidGroupAddrs && !dom.fluidGroupAddrs.has(fl.addr)) continue;
      if (dom.sim.domainType === 'LIQUID' && fl.flow.flowType !== 'LIQUID') continue;
      if (dom.sim.domainType === 'GAS' && fl.flow.flowType === 'LIQUID') continue;
      dom.sim.flows.push(fl.flow);
    }
    for (const ef of allEffectors) {
      if (!ef.effector.enabled) continue;
      if (dom.effectorGroupAddrs && !dom.effectorGroupAddrs.has(ef.addr)) continue;
      dom.sim.effectors.push(ef.effector);
    }
    simulations.push(dom.sim);
  }

  return { simulations, domainObjectAddresses };
}
