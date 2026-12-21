/**
 * @module controls/GeoNodesController
 * Live Three.js runtime controller for executable Blender Geometry Nodes programs
 * (`ParsedGeoNodesProgram`):
 * - Evaluates `GeometryNodeInputSceneTime` + Repeat Zone animations (e.g. blooming flowers)
 *   synchronized with timeline play/pause/scrub!
 * - Steps `GeometryNodeSimulationInput` / `SimulationOutput` physics zones at fixed
 *   timesteps driven by live Three.js object transforms (e.g. `ObjectInfo(Empty)` jiggling)!
 * - Reuses compiled `MaterialBuilder` procedural shaders with zero shader recompilation
 *   and strictly disposes replaced `BufferGeometry` instances every frame.
 */
import * as THREE from 'three';
import type {
  BlendTimelineInfo,
  ParsedGeoNodesProgram,
  ParsedImage,
  ParsedMaterial,
} from '../core/types.js';
import { buildMeshFromRaw } from '../parser/geometry.js';
import { GeoNodesVM, type ExternalObjectTransform } from '../parser/geonodes-vm.js';
import type { MaterialBuilder } from '../three/MaterialBuilder.js';
import { blenderMatrixToYUp } from '../utils/math.js';

/** Converts a Three.js column-major Y-up 4x4 matrix back to Blender Z-up space (`C^-1 * M_Y * C`). */
export function yUpMatrixToBlender(m: number[] | Float32Array | ArrayLike<number>): number[] {
  // C maps (x, y, z)_B -> (x, z, -y)_Y; C^-1 maps (x, y, z)_Y -> (x, -z, y)_B
  // Basis mapping: row/col indices [0, 1, 2] in Blender map to [0, -2, +1] in Y-up!
  const bIdx = [0, 2, 1];
  const bSgn = [1, -1, 1];
  const out = new Array<number>(16).fill(0);
  for (let col = 0; col < 3; col++) {
    const yc = bIdx[col];
    const sc = bSgn[col];
    for (let row = 0; row < 3; row++) {
      const yr = bIdx[row];
      const sr = bSgn[row];
      out[col * 4 + row] = m[yc * 4 + yr] * sc * sr;
    }
  }
  out[12] = m[12];
  out[13] = -m[14];
  out[14] = m[13];
  out[15] = 1;
  return out;
}

interface ProgramInstance {
  program: ParsedGeoNodesProgram;
  vm: GeoNodesVM;
  targetGroup: THREE.Group;
  materialAddrByName: Map<string, bigint>;
  materialByAddr: Map<bigint, THREE.Material>;
  activeGeometries: THREE.BufferGeometry[];
  activeMeshes: THREE.Mesh[];
  lastEvalFrame: number;
  simAccumulator: number;
  simStepCount: number;
}

export interface GeoNodesControllerOptions {
  root: THREE.Group;
  objectsByName: Map<string, THREE.Object3D>;
  programs: ParsedGeoNodesProgram[];
  timeline: BlendTimelineInfo;
  materialBuilder: MaterialBuilder;
  materialsById: Map<number, ParsedMaterial>;
  imagesById: Map<number, ParsedImage>;
  castShadows: boolean;
  onMeshesUpdated?: (meshes: THREE.Mesh[]) => void;
}

export class GeoNodesController {
  public enabled = true;
  public animationsEnabled = true;
  public physicsEnabled = true;
  public playing = true;

  private readonly instances: ProgramInstance[] = [];
  private readonly objectsByName: Map<string, THREE.Object3D>;
  private readonly timeline: BlendTimelineInfo;
  private readonly onMeshesUpdated?: (meshes: THREE.Mesh[]) => void;
  private castShadows: boolean;
  private timelineSec = 0;
  private impulsePhase = 0;
  private impulseReturnTimer = 0;
  private readonly refObjHomePos = new Map<string, THREE.Vector3>();
  private disposed = false;

  private constructor(options: GeoNodesControllerOptions) {
    this.objectsByName = options.objectsByName;
    this.timeline = options.timeline;
    this.castShadows = options.castShadows;
    this.onMeshesUpdated = options.onMeshesUpdated;

    // Start SceneTime playback at Blender's saved currentFrame (or startFrame)
    const fps = Math.max(1, options.timeline.effectiveFps || 24);
    const startF = options.timeline.startFrame ?? 1;
    const curF = options.timeline.currentFrame ?? startF;
    this.timelineSec = Math.max(0, (curF - startF) / fps);
  }

  static async create(options: GeoNodesControllerOptions): Promise<GeoNodesController> {
    const ctrl = new GeoNodesController(options);
    await ctrl.initPrograms(options);
    return ctrl;
  }

  private async initPrograms(options: GeoNodesControllerOptions): Promise<void> {
    const { programs, objectsByName, materialBuilder, materialsById, imagesById } = options;

    for (const prog of programs) {
      const targetObj = objectsByName.get(prog.objectName);
      if (!targetObj || !(targetObj instanceof THREE.Group)) continue;

      // Pre-build & cache every material referenced by this scene so runtime ticks never await async textures!
      const materialAddrByName = new Map<string, bigint>();
      const materialByAddr = new Map<bigint, THREE.Material>();
      let fakeAddr = 1n;
      for (const [matName, matId] of Object.entries(prog.materialIdByName)) {
        const mat = await materialBuilder.getOrBuildMaterial(matId, materialsById, imagesById);
        const addr = fakeAddr++;
        materialAddrByName.set(matName, addr);
        materialByAddr.set(addr, mat);
      }

      // Record home Y-up positions of any referenced controller objects (e.g. `Empty` in Jiggly Pudding)
      for (const refName of prog.referencedObjectNames) {
        const refObj = objectsByName.get(refName);
        if (refObj && !this.refObjHomePos.has(refName)) {
          this.refObjHomePos.set(refName, refObj.position.clone());
        }
      }

      const inst: ProgramInstance = {
        program: prog,
        vm: new GeoNodesVM(prog),
        targetGroup: targetObj,
        materialAddrByName,
        materialByAddr,
        activeGeometries: [],
        activeMeshes: [],
        lastEvalFrame: -999999,
        simAccumulator: 0,
        simStepCount: 0,
      };
      this.instances.push(inst);

      // Evaluate initial pose right away so `parts` (e.g. local-space Plate + Pudding) are mounted cleanly!
      if (prog.hasSimulationZone) {
        // Warm-step simulations driven by an external controller (e.g. `Empty` in Jiggly Pudding)
        // so the dynamic object starts near its live equilibrium with gentle settling motion,
        // letting auto-framing center cleanly on the active subject rather than empty space.
        const warmupSteps = prog.referencedObjectNames.length > 0 ? 18 : 0;
        const fps = Math.max(1, this.timeline.effectiveFps || 24);
        const externalObjects = this.collectExternalObjects(prog);
        inst.vm.evaluate({
          frame: 0,
          seconds: 0,
          dt: 1 / fps,
          stepSimulation: false,
          externalObjects,
          materialAddrByName: inst.materialAddrByName,
        });
        for (let s = 1; s < warmupSteps; s++) {
          inst.vm.evaluate({
            frame: s,
            seconds: s / fps,
            dt: 1 / fps,
            stepSimulation: true,
            externalObjects,
            materialAddrByName: inst.materialAddrByName,
          });
        }
        inst.simStepCount = warmupSteps;
        this.evaluateInstance(inst, warmupSteps, warmupSteps > 0);
      } else {
        const initFrame = this.timeline.currentFrame ?? this.timeline.startFrame ?? 1;
        this.evaluateInstance(inst, initFrame, false);
      }
    }
  }

  get programCount(): number {
    return this.instances.length;
  }

  get hasSceneTimeAnimation(): boolean {
    return this.instances.some((i) => i.program.hasSceneTime);
  }

  get hasSimulationZone(): boolean {
    return this.instances.some((i) => i.program.hasSimulationZone);
  }

  get referencedObjectNames(): string[] {
    const names = new Set<string>();
    for (const inst of this.instances) {
      for (const nm of inst.program.referencedObjectNames) names.add(nm);
    }
    return Array.from(names);
  }

  get duration(): number {
    if (!this.hasSceneTimeAnimation) return 0;
    const fps = Math.max(1, this.timeline.effectiveFps || 24);
    const span = Math.max(1, (this.timeline.endFrame ?? 125) - (this.timeline.startFrame ?? 1));
    return span / fps;
  }

  get currentTime(): number {
    return this.timelineSec;
  }

  get currentFrame(): number {
    const fps = Math.max(1, this.timeline.effectiveFps || 24);
    const startF = this.timeline.startFrame ?? 1;
    return startF + this.timelineSec * fps;
  }

  setShadowsEnabled(enabled: boolean): void {
    this.castShadows = enabled;
    for (const inst of this.instances) {
      for (const m of inst.activeMeshes) {
        m.castShadow = enabled;
        m.receiveShadow = enabled;
      }
    }
  }

  play(): void {
    this.playing = true;
  }

  pause(): void {
    this.playing = false;
  }

  seek(seconds: number): void {
    const dur = this.duration;
    this.timelineSec = dur > 0 ? Math.max(0, Math.min(dur, seconds)) : Math.max(0, seconds);
    const fr = this.currentFrame;
    for (const inst of this.instances) {
      if (inst.program.hasSceneTime && !inst.program.hasSimulationZone) {
        this.evaluateInstance(inst, fr, false);
      }
    }
  }

  setFrame(frame: number): void {
    const fps = Math.max(1, this.timeline.effectiveFps || 24);
    const startF = this.timeline.startFrame ?? 1;
    this.timelineSec = Math.max(0, (frame - startF) / fps);
    for (const inst of this.instances) {
      if (inst.program.hasSceneTime && !inst.program.hasSimulationZone) {
        this.evaluateInstance(inst, frame, false);
      }
    }
  }

  /**
   * Applies an interactive impulse to Simulation Zone controller objects (e.g. `Empty` in `jiggly_pudding.blend`)
   * and whips them back to their home equilibrium after ~0.22s so the object jiggles right in center frame!
   */
  impulseSimulation(strength = 2.4): boolean {
    if (!this.hasSimulationZone) return false;
    let nudged = false;
    this.impulsePhase++;
    const angle = this.impulsePhase * 2.15;
    for (const inst of this.instances) {
      if (!inst.program.hasSimulationZone) continue;
      for (const refName of inst.program.referencedObjectNames) {
        const obj = this.objectsByName.get(refName);
        if (!obj) continue;
        const home = this.refObjHomePos.get(refName) ?? obj.position.clone();
        // Kick controller around its home center in XZ (horizontal plane in Y-up)
        const dx = Math.cos(angle) * strength;
        const dz = Math.sin(angle) * strength;
        obj.position.set(home.x + dx, home.y, home.z + dz);
        obj.updateMatrixWorld(true);
        nudged = true;
      }
    }
    if (nudged) {
      this.impulseReturnTimer = 0.22;
    }
    return nudged;
  }

  /** Resets Simulation Zones back to their initial frame-0 geometry. */
  resetSimulation(): void {
    this.impulseReturnTimer = 0;
    for (const [refName, home] of this.refObjHomePos.entries()) {
      const obj = this.objectsByName.get(refName);
      if (obj) {
        obj.position.copy(home);
        obj.updateMatrixWorld(true);
      }
    }
    for (const inst of this.instances) {
      if (!inst.program.hasSimulationZone) continue;
      inst.vm.reset();
      inst.simAccumulator = 0;
      inst.simStepCount = 0;
      this.evaluateInstance(inst, 0, false);
    }
  }

  /** Expands `box` to include active Simulation Zone target controller positions if outside current bounds. */
  expandFramingBounds(box: THREE.Box3): void {
    if (!this.hasSimulationZone || box.isEmpty()) return;
    const size = box.getSize(new THREE.Vector3());
    const radius = Math.max(1, Math.max(size.x, size.z) * 0.5);
    for (const inst of this.instances) {
      if (!inst.program.hasSimulationZone) continue;
      for (const refName of inst.program.referencedObjectNames) {
        const refObj = this.objectsByName.get(refName);
        if (!refObj) continue;
        refObj.updateMatrixWorld(true);
        const wp = new THREE.Vector3();
        refObj.getWorldPosition(wp);
        if (!box.containsPoint(new THREE.Vector3(wp.x, box.min.y, wp.z))) {
          box.expandByPoint(new THREE.Vector3(wp.x - radius, box.min.y, wp.z - radius));
          box.expandByPoint(new THREE.Vector3(wp.x + radius, box.max.y, wp.z + radius));
        }
      }
    }
  }

  update(deltaSeconds: number): boolean {
    if (this.disposed || !this.enabled || this.instances.length === 0) return false;
    const dt = Math.min(0.1, Math.max(0, deltaSeconds));
    const fps = Math.max(1, this.timeline.effectiveFps || 24);
    let dirty = false;

    // 1. Advance SceneTime timeline animations (e.g. blooming Rose!)
    if (this.hasSceneTimeAnimation && this.animationsEnabled && this.playing) {
      const dur = this.duration;
      if (dur > 0) {
        this.timelineSec = (this.timelineSec + dt) % dur;
      } else {
        this.timelineSec += dt;
      }
      const frame = this.currentFrame;
      for (const inst of this.instances) {
        if (!inst.program.hasSceneTime || inst.program.hasSimulationZone) continue;
        // Quantize to Blender's frame cadence so we stay silky-smooth without redundant rebuilds
        const qFrame = Math.round(frame * 2) / 2;
        if (Math.abs(qFrame - inst.lastEvalFrame) >= 0.45) {
          this.evaluateInstance(inst, qFrame, false);
          dirty = true;
        }
      }
    }

    // 2. Step Simulation Zone physics at fixed Blender fps timestep (e.g. 30Hz for Jiggly Pudding!)
    if (this.hasSimulationZone && this.physicsEnabled) {
      if (this.impulseReturnTimer > 0) {
        this.impulseReturnTimer -= dt;
        if (this.impulseReturnTimer <= 0) {
          this.impulseReturnTimer = 0;
          for (const [refName, home] of this.refObjHomePos.entries()) {
            const obj = this.objectsByName.get(refName);
            if (obj) {
              obj.position.copy(home);
              obj.updateMatrixWorld(true);
            }
          }
        }
      }
      const fixedStep = 1 / fps;
      for (const inst of this.instances) {
        if (!inst.program.hasSimulationZone) continue;
        inst.simAccumulator += dt;
        let steps = 0;
        while (inst.simAccumulator >= fixedStep && steps < 3) {
          inst.simAccumulator -= fixedStep;
          inst.simStepCount++;
          this.evaluateInstance(inst, inst.simStepCount, true);
          steps++;
          dirty = true;
        }
      }
    }

    return dirty;
  }

  private collectExternalObjects(prog: ParsedGeoNodesProgram): Record<string, ExternalObjectTransform> {
    const out: Record<string, ExternalObjectTransform> = {};
    for (const refName of prog.referencedObjectNames) {
      const obj = this.objectsByName.get(refName);
      if (!obj) continue;
      obj.updateMatrixWorld(true);
      out[refName] = {
        matrixWorldBlender: yUpMatrixToBlender(obj.matrixWorld.elements),
      };
    }
    return out;
  }

  private evaluateInstance(inst: ProgramInstance, frame: number, stepSimulation: boolean): void {
    const fps = Math.max(1, this.timeline.effectiveFps || 24);
    const externalObjects = this.collectExternalObjects(inst.program);

    const vmOut = inst.vm.evaluate({
      frame,
      seconds: frame / fps,
      dt: 1 / fps,
      stepSimulation,
      externalObjects,
      materialAddrByName: inst.materialAddrByName,
    });
    inst.lastEvalFrame = frame;

    // Dispose prior frame geometries cleanly to prevent VRAM leaks
    for (const g of inst.activeGeometries) g.dispose();
    inst.activeGeometries = [];
    for (const m of inst.activeMeshes) inst.targetGroup.remove(m);
    inst.activeMeshes = [];

    // Clear any initial static mesh children on first mount
    while (inst.targetGroup.children.length > 0) {
      const ch = inst.targetGroup.children[0];
      inst.targetGroup.remove(ch);
      if (ch instanceof THREE.Mesh && ch.geometry) {
        ch.geometry.dispose();
      }
    }

    const defaultMat = Array.from(inst.materialByAddr.values())[0] ?? null;

    for (let pi = 0; pi < vmOut.parts.length; pi++) {
      const part = vmOut.parts[pi];
      if (part.rawMesh.totPoly === 0) continue;
      const built = buildMeshFromRaw(part.rawMesh);
      const yUpMat = blenderMatrixToYUp(part.localMatrixBlender);
      const m4 = new THREE.Matrix4().fromArray(yUpMat);
      const pos = new THREE.Vector3();
      const quat = new THREE.Quaternion();
      const scl = new THREE.Vector3();
      m4.decompose(pos, quat, scl);

      for (let primIdx = 0; primIdx < built.primitives.length; primIdx++) {
        const prim = built.primitives[primIdx];
        const geom = new THREE.BufferGeometry();
        geom.name = `${inst.program.objectName}_gn_${pi}_${primIdx}`;
        geom.setAttribute('position', new THREE.BufferAttribute(prim.positions, 3));
        geom.setAttribute('normal', new THREE.BufferAttribute(prim.normals, 3));
        if (prim.uvs) {
          geom.setAttribute('uv', new THREE.BufferAttribute(prim.uvs, 2));
        }
        if (prim.customAttributes) {
          for (const [attrName, attrData] of Object.entries(prim.customAttributes)) {
            if (attrData.array && attrData.array.length > 0) {
              const ba = new THREE.BufferAttribute(attrData.array, attrData.itemSize);
              geom.setAttribute(attrName, ba);
              const safe = attrName.replace(/[^a-zA-Z0-9_]/g, '_');
              if (safe) geom.setAttribute(`aBlendAttr_${safe}`, ba);
            }
          }
        }
        geom.setIndex(new THREE.BufferAttribute(prim.indices, 1));
        geom.computeBoundingBox();
        geom.computeBoundingSphere();

        const matAddr = built.materialSlots[prim.materialSlot] ?? null;
        const mat = (matAddr !== null ? inst.materialByAddr.get(matAddr) : undefined) ?? defaultMat;
        const mesh = new THREE.Mesh(geom, mat ?? undefined);
        mesh.name = `${inst.program.objectName}_gn_${pi}_${primIdx}`;
        mesh.position.copy(pos);
        mesh.quaternion.copy(quat);
        mesh.scale.copy(scl);
        mesh.castShadow = this.castShadows;
        mesh.receiveShadow = this.castShadows;
        mesh.frustumCulled = false; // Dynamic animated / simulated geometry!

        inst.targetGroup.add(mesh);
        inst.activeGeometries.push(geom);
        inst.activeMeshes.push(mesh);
      }
    }

    if (this.onMeshesUpdated && inst.activeMeshes.length > 0) {
      this.onMeshesUpdated(inst.activeMeshes);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const inst of this.instances) {
      for (const g of inst.activeGeometries) g.dispose();
      inst.activeGeometries = [];
      for (const m of inst.activeMeshes) inst.targetGroup.remove(m);
      inst.activeMeshes = [];
      inst.vm.reset();
    }
    this.instances.length = 0;
  }
}
