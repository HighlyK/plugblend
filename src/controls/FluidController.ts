/**
 * @module controls/FluidController
 * Live Three.js runtime controller for Blender Mantaflow & Elbeem Liquid / Fluid
 * simulations (`ParsedFluidSimulation`).
 *
 * - Runs the pure-TS 3D MAC-grid FLIP / APIC solver (`FluidSolver`) at Blender's
 *   exact timeline FPS cadence (with live `'APIC' <-> 'FLIP'` solver switching!).
 * - Reads live external Three.js world matrices for any animated Flow or Effector
 *   objects every step so moving pouring pipes, cups, or obstacles interact live.
 * - Replaces each Domain object's placeholder cube with the watertight, Taubin-smoothed
 *   Surface Nets liquid mesh wearing the Domain's exact native Blender material
 *   (glossy EEVEE Specular, Principled BSDF, physical Glass/Water, or procedural shaders).
 * - Strictly disposes replaced `BufferGeometry` instances every frame to guarantee zero VRAM leaks.
 */
import * as THREE from 'three';
import type {
  BlendTimelineInfo,
  FluidSolverMethod,
  ParsedFluidSimulation,
  ParsedImage,
  ParsedMaterial,
} from '../core/types.js';
import { FluidSolver, type FluidExternalTransforms, type FluidSurfaceOutput } from '../parser/fluid-solver.js';
import type { MaterialBuilder } from '../three/MaterialBuilder.js';

interface FluidDomainInstance {
  sim: ParsedFluidSimulation;
  solver: FluidSolver;
  targetGroup: THREE.Group;
  liquidMaterial: THREE.Material;
  ownsMaterial: boolean;
  liquidMesh: THREE.Mesh;
  sprayPoints: THREE.Points | null;
  sprayMaterial: THREE.PointsMaterial | null;
  accumulator: number;
  lastSurface: FluidSurfaceOutput | null;
}

export interface FluidControllerOptions {
  root: THREE.Group;
  objectsByName: Map<string, THREE.Object3D>;
  simulations: ParsedFluidSimulation[];
  timeline: BlendTimelineInfo;
  materialBuilder: MaterialBuilder;
  materialsById: Map<number, ParsedMaterial>;
  imagesById: Map<number, ParsedImage>;
  castShadows: boolean;
  /** Number of initial warm-up frames simulated on load so liquid is already in motion (default: `16`). */
  warmupFrames?: number;
  /** Max physics grid resolution along longest axis (default: `26`). */
  maxPhysicsRes?: number;
  /** Max surface reconstruction grid resolution along longest axis (default: `38`). */
  maxSurfaceRes?: number;
  onMeshesUpdated?: (meshes: THREE.Mesh[]) => void;
}

export class FluidController {
  public enabled = true;
  public physicsEnabled = true;
  public animationsEnabled = true;
  public playing = true;

  private readonly instances: FluidDomainInstance[] = [];
  private readonly objectsByName: Map<string, THREE.Object3D>;
  private readonly timeline: BlendTimelineInfo;
  private readonly onMeshesUpdated?: (meshes: THREE.Mesh[]) => void;
  private castShadows: boolean;
  private disposed = false;

  private constructor(options: FluidControllerOptions) {
    this.objectsByName = options.objectsByName;
    this.timeline = options.timeline;
    this.castShadows = options.castShadows;
    this.onMeshesUpdated = options.onMeshesUpdated;
  }

  static async create(options: FluidControllerOptions): Promise<FluidController> {
    const ctrl = new FluidController(options);
    await ctrl.initDomains(options);
    return ctrl;
  }

  private async initDomains(options: FluidControllerOptions): Promise<void> {
    const {
      simulations,
      objectsByName,
      materialBuilder,
      materialsById,
      imagesById,
      warmupFrames = 16,
      maxPhysicsRes = 26,
      maxSurfaceRes = 38,
    } = options;
    const fps = Math.max(1, this.timeline.effectiveFps || 24);

    for (const sim of simulations) {
      if (sim.domainType !== 'LIQUID') continue;
      const targetObj = objectsByName.get(sim.domainObjectName);
      if (!targetObj || !(targetObj instanceof THREE.Group)) continue;

      // Clear any static placeholder cube children on the Domain group
      while (targetObj.children.length > 0) {
        const ch = targetObj.children[0];
        targetObj.remove(ch);
        if (ch instanceof THREE.Mesh && ch.geometry) {
          ch.geometry.dispose();
        }
      }

      // Resolve Domain's native Blender material (or create physical clear water fallback if untextured)
      const matId =
        typeof targetObj.userData.fluidMaterialId === 'number'
          ? (targetObj.userData.fluidMaterialId as number)
          : null;
      let liquidMaterial: THREE.Material;
      let ownsMaterial = false;
      if (matId !== null && materialsById.has(matId)) {
        liquidMaterial = await materialBuilder.getOrBuildMaterial(matId, materialsById, imagesById);
        // Enhance glossy liquid sheen gently while preserving exact Blender albedo/roughness!
        if (liquidMaterial instanceof THREE.MeshPhysicalMaterial || liquidMaterial instanceof THREE.MeshStandardMaterial) {
          // Opaque closed liquid surfaces render crispest with FrontSide (transparent water keeps DoubleSide)
          if (!liquidMaterial.transparent && (liquidMaterial instanceof THREE.MeshPhysicalMaterial ? liquidMaterial.transmission < 0.05 : true)) {
            liquidMaterial.side = THREE.FrontSide;
          }
        }
      } else {
        liquidMaterial = new THREE.MeshPhysicalMaterial({
          name: `${sim.domainObjectName}_WaterFallback`,
          color: new THREE.Color(0x3ba8e8),
          roughness: 0.08,
          metalness: 0.0,
          transmission: 0.72,
          ior: 1.333,
          thickness: 0.8,
          clearcoat: 0.6,
          clearcoatRoughness: 0.05,
        });
        ownsMaterial = true;
      }

      const solver = new FluidSolver(sim, {
        fps,
        maxPhysicsRes,
        maxSurfaceRes,
      });

      const emptyGeom = new THREE.BufferGeometry();
      emptyGeom.name = `${sim.domainObjectName}_liquid_surface`;
      const liquidMesh = new THREE.Mesh(emptyGeom, liquidMaterial);
      liquidMesh.name = `${sim.domainObjectName}_liquid`;
      liquidMesh.castShadow = this.castShadows;
      liquidMesh.receiveShadow = this.castShadows;
      liquidMesh.frustumCulled = false;
      targetObj.add(liquidMesh);

      // Optional secondary spray/foam points
      let sprayPoints: THREE.Points | null = null;
      let sprayMaterial: THREE.PointsMaterial | null = null;
      if (sim.useSprayParticles || sim.useFoamParticles || sim.useFlipParticles) {
        const sprayGeom = new THREE.BufferGeometry();
        sprayMaterial = new THREE.PointsMaterial({
          color: 0xffffff,
          size: 0.09,
          transparent: true,
          opacity: 0.72,
          depthWrite: false,
          sizeAttenuation: true,
        });
        sprayPoints = new THREE.Points(sprayGeom, sprayMaterial);
        sprayPoints.name = `${sim.domainObjectName}_spray`;
        sprayPoints.frustumCulled = false;
        targetObj.add(sprayPoints);
      }

      const inst: FluidDomainInstance = {
        sim,
        solver,
        targetGroup: targetObj,
        liquidMaterial,
        ownsMaterial,
        liquidMesh,
        sprayPoints,
        sprayMaterial,
        accumulator: 0,
        lastSurface: null,
      };
      this.instances.push(inst);

      // Warm-step so the very first rendered frame shows live flowing/splashing liquid!
      // Pure-INFLOW scenes (like volcanic lava fountains with no pre-filled pool) warm slightly longer.
      const hasGeomPool = sim.flows.some((f) => f.behavior === 'GEOMETRY');
      const ext = this.collectExternalTransforms(sim);
      const steps = Math.max(0, Math.min(32, hasGeomPool ? warmupFrames : Math.max(warmupFrames, 24)));
      for (let s = 0; s < steps; s++) {
        solver.stepFrame(ext);
      }
      this.rebuildMesh(inst);
    }
  }

  get domainCount(): number {
    return this.instances.length;
  }

  get solverMethod(): FluidSolverMethod {
    return this.instances[0]?.solver.solverMethod ?? 'APIC';
  }

  get currentFrame(): number {
    return this.instances[0]?.solver.currentFrame ?? 1;
  }

  get startFrame(): number {
    return this.instances[0]?.sim.cacheFrameStart ?? 1;
  }

  get endFrame(): number {
    return this.instances[0]?.sim.cacheFrameEnd ?? 250;
  }

  get particleCount(): number {
    let total = 0;
    for (const inst of this.instances) total += inst.solver.particleCount;
    return total;
  }

  get triangleCount(): number {
    let total = 0;
    for (const inst of this.instances) total += inst.lastSurface?.triangleCount ?? 0;
    return total;
  }

  getLiquidMeshes(): THREE.Mesh[] {
    return this.instances.map((i) => i.liquidMesh);
  }

  /** Switches all active liquid domains between `'APIC'` and `'FLIP'` live! */
  setSolverMethod(method: FluidSolverMethod, resetSim = false): void {
    for (const inst of this.instances) {
      inst.solver.setSolverMethod(method);
      if (resetSim) {
        const ext = this.collectExternalTransforms(inst.sim);
        inst.solver.reset(ext);
        inst.accumulator = 0;
        this.rebuildMesh(inst);
      }
    }
  }

  play(): void {
    this.playing = true;
  }

  pause(): void {
    this.playing = false;
  }

  setShadowsEnabled(enabled: boolean): void {
    this.castShadows = enabled;
    for (const inst of this.instances) {
      inst.liquidMesh.castShadow = enabled;
      inst.liquidMesh.receiveShadow = enabled;
    }
  }

  /** Resets all liquid domains back to frame 1 (`GEOMETRY` flows pre-filled). */
  reset(): void {
    for (const inst of this.instances) {
      const ext = this.collectExternalTransforms(inst.sim);
      inst.solver.reset(ext);
      inst.accumulator = 0;
      this.rebuildMesh(inst);
    }
  }

  /** Steps all liquid domains forward (or resets then steps) to reach `targetFrame`. */
  stepToFrame(targetFrame: number): void {
    const f = Math.max(this.startFrame, Math.min(this.endFrame, Math.round(targetFrame)));
    for (const inst of this.instances) {
      const ext = this.collectExternalTransforms(inst.sim);
      if (f < inst.solver.currentFrame) {
        inst.solver.reset(ext);
      }
      const steps = Math.min(250, Math.max(0, f - inst.solver.currentFrame));
      for (let s = 0; s < steps; s++) {
        inst.solver.stepFrame(ext);
      }
      inst.accumulator = 0;
      this.rebuildMesh(inst);
    }
  }

  update(deltaSeconds: number): boolean {
    if (this.disposed || !this.enabled || !this.physicsEnabled || !this.playing || this.instances.length === 0) {
      return false;
    }
    const dt = Math.min(0.08, Math.max(0, deltaSeconds));
    const fps = Math.max(1, this.timeline.effectiveFps || 24);
    const frameStep = 1 / fps;
    let dirty = false;

    for (const inst of this.instances) {
      inst.accumulator += dt;
      if (inst.accumulator < frameStep) continue;
      // Step at most 1 physics frame per render tick to stay smooth on software WebGL / laptops
      inst.accumulator = Math.min(inst.accumulator - frameStep, frameStep);
      const ext = this.collectExternalTransforms(inst.sim);
      inst.solver.stepFrame(ext);
      this.rebuildMesh(inst);
      dirty = true;
    }

    return dirty;
  }

  private collectExternalTransforms(sim: ParsedFluidSimulation): FluidExternalTransforms {
    const matricesByName: Record<string, number[]> = {};
    for (const fl of sim.flows) {
      const obj = this.objectsByName.get(fl.objectName);
      if (obj) {
        obj.updateMatrixWorld(true);
        matricesByName[fl.objectName] = Array.from(obj.matrixWorld.elements);
      }
    }
    for (const ef of sim.effectors) {
      const obj = this.objectsByName.get(ef.objectName);
      if (obj) {
        obj.updateMatrixWorld(true);
        matricesByName[ef.objectName] = Array.from(obj.matrixWorld.elements);
      }
    }
    return { matricesByName };
  }

  private rebuildMesh(inst: FluidDomainInstance): void {
    const surf = inst.solver.extractSurfaceMesh();
    inst.lastSurface = surf;

    const prevGeom = inst.liquidMesh.geometry;
    const nextGeom = new THREE.BufferGeometry();
    nextGeom.name = `${inst.sim.domainObjectName}_liquid_f${surf.frame}`;

    if (surf.vertexCount > 0 && surf.triangleCount > 0) {
      nextGeom.setAttribute('position', new THREE.BufferAttribute(surf.positions, 3));
      nextGeom.setAttribute('normal', new THREE.BufferAttribute(surf.normals, 3));
      // Generate seamless triplanar box-projected UVs so textured liquid shaders (e.g. Lava crust/normal maps) work!
      const uvs = new Float32Array(surf.vertexCount * 2);
      const mn = inst.sim.localMinYUp;
      const mx = inst.sim.localMaxYUp;
      const invSpanX = 1 / Math.max(1e-4, mx[0] - mn[0]);
      const invSpanY = 1 / Math.max(1e-4, mx[1] - mn[1]);
      const invSpanZ = 1 / Math.max(1e-4, mx[2] - mn[2]);
      const pos = surf.positions;
      const nrm = surf.normals;
      for (let v = 0; v < surf.vertexCount; v++) {
        const o = v * 3;
        const ax = Math.abs(nrm[o]);
        const ay = Math.abs(nrm[o + 1]);
        const az = Math.abs(nrm[o + 2]);
        const nxCoord = (pos[o] - mn[0]) * invSpanX;
        const nyCoord = (pos[o + 1] - mn[1]) * invSpanY;
        const nzCoord = (pos[o + 2] - mn[2]) * invSpanZ;
        if (ay >= ax && ay >= az) {
          uvs[v * 2] = nxCoord;
          uvs[v * 2 + 1] = nzCoord;
        } else if (ax >= az) {
          uvs[v * 2] = nzCoord;
          uvs[v * 2 + 1] = nyCoord;
        } else {
          uvs[v * 2] = nxCoord;
          uvs[v * 2 + 1] = nyCoord;
        }
      }
      nextGeom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
      nextGeom.setIndex(new THREE.BufferAttribute(surf.indices, 1));
      nextGeom.computeBoundingBox();
      nextGeom.computeBoundingSphere();
      inst.liquidMesh.visible = true;
    } else {
      inst.liquidMesh.visible = false;
    }

    inst.liquidMesh.geometry = nextGeom;
    prevGeom.dispose();

    if (inst.sprayPoints) {
      const prevSpray = inst.sprayPoints.geometry;
      const nextSpray = new THREE.BufferGeometry();
      if (surf.sprayCount > 0) {
        nextSpray.setAttribute('position', new THREE.BufferAttribute(surf.sprayPositions, 3));
        inst.sprayPoints.visible = true;
      } else {
        inst.sprayPoints.visible = false;
      }
      inst.sprayPoints.geometry = nextSpray;
      prevSpray.dispose();
    }

    if (this.onMeshesUpdated) {
      this.onMeshesUpdated([inst.liquidMesh]);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const inst of this.instances) {
      inst.targetGroup.remove(inst.liquidMesh);
      inst.liquidMesh.geometry.dispose();
      if (inst.ownsMaterial) inst.liquidMaterial.dispose();
      if (inst.sprayPoints) {
        inst.targetGroup.remove(inst.sprayPoints);
        inst.sprayPoints.geometry.dispose();
      }
      inst.sprayMaterial?.dispose();
    }
    this.instances.length = 0;
  }
}
