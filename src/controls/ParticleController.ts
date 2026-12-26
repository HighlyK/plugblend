/**
 * @module controls/ParticleController
 * Real-time GPU-instanced ballistic & gravity particle emitter runtime for Blender
 * `ParticleSystemModifierData` (`type === 0` Emitter) systems — driving cascading sand,
 * sparks, tracers, rain, and debris cleanly in Three.js `InstancedMesh` with zero
 * per-frame heap allocations.
 */
import * as THREE from 'three';
import type {
  ParsedImage,
  ParsedMaterial,
  ParsedMesh,
  ParsedParticleEmitter,
} from '../core/types.js';
import type { ResourceTracker } from '../performance/disposal.js';
import type { GeometryOptimizer } from '../three/GeometryOptimizer.js';
import type { MaterialBuilder } from '../three/MaterialBuilder.js';

interface BoundEmitter {
  desc: ParsedParticleEmitter;
  instanced: THREE.InstancedMesh;
  birthFrame: Float32Array;
  lifeFrames: Float32Array;
  spawnIdx: Uint32Array;
  velX: Float32Array;
  velY: Float32Array;
  velZ: Float32Array;
  scale: Float32Array;
  rotY: Float32Array;
  rotSpeed: Float32Array;
}

export class ParticleController {
  public enabled = true;
  private readonly emitters: BoundEmitter[] = [];
  private readonly fps: number;
  private readonly tmpMat = new THREE.Matrix4();
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpAxis = new THREE.Vector3(0.2, 1.0, 0.15).normalize();
  private elapsed = 0;

  private constructor(fps: number) {
    this.fps = Math.max(1, fps);
  }

  static async create(options: {
    root: THREE.Object3D;
    emitters: readonly ParsedParticleEmitter[];
    meshesById: Map<number, ParsedMesh>;
    materialsById: Map<number, ParsedMaterial>;
    imagesById: Map<number, ParsedImage>;
    geomOpt: GeometryOptimizer;
    matBuilder: MaterialBuilder;
    tracker: ResourceTracker;
    fps: number;
  }): Promise<ParticleController> {
    const ctrl = new ParticleController(options.fps);
    if (options.emitters.length === 0) return ctrl;

    let fallbackGeo: THREE.BufferGeometry | null = null;
    let fallbackMat: THREE.Material | null = null;

    for (const em of options.emitters) {
      const spawnCount = Math.floor(em.spawnPositionsYUp.length / 3);
      if (spawnCount === 0 || em.count <= 0) continue;

      let geo: THREE.BufferGeometry | null = null;
      let mat: THREE.Material | null = null;
      if (em.prototypeMeshId !== null && options.meshesById.has(em.prototypeMeshId)) {
        const meshData = options.meshesById.get(em.prototypeMeshId)!;
        const prims = options.geomOpt.getOrBuildMesh(meshData);
        if (prims.length > 0) {
          geo = prims[0].geometry;
          const mId = em.prototypeMaterialIds[prims[0].materialSlot] ?? meshData.materialIds[prims[0].materialSlot] ?? null;
          mat = await options.matBuilder.getOrBuildMaterial(mId, options.materialsById, options.imagesById);
        }
      }

      if (!geo) {
        if (!fallbackGeo) {
          fallbackGeo = new THREE.OctahedronGeometry(0.5, 0);
          options.tracker.trackGeometry(fallbackGeo);
        }
        geo = fallbackGeo;
      }
      if (!mat) {
        if (!fallbackMat) {
          fallbackMat = new THREE.MeshStandardMaterial({
            name: 'PlugBlendParticleFallback',
            color: new THREE.Color(0.84, 0.72, 0.52),
            roughness: 0.78,
            metalness: 0.05,
          });
          options.tracker.trackMaterial(fallbackMat);
        }
        mat = fallbackMat;
      }

      const count = Math.min(2000, em.count);
      const inst = new THREE.InstancedMesh(geo, mat, count);
      inst.name = `${em.objectName}_${em.name}_Particles`;
      inst.frustumCulled = false;
      inst.castShadow = false;
      inst.receiveShadow = false;
      inst.userData.blenderType = 'PARTICLE_EMITTER';
      options.root.add(inst);
      options.tracker.trackCallback(() => inst.dispose());

      let state = ((em.seed || 42) ^ 0x9e3779b9) >>> 0;
      const rand = () => {
        state = (state * 1664525 + 1013904223) >>> 0;
        return state / 4294967296;
      };

      const birthFrame = new Float32Array(count);
      const lifeFrames = new Float32Array(count);
      const spawnIdx = new Uint32Array(count);
      const velX = new Float32Array(count);
      const velY = new Float32Array(count);
      const velZ = new Float32Array(count);
      const scale = new Float32Array(count);
      const rotY = new Float32Array(count);
      const rotSpeed = new Float32Array(count);

      const frameSpan = Math.max(1, em.endFrame - em.startFrame);
      for (let i = 0; i < count; i++) {
        birthFrame[i] = em.startFrame + (i / count) * frameSpan;
        lifeFrames[i] = Math.max(4, em.lifetime * (1 - em.lifetimeRandom * rand()));
        const si = Math.floor(rand() * spawnCount);
        spawnIdx[i] = si;
        const nx = em.spawnNormalsYUp[si * 3];
        const ny = em.spawnNormalsYUp[si * 3 + 1];
        const nz = em.spawnNormalsYUp[si * 3 + 2];
        velX[i] = nx * em.normalVelocity + (rand() - 0.5) * 2 * em.randomVelocity;
        velY[i] = ny * em.normalVelocity + (rand() - 0.5) * 2 * em.randomVelocity;
        velZ[i] = nz * em.normalVelocity + (rand() - 0.5) * 2 * em.randomVelocity;
        scale[i] = Math.max(0.01, em.size * (1 - em.randSize * rand()));
        rotY[i] = rand() * Math.PI * 2;
        rotSpeed[i] = (rand() - 0.5) * 3.5;
      }

      ctrl.emitters.push({
        desc: em,
        instanced: inst,
        birthFrame,
        lifeFrames,
        spawnIdx,
        velX,
        velY,
        velZ,
        scale,
        rotY,
        rotSpeed,
      });
    }

    ctrl.update(0.5);
    return ctrl;
  }

  get count(): number {
    return this.emitters.length;
  }

  update(deltaSeconds: number): boolean {
    if (!this.enabled || this.emitters.length === 0) return false;
    this.elapsed += Math.min(0.05, Math.max(0, deltaSeconds));

    for (const em of this.emitters) {
      const d = em.desc;
      const count = em.birthFrame.length;
      const cycleFrames = Math.max(24, d.endFrame - d.startFrame + d.lifetime);
      const curFrame = d.startFrame + ((this.elapsed * this.fps) % cycleFrames);
      const gravY = -9.81 * d.gravityFactor;
      const spawnPos = d.spawnPositionsYUp;

      for (let i = 0; i < count; i++) {
        let ageFrames = curFrame - em.birthFrame[i];
        if (ageFrames < 0) ageFrames += cycleFrames;
        const life = em.lifeFrames[i];
        if (ageFrames > life) {
          this.tmpMat.makeScale(0, 0, 0);
          em.instanced.setMatrixAt(i, this.tmpMat);
          continue;
        }
        const ageSec = ageFrames / this.fps;
        const si3 = em.spawnIdx[i] * 3;
        const px = spawnPos[si3] + em.velX[i] * ageSec;
        const py = spawnPos[si3 + 1] + em.velY[i] * ageSec + 0.5 * gravY * ageSec * ageSec;
        const pz = spawnPos[si3 + 2] + em.velZ[i] * ageSec;

        const fadeOut = ageFrames > life * 0.8 ? Math.max(0, (life - ageFrames) / (life * 0.2)) : 1.0;
        const sc = em.scale[i] * fadeOut;

        this.tmpPos.set(px, py, pz);
        this.tmpQuat.setFromAxisAngle(this.tmpAxis, em.rotY[i] + em.rotSpeed[i] * ageSec);
        this.tmpScale.set(sc, sc, sc);
        this.tmpMat.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
        em.instanced.setMatrixAt(i, this.tmpMat);
      }
      em.instanced.instanceMatrix.needsUpdate = true;
    }

    return true;
  }
}
