/**
 * @module controls/PhysicsController
 * Baked Blender `PointCache` vertex-frame playback, `RigidBodyWorld` / `RigidBodyOb`
 * engine config exporter (Rapier / Cannon / Ammo ready), and pure-TS gravity preview stepper.
 */
import * as THREE from 'three';
import type {
  BlendRigidBodyWorld,
  ParsedPointCache,
  SerializedRigidBody,
} from '../core/types.js';
import { findObjectByBlendName } from './ConstraintSolver.js';

interface BoundPointCache {
  cache: ParsedPointCache;
  mesh: THREE.Mesh;
}

interface PreviewBodyState {
  descriptor: SerializedRigidBody;
  object: THREE.Object3D;
  initialPos: THREE.Vector3;
  initialQuat: THREE.Quaternion;
  velocity: THREE.Vector3;
  halfHeight: number;
}

export class PhysicsController {
  public readonly world: BlendRigidBodyWorld | null;
  public readonly rigidBodies: SerializedRigidBody[];
  public enabled = true;
  public previewPlaying = false;
  public pointCachePlaying = true;
  public currentFrame: number;
  public fps: number;

  private readonly boundCaches: BoundPointCache[] = [];
  private readonly previewStates: PreviewBodyState[] = [];
  private readonly groundY: number;

  constructor(
    root: THREE.Object3D,
    world: BlendRigidBodyWorld | null,
    rigidBodies: SerializedRigidBody[],
    pointCaches: ParsedPointCache[],
    fps = 24,
  ) {
    this.world = world;
    this.rigidBodies = rigidBodies;
    this.fps = Math.max(1, fps);
    this.currentFrame = pointCaches[0]?.startFrame ?? 1;

    for (const pc of pointCaches) {
      const target = findObjectByBlendName(root, pc.objectName);
      let mesh: THREE.Mesh | null = null;
      if (target instanceof THREE.Mesh) mesh = target;
      else if (target) {
        target.traverse((c) => {
          if (!mesh && c instanceof THREE.Mesh) mesh = c;
        });
      }
      if (mesh) this.boundCaches.push({ cache: pc, mesh });
    }

    const box = new THREE.Box3();
    let minPassiveY = Infinity;
    for (const rb of rigidBodies) {
      const obj = findObjectByBlendName(root, rb.objectName);
      if (!obj) continue;
      box.setFromObject(obj);
      const sizeY = box.isEmpty() ? 1 : Math.max(0.05, box.max.y - box.min.y);
      if (rb.type === 'PASSIVE' && !box.isEmpty()) minPassiveY = Math.min(minPassiveY, box.max.y);
      this.previewStates.push({
        descriptor: rb,
        object: obj,
        initialPos: obj.position.clone(),
        initialQuat: obj.quaternion.clone(),
        velocity: new THREE.Vector3(),
        halfHeight: sizeY * 0.5,
      });
    }
    this.groundY = Number.isFinite(minPassiveY) ? minPassiveY : 0;
  }

  get hasPointCaches(): boolean {
    return this.boundCaches.length > 0;
  }

  get hasRigidBodies(): boolean {
    return this.rigidBodies.length > 0;
  }

  setEnabled(enabled: boolean): void {
    this.enabled = enabled;
  }

  getEngineConfig() {
    const g = this.world?.gravityGltf ?? [0, -9.81, 0];
    return {
      gravity: [g[0], g[1], g[2]] as [number, number, number],
      substepsPerFrame: this.world?.substepsPerFrame ?? 10,
      solverIterations: this.world?.solverIterations ?? 10,
      timeScale: this.world?.timeScale ?? 1.0,
      bodies: this.previewStates.map((s) => ({
        ...s.descriptor,
        position: [s.object.position.x, s.object.position.y, s.object.position.z] as [number, number, number],
        quaternion: [
          s.object.quaternion.x,
          s.object.quaternion.y,
          s.object.quaternion.z,
          s.object.quaternion.w,
        ] as [number, number, number, number],
      })),
    };
  }

  setPointCacheFrame(frame: number): void {
    this.currentFrame = frame;
    for (const { cache, mesh } of this.boundCaches) {
      const posAttr = mesh.geometry.getAttribute('position');
      if (!posAttr || posAttr.count < cache.pointCount || cache.frames.length === 0) continue;

      const frames = cache.frames;
      const clamped = Math.max(frames[0], Math.min(frames[frames.length - 1], frame));
      let idx0 = 0;
      let idx1 = 0;
      let alpha = 0;

      for (let i = 0; i < frames.length - 1; i++) {
        if (clamped >= frames[i] && clamped <= frames[i + 1]) {
          idx0 = i;
          idx1 = i + 1;
          const span = frames[i + 1] - frames[i];
          alpha = span > 0 ? (clamped - frames[i]) / span : 0;
          break;
        }
      }
      if (clamped >= frames[frames.length - 1]) {
        idx0 = idx1 = frames.length - 1;
      }

      const stride = cache.pointCount * 3;
      const off0 = idx0 * stride;
      const off1 = idx1 * stride;
      const dst = posAttr.array as Float32Array;
      for (let i = 0; i < stride; i++) {
        dst[i] = cache.positionsYUp[off0 + i] * (1 - alpha) + cache.positionsYUp[off1 + i] * alpha;
      }
      posAttr.needsUpdate = true;
      mesh.geometry.computeVertexNormals();
    }
  }

  resetPreview(): void {
    for (const st of this.previewStates) {
      st.object.position.copy(st.initialPos);
      st.object.quaternion.copy(st.initialQuat);
      st.velocity.set(0, 0, 0);
    }
  }

  update(deltaSeconds: number): boolean {
    if (!this.enabled) return false;
    const dt = Math.min(0.05, Math.max(0, deltaSeconds));
    if (dt <= 0) return false;
    let moved = false;

    if (this.pointCachePlaying && this.boundCaches.length > 0) {
      const first = this.boundCaches[0].cache;
      const start = first.startFrame;
      const end = Math.max(start + 1, first.endFrame);
      let nextFrame = this.currentFrame + dt * this.fps;
      if (nextFrame > end) nextFrame = start + ((nextFrame - start) % (end - start));
      this.setPointCacheFrame(nextFrame);
      moved = true;
    }

    if (this.previewPlaying && this.previewStates.length > 0) {
      const g = this.world?.gravityGltf ?? [0, -9.81, 0];
      const stepDt = dt * (this.world?.timeScale ?? 1.0);
      for (const st of this.previewStates) {
        if (!st.descriptor.enabled || st.descriptor.type !== 'ACTIVE' || st.descriptor.kinematic) continue;
        const damp = Math.pow(1 - st.descriptor.linearDamping, stepDt);
        st.velocity.x = (st.velocity.x + g[0] * stepDt) * damp;
        st.velocity.y = (st.velocity.y + g[1] * stepDt) * damp;
        st.velocity.z = (st.velocity.z + g[2] * stepDt) * damp;
        st.object.position.addScaledVector(st.velocity, stepDt);

        const floorStop = this.groundY + st.halfHeight;
        if (st.object.position.y < floorStop) {
          st.object.position.y = floorStop;
          if (st.velocity.y < 0) {
            st.velocity.y = -st.velocity.y * st.descriptor.restitution;
            if (Math.abs(st.velocity.y) < 0.05) st.velocity.y = 0;
          }
        }
        moved = true;
      }
    }

    return moved;
  }
}
