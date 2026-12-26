/**
 * @module controls/PhysicsController
 * Baked Blender `PointCache` vertex-frame playback, live pure-TS Cloth Dynamics +
 * Tearing + `aBlendStretch`/`aBlendBorder` solver (for Blender 5.2+ Cloth Dynamics scenes
 * like Space Fabric), `RigidBodyWorld` / `RigidBodyOb` engine config exporter, and
 * pure-TS gravity preview stepper.
 */
import * as THREE from 'three';
import type {
  BlendModifierInfo,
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

interface BoundClothSim {
  mesh: THREE.Mesh;
  colliders: THREE.Object3D[];
  prevColliderCenters: Map<THREE.Object3D, THREE.Vector3>;
  restPos: Float32Array;
  currPos: Float32Array;
  prevPos: Float32Array;
  pinMask: Uint8Array;
  stretchAttr: THREE.BufferAttribute;
  borderAttr: THREE.BufferAttribute;
  origIndices: Uint16Array | Uint32Array;
  liveIndices: Uint16Array | Uint32Array;
  tornMask: Uint8Array;
  tornVertMask: Uint8Array;
  tearCount: number;
  hasTorn: boolean;
  edgeA: Uint32Array;
  edgeB: Uint32Array;
  edgeRestLen: Float32Array;
  tearDistance: number;
  clothThickness: number;
  lastAnimTime: number;
  normalTick: number;
}

function buildClothSimulation(mesh: THREE.Mesh, colliders: THREE.Object3D[]): BoundClothSim | null {
  const geom = mesh.geometry;
  const posAttr = geom.getAttribute('position');
  const idxAttr = geom.getIndex();
  if (!posAttr || !idxAttr || posAttr.count < 16) return null;

  const vertCount = posAttr.count;
  const posArr = posAttr.array as Float32Array;
  const restPos = new Float32Array(posArr);
  const currPos = new Float32Array(posArr);
  const prevPos = new Float32Array(posArr);

  // Extract structural triangle edges AND exact geometric boundary edges (shared by only 1 triangle).
  // Pinning ONLY true outer boundary vertices (never interior vertex groups like `Group2`, which
  // marks the tearable center core on Blender 5.2 Space Fabric!) guarantees the entire interior
  // fabric can stretch, billow, bend normals, and tear cleanly on impact.
  const srcIdx = idxAttr.array;
  const origIndices =
    srcIdx instanceof Uint32Array ? new Uint32Array(srcIdx) : new Uint16Array(srcIdx);
  const liveIndices =
    srcIdx instanceof Uint32Array ? new Uint32Array(srcIdx) : new Uint16Array(srcIdx);
  const triCount = Math.floor(origIndices.length / 3);

  const edgeUseCount = new Map<number, number>();
  const ea: number[] = [];
  const eb: number[] = [];
  const elen: number[] = [];
  let sumEdge = 0;

  for (let t = 0; t < triCount; t++) {
    const i0 = origIndices[t * 3];
    const i1 = origIndices[t * 3 + 1];
    const i2 = origIndices[t * 3 + 2];
    const pairs: [number, number][] = [
      [i0, i1],
      [i1, i2],
      [i2, i0],
    ];
    for (const [u, v] of pairs) {
      const a = u < v ? u : v;
      const b = u < v ? v : u;
      const key = a * 131072 + b;
      const prevCnt = edgeUseCount.get(key) ?? 0;
      edgeUseCount.set(key, prevCnt + 1);
      if (prevCnt === 0) {
        const dx = restPos[b * 3] - restPos[a * 3];
        const dy = restPos[b * 3 + 1] - restPos[a * 3 + 1];
        const dz = restPos[b * 3 + 2] - restPos[a * 3 + 2];
        const len = Math.hypot(dx, dy, dz);
        if (len > 1e-6) {
          ea.push(a);
          eb.push(b);
          elen.push(len);
          sumEdge += len;
        }
      }
    }
  }

  const pinMask = new Uint8Array(vertCount);
  let pinnedCount = 0;
  for (const [key, cnt] of edgeUseCount) {
    if (cnt === 1) {
      const a = Math.floor(key / 131072);
      const b = key - a * 131072;
      if (!pinMask[a]) {
        pinMask[a] = 1;
        pinnedCount++;
      }
      if (!pinMask[b]) {
        pinMask[b] = 1;
        pinnedCount++;
      }
    }
  }

  // Fallback for closed meshes with no open boundary edges: pin outer 4% perimeter
  if (pinnedCount === 0) {
    if (!geom.boundingBox) geom.computeBoundingBox();
    const bb = geom.boundingBox;
    if (bb) {
      const marginX = (bb.max.x - bb.min.x) * 0.04;
      const marginY = (bb.max.y - bb.min.y) * 0.04;
      for (let i = 0; i < vertCount; i++) {
        const x = restPos[i * 3];
        const y = restPos[i * 3 + 1];
        if (
          x <= bb.min.x + marginX ||
          x >= bb.max.x - marginX ||
          y <= bb.min.y + marginY ||
          y >= bb.max.y - marginY
        ) {
          pinMask[i] = 1;
        }
      }
    }
  }

  let stretchAttr = geom.getAttribute('aBlendStretch') as THREE.BufferAttribute | undefined;
  if (!stretchAttr) {
    stretchAttr = new THREE.BufferAttribute(new Float32Array(vertCount), 1);
    stretchAttr.setUsage(THREE.DynamicDrawUsage);
    geom.setAttribute('aBlendStretch', stretchAttr);
  }
  let borderAttr = geom.getAttribute('aBlendBorder') as THREE.BufferAttribute | undefined;
  if (!borderAttr) {
    borderAttr = new THREE.BufferAttribute(new Float32Array(vertCount), 1);
    borderAttr.setUsage(THREE.DynamicDrawUsage);
    geom.setAttribute('aBlendBorder', borderAttr);
  }
  (posAttr as THREE.BufferAttribute).setUsage(THREE.DynamicDrawUsage);

  const avgEdge = elen.length > 0 ? sumEdge / elen.length : 0.02;
  if (!geom.boundingBox) geom.computeBoundingBox();
  const diag = geom.boundingBox ? geom.boundingBox.getSize(new THREE.Vector3()).length() : 2.5;

  return {
    mesh,
    colliders,
    prevColliderCenters: new Map(),
    restPos,
    currPos,
    prevPos,
    pinMask,
    stretchAttr,
    borderAttr,
    origIndices,
    liveIndices,
    tornMask: new Uint8Array(triCount),
    tornVertMask: new Uint8Array(vertCount),
    tearCount: 0,
    hasTorn: false,
    edgeA: new Uint32Array(ea),
    edgeB: new Uint32Array(eb),
    edgeRestLen: new Float32Array(elen),
    tearDistance: Math.max(avgEdge * 2.9, diag * 0.022),
    clothThickness: Math.max(avgEdge * 2.4, diag * 0.024),
    lastAnimTime: -1,
    normalTick: 0,
  };
}

export class PhysicsController {
  public readonly world: BlendRigidBodyWorld | null;
  public readonly rigidBodies: SerializedRigidBody[];
  public enabled = true;
  public previewPlaying = false;
  public pointCachePlaying = true;
  public clothSimPlaying = true;
  public currentFrame: number;
  public fps: number;

  private readonly boundCaches: BoundPointCache[] = [];
  private readonly boundCloths: BoundClothSim[] = [];
  private readonly previewStates: PreviewBodyState[] = [];
  private readonly groundY: number;

  private readonly tmpInvMat = new THREE.Matrix4();
  private readonly tmpBox = new THREE.Box3();
  private readonly tmpCenter = new THREE.Vector3();
  private readonly tmpSize = new THREE.Vector3();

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
      if (mesh) {
        mesh.frustumCulled = false;
        const posAttr = mesh.geometry.getAttribute('position');
        if (posAttr instanceof THREE.BufferAttribute) {
          posAttr.setUsage(THREE.DynamicDrawUsage);
        }
        this.boundCaches.push({ cache: pc, mesh });
      }
    }
    if (this.boundCaches.length > 0) {
      this.currentFrame = this.boundCaches[0].cache.startFrame;
    }

    // Detect live Blender 5.2+ Geometry Nodes Cloth Dynamics + Collider pairs
    const clothMeshes: THREE.Mesh[] = [];
    const colliderObjs: THREE.Object3D[] = [];
    root.traverse((obj) => {
      const mods = (obj.userData?.modifiers as BlendModifierInfo[] | undefined) ?? [];
      const hasClothMod = mods.some((m) => {
        const n = m.name.toLowerCase();
        return n.includes('cloth') || m.type === 'ClothModifierData';
      });
      const hasColliderMod = mods.some((m) => {
        const n = m.name.toLowerCase();
        return n.includes('collider') || m.type === 'CollisionModifierData';
      });
      if (hasColliderMod) {
        colliderObjs.push(obj);
      }
      if (obj instanceof THREE.Mesh) {
        const hasClothAttrs =
          Boolean(obj.geometry.getAttribute('Group2')) &&
          Boolean(obj.geometry.getAttribute('rest_position'));
        if ((hasClothMod || hasClothAttrs) && !this.boundCaches.some((bc) => bc.mesh === obj)) {
          clothMeshes.push(obj);
        }
      } else if (hasClothMod) {
        obj.traverse((child) => {
          if (child instanceof THREE.Mesh && !clothMeshes.includes(child)) {
            clothMeshes.push(child);
          }
        });
      }
    });

    for (const cm of clothMeshes) {
      const sim = buildClothSimulation(cm, colliderObjs);
      if (sim) this.boundCloths.push(sim);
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

  get hasClothSimulations(): boolean {
    return this.boundCloths.length > 0;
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
      const w0 = 1 - alpha;
      const w1 = alpha;

      // Blender stores Cloth / SoftBody PTCacheMem vertices in WORLD space (already converted to Y-up).
      // Transform world-space positions into the mesh's local coordinate frame so object/parent
      // transforms (e.g. a rigged character's world position) are never double-applied!
      mesh.updateMatrixWorld(true);
      this.tmpInvMat.copy(mesh.matrixWorld).invert();
      const te = this.tmpInvMat.elements;
      const m00 = te[0], m01 = te[4], m02 = te[8],  m03 = te[12];
      const m10 = te[1], m11 = te[5], m12 = te[9],  m13 = te[13];
      const m20 = te[2], m21 = te[6], m22 = te[10], m23 = te[14];

      const src = cache.positionsYUp;
      for (let p = 0; p < cache.pointCount; p++) {
        const i = p * 3;
        const wx = src[off0 + i] * w0 + src[off1 + i] * w1;
        const wy = src[off0 + i + 1] * w0 + src[off1 + i + 1] * w1;
        const wz = src[off0 + i + 2] * w0 + src[off1 + i + 2] * w1;
        dst[i]     = m00 * wx + m01 * wy + m02 * wz + m03;
        dst[i + 1] = m10 * wx + m11 * wy + m12 * wz + m13;
        dst[i + 2] = m20 * wx + m21 * wy + m22 * wz + m23;
      }
      posAttr.needsUpdate = true;
      mesh.geometry.computeVertexNormals();
    }
  }

  resetClothSimulations(): void {
    for (const sim of this.boundCloths) {
      sim.currPos.set(sim.restPos);
      sim.prevPos.set(sim.restPos);
      sim.prevColliderCenters.clear();
      sim.tornMask.fill(0);
      sim.tornVertMask.fill(0);
      sim.tearCount = 0;
      (sim.stretchAttr.array as Float32Array).fill(0);
      sim.stretchAttr.needsUpdate = true;
      (sim.borderAttr.array as Float32Array).fill(0);
      sim.borderAttr.needsUpdate = true;

      const posAttr = sim.mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
      (posAttr.array as Float32Array).set(sim.restPos);
      posAttr.needsUpdate = true;
      sim.mesh.geometry.computeVertexNormals();

      if (sim.hasTorn) {
        sim.liveIndices.set(sim.origIndices);
        const idxAttr = sim.mesh.geometry.getIndex();
        if (idxAttr) {
          (idxAttr.array as Uint16Array | Uint32Array).set(sim.origIndices);
          idxAttr.needsUpdate = true;
        }
        sim.hasTorn = false;
      }
    }
  }

  resetPreview(): void {
    for (const st of this.previewStates) {
      st.object.position.copy(st.initialPos);
      st.object.quaternion.copy(st.initialQuat);
      st.velocity.set(0, 0, 0);
    }
    this.resetClothSimulations();
  }

  private stepClothSim(sim: BoundClothSim, dt: number, animTime?: number): boolean {
    // Wind + gravity flutter path for unbaked ClothModifierData meshes with 0 colliders
    if (sim.colliders.length === 0) {
      const vertCount = sim.pinMask.length;
      const curr = sim.currPos;
      const prev = sim.prevPos;
      const rest = sim.restPos;
      const pin = sim.pinMask;
      const t = (animTime ?? performance.now() * 0.001) * 2.4;
      const damping = Math.pow(0.94, dt * 60);
      const restPull = Math.min(0.06, dt * 1.4);

      for (let i = 0; i < vertCount; i++) {
        const i3 = i * 3;
        if (pin[i]) {
          curr[i3] = rest[i3];
          curr[i3 + 1] = rest[i3 + 1];
          curr[i3 + 2] = rest[i3 + 2];
          continue;
        }
        const vx = (curr[i3] - prev[i3]) * damping;
        const vy = (curr[i3 + 1] - prev[i3 + 1]) * damping;
        const vz = (curr[i3 + 2] - prev[i3 + 2]) * damping;
        prev[i3] = curr[i3];
        prev[i3 + 1] = curr[i3 + 1];
        prev[i3 + 2] = curr[i3 + 2];

        const wave = Math.sin(t + rest[i3] * 3.1 + rest[i3 + 1] * 2.4) * 0.0045;
        const gust = Math.cos(t * 0.73 + rest[i3 + 2] * 2.7) * 0.003;
        curr[i3] = curr[i3] + vx + (rest[i3] - curr[i3]) * restPull + wave;
        curr[i3 + 1] = curr[i3 + 1] + vy + (rest[i3 + 1] - curr[i3 + 1]) * restPull - 0.0018;
        curr[i3 + 2] = curr[i3 + 2] + vz + (rest[i3 + 2] - curr[i3 + 2]) * restPull + gust;
      }

      const ea = sim.edgeA;
      const eb = sim.edgeB;
      const elen = sim.edgeRestLen;
      for (let e = 0; e < ea.length; e++) {
        const a = ea[e];
        const b = eb[e];
        const a3 = a * 3;
        const b3 = b * 3;
        const dx = curr[b3] - curr[a3];
        const dy = curr[b3 + 1] - curr[a3 + 1];
        const dz = curr[b3 + 2] - curr[a3 + 2];
        const d = Math.hypot(dx, dy, dz);
        if (d < 1e-6) continue;
        const diff = ((d - elen[e]) / d) * 0.45;
        if (!pin[a] && !pin[b]) {
          curr[a3] += dx * diff * 0.5;
          curr[a3 + 1] += dy * diff * 0.5;
          curr[a3 + 2] += dz * diff * 0.5;
          curr[b3] -= dx * diff * 0.5;
          curr[b3 + 1] -= dy * diff * 0.5;
          curr[b3 + 2] -= dz * diff * 0.5;
        } else if (!pin[a]) {
          curr[a3] += dx * diff;
          curr[a3 + 1] += dy * diff;
          curr[a3 + 2] += dz * diff;
        } else if (!pin[b]) {
          curr[b3] -= dx * diff;
          curr[b3 + 1] -= dy * diff;
          curr[b3 + 2] -= dz * diff;
        }
      }

      const posAttr = sim.mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
      (posAttr.array as Float32Array).set(curr);
      posAttr.needsUpdate = true;
      if ((sim.normalTick++ & 1) === 0) sim.mesh.geometry.computeVertexNormals();
      return true;
    }

    // Reset torn cloth seamlessly whenever the animation loops back to start
    if (animTime !== undefined) {
      if (sim.lastAnimTime >= 0 && animTime + 0.15 < sim.lastAnimTime) {
        this.resetClothSimulations();
      }
      sim.lastAnimTime = animTime;
    }

    sim.mesh.updateMatrixWorld(true);
    this.tmpInvMat.copy(sim.mesh.matrixWorld).invert();

    const spheres: Array<{
      cx: number; cy: number; cz: number;
      vx: number; vy: number; vz: number;
      rx: number; ry: number; rz: number;
      invRx: number; invRy: number; invRz: number;
    }> = [];
    for (const col of sim.colliders) {
      col.updateMatrixWorld(true);
      this.tmpBox.setFromObject(col);
      if (this.tmpBox.isEmpty()) continue;
      this.tmpBox.getCenter(this.tmpCenter);
      this.tmpBox.getSize(this.tmpSize);
      this.tmpCenter.applyMatrix4(this.tmpInvMat);

      let cvx = 0;
      let cvy = 0;
      let cvz = 0;
      const prevC = sim.prevColliderCenters.get(col);
      if (prevC) {
        cvx = this.tmpCenter.x - prevC.x;
        cvy = this.tmpCenter.y - prevC.y;
        cvz = this.tmpCenter.z - prevC.z;
        prevC.copy(this.tmpCenter);
      } else {
        sim.prevColliderCenters.set(col, this.tmpCenter.clone());
      }

      const scaleLen = sim.mesh.matrixWorld.getMaxScaleOnAxis() || 1;
      const invS = 1 / scaleLen;
      const rx = Math.max(sim.clothThickness * 1.4, this.tmpSize.x * 0.58 * invS + sim.clothThickness * 0.5);
      const ry = Math.max(sim.clothThickness * 1.4, this.tmpSize.y * 0.58 * invS + sim.clothThickness * 0.5);
      const rz = Math.max(sim.clothThickness * 1.2, this.tmpSize.z * 0.50 * invS + sim.clothThickness * 0.35);
      spheres.push({
        cx: this.tmpCenter.x,
        cy: this.tmpCenter.y,
        cz: this.tmpCenter.z,
        vx: cvx,
        vy: cvy,
        vz: cvz,
        rx,
        ry,
        rz,
        invRx: 1 / rx,
        invRy: 1 / ry,
        invRz: 1 / rz,
      });
    }
    if (spheres.length === 0) return false;

    const vertCount = sim.pinMask.length;
    const curr = sim.currPos;
    const prev = sim.prevPos;
    const rest = sim.restPos;
    const pin = sim.pinMask;
    const tornVert = sim.tornVertMask;
    const stretchArr = sim.stretchAttr.array as Float32Array;
    const borderArr = sim.borderAttr.array as Float32Array;

    // 1. Damped Verlet integration + gentle elastic memory + collider cone impact & wake
    const damping = Math.pow(0.92, dt * 60);
    const restPull = Math.min(0.035, dt * 0.45);
    let anyMoved = false;

    for (let i = 0; i < vertCount; i++) {
      const i3 = i * 3;
      if (pin[i]) {
        curr[i3] = rest[i3];
        curr[i3 + 1] = rest[i3 + 1];
        curr[i3 + 2] = rest[i3 + 2];
        stretchArr[i] *= 0.92;
        continue;
      }

      let vx = (curr[i3] - prev[i3]) * damping;
      let vy = (curr[i3 + 1] - prev[i3 + 1]) * damping;
      let vz = (curr[i3 + 2] - prev[i3 + 2]) * damping;
      const vLen = Math.hypot(vx, vy, vz);
      if (vLen > 0.032) {
        const sc = 0.032 / vLen;
        vx *= sc;
        vy *= sc;
        vz *= sc;
      }

      prev[i3] = curr[i3];
      prev[i3 + 1] = curr[i3 + 1];
      prev[i3 + 2] = curr[i3 + 2];

      // Torn flaps relax very slowly so the ripped spacetime opening stays dramatic & visible!
      const pull = tornVert[i] ? restPull * 0.12 : restPull;
      let nx = curr[i3] + vx + (rest[i3] - curr[i3]) * pull;
      let ny = curr[i3 + 1] + vy + (rest[i3 + 1] - curr[i3 + 1]) * pull;
      let nz = curr[i3 + 2] + vz + (rest[i3 + 2] - curr[i3 + 2]) * pull;

      for (let s = 0; s < spheres.length; s++) {
        const sp = spheres[s];
        const dx = (nx - sp.cx) * sp.invRx;
        if (dx < -1.35 || dx > 1.35) continue;
        const dy = (ny - sp.cy) * sp.invRy;
        if (dy < -1.35 || dy > 1.35) continue;
        const dz = (nz - sp.cz) * sp.invRz;
        if (dz < -1.35 || dz > 1.35) continue;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < 1.0 && d2 > 1e-8) {
          // Direct hull contact: push cloth tightly around collider hull + gentle ship wake
          const invD = 1.0 / Math.sqrt(d2);
          nx = sp.cx + dx * invD * sp.rx + Math.max(-0.025, Math.min(0.025, sp.vx * 0.25));
          ny = sp.cy + dy * invD * sp.ry + Math.max(-0.025, Math.min(0.025, sp.vy * 0.25));
          nz = sp.cz + dz * invD * sp.rz + Math.max(-0.025, Math.min(0.025, sp.vz * 0.25));
          // Prevent collision push-out from launching huge Verlet impulse on next frame
          prev[i3] = nx - (nx - prev[i3]) * 0.35;
          prev[i3 + 1] = ny - (ny - prev[i3 + 1]) * 0.35;
          prev[i3 + 2] = nz - (nz - prev[i3 + 2]) * 0.35;
          anyMoved = true;
        } else if (d2 < 1.82) {
          // Soft tension halo immediately around ship hull as it punctures fabric
          const dist = Math.sqrt(d2);
          const halo = (1.35 - dist) / 0.35;
          const wake = halo * halo * 0.18;
          nx += Math.max(-0.02, Math.min(0.02, sp.vx * wake));
          ny += Math.max(-0.02, Math.min(0.02, sp.vy * wake));
          nz += Math.max(-0.02, Math.min(0.02, sp.vz * wake));
          if (Math.abs(sp.vx) + Math.abs(sp.vy) + Math.abs(sp.vz) > 1e-5) {
            anyMoved = true;
          }
        }
      }

      // Soft physical displacement envelope so torn flaps never fly off-screen
      const dispX = nx - rest[i3];
      const dispY = ny - rest[i3 + 1];
      const dispZ = nz - rest[i3 + 2];
      const dispLen = Math.hypot(dispX, dispY, dispZ);
      if (dispLen > 0.65) {
        const clampS = 0.65 / dispLen;
        nx = rest[i3] + dispX * clampS;
        ny = rest[i3 + 1] + dispY * clampS;
        nz = rest[i3 + 2] + dispZ * clampS;
      }

      if (
        Math.abs(nx - curr[i3]) > 1e-5 ||
        Math.abs(ny - curr[i3 + 1]) > 1e-5 ||
        Math.abs(nz - curr[i3 + 2]) > 1e-5
      ) {
        anyMoved = true;
      }
      curr[i3] = nx;
      curr[i3 + 1] = ny;
      curr[i3 + 2] = nz;
    }

    if (!anyMoved && !sim.hasTorn) return false;

    // 2. Three-pass structural spring relaxation (propagates smooth billowing folds & tension waves)
    //    AND track per-vertex maximum edge stretch ratio directly into `aBlendStretch`!
    const ea = sim.edgeA;
    const eb = sim.edgeB;
    const elen = sim.edgeRestLen;
    const edgeCount = ea.length;
    const stiffness = 0.55;
    const maxStretchBeforeTear = sim.tearDistance * 1.15;

    for (let i = 0; i < vertCount; i++) {
      stretchArr[i] *= 0.94;
    }

    for (let iter = 0; iter < 3; iter++) {
      const recordStretch = iter === 2;
      for (let e = 0; e < edgeCount; e++) {
        const a = ea[e];
        const b = eb[e];
        const a3 = a * 3;
        const b3 = b * 3;
        const dx = curr[b3] - curr[a3];
        const dy = curr[b3 + 1] - curr[a3 + 1];
        const dz = curr[b3 + 2] - curr[a3 + 2];
        const d2 = dx * dx + dy * dy + dz * dz;
        const r = elen[e];
        if (d2 <= r * r || d2 < 1e-12) continue;
        const d = Math.sqrt(d2);
        if (recordStretch) {
          const strain = Math.min(1.6, ((d - r) / r) * 0.92);
          if (strain > stretchArr[a]) stretchArr[a] = strain;
          if (strain > stretchArr[b]) stretchArr[b] = strain;
        }
        if (d > maxStretchBeforeTear) continue;

        const diff = ((d - r) / d) * stiffness;
        const pinA = pin[a] !== 0;
        const pinB = pin[b] !== 0;
        if (!pinA && !pinB) {
          const h = diff * 0.5;
          curr[a3] += dx * h;
          curr[a3 + 1] += dy * h;
          curr[a3 + 2] += dz * h;
          curr[b3] -= dx * h;
          curr[b3 + 1] -= dy * h;
          curr[b3 + 2] -= dz * h;
        } else if (!pinA) {
          curr[a3] += dx * diff;
          curr[a3 + 1] += dy * diff;
          curr[a3 + 2] += dz * diff;
        } else if (!pinB) {
          curr[b3] -= dx * diff;
          curr[b3 + 1] -= dy * diff;
          curr[b3 + 2] -= dz * diff;
        }
      }
    }

    // 3. Combine displacement stress into `aBlendStretch` & tear overstretched triangles cleanly
    const invTear = 1 / Math.max(1e-4, sim.tearDistance);
    for (let i = 0; i < vertCount; i++) {
      const i3 = i * 3;
      const dx = curr[i3] - rest[i3];
      const dy = curr[i3 + 1] - rest[i3 + 1];
      const dz = curr[i3 + 2] - rest[i3 + 2];
      const disp = Math.sqrt(dx * dx + dy * dy + dz * dz);
      const dispStretch = Math.min(1.5, disp * invTear * 1.15);
      if (dispStretch > stretchArr[i]) stretchArr[i] = dispStretch;
      if (tornVert[i] && borderArr[i] < 0.95) borderArr[i] = 0.95;
    }

    const triCount = sim.tornMask.length;
    const orig = sim.origIndices;
    const live = sim.liveIndices;
    const tearThresh2 = sim.tearDistance * sim.tearDistance;
    let idxDirty = false;
    let borderDirty = false;
    for (let t = 0; t < triCount; t++) {
      if (sim.tornMask[t]) continue;
      const t3 = t * 3;
      const a = orig[t3];
      const b = orig[t3 + 1];
      const c = orig[t3 + 2];
      const a3 = a * 3;
      const b3 = b * 3;
      const c3 = c * 3;
      const d0 =
        (curr[b3] - curr[a3]) ** 2 +
        (curr[b3 + 1] - curr[a3 + 1]) ** 2 +
        (curr[b3 + 2] - curr[a3 + 2]) ** 2;
      const d1 =
        (curr[c3] - curr[b3]) ** 2 +
        (curr[c3 + 1] - curr[b3 + 1]) ** 2 +
        (curr[c3 + 2] - curr[b3 + 2]) ** 2;
      const d2 =
        (curr[a3] - curr[c3]) ** 2 +
        (curr[a3 + 1] - curr[c3 + 1]) ** 2 +
        (curr[a3 + 2] - curr[c3 + 2]) ** 2;
      if (d0 > tearThresh2 || d1 > tearThresh2 || d2 > tearThresh2) {
        sim.tornMask[t] = 1;
        sim.tearCount++;
        sim.hasTorn = true;
        tornVert[a] = 1;
        tornVert[b] = 1;
        tornVert[c] = 1;
        live[t3] = a;
        live[t3 + 1] = a;
        live[t3 + 2] = a;
        stretchArr[a] = 2.2;
        stretchArr[b] = 2.2;
        stretchArr[c] = 2.2;
        borderArr[a] = 1.0;
        borderArr[b] = 1.0;
        borderArr[c] = 1.0;
        idxDirty = true;
        borderDirty = true;
      }
    }

    const posAttr = sim.mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
    (posAttr.array as Float32Array).set(curr);
    posAttr.needsUpdate = true;
    sim.stretchAttr.needsUpdate = true;
    if (borderDirty) sim.borderAttr.needsUpdate = true;

    // Recompute normals so refracted starfield & Normal.Y hexagon glow react live to folds!
    if ((sim.normalTick++ & 1) === 0 || idxDirty) {
      sim.mesh.geometry.computeVertexNormals();
    }

    if (idxDirty) {
      const idxAttr = sim.mesh.geometry.getIndex();
      if (idxAttr) {
        (idxAttr.array as Uint16Array | Uint32Array).set(live);
        idxAttr.needsUpdate = true;
      }
    }
    return true;
  }

  update(deltaSeconds: number, animTime?: number): boolean {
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

    if (this.clothSimPlaying && this.boundCloths.length > 0) {
      for (const sim of this.boundCloths) {
        if (this.stepClothSim(sim, dt, animTime)) moved = true;
      }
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
