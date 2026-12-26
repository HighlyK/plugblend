/**
 * @module controls/ConstraintSolver
 * Real-time pure-TS Three.js solver for Blender Object & Pose Bone constraints
 * (`TRACK_TO`, `DAMPED_TRACK`, `LOCKED_TRACK`, `COPY_LOCATION`, `COPY_ROTATION`,
 * `COPY_SCALE`, `MAINTAIN_VOLUME`, `FOLLOW_PATH`, and CCD `IK`).
 */
import * as THREE from 'three';
import type { SerializedConstraint } from '../core/types.js';

export function findObjectByBlendName(root: THREE.Object3D, name: string): THREE.Object3D | null {
  const direct = root.getObjectByName(name);
  if (direct) return direct;
  const sanitized = THREE.PropertyBinding.sanitizeNodeName(name);
  if (sanitized !== name) {
    const bySanitized = root.getObjectByName(sanitized);
    if (bySanitized) return bySanitized;
  }
  let found: THREE.Object3D | null = null;
  root.traverse((obj) => {
    if (!found && (obj.userData?.name === name || obj.name === name)) found = obj;
  });
  return found;
}

export function samplePolyline(
  points: THREE.Vector3[],
  tInput: number,
  closed: boolean,
  outPos: THREE.Vector3,
  outTangent: THREE.Vector3,
): void {
  const n = points.length;
  if (n === 0) {
    outPos.set(0, 0, 0);
    outTangent.set(0, 0, -1);
    return;
  }
  if (n === 1) {
    outPos.copy(points[0]);
    outTangent.set(0, 0, -1);
    return;
  }

  const t = closed ? ((tInput % 1) + 1) % 1 : Math.max(0, Math.min(1, tInput));
  const segCount = closed ? n : n - 1;
  const f = t * segCount;
  const i0 = Math.min(segCount - 1, Math.floor(f));
  const i1 = (i0 + 1) % n;
  const frac = f - i0;

  outPos.lerpVectors(points[i0], points[i1], frac);
  outTangent.subVectors(points[i1], points[i0]);
  if (outTangent.lengthSq() < 1e-10) outTangent.set(0, 0, -1);
  else outTangent.normalize();
}

function localAxisToThreeVec(
  axis: string | undefined,
  isZUpSimilarityNode: boolean,
  fallback: THREE.Vector3,
): THREE.Vector3 {
  if (isZUpSimilarityNode) {
    switch (axis) {
      case 'X': return new THREE.Vector3(1, 0, 0);
      case '-X': return new THREE.Vector3(-1, 0, 0);
      case 'Y': return new THREE.Vector3(0, 0, -1);
      case '-Y': return new THREE.Vector3(0, 0, 1);
      case 'Z': return new THREE.Vector3(0, 1, 0);
      case '-Z': return new THREE.Vector3(0, -1, 0);
      default: return fallback.clone();
    }
  }
  switch (axis) {
    case 'X': return new THREE.Vector3(1, 0, 0);
    case '-X': return new THREE.Vector3(-1, 0, 0);
    case 'Y': return new THREE.Vector3(0, 1, 0);
    case '-Y': return new THREE.Vector3(0, -1, 0);
    case 'Z': return new THREE.Vector3(0, 0, 1);
    case '-Z': return new THREE.Vector3(0, 0, -1);
    default: return fallback.clone();
  }
}

interface BoundConstraint {
  ir: SerializedConstraint;
  owner: THREE.Object3D;
  target: THREE.Object3D | null;
  curvePoints: THREE.Vector3[] | null;
  closedCurve: boolean;
  initialLocalPos: THREE.Vector3;
  followPathFactorOverride: number | null;
}

export class ConstraintSolver {
  public enabled = true;
  private bound: BoundConstraint[] = [];
  private readonly root: THREE.Object3D;

  private readonly vA = new THREE.Vector3();
  private readonly vB = new THREE.Vector3();
  private readonly vC = new THREE.Vector3();
  private readonly vD = new THREE.Vector3();
  private readonly qA = new THREE.Quaternion();
  private readonly qB = new THREE.Quaternion();
  private readonly qC = new THREE.Quaternion();
  private readonly mA = new THREE.Matrix4();
  private readonly eA = new THREE.Euler();
  private readonly eB = new THREE.Euler();

  constructor(
    root: THREE.Object3D,
    constraints: SerializedConstraint[],
    curvePaths: Map<string, { points: THREE.Vector3[]; closed: boolean }> = new Map(),
  ) {
    this.root = root;
    // Complex CloudRig / Rigify character rigs carry hundreds to thousands of local/pose-space,
    // Action, and driver-gated bone constraints whose rest pose is already baked into `arm_mat`.
    // Running world-space object constraint solvers across massive pose rigs both distorts rest
    // limbs and stalls the frame loop; bind pose-bone constraints only for lightweight rigs (<= 32).
    const boneConstraintCount = constraints.filter((c) => c.enabled && c.ownerType === 'bone').length;
    const skipHeavyRigBoneConstraints = boneConstraintCount > 32;

    for (const ir of constraints) {
      if (!ir.enabled) continue;
      if (skipHeavyRigBoneConstraints && ir.ownerType === 'bone') continue;
      const owner =
        ir.ownerType === 'bone' && ir.ownerBoneName
          ? findObjectByBlendName(root, ir.ownerObjectName)?.getObjectByName(ir.ownerBoneName) ??
            findObjectByBlendName(root, ir.ownerBoneName)
          : findObjectByBlendName(root, ir.ownerObjectName);
      if (!owner) continue;

      let target: THREE.Object3D | null = null;
      if (ir.subtarget && ir.targetObjectName) {
        target = findObjectByBlendName(root, ir.targetObjectName)?.getObjectByName(ir.subtarget) ?? null;
      }
      if (!target && ir.subtarget) target = findObjectByBlendName(root, ir.subtarget);
      if (!target && ir.targetObjectName) target = findObjectByBlendName(root, ir.targetObjectName);

      const curveEntry = ir.targetObjectName ? curvePaths.get(ir.targetObjectName) : undefined;
      this.bound.push({
        ir,
        owner,
        target,
        curvePoints: curveEntry?.points ?? null,
        closedCurve: curveEntry?.closed ?? false,
        initialLocalPos: owner.position.clone(),
        followPathFactorOverride: null,
      });
    }
  }

  get activeCount(): number {
    return this.bound.length;
  }

  getConstraints(): SerializedConstraint[] {
    return this.bound.map((b) => b.ir);
  }

  setEnabled(value: boolean): void {
    this.enabled = value;
  }

  setFollowPathFactor(nameOrOwner: string, factor: number): boolean {
    let updated = false;
    for (const b of this.bound) {
      if (
        b.ir.type === 'FOLLOW_PATH' &&
        (b.ir.name === nameOrOwner || b.ir.ownerObjectName === nameOrOwner)
      ) {
        b.followPathFactorOverride = factor;
        updated = true;
      }
    }
    return updated;
  }

  update(): void {
    if (!this.enabled || this.bound.length === 0) return;
    this.root.updateMatrixWorld(true);

    for (const item of this.bound) {
      const { ir, owner, target } = item;
      const inf = Math.max(0, Math.min(1, ir.influence));
      if (inf <= 0) continue;

      switch (ir.type) {
        case 'TRACK_TO':
        case 'DAMPED_TRACK':
        case 'LOCKED_TRACK':
          if (target) this.solveTrackTo(owner, target, ir, inf);
          break;
        case 'COPY_LOCATION':
          if (target) this.solveCopyLocation(item, target, ir, inf);
          break;
        case 'COPY_ROTATION':
          if (target) this.solveCopyRotation(owner, target, ir, inf);
          break;
        case 'COPY_SCALE':
          if (target) owner.scale.lerp(target.scale, inf);
          break;
        case 'MAINTAIN_VOLUME':
          this.solveMaintainVolume(item, ir, inf);
          break;
        case 'FOLLOW_PATH':
          if (item.curvePoints && item.curvePoints.length >= 2) this.solveFollowPath(item, ir, inf);
          break;
        case 'IK':
          if (target) this.solveCcdIk(owner, target, ir, inf);
          break;
        case 'SPLINE_IK':
          if (item.curvePoints && item.curvePoints.length >= 2) this.solveSplineIk(item, ir, inf);
          break;
        default:
          break;
      }
      owner.updateMatrixWorld(true);
    }
  }

  private solveTrackTo(
    owner: THREE.Object3D,
    target: THREE.Object3D,
    ir: SerializedConstraint,
    influence: number,
  ): void {
    owner.getWorldPosition(this.vA);
    target.getWorldPosition(this.vB);
    this.vC.subVectors(this.vB, this.vA);
    if (this.vC.lengthSq() < 1e-10) return;

    this.mA.lookAt(this.vA, this.vB, new THREE.Vector3(0, 1, 0));
    this.qA.setFromRotationMatrix(this.mA);

    const bType = owner.userData?.blenderType as string | undefined;
    const isZUpSimilarityNode = Boolean(bType && bType !== 'CAMERA' && bType !== 'LIGHT');
    const trackLocal = localAxisToThreeVec(
      ir.trackAxis,
      isZUpSimilarityNode,
      new THREE.Vector3(0, 0, -1),
    );
    const negZ = new THREE.Vector3(0, 0, -1);
    if (trackLocal.dot(negZ) < 0.999) {
      this.qB.setFromUnitVectors(trackLocal, negZ);
      this.qA.multiply(this.qB);
    }

    if (owner.parent) {
      owner.parent.getWorldQuaternion(this.qC);
      this.qC.invert();
      this.qA.premultiply(this.qC);
    }

    if (influence >= 0.999) owner.quaternion.copy(this.qA);
    else owner.quaternion.slerp(this.qA, influence);
  }

  private solveCopyLocation(
    item: BoundConstraint,
    target: THREE.Object3D,
    ir: SerializedConstraint,
    influence: number,
  ): void {
    target.getWorldPosition(this.vA);
    if (item.owner.parent) item.owner.parent.worldToLocal(this.vA);

    const tx = (ir.invertX ? -this.vA.x : this.vA.x) + (ir.useOffset ? item.initialLocalPos.x : 0);
    const ty = (ir.invertZ ? -this.vA.y : this.vA.y) + (ir.useOffset ? item.initialLocalPos.y : 0);
    const tz = (ir.invertY ? -this.vA.z : this.vA.z) + (ir.useOffset ? item.initialLocalPos.z : 0);

    if (ir.useX ?? true) item.owner.position.x = THREE.MathUtils.lerp(item.owner.position.x, tx, influence);
    if (ir.useZ ?? true) item.owner.position.y = THREE.MathUtils.lerp(item.owner.position.y, ty, influence);
    if (ir.useY ?? true) item.owner.position.z = THREE.MathUtils.lerp(item.owner.position.z, tz, influence);
  }

  private solveCopyRotation(
    owner: THREE.Object3D,
    target: THREE.Object3D,
    ir: SerializedConstraint,
    influence: number,
  ): void {
    target.getWorldQuaternion(this.qA);
    if (owner.parent) {
      owner.parent.getWorldQuaternion(this.qC);
      this.qC.invert();
      this.qA.premultiply(this.qC);
    }

    const allAxes = (ir.useX ?? true) && (ir.useY ?? true) && (ir.useZ ?? true);
    const noInvert = !ir.invertX && !ir.invertY && !ir.invertZ;
    if (allAxes && noInvert) {
      owner.quaternion.slerp(this.qA, influence);
      return;
    }

    this.eA.setFromQuaternion(owner.quaternion, 'XYZ');
    this.eB.setFromQuaternion(this.qA, 'XYZ');
    if (ir.useX ?? true) this.eA.x = THREE.MathUtils.lerp(this.eA.x, ir.invertX ? -this.eB.x : this.eB.x, influence);
    if (ir.useZ ?? true) this.eA.y = THREE.MathUtils.lerp(this.eA.y, ir.invertZ ? -this.eB.y : this.eB.y, influence);
    if (ir.useY ?? true) this.eA.z = THREE.MathUtils.lerp(this.eA.z, ir.invertY ? -this.eB.z : this.eB.z, influence);
    owner.quaternion.setFromEuler(this.eA);
  }

  private solveMaintainVolume(
    item: BoundConstraint,
    ir: SerializedConstraint,
    influence: number,
  ): void {
    const vol = Math.max(0.01, ir.volume ?? 1.0);
    const s = item.owner.scale;
    const free = ir.freeAxis ?? 'Y';
    if (free === 'X') {
      const other = Math.sqrt(vol / Math.max(0.01, Math.abs(s.x)));
      s.y = THREE.MathUtils.lerp(s.y, other, influence);
      s.z = THREE.MathUtils.lerp(s.z, other, influence);
    } else if (free === 'Z') {
      const other = Math.sqrt(vol / Math.max(0.01, Math.abs(s.y)));
      s.x = THREE.MathUtils.lerp(s.x, other, influence);
      s.z = THREE.MathUtils.lerp(s.z, other, influence);
    } else {
      const other = Math.sqrt(vol / Math.max(0.01, Math.abs(s.z)));
      s.x = THREE.MathUtils.lerp(s.x, other, influence);
      s.y = THREE.MathUtils.lerp(s.y, other, influence);
    }
  }

  private solveFollowPath(
    item: BoundConstraint,
    ir: SerializedConstraint,
    influence: number,
  ): void {
    const pts = item.curvePoints!;
    const t = item.followPathFactorOverride ?? ir.offsetFactor ?? 0;
    samplePolyline(pts, t, item.closedCurve, this.vA, this.vB);

    const targetLocal = this.vC.copy(this.vA);
    if (item.owner.parent) item.owner.parent.worldToLocal(targetLocal);
    item.owner.position.lerp(targetLocal, influence);

    if (ir.followCurve) {
      this.vD.copy(this.vA).add(this.vB);
      this.mA.lookAt(this.vA, this.vD, new THREE.Vector3(0, 1, 0));
      this.qA.setFromRotationMatrix(this.mA);
      if (item.owner.parent) {
        item.owner.parent.getWorldQuaternion(this.qC);
        this.qC.invert();
        this.qA.premultiply(this.qC);
      }
      item.owner.quaternion.slerp(this.qA, influence);
    }
  }

  private solveCcdIk(
    effector: THREE.Object3D,
    target: THREE.Object3D,
    ir: SerializedConstraint,
    influence: number,
  ): void {
    const maxLinks = ir.chainLength && ir.chainLength > 0 ? ir.chainLength : 4;
    const chain: THREE.Object3D[] = [];
    let cursor: THREE.Object3D | null = effector.parent;
    while (cursor && chain.length < maxLinks) {
      chain.push(cursor);
      if (cursor === this.root) break;
      cursor = cursor.parent;
    }
    if (chain.length === 0) return;

    target.getWorldPosition(this.vD);
    const iters = Math.min(32, Math.max(1, ir.iterations ?? 16));
    const weight = Math.max(0.01, Math.min(1, (ir.weight ?? 1) * influence));

    for (let iter = 0; iter < iters; iter++) {
      effector.getWorldPosition(this.vA);
      if (this.vA.distanceToSquared(this.vD) < 1e-6) break;

      for (const link of chain) {
        link.getWorldPosition(this.vB);
        effector.getWorldPosition(this.vA);

        const toEff = this.vC.subVectors(this.vA, this.vB);
        const toTar = new THREE.Vector3().subVectors(this.vD, this.vB);
        if (toEff.lengthSq() < 1e-10 || toTar.lengthSq() < 1e-10) continue;

        toEff.normalize();
        toTar.normalize();
        if (toEff.dot(toTar) > 0.99999) continue;

        this.qA.setFromUnitVectors(toEff, toTar);
        link.getWorldQuaternion(this.qB);
        this.qB.premultiply(this.qA);
        if (link.parent) {
          link.parent.getWorldQuaternion(this.qC);
          this.qC.invert();
          this.qB.premultiply(this.qC);
        }
        link.quaternion.slerp(this.qB, weight);
        link.updateMatrixWorld(true);
      }
    }
  }

  private solveSplineIk(
    item: BoundConstraint,
    ir: SerializedConstraint,
    influence: number,
  ): void {
    const pts = item.curvePoints!;
    const chainLen = Math.max(1, ir.chainLength ?? 4);
    const chain: THREE.Object3D[] = [item.owner];
    let cur = item.owner.parent;
    while (cur && chain.length < chainLen && cur instanceof THREE.Bone) {
      chain.push(cur);
      cur = cur.parent;
    }
    chain.reverse(); // root-to-tip
    const n = chain.length;
    for (let i = 0; i < n; i++) {
      const bone = chain[i];
      const t0 = i / n;
      const t1 = (i + 1) / n;
      samplePolyline(pts, t0, item.closedCurve, this.vA, this.vB);
      samplePolyline(pts, t1, item.closedCurve, this.vC, this.vD);
      const localPos = this.vA.clone();
      if (bone.parent) bone.parent.worldToLocal(localPos);
      bone.position.lerp(localPos, influence);

      const dir = this.vC.clone().sub(this.vA);
      if (dir.lengthSq() > 1e-8) {
        dir.normalize();
        const boneY = new THREE.Vector3(0, 1, 0);
        this.qA.setFromUnitVectors(boneY, dir);
        if (bone.parent) {
          bone.parent.getWorldQuaternion(this.qC);
          this.qC.invert();
          this.qA.premultiply(this.qC);
        }
        bone.quaternion.slerp(this.qA, influence);
      }
      bone.updateMatrixWorld(true);
    }
  }
}
