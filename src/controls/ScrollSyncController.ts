/**
 * @module controls/ScrollSyncController
 * Connects scroll progress `[0..1]` cleanly to Blender animations, Blender Curve camera rails,
 * multi-camera keyframe interpolation, `FOLLOW_PATH` constraints, and range triggers.
 */
import * as THREE from 'three';
import type { AnimationController } from './AnimationController.js';
import { samplePolyline, type ConstraintSolver } from './ConstraintSolver.js';

export interface ScrollTriggerRange {
  id: string;
  start: number;
  end: number;
  onEnter?: (progress: number) => void;
  onProgress?: (localProgress: number, globalProgress: number) => void;
  onLeave?: (progress: number) => void;
}

export interface CameraKeyframe {
  progress: number;
  camera: THREE.PerspectiveCamera;
}

export interface ScrollSyncOptions {
  target?: Window | HTMLElement | null;
  damping?: number;
  animationController?: AnimationController | null;
  camera?: THREE.PerspectiveCamera | null;
  cameraPath?: THREE.Vector3[] | null;
  cameraPathClosed?: boolean;
  lookAtTarget?: THREE.Vector3 | THREE.Object3D | null;
  cameraKeyframes?: CameraKeyframe[];
  constraintSolver?: ConstraintSolver | null;
  followPathConstraint?: string | null;
  triggers?: ScrollTriggerRange[];
  onProgressChange?: (progress: number) => void;
}

interface InternalTrigger extends ScrollTriggerRange {
  active: boolean;
}

export class ScrollSyncController {
  public targetProgress = 0;
  public currentProgress = 0;
  public damping: number;
  public enabled = true;

  private targetEl: Window | HTMLElement | null;
  private animCtrl: AnimationController | null;
  private camera: THREE.PerspectiveCamera | null;
  private cameraPath: THREE.Vector3[] | null;
  private cameraPathClosed: boolean;
  private lookAtTarget: THREE.Vector3 | THREE.Object3D | null;
  private cameraKeyframes: CameraKeyframe[];
  private constraintSolver: ConstraintSolver | null;
  private followPathConstraint: string | null;
  private onProgressChange?: (progress: number) => void;
  private triggers: InternalTrigger[] = [];
  private attached = false;

  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpTan = new THREE.Vector3();
  private readonly tmpLook = new THREE.Vector3();
  private readonly tmpPosA = new THREE.Vector3();
  private readonly tmpPosB = new THREE.Vector3();
  private readonly tmpQuatA = new THREE.Quaternion();
  private readonly tmpQuatB = new THREE.Quaternion();
  private readonly handleScrollBound: () => void;

  constructor(options: ScrollSyncOptions = {}) {
    this.targetEl = options.target ?? null;
    this.damping = options.damping ?? 8;
    this.animCtrl = options.animationController ?? null;
    this.camera = options.camera ?? null;
    this.cameraPath = options.cameraPath ?? null;
    this.cameraPathClosed = options.cameraPathClosed ?? false;
    this.lookAtTarget = options.lookAtTarget ?? null;
    this.cameraKeyframes = [...(options.cameraKeyframes ?? [])].sort(
      (a, b) => a.progress - b.progress,
    );
    this.constraintSolver = options.constraintSolver ?? null;
    this.followPathConstraint = options.followPathConstraint ?? null;
    this.onProgressChange = options.onProgressChange;

    if (options.triggers) {
      for (const t of options.triggers) this.addTrigger(t);
    }
    this.handleScrollBound = () => this.readScrollFromDom();
  }

  addTrigger(trigger: ScrollTriggerRange): this {
    this.triggers.push({ ...trigger, active: false });
    return this;
  }

  removeTrigger(id: string): void {
    this.triggers = this.triggers.filter((t) => t.id !== id);
  }

  attach(target?: Window | HTMLElement): this {
    if (this.attached) this.detach();
    const el = target ?? this.targetEl ?? (typeof window !== 'undefined' ? window : null);
    if (!el) return this;
    this.targetEl = el;
    el.addEventListener('scroll', this.handleScrollBound, { passive: true });
    this.attached = true;
    this.readScrollFromDom();
    return this;
  }

  detach(): void {
    if (!this.attached || !this.targetEl) return;
    this.targetEl.removeEventListener('scroll', this.handleScrollBound);
    this.attached = false;
  }

  setProgress(progress: number, immediate = false): void {
    const clamped = Math.max(0, Math.min(1, progress));
    this.targetProgress = clamped;
    if (immediate) {
      this.currentProgress = clamped;
      this.applyProgress(clamped);
    }
  }

  readScrollFromDom(): number {
    if (!this.targetEl) return this.targetProgress;
    let scrollTop = 0;
    let maxScroll = 1;
    if (typeof window !== 'undefined' && this.targetEl === window) {
      const docEl = document.documentElement;
      scrollTop = window.scrollY || docEl.scrollTop || 0;
      maxScroll = Math.max(1, docEl.scrollHeight - window.innerHeight);
    } else if ('scrollTop' in this.targetEl) {
      scrollTop = this.targetEl.scrollTop;
      maxScroll = Math.max(1, this.targetEl.scrollHeight - this.targetEl.clientHeight);
    }
    const p = Math.max(0, Math.min(1, scrollTop / maxScroll));
    this.targetProgress = p;
    this.onProgressChange?.(p);
    return p;
  }

  update(deltaSeconds: number): boolean {
    if (!this.enabled) return false;
    const prev = this.currentProgress;
    const dt = Math.max(0, Math.min(0.1, deltaSeconds));
    if (this.damping <= 0 || dt === 0) {
      this.currentProgress = this.targetProgress;
    } else {
      const alpha = 1 - Math.exp(-this.damping * dt);
      this.currentProgress += (this.targetProgress - this.currentProgress) * alpha;
      if (Math.abs(this.targetProgress - this.currentProgress) < 1e-5) {
        this.currentProgress = this.targetProgress;
      }
    }
    const changed = Math.abs(this.currentProgress - prev) > 1e-6;
    if (changed) this.applyProgress(this.currentProgress);
    return changed;
  }

  private applyProgress(p: number): void {
    if (this.animCtrl && this.animCtrl.clipCount > 0) {
      this.animCtrl.setNormalizedTime(p);
    }

    if (this.camera && this.cameraPath && this.cameraPath.length >= 2) {
      samplePolyline(this.cameraPath, p, this.cameraPathClosed, this.tmpPos, this.tmpTan);
      this.camera.position.copy(this.tmpPos);
      if (this.lookAtTarget) {
        if (this.lookAtTarget instanceof THREE.Vector3) this.tmpLook.copy(this.lookAtTarget);
        else this.lookAtTarget.getWorldPosition(this.tmpLook);
        this.camera.lookAt(this.tmpLook);
      } else {
        this.tmpLook.copy(this.tmpPos).add(this.tmpTan);
        this.camera.lookAt(this.tmpLook);
      }
    } else if (this.camera && this.cameraKeyframes.length >= 2) {
      const kfs = this.cameraKeyframes;
      let a = kfs[0];
      let b = kfs[kfs.length - 1];
      let alpha = 0;
      if (p <= kfs[0].progress) a = b = kfs[0];
      else if (p >= kfs[kfs.length - 1].progress) a = b = kfs[kfs.length - 1];
      else {
        for (let i = 0; i < kfs.length - 1; i++) {
          if (p >= kfs[i].progress && p <= kfs[i + 1].progress) {
            a = kfs[i];
            b = kfs[i + 1];
            const span = b.progress - a.progress;
            alpha = span > 0 ? (p - a.progress) / span : 0;
            break;
          }
        }
      }
      a.camera.getWorldPosition(this.tmpPosA);
      b.camera.getWorldPosition(this.tmpPosB);
      a.camera.getWorldQuaternion(this.tmpQuatA);
      b.camera.getWorldQuaternion(this.tmpQuatB);

      this.camera.position.lerpVectors(this.tmpPosA, this.tmpPosB, alpha);
      this.camera.quaternion.slerpQuaternions(this.tmpQuatA, this.tmpQuatB, alpha);
      this.camera.fov = THREE.MathUtils.lerp(a.camera.fov, b.camera.fov, alpha);
      this.camera.updateProjectionMatrix();
    }

    if (this.constraintSolver && this.followPathConstraint) {
      this.constraintSolver.setFollowPathFactor(this.followPathConstraint, p);
    }

    this.onProgressChange?.(p);

    for (const trig of this.triggers) {
      const inside = p >= trig.start && p <= trig.end;
      if (inside && !trig.active) {
        trig.active = true;
        trig.onEnter?.(p);
      }
      if (inside) {
        const span = Math.max(1e-6, trig.end - trig.start);
        trig.onProgress?.(Math.max(0, Math.min(1, (p - trig.start) / span)), p);
      } else if (trig.active) {
        trig.active = false;
        trig.onLeave?.(p);
      }
    }
  }

  dispose(): void {
    this.detach();
    this.triggers = [];
  }
}
