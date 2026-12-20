/**
 * @module controls/OrbitController
 * Ergonomic `OrbitControls` wrapper with bounding-box auto-framing and on-demand render wakeups.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

export class OrbitController {
  public readonly controls: OrbitControls;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly onChangeCb?: () => void;

  constructor(
    camera: THREE.PerspectiveCamera,
    domElement: HTMLElement,
    onChange?: () => void,
  ) {
    this.camera = camera;
    this.onChangeCb = onChange;
    this.controls = new OrbitControls(camera, domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.maxDistance = 1000;
    if (onChange) {
      this.controls.addEventListener('change', onChange);
    }
  }

  get enabled(): boolean {
    return this.controls.enabled;
  }

  setEnabled(enabled: boolean): void {
    this.controls.enabled = enabled;
  }

  /** Automatically positions the orbit camera to frame `target`'s world bounding box (optionally expanded with deferred streaming AABBs). */
  frameObject(target: THREE.Object3D, extraBounds?: THREE.Box3): THREE.Box3 {
    target.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(target);
    if (extraBounds && !extraBounds.isEmpty()) {
      box.union(extraBounds);
    }
    if (box.isEmpty()) return box;

    const center = new THREE.Vector3();
    const size = new THREE.Vector3();
    box.getCenter(center);
    box.getSize(size);

    const maxDim = Math.max(size.x, size.y, size.z, 0.5);
    const fovRad = THREE.MathUtils.degToRad(this.camera.fov);
    const dist = (maxDim * 0.72) / Math.tan(fovRad / 2);

    this.camera.position.set(
      center.x - dist * 0.66,
      center.y + dist * 0.42,
      center.z + dist * 0.72,
    );
    this.camera.near = Math.max(0.01, dist / 500);
    this.camera.far = Math.max(1000, dist * 40);
    this.camera.updateProjectionMatrix();

    this.controls.maxDistance = Math.max(1000, dist * 12);
    this.controls.target.copy(center);
    this.controls.update();
    this.onChangeCb?.();
    return box;
  }

  /**
   * Aligns the interactive orbit camera to match a Blender camera's exact world view
   * (including pulling back cleanly for Orthographic diorama cameras so the full subject
   * fits inside the perspective orbit frustum).
   */
  alignToCamera(sourceCamera: THREE.Camera, sceneBounds?: THREE.Box3): void {
    sourceCamera.updateMatrixWorld(true);
    const worldPos = new THREE.Vector3();
    const worldQuat = new THREE.Quaternion();
    const worldScale = new THREE.Vector3();
    sourceCamera.matrixWorld.decompose(worldPos, worldQuat, worldScale);

    const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(worldQuat).normalize();
    let pivotDist = 6.0;
    let sceneCenter = new THREE.Vector3();
    let sceneRadius = 2.0;
    const hasBounds = Boolean(sceneBounds && !sceneBounds.isEmpty());
    if (hasBounds && sceneBounds) {
      sceneBounds.getCenter(sceneCenter);
      const size = sceneBounds.getSize(new THREE.Vector3());
      sceneRadius = Math.max(0.5, size.length() * 0.5);
      const proj = sceneCenter.clone().sub(worldPos).dot(forward);
      pivotDist = proj > 0.2 ? Math.min(proj, sceneRadius * 4.0) : Math.max(2.0, sceneRadius);
    }

    if (sourceCamera instanceof THREE.OrthographicCamera) {
      // Match Blender orthographic camera framing cleanly in interactive perspective orbit mode
      const orthoSpan = Math.max(
        0.5,
        Math.abs(sourceCamera.right - sourceCamera.left),
        Math.abs(sourceCamera.top - sourceCamera.bottom),
      );
      this.camera.fov = 38;
      const fovRad = THREE.MathUtils.degToRad(this.camera.fov);
      const targetPt = hasBounds
        ? sceneCenter.clone()
        : worldPos.clone().addScaledVector(forward, pivotDist);
      const neededDist = Math.max(pivotDist, (orthoSpan * 0.65) / Math.tan(fovRad / 2));
      this.camera.position.copy(targetPt).addScaledVector(forward, -neededDist);
      this.camera.near = Math.max(0.01, neededDist / 500);
      this.camera.far = Math.max(1000, sourceCamera.far, neededDist * 40);
      this.camera.updateProjectionMatrix();
      this.controls.maxDistance = Math.max(1000, neededDist * 15);
      this.controls.target.copy(targetPt);
    } else if (sourceCamera instanceof THREE.PerspectiveCamera) {
      // Preserve Blender lens framing cleanly (even telephoto 200mm cameras!)
      this.camera.fov = Math.max(6, Math.min(85, sourceCamera.fov));
      this.camera.position.copy(worldPos);
      this.camera.near = Math.max(0.01, sourceCamera.near);
      this.camera.far = Math.max(1000, sourceCamera.far, pivotDist * 40);
      this.camera.updateProjectionMatrix();
      this.controls.maxDistance = Math.max(1000, pivotDist * 15);
      this.controls.target.copy(worldPos).addScaledVector(forward, pivotDist);
    } else {
      this.camera.position.copy(worldPos);
      this.controls.target.copy(worldPos).addScaledVector(forward, pivotDist);
    }

    this.controls.update();
    this.onChangeCb?.();
  }

  update(): boolean {
    if (!this.controls.enabled) return false;
    return this.controls.update();
  }

  dispose(): void {
    if (this.onChangeCb) {
      this.controls.removeEventListener('change', this.onChangeCb);
    }
    this.controls.dispose();
  }
}
