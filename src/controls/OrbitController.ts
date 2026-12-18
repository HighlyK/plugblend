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

  /** Automatically positions the orbit camera to frame `target`'s world bounding box. */
  frameObject(target: THREE.Object3D): THREE.Box3 {
    target.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(target);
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

    this.controls.target.copy(center);
    this.controls.update();
    this.onChangeCb?.();
    return box;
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
