/**
 * @module performance/disposal
 * Strict GPU & CPU resource registry ensuring zero memory leaks across SPA mount/unmount cycles.
 */
import * as THREE from 'three';

export interface Disposable {
  dispose: () => void;
}

/**
 * Tracks all allocated Three.js GPU objects (`BufferGeometry`, `Material`, `Texture`,
 * `WebGLRenderTarget`) plus custom teardown callbacks and releases them deterministically.
 */
export class ResourceTracker {
  private readonly geometries = new Set<THREE.BufferGeometry>();
  private readonly materials = new Set<THREE.Material>();
  private readonly textures = new Set<THREE.Texture>();
  private readonly renderTargets = new Set<THREE.WebGLRenderTarget>();
  private readonly callbacks = new Set<() => void>();

  trackGeometry<T extends THREE.BufferGeometry>(geom: T): T {
    this.geometries.add(geom);
    return geom;
  }

  trackMaterial<T extends THREE.Material>(mat: T): T {
    this.materials.add(mat);
    return mat;
  }

  trackTexture<T extends THREE.Texture>(tex: T): T {
    this.textures.add(tex);
    return tex;
  }

  trackRenderTarget<T extends THREE.WebGLRenderTarget>(rt: T): T {
    this.renderTargets.add(rt);
    return rt;
  }

  trackCallback(fn: () => void): void {
    this.callbacks.add(fn);
  }

  /** Recursively discovers and tracks all geometries, materials, and textures in an Object3D subtree. */
  trackObjectTree(root: THREE.Object3D): void {
    root.traverse((obj) => {
      if (obj instanceof THREE.Mesh || obj instanceof THREE.Line || obj instanceof THREE.Points) {
        if (obj.geometry) this.geometries.add(obj.geometry);
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const m of mats) {
          if (!m) continue;
          this.materials.add(m);
          for (const val of Object.values(m)) {
            if (val instanceof THREE.Texture) {
              this.textures.add(val);
            }
          }
        }
      }
      if (obj instanceof THREE.InstancedMesh) {
        this.callbacks.add(() => obj.dispose());
      }
    });
  }

  /** Releases every tracked GPU resource and callback cleanly. Safe to call multiple times. */
  disposeAll(): void {
    for (const fn of this.callbacks) {
      try {
        fn();
      } catch {
        // Ignore teardown errors during shutdown
      }
    }
    this.callbacks.clear();

    for (const tex of this.textures) {
      tex.dispose();
    }
    this.textures.clear();

    for (const mat of this.materials) {
      mat.dispose();
    }
    this.materials.clear();

    for (const geom of this.geometries) {
      geom.dispose();
    }
    this.geometries.clear();

    for (const rt of this.renderTargets) {
      rt.dispose();
    }
    this.renderTargets.clear();
  }

  get counts(): { geometries: number; materials: number; textures: number } {
    return {
      geometries: this.geometries.size,
      materials: this.materials.size,
      textures: this.textures.size,
    };
  }
}
