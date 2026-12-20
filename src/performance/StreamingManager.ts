/**
 * @module performance/StreamingManager
 * View-dependent frustum streaming & time-sliced GPU hydration controller.
 *
 * Ensures massive `.blend` scenes (1M–5M+ triangles, dozens of 4K/8K textures)
 * render smoothly with zero startup freeze by:
 * 1. Registering static mesh nodes as lightweight AABB proxy anchors.
 * 2. Testing world bounding boxes against the active `THREE.Camera` frustum every frame.
 * 3. Prioritizing in-frustum meshes sorted by screen-space coverage / distance.
 * 4. Hydrating geometry (with automatic `MeshSimplifier` / `THREE.LOD` downscaling) and
 *    decoding materials strictly within `uploadBudgetMs` per frame ("load only what is seen").
 * 5. Dynamically culling off-screen heavy groups & updating `THREE.LOD` tiers every frame.
 */
import * as THREE from 'three';
import type {
  ParsedImage,
  ParsedMaterial,
  ParsedMesh,
  ParsedSceneNode,
  PerformanceSettings,
} from '../core/types.js';
import type { GeometryOptimizer } from '../three/GeometryOptimizer.js';
import type { MaterialBuilder } from '../three/MaterialBuilder.js';
import { buildAdaptiveMeshOrLod } from '../three/MeshSimplifier.js';
import type { ResourceTracker } from './disposal.js';

export interface StreamMeshDescriptor {
  node: ParsedSceneNode;
  anchor: THREE.Group;
  meshData: ParsedMesh;
  localBox: THREE.Box3;
}

export interface StreamingStats {
  hydratedMeshes: number;
  totalStreamMeshes: number;
  culledStreamMeshes: number;
  pendingStreamMeshes: number;
}

interface StreamEntry {
  desc: StreamMeshDescriptor;
  worldBox: THREE.Box3;
  worldCenter: THREE.Vector3;
  worldRadius: number;
  state: 'pending' | 'hydrating' | 'hydrated';
  worldBoxDirty: boolean;
  lods: THREE.LOD[];
  meshes: THREE.Mesh[];
}

export interface StreamingManagerOptions {
  geomOpt: GeometryOptimizer;
  matBuilder: MaterialBuilder;
  materialsById: Map<number, ParsedMaterial>;
  imagesById: Map<number, ParsedImage>;
  tracker: ResourceTracker;
  sceneTriangleCount: number;
  onMeshHydrated?: (mesh: THREE.Mesh) => void;
  onRequestRender?: () => void;
}

export class StreamingManager {
  private readonly entries: StreamEntry[] = [];
  private readonly geomOpt: GeometryOptimizer;
  private readonly matBuilder: MaterialBuilder;
  private readonly materialsById: Map<number, ParsedMaterial>;
  private readonly imagesById: Map<number, ParsedImage>;
  private readonly tracker: ResourceTracker;
  private readonly sceneTriangleCount: number;
  private readonly onMeshHydrated?: (mesh: THREE.Mesh) => void;
  private readonly onRequestRender?: () => void;

  private readonly frustum = new THREE.Frustum();
  private readonly projScreenMatrix = new THREE.Matrix4();
  private readonly camPos = new THREE.Vector3();

  private hydratedCount = 0;
  private culledCount = 0;
  private shadowsEnabled = true;
  private disposed = false;

  constructor(options: StreamingManagerOptions) {
    this.geomOpt = options.geomOpt;
    this.matBuilder = options.matBuilder;
    this.materialsById = options.materialsById;
    this.imagesById = options.imagesById;
    this.tracker = options.tracker;
    this.sceneTriangleCount = Math.max(1, options.sceneTriangleCount);
    this.onMeshHydrated = options.onMeshHydrated;
    this.onRequestRender = options.onRequestRender;
  }

  /** Registers a deferred static mesh anchor for frustum-prioritized GPU streaming. */
  register(desc: StreamMeshDescriptor): void {
    this.entries.push({
      desc,
      worldBox: desc.localBox.clone(),
      worldCenter: new THREE.Vector3(),
      worldRadius: 1,
      state: 'pending',
      worldBoxDirty: true,
      lods: [],
      meshes: [],
    });
  }

  get totalCount(): number {
    return this.entries.length;
  }

  getStats(): StreamingStats {
    return {
      hydratedMeshes: this.hydratedCount,
      totalStreamMeshes: this.entries.length,
      culledStreamMeshes: this.culledCount,
      pendingStreamMeshes: Math.max(0, this.entries.length - this.hydratedCount),
    };
  }

  setShadowsEnabled(enabled: boolean): void {
    this.shadowsEnabled = enabled;
  }

  /**
   * Expands `targetBox` with all registered deferred world bounding boxes so
   * `frameScene()` frames the complete scene accurately on frame 0 before GPU hydration.
   */
  expandBounds(targetBox: THREE.Box3): void {
    for (const entry of this.entries) {
      this.refreshWorldBounds(entry);
      if (!entry.worldBox.isEmpty()) {
        targetBox.union(entry.worldBox);
      }
    }
  }

  /**
   * Runs per-frame view-dependent frustum culling, screen-priority GPU hydration
   * bounded by `settings.uploadBudgetMs`, and `THREE.LOD` level updates.
   * Returns `true` if any new meshes were hydrated during this tick.
   */
  update(camera: THREE.Camera, settings: PerformanceSettings): boolean {
    if (this.disposed || this.entries.length === 0) return false;

    camera.updateMatrixWorld();
    this.projScreenMatrix.multiplyMatrices(
      camera.projectionMatrix,
      camera.matrixWorldInverse,
    );
    this.frustum.setFromProjectionMatrix(this.projScreenMatrix);
    camera.getWorldPosition(this.camPos);

    const frustumStream = settings.frustumStreaming;
    const candidates: Array<{ entry: StreamEntry; score: number }> = [];
    let culled = 0;

    for (let i = 0; i < this.entries.length; i++) {
      const entry = this.entries[i];
      if (entry.worldBoxDirty) {
        this.refreshWorldBounds(entry);
      }

      const inFrustum =
        !frustumStream ||
        entry.worldBox.isEmpty() ||
        this.frustum.intersectsBox(entry.worldBox);

      if (entry.state === 'hydrated') {
        if (frustumStream) {
          entry.desc.anchor.visible = inFrustum;
          if (!inFrustum) culled++;
        } else {
          entry.desc.anchor.visible = true;
        }
        if (inFrustum && entry.lods.length > 0) {
          for (let li = 0; li < entry.lods.length; li++) {
            entry.lods[li].update(camera);
          }
        }
      } else if (entry.state === 'pending') {
        if (!inFrustum) {
          culled++;
          continue;
        }
        // Score by projected angular size (big / close objects hydrate first!)
        const dist = Math.max(0.1, this.camPos.distanceTo(entry.worldCenter));
        const score = entry.worldRadius / dist;
        candidates.push({ entry, score });
      }
    }

    this.culledCount = culled;

    if (candidates.length === 0) return false;

    // Highest screen coverage first
    candidates.sort((a, b) => b.score - a.score);

    const budgetMs = settings.lazyLoad ? Math.max(2, settings.uploadBudgetMs) : 1000;
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const sceneScale =
      this.sceneTriangleCount > settings.maxTriangles
        ? Math.max(0.12, Math.min(1.0, settings.maxTriangles / this.sceneTriangleCount))
        : 1.0;

    let hydratedAny = false;
    for (let i = 0; i < candidates.length; i++) {
      const entry = candidates[i].entry;
      this.hydrateEntry(entry, settings, sceneScale);
      hydratedAny = true;

      // Always hydrate at least 1 mesh per frame so progress never stalls
      const elapsed = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
      if (elapsed >= budgetMs) break;
    }

    return hydratedAny;
  }

  /** Forces immediate synchronous geometry hydration of all pending entries (e.g. when disabling lazyLoad). */
  hydrateAll(settings: PerformanceSettings): void {
    const sceneScale =
      this.sceneTriangleCount > settings.maxTriangles
        ? Math.max(0.12, Math.min(1.0, settings.maxTriangles / this.sceneTriangleCount))
        : 1.0;
    for (const entry of this.entries) {
      if (entry.state === 'pending') {
        this.hydrateEntry(entry, settings, sceneScale);
      } else {
        entry.desc.anchor.visible = true;
      }
    }
    this.culledCount = 0;
  }

  private refreshWorldBounds(entry: StreamEntry): void {
    entry.desc.anchor.updateMatrixWorld(true);
    if (!entry.desc.localBox.isEmpty()) {
      entry.worldBox.copy(entry.desc.localBox).applyMatrix4(entry.desc.anchor.matrixWorld);
      entry.worldBox.getCenter(entry.worldCenter);
      const size = entry.worldBox.getSize(new THREE.Vector3());
      entry.worldRadius = Math.max(0.05, size.length() * 0.5);
    } else {
      entry.worldBox.makeEmpty();
      entry.desc.anchor.getWorldPosition(entry.worldCenter);
      entry.worldRadius = 0.5;
    }
    entry.worldBoxDirty = false;
  }

  private hydrateEntry(
    entry: StreamEntry,
    settings: PerformanceSettings,
    sceneTriangleScale: number,
  ): void {
    entry.state = 'hydrating';
    const { node, anchor, meshData } = entry.desc;
    const builtPrims = this.geomOpt.getOrBuildMesh(meshData);
    const castShadow = this.shadowsEnabled && settings.shadowQuality !== 'off';

    // Attach immediately with synchronous placeholder / cached material, then upgrade textures async
    const placeholderMat = this.matBuilder.getDefaultMaterial();

    const createdNodes: Array<{
      container: THREE.Mesh | THREE.LOD;
      matId: number | null;
    }> = [];

    for (let pi = 0; pi < builtPrims.length; pi++) {
      const bp = builtPrims[pi];
      const matId =
        node.materialIds[bp.materialSlot] ?? meshData.materialIds[bp.materialSlot] ?? null;
      const syncMat = this.matBuilder.getCachedMaterial(matId);
      const initialMat = syncMat ?? placeholderMat;

      const meshOrLod = buildAdaptiveMeshOrLod(bp.geometry, initialMat, {
        lodBias: settings.lodBias,
        sceneTriangleScale,
        enableMultiLevelLod: true,
        castShadow,
        receiveShadow: castShadow,
        name: builtPrims.length === 1 ? node.name : `${node.name}_prim${pi}`,
        tracker: this.tracker,
      });

      if (bp.morphTargetNames.length > 0 && meshOrLod instanceof THREE.Mesh) {
        meshOrLod.updateMorphTargets();
        meshOrLod.morphTargetInfluences = [...bp.morphTargetDefaults];
        meshOrLod.morphTargetDictionary = Object.fromEntries(
          bp.morphTargetNames.map((n, idx) => [n, idx]),
        );
      }

      if (meshOrLod instanceof THREE.LOD) {
        entry.lods.push(meshOrLod);
        meshOrLod.traverse((child) => {
          if (child instanceof THREE.Mesh) {
            entry.meshes.push(child);
            if (syncMat) this.onMeshHydrated?.(child);
          }
        });
      } else {
        entry.meshes.push(meshOrLod);
        if (syncMat) this.onMeshHydrated?.(meshOrLod);
      }

      anchor.add(meshOrLod);
      if (!syncMat) {
        createdNodes.push({ container: meshOrLod, matId });
      }
    }

    entry.state = 'hydrated';
    entry.desc.anchor.visible = true;
    this.hydratedCount++;

    // Hydrate real PBR / Procedural / Packed-Texture material asynchronously without blocking frame!
    for (const item of createdNodes) {
      this.matBuilder
        .getOrBuildMaterial(item.matId, this.materialsById, this.imagesById)
        .then((realMat) => {
          if (this.disposed) return;
          if (item.container instanceof THREE.LOD) {
            item.container.traverse((child) => {
              if (child instanceof THREE.Mesh) {
                child.material = realMat;
                if (realMat.transparent || meshData.triangleCount > 150_000) {
                  child.castShadow = false;
                }
                this.onMeshHydrated?.(child);
              }
            });
          } else {
            item.container.material = realMat;
            if (realMat.transparent || meshData.triangleCount > 150_000) {
              item.container.castShadow = false;
            }
            this.onMeshHydrated?.(item.container);
          }
          this.onRequestRender?.();
        })
        .catch(() => {
          // Keep safe placeholder material on texture decode error
        });
    }
  }

  dispose(): void {
    this.disposed = true;
    this.entries.length = 0;
    this.hydratedCount = 0;
    this.culledCount = 0;
  }
}
