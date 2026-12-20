/**
 * @module three/BlendLoader
 * Native Three.js `THREE.Loader` subclass (`plugblend/three`) that loads and parses
 * raw `.blend` files directly into standard `THREE.Group`, `THREE.Mesh`, `THREE.Camera`,
 * `THREE.Light`, and `THREE.AnimationClip` objects — with ZERO `.glb`/`.gltf` conversion
 * and off-main-thread Web Worker parsing.
 */
import * as THREE from 'three';
import { BlendWorkerParser } from '../core/BlendWorkerParser.js';
import type {
  BlendWorkerParserOptions,
  LoadProgressEvent,
  ParsedBlendScene,
} from '../core/types.js';
import { ResourceTracker } from '../performance/disposal.js';
import {
  buildThreeSceneFromParsed,
  type BuiltBlendScene,
  type SceneBuildOptions,
} from './SceneBuilder.js';

/** Result returned by `BlendLoader.load()`, `BlendLoader.loadAsync()`, and `BlendLoader.parse()`. */
export interface BlendLoadResult {
  /** Active Blender scene mounted as a standard `THREE.Group`. */
  scene: THREE.Group;
  /** Built scene descriptor & lookup maps. */
  built: BuiltBlendScene;
  /** All meshes (including `SkinnedMesh` and `InstancedMesh`) in the active scene. */
  meshes: THREE.Mesh[];
  /** Deduplicated PBR / procedural materials keyed by Blender material name. */
  materials: Map<string, THREE.Material>;
  /** All Three.js cameras extracted from the active Blender scene. */
  cameras: THREE.Camera[];
  /** Active camera configured in Blender, if any. */
  activeCamera: THREE.Camera | null;
  /** All Three.js lights extracted from the active Blender scene. */
  lights: THREE.Light[];
  /** Native `THREE.AnimationClip`s built from legacy & Slotted Action F-Curves. */
  animations: THREE.AnimationClip[];
  /** Complete engine-agnostic parsed `.blend` AST, header, warnings, and stats. */
  parsed: ParsedBlendScene;
  /** Whether binary parsing ran off-main-thread in a Web Worker. */
  usedWorker: boolean;
  /** Releases all GPU geometries, materials, textures, and InstancedMeshes created for this load. */
  dispose: () => void;
}

export interface ThreeBlendLoaderOptions extends BlendWorkerParserOptions, SceneBuildOptions {
  /** Optional rich PlugBlend stage-progress callback (alongside Three.js `ProgressEvent`). */
  onStageProgress?: (event: LoadProgressEvent) => void;
}

function toProgressEvent(ev: LoadProgressEvent): ProgressEvent {
  const total = ev.totalBytes ?? 100;
  const loaded = ev.loadedBytes ?? Math.round(ev.progress * total);
  if (typeof ProgressEvent !== 'undefined') {
    return new ProgressEvent('progress', {
      lengthComputable: total > 0,
      loaded,
      total,
    });
  }
  return {
    lengthComputable: total > 0,
    loaded,
    total,
  } as ProgressEvent;
}

/**
 * Three.js `Loader` subclass for native Blender (`.blend`) files.
 * Drop-in compatible with vanilla Three.js, `THREE.LoadingManager`, and React Three Fiber (`useLoader`).
 *
 * @example
 * ```ts
 * import { BlendLoader } from 'plugblend/three';
 *
 * const loader = new BlendLoader();
 * const { scene, animations } = await loader.loadAsync('/models/scene.blend');
 * threeScene.add(scene);
 * ```
 */
export class BlendLoader extends THREE.Loader<BlendLoadResult, string> {
  private readonly workerParser: BlendWorkerParser;
  private options: ThreeBlendLoaderOptions;

  constructor(manager?: THREE.LoadingManager, options: ThreeBlendLoaderOptions = {}) {
    super(manager);
    this.options = { useWorker: true, autoInstance: true, ...options };
    this.workerParser = new BlendWorkerParser(this.options);
  }

  /** Merges default parse / Three.js scene-build options for subsequent loads. */
  setOptions(options: Partial<ThreeBlendLoaderOptions>): this {
    this.options = { ...this.options, ...options };
    return this;
  }

  /** Enables or disables off-main-thread Web Worker parsing (default: `true`). */
  setUseWorker(enabled: boolean): this {
    this.options.useWorker = enabled;
    return this;
  }

  /** Enables or disables automatic `THREE.InstancedMesh` batching (default: `true`). */
  setAutoInstance(enabled: boolean, threshold = 2): this {
    this.options.autoInstance = enabled;
    this.options.autoInstanceThreshold = threshold;
    return this;
  }

  /**
   * Standard Three.js callback-based loader (`loader.load(url, onLoad, onProgress, onError)`).
   */
  override load(
    url: string,
    onLoad: (data: BlendLoadResult) => void,
    onProgress?: (event: ProgressEvent) => void,
    onError?: (err: unknown) => void,
  ): void {
    const resolvedUrl = this.resolveUrl(url);
    this.manager.itemStart(resolvedUrl);

    this.loadInternal(resolvedUrl, onProgress)
      .then((result) => {
        this.manager.itemEnd(resolvedUrl);
        onLoad(result);
      })
      .catch((err) => {
        this.manager.itemError(resolvedUrl);
        this.manager.itemEnd(resolvedUrl);
        if (onError) {
          onError(err);
        } else {
          console.error('[PlugBlend] BlendLoader failed:', err);
        }
      });
  }

  /**
   * Standard Three.js Promise-based loader (`await loader.loadAsync(url)`).
   */
  override async loadAsync(
    url: string,
    onProgress?: (event: ProgressEvent) => void,
  ): Promise<BlendLoadResult> {
    const resolvedUrl = this.resolveUrl(url);
    this.manager.itemStart(resolvedUrl);
    try {
      const result = await this.loadInternal(resolvedUrl, onProgress);
      this.manager.itemEnd(resolvedUrl);
      return result;
    } catch (err) {
      this.manager.itemError(resolvedUrl);
      this.manager.itemEnd(resolvedUrl);
      throw err;
    }
  }

  /**
   * Parses raw in-memory `.blend` binary bytes directly into a `BlendLoadResult`
   * (compatible with Three.js `Loader.parse()` convention and returns a Promise).
   */
  async parse(
    data: ArrayBuffer | Uint8Array,
    _path = '',
    onLoad?: (result: BlendLoadResult) => void,
    onError?: (err: unknown) => void,
  ): Promise<BlendLoadResult> {
    try {
      const { scene: parsed, meta } = await this.workerParser.loadWithMeta(data, {
        ...this.options,
        onProgress: (ev) => {
          this.options.onStageProgress?.(ev);
          this.options.onProgress?.(ev);
        },
      });
      const result = await this.hydrateParsed(parsed, meta.usedWorker);
      onLoad?.(result);
      return result;
    } catch (err) {
      onError?.(err);
      throw err;
    }
  }

  /** Terminates the underlying Web Worker owned by this `BlendLoader`. */
  dispose(): void {
    this.workerParser.dispose();
  }

  private resolveUrl(url: string): string {
    const withPath = this.path ? `${this.path}${url}` : url;
    return this.manager.resolveURL(withPath);
  }

  private async loadInternal(
    url: string,
    onProgress?: (event: ProgressEvent) => void,
  ): Promise<BlendLoadResult> {
    const { scene: parsed, meta } = await this.workerParser.loadWithMeta(url, {
      ...this.options,
      onProgress: (ev) => {
        this.options.onStageProgress?.(ev);
        this.options.onProgress?.(ev);
        onProgress?.(toProgressEvent(ev));
      },
    });
    return this.hydrateParsed(parsed, meta.usedWorker);
  }

  private async hydrateParsed(
    parsed: ParsedBlendScene,
    usedWorker: boolean,
  ): Promise<BlendLoadResult> {
    const tracker = new ResourceTracker();
    const built = await buildThreeSceneFromParsed(parsed, tracker, {
      sceneIndex: this.options.sceneIndex,
      aspect: this.options.aspect,
      autoInstance: this.options.autoInstance,
      autoInstanceThreshold: this.options.autoInstanceThreshold,
      proceduralShaderTarget: this.options.proceduralShaderTarget,
      maxAnisotropy: this.options.maxAnisotropy,
      maxTextureSize: this.options.maxTextureSize,
      castShadows: this.options.castShadows,
      lazyLoad: this.options.lazyLoad,
      frustumStreaming: this.options.frustumStreaming,
      lodBias: this.options.lodBias,
      maxTriangles: this.options.maxTriangles,
      uploadBudgetMs: this.options.uploadBudgetMs,
      extensions: this.options.extensions,
    });

    return {
      scene: built.root,
      built,
      meshes: built.meshes,
      materials: built.materialsByName,
      cameras: built.cameras,
      activeCamera: built.activeBlendCamera,
      lights: built.lights,
      animations: built.animations,
      parsed,
      usedWorker,
      dispose: () => tracker.disposeAll(),
    };
  }
}
