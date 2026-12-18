/**
 * @module three/MaterialBuilder
 * Directly builds deduplicated Three.js `MeshPhysicalMaterial` / `MeshStandardMaterial`
 * instances and GPU textures from native `ParsedMaterial` & `ParsedImage` bytes —
 * with zero `.glb` intermediary, optional `MaterialNodeTranslator` extension hooks,
 * and optional WebGL GLSL / WebGPU TSL procedural compilation.
 */
import * as THREE from 'three';
import type { BlendWarning, ParsedImage, ParsedMaterial, TextureTransform2D } from '../core/types.js';
import { defaultExtensionRegistry, type PlugBlendExtensionRegistry } from '../extensions/registry.js';
import type { ResourceTracker } from '../performance/disposal.js';
import { compileProceduralShaderToTSL } from './tsl-compiler.js';
import { applyProceduralShaderToStandardMaterial } from './webgl-shader.js';

export interface MaterialBuildOptions {
  proceduralShaderTarget?: 'webgl' | 'tsl' | 'none';
  maxAnisotropy?: number;
  extensions?: PlugBlendExtensionRegistry;
  warnings?: BlendWarning[];
}

/**
 * Decodes raw packed image bytes (`PNG`, `JPEG`, `WebP`, `GIF`, `BMP`) directly into a
 * `THREE.Texture` using `createImageBitmap` (off-thread hardware decode in browsers) or
 * HTML `Image` fallback, cleanly returning null in headless Node.js environments.
 */
async function decodeImageToTexture(
  img: ParsedImage,
  isColor: boolean,
  maxAnisotropy: number,
  tracker: ResourceTracker,
): Promise<THREE.Texture | null> {
  if (!img.bytes || !img.mimeType || img.isHdr) return null;
  if (typeof Blob === 'undefined') return null;

  const copyBytes = new Uint8Array(img.bytes.byteLength);
  copyBytes.set(img.bytes);
  const blob = new Blob([copyBytes.buffer], { type: img.mimeType });

  let source: ImageBitmap | HTMLImageElement | null = null;

  if (typeof createImageBitmap === 'function') {
    try {
      // Blender UV V=0 is bottom; our geometry builder already flips V -> (1 - v) for standard WebGL flipY=false
      source = await createImageBitmap(blob, { imageOrientation: 'none' });
    } catch {
      source = null;
    }
  }

  if (!source && typeof Image !== 'undefined' && typeof URL !== 'undefined') {
    const objectUrl = URL.createObjectURL(blob);
    try {
      source = await new Promise<HTMLImageElement>((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = () => reject(new Error(`Failed to decode image "${img.name}"`));
        el.src = objectUrl;
      });
    } catch {
      source = null;
    } finally {
      URL.revokeObjectURL(objectUrl);
    }
  }

  if (!source) return null;

  const tex = new THREE.Texture(source);
  tex.name = img.name;
  tex.flipY = false;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = maxAnisotropy;
  tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.needsUpdate = true;

  tracker.trackTexture(tex);
  if (typeof ImageBitmap !== 'undefined' && source instanceof ImageBitmap) {
    const bitmap = source;
    tracker.trackCallback(() => bitmap.close());
  }
  return tex;
}

function applyUvTransform(tex: THREE.Texture, tf: TextureTransform2D | null): void {
  if (!tf) return;
  tex.offset.set(tf.offset[0], tf.offset[1]);
  tex.rotation = tf.rotation;
  tex.repeat.set(tf.scale[0], tf.scale[1]);
  tex.matrixAutoUpdate = true;
}

/**
 * Builds and deduplicates Three.js materials and textures directly from native `.blend` data.
 */
export class MaterialBuilder {
  private readonly materialCache = new Map<number, THREE.Material>();
  private readonly textureCache = new Map<string, Promise<THREE.Texture | null>>();
  private readonly defaultMaterial: THREE.MeshStandardMaterial;
  private readonly tracker: ResourceTracker;
  private readonly options: MaterialBuildOptions;
  public proceduralCount = 0;

  constructor(tracker: ResourceTracker, options: MaterialBuildOptions = {}) {
    this.tracker = tracker;
    this.options = options;
    this.defaultMaterial = tracker.trackMaterial(
      new THREE.MeshStandardMaterial({
        name: 'PlugBlendDefault',
        color: new THREE.Color(0.8, 0.8, 0.8),
        roughness: 0.55,
        metalness: 0.0,
      }),
    );
  }

  getDefaultMaterial(): THREE.MeshStandardMaterial {
    return this.defaultMaterial;
  }

  private getTexture(
    imageId: number | null,
    isColor: boolean,
    imagesById: Map<number, ParsedImage>,
  ): Promise<THREE.Texture | null> {
    if (imageId === null) return Promise.resolve(null);
    const key = `${imageId}:${isColor ? 'srgb' : 'linear'}`;
    let pending = this.textureCache.get(key);
    if (!pending) {
      const img = imagesById.get(imageId);
      pending = img
        ? decodeImageToTexture(img, isColor, this.options.maxAnisotropy ?? 4, this.tracker)
        : Promise.resolve(null);
      this.textureCache.set(key, pending);
    }
    return pending;
  }

  /**
   * Builds (or returns cached) Three.js `Material` directly from a `ParsedMaterial`.
   */
  async getOrBuildMaterial(
    matId: number | null,
    materialsById: Map<number, ParsedMaterial>,
    imagesById: Map<number, ParsedImage>,
  ): Promise<THREE.Material> {
    if (matId === null) return this.defaultMaterial;
    const cached = this.materialCache.get(matId);
    if (cached) return cached;

    const pm = materialsById.get(matId);
    if (!pm) return this.defaultMaterial;

    const needsPhysical =
      pm.transmissionFactor > 0.001 ||
      pm.clearcoatFactor > 0.001 ||
      Math.abs(pm.ior - 1.5) > 0.001;

    const [baseTex, normalTex, roughTex, metTex, occTex, emisTex] = await Promise.all([
      this.getTexture(pm.baseColorImageId, true, imagesById),
      this.getTexture(pm.normalImageId, false, imagesById),
      this.getTexture(pm.roughnessImageId, false, imagesById),
      this.getTexture(pm.metallicImageId, false, imagesById),
      this.getTexture(pm.occlusionImageId, false, imagesById),
      this.getTexture(pm.emissiveImageId, true, imagesById),
    ]);

    const color = new THREE.Color().setRGB(
      pm.baseColorFactor[0],
      pm.baseColorFactor[1],
      pm.baseColorFactor[2],
      THREE.LinearSRGBColorSpace,
    );

    const hasEmissive =
      pm.emissiveStrength > 1e-4 &&
      (emisTex !== null ||
        pm.emissiveFactor[0] > 1e-4 ||
        pm.emissiveFactor[1] > 1e-4 ||
        pm.emissiveFactor[2] > 1e-4);

    const emissive = hasEmissive
      ? new THREE.Color().setRGB(
          pm.emissiveFactor[0],
          pm.emissiveFactor[1],
          pm.emissiveFactor[2],
          THREE.LinearSRGBColorSpace,
        )
      : new THREE.Color(0, 0, 0);

    // Handle separate Blender metallic & roughness maps cleanly (avoid blue-channel chrome artifacts)
    let metalness = pm.metallicFactor;
    let roughness = pm.roughnessFactor;
    let roughnessMap: THREE.Texture | null = null;
    let metalnessMap: THREE.Texture | null = null;

    if (roughTex) {
      roughnessMap = roughTex;
      roughness = 1.0;
    }
    if (metTex && !roughTex) {
      metalnessMap = metTex;
      metalness = 1.0;
    } else if (metTex && roughTex && pm.metallicImageId === pm.roughnessImageId) {
      metalnessMap = metTex;
      metalness = 1.0;
    } else if (metTex && roughTex) {
      // Distinct greyscale metallic texture: attach cleanly to metalnessMap!
      // Because Three.js supports separate roughnessMap & metalnessMap natively (unlike glTF!),
      // zero-GLB rendering actually handles separate Blender metallic + roughness maps BETTER than glTF!
      metalnessMap = metTex;
      metalness = 1.0;
    }

    const commonParams: THREE.MeshStandardMaterialParameters = {
      name: pm.name,
      color,
      metalness,
      roughness,
      emissive,
      emissiveIntensity: hasEmissive ? pm.emissiveStrength : 0,
      side: pm.doubleSided ? THREE.DoubleSide : THREE.FrontSide,
      transparent: pm.alphaMode === 'BLEND' || pm.baseColorFactor[3] < 0.999,
      opacity: pm.baseColorFactor[3],
      alphaTest: pm.alphaMode === 'MASK' ? pm.alphaCutoff : 0,
    };
    if (baseTex) commonParams.map = baseTex;
    if (normalTex) {
      commonParams.normalMap = normalTex;
      commonParams.normalScale = new THREE.Vector2(pm.normalScale, pm.normalScale);
    }
    if (roughnessMap) commonParams.roughnessMap = roughnessMap;
    if (metalnessMap) commonParams.metalnessMap = metalnessMap;
    if (occTex) {
      commonParams.aoMap = occTex;
      commonParams.aoMapIntensity = pm.occlusionStrength;
    }
    if (emisTex) commonParams.emissiveMap = emisTex;

    if (baseTex && pm.baseColorTransform) {
      applyUvTransform(baseTex, pm.baseColorTransform);
    }

    let mat: THREE.Material = needsPhysical
      ? new THREE.MeshPhysicalMaterial({
          ...commonParams,
          transmission: pm.transmissionFactor,
          ior: pm.ior,
          clearcoat: pm.clearcoatFactor,
          clearcoatRoughness: pm.clearcoatRoughness,
          specularIntensity: pm.specularFactor * 2.0,
        })
      : new THREE.MeshStandardMaterial(commonParams);

    mat.userData.blenderMaterial = {
      id: pm.id,
      name: pm.name,
      useNodes: pm.useNodes,
      nodeTypes: pm.nodeTypes,
      isProcedural: Boolean(pm.proceduralShader?.isProcedural),
    };

    // Check MaterialNodeTranslator plugins that supply a custom renderer THREE.Material directly
    const registry = this.options.extensions ?? defaultExtensionRegistry;
    const translators = registry.getMaterialNodeTranslators();
    if (translators.length > 0) {
      const ctx = {
        material: pm,
        shaderGraph: pm.proceduralShader ?? undefined,
        images: Array.from(imagesById.values()),
        warnings: this.options.warnings ?? [],
      };
      for (const tr of translators) {
        if (!tr.canTranslate(ctx)) continue;
        const res = tr.translate(ctx);
        if (res?.customMaterial && res.customMaterial instanceof THREE.Material) {
          this.tracker.trackMaterial(res.customMaterial);
          this.materialCache.set(matId, res.customMaterial);
          return res.customMaterial;
        }
        if (res?.handled) break;
      }
    }

    // Compile procedural Blender shader graphs directly (WebGL GLSL or WebGPU TSL)
    const shaderTarget = this.options.proceduralShaderTarget ?? 'webgl';
    if (pm.proceduralShader?.isProcedural && shaderTarget !== 'none') {
      if (shaderTarget === 'tsl' && mat instanceof THREE.MeshStandardMaterial) {
        const nodeMat = await compileProceduralShaderToTSL(pm.proceduralShader, mat);
        mat.dispose();
        mat = nodeMat;
        this.proceduralCount++;
      } else if (mat instanceof THREE.MeshStandardMaterial) {
        applyProceduralShaderToStandardMaterial(pm.proceduralShader, mat);
        this.proceduralCount++;
      }
    }

    this.tracker.trackMaterial(mat);
    this.materialCache.set(matId, mat);
    return mat;
  }

  getBuiltMaterials(): Map<string, THREE.Material> {
    const out = new Map<string, THREE.Material>();
    for (const m of this.materialCache.values()) {
      if (m.name) out.set(m.name, m);
    }
    return out;
  }
}
