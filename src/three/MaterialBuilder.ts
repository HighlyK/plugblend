/**
 * @module three/MaterialBuilder
 * Directly builds deduplicated Three.js `MeshPhysicalMaterial` / `MeshStandardMaterial`
 * instances and GPU textures from native `ParsedMaterial` & `ParsedImage` bytes —
 * with zero `.glb` intermediary, pure-TS TIFF + EXR decoding, automatic `maxTextureSize`
 * downscaling to protect VRAM on 4K/8K studio assets, optional `MaterialNodeTranslator`
 * extension hooks, and full WebGL GLSL / WebGPU TSL procedural shader compilation.
 */
import * as THREE from 'three';
import { EXRLoader } from 'three/examples/jsm/loaders/EXRLoader.js';
import type { BlendWarning, ParsedImage, ParsedMaterial, TextureTransform2D } from '../core/types.js';
import { defaultExtensionRegistry, type PlugBlendExtensionRegistry } from '../extensions/registry.js';
import { decodeTiffRgba } from '../parser/tiff.js';
import type { ResourceTracker } from '../performance/disposal.js';
import { compileProceduralShaderToTSL } from './tsl-compiler.js';
import { applyProceduralShaderToStandardMaterial } from './webgl-shader.js';

export interface MaterialBuildOptions {
  proceduralShaderTarget?: 'webgl' | 'tsl' | 'none';
  maxAnisotropy?: number;
  /** Maximum decoded texture width/height in pixels (downscales oversized 4K/8K packed images). */
  maxTextureSize?: number;
  extensions?: PlugBlendExtensionRegistry;
  warnings?: BlendWarning[];
}

function downscaleBitmapIfNeeded(
  source: ImageBitmap | HTMLImageElement,
  maxTextureSize: number,
): ImageBitmap | HTMLImageElement | HTMLCanvasElement {
  const w = 'width' in source ? source.width : 0;
  const h = 'height' in source ? source.height : 0;
  if (w <= maxTextureSize && h <= maxTextureSize) return source;
  if (typeof document === 'undefined' || w <= 0 || h <= 0) return source;

  const scale = maxTextureSize / Math.max(w, h);
  const tw = Math.max(1, Math.round(w * scale));
  const th = Math.max(1, Math.round(h * scale));
  try {
    const canvas = document.createElement('canvas');
    canvas.width = tw;
    canvas.height = th;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.drawImage(source, 0, 0, tw, th);
      if (typeof ImageBitmap !== 'undefined' && source instanceof ImageBitmap) {
        source.close();
      }
      return canvas;
    }
  } catch {
    // Fallback to original source
  }
  return source;
}

/**
 * Decodes a single raw encoded raster image (`PNG`, `JPEG`, `WebP`, `GIF`, `BMP`) into
 * a browser drawable source (`ImageBitmap | HTMLImageElement | HTMLCanvasElement`).
 */
async function decodeSingleBrowserImage(
  bytes: Uint8Array,
  mimeType: string,
  name: string,
  maxTextureSize: number,
): Promise<ImageBitmap | HTMLImageElement | HTMLCanvasElement | null> {
  if (typeof Blob === 'undefined') return null;
  const copyBytes = new Uint8Array(bytes.byteLength);
  copyBytes.set(bytes);
  const blob = new Blob([copyBytes.buffer], { type: mimeType });

  if (typeof createImageBitmap === 'function') {
    try {
      const bmp = await createImageBitmap(blob, { imageOrientation: 'none' });
      return downscaleBitmapIfNeeded(bmp, maxTextureSize);
    } catch {
      // Fall through to HTMLImageElement
    }
  }
  if (typeof Image !== 'undefined' && typeof URL !== 'undefined') {
    const objectUrl = URL.createObjectURL(blob);
    try {
      const el = await new Promise<HTMLImageElement>((resolve, reject) => {
        const image = new Image();
        image.onload = () => resolve(image);
        image.onerror = () => reject(new Error(`Failed to decode image "${name}"`));
        image.src = objectUrl;
      });
      return downscaleBitmapIfNeeded(el, maxTextureSize);
    } catch {
      return null;
    } finally {
      URL.revokeObjectURL(objectUrl);
    }
  }
  return null;
}

/**
 * Decodes raw packed image bytes (`PNG`, `JPEG`, `WebP`, `GIF`, `BMP`, `TIFF`, `EXR`,
 * and multi-tile Blender UDIM atlases `1001/1002/1003/...`) directly into a `THREE.Texture`.
 */
async function decodeImageToTexture(
  img: ParsedImage,
  isColor: boolean,
  maxAnisotropy: number,
  maxTextureSize: number,
  tracker: ResourceTracker,
): Promise<THREE.Texture | null> {
  // 0. Multi-tile Blender UDIM packed image (`IMA_SRC_TILED = 6`) -> single GPU atlas canvas!
  if (img.udimTiles && img.udimTiles.length > 1 && typeof document !== 'undefined') {
    let maxCol = 0;
    let maxRow = 0;
    for (const tile of img.udimTiles) {
      const idx = Math.max(0, tile.tileNumber - 1001);
      const col = idx % 10;
      const row = Math.floor(idx / 10);
      if (col > maxCol) maxCol = col;
      if (row > maxRow) maxRow = row;
    }
    const cols = Math.min(10, maxCol + 1);
    const rows = Math.min(10, maxRow + 1);
    const perTileCap = Math.max(256, Math.min(maxTextureSize, Math.floor(4096 / Math.max(cols, rows))));

    const decodedTiles = await Promise.all(
      img.udimTiles.map(async (tile) => ({
        tileNumber: tile.tileNumber,
        src: await decodeSingleBrowserImage(tile.bytes, tile.mimeType, `${img.name}.${tile.tileNumber}`, perTileCap),
      })),
    );
    const valid = decodedTiles.filter(
      (d): d is { tileNumber: number; src: ImageBitmap | HTMLImageElement | HTMLCanvasElement } => d.src !== null,
    );
    if (valid.length > 0) {
      let tileW = 0;
      let tileH = 0;
      for (const d of valid) {
        const w = 'width' in d.src ? d.src.width : 0;
        const h = 'height' in d.src ? d.src.height : 0;
        if (w > tileW) tileW = w;
        if (h > tileH) tileH = h;
      }
      tileW = Math.max(64, Math.min(perTileCap, tileW || 512));
      tileH = Math.max(64, Math.min(perTileCap, tileH || 512));

      const atlas = document.createElement('canvas');
      atlas.width = tileW * cols;
      atlas.height = tileH * rows;
      const ctx = atlas.getContext('2d');
      if (ctx) {
        for (const d of valid) {
          const idx = Math.max(0, d.tileNumber - 1001);
          const col = idx % 10;
          const row = Math.floor(idx / 10);
          if (col < cols && row < rows) {
            ctx.drawImage(d.src, col * tileW, row * tileH, tileW, tileH);
          }
          if (typeof ImageBitmap !== 'undefined' && d.src instanceof ImageBitmap) {
            d.src.close();
          }
        }
        const tex = new THREE.CanvasTexture(atlas);
        tex.name = img.name;
        tex.flipY = false;
        tex.wrapS = THREE.ClampToEdgeWrapping;
        tex.wrapT = THREE.ClampToEdgeWrapping;
        tex.anisotropy = maxAnisotropy;
        tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
        tex.userData.udimGrid = [cols, rows];
        if (rows === 1 && cols > 1) {
          tex.repeat.set(1 / cols, 1);
        }
        tex.needsUpdate = true;
        tracker.trackTexture(tex);
        return tex;
      }
      for (const d of valid) {
        if (typeof ImageBitmap !== 'undefined' && d.src instanceof ImageBitmap) d.src.close();
      }
    }
  }

  if (!img.bytes || !img.mimeType) return null;

  // 1. Pure-TS TIFF decoder (browsers don't natively decode .tif!)
  if (img.mimeType === 'image/tiff') {
    const decoded = decodeTiffRgba(img.bytes, maxTextureSize);
    if (!decoded) return null;
    const tex = new THREE.DataTexture(decoded.data, decoded.width, decoded.height, THREE.RGBAFormat);
    tex.name = img.name;
    tex.flipY = false;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.anisotropy = maxAnisotropy;
    tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    tex.generateMipmaps = true;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.needsUpdate = true;
    tracker.trackTexture(tex);
    return tex;
  }

  // 2. OpenEXR material texture support (normal maps, height maps, float paint textures!)
  if (img.mimeType === 'image/x-exr') {
    try {
      const loader = new EXRLoader();
      loader.setDataType(THREE.HalfFloatType);
      const ab = img.bytes.buffer.slice(img.bytes.byteOffset, img.bytes.byteOffset + img.bytes.byteLength) as ArrayBuffer;
      const parsed = loader.parse(ab);
      const tex = new THREE.DataTexture(
        parsed.data as unknown as ArrayBufferView,
        parsed.width,
        parsed.height,
        parsed.format,
        parsed.type,
      );
      tex.name = img.name;
      tex.flipY = false;
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.RepeatWrapping;
      tex.colorSpace = isColor ? THREE.LinearSRGBColorSpace : THREE.NoColorSpace;
      tex.needsUpdate = true;
      tracker.trackTexture(tex);
      return tex;
    } catch {
      return null;
    }
  }

  if (img.isHdr) return null;
  if (typeof Blob === 'undefined') return null;

  const copyBytes = new Uint8Array(img.bytes.byteLength);
  copyBytes.set(img.bytes);
  const blob = new Blob([copyBytes.buffer], { type: img.mimeType });

  let source: ImageBitmap | HTMLImageElement | HTMLCanvasElement | null = null;

  if (typeof createImageBitmap === 'function') {
    try {
      const bmp = await createImageBitmap(blob, { imageOrientation: 'none' });
      source = downscaleBitmapIfNeeded(bmp, maxTextureSize);
    } catch {
      source = null;
    }
  }

  if (!source && typeof Image !== 'undefined' && typeof URL !== 'undefined') {
    const objectUrl = URL.createObjectURL(blob);
    try {
      const el = await new Promise<HTMLImageElement>((resolve, reject) => {
        const image = new Image();
        image.onload = () => resolve(image);
        image.onerror = () => reject(new Error(`Failed to decode image "${img.name}"`));
        image.src = objectUrl;
      });
      source = downscaleBitmapIfNeeded(el, maxTextureSize);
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
  private readonly materialPromiseCache = new Map<number, Promise<THREE.Material>>();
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

  /** Synchronously returns an already-built material if cached (avoids placeholder flash during streaming). */
  getCachedMaterial(matId: number | null): THREE.Material | null {
    if (matId === null) return this.defaultMaterial;
    return this.materialCache.get(matId) ?? null;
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
        ? decodeImageToTexture(
            img,
            isColor,
            this.options.maxAnisotropy ?? 4,
            this.options.maxTextureSize ?? 2048,
            this.tracker,
          )
        : Promise.resolve(null);
      this.textureCache.set(key, pending);
    }
    return pending;
  }

  /**
   * Builds (or returns cached) Three.js `Material` directly from a `ParsedMaterial`.
   * Coalesces concurrent async requests for the same material ID so textures & shaders build once.
   */
  async getOrBuildMaterial(
    matId: number | null,
    materialsById: Map<number, ParsedMaterial>,
    imagesById: Map<number, ParsedImage>,
  ): Promise<THREE.Material> {
    if (matId === null) return this.defaultMaterial;
    const cached = this.materialCache.get(matId);
    if (cached) return cached;

    const inflight = this.materialPromiseCache.get(matId);
    if (inflight) return inflight;

    const promise = this.buildMaterialInternal(matId, materialsById, imagesById);
    this.materialPromiseCache.set(matId, promise);
    try {
      const mat = await promise;
      return mat;
    } finally {
      this.materialPromiseCache.delete(matId);
    }
  }

  private async buildMaterialInternal(
    matId: number,
    materialsById: Map<number, ParsedMaterial>,
    imagesById: Map<number, ParsedImage>,
  ): Promise<THREE.Material> {
    const pm = materialsById.get(matId);
    if (!pm) return this.defaultMaterial;

    // Volume-only materials (e.g. Blender Volume Scatter / Principled Volume / Emission->Volume
    // fog cubes with NO Surface link on Material Output) must NOT render as opaque solid cubes!
    let isVolumeOnly = false;
    if (pm.proceduralShader) {
      const outId =
        pm.proceduralShader.outputNodeId ??
        pm.proceduralShader.nodes.find((n) => n.idname === 'ShaderNodeOutputMaterial')?.id ??
        null;
      if (outId) {
        const hasSurfaceLink = pm.proceduralShader.links.some(
          (l) => l.toNode === outId && l.toSocket === 'Surface',
        );
        const hasVolumeLink = pm.proceduralShader.links.some(
          (l) => l.toNode === outId && l.toSocket === 'Volume',
        );
        if (hasVolumeLink && !hasSurfaceLink) {
          isVolumeOnly = true;
        }
      }
    }
    if (!isVolumeOnly) {
      const hasVolumeNode = pm.nodeTypes.some((t) => t.startsWith('ShaderNodeVolume'));
      const hasSurfaceNode = pm.nodeTypes.some(
        (t) =>
          t.startsWith('ShaderNodeBsdf') ||
          t === 'ShaderNodeEmission' ||
          t === 'ShaderNodeMixShader' ||
          t === 'ShaderNodeAddShader' ||
          t === 'ShaderNodeHoldout',
      );
      if (hasVolumeNode && !hasSurfaceNode) isVolumeOnly = true;
    }
    if (isVolumeOnly) {
      const volMat = new THREE.MeshBasicMaterial({
        name: pm.name,
        transparent: true,
        opacity: 0,
        depthWrite: false,
        visible: false,
      });
      this.tracker.trackMaterial(volMat);
      this.materialCache.set(matId, volMat);
      return volMat;
    }

    const sssWeight = pm.subsurfaceWeight ?? 0;
    const sheenWeight = pm.sheenWeight ?? 0;
    const needsPhysical =
      pm.transmissionFactor > 0.001 ||
      pm.clearcoatFactor > 0.001 ||
      sssWeight > 0.001 ||
      sheenWeight > 0.001 ||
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

    let metalness = pm.metallicFactor;
    let roughness = pm.roughnessFactor;
    let roughnessMap: THREE.Texture | null = null;
    let metalnessMap: THREE.Texture | null = null;

    if (roughTex) {
      roughnessMap = roughTex;
      roughness = 1.0;
    }
    if (metTex) {
      metalnessMap = metTex;
      metalness = 1.0;
    }

    const isGlassOrRefraction =
      pm.nodeTypes.includes('ShaderNodeBsdfGlass') ||
      pm.nodeTypes.includes('ShaderNodeBsdfRefraction');
    const isBlendTransparent =
      pm.alphaMode === 'BLEND' || pm.baseColorFactor[3] < 0.999 || isGlassOrRefraction;
    // Avoid Three.js's full-scene second transmission render pass on Fresnel Glass/Refraction shaders
    // (e.g. eye corneas & thin glass) or already-transparent blend materials; our Fresnel glass shader
    // renders crystal-clear transparency + gleaming specular catchlights in a single GPU pass!
    const useTransmissionPass = pm.transmissionFactor > 0.001 && !isGlassOrRefraction && !isBlendTransparent;
    const commonParams: THREE.MeshStandardMaterialParameters = {
      name: pm.name,
      color,
      metalness,
      roughness,
      emissive,
      emissiveIntensity: hasEmissive ? pm.emissiveStrength : 0,
      side: pm.doubleSided ? THREE.DoubleSide : THREE.FrontSide,
      transparent: isBlendTransparent,
      depthWrite: !isBlendTransparent,
      opacity: isGlassOrRefraction ? Math.min(pm.baseColorFactor[3], 0.16) : pm.baseColorFactor[3],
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
          transmission: useTransmissionPass ? pm.transmissionFactor : 0,
          ior: pm.ior,
          clearcoat: isGlassOrRefraction ? Math.max(pm.clearcoatFactor, 1.0) : pm.clearcoatFactor,
          clearcoatRoughness: isGlassOrRefraction ? Math.min(0.04, pm.roughnessFactor) : pm.clearcoatRoughness,
          specularIntensity: isGlassOrRefraction ? 1.0 : pm.specularFactor * 2.0,
          ...(sheenWeight > 0.001
            ? {
                sheen: sheenWeight,
                sheenRoughness: pm.sheenRoughness ?? 0.5,
              }
            : {}),
          ...(sssWeight > 0.001
            ? {
                thickness: Math.max(0.15, (pm.subsurfaceScale ?? 0.05) * 6.0),
                attenuationDistance: Math.max(0.2, (pm.subsurfaceScale ?? 0.05) * 8.0),
                attenuationColor: new THREE.Color().setRGB(
                  Math.min(1, pm.subsurfaceRadius?.[0] ?? 1.0),
                  Math.min(1, pm.subsurfaceRadius?.[1] ?? 0.25),
                  Math.min(1, pm.subsurfaceRadius?.[2] ?? 0.12),
                  THREE.LinearSRGBColorSpace,
                ),
              }
            : {}),
        })
      : new THREE.MeshStandardMaterial(commonParams);

    // Lightweight wrap-lighting + back-lit Subsurface Scattering GLSL hook for organic skin/wax/foliage
    // (only when not overwritten by a full procedural shader graph onBeforeCompile!)
    if (sssWeight > 0.001 && !pm.proceduralShader?.isProcedural && mat instanceof THREE.MeshStandardMaterial) {
      const sssRad = pm.subsurfaceRadius ?? [1.0, 0.28, 0.14];
      const rSum = Math.max(0.001, Math.max(sssRad[0], sssRad[1], sssRad[2]));
      const tint = new THREE.Vector3(
        Math.min(1, sssRad[0] / rSum),
        Math.min(1, sssRad[1] / rSum),
        Math.min(1, sssRad[2] / rSum),
      );
      mat.onBeforeCompile = (shader) => {
        shader.uniforms.uBlendSssWeight = { value: Math.min(1.0, sssWeight) };
        shader.uniforms.uBlendSssTint = { value: tint };
        shader.fragmentShader =
          `uniform float uBlendSssWeight;\nuniform vec3 uBlendSssTint;\n` + shader.fragmentShader;
        shader.fragmentShader = shader.fragmentShader.replace(
          '#include <lights_fragment_end>',
          `#include <lights_fragment_end>
           {
             float sssViewRim = pow(1.0 - saturate(dot(normalize(geometryNormal), normalize(geometryViewDir))), 2.2);
             vec3 sssTintColor = diffuseColor.rgb * uBlendSssTint;
             reflectedLight.directDiffuse += sssTintColor * (uBlendSssWeight * 0.26) * (0.45 + 0.55 * sssViewRim);
           }`,
        );
      };
      mat.customProgramCacheKey = () => `plugblend-sss-${sssWeight.toFixed(2)}`;
    }

    mat.userData.blenderMaterial = {
      id: pm.id,
      name: pm.name,
      useNodes: pm.useNodes,
      nodeTypes: pm.nodeTypes,
      isProcedural: Boolean(pm.proceduralShader?.isProcedural),
    };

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

    // Compile procedural Blender shader graphs directly (binding any ShaderNodeTexImage textures!)
    const shaderTarget = this.options.proceduralShaderTarget ?? 'webgl';
    if (pm.proceduralShader?.isProcedural && shaderTarget !== 'none') {
      if (shaderTarget === 'tsl' && mat instanceof THREE.MeshStandardMaterial) {
        const nodeMat = await compileProceduralShaderToTSL(pm.proceduralShader, mat);
        mat.dispose();
        mat = nodeMat;
        this.proceduralCount++;
      } else if (mat instanceof THREE.MeshStandardMaterial) {
        // Decode any images referenced directly inside the procedural graph (e.g. Space Fabric starfield!)
        const procTextures = new Map<number, THREE.Texture>();
        const imgIds = new Set<number>();
        for (const n of pm.proceduralShader.nodes) {
          if (n.idname === 'ShaderNodeTexImage' && typeof n.imageId === 'number') {
            imgIds.add(n.imageId);
          }
        }
        if (imgIds.size > 0) {
          await Promise.all(
            Array.from(imgIds).map(async (iid) => {
              const imgMeta = imagesById.get(iid);
              const isNonColor = /non-color|raw|linear|data/i.test(imgMeta?.colorspace ?? '');
              const t = await this.getTexture(iid, !isNonColor, imagesById);
              if (t) procTextures.set(iid, t);
            }),
          );
        }
        const key = applyProceduralShaderToStandardMaterial(pm.proceduralShader, mat, procTextures);
        if (key) this.proceduralCount++;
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
