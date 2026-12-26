/**
 * @module parser/parseBlendScene
 * Pure TypeScript, zero-GLB native `.blend` binary parser pipeline.
 * Extracts headers, DNA1 schemas, geometry (legacy, SoA, Blender 5.0 AttributeStorage),
 * pure-TS modifiers, materials, textures, lights, worlds, cameras, compositor, physics,
 * curves/text, collections, constraints, armatures, and legacy/slotted animations
 * directly into a compact, zero-copy Transferable `ParsedBlendScene`.
 */
import type {
  BlendFile,
  BlendMeshData,
  BlendWarning,
  GeoNodesInstanceBatch,
  LoadProgressEvent,
  ParseBlendOptions,
  ParsedAnimationClip,
  ParsedAnimationTrack,
  ParsedArmature,
  ParsedBlendScene,
  ParsedCamera,
  ParsedGeoNodesProgram,
  ParsedImage,
  ParsedLight,
  ParsedMaterial,
  ParsedMesh,
  ParsedOceanSurface,
  ParsedParticleEmitter,
  ParsedSceneDescriptor,
  ParsedSceneNode,
  ParsedWorld,
  ParsedWorldBranch,
} from '../core/types.js';
import { defaultExtensionRegistry } from '../extensions/registry.js';
import { PlugBlendFormatError } from '../utils/errors.js';
import {
  blenderCameraOrLightMatrixToYUp,
  blenderMatrixToYUp,
  mat4Identity,
  mat4Invert,
  mat4Multiply,
} from '../utils/math.js';
import { extractAnimations } from './animation.js';
import { parseBlocks } from './blocks.js';
import { extractCameras } from './cameras.js';
import { extractCollectionInstances } from './collections.js';
import { extractConstraints } from './constraints.js';
import { extractCurvesAndText } from './curves.js';
import { extractSceneFluidSimulations } from './fluid.js';
import { extractHairCurvesAsMeshes } from './hair-curves.js';
import {
  openBlendByteSourceAsync,
  openBlendByteSourceSync,
  type DecompressOptions,
} from './decompress.js';
import { buildMeshFromRaw, extractRawMeshes } from './geometry.js';
import { parseBlendHeader } from './header.js';
import { extractImages, type ExternalAssetResolver } from './images.js';
import { extractLights } from './lights.js';
import { extractMaterials } from './materials.js';
import { evaluateObjectModifiers, type RawParticleEmitterInfo } from './modifiers.js';
import { extractPhysics } from './physics.js';
import { buildSceneVolumes, extractVolumes } from './volumes.js';
import {
  computeInverseBindMatricesGltf,
  computePosedBoneLocalMatricesBlender,
  computeVertexSkinData,
  extractArmatures,
} from './rigging.js';
import { extractObjects, extractScenes } from './scene.js';
import { parseSdna, readBlockStruct, readPointerStruct } from './sdna.js';
import { detachCompact } from './transferable.js';
import { extractWorlds } from './world.js';

function nowMs(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

/**
 * Low-level parser: decompresses `.blend`, parses header, BHead blocks (with Blender 5.0
 * per-ID DATA scoping), and dynamic `DNA1` struct definitions.
 */
export function parseBlendFile(
  input: ArrayBuffer | Uint8Array,
  decompressOpts?: DecompressOptions,
): BlendFile {
  const { source, compression, flatBytes } = openBlendByteSourceSync(input, decompressOpts);
  const view = new DataView(flatBytes.buffer, flatBytes.byteOffset, flatBytes.byteLength);
  const headerBytes = source.readBytes(0, Math.min(32, source.byteLength));
  const header = parseBlendHeader(headerBytes, compression);
  const { blocks, blockByAddress, localBlocksByOwner, blocksByCode } = parseBlocks(
    source,
    header,
  );

  const dnaBlocks = blocksByCode.get('DNA1');
  if (!dnaBlocks || dnaBlocks.length === 0) {
    throw new PlugBlendFormatError(
      'MISSING_DNA',
      'Invalid .blend file: missing required DNA1 SDNA schema block.',
      { hint: 'The .blend binary appears truncated before the end-of-file DNA1 schema.' },
    );
  }
  const dna = parseSdna(source, dnaBlocks[0], header);

  return {
    source,
    bytes: flatBytes,
    view,
    header,
    blocks,
    blockByAddress,
    localBlocksByOwner,
    blocksByCode,
    dna,
  };
}

/**
 * Parses raw `.blend` bytes directly into a zero-GLB, Web-Worker-Transferable `ParsedBlendScene`.
 * Supports progressive stage reporting via `onProgress`, Seekable Zstd virtual streaming for
 * >300MB (1.7GB+ uncompressed) files, pluggable Gzip/Zstd decompressors, and typed extension hooks.
 */
export async function parseBlendScene(
  input: ArrayBuffer | Uint8Array,
  options: ParseBlendOptions & { resolveExternalAsset?: ExternalAssetResolver } = {},
  onProgress?: (event: LoadProgressEvent) => void,
): Promise<ParsedBlendScene> {
  const t0 = nowMs();
  const inputBytes = input.byteLength;
  const progressHandler = onProgress ?? options.onProgress;
  const emit = (stage: LoadProgressEvent['stage'], progress: number, message: string) => {
    progressHandler?.({ stage, progress, message });
  };

  emit('decompressing', 0.12, 'Decompressing .blend binary payload…');
  const { source, compression, flatBytes } = await openBlendByteSourceAsync(input, {
    decompressZstd: options.decompressZstd,
    decompressGzip: options.decompressGzip,
    allowBuiltinZstd: options.allowBuiltinZstd,
    pagedCacheBytes: options.pagedCacheBytes,
    onProgress: (ratio) => {
      emit('decompressing', 0.12 + ratio * 0.12, `Decompressing .blend frames (${Math.round(ratio * 100)}%)…`);
    },
  });

  try {
    const view = new DataView(flatBytes.buffer, flatBytes.byteOffset, flatBytes.byteLength);

    emit('parsing-header', 0.25, 'Scanning .blend header and BHead block table…');
    const headerBytes = source.readBytes(0, Math.min(32, source.byteLength));
    const header = parseBlendHeader(headerBytes, compression);
    const { blocks, blockByAddress, localBlocksByOwner, blocksByCode } = parseBlocks(
      source,
      header,
      (ratio) => {
        if (source.isPaged) {
          emit(
            'parsing-header',
            0.25 + ratio * 0.08,
            `Indexing paged .blend blocks (${Math.round(ratio * 100)}%)…`,
          );
        }
      },
    );

    emit('parsing-sdna', 0.34, 'Resolving dynamic DNA1 struct schemas…');
    const dnaBlocks = blocksByCode.get('DNA1');
    if (!dnaBlocks || dnaBlocks.length === 0) {
      throw new PlugBlendFormatError(
        'MISSING_DNA',
        'Invalid .blend file: missing required DNA1 SDNA schema block.',
        { hint: 'The .blend binary appears truncated before the end-of-file DNA1 schema.' },
      );
    }
    const dna = parseSdna(source, dnaBlocks[0], header);
    const extensions = options.extensions ?? defaultExtensionRegistry;

    const file: BlendFile = {
      source,
      bytes: flatBytes,
      view,
      header,
      blocks,
      blockByAddress,
      localBlocksByOwner,
      blocksByCode,
      dna,
    };

    const warnings: BlendWarning[] = [];
    const evaluateModifiers = options.evaluateModifiers ?? true;
    const includeProceduralShaders = options.includeProceduralShaders ?? true;
    const includeAnimations = options.includeAnimations ?? true;
    const tessellateCurves = options.tessellateCurves ?? true;
    const includeHidden = options.includeHidden ?? false;
    const includeLights = options.includeLights ?? true;
    const includeCameras = options.includeCameras ?? true;
    const expandCollectionInstances = options.expandCollectionInstances ?? true;

    // 1. Lightweight metadata first (Armatures, Objects, Cameras, Lights, Worlds, Scenes)
    // Extracting objects/scenes before massive mesh & image blocks allows paged >300MB files
    // to skip decompressing hidden/unused meshes, unused 128MB deform weights, & unused textures!
    emit('extracting-materials', 0.42, 'Extracting objects, collections, cameras, lights & materials…');
    const armaturesMap = extractArmatures(file);
    const objectsMap = extractObjects(file, armaturesMap);
    const camerasMap = extractCameras(file);
    const lightsMap = extractLights(file);
    const volumesMap = extractVolumes(file);

    // Peek image metadata first (zero large payload decompression until we know what's referenced!)
    const imagesMetaMap = await extractImages(file, warnings, options.resolveExternalAsset, new Set());
    const materialsMap = extractMaterials(file, imagesMetaMap, warnings, includeProceduralShaders);
    const worldsMap = extractWorlds(file, imagesMetaMap);
    const { scenes: blendScenes, activeSceneIndex } = extractScenes(file, objectsMap, worldsMap);
    const collectionInstances = extractCollectionInstances(file, objectsMap);

    // Select scenes to export
    let selectedScenes = blendScenes;
    let targetActiveSceneIdx = activeSceneIndex;
    if (options.sceneName) {
      const foundIdx = blendScenes.findIndex((s) => s.name === options.sceneName);
      if (foundIdx !== -1) {
        targetActiveSceneIdx = foundIdx;
        if (options.allScenes === false) {
          selectedScenes = [blendScenes[foundIdx]];
          targetActiveSceneIdx = 0;
        }
      }
    } else if (options.allScenes === false && blendScenes.length > 0) {
      selectedScenes = [blendScenes[activeSceneIndex] ?? blendScenes[0]];
      targetActiveSceneIdx = 0;
    }

    // Build exact active object / mesh / deform-weight / image dependency sets
    const activeObjAddrs = new Set<bigint>();
    for (const sc of selectedScenes) {
      for (const addr of sc.objectAddresses) {
        const ob = objectsMap.get(addr);
        if (!ob) continue;
        if (!includeHidden && ob.hidden) continue;
        activeObjAddrs.add(addr);
      }
    }
    for (const ci of collectionInstances) {
      if (activeObjAddrs.has(ci.instancerObjectAddress)) {
        for (const mem of ci.members) {
          activeObjAddrs.add(mem.memberObjectAddress);
        }
      }
    }

    // Also include meshes referenced by ParticleSystems / GeometryNodes ObjectInfo / CollectionInfo
    const neededMeshAddrs = new Set<bigint>();
    const deformMeshAddrs = new Set<bigint>();
    const gnHostMeshAddrs = new Set<bigint>();
    for (const obj of objectsMap.values()) {
      const hasFluidMod = obj.modifiers.some(
        (m) => m.type === 'FluidModifierData' || m.type === 'FluidsimModifierData',
      );
      const hasGnMod = obj.modifiers.some((m) => m.type === 'NodesModifierData');
      const isVisibleOrActive = includeHidden || activeObjAddrs.has(obj.address) || hasFluidMod || !source.isPaged;
      if (!isVisibleOrActive) continue;
      if (obj.type === 'MESH' && obj.dataAddress !== 0n) {
        neededMeshAddrs.add(obj.dataAddress);
        if (hasGnMod) gnHostMeshAddrs.add(obj.dataAddress);
        const needsDeform =
          obj.armatureAddress !== 0n ||
          obj.vertexGroupNames.length > 0 ||
          obj.modifiers.some(
            (m) =>
              m.type === 'ArmatureModifierData' ||
              m.type === 'WeightVGMixModifierData' ||
              m.type === 'MaskModifierData' ||
              m.type === 'LatticeModifierData' ||
              m.type === 'CorrectiveSmoothModifierData' ||
              m.type === 'SmoothModifierData' ||
              m.type === 'NodesModifierData' ||
              m.type === 'SolidifyModifierData' ||
              m.type === 'DisplaceModifierData' ||
              m.type === 'SimpleDeformModifierData' ||
              m.type === 'ParticleSystemModifierData' ||
              m.type === 'HookModifierData',
          );
        if (needsDeform) deformMeshAddrs.add(obj.dataAddress);
      }
      if (obj.type === 'CURVES' && obj.dataAddress !== 0n) {
        const cvReader = readPointerStruct(file, obj.dataAddress, 'Curves');
        const surfPtr = cvReader?.ptr('surface') ?? 0n;
        const surfObj = surfPtr !== 0n ? objectsMap.get(surfPtr) : undefined;
        if (surfObj && surfObj.type === 'MESH' && surfObj.dataAddress !== 0n) {
          neededMeshAddrs.add(surfObj.dataAddress);
          deformMeshAddrs.add(surfObj.dataAddress);
        }
      }
    }
    // Include any mesh referenced by particle systems or geo node trees on active objects
    if (source.isPaged) {
      // Only include meshes referenced as ParticleSettings / GeoNodes prototype objects
      for (const pb of file.blocksByCode.get('PA') ?? []) {
        const pr = readBlockStruct(file, pb);
        if (!pr) continue;
        const dupObPtr = pr.ptr('instance_object') || pr.ptr('dup_ob');
        const dupOb = dupObPtr !== 0n ? objectsMap.get(dupObPtr) : undefined;
        if (dupOb && dupOb.type === 'MESH' && dupOb.dataAddress !== 0n) {
          neededMeshAddrs.add(dupOb.dataAddress);
        }
        const dupColPtr = pr.ptr('instance_collection') || pr.ptr('dup_group');
        const col = dupColPtr !== 0n ? readPointerStruct(file, dupColPtr, 'Collection') : null;
        if (col) {
          for (const go of col.listBase('gobject', 'CollectionObject')) {
            const mem = objectsMap.get(go.ptr('ob'));
            if (mem && mem.type === 'MESH' && mem.dataAddress !== 0n) {
              neededMeshAddrs.add(mem.dataAddress);
            }
          }
        }
      }
    }

    // Determine referenced images (materials + worlds + REACHABLE procedural shader image nodes only!)
    // Walking backwards from `outputNodeId` skips disconnected/unused texture blocks (e.g. 19MB backup PNGs).
    const referencedImages = new Set<bigint>();
    for (const mat of materialsMap.values()) {
      if (mat.baseColorTexture) referencedImages.add(mat.baseColorTexture);
      if (mat.normalTexture) referencedImages.add(mat.normalTexture);
      if (mat.metallicTexture) referencedImages.add(mat.metallicTexture);
      if (mat.roughnessTexture) referencedImages.add(mat.roughnessTexture);
      if (mat.occlusionTexture) referencedImages.add(mat.occlusionTexture);
      if (mat.emissiveTexture) referencedImages.add(mat.emissiveTexture);
      if (mat.proceduralShader) {
        const ps = mat.proceduralShader;
        const reachableIds = new Set<string>();
        const inbound = new Map<string, string[]>();
        for (const lk of ps.links) {
          let arr = inbound.get(lk.toNode);
          if (!arr) {
            arr = [];
            inbound.set(lk.toNode, arr);
          }
          arr.push(lk.fromNode);
        }
        const walkIds = (nid: string) => {
          if (reachableIds.has(nid)) return;
          reachableIds.add(nid);
          const srcs = inbound.get(nid);
          if (srcs) {
            for (const s of srcs) walkIds(s);
          }
        };
        if (ps.outputNodeId) {
          walkIds(ps.outputNodeId);
        } else {
          for (const n of ps.nodes) reachableIds.add(n.id);
        }
        for (const n of ps.nodes) {
          if (n.imageAddress && reachableIds.has(n.id)) {
            try {
              referencedImages.add(BigInt(`0x${n.imageAddress}`));
            } catch {
              // ignore
            }
          }
        }
      }
    }
    for (const w of worldsMap.values()) {
      if (w.environment.imageAddress) referencedImages.add(w.environment.imageAddress);
      if (w.cameraBackground?.imageAddress) referencedImages.add(w.cameraBackground.imageAddress);
    }

    const imagesMap = await extractImages(
      file,
      warnings,
      options.resolveExternalAsset,
      options.skipUnusedImages || source.isPaged ? referencedImages : undefined,
    );

    // Suppress EMPTY_MESH warnings on unreferenced rig widget meshes (`WGT-*`) and empty GeoNodes hosts
    const activeVisibleMeshAddrs = new Set<bigint>();
    for (const addr of activeObjAddrs) {
      const o = objectsMap.get(addr);
      if (o?.type === 'MESH' && o.dataAddress !== 0n) activeVisibleMeshAddrs.add(o.dataAddress);
    }
    const ignoreEmptyMeshAddrs = new Set<bigint>();
    for (const mb of file.blocksByCode.get('ME') ?? []) {
      if (!activeVisibleMeshAddrs.has(mb.oldAddress) || gnHostMeshAddrs.has(mb.oldAddress)) {
        ignoreEmptyMeshAddrs.add(mb.oldAddress);
      }
    }

    // 2. Raw Meshes + Curves & 3D Text
    emit('extracting-meshes', 0.56, 'Extracting mesh geometry, curves & 3D text…');
    const rawMeshes = extractRawMeshes(
      file,
      warnings,
      source.isPaged && !includeHidden ? neededMeshAddrs : undefined,
      deformMeshAddrs,
      ignoreEmptyMeshAddrs,
    );
    const { curveRawMeshes, curvePaths } = tessellateCurves
      ? extractCurvesAndText(file, objectsMap)
      : { curveRawMeshes: new Map(), curvePaths: [] };
    for (const [addr, rm] of curveRawMeshes.entries()) {
      if (!rawMeshes.has(addr)) rawMeshes.set(addr, rm);
    }

    // 3. Constraints, Physics
    const constraints = extractConstraints(file, objectsMap);
    const { rigidBodies, pointCaches } = extractPhysics(file, objectsMap);

    // 4. Pure-TS Modifiers, GeoNodes Instancing & Skinning
    // Two-pass order: evaluate standard/deform/weight modifiers FIRST (Pass A), then
    // evaluate `NodesModifierData` (Pass B) so `CollectionInfo` sees modified branch/moss meshes!
    emit('evaluating-modifiers', 0.70, 'Evaluating pure-TS modifiers, skinning & instancing…');
    const meshesMap = new Map<bigint, BlendMeshData>();
    const objectMeshesMap = new Map<bigint, BlendMeshData>();
    const objectRawMeshesMap = new Map<bigint, typeof rawMeshes extends Map<bigint, infer V> ? V : never>();
    const skinBoneIndicesByObjAddr = new Map<bigint, number[]>();
    const geoNodesInstances: GeoNodesInstanceBatch[] = [];
    const geoNodesPrograms: Array<{ objectAddress: bigint; program: ParsedGeoNodesProgram }> = [];
    const oceanSurfacesByObjAddr = new Map<bigint, ParsedOceanSurface[]>();
    const particleEmittersByObjAddr = new Map<bigint, RawParticleEmitterInfo[]>();
    const sharedSkinnedMeshCache = new Map<string, { mesh: BlendMeshData; usedBoneIndices: number[] }>();
    const objectSharedSkinKey = new Map<bigint, string>();
    const activeSceneTimeline = blendScenes[activeSceneIndex]?.timeline;
    let evaluatedModifierCount = 0;

    const createEmptyHostRaw = (obj: (typeof objectsMap extends Map<bigint, infer V> ? V : never)) => ({
      name: obj.name,
      address: obj.dataAddress,
      layout: 'modern-soa' as const,
      totVert: 0,
      totLoop: 0,
      totPoly: 0,
      positionsBlender: new Float32Array(0),
      legacyNormalsBlender: null,
      loopVerts: new Int32Array(0),
      polyLoopStarts: new Int32Array(0),
      polyLoopCounts: new Int32Array(0),
      polyMatIndex: new Int16Array(0),
      polySmooth: new Uint8Array(0),
      loopUVsBlender: null,
      loopColors: null,
      deformWeights: null,
      shapeKeys: [],
      materialSlots: obj.materialOverrides.length > 0 ? [...obj.materialOverrides] : [],
      keyAddress: 0n,
      vertexGroupNames: obj.vertexGroupNames,
    });

    const allModObjects = Array.from(objectsMap.values());
    const passAObjects = allModObjects.filter(
      (o) => !o.modifiers.some((m) => m.type === 'NodesModifierData'),
    );
    const passBObjects = allModObjects.filter((o) =>
      o.modifiers.some((m) => m.type === 'NodesModifierData'),
    );

    for (const passList of [passAObjects, passBObjects]) {
      for (const obj of passList) {
        if (source.isPaged && !includeHidden && !activeObjAddrs.has(obj.address)) continue;
        if (obj.type !== 'MESH' && obj.type !== 'CURVE' && obj.type !== 'FONT') continue;
        const hasGnMod = obj.modifiers.some((m) => m.type === 'NodesModifierData');
        const raw =
          rawMeshes.get(obj.dataAddress) ??
          (obj.type === 'MESH' && hasGnMod ? createEmptyHostRaw(obj) : undefined);
        if (!raw) continue;

        let finalRaw = raw;
        let modified = false;
        if (evaluateModifiers && obj.modifiers.length > 0 && obj.type === 'MESH') {
          try {
            const evalRes = evaluateObjectModifiers(
              file,
              obj,
              raw,
              objectsMap,
              warnings,
              extensions,
              materialsMap,
              rawMeshes,
              activeSceneTimeline,
              objectRawMeshesMap,
            );
            finalRaw = evalRes.mesh;
            modified = evalRes.modified;
            evaluatedModifierCount += evalRes.evaluatedCount;
            if (evalRes.geoNodesBatches.length > 0) {
              geoNodesInstances.push(...evalRes.geoNodesBatches);
            }
            for (const prog of evalRes.geoNodesPrograms) {
              geoNodesPrograms.push({ objectAddress: obj.address, program: prog });
            }
            if (evalRes.oceanSurfaces.length > 0) {
              oceanSurfacesByObjAddr.set(obj.address, evalRes.oceanSurfaces);
            }
            if (evalRes.particleEmitters.length > 0) {
              particleEmittersByObjAddr.set(obj.address, evalRes.particleEmitters);
            }
          } catch (err) {
            warnings.push({
              code: 'MODIFIER_FALLBACK',
              message: `Modifier evaluation fallback on "${obj.name}": ${err instanceof Error ? err.message : String(err)}`,
              objectName: obj.name,
            });
          }
        }

        if (modified) {
          objectRawMeshesMap.set(obj.address, finalRaw);
        }

        if (finalRaw.totPoly <= 0) continue;

        let skinData: { joints: Uint16Array; weights: Float32Array; usedBoneIndices: number[] } | null = null;
        let skinShareKey: string | null = null;
        if (obj.armatureAddress !== 0n && finalRaw.deformWeights) {
          const armObj = objectsMap.get(obj.armatureAddress);
          const armature = armObj ? armaturesMap.get(armObj.dataAddress) : undefined;
          if (armature) {
            // Deduplicate identical skinned characters sharing the exact same unmodified Mesh & identical
            // bone-name layout (even across cloned Armature datablocks — cuts crowd GPU VRAM by 10-15x!)
            const vgKey = obj.vertexGroupNames.length > 0 ? obj.vertexGroupNames.length : (finalRaw.vertexGroupNames?.length ?? 0);
            let boneHash = 2166136261;
            for (let bi = 0; bi < armature.bones.length; bi++) {
              const bn = armature.bones[bi].name;
              for (let ci = 0; ci < bn.length; ci++) {
                boneHash ^= bn.charCodeAt(ci);
                boneHash = Math.imul(boneHash, 16777619) >>> 0;
              }
              boneHash ^= 124;
              boneHash = Math.imul(boneHash, 16777619) >>> 0;
            }
            const candidateKey = !modified
              ? `skin:${raw.address.toString(16)}:${armature.bones.length}:${boneHash.toString(16)}:${vgKey}`
              : null;
            const cachedSkin = candidateKey ? sharedSkinnedMeshCache.get(candidateKey) : undefined;
            if (cachedSkin && candidateKey) {
              skinBoneIndicesByObjAddr.set(obj.address, cachedSkin.usedBoneIndices);
              objectMeshesMap.set(obj.address, cachedSkin.mesh);
              objectSharedSkinKey.set(obj.address, candidateKey);
              continue;
            }
            skinData = computeVertexSkinData(finalRaw, obj, armature);
            if (skinData) {
              skinBoneIndicesByObjAddr.set(obj.address, skinData.usedBoneIndices);
              skinShareKey = candidateKey;
            }
          }
        }

        if (modified || skinData !== null) {
          const built = buildMeshFromRaw(finalRaw, skinData);
          objectMeshesMap.set(obj.address, built);
          if (skinShareKey && skinData) {
            sharedSkinnedMeshCache.set(skinShareKey, {
              mesh: built,
              usedBoneIndices: skinData.usedBoneIndices,
            });
            objectSharedSkinKey.set(obj.address, skinShareKey);
          }
        } else if (!meshesMap.has(raw.address)) {
          meshesMap.set(raw.address, buildMeshFromRaw(raw, null));
        }
      }
    }

    // Evaluate Blender 3.3–5.3+ new-gen `CV` (`Curves`) hair/fur systems with density masks & posed Surface Deform
    if (tessellateCurves && (file.blocksByCode.get('CV')?.length ?? 0) > 0) {
      const hairMeshes = extractHairCurvesAsMeshes(
        file,
        objectsMap,
        rawMeshes,
        armaturesMap,
        materialsMap,
        activeObjAddrs,
        includeHidden,
      );
      for (const [objAddr, hairMesh] of hairMeshes.entries()) {
        objectMeshesMap.set(objAddr, hairMesh);
        const hObj = objectsMap.get(objAddr);
        if (hObj) {
          for (const m of hObj.modifiers) {
            if (m.evaluated) evaluatedModifierCount++;
          }
        }
      }
    }

    for (const [addr, raw] of rawMeshes.entries()) {
      if (!meshesMap.has(addr)) {
        meshesMap.set(addr, buildMeshFromRaw(raw, null));
      }
    }

    // 5. Animations (Legacy & Blender 4.4–5.0 Slotted Actions)
    emit('extracting-animations', 0.84, 'Extracting keyframe animations & slotted actions…');
    const activeSceneFps = blendScenes[activeSceneIndex]?.timeline.effectiveFps ?? 24;
    const blendAnimations = includeAnimations
      ? extractAnimations(file, objectsMap, meshesMap, armaturesMap, activeSceneFps)
      : [];

    // 6. Pack compact, integer-indexed, Transferable `ParsedBlendScene` (ZERO GLB!)
    emit('building-scene', 0.92, 'Packing zero-copy transferable scene buffers…');

    const imageIdByAddr = new Map<bigint, number>();
    const parsedImages: ParsedImage[] = [];
    let packedImageCount = 0;
    for (const img of imagesMap.values()) {
      const id = parsedImages.length;
      imageIdByAddr.set(img.address, id);
      const compactBytes = img.bytes ? detachCompact(img.bytes) : null;
      if (compactBytes) packedImageCount++;
      parsedImages.push({
        id,
        name: img.name,
        filepath: img.filepath,
        packed: img.packed,
        mimeType: img.mimeType,
        colorspace: img.colorspace,
        isHdr: img.isHdr,
        bytes: compactBytes,
        ...(img.udimTiles && img.udimTiles.length > 1
          ? {
              udimTiles: img.udimTiles.map((t) => ({
                tileNumber: t.tileNumber,
                mimeType: t.mimeType,
                bytes: detachCompact(t.bytes),
              })),
            }
          : {}),
      });
    }

    const materialIdByAddr = new Map<bigint, number>();
    const parsedMaterials: ParsedMaterial[] = [];
    let proceduralMaterialCount = 0;
    for (const mat of materialsMap.values()) {
      const id = parsedMaterials.length;
      materialIdByAddr.set(mat.address, id);
      if (mat.proceduralShader?.isProcedural) proceduralMaterialCount++;
      // Bind numeric `imageId` on procedural `ShaderNodeTexImage` nodes so WebGL compiler binds real textures!
      if (mat.proceduralShader) {
        for (const n of mat.proceduralShader.nodes) {
          if (n.imageAddress) {
            try {
              const addr = BigInt(`0x${n.imageAddress}`);
              n.imageId = imageIdByAddr.get(addr) ?? null;
            } catch {
              n.imageId = null;
            }
          }
        }
      }
      const parsedMat: ParsedMaterial = {
        id,
        name: mat.name,
        useNodes: mat.useNodes,
        baseColorFactor: mat.baseColorFactor,
        metallicFactor: mat.metallicFactor,
        roughnessFactor: mat.roughnessFactor,
        emissiveFactor: mat.emissiveFactor,
        emissiveStrength: mat.emissiveStrength,
        alphaMode: mat.alphaMode,
        alphaCutoff: mat.alphaCutoff,
        doubleSided: mat.doubleSided,
        transmissionFactor: mat.transmissionFactor,
        ior: mat.ior,
        clearcoatFactor: mat.clearcoatFactor,
        clearcoatRoughness: mat.clearcoatRoughness,
        specularFactor: mat.specularFactor,
        ...(mat.subsurfaceWeight ? { subsurfaceWeight: mat.subsurfaceWeight } : {}),
        ...(mat.subsurfaceScale ? { subsurfaceScale: mat.subsurfaceScale } : {}),
        ...(mat.subsurfaceRadius ? { subsurfaceRadius: mat.subsurfaceRadius } : {}),
        ...(mat.sheenWeight ? { sheenWeight: mat.sheenWeight } : {}),
        ...(mat.sheenRoughness !== undefined ? { sheenRoughness: mat.sheenRoughness } : {}),
        ...(mat.volumeShader ? { volumeShader: mat.volumeShader } : {}),
        baseColorImageId: mat.baseColorTexture ? (imageIdByAddr.get(mat.baseColorTexture) ?? null) : null,
        baseColorTransform: mat.baseColorTransform,
        normalImageId: mat.normalTexture ? (imageIdByAddr.get(mat.normalTexture) ?? null) : null,
        normalScale: mat.normalScale,
        metallicImageId: mat.metallicTexture ? (imageIdByAddr.get(mat.metallicTexture) ?? null) : null,
        roughnessImageId: mat.roughnessTexture ? (imageIdByAddr.get(mat.roughnessTexture) ?? null) : null,
        occlusionImageId: mat.occlusionTexture ? (imageIdByAddr.get(mat.occlusionTexture) ?? null) : null,
        occlusionStrength: mat.occlusionStrength,
        emissiveImageId: mat.emissiveTexture ? (imageIdByAddr.get(mat.emissiveTexture) ?? null) : null,
        nodeTypes: mat.nodeTypes,
        missingExternalTextures: mat.missingExternalTextures,
        proceduralShader: mat.proceduralShader,
      };

      for (const translator of extensions.getMaterialNodeTranslators()) {
        const ctx = {
          material: parsedMat,
          shaderGraph: parsedMat.proceduralShader ?? undefined,
          images: parsedImages,
          warnings,
        };
        if (!translator.canTranslate(ctx)) continue;
        const res = translator.translate(ctx);
        if (res?.materialPatch) {
          Object.assign(parsedMat, res.materialPatch);
        }
        if (res?.handled) break;
      }

      parsedMaterials.push(parsedMat);
    }

    const cameraIdByAddr = new Map<bigint, number>();
    const parsedCameras: ParsedCamera[] = [];
    for (const cam of camerasMap.values()) {
      const id = parsedCameras.length;
      cameraIdByAddr.set(cam.address, id);
      parsedCameras.push({
        id,
        name: cam.name,
        type: cam.type,
        lens: cam.lens,
        sensorWidth: cam.sensorWidth,
        sensorHeight: cam.sensorHeight,
        sensorFit: cam.sensorFit,
        orthoScale: cam.orthoScale,
        shiftX: cam.shiftX,
        shiftY: cam.shiftY,
        clipStart: cam.clipStart,
        clipEnd: cam.clipEnd,
        dof: {
          enabled: cam.dof.enabled,
          focusDistance: cam.dof.focusDistance,
          focusObjectName: cam.dof.focusObjectName,
          apertureFstop: cam.dof.apertureFstop,
          apertureBlades: cam.dof.apertureBlades,
          apertureRatio: cam.dof.apertureRatio,
          apertureRotation: cam.dof.apertureRotation,
        },
      });
    }

    const lightIdByAddr = new Map<bigint, number>();
    const parsedLights: ParsedLight[] = [];
    let areaLightCount = 0;
    for (const l of lightsMap.values()) {
      const id = parsedLights.length;
      lightIdByAddr.set(l.address, id);
      if (l.type === 'area') areaLightCount++;
      parsedLights.push({
        id,
        name: l.name,
        type: l.type,
        color: l.color,
        intensity: l.intensity,
        range: l.range,
        innerConeAngle: l.innerConeAngle,
        outerConeAngle: l.outerConeAngle,
        shadowSoftSize: l.shadowSoftSize,
        sunAngle: l.sunAngle,
        areaShape: l.areaShape,
        areaSize: l.areaSize,
        areaSizeY: l.areaSizeY,
        blenderType: l.blenderType,
        blenderEnergy: l.blenderEnergy,
      });
    }

    const packWorldBranch = (b: {
      kind: 'solid' | 'environment' | 'sky' | 'gradient';
      color: [number, number, number];
      strength: number;
      imageAddress?: bigint | null;
      imageName?: string;
      imagePath?: string;
      rotationEuler?: [number, number, number];
      sky?: ParsedWorldBranch['sky'];
      gradientStops?: ParsedWorldBranch['gradientStops'];
    }): ParsedWorldBranch => ({
      kind: b.kind,
      color: b.color,
      strength: b.strength,
      imageId: b.imageAddress ? (imageIdByAddr.get(b.imageAddress) ?? null) : null,
      imageName: b.imageName,
      imagePath: b.imagePath,
      rotationEuler: b.rotationEuler,
      sky: b.sky,
      gradientStops: b.gradientStops,
    });

    const worldIdByAddr = new Map<bigint, number>();
    const parsedWorlds: ParsedWorld[] = [];
    for (const w of worldsMap.values()) {
      const id = parsedWorlds.length;
      worldIdByAddr.set(w.address, id);
      parsedWorlds.push({
        id,
        name: w.name,
        useNodes: w.useNodes,
        horizonColor: w.horizonColor,
        environment: packWorldBranch(w.environment),
        cameraBackground: w.cameraBackground ? packWorldBranch(w.cameraBackground) : null,
        hasLightPathSplit: w.hasLightPathSplit,
      });
    }

    const armatureIdByAddr = new Map<bigint, number>();
    const armatureIdByObjAddr = new Map<bigint, number>();
    const parsedArmatures: ParsedArmature[] = [];
    const buildParsedArmature = (
      arm: (typeof armaturesMap extends Map<bigint, infer V> ? V : never),
      poseChannels?: Map<string, import('../core/types.js').BlendPoseChannelData>,
    ): number => {
      const id = parsedArmatures.length;
      const idxByName = new Map<string, number>();
      arm.bones.forEach((b, i) => idxByName.set(b.name, i));
      const localMats = computePosedBoneLocalMatricesBlender(arm, poseChannels);
      parsedArmatures.push({
        id,
        name: arm.name,
        bones: arm.bones.map((b, i) => ({
          name: b.name,
          parentIndex: b.parentName !== null ? (idxByName.get(b.parentName) ?? -1) : -1,
          localMatrixYUp: new Float32Array(blenderMatrixToYUp(localMats[i])),
        })),
      });
      return id;
    };
    for (const obj of objectsMap.values()) {
      if (obj.type !== 'ARMATURE' || obj.dataAddress === 0n) continue;
      const arm = armaturesMap.get(obj.dataAddress);
      if (!arm) continue;
      const id = buildParsedArmature(arm, obj.poseChannels);
      armatureIdByObjAddr.set(obj.address, id);
      if (!armatureIdByAddr.has(arm.address)) armatureIdByAddr.set(arm.address, id);
    }
    for (const arm of armaturesMap.values()) {
      if (!armatureIdByAddr.has(arm.address)) {
        armatureIdByAddr.set(arm.address, buildParsedArmature(arm));
      }
    }

    const parsedMeshIdByKey = new Map<string, number>();
    const parsedMeshes: ParsedMesh[] = [];
    let totalPrimitives = 0;
    let totalVertices = 0;
    let totalTriangles = 0;
    let totalShapeKeys = 0;

    const ensureParsedMesh = (mesh: BlendMeshData, cacheKey: string): number => {
      const existing = parsedMeshIdByKey.get(cacheKey);
      if (existing !== undefined) return existing;
      const id = parsedMeshes.length;
      parsedMeshIdByKey.set(cacheKey, id);

      totalPrimitives += mesh.primitives.length;
      totalVertices += mesh.vertexCount;
      totalTriangles += mesh.triangleCount;
      totalShapeKeys += mesh.shapeKeyNames.length;

      let bMinX = Infinity, bMinY = Infinity, bMinZ = Infinity;
      let bMaxX = -Infinity, bMaxY = -Infinity, bMaxZ = -Infinity;
      for (const p of mesh.primitives) {
        if (p.min[0] < bMinX) bMinX = p.min[0];
        if (p.min[1] < bMinY) bMinY = p.min[1];
        if (p.min[2] < bMinZ) bMinZ = p.min[2];
        if (p.max[0] > bMaxX) bMaxX = p.max[0];
        if (p.max[1] > bMaxY) bMaxY = p.max[1];
        if (p.max[2] > bMaxZ) bMaxZ = p.max[2];
      }
      const hasBounds = Number.isFinite(bMinX) && Number.isFinite(bMaxX);

      parsedMeshes.push({
        id,
        cacheKey,
        name: mesh.name,
        layout: mesh.layout,
        vertexCount: mesh.vertexCount,
        polygonCount: mesh.polygonCount,
        triangleCount: mesh.triangleCount,
        hasUVs: mesh.hasUVs,
        hasVertexColors: mesh.hasVertexColors,
        hasSkinning: mesh.hasSkinning,
        shapeKeyNames: mesh.shapeKeyNames,
        shapeKeyDefaults: mesh.shapeKeyDefaults,
        materialIds: mesh.materialSlots.map((a) => (a ? (materialIdByAddr.get(a) ?? null) : null)),
        bboxMin: hasBounds ? [bMinX, bMinY, bMinZ] : undefined,
        bboxMax: hasBounds ? [bMaxX, bMaxY, bMaxZ] : undefined,
        primitives: mesh.primitives.map((p) => ({
          materialSlot: p.materialSlot,
          positions: p.positions,
          normals: p.normals,
          uvs: p.uvs,
          colors: p.colors,
          joints: p.joints,
          weights: p.weights,
          morphTargets: p.morphTargets.map((mt) => ({
            name: mt.name,
            weight: mt.weight,
            positionDeltas: mt.positionDeltas,
          })),
          indices: p.indices,
          customAttributes: p.customAttributes,
        })),
      });
      return id;
    };

    const resolveObjectMaterialIds = (
      mesh: BlendMeshData,
      obj?: { materialOverrides: (bigint | null)[]; materialBits: number[] },
    ): (number | null)[] => {
      const slotCount = Math.max(mesh.materialSlots.length, obj?.materialOverrides.length ?? 0);
      const out: (number | null)[] = new Array(slotCount);
      for (let i = 0; i < slotCount; i++) {
        const meshMat = mesh.materialSlots[i] ?? null;
        const objMat = obj?.materialOverrides[i] ?? null;
        const useObj = obj ? ((obj.materialBits[i] ?? 0) & 1) !== 0 : false;
        const addr = useObj ? objMat ?? meshMat : meshMat ?? objMat;
        out[i] = addr ? (materialIdByAddr.get(addr) ?? null) : null;
      }
      return out;
    };

    const parsedScenes: ParsedSceneDescriptor[] = [];
    const globalNodeIdByObjAddr = new Map<bigint, number>();
    let totalExportedObjects = 0;
    let totalGeoNodesInstances = 0;
    let totalFluidDomains = 0;
    let totalVolumes = 0;
    let totalOceans = 0;
    let totalParticleEmitters = 0;

    for (let sIdx = 0; sIdx < selectedScenes.length; sIdx++) {
      const sc = selectedScenes[sIdx];
      const sceneGravYUp = sc.rigidBodyWorld?.gravityGltf;
      const sceneGravBlender: [number, number, number] = sceneGravYUp
        ? [sceneGravYUp[0], -sceneGravYUp[2], sceneGravYUp[1]]
        : [0, 0, -9.81];
      const { simulations: sceneFluidSims, domainObjectAddresses } = extractSceneFluidSimulations(
        file,
        sc.objectAddresses,
        objectsMap,
        rawMeshes,
        sceneGravBlender,
      );
      totalFluidDomains += sceneFluidSims.length;

      const gasDomainAddrs = new Set<bigint>();
      for (const sim of sceneFluidSims) {
        if (sim.domainType === 'GAS') {
          const domObj = Array.from(objectsMap.values()).find((o) => o.name === sim.domainObjectName);
          if (domObj) gasDomainAddrs.add(domObj.address);
        }
      }

      const sceneObjSet = new Set<bigint>();
      for (const addr of sc.objectAddresses) {
        const ob = objectsMap.get(addr);
        if (!ob) continue;
        // Always retain active Liquid Domain objects even if `hide_render` (restrictflag=4) was set in Blender!
        if (!includeHidden && ob.hidden && !domainObjectAddresses.has(addr)) continue;
        sceneObjSet.add(addr);
      }

      const nodeIdByObjAddr = new Map<bigint, number>();
      const orderedAddrs = Array.from(sceneObjSet);
      orderedAddrs.forEach((addr, idx) => {
        nodeIdByObjAddr.set(addr, idx);
        if (!globalNodeIdByObjAddr.has(addr)) globalNodeIdByObjAddr.set(addr, idx);
      });

      const nodes: ParsedSceneNode[] = [];
      for (const addr of orderedAddrs) {
        const obj = objectsMap.get(addr)!;
        const nodeId = nodeIdByObjAddr.get(addr)!;
        const hasParentInScene = obj.parentAddress !== 0n && sceneObjSet.has(obj.parentAddress);
        const parentId = hasParentInScene ? (nodeIdByObjAddr.get(obj.parentAddress) ?? -1) : -1;

        let parentBoneName: string | undefined;
        let localBlender = obj.matrixWorldBlender;
        if (hasParentInScene) {
          const parentObj = objectsMap.get(obj.parentAddress)!;
          if (obj.partype === 7 && obj.parsubstr && parentObj.type === 'ARMATURE') {
            parentBoneName = obj.parsubstr;
            const poseCh = parentObj.poseChannels.get(obj.parsubstr);
            const armData = armaturesMap.get(parentObj.dataAddress);
            const boneData = armData?.bones.find((b) => b.name === obj.parsubstr);
            const boneMat =
              poseCh && poseCh.poseMatrixBlender.length === 16
                ? poseCh.poseMatrixBlender
                : boneData?.armMatrixBlender;
            const boneWorld = boneMat ? mat4Multiply(parentObj.matrixWorldBlender, boneMat) : parentObj.matrixWorldBlender;
            const invBoneWorld = mat4Invert(boneWorld);
            localBlender = invBoneWorld ? mat4Multiply(invBoneWorld, obj.matrixWorldBlender) : obj.matrixLocalBlender;
          } else {
            const invParent = mat4Invert(parentObj.matrixWorldBlender);
            localBlender = invParent ? mat4Multiply(invParent, obj.matrixWorldBlender) : obj.matrixLocalBlender;
          }
        }

        const isCamera = includeCameras && obj.type === 'CAMERA' && camerasMap.has(obj.dataAddress);
        const isLight = includeLights && obj.type === 'LIGHT' && lightsMap.has(obj.dataAddress);
        const isArmature = obj.type === 'ARMATURE' && armaturesMap.has(obj.dataAddress);

        const localYUp =
          isCamera || isLight
            ? blenderCameraOrLightMatrixToYUp(localBlender)
            : blenderMatrixToYUp(localBlender);

        let meshId: number | null = null;
        let materialIds: (number | null)[] = [];
        let skin: ParsedSceneNode['skin'] = null;

        if (
          !gasDomainAddrs.has(obj.address) &&
          (obj.type === 'MESH' || obj.type === 'CURVE' || obj.type === 'CURVES' || obj.type === 'FONT')
        ) {
          const evalMesh = objectMeshesMap.get(obj.address) ?? meshesMap.get(obj.dataAddress);
          if (evalMesh && evalMesh.primitives.length > 0) {
            const sharedSkinKey = objectSharedSkinKey.get(obj.address);
            const cacheKey = sharedSkinKey
              ? sharedSkinKey
              : objectMeshesMap.has(obj.address)
                ? `ob:${obj.address.toString(16)}`
                : `me:${evalMesh.address.toString(16)}`;
            meshId = ensureParsedMesh(evalMesh, cacheKey);
            materialIds = resolveObjectMaterialIds(evalMesh, obj);

            if (evalMesh.hasSkinning && obj.armatureAddress !== 0n && sceneObjSet.has(obj.armatureAddress)) {
              const armObj = objectsMap.get(obj.armatureAddress);
              const armData = armObj ? armaturesMap.get(armObj.dataAddress) : undefined;
              const armId = armObj
                ? (armatureIdByObjAddr.get(armObj.address) ?? (armData ? armatureIdByAddr.get(armData.address) : undefined))
                : undefined;
              const armNodeId = nodeIdByObjAddr.get(obj.armatureAddress);
              if (armObj && armData && armId !== undefined && armNodeId !== undefined) {
                const usedBones = skinBoneIndicesByObjAddr.get(obj.address);
                skin = {
                  armatureNodeId: armNodeId,
                  armatureId: armId,
                  inverseBindMatrices: computeInverseBindMatricesGltf(
                    armData,
                    obj.matrixWorldBlender,
                    armObj.matrixWorldBlender,
                    usedBones,
                  ),
                  ...(usedBones ? { boneIndices: usedBones } : {}),
                };
              }
            }
          }
        }

        nodes.push({
          id: nodeId,
          name: obj.name,
          blenderType: obj.type,
          parentId,
          ...(parentBoneName ? { parentBoneName } : {}),
          localMatrixYUp: new Float32Array(localYUp),
          meshId,
          materialIds,
          cameraId: isCamera ? (cameraIdByAddr.get(obj.dataAddress) ?? null) : null,
          lightId: isLight ? (lightIdByAddr.get(obj.dataAddress) ?? null) : null,
          armatureId: isArmature
            ? (armatureIdByObjAddr.get(obj.address) ?? armatureIdByAddr.get(obj.dataAddress) ?? null)
            : null,
          skin,
          collections: obj.collections,
          modifiers: obj.modifiers,
          hidden: obj.hidden,
          visibleViewport: obj.visibleViewport,
          visibleRender: obj.visibleRender,
          customProperties: obj.customProperties,
        });
        totalExportedObjects++;
      }

      if (expandCollectionInstances && collectionInstances.length > 0) {
        for (const ci of collectionInstances) {
          if (!sceneObjSet.has(ci.instancerObjectAddress)) continue;
          for (let mi = 0; mi < ci.members.length; mi++) {
            const mem = ci.members[mi];
            const memObj = objectsMap.get(mem.memberObjectAddress);
            const memMesh =
              objectMeshesMap.get(mem.memberObjectAddress) ?? meshesMap.get(mem.meshAddress);
            if (!memMesh || memMesh.primitives.length === 0) continue;
            const cacheKey = objectMeshesMap.has(mem.memberObjectAddress)
              ? `ob:${mem.memberObjectAddress.toString(16)}`
              : `me:${memMesh.address.toString(16)}`;
            const meshId = ensureParsedMesh(memMesh, cacheKey);
            const materialIds = resolveObjectMaterialIds(memMesh, memObj);

            nodes.push({
              id: nodes.length,
              name: `${ci.instancerObjectName}_${mem.memberObjectName}_${mi}`,
              blenderType: 'COLLECTION_INSTANCE_MEMBER',
              parentId: -1,
              localMatrixYUp: new Float32Array(blenderMatrixToYUp(mem.matrixWorldBlender)),
              meshId,
              materialIds,
              cameraId: null,
              lightId: null,
              armatureId: null,
              skin: null,
              collections: [ci.collectionName],
              modifiers: [],
              hidden: false,
              visibleViewport: true,
              visibleRender: true,
              customProperties: memObj?.customProperties ?? {},
              isCollectionInstanceMember: true,
            });
          }
        }
      }

      const sceneGeoBatches: ParsedSceneDescriptor['geoNodesBatches'] = [];
      for (const batch of geoNodesInstances) {
        const sourceInScene = Array.from(sceneObjSet).some(
          (a) => objectsMap.get(a)?.name === batch.sourceObjectName,
        );
        if (!sourceInScene) continue;
        const protoObj = objectsMap.get(batch.instanceObjectAddress);
        const protoMesh =
          objectMeshesMap.get(batch.instanceObjectAddress) ?? meshesMap.get(batch.instanceMeshAddress);
        if (!protoMesh || protoMesh.primitives.length === 0) continue;
        const cacheKey = objectMeshesMap.has(batch.instanceObjectAddress)
          ? `ob:${batch.instanceObjectAddress.toString(16)}`
          : `me:${protoMesh.address.toString(16)}`;
        const meshId = ensureParsedMesh(protoMesh, cacheKey);
        totalGeoNodesInstances += batch.count;
        sceneGeoBatches.push({
          sourceObjectName: batch.sourceObjectName,
          nodeGroupName: batch.nodeGroupName,
          meshId,
          materialIds: resolveObjectMaterialIds(protoMesh, protoObj),
          count: batch.count,
          matricesYUp: batch.matricesGltf,
        });
      }

      const flatCollections: string[] = [];
      const walkCols = (cols: typeof sc.collections) => {
        for (const c of cols) {
          flatCollections.push(c.name);
          walkCols(c.children);
        }
      };
      walkCols(sc.collections);

      const materialIdByName: Record<string, number> = {};
      for (const pm of parsedMaterials) {
        if (pm.name) materialIdByName[pm.name] = pm.id;
      }
      const sceneGeoPrograms: ParsedGeoNodesProgram[] = [];
      for (const entry of geoNodesPrograms) {
        if (!sceneObjSet.has(entry.objectAddress)) continue;
        entry.program.materialIdByName = materialIdByName;
        sceneGeoPrograms.push(entry.program);
      }

      const sceneVolumes = buildSceneVolumes(
        file,
        sc.objectAddresses,
        objectsMap,
        volumesMap,
        materialsMap,
        materialIdByAddr,
        nodeIdByObjAddr,
        sceneFluidSims,
      );
      totalVolumes += sceneVolumes.length;

      const sceneOceans: ParsedOceanSurface[] = [];
      for (const addr of sceneObjSet) {
        const oc = oceanSurfacesByObjAddr.get(addr);
        if (oc) sceneOceans.push(...oc);
      }
      totalOceans += sceneOceans.length;

      const sceneEmitters: ParsedParticleEmitter[] = [];
      for (const addr of sc.objectAddresses) {
        const ems = particleEmittersByObjAddr.get(addr);
        if (!ems) continue;
        for (const em of ems) {
          let protoMeshId: number | null = null;
          let protoMatIds: (number | null)[] = [];
          if (em.prototypeObjectAddress !== 0n) {
            const pObj = objectsMap.get(em.prototypeObjectAddress);
            const pMesh = objectMeshesMap.get(em.prototypeObjectAddress) ?? meshesMap.get(em.prototypeMeshAddress);
            if (pMesh && pMesh.primitives.length > 0) {
              const pKey = objectMeshesMap.has(em.prototypeObjectAddress)
                ? `ob:${em.prototypeObjectAddress.toString(16)}`
                : `me:${pMesh.address.toString(16)}`;
              protoMeshId = ensureParsedMesh(pMesh, pKey);
              protoMatIds = resolveObjectMaterialIds(pMesh, pObj);
            }
          }
          sceneEmitters.push({
            objectName: em.objectName,
            name: em.name,
            isHair: em.isHair,
            count: em.count,
            startFrame: em.startFrame,
            endFrame: em.endFrame,
            lifetime: em.lifetime,
            lifetimeRandom: em.lifetimeRandom,
            normalVelocity: em.normalVelocity,
            randomVelocity: em.randomVelocity,
            size: em.size,
            randSize: em.randSize,
            gravityFactor: em.gravityFactor,
            seed: em.seed,
            prototypeMeshId: protoMeshId,
            prototypeMaterialIds: protoMatIds,
            spawnPositionsYUp: em.spawnPositionsYUp,
            spawnNormalsYUp: em.spawnNormalsYUp,
          });
        }
      }
      totalParticleEmitters += sceneEmitters.length;

      parsedScenes.push({
        id: sIdx,
        name: sc.name,
        activeCameraNodeId:
          sc.activeCameraAddress !== 0n ? (nodeIdByObjAddr.get(sc.activeCameraAddress) ?? null) : null,
        worldId: sc.worldAddress !== 0n ? (worldIdByAddr.get(sc.worldAddress) ?? null) : null,
        renderWidth: sc.renderWidth,
        renderHeight: sc.renderHeight,
        worldColor: sc.worldColor,
        colorManagement: sc.colorManagement,
        timeline: sc.timeline,
        compositor: sc.compositor,
        rigidBodyWorld: sc.rigidBodyWorld,
        collections: flatCollections,
        customProperties: sc.customProperties,
        nodes,
        geoNodesBatches: sceneGeoBatches,
        geoNodesPrograms: sceneGeoPrograms,
        fluidSimulations: sceneFluidSims,
        volumes: sceneVolumes,
        oceanSurfaces: sceneOceans,
        particleEmitters: sceneEmitters,
        curvePaths: curvePaths
          .filter((cp) => sceneObjSet.has(cp.objectAddress) && cp.pointCount >= 2)
          .map((cp) => ({
            name: cp.name,
            objectName: cp.objectName,
            closed: cp.closed,
            isText: cp.isText,
            textContent: cp.textContent,
            pointCount: cp.pointCount,
            pointsYUp: cp.pointsGltf,
          })),
        pointCaches: pointCaches
          .filter((pc) => sceneObjSet.has(pc.objectAddress))
          .map((pc) => ({
            objectName: pc.objectName,
            cacheName: pc.cacheName,
            source: pc.source,
            startFrame: pc.startFrame,
            endFrame: pc.endFrame,
            step: pc.step,
            pointCount: pc.pointCount,
            frames: pc.frames,
            positionsYUp: pc.positionsGltf,
          })),
        rigidBodies: rigidBodies
          .filter((rb) => sceneObjSet.has(rb.objectAddress))
          .map(({ objectAddress: _a, ...rest }) => rest),
        constraints: constraints
          .filter((c) => sceneObjSet.has(c.ownerObjectAddress))
          .map(({ ownerObjectAddress: _oa, targetObjectAddress: _ta, ...rest }) => rest),
      });
    }

    if (parsedScenes.length === 0) {
      parsedScenes.push({
        id: 0,
        name: 'Scene',
        activeCameraNodeId: null,
        worldId: null,
        renderWidth: 1920,
        renderHeight: 1080,
        worldColor: [0.05, 0.05, 0.05],
        colorManagement: {
          viewTransform: 'AgX',
          look: 'None',
          exposure: 0,
          exposureMultiplier: 1,
          gamma: 1,
          displayDevice: 'sRGB',
        },
        timeline: {
          fps: 24,
          fpsBase: 1,
          effectiveFps: 24,
          startFrame: 1,
          endFrame: 250,
          currentFrame: 1,
          renderEngine: 'BLENDER_EEVEE',
        },
        compositor: null,
        rigidBodyWorld: null,
        collections: [],
        customProperties: {},
        nodes: [],
        geoNodesBatches: [],
        geoNodesPrograms: [],
        fluidSimulations: [],
        curvePaths: [],
        pointCaches: [],
        rigidBodies: [],
        constraints: [],
      });
      targetActiveSceneIdx = 0;
    }

    const parsedAnimations: ParsedAnimationClip[] = [];
    for (const clip of blendAnimations) {
      const tracks: ParsedAnimationTrack[] = [];
      for (const ch of clip.channels) {
        if (
          ch.property !== 'translation' &&
          ch.property !== 'rotation' &&
          ch.property !== 'scale' &&
          ch.property !== 'weights' &&
          ch.property !== 'lens' &&
          ch.property !== 'dofFocusDistance'
        ) {
          continue;
        }
        tracks.push({
          targetType: ch.targetType,
          targetNodeId: globalNodeIdByObjAddr.get(ch.targetObjectAddress) ?? -1,
          targetName: ch.targetName,
          boneName: ch.boneName,
          property: ch.property,
          times: ch.times,
          values: ch.values,
          interpolation: ch.interpolation,
        });
      }
      if (tracks.length > 0) {
        parsedAnimations.push({
          name: clip.name,
          format: clip.format,
          duration: clip.duration,
          tracks,
          ...(clip.isLibraryAction ? { isLibraryAction: true } : {}),
        });
      }
    }

    let totalCustomProperties = 0;
    for (const sc of parsedScenes) {
      totalCustomProperties += Object.keys(sc.customProperties).length;
      for (const n of sc.nodes) {
        totalCustomProperties += Object.keys(n.customProperties).length;
      }
    }

    const parseMs = +(nowMs() - t0).toFixed(2);
    void mat4Identity;

    const parsedResult: ParsedBlendScene = {
      header,
      activeSceneIndex: Math.min(targetActiveSceneIdx, parsedScenes.length - 1),
      images: parsedImages,
      materials: parsedMaterials,
      meshes: parsedMeshes,
      cameras: parsedCameras,
      lights: parsedLights,
      worlds: parsedWorlds,
      armatures: parsedArmatures,
      scenes: parsedScenes,
      animations: parsedAnimations,
      warnings,
      stats: {
        inputBytes,
        uncompressedBytes: source.byteLength,
        parseMs,
        sceneCount: parsedScenes.length,
        objectCount: totalExportedObjects,
        meshCount: parsedMeshes.length,
        primitiveCount: totalPrimitives,
        vertexCount: totalVertices,
        triangleCount: totalTriangles,
        materialCount: parsedMaterials.length,
        proceduralMaterialCount,
        imageCount: parsedImages.length,
        packedImageCount,
        cameraCount: parsedCameras.length,
        lightCount: parsedLights.length,
        areaLightCount,
        armatureCount: parsedArmatures.length,
        animationCount: parsedAnimations.length,
        shapeKeyCount: totalShapeKeys,
        evaluatedModifierCount,
        geoNodesInstanceCount: totalGeoNodesInstances,
        fluidDomainCount: totalFluidDomains,
        volumeCount: totalVolumes,
        oceanCount: totalOceans,
        particleEmitterCount: totalParticleEmitters,
        rigidBodyCount: rigidBodies.length,
        pointCacheCount: pointCaches.length,
        curveCount: curvePaths.length,
        collectionInstanceCount: collectionInstances.length,
        constraintCount: constraints.length,
        customPropertyCount: totalCustomProperties,
      },
    };

    for (const adapter of extensions.getAnimationRigAdapters()) {
      const ctx = {
        parsed: parsedResult,
        animations: parsedResult.animations,
        armatures: parsedResult.armatures,
        warnings,
      };
      if (adapter.supports(ctx) && adapter.preprocessClips) {
        parsedResult.animations = adapter.preprocessClips(ctx);
        parsedResult.stats.animationCount = parsedResult.animations.length;
      }
    }

    return parsedResult;
  } finally {
    source.dispose();
  }
}
