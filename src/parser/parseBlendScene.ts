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
  ParsedImage,
  ParsedLight,
  ParsedMaterial,
  ParsedMesh,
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
import { decompressBlend, decompressBlendAsync, type DecompressOptions } from './decompress.js';
import { buildMeshFromRaw, extractRawMeshes } from './geometry.js';
import { parseBlendHeader } from './header.js';
import { extractImages, type ExternalAssetResolver } from './images.js';
import { extractLights } from './lights.js';
import { extractMaterials } from './materials.js';
import { evaluateObjectModifiers } from './modifiers.js';
import { extractPhysics } from './physics.js';
import { computeInverseBindMatricesGltf, computeVertexSkinData, extractArmatures } from './rigging.js';
import { extractObjects, extractScenes } from './scene.js';
import { parseSdna } from './sdna.js';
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
  const { bytes, compression } = decompressBlend(input, decompressOpts);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const header = parseBlendHeader(bytes, compression);
  const { blocks, blockByAddress, localBlocksByOwner, blocksByCode } = parseBlocks(
    bytes,
    view,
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
  const dna = parseSdna(bytes, dnaBlocks[0], header);

  return {
    bytes,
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
 * Supports progressive stage reporting via `onProgress`, pluggable Gzip/Zstd decompressors,
 * and typed extension hooks without ever throwing on partial Blender features.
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

  emit('decompressing', 0.15, 'Decompressing .blend binary payload…');
  const { bytes, compression } = await decompressBlendAsync(input, {
    decompressZstd: options.decompressZstd,
    decompressGzip: options.decompressGzip,
    allowBuiltinZstd: options.allowBuiltinZstd,
  });
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  emit('parsing-header', 0.25, 'Reading .blend header and BHead blocks…');
  const header = parseBlendHeader(bytes, compression);
  const { blocks, blockByAddress, localBlocksByOwner, blocksByCode } = parseBlocks(
    bytes,
    view,
    header,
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
  const dna = parseSdna(bytes, dnaBlocks[0], header);
  const extensions = options.extensions ?? defaultExtensionRegistry;

  const file: BlendFile = {
    bytes,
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

  // 1. Images, Materials, Lights, Worlds, Cameras, Objects, Scenes
  emit('extracting-materials', 0.44, 'Extracting packed images, PBR materials, lights & world…');
  const imagesMap = await extractImages(file, warnings, options.resolveExternalAsset);
  const materialsMap = extractMaterials(file, imagesMap, warnings, includeProceduralShaders);
  const camerasMap = extractCameras(file);
  const lightsMap = extractLights(file);
  const worldsMap = extractWorlds(file, imagesMap);
  const objectsMap = extractObjects(file);
  const { scenes: blendScenes, activeSceneIndex } = extractScenes(file, objectsMap, worldsMap);
  const armaturesMap = extractArmatures(file);

  // 2. Raw Meshes + Curves & 3D Text
  emit('extracting-meshes', 0.56, 'Extracting mesh geometry, curves & 3D text…');
  const rawMeshes = extractRawMeshes(file, warnings);
  const { curveRawMeshes, curvePaths } = tessellateCurves
    ? extractCurvesAndText(file, objectsMap)
    : { curveRawMeshes: new Map(), curvePaths: [] };
  for (const [addr, rm] of curveRawMeshes.entries()) {
    if (!rawMeshes.has(addr)) rawMeshes.set(addr, rm);
  }

  // 3. Collection Instances, Constraints, Physics
  const collectionInstances = extractCollectionInstances(file, objectsMap);
  const constraints = extractConstraints(file, objectsMap);
  const { rigidBodies, pointCaches } = extractPhysics(file, objectsMap);

  // 4. Pure-TS Modifiers, GeoNodes Instancing & Skinning
  emit('evaluating-modifiers', 0.70, 'Evaluating pure-TS modifiers, skinning & instancing…');
  const meshesMap = new Map<bigint, BlendMeshData>();
  const objectMeshesMap = new Map<bigint, BlendMeshData>();
  const geoNodesInstances: GeoNodesInstanceBatch[] = [];
  let evaluatedModifierCount = 0;

  for (const obj of objectsMap.values()) {
    if (obj.type !== 'MESH' && obj.type !== 'CURVE' && obj.type !== 'FONT') continue;
    const raw = rawMeshes.get(obj.dataAddress);
    if (!raw) continue;

    let finalRaw = raw;
    let modified = false;
    if (evaluateModifiers && obj.modifiers.length > 0 && obj.type === 'MESH') {
      try {
        const evalRes = evaluateObjectModifiers(file, obj, raw, objectsMap, warnings, extensions);
        finalRaw = evalRes.mesh;
        modified = evalRes.modified;
        evaluatedModifierCount += evalRes.evaluatedCount;
        if (evalRes.geoNodesBatches.length > 0) {
          geoNodesInstances.push(...evalRes.geoNodesBatches);
        }
      } catch (err) {
        warnings.push({
          code: 'MODIFIER_FALLBACK',
          message: `Modifier evaluation fallback on "${obj.name}": ${err instanceof Error ? err.message : String(err)}`,
          objectName: obj.name,
        });
      }
    }

    let skinData: { joints: Uint16Array; weights: Float32Array } | null = null;
    if (obj.armatureAddress !== 0n && finalRaw.deformWeights) {
      const armObj = objectsMap.get(obj.armatureAddress);
      const armature = armObj ? armaturesMap.get(armObj.dataAddress) : undefined;
      if (armature) {
        skinData = computeVertexSkinData(finalRaw, obj, armature);
      }
    }

    if (modified || skinData !== null) {
      objectMeshesMap.set(obj.address, buildMeshFromRaw(finalRaw, skinData));
    } else if (!meshesMap.has(raw.address)) {
      meshesMap.set(raw.address, buildMeshFromRaw(raw, null));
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
    });
  }

  const materialIdByAddr = new Map<bigint, number>();
  const parsedMaterials: ParsedMaterial[] = [];
  let proceduralMaterialCount = 0;
  for (const mat of materialsMap.values()) {
    const id = parsedMaterials.length;
    materialIdByAddr.set(mat.address, id);
    if (mat.proceduralShader?.isProcedural) proceduralMaterialCount++;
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

    // Allow registered MaterialNodeTranslator plugins to patch engine-agnostic PBR properties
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
    kind: 'solid' | 'environment' | 'sky';
    color: [number, number, number];
    strength: number;
    imageAddress?: bigint | null;
    imageName?: string;
    imagePath?: string;
    rotationEuler?: [number, number, number];
    sky?: ParsedWorldBranch['sky'];
  }): ParsedWorldBranch => ({
    kind: b.kind,
    color: b.color,
    strength: b.strength,
    imageId: b.imageAddress ? (imageIdByAddr.get(b.imageAddress) ?? null) : null,
    imageName: b.imageName,
    imagePath: b.imagePath,
    rotationEuler: b.rotationEuler,
    sky: b.sky,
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
  const parsedArmatures: ParsedArmature[] = [];
  for (const arm of armaturesMap.values()) {
    const id = parsedArmatures.length;
    armatureIdByAddr.set(arm.address, id);
    const idxByName = new Map<string, number>();
    arm.bones.forEach((b, i) => idxByName.set(b.name, i));
    parsedArmatures.push({
      id,
      name: arm.name,
      bones: arm.bones.map((b) => ({
        name: b.name,
        parentIndex: b.parentName !== null ? (idxByName.get(b.parentName) ?? -1) : -1,
        localMatrixYUp: new Float32Array(blenderMatrixToYUp(b.localMatrixBlender)),
      })),
    });
  }

  // Deduplicated mesh registry (keyed by `me:<addr>` or `ob:<addr>` for uniquely modified meshes)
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

  const parsedScenes: ParsedSceneDescriptor[] = [];
  const globalNodeIdByObjAddr = new Map<bigint, number>();
  let totalExportedObjects = 0;
  let totalGeoNodesInstances = 0;

  for (let sIdx = 0; sIdx < selectedScenes.length; sIdx++) {
    const sc = selectedScenes[sIdx];
    const sceneObjSet = new Set<bigint>();
    for (const addr of sc.objectAddresses) {
      const ob = objectsMap.get(addr);
      if (!ob) continue;
      if (!includeHidden && ob.hidden) continue;
      sceneObjSet.add(addr);
    }

    // Build flat node list with local Y-up matrices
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

      // Compute Blender local matrix relative to parent (or world if root)
      let localBlender = obj.matrixWorldBlender;
      if (hasParentInScene) {
        const parentObj = objectsMap.get(obj.parentAddress)!;
        const invParent = mat4Invert(parentObj.matrixWorldBlender);
        localBlender = invParent ? mat4Multiply(invParent, obj.matrixWorldBlender) : obj.matrixLocalBlender;
      }

      const isCamera = includeCameras && obj.type === 'CAMERA' && camerasMap.has(obj.dataAddress);
      const isLight = includeLights && obj.type === 'LIGHT' && lightsMap.has(obj.dataAddress);
      const isArmature = obj.type === 'ARMATURE' && armaturesMap.has(obj.dataAddress);

      // Cameras & Lights at root use direct C * M_blender so Three.js local -Z/+Y aligns cleanly.
      // If a camera or light is parented under a Y-up similarity-converted node, we bake the extra C^-1
      // on a child or adjust the local matrix: C * (M_parent^-1 * M_world) vs C * M_parent^-1 * C^-1 * (C * M_local).
      // Specifically: M_world_cam_yup = C * M_world_b = (C * M_parent_b * C^-1) * (C * M_local_b) !
      // Notice how clean that identity is: parent world in Y-up is `C * M_parent * C^-1`, so multiplying by
      // `C * M_local` on the right yields `C * M_parent * M_local = C * M_world`!
      const localYUp =
        isCamera || isLight
          ? blenderCameraOrLightMatrixToYUp(localBlender)
          : blenderMatrixToYUp(localBlender);

      let meshId: number | null = null;
      let materialIds: (number | null)[] = [];
      let skin: ParsedSceneNode['skin'] = null;

      if (obj.type === 'MESH' || obj.type === 'CURVE' || obj.type === 'FONT') {
        const evalMesh = objectMeshesMap.get(obj.address) ?? meshesMap.get(obj.dataAddress);
        if (evalMesh && evalMesh.primitives.length > 0) {
          const cacheKey = objectMeshesMap.has(obj.address)
            ? `ob:${obj.address.toString(16)}`
            : `me:${evalMesh.address.toString(16)}`;
          meshId = ensureParsedMesh(evalMesh, cacheKey);
          materialIds = resolveObjectMaterialIds(evalMesh, obj);

          if (evalMesh.hasSkinning && obj.armatureAddress !== 0n && sceneObjSet.has(obj.armatureAddress)) {
            const armObj = objectsMap.get(obj.armatureAddress);
            const armData = armObj ? armaturesMap.get(armObj.dataAddress) : undefined;
            const armId = armData ? armatureIdByAddr.get(armData.address) : undefined;
            const armNodeId = nodeIdByObjAddr.get(obj.armatureAddress);
            if (armObj && armData && armId !== undefined && armNodeId !== undefined) {
              skin = {
                armatureNodeId: armNodeId,
                armatureId: armId,
                inverseBindMatrices: computeInverseBindMatricesGltf(
                  armData,
                  obj.matrixWorldBlender,
                  armObj.matrixWorldBlender,
                ),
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
        localMatrixYUp: new Float32Array(localYUp),
        meshId,
        materialIds,
        cameraId: isCamera ? (cameraIdByAddr.get(obj.dataAddress) ?? null) : null,
        lightId: isLight ? (lightIdByAddr.get(obj.dataAddress) ?? null) : null,
        armatureId: isArmature ? (armatureIdByAddr.get(obj.dataAddress) ?? null) : null,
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

    // Expand Collection Instances into scene root nodes sharing deduplicated meshIds (auto-instanced by GeometryOptimizer!)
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

    // Geometry Nodes Instance Batches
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

  // Fallback empty scene if .blend had 0 SC blocks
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
      curvePaths: [],
      pointCaches: [],
      rigidBodies: [],
      constraints: [],
    });
    targetActiveSceneIdx = 0;
  }

  // Pack Animations (native tracks directly bound by nodeId / boneName, zero glTF!)
  const parsedAnimations: ParsedAnimationClip[] = [];
  for (const clip of blendAnimations) {
    const tracks: ParsedAnimationTrack[] = [];
    for (const ch of clip.channels) {
      if (
        ch.property !== 'translation' &&
        ch.property !== 'rotation' &&
        ch.property !== 'scale' &&
        ch.property !== 'weights'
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
  void mat4Identity; // keep utility import clean if unused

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
      uncompressedBytes: bytes.byteLength,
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
      rigidBodyCount: rigidBodies.length,
      pointCacheCount: pointCaches.length,
      curveCount: curvePaths.length,
      collectionInstanceCount: collectionInstances.length,
      constraintCount: constraints.length,
      customPropertyCount: totalCustomProperties,
    },
  };

  // Allow registered AnimationRigAdapter plugins to preprocess/resample clips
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
}
