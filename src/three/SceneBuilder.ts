/**
 * @module three/SceneBuilder
 * Constructs a complete, optimized Three.js scene graph directly from a zero-GLB
 * `ParsedBlendScene` — with mesh/material deduplication, automatic `THREE.InstancedMesh`
 * batching, Custom Properties on `userData.customProperties`, native `THREE.Skeleton`
 * skinning, Shape Keys, Lights (`RectAreaLight` + punctual), Cameras + DoF metadata,
 * and native `THREE.AnimationClip`s (zero `GLTFLoader`).
 */
import * as THREE from 'three';
import { RectAreaLightUniformsLib } from 'three/examples/jsm/lights/RectAreaLightUniformsLib.js';
import type {
  ParsedArmature,
  ParsedBlendScene,
  ParsedCamera,
  ParsedImage,
  ParsedLight,
  ParsedMaterial,
  ParsedMesh,
  ParsedSceneDescriptor,
  SerializedCameraDof,
} from '../core/types.js';
import type { PlugBlendExtensionRegistry } from '../extensions/registry.js';
import type { ResourceTracker } from '../performance/disposal.js';
import { StreamingManager } from '../performance/StreamingManager.js';
import { GeometryOptimizer } from './GeometryOptimizer.js';
import { MaterialBuilder } from './MaterialBuilder.js';
import {
  buildAdaptiveMeshOrLod,
  getGeometryTriangleCount,
  simplifyBufferGeometry,
} from './MeshSimplifier.js';

export interface SceneBuildOptions {
  sceneIndex?: number;
  aspect?: number;
  autoInstance?: boolean;
  autoInstanceThreshold?: number;
  proceduralShaderTarget?: 'webgl' | 'tsl' | 'none';
  maxAnisotropy?: number;
  maxTextureSize?: number;
  castShadows?: boolean;
  lazyLoad?: boolean;
  frustumStreaming?: boolean;
  lodBias?: number;
  maxTriangles?: number;
  uploadBudgetMs?: number;
  onMeshHydrated?: (mesh: THREE.Mesh) => void;
  onRequestRender?: () => void;
  extensions?: PlugBlendExtensionRegistry;
}

export interface BuiltBlendScene {
  root: THREE.Group;
  sceneDescriptor: ParsedSceneDescriptor;
  sceneIndex: number;
  objectsByName: Map<string, THREE.Object3D>;
  objectsByNodeId: Map<number, THREE.Object3D>;
  meshes: THREE.Mesh[];
  materialsByName: Map<string, THREE.Material>;
  materialBuilder: MaterialBuilder;
  geometryOptimizer: GeometryOptimizer;
  streamingManager: StreamingManager | null;
  cameras: THREE.Camera[];
  cameraDofByName: Map<string, SerializedCameraDof>;
  activeBlendCamera: THREE.Camera | null;
  lights: THREE.Light[];
  animations: THREE.AnimationClip[];
  curvePaths: Map<string, { name: string; closed: boolean; points: THREE.Vector3[] }>;
  instancedBatches: number;
  uniqueGeometries: number;
  proceduralMaterials: number;
}

let rectAreaLibInitialized = false;

function computeVerticalFovDeg(cam: ParsedCamera, aspect: number): number {
  const safeAspect = Math.max(0.1, aspect);
  let sensorHeight: number;
  if (cam.sensorFit === 1) {
    sensorHeight = cam.sensorWidth / safeAspect;
  } else if (cam.sensorFit === 2) {
    sensorHeight = cam.sensorHeight;
  } else {
    sensorHeight = safeAspect >= 1 ? cam.sensorWidth / safeAspect : cam.sensorWidth;
  }
  const yfovRad = 2 * Math.atan(sensorHeight / (2 * Math.max(1, cam.lens)));
  return THREE.MathUtils.radToDeg(yfovRad);
}

function applyLocalMatrix(obj: THREE.Object3D, matArr: Float32Array): void {
  const m = new THREE.Matrix4().fromArray(matArr);
  const pos = new THREE.Vector3();
  const quat = new THREE.Quaternion();
  const scl = new THREE.Vector3();
  m.decompose(pos, quat, scl);
  obj.position.copy(pos);
  obj.quaternion.copy(quat);
  obj.scale.copy(scl);
  obj.updateMatrix();
}

function createThreeCamera(cam: ParsedCamera, aspect: number): THREE.Camera {
  if (cam.type === 'orthographic') {
    const halfW = cam.orthoScale * 0.5;
    const halfH = halfW / Math.max(0.1, aspect);
    const ortho = new THREE.OrthographicCamera(
      -halfW,
      halfW,
      halfH,
      -halfH,
      cam.clipStart,
      cam.clipEnd,
    );
    ortho.name = cam.name;
    ortho.userData.blenderCamera = cam;
    return ortho;
  }
  const persp = new THREE.PerspectiveCamera(
    computeVerticalFovDeg(cam, aspect),
    aspect,
    cam.clipStart,
    cam.clipEnd,
  );
  persp.name = cam.name;
  persp.userData.blenderCamera = cam;
  return persp;
}

function createThreeLight(light: ParsedLight, castShadows: boolean): THREE.Light {
  const color = new THREE.Color().setRGB(
    light.color[0],
    light.color[1],
    light.color[2],
    THREE.LinearSRGBColorSpace,
  );

  if (light.type === 'directional') {
    const dir = new THREE.DirectionalLight(color, Math.min(4.0, light.intensity * 0.34));
    dir.name = light.name;
    dir.castShadow = castShadows;
    dir.shadow.mapSize.set(1024, 1024);
    dir.shadow.camera.left = -95;
    dir.shadow.camera.right = 95;
    dir.shadow.camera.top = 95;
    dir.shadow.camera.bottom = -95;
    dir.shadow.camera.near = 1;
    dir.shadow.camera.far = 650;
    dir.shadow.bias = -0.0005;
    dir.shadow.normalBias = 0.04;
    dir.userData.blenderEnergy = light.blenderEnergy;
    // Three.js DirectionalLight aims from position -> target (default origin); place target along local -Z
    dir.target.position.set(0, 0, -1);
    dir.add(dir.target);
    return dir;
  }

  if (light.type === 'spot') {
    const outer = light.outerConeAngle ?? Math.PI / 4;
    const inner = light.innerConeAngle ?? outer * 0.85;
    const penumbra = outer > 1e-4 ? Math.max(0, Math.min(1, 1 - inner / outer)) : 0;
    const spotIntensity = Math.min(48, Math.max(0.05, light.intensity * 0.24));
    const spot = new THREE.SpotLight(color, spotIntensity, light.range ?? 0, outer, penumbra, 2);
    spot.name = light.name;
    spot.castShadow = castShadows;
    spot.shadow.mapSize.set(1024, 1024);
    spot.shadow.bias = -0.0005;
    spot.target.position.set(0, 0, -1);
    spot.add(spot.target);
    return spot;
  }

  if (light.type === 'area') {
    if (!rectAreaLibInitialized) {
      RectAreaLightUniformsLib.init();
      rectAreaLibInitialized = true;
    }
    const areaIntensity = Math.min(14.0, Math.max(0.05, light.intensity * 0.85));
    const rect = new THREE.RectAreaLight(
      color,
      areaIntensity,
      light.areaSize ?? 1,
      light.areaSizeY ?? light.areaSize ?? 1,
    );
    rect.name = light.name;
    return rect;
  }

  const ptIntensity = Math.min(60, Math.max(0.05, light.intensity * 0.35));
  const pt = new THREE.PointLight(color, ptIntensity, light.range ?? 0, 2);
  pt.name = light.name;
  // Defer PointLight cube-map shadows to PerformanceManager's shadow budget (avoids 6x shadow passes per point light)
  pt.castShadow = false;
  return pt;
}

/**
 * Directly builds a Three.js scene graph from a zero-GLB `ParsedBlendScene`.
 */
export async function buildThreeSceneFromParsed(
  parsed: ParsedBlendScene,
  tracker: ResourceTracker,
  options: SceneBuildOptions = {},
): Promise<BuiltBlendScene> {
  const sceneIdx = Math.max(0, Math.min(parsed.scenes.length - 1, options.sceneIndex ?? parsed.activeSceneIndex));
  const sceneDesc = parsed.scenes[sceneIdx];
  const aspect = options.aspect ?? 16 / 9;
  const castShadows = options.castShadows ?? true;

  const imagesById = new Map<number, ParsedImage>(parsed.images.map((i) => [i.id, i]));
  const materialsById = new Map<number, ParsedMaterial>(parsed.materials.map((m) => [m.id, m]));
  const meshesById = new Map<number, ParsedMesh>(parsed.meshes.map((m) => [m.id, m]));
  const camerasById = new Map<number, ParsedCamera>(parsed.cameras.map((c) => [c.id, c]));
  const lightsById = new Map<number, ParsedLight>(parsed.lights.map((l) => [l.id, l]));
  const armaturesById = new Map<number, ParsedArmature>(parsed.armatures.map((a) => [a.id, a]));

  const geomOpt = new GeometryOptimizer(tracker);
  // Preserve full 4K detail for small-texture-count hero scenes (e.g. 5000x2500 equirectangular starfield!)
  const packedImgCount = parsed.stats.packedImageCount ?? parsed.images.filter((i) => i.packed).length;
  const effectiveMaxTex =
    packedImgCount > 0 && packedImgCount <= 4
      ? Math.max(options.maxTextureSize ?? 2048, 4096)
      : (options.maxTextureSize ?? 2048);
  const matBuilder = new MaterialBuilder(tracker, {
    proceduralShaderTarget: options.proceduralShaderTarget ?? 'webgl',
    maxAnisotropy: options.maxAnisotropy ?? 4,
    maxTextureSize: effectiveMaxTex,
    extensions: options.extensions,
    warnings: parsed.warnings,
  });

  const lodBias = options.lodBias ?? 1.0;
  const maxTriangles = options.maxTriangles ?? 2_000_000;
  const sceneTriTotal = Math.max(1, parsed.stats.triangleCount);
  const sceneTriScale =
    sceneTriTotal > maxTriangles
      ? Math.max(0.12, Math.min(1.0, maxTriangles / sceneTriTotal))
      : 1.0;

  // Enable view-dependent frustum streaming on complex scenes (>120K tris or >35 nodes)
  const useStreaming =
    (options.lazyLoad || options.frustumStreaming) &&
    (sceneTriTotal > 120_000 || sceneDesc.nodes.length > 35);

  const streamingManager = useStreaming
    ? new StreamingManager({
        geomOpt,
        matBuilder,
        materialsById,
        imagesById,
        tracker,
        sceneTriangleCount: sceneTriTotal,
        onMeshHydrated: options.onMeshHydrated,
        onRequestRender: options.onRequestRender,
      })
    : null;
  if (streamingManager) {
    streamingManager.setShadowsEnabled(castShadows);
  }

  const root = new THREE.Group();
  root.name = sceneDesc.name;
  root.userData.collections = sceneDesc.collections;
  root.userData.customProperties = sceneDesc.customProperties;

  // Determine nodes excluded from auto-instancing (animated targets, constraint owners/targets, physics objects)
  const excludedNodeIds = new Set<number>();
  const excludedNames = new Set<string>();
  for (const clip of parsed.animations) {
    for (const tr of clip.tracks) {
      if (tr.targetNodeId >= 0) excludedNodeIds.add(tr.targetNodeId);
      excludedNames.add(tr.targetName);
    }
  }
  for (const c of sceneDesc.constraints) {
    excludedNames.add(c.ownerObjectName);
    if (c.targetObjectName) excludedNames.add(c.targetObjectName);
  }
  for (const rb of sceneDesc.rigidBodies) excludedNames.add(rb.objectName);
  for (const pc of sceneDesc.pointCaches) excludedNames.add(pc.objectName);
  const geoNodesDynamicNames = new Set<string>();
  for (const prog of sceneDesc.geoNodesPrograms ?? []) {
    geoNodesDynamicNames.add(prog.objectName);
    excludedNames.add(prog.objectName);
    for (const refName of prog.referencedObjectNames) excludedNames.add(refName);
  }
  const fluidDomainNames = new Set<string>();
  for (const sim of sceneDesc.fluidSimulations ?? []) {
    if (sim.domainType === 'LIQUID') {
      fluidDomainNames.add(sim.domainObjectName);
      excludedNames.add(sim.domainObjectName);
      for (const fl of sim.flows) excludedNames.add(fl.objectName);
      for (const ef of sim.effectors) excludedNames.add(ef.objectName);
    }
  }
  const geoNodesPlaceholderNodeIds = new Set<number>();
  for (const node of sceneDesc.nodes) {
    if (excludedNames.has(node.name)) excludedNodeIds.add(node.id);
    if (node.meshId !== null && meshesById.has(node.meshId)) {
      const md = meshesById.get(node.meshId)!;
      const hasUnevalGN = node.modifiers.some((m) => m.type === 'NodesModifierData' && !m.evaluated);
      const hasMat =
        node.materialIds.some((id) => id !== null) || md.materialIds.some((id) => id !== null);
      if (hasUnevalGN && !hasMat && md.triangleCount <= 12) {
        geoNodesPlaceholderNodeIds.add(node.id);
        excludedNodeIds.add(node.id);
      }
    }
  }

  // Plan automatic InstancedMesh batching for repeated static objects
  const autoInstPlan =
    options.autoInstance !== false
      ? geomOpt.planAutoInstancing(
          sceneDesc.nodes,
          meshesById,
          excludedNodeIds,
          options.autoInstanceThreshold ?? 2,
        )
      : { instancedNodeIds: new Set<number>(), groups: [] };

  const objectsByNodeId = new Map<number, THREE.Object3D>();
  const objectsByName = new Map<string, THREE.Object3D>();
  const bonesByArmatureNodeId = new Map<number, THREE.Bone[]>();
  const cameras: THREE.Camera[] = [];
  const cameraDofByName = new Map<string, SerializedCameraDof>();
  const lights: THREE.Light[] = [];
  let activeBlendCamera: THREE.Camera | null = null;
  let instancedBatches = 0;

  // 1. Instantiate all non-auto-instanced scene nodes
  for (const node of sceneDesc.nodes) {
    if (autoInstPlan.instancedNodeIds.has(node.id)) continue;

    let obj: THREE.Object3D;

    if (node.cameraId !== null && camerasById.has(node.cameraId)) {
      const camData = camerasById.get(node.cameraId)!;
      const cam = createThreeCamera(camData, aspect);
      cam.name = node.name;
      cameras.push(cam);
      cameraDofByName.set(node.name, camData.dof);
      if (camData.name !== node.name) cameraDofByName.set(camData.name, camData.dof);
      if (sceneDesc.activeCameraNodeId === node.id) activeBlendCamera = cam;
      obj = cam;
    } else if (node.lightId !== null && lightsById.has(node.lightId)) {
      const lightData = lightsById.get(node.lightId)!;
      const light = createThreeLight(lightData, castShadows);
      light.name = node.name;
      lights.push(light);
      obj = light;
    } else if (node.meshId !== null && meshesById.has(node.meshId)) {
      const meshData = meshesById.get(node.meshId)!;
      if (fluidDomainNames.has(node.name)) {
        // Liquid Domain: mount clean Group carrying Blender material slot ID (FluidController injects live liquid mesh!)
        const domGroup = new THREE.Group();
        domGroup.name = node.name;
        const primaryMatId = node.materialIds[0] ?? meshData.materialIds[0] ?? null;
        domGroup.userData.fluidMaterialId = primaryMatId;
        domGroup.userData.fluidDomain = true;
        obj = domGroup;
      } else if (geoNodesPlaceholderNodeIds.has(node.id)) {
        const placeholder = new THREE.Group();
        placeholder.name = node.name;
        applyLocalMatrix(placeholder, node.localMatrixYUp);
        placeholder.userData.blenderType = node.blenderType;
        placeholder.userData.collections = node.collections;
        placeholder.userData.modifiers = node.modifiers;
        placeholder.userData.customProperties = node.customProperties;
        placeholder.userData.name = node.name;
        objectsByNodeId.set(node.id, placeholder);
        objectsByName.set(node.name, placeholder);
        continue;
      } else {
        const isSkinned = Boolean(node.skin && meshData.hasSkinning);
        const isGeoNodesDynamic = geoNodesDynamicNames.has(node.name);
        const isHairCurves = node.blenderType === 'CURVES';
        const isAnimatedOrCloth =
          excludedNodeIds.has(node.id) ||
          isGeoNodesDynamic ||
          meshData.shapeKeyNames.length > 0 ||
          node.modifiers.some((m) => m.name.toLowerCase().includes('cloth'));

        if (streamingManager && !isSkinned && !isAnimatedOrCloth && !isHairCurves) {
          // Lightweight AABB proxy anchor — geometry & textures stream on demand when in camera frustum!
          const anchor = new THREE.Group();
          anchor.name = node.name;
          const localBox = new THREE.Box3();
          if (meshData.bboxMin && meshData.bboxMax) {
            localBox.min.set(meshData.bboxMin[0], meshData.bboxMin[1], meshData.bboxMin[2]);
            localBox.max.set(meshData.bboxMax[0], meshData.bboxMax[1], meshData.bboxMax[2]);
          }
          streamingManager.register({ node, anchor, meshData, localBox });
          obj = anchor;
        } else {
          const builtPrims = geomOpt.getOrBuildMesh(meshData);
          const allowLod = !isSkinned && !isAnimatedOrCloth && !isHairCurves && (lodBias < 0.96 || sceneTriScale < 0.96);

          if (builtPrims.length === 1 && !isGeoNodesDynamic) {
            const bp = builtPrims[0];
            const matId = node.materialIds[bp.materialSlot] ?? meshData.materialIds[bp.materialSlot] ?? null;
            const mat = await matBuilder.getOrBuildMaterial(matId, materialsById, imagesById);
            if (allowLod && bp.morphTargetNames.length === 0) {
              obj = buildAdaptiveMeshOrLod(bp.geometry, mat, {
                lodBias,
                sceneTriangleScale: sceneTriScale,
                enableMultiLevelLod: true,
                castShadow: castShadows,
                receiveShadow: castShadows,
                name: node.name,
                tracker,
              });
            } else {
              const meshObj = isSkinned
                ? new THREE.SkinnedMesh(bp.geometry, mat)
                : new THREE.Mesh(bp.geometry, mat);
              meshObj.name = node.name;
              meshObj.castShadow = castShadows && !isHairCurves;
              meshObj.receiveShadow = castShadows;
              if (meshObj instanceof THREE.SkinnedMesh) {
                if (!bp.geometry.boundingSphere) bp.geometry.computeBoundingSphere();
                if (bp.geometry.boundingSphere) {
                  meshObj.boundingSphere = bp.geometry.boundingSphere.clone();
                  meshObj.boundingSphere.radius = Math.max(meshObj.boundingSphere.radius * 2.5, 4.0);
                  meshObj.frustumCulled = true;
                } else {
                  meshObj.frustumCulled = false;
                }
              } else {
                meshObj.frustumCulled = true;
              }
              if (bp.morphTargetNames.length > 0) {
                meshObj.updateMorphTargets();
                meshObj.morphTargetInfluences = [...bp.morphTargetDefaults];
                meshObj.morphTargetDictionary = Object.fromEntries(
                  bp.morphTargetNames.map((n, i) => [n, i]),
                );
              }
              obj = meshObj;
            }
          } else {
            const group = new THREE.Group();
            group.name = node.name;
            for (let pi = 0; pi < builtPrims.length; pi++) {
              const bp = builtPrims[pi];
              const matId = node.materialIds[bp.materialSlot] ?? meshData.materialIds[bp.materialSlot] ?? null;
              const mat = await matBuilder.getOrBuildMaterial(matId, materialsById, imagesById);
              if (allowLod && bp.morphTargetNames.length === 0) {
                const lodOrMesh = buildAdaptiveMeshOrLod(bp.geometry, mat, {
                  lodBias,
                  sceneTriangleScale: sceneTriScale,
                  enableMultiLevelLod: true,
                  castShadow: castShadows,
                  receiveShadow: castShadows,
                  name: `${node.name}_prim${pi}`,
                  tracker,
                });
                group.add(lodOrMesh);
              } else {
                const primMesh = isSkinned
                  ? new THREE.SkinnedMesh(bp.geometry, mat)
                  : new THREE.Mesh(bp.geometry, mat);
                primMesh.name = `${node.name}_prim${pi}`;
                primMesh.castShadow = castShadows;
                primMesh.receiveShadow = castShadows;
                if (primMesh instanceof THREE.SkinnedMesh) {
                  if (!bp.geometry.boundingSphere) bp.geometry.computeBoundingSphere();
                  if (bp.geometry.boundingSphere) {
                    primMesh.boundingSphere = bp.geometry.boundingSphere.clone();
                    primMesh.boundingSphere.radius = Math.max(primMesh.boundingSphere.radius * 2.5, 4.0);
                    primMesh.frustumCulled = true;
                  } else {
                    primMesh.frustumCulled = false;
                  }
                } else {
                  primMesh.frustumCulled = true;
                }
                if (bp.morphTargetNames.length > 0) {
                  primMesh.updateMorphTargets();
                  primMesh.morphTargetInfluences = [...bp.morphTargetDefaults];
                  primMesh.morphTargetDictionary = Object.fromEntries(
                    bp.morphTargetNames.map((n, i) => [n, i]),
                  );
                }
                group.add(primMesh);
              }
            }
            obj = group;
          }
        }
      }
    } else {
      const grp = new THREE.Group();
      grp.name = node.name;
      obj = grp;
    }

    applyLocalMatrix(obj, node.localMatrixYUp);
    obj.userData.blenderType = node.blenderType;
    obj.userData.collections = node.collections;
    obj.userData.modifiers = node.modifiers;
    obj.userData.customProperties = node.customProperties;
    obj.userData.visibleViewport = node.visibleViewport;
    obj.userData.visibleRender = node.visibleRender;
    obj.userData.name = node.name;

    // Build Armature THREE.Bone hierarchy under armature nodes
    if (node.armatureId !== null && armaturesById.has(node.armatureId)) {
      const armData = armaturesById.get(node.armatureId)!;
      const bones: THREE.Bone[] = armData.bones.map((b) => {
        const bone = new THREE.Bone();
        bone.name = b.name;
        applyLocalMatrix(bone, b.localMatrixYUp);
        objectsByName.set(b.name, bone);
        return bone;
      });
      armData.bones.forEach((b, i) => {
        if (b.parentIndex >= 0 && bones[b.parentIndex]) {
          bones[b.parentIndex].add(bones[i]);
        } else {
          obj.add(bones[i]);
        }
      });
      bonesByArmatureNodeId.set(node.id, bones);
    }

    objectsByNodeId.set(node.id, obj);
    objectsByName.set(node.name, obj);
  }

  // 2. Wire parent -> child hierarchy (including live animated PARBONE attachments!)
  for (const node of sceneDesc.nodes) {
    const obj = objectsByNodeId.get(node.id);
    if (!obj) continue;
    let parentObj: THREE.Object3D | undefined =
      node.parentId >= 0 ? objectsByNodeId.get(node.parentId) : undefined;
    if (parentObj && node.parentBoneName) {
      const armBones = bonesByArmatureNodeId.get(node.parentId);
      const targetBone = armBones?.find((b) => b.name === node.parentBoneName);
      if (targetBone) parentObj = targetBone;
    }
    if (parentObj) parentObj.add(obj);
    else root.add(obj);
  }

  // 3. Emit automatic InstancedMesh batches for repeated static objects
  //    Enforce a global auto-instanced triangle budget so cloned multi-island / collection
  //    instances (e.g. 5x city_c in Blender 3.3 Splash) stay crisp AND smooth!
  const tmpM4 = new THREE.Matrix4();
  let totalAutoInstTris = 0;
  for (const group of autoInstPlan.groups) {
    const md = meshesById.get(group.meshId);
    if (md) {
      const pTris = md.primitives[group.primitiveIndex]?.indices.length
        ? md.primitives[group.primitiveIndex].indices.length / 3
        : md.triangleCount;
      totalAutoInstTris += pTris * group.nodes.length;
    }
  }
  const autoInstBudget = Math.max(500_000, maxTriangles * 0.65);
  const autoBudgetRatio =
    totalAutoInstTris > autoInstBudget
      ? Math.max(0.14, Math.min(1.0, autoInstBudget / totalAutoInstTris))
      : 1.0;

  for (const group of autoInstPlan.groups) {
    const meshData = meshesById.get(group.meshId);
    if (!meshData) continue;
    const builtPrims = geomOpt.getOrBuildMesh(meshData);
    const bp = builtPrims[group.primitiveIndex];
    if (!bp) continue;
    const mat = await matBuilder.getOrBuildMaterial(group.materialId, materialsById, imagesById);
    const autoProtoTris = getGeometryTriangleCount(bp.geometry);
    const autoTotalTris = autoProtoTris * group.nodes.length;
    const effectiveAutoRatio = Math.min(autoBudgetRatio, sceneTriScale * lodBias);
    const autoGeom =
      effectiveAutoRatio < 0.85 && autoTotalTris > 80_000 && autoProtoTris >= 1200
        ? simplifyBufferGeometry(bp.geometry, {
            targetRatio: Math.max(0.14, effectiveAutoRatio),
            minTriangles: 800,
            tracker,
          })
        : bp.geometry;
    const finalAutoTris = getGeometryTriangleCount(autoGeom) * group.nodes.length;
    const inst = new THREE.InstancedMesh(autoGeom, mat, group.nodes.length);
    inst.name = `${meshData.name}_Instanced_${instancedBatches}`;
    inst.castShadow = castShadows && !mat.transparent && finalAutoTris < 120_000;
    inst.receiveShadow = castShadows && !mat.transparent;
    inst.frustumCulled = true;
    inst.userData.blenderType = 'AUTO_INSTANCED_MESH';
    inst.userData.instanceNames = group.nodes.map((n) => n.name);

    for (let i = 0; i < group.nodes.length; i++) {
      tmpM4.fromArray(group.nodes[i].localMatrixYUp);
      inst.setMatrixAt(i, tmpM4);
    }
    inst.instanceMatrix.needsUpdate = true;
    inst.computeBoundingSphere();

    const parentObj = group.parentId >= 0 ? objectsByNodeId.get(group.parentId) : undefined;
    if (parentObj) parentObj.add(inst);
    else root.add(inst);

    for (const n of group.nodes) {
      if (!objectsByName.has(n.name)) objectsByName.set(n.name, inst);
    }
    tracker.trackCallback(() => inst.dispose());
    instancedBatches++;
  }

  // 4. Emit Geometry Nodes & ParticleSystem InstancedMesh batches
  //    Allocate the GPU instanced triangle budget fairly PER BATCH so ultra-dense prototypes
  //    (e.g. 5,300-tri subsurfed leaf sprigs) simplify cleanly without starving low-poly
  //    companion scatter batches (e.g. 100-350-tri moss fronds on rocks & bark)!
  const instTriBudget = Math.min(1_400_000, Math.max(300_000, maxTriangles * 0.5));

  interface PlannedGeoBatch {
    batch: (typeof sceneDesc.geoNodesBatches)[number];
    meshData: ParsedMesh;
    effectiveProtoTris: number;
    targetProtoRatio: number;
    postSimpTris: number;
    weight: number;
  }
  const plannedGeo: PlannedGeoBatch[] = [];
  let totalWeight = 0;
  let totalPostSimpTris = 0;

  for (const batch of sceneDesc.geoNodesBatches) {
    const meshData = meshesById.get(batch.meshId);
    if (!meshData) continue;
    const rawProtoTris = Math.max(1, meshData.triangleCount);
    // Simplify oversized prototypes (>1,200 tris) cleanly while preserving leaf blade silhouettes!
    let targetProtoRatio = lodBias;
    if (rawProtoTris > 1200 && batch.count > 100) {
      targetProtoRatio = Math.min(targetProtoRatio, Math.max(0.24, 1100 / rawProtoTris));
    } else if (rawProtoTris > 450 && batch.count > 400) {
      targetProtoRatio = Math.min(targetProtoRatio, Math.max(0.32, 300 / rawProtoTris));
    }
    const effectiveProtoTris =
      targetProtoRatio < 0.92 && rawProtoTris >= 220
        ? Math.max(180, Math.round(rawProtoTris * targetProtoRatio))
        : rawProtoTris;
    const postSimpTris = effectiveProtoTris * batch.count;
    // Sublinear weight so small rock-moss batches keep high density alongside huge tree-canopy batches
    const weight = Math.sqrt(Math.max(1, postSimpTris));
    totalWeight += weight;
    totalPostSimpTris += postSimpTris;
    plannedGeo.push({
      batch,
      meshData,
      effectiveProtoTris,
      targetProtoRatio,
      postSimpTris,
      weight,
    });
  }

  for (const plan of plannedGeo) {
    const { batch, meshData, effectiveProtoTris, targetProtoRatio, postSimpTris, weight } = plan;
    const builtPrims = geomOpt.getOrBuildMesh(meshData);

    let stride = 1;
    if (totalPostSimpTris > instTriBudget && batch.count > 12) {
      const fairBudget = Math.max(
        effectiveProtoTris * 12,
        (weight / Math.max(1e-6, totalWeight)) * instTriBudget,
      );
      if (postSimpTris > fairBudget) {
        const keepFrac = Math.max(0.04, Math.min(1.0, fairBudget / postSimpTris));
        stride = Math.max(1, Math.min(24, Math.round(1 / keepFrac)));
      }
    }
    const emitCount = Math.max(1, Math.ceil(batch.count / stride));

    for (let pi = 0; pi < builtPrims.length; pi++) {
      const bp = builtPrims[pi];
      const matId = batch.materialIds[bp.materialSlot] ?? meshData.materialIds[bp.materialSlot] ?? null;
      const mat = await matBuilder.getOrBuildMaterial(matId, materialsById, imagesById);

      // Simplify dense prototype meshes used across massive scatter batches
      const protoTris = getGeometryTriangleCount(bp.geometry);
      const instGeom =
        targetProtoRatio < 0.92 && protoTris >= 220 && emitCount * protoTris > 35_000
          ? simplifyBufferGeometry(bp.geometry, {
              targetRatio: Math.max(0.10, targetProtoRatio),
              minTriangles: 180,
              tracker,
            })
          : bp.geometry;

      const inst = new THREE.InstancedMesh(instGeom, mat, emitCount);
      inst.name = `${batch.sourceObjectName}_${batch.nodeGroupName}_GeoInst_${pi}`;
      inst.castShadow = castShadows && totalPostSimpTris < 1_500_000 && emitCount <= 250;
      inst.receiveShadow = castShadows;
      inst.frustumCulled = true;
      inst.userData.blenderType = 'GEONODES_INSTANCED_MESH';

      let outIdx = 0;
      for (let i = 0; i < batch.count && outIdx < emitCount; i += stride) {
        tmpM4.fromArray(batch.matricesYUp, i * 16);
        inst.setMatrixAt(outIdx++, tmpM4);
      }
      inst.count = outIdx;
      inst.instanceMatrix.needsUpdate = true;
      inst.computeBoundingSphere();
      root.add(inst);
      tracker.trackCallback(() => inst.dispose());
      instancedBatches++;
    }
  }

  // 5. Bind THREE.Skeleton onto SkinnedMeshes
  root.updateMatrixWorld(true);
  const identityBindMatrix = new THREE.Matrix4();
  for (const node of sceneDesc.nodes) {
    if (!node.skin) continue;
    const obj = objectsByNodeId.get(node.id);
    const allBones = bonesByArmatureNodeId.get(node.skin.armatureNodeId);
    if (!obj || !allBones || allBones.length === 0) continue;

    // Compact skeleton to only the deform bones referenced by this mesh (keeps 2,000+ bone
    // CloudRig/Rigify characters well within GPU bone uniform limits!)
    const skinBones =
      node.skin.boneIndices && node.skin.boneIndices.length > 0
        ? node.skin.boneIndices.map((idx) => allBones[idx]).filter((b): b is THREE.Bone => Boolean(b))
        : allBones;
    if (skinBones.length === 0) continue;

    const boneInverses: THREE.Matrix4[] = [];
    for (let i = 0; i < skinBones.length; i++) {
      boneInverses.push(new THREE.Matrix4().fromArray(node.skin.inverseBindMatrices, i * 16));
    }
    const skeleton = new THREE.Skeleton(skinBones, boneInverses);
    const bindSkinned = (m: THREE.Object3D) => {
      if (m instanceof THREE.SkinnedMesh) {
        // Pass identity bindMatrix (matching THREE.GLTFLoader) so our precomputed Blender
        // inverseBindMatrices (inv(jointRestWorld) * meshRestWorld) are preserved verbatim
        // and AttachedBindMode's bindMatrixInverse cleanly maps world-space skinned vertices
        // back into mesh-local space before modelMatrix is applied.
        m.bind(skeleton, identityBindMatrix);
      }
    };
    bindSkinned(obj);
    obj.traverse(bindSkinned);
  }

  // 6. Build Native Three.js AnimationClips directly from ParsedAnimationTracks (ZERO glTF!)
  const animations: THREE.AnimationClip[] = [];
  for (const clip of parsed.animations) {
    const kfTracks: THREE.KeyframeTrack[] = [];

    for (const tr of clip.tracks) {
      const targetObj =
        tr.targetType === 'bone' && tr.boneName
          ? (tr.targetNodeId >= 0
              ? bonesByArmatureNodeId.get(tr.targetNodeId)?.find((b) => b.name === tr.boneName)
              : undefined) ??
            objectsByName.get(tr.targetName)?.getObjectByName(tr.boneName) ??
            objectsByName.get(tr.boneName)
          : (tr.targetNodeId >= 0 ? objectsByNodeId.get(tr.targetNodeId) : undefined) ??
            objectsByName.get(tr.targetName);
      if (!targetObj) continue;

      const interp =
        tr.interpolation === 'STEP' ? THREE.InterpolateDiscrete : THREE.InterpolateLinear;

      if (tr.property === 'translation') {
        const track = new THREE.VectorKeyframeTrack(
          `${targetObj.uuid}.position`,
          Array.from(tr.times),
          Array.from(tr.values),
          interp,
        );
        kfTracks.push(track);
      } else if (tr.property === 'rotation') {
        const track = new THREE.QuaternionKeyframeTrack(
          `${targetObj.uuid}.quaternion`,
          Array.from(tr.times),
          Array.from(tr.values),
          interp,
        );
        kfTracks.push(track);
      } else if (tr.property === 'scale') {
        const track = new THREE.VectorKeyframeTrack(
          `${targetObj.uuid}.scale`,
          Array.from(tr.times),
          Array.from(tr.values),
          interp,
        );
        kfTracks.push(track);
      } else if (tr.property === 'weights') {
        const meshTargets: THREE.Mesh[] = [];
        if (targetObj instanceof THREE.Mesh && targetObj.morphTargetInfluences) {
          meshTargets.push(targetObj);
        } else {
          targetObj.traverse((child) => {
            if (child instanceof THREE.Mesh && child.morphTargetInfluences) {
              meshTargets.push(child);
            }
          });
        }
        for (const m of meshTargets) {
          kfTracks.push(
            new THREE.NumberKeyframeTrack(
              `${m.uuid}.morphTargetInfluences`,
              Array.from(tr.times),
              Array.from(tr.values),
              interp,
            ),
          );
        }
      } else if (tr.property === 'lens' && targetObj instanceof THREE.PerspectiveCamera) {
        const camMeta = targetObj.userData?.blenderCamera as ParsedCamera | undefined;
        const fovVals = new Array<number>(tr.values.length);
        for (let vi = 0; vi < tr.values.length; vi++) {
          const lensMm = Math.max(1, tr.values[vi]);
          fovVals[vi] = camMeta
            ? computeVerticalFovDeg({ ...camMeta, lens: lensMm }, aspect)
            : THREE.MathUtils.radToDeg(2 * Math.atan(24 / (2 * lensMm)));
        }
        targetObj.userData.hasAnimatedFov = true;
        kfTracks.push(
          new THREE.NumberKeyframeTrack(`${targetObj.uuid}.fov`, Array.from(tr.times), fovVals, interp),
        );
      }
    }

    if (kfTracks.length > 0) {
      const threeClip = new THREE.AnimationClip(clip.name, clip.duration, kfTracks);
      (threeClip as unknown as { userData?: Record<string, unknown> }).userData = {
        isLibraryAction: Boolean(clip.isLibraryAction),
      };
      animations.push(threeClip);
    }
  }

  // 7. Convert CurvePaths into THREE.Vector3[] polylines
  const curvePaths = new Map<string, { name: string; closed: boolean; points: THREE.Vector3[] }>();
  for (const cp of sceneDesc.curvePaths) {
    const pts: THREE.Vector3[] = [];
    for (let i = 0; i + 2 < cp.pointsYUp.length; i += 3) {
      pts.push(new THREE.Vector3(cp.pointsYUp[i], cp.pointsYUp[i + 1], cp.pointsYUp[i + 2]));
    }
    curvePaths.set(cp.objectName, { name: cp.name, closed: cp.closed, points: pts });
  }

  const meshes: THREE.Mesh[] = [];
  root.traverse((child) => {
    if (child instanceof THREE.Mesh) meshes.push(child);
  });

  return {
    root,
    sceneDescriptor: sceneDesc,
    sceneIndex: sceneIdx,
    objectsByName,
    objectsByNodeId,
    meshes,
    materialsByName: matBuilder.getBuiltMaterials(),
    materialBuilder: matBuilder,
    geometryOptimizer: geomOpt,
    streamingManager,
    cameras,
    cameraDofByName,
    activeBlendCamera,
    lights,
    animations,
    curvePaths,
    instancedBatches,
    uniqueGeometries: geomOpt.uniqueGeometryCount,
    proceduralMaterials: matBuilder.proceduralCount,
  };
}
