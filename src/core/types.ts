/**
 * @module core/types
 * Engine-agnostic TypeScript AST & schema for PlugBlend (`plugblend/core`):
 * 1. Low-level `.blend` binary, compression & DNA1 structures
 * 2. Internal extracted Blender datablocks (including Custom Properties)
 * 3. Zero-GLB Transferable `ParsedBlendScene` AST (zero Three.js dependency)
 * 4. Parser, Worker, Feature Toggle & Performance configuration types
 */
import type { PlugBlendExtensionRegistry } from '../extensions/registry.js';
import type { BlendByteSource } from '../parser/byte-source.js';

/** Recursive JSON-serializable / structured-cloneable value extracted from Blender `IDProperty` custom properties. */
export type BlendCustomPropertyValue =
  | string
  | number
  | boolean
  | null
  | BlendCustomPropertyValue[]
  | { [key: string]: BlendCustomPropertyValue };

/** Map of Blender Custom Property names (`ID.properties`) to decoded values. */
export type BlendCustomProperties = Record<string, BlendCustomPropertyValue>;

/** Unified feature identifiers toggleable at init or runtime on `PlugBlendScene`. */
export type PlugBlendFeature =
  | 'lighting'
  | 'shadows'
  | 'postProcessing'
  | 'animations'
  | 'scrollSync'
  | 'physics'
  | 'orbitControls'
  | 'autoResize'
  | 'debugHUD';

/** Complete feature flag map for `PlugBlendScene`. */
export type FeatureFlags = Record<PlugBlendFeature, boolean>;

/** Pluggable decompressor callback for custom Gzip or Zstandard WASM/native decoders. */
export type BlendDecompressorHook = (bytes: Uint8Array) => Uint8Array | Promise<Uint8Array>;

/** Supported input sources for `BlendWorkerParser`, `BlendLoader`, and `PlugBlendScene.load()`. */
export type BlendSource = string | URL | ArrayBuffer | Uint8Array | File | Blob;

// ---------------------------------------------------------------------------
// 1. Low-Level .blend Binary & SDNA Types
// ---------------------------------------------------------------------------

export type BlendCompression = 'none' | 'gzip' | 'zstd';

export interface BlendHeader {
  format: 'legacy' | 'modern';
  headerSize: number;
  pointerSize: 4 | 8;
  endianness: 'little' | 'big';
  formatVersion: number;
  version: string;
  versionNumber: number;
  isLargeBHead: boolean;
  compression: BlendCompression;
}

export interface BlendBlock {
  code: string;
  size: number;
  oldAddress: bigint;
  /** Address of the owning non-DATA ID block (critical for Blender 5.0+ address reuse). */
  ownerAddress: bigint;
  sdnaIndex: number;
  count: number;
  dataOffset: number;
}

export interface DnaField {
  name: string;
  rawName: string;
  type: string;
  typeIndex: number;
  isPointer: boolean;
  dimensions: number[];
  arrayLength: number;
  elementSize: number;
  size: number;
  offset: number;
}

export interface DnaStruct {
  index: number;
  name: string;
  size: number;
  fields: DnaField[];
  fieldMap: Map<string, DnaField>;
}

export interface SdnaTable {
  names: string[];
  types: string[];
  typeLengths: number[];
  structs: DnaStruct[];
  structsByName: Map<string, DnaStruct>;
}

export interface BlendFile {
  /** Random-access byte source (contiguous flat buffer OR paged Seekable Zstd reader for >160MB files). */
  source: BlendByteSource;
  bytes: Uint8Array;
  view: DataView;
  header: BlendHeader;
  blocks: BlendBlock[];
  blockByAddress: Map<bigint, BlendBlock>;
  localBlocksByOwner: Map<bigint, Map<bigint, BlendBlock>>;
  blocksByCode: Map<string, BlendBlock[]>;
  dna: SdnaTable;
}

export type BlendWarningCode =
  | 'MISSING_EXTERNAL_TEXTURE'
  | 'UNAPPLIED_MODIFIER'
  | 'UNSUPPORTED_OBJECT_TYPE'
  | 'UNSUPPORTED_NODE'
  | 'EMPTY_MESH'
  | 'INVALID_POINTER'
  | 'IMAGE_FORMAT_UNSUPPORTED'
  | 'MODIFIER_FALLBACK'
  | 'WORKER_FALLBACK';

export interface BlendWarning {
  code: BlendWarningCode;
  message: string;
  objectName?: string;
  materialName?: string;
  imagePath?: string;
  modifierType?: string;
}

// ---------------------------------------------------------------------------
// 2. Internal Extracted Blender Datablock Types
// ---------------------------------------------------------------------------

export interface BlendMorphTarget {
  name: string;
  weight: number;
  positionDeltas: Float32Array;
  min: [number, number, number];
  max: [number, number, number];
}

export interface BlendPrimitive {
  materialSlot: number;
  positions: Float32Array;
  normals: Float32Array;
  uvs: Float32Array | null;
  colors: Uint8Array | null;
  joints: Uint16Array | null;
  weights: Float32Array | null;
  morphTargets: BlendMorphTarget[];
  indices: Uint16Array | Uint32Array;
  customAttributes?: Record<string, { itemSize: number; array: Float32Array }>;
  min: [number, number, number];
  max: [number, number, number];
}

export interface BlendShapeKeyInfo {
  name: string;
  value: number;
  sliderMin: number;
  sliderMax: number;
  relative: boolean;
  positionsBlender: Float32Array;
}

export interface BlendDeformWeightEntry {
  groupIndex: number;
  weight: number;
}

export interface RawMeshData {
  name: string;
  address: bigint;
  layout: 'legacy-mvert' | 'modern-soa';
  totVert: number;
  totLoop: number;
  totPoly: number;
  positionsBlender: Float32Array;
  legacyNormalsBlender: Float32Array | null;
  loopVerts: Int32Array;
  polyLoopStarts: Int32Array;
  polyLoopCounts: Int32Array;
  polyMatIndex: Int16Array;
  polySmooth: Uint8Array;
  loopUVsBlender: Float32Array | null;
  loopColors: Uint8Array | null;
  deformWeights: BlendDeformWeightEntry[][] | null;
  shapeKeys: BlendShapeKeyInfo[];
  materialSlots: (bigint | null)[];
  keyAddress: bigint;
  /** Optional named point-domain float attributes (e.g. `Group2`, `height`, `stress`, `tear_weight`). */
  pointFloatAttrs?: Record<string, Float32Array>;
  /** Optional named point-domain vec3 attributes (e.g. `rest_position`). */
  pointVec3Attrs?: Record<string, Float32Array>;
  /** Optional named face-corner (loop) domain float attributes. */
  loopFloatAttrs?: Record<string, Float32Array>;
  /** Optional named face-corner (loop) domain vec3 attributes (e.g. `uv_map`, `uv_map2`). */
  loopVec3Attrs?: Record<string, Float32Array>;
  /** Optional named edge-domain boolean tear mask / edge list for cloth tearing. */
  edgeVerts?: Int32Array | null;
  tearEdgeMask?: Uint8Array | null;
  /** Blender 3.0–5.x `Mesh.vertex_group_names` (authoritative when `Object.defbase` is empty). */
  vertexGroupNames?: string[];
}

export interface BlendMeshData {
  name: string;
  address: bigint;
  primitives: BlendPrimitive[];
  vertexCount: number;
  polygonCount: number;
  triangleCount: number;
  hasUVs: boolean;
  hasVertexColors: boolean;
  hasSkinning: boolean;
  shapeKeyNames: string[];
  shapeKeyDefaults: number[];
  layout: 'legacy-mvert' | 'modern-soa';
  materialSlots: (bigint | null)[];
  keyAddress: bigint;
}

export interface BlendUdimTile {
  /** Blender UDIM tile number (`1001`, `1002`, `1003`, ...). */
  tileNumber: number;
  bytes: Uint8Array;
  mimeType: string;
}

export interface BlendImageData {
  name: string;
  address: bigint;
  filepath: string;
  packed: boolean;
  mimeType: string | null;
  colorspace: string;
  isHdr: boolean;
  bytes: Uint8Array | null;
  /** Optional multi-tile UDIM packed image payloads (`IMA_SRC_TILED = 6`). */
  udimTiles?: BlendUdimTile[];
}

export interface TextureTransform2D {
  offset: [number, number];
  rotation: number;
  scale: [number, number];
}

export interface ColorRampStop {
  position: number;
  color: [number, number, number, number];
}

export interface ProceduralNodeSocketIR {
  name: string;
  identifier: string;
  type: 'float' | 'vector' | 'rgba' | 'shader' | 'int' | 'boolean' | 'unknown';
  defaultValue: number | number[] | boolean | null;
}

export interface ProceduralNodeIR {
  id: string;
  idname: string;
  name: string;
  custom1: number;
  custom2: number;
  imageName?: string;
  imageAddress?: string;
  imageId?: number | null;
  attributeName?: string;
  uvMapName?: string;
  /** Blender NodeShaderMix data_type (0=FLOAT, 1=VECTOR, 6=RGBA) & blend_type. */
  mixDataType?: number;
  mixBlendType?: number;
  mixClampResult?: boolean;
  /** Map Range interpolation type (0=LINEAR, 1=STEPPED, 2=SMOOTHSTEP, 3=SMOOTHERSTEP) & clamp. */
  mapRangeInterpolation?: number;
  mapRangeClamp?: boolean;
  colorRamp?: {
    interpolation: number;
    stops: ColorRampStop[];
  };
  texMapping?: {
    loc: [number, number, number];
    rot: [number, number, number];
    scale: [number, number, number];
    type: number;
  };
  noiseDimensions?: number;
  voronoiFeature?: number;
  voronoiDistance?: number;
  waveType?: number;
  waveProfile?: number;
  gradientType?: number;
  /** True when `bNode.flag & NODE_MUTED (0x200)` is set in Blender. */
  muted?: boolean;
  /** Up to 4 curves `[R, G, B, Combined]` from `CurveMapping` for `ShaderNodeRGBCurve`. */
  rgbCurves?: Array<Array<[number, number]>>;
  inputs: ProceduralNodeSocketIR[];
  outputs: ProceduralNodeSocketIR[];
}

export interface ProceduralLinkIR {
  fromNode: string;
  fromSocket: string;
  toNode: string;
  toSocket: string;
}

export interface ProceduralShaderIR {
  materialName: string;
  isProcedural: boolean;
  outputNodeId: string | null;
  nodes: ProceduralNodeIR[];
  links: ProceduralLinkIR[];
}

export interface BlendVolumeShaderParams {
  nodeType: string;
  density: number;
  color: [number, number, number];
  anisotropy: number;
  emissionStrength: number;
  emissionColor: [number, number, number];
  blackbodyIntensity: number;
  blackbodyTint: [number, number, number];
  temperature: number;
}

export interface BlendMaterialData {
  name: string;
  address: bigint;
  useNodes: boolean;
  baseColorFactor: [number, number, number, number];
  metallicFactor: number;
  roughnessFactor: number;
  emissiveFactor: [number, number, number];
  emissiveStrength: number;
  alphaMode: 'OPAQUE' | 'MASK' | 'BLEND';
  alphaCutoff: number;
  doubleSided: boolean;
  transmissionFactor: number;
  ior: number;
  clearcoatFactor: number;
  clearcoatRoughness: number;
  specularFactor: number;
  subsurfaceWeight?: number;
  subsurfaceScale?: number;
  subsurfaceRadius?: [number, number, number];
  sheenWeight?: number;
  sheenRoughness?: number;
  volumeShader?: BlendVolumeShaderParams | null;
  baseColorTexture: bigint | null;
  baseColorTransform: TextureTransform2D | null;
  normalTexture: bigint | null;
  normalScale: number;
  metallicTexture: bigint | null;
  roughnessTexture: bigint | null;
  occlusionTexture: bigint | null;
  occlusionStrength: number;
  emissiveTexture: bigint | null;
  nodeTypes: string[];
  missingExternalTextures: string[];
  proceduralShader: ProceduralShaderIR | null;
}

export interface BlendCameraDofSettings {
  enabled: boolean;
  focusDistance: number;
  focusObjectAddress: bigint;
  focusObjectName: string | null;
  apertureFstop: number;
  apertureBlades: number;
  apertureRatio: number;
  apertureRotation: number;
}

export type SerializedCameraDof = Omit<BlendCameraDofSettings, 'focusObjectAddress'>;

export interface BlendCameraData {
  name: string;
  address: bigint;
  type: 'perspective' | 'orthographic';
  lens: number;
  sensorWidth: number;
  sensorHeight: number;
  sensorFit: number;
  orthoScale: number;
  shiftX: number;
  shiftY: number;
  clipStart: number;
  clipEnd: number;
  dof: BlendCameraDofSettings;
}

export interface BlendCompositorGlare {
  type: 'GHOSTS' | 'STREAKS' | 'FOG_GLOW' | 'SIMPLE_STAR';
  quality: number;
  threshold: number;
  mix: number;
  size: number;
  fade: number;
  streaks: number;
}

export interface BlendCompositorColorBalance {
  lift: [number, number, number];
  gamma: [number, number, number];
  gain: [number, number, number];
  slope: [number, number, number];
  offset: [number, number, number];
  power: [number, number, number];
}

export interface BlendCompositorLensDistortion {
  distortion: number;
  dispersion: number;
  jitter: boolean;
  projector: boolean;
  fit: boolean;
}

export interface BlendCompositorDefocus {
  fstop: number;
  maxBlur: number;
  threshold: number;
  useZBuffer: boolean;
}

export interface BlendCompositorIR {
  enabled: boolean;
  nodeTypes: string[];
  bloom: BlendCompositorGlare | null;
  colorBalance: BlendCompositorColorBalance | null;
  lensDistortion: BlendCompositorLensDistortion | null;
  defocus: BlendCompositorDefocus | null;
}

export type RigidBodyType = 'ACTIVE' | 'PASSIVE';
export type RigidBodyShape =
  | 'BOX'
  | 'SPHERE'
  | 'CAPSULE'
  | 'CYLINDER'
  | 'CONE'
  | 'CONVEX_HULL'
  | 'MESH';

export interface BlendRigidBodyWorld {
  enabled: boolean;
  gravityGltf: [number, number, number];
  substepsPerFrame: number;
  solverIterations: number;
  timeScale: number;
  bodyCount: number;
}

export interface BlendRigidBodyObject {
  objectName: string;
  objectAddress: bigint;
  type: RigidBodyType;
  shape: RigidBodyShape;
  mass: number;
  friction: number;
  restitution: number;
  margin: number;
  linearDamping: number;
  angularDamping: number;
  kinematic: boolean;
  enabled: boolean;
}

export type SerializedRigidBody = Omit<BlendRigidBodyObject, 'objectAddress'>;

export interface BlendPointCacheTrack {
  objectName: string;
  objectAddress: bigint;
  cacheName: string;
  source: 'CLOTH' | 'SOFT_BODY' | 'RIGID_BODY';
  startFrame: number;
  endFrame: number;
  step: number;
  pointCount: number;
  frames: number[];
  positionsGltf: Float32Array;
}

export interface BlendCurvePath {
  name: string;
  address: bigint;
  objectName: string;
  objectAddress: bigint;
  closed: boolean;
  pointsGltf: Float32Array;
  pointCount: number;
  isText: boolean;
  textContent?: string;
}

export interface BlendCollectionInstance {
  instancerObjectName: string;
  instancerObjectAddress: bigint;
  collectionName: string;
  collectionAddress: bigint;
  members: Array<{
    memberObjectAddress: bigint;
    memberObjectName: string;
    meshAddress: bigint;
    matrixWorldBlender: number[];
  }>;
}

export type BlendConstraintType =
  | 'TRACK_TO'
  | 'COPY_LOCATION'
  | 'COPY_ROTATION'
  | 'COPY_SCALE'
  | 'MAINTAIN_VOLUME'
  | 'FOLLOW_PATH'
  | 'IK'
  | 'SPLINE_IK'
  | 'DAMPED_TRACK'
  | 'LOCKED_TRACK'
  | 'LIMIT_LOCATION'
  | 'LIMIT_ROTATION'
  | 'OTHER';

export interface BlendConstraintIR {
  ownerType: 'object' | 'bone';
  ownerObjectName: string;
  ownerObjectAddress: bigint;
  ownerBoneName?: string;
  name: string;
  type: BlendConstraintType;
  blenderTypeCode: number;
  enabled: boolean;
  influence: number;
  targetObjectAddress: bigint;
  targetObjectName: string | null;
  subtarget?: string;
  trackAxis?: string;
  upAxis?: string;
  useX?: boolean;
  useY?: boolean;
  useZ?: boolean;
  invertX?: boolean;
  invertY?: boolean;
  invertZ?: boolean;
  useOffset?: boolean;
  freeAxis?: 'X' | 'Y' | 'Z';
  volume?: number;
  offset?: number;
  offsetFactor?: number;
  followCurve?: boolean;
  poleTargetName?: string | null;
  poleAngle?: number;
  chainLength?: number;
  iterations?: number;
  weight?: number;
  orientWeight?: number;
}

export type SerializedConstraint = Omit<
  BlendConstraintIR,
  'ownerObjectAddress' | 'targetObjectAddress'
>;

export type BlendAreaLightShape = 'SQUARE' | 'RECTANGLE' | 'DISK' | 'ELLIPSE';

export interface BlendLightData {
  name: string;
  address: bigint;
  type: 'point' | 'directional' | 'spot' | 'area';
  color: [number, number, number];
  intensity: number;
  range?: number;
  innerConeAngle?: number;
  outerConeAngle?: number;
  shadowSoftSize: number;
  sunAngle: number;
  areaShape?: BlendAreaLightShape;
  areaSize?: number;
  areaSizeY?: number;
  useNodes: boolean;
  nodeEmissionColor?: [number, number, number];
  nodeEmissionStrength?: number;
  blackbodyKelvin?: number;
  blenderType: string;
  blenderEnergy: number;
}

export interface BlendSkySettings {
  model: 'PREETHAM' | 'HOSEK_WILKIE' | 'NISHITA';
  sunDirection: [number, number, number];
  sunElevation: number;
  sunRotation: number;
  sunIntensity: number;
  altitude: number;
  airDensity: number;
  dustDensity: number;
  ozoneDensity: number;
  turbidity: number;
  groundAlbedo: number;
  sunDisc: boolean;
}

export interface BlendWorldBranch {
  kind: 'solid' | 'environment' | 'sky' | 'gradient';
  color: [number, number, number];
  strength: number;
  imageAddress?: bigint | null;
  imageName?: string;
  imagePath?: string;
  rotationEuler?: [number, number, number];
  sky?: BlendSkySettings;
  gradientStops?: ColorRampStop[];
}

export interface BlendWorldData {
  name: string;
  address: bigint;
  useNodes: boolean;
  horizonColor: [number, number, number];
  environment: BlendWorldBranch;
  cameraBackground: BlendWorldBranch | null;
  hasLightPathSplit: boolean;
}

export interface BlendColorManagement {
  viewTransform: string;
  look: string;
  exposure: number;
  exposureMultiplier: number;
  gamma: number;
  displayDevice: string;
}

export interface BlendTimelineInfo {
  fps: number;
  fpsBase: number;
  effectiveFps: number;
  startFrame: number;
  endFrame: number;
  currentFrame: number;
  renderEngine: string;
}

export interface BlendModifierInfo {
  name: string;
  type: string;
  enabledViewport: boolean;
  enabledRender: boolean;
  evaluated: boolean;
}

export interface GeoNodesInstanceBatch {
  sourceObjectName: string;
  instanceObjectAddress: bigint;
  instanceMeshAddress: bigint;
  matricesGltf: Float32Array;
  count: number;
  nodeGroupName: string;
}

export interface BlendBoneData {
  name: string;
  parentName: string | null;
  headBlender: [number, number, number];
  tailBlender: [number, number, number];
  armMatrixBlender: number[];
  localMatrixBlender: number[];
  length: number;
}

export interface BlendArmatureData {
  name: string;
  address: bigint;
  bones: BlendBoneData[];
  /** True when `bArmature.flag & 1` (`ARM_RESTPOS`) forces the armature into Rest Position. */
  restPosition?: boolean;
}

export interface BlendPoseChannelData {
  boneName: string;
  loc: [number, number, number];
  quat: [number, number, number, number];
  eul: [number, number, number];
  scale: [number, number, number];
  rotMode: number;
  poseMatrixBlender: number[];
  /** True when `bPoseChannel.pose_mat` held a valid non-singular affine transform. */
  hasValidPoseMatrix?: boolean;
}

export interface BlendKeyframeChannel {
  targetType: 'object' | 'bone' | 'shapekey' | 'camera' | 'light' | 'material';
  targetObjectAddress: bigint;
  targetName: string;
  boneName?: string;
  shapeKeyName?: string;
  property: 'translation' | 'rotation' | 'scale' | 'weights' | 'lens' | 'dofFocusDistance' | 'energy' | 'color';
  times: Float32Array;
  values: Float32Array;
  interpolation: 'LINEAR' | 'STEP';
}

export interface BlendAnimationClip {
  name: string;
  actionAddress: bigint;
  slotHandle: number | null;
  format: 'legacy' | 'slotted';
  duration: number;
  channels: BlendKeyframeChannel[];
  /** True when extracted from a standalone/pose library `AC` action not directly bound to `Object.adt.action`. */
  isLibraryAction?: boolean;
}

export interface BlendObjectData {
  name: string;
  address: bigint;
  type: string;
  typeCode: number;
  dataAddress: bigint;
  parentAddress: bigint;
  parentInvBlender: number[];
  hasValidParentInv: boolean;
  partype: number;
  parsubstr: string;
  transflag: number;
  armatureAddress: bigint;
  instanceCollectionAddress: bigint;
  matrixWorldBlender: number[];
  matrixLocalBlender: number[];
  composedLocalBlender: number[];
  hasValidObmat: boolean;
  materialOverrides: (bigint | null)[];
  materialBits: number[];
  vertexGroupNames: string[];
  poseChannels: Map<string, BlendPoseChannelData>;
  actionAddress: bigint;
  actionSlotHandle: number;
  modifiers: BlendModifierInfo[];
  hidden: boolean;
  /** Whether the object is visible in Blender's viewport (`(visibility_flag & 1) === 0`). */
  visibleViewport: boolean;
  /** Whether the object is enabled for Blender rendering (`(visibility_flag & 4) === 0`). */
  visibleRender: boolean;
  collections: string[];
  /** Custom properties extracted from `Object.id.properties` (`IDProperty`). */
  customProperties: BlendCustomProperties;
}

export interface BlendCollectionInfo {
  name: string;
  address: bigint;
  objectAddresses: bigint[];
  children: BlendCollectionInfo[];
  hidden: boolean;
  excludedInViewLayer?: boolean;
  instanceOffset?: [number, number, number];
  customProperties?: BlendCustomProperties;
}

export interface BlendSceneData {
  name: string;
  address: bigint;
  activeCameraAddress: bigint;
  worldAddress: bigint;
  renderWidth: number;
  renderHeight: number;
  objectAddresses: bigint[];
  collections: BlendCollectionInfo[];
  worldColor: [number, number, number];
  colorManagement: BlendColorManagement;
  timeline: BlendTimelineInfo;
  compositor: BlendCompositorIR | null;
  rigidBodyWorld: BlendRigidBodyWorld | null;
  customProperties: BlendCustomProperties;
}

// ---------------------------------------------------------------------------
// 3. Zero-GLB Transferable ParsedBlendScene (Worker -> Renderer Direct Format)
// ---------------------------------------------------------------------------

export interface ParsedImage {
  id: number;
  name: string;
  filepath: string;
  packed: boolean;
  mimeType: string | null;
  colorspace: string;
  isHdr: boolean;
  /** Compact standalone Uint8Array (never sharing the full .blend ArrayBuffer). */
  bytes: Uint8Array | null;
  /** Optional multi-tile UDIM packed image payloads (`1001`, `1002`, `1003`, ...). */
  udimTiles?: BlendUdimTile[];
}

export interface ParsedMaterial {
  id: number;
  name: string;
  useNodes: boolean;
  baseColorFactor: [number, number, number, number];
  metallicFactor: number;
  roughnessFactor: number;
  emissiveFactor: [number, number, number];
  emissiveStrength: number;
  alphaMode: 'OPAQUE' | 'MASK' | 'BLEND';
  alphaCutoff: number;
  doubleSided: boolean;
  transmissionFactor: number;
  ior: number;
  clearcoatFactor: number;
  clearcoatRoughness: number;
  specularFactor: number;
  subsurfaceWeight?: number;
  subsurfaceScale?: number;
  subsurfaceRadius?: [number, number, number];
  sheenWeight?: number;
  sheenRoughness?: number;
  volumeShader?: BlendVolumeShaderParams | null;
  baseColorImageId: number | null;
  baseColorTransform: TextureTransform2D | null;
  normalImageId: number | null;
  normalScale: number;
  metallicImageId: number | null;
  roughnessImageId: number | null;
  occlusionImageId: number | null;
  occlusionStrength: number;
  emissiveImageId: number | null;
  nodeTypes: string[];
  missingExternalTextures: string[];
  proceduralShader: ProceduralShaderIR | null;
}

export interface ParsedMeshPrimitive {
  materialSlot: number;
  positions: Float32Array;
  normals: Float32Array;
  uvs: Float32Array | null;
  colors: Uint8Array | null;
  joints: Uint16Array | null;
  weights: Float32Array | null;
  morphTargets: Array<{
    name: string;
    weight: number;
    positionDeltas: Float32Array;
  }>;
  indices: Uint16Array | Uint32Array;
  customAttributes?: Record<string, { itemSize: number; array: Float32Array }>;
}

export interface ParsedMesh {
  id: number;
  /** Stable dedup key (shared datablock or per-object modified mesh). */
  cacheKey: string;
  name: string;
  layout: 'legacy-mvert' | 'modern-soa';
  vertexCount: number;
  polygonCount: number;
  triangleCount: number;
  hasUVs: boolean;
  hasVertexColors: boolean;
  hasSkinning: boolean;
  shapeKeyNames: string[];
  shapeKeyDefaults: number[];
  materialIds: (number | null)[];
  /** Precomputed local-space Y-up bounding box for instant frustum culling & lazy streaming. */
  bboxMin?: [number, number, number];
  bboxMax?: [number, number, number];
  /** Optional named point float attributes (e.g. `Group2` pin weights for cloth dynamics). */
  customFloatAttributes?: Record<string, Float32Array>;
  primitives: ParsedMeshPrimitive[];
}

export interface ParsedCamera {
  id: number;
  name: string;
  type: 'perspective' | 'orthographic';
  lens: number;
  sensorWidth: number;
  sensorHeight: number;
  sensorFit: number;
  orthoScale: number;
  shiftX: number;
  shiftY: number;
  clipStart: number;
  clipEnd: number;
  dof: SerializedCameraDof;
}

export interface ParsedLight {
  id: number;
  name: string;
  type: 'point' | 'directional' | 'spot' | 'area';
  color: [number, number, number];
  intensity: number;
  range?: number;
  innerConeAngle?: number;
  outerConeAngle?: number;
  shadowSoftSize: number;
  sunAngle: number;
  areaShape?: BlendAreaLightShape;
  areaSize?: number;
  areaSizeY?: number;
  blenderType: string;
  blenderEnergy: number;
}

export interface ParsedWorldBranch {
  kind: 'solid' | 'environment' | 'sky' | 'gradient';
  color: [number, number, number];
  strength: number;
  imageId: number | null;
  imageName?: string;
  imagePath?: string;
  rotationEuler?: [number, number, number];
  sky?: BlendSkySettings;
  gradientStops?: ColorRampStop[];
}

export interface ParsedWorld {
  id: number;
  name: string;
  useNodes: boolean;
  horizonColor: [number, number, number];
  environment: ParsedWorldBranch;
  cameraBackground: ParsedWorldBranch | null;
  hasLightPathSplit: boolean;
}

export interface ParsedArmatureBone {
  name: string;
  parentIndex: number; // -1 for root bone
  localMatrixYUp: Float32Array;
}

export interface ParsedArmature {
  id: number;
  name: string;
  bones: ParsedArmatureBone[];
}

export interface ParsedSkinBinding {
  armatureNodeId: number;
  armatureId: number;
  inverseBindMatrices: Float32Array;
  /** Compact mapping from local vertex joint index `0..K-1` -> armature bone index `0..N-1`. */
  boneIndices?: number[];
}

export interface ParsedSceneNode {
  id: number;
  name: string;
  blenderType: string;
  parentId: number; // -1 for root node
  /** Optional bone name when parented via Blender `PARBONE` (`partype === 4`). */
  parentBoneName?: string;
  /** Local column-major 4x4 matrix in Three.js Y-up space. */
  localMatrixYUp: Float32Array;
  meshId: number | null;
  /** Resolved per-slot material IDs (incorporating Object materialOverrides & matbits). */
  materialIds: (number | null)[];
  cameraId: number | null;
  lightId: number | null;
  armatureId: number | null;
  skin: ParsedSkinBinding | null;
  collections: string[];
  modifiers: BlendModifierInfo[];
  hidden: boolean;
  visibleViewport: boolean;
  visibleRender: boolean;
  /** Custom properties extracted from `Object.id.properties`. */
  customProperties: BlendCustomProperties;
  isCollectionInstanceMember?: boolean;
}

export interface ParsedGeoNodesBatch {
  sourceObjectName: string;
  nodeGroupName: string;
  meshId: number;
  materialIds: (number | null)[];
  count: number;
  matricesYUp: Float32Array;
}

export type GNSocketType =
  | 'float'
  | 'int'
  | 'bool'
  | 'vector'
  | 'rgba'
  | 'string'
  | 'geometry'
  | 'object'
  | 'collection'
  | 'material'
  | 'rotation'
  | 'unknown';

export interface GNSocketIR {
  name: string;
  identifier: string;
  type: GNSocketType;
  defaultValue: number | boolean | number[] | string | null;
  objectName?: string | null;
  collectionName?: string | null;
  materialName?: string | null;
}

export interface GNZoneItemIR {
  name: string;
  socketType: number;
  attributeDomain?: number;
  identifier: number;
}

export interface GNNodeStorageIR {
  mapRange?: {
    dataType: number;
    interpolation: number;
    clamp: boolean;
  };
  switchInputType?: number;
  fillType?: number;
  transformSpace?: number;
  mode?: number;
  attributeDomain?: number;
  attributeDataType?: number;
  sampleClamp?: boolean;
  floatCurvePoints?: Array<[number, number]>;
  noiseDimensions?: number;
  repeatOutputNodeId?: number;
  repeatItems?: GNZoneItemIR[];
  simOutputNodeId?: number;
  simItems?: GNZoneItemIR[];
  colorRamp?: {
    interpolation: number;
    stops: ColorRampStop[];
  };
  mixDataType?: number;
  mixBlendType?: number;
  mixClampResult?: boolean;
  subdivUvSmooth?: number;
  deleteDomain?: number;
  deleteMode?: number;
  randomDataType?: number;
  pointsToVolumeResMode?: number;
  volumeToMeshResMode?: number;
}

export interface GNNodeIR {
  id: string;
  identifier: number;
  idname: string;
  name: string;
  muted: boolean;
  custom1: number;
  custom2: number;
  groupTreeId?: string | null;
  objectName?: string | null;
  collectionName?: string | null;
  storage?: GNNodeStorageIR;
  inputs: GNSocketIR[];
  outputs: GNSocketIR[];
}

export interface GNLinkIR {
  fromNode: string;
  fromSocket: string;
  toNode: string;
  toSocket: string;
  multiInputSortId?: number;
}

export interface GNTreeIR {
  id: string;
  name: string;
  nodes: GNNodeIR[];
  links: GNLinkIR[];
}

export interface GNBaseMeshSnapshot {
  name: string;
  positionsBlender: Float32Array;
  loopVerts: Int32Array;
  polyLoopStarts: Int32Array;
  polyLoopCounts: Int32Array;
  polyMatIndex: Int16Array;
  polySmooth: Uint8Array;
  loopUVsBlender: Float32Array | null;
  materialNames: (string | null)[];
  /** Optional point-domain float attributes (e.g. vertex group weights like `"Leaves"`, `"Moss"`). */
  pointFloatAttrs?: Record<string, Float32Array>;
}

export interface GNObjectRefSnapshot {
  name: string;
  matrixWorldBlender: number[];
  mesh?: GNBaseMeshSnapshot | null;
}

export interface GNCollectionMemberSnapshot {
  objectName: string;
  objectAddressHex?: string;
  meshKey: string;
  matrixBlender: number[];
}

export interface GNCollectionRefSnapshot {
  name: string;
  instanceOffset: [number, number, number];
  /** Top-level children grouped so `Separate Children` picks individual leaf/moss prototypes cleanly. */
  children: GNCollectionMemberSnapshot[][];
}

export interface ParsedGeoNodesProgram {
  objectName: string;
  modifierName: string;
  nodeGroupName: string;
  rootTreeId: string;
  trees: Record<string, GNTreeIR>;
  modifierInputs: Record<string, number | boolean | number[] | string | null>;
  inputAttributeMap?: Record<string, string>;
  outputAttributeMap: Record<string, string>;
  hasSceneTime: boolean;
  hasSimulationZone: boolean;
  hasRepeatZone: boolean;
  referencedObjectNames: string[];
  referencedObjects: Record<string, GNObjectRefSnapshot>;
  referencedCollections?: Record<string, GNCollectionRefSnapshot>;
  collectionMeshes?: Record<string, GNBaseMeshSnapshot>;
  objectMatrixBlender: number[];
  baseMesh: GNBaseMeshSnapshot;
  materialIdByName: Record<string, number>;
  /** Optional post-Geometry-Nodes bevel parameters (from trailing `BevelModifierData`). */
  postBevel?: { width: number; segments: number } | null;
}

export interface ParsedCurvePath {
  name: string;
  objectName: string;
  closed: boolean;
  isText: boolean;
  textContent?: string;
  pointCount: number;
  pointsYUp: Float32Array;
}

export interface ParsedPointCache {
  objectName: string;
  cacheName: string;
  source: 'CLOTH' | 'SOFT_BODY' | 'RIGID_BODY';
  startFrame: number;
  endFrame: number;
  step: number;
  pointCount: number;
  frames: number[];
  positionsYUp: Float32Array;
}

export interface ParsedAnimationTrack {
  targetType: 'object' | 'bone' | 'shapekey' | 'camera' | 'light' | 'material';
  targetNodeId: number; // -1 if bone/global lookup by name
  targetName: string;
  boneName?: string;
  property: 'translation' | 'rotation' | 'scale' | 'weights' | 'lens' | 'dofFocusDistance';
  times: Float32Array;
  values: Float32Array;
  interpolation: 'LINEAR' | 'STEP';
}

export interface ParsedAnimationClip {
  name: string;
  format: 'legacy' | 'slotted';
  duration: number;
  tracks: ParsedAnimationTrack[];
  /** True for standalone/Action-Constraint pose library clips (selectable, not auto-played over rest pose). */
  isLibraryAction?: boolean;
}

export type FluidDomainType = 'LIQUID' | 'GAS';
export type FluidSolverMethod = 'APIC' | 'FLIP';
export type FluidFlowBehavior = 'INFLOW' | 'OUTFLOW' | 'GEOMETRY';
export type FluidFlowType = 'LIQUID' | 'SMOKE' | 'FIRE' | 'BOTH';
export type FluidEffectorType = 'COLLISION' | 'GUIDE';

export interface FluidBorderCollisions {
  front: boolean;
  back: boolean;
  right: boolean;
  left: boolean;
  top: boolean;
  bottom: boolean;
}

export interface FluidKeyframe {
  frame: number;
  value: number;
  interpolation: 'CONSTANT' | 'LINEAR' | 'BEZIER';
}

export interface ParsedFluidMeshSnapshot {
  /** Local-space vertices in Three.js Y-up coordinates (`3 * vertCount`). */
  positionsYUp: Float32Array;
  /** Triangulated indices (`3 * triCount`). */
  indices: Uint32Array;
  localMinYUp: [number, number, number];
  localMaxYUp: [number, number, number];
}

export interface ParsedFluidFlow {
  objectName: string;
  flowType: FluidFlowType;
  behavior: FluidFlowBehavior;
  useInflow: boolean;
  useInitialVelocity: boolean;
  /** Initial velocity in Y-up world/local space (`vel_coord` converted from Blender Z-up). */
  velocityCoordYUp: [number, number, number];
  velocityNormal: number;
  velocityRandom: number;
  velocityMultiplier: number;
  surfaceDistance: number;
  /** Initial world matrix of this Flow object in Y-up space (column-major 16 floats). */
  matrixWorldYUp: number[];
  mesh: ParsedFluidMeshSnapshot;
  /** Optional animated `use_inflow` F-Curve keyframes (frame -> 0/1). */
  useInflowTrack?: FluidKeyframe[];
  /** Optional animated `velocity_coord` X/Y/Z (Blender Z-up) F-Curve tracks. */
  velocityTrackBlenderX?: FluidKeyframe[];
  velocityTrackBlenderY?: FluidKeyframe[];
  velocityTrackBlenderZ?: FluidKeyframe[];
}

export interface ParsedFluidEffector {
  objectName: string;
  effectorType: FluidEffectorType;
  enabled: boolean;
  surfaceDistance: number;
  velocityMultiplier: number;
  matrixWorldYUp: number[];
  mesh: ParsedFluidMeshSnapshot;
}

export interface ParsedFluidSimulation {
  domainObjectName: string;
  modifierName: string;
  domainType: FluidDomainType;
  simulationMethod: FluidSolverMethod;
  flipRatio: number;
  gravityYUp: [number, number, number];
  borderCollisions: FluidBorderCollisions;
  resolutionMax: number;
  timeScale: number;
  cflCondition: number;
  timestepsMin: number;
  timestepsMax: number;
  viscosity: number;
  surfaceTension: number;
  useMesh: boolean;
  useFlipParticles: boolean;
  useSprayParticles: boolean;
  useFoamParticles: boolean;
  useBubbleParticles: boolean;
  particleRadius: number;
  meshParticleRadius: number;
  cacheFrameStart: number;
  cacheFrameEnd: number;
  /** World matrix of the Domain object in Y-up space (column-major 16 floats). */
  matrixWorldYUp: number[];
  localMinYUp: [number, number, number];
  localMaxYUp: [number, number, number];
  flows: ParsedFluidFlow[];
  effectors: ParsedFluidEffector[];
}

export interface ParsedVolumeObject {
  objectName: string;
  nodeId: number;
  source: 'OPENVDB' | 'MANTAFLOW_GAS';
  filepath: string;
  isSequence: boolean;
  frameStart: number;
  frameDuration: number;
  materialId: number | null;
  shader: BlendVolumeShaderParams;
  /** Local volume AABB min/max in Three.js Y-up coordinates. */
  boundsMinYUp: [number, number, number];
  boundsMaxYUp: [number, number, number];
  /** World transform of the volume object in Three.js Y-up space. */
  matrixWorldYUp: number[];
  /** Optional embedded packed OpenVDB/voxel 3D grid resolution (`[nx, ny, nz]`) & normalized density [0..255]. */
  gridResolution?: [number, number, number];
  densityGrid?: Uint8Array;
  temperatureGrid?: Uint8Array;
}

export interface ParsedOceanSurface {
  objectName: string;
  modifierName: string;
  geometryMode: 'GENERATE' | 'DISPLACE';
  resolution: number;
  spatialSize: number;
  size: number;
  repeatX: number;
  repeatY: number;
  windVelocity: number;
  waveScale: number;
  choppiness: number;
  waveDirection: number;
  waveAlignment: number;
  damp: number;
  smallestWave: number;
  depth: number;
  foamCoverage: number;
  time: number;
  seed: number;
}

export interface ParsedParticleEmitter {
  objectName: string;
  name: string;
  isHair: boolean;
  count: number;
  startFrame: number;
  endFrame: number;
  lifetime: number;
  lifetimeRandom: number;
  normalVelocity: number;
  randomVelocity: number;
  size: number;
  randSize: number;
  gravityFactor: number;
  seed: number;
  prototypeMeshId: number | null;
  prototypeMaterialIds: (number | null)[];
  /** Emitter world-space surface spawn points in Three.js Y-up space (`3 * spawnCount`). */
  spawnPositionsYUp: Float32Array;
  /** Emitter world-space surface spawn normals in Three.js Y-up space (`3 * spawnCount`). */
  spawnNormalsYUp: Float32Array;
}

export interface ParsedSceneDescriptor {
  id: number;
  name: string;
  activeCameraNodeId: number | null;
  worldId: number | null;
  renderWidth: number;
  renderHeight: number;
  worldColor: [number, number, number];
  colorManagement: BlendColorManagement;
  timeline: BlendTimelineInfo;
  compositor: BlendCompositorIR | null;
  rigidBodyWorld: BlendRigidBodyWorld | null;
  collections: string[];
  /** Custom properties extracted from `Scene.id.properties`. */
  customProperties: BlendCustomProperties;
  nodes: ParsedSceneNode[];
  geoNodesBatches: ParsedGeoNodesBatch[];
  /** Live executable Geometry Nodes programs (Repeat Zones, Simulation Zones, SceneTime animations). */
  geoNodesPrograms: ParsedGeoNodesProgram[];
  /** Live Blender Mantaflow / Elbeem Liquid & Fluid simulations extracted from `FluidModifierData`. */
  fluidSimulations: ParsedFluidSimulation[];
  /** Native OpenVDB (`VO`) & Mantaflow GAS volumetric domains rendered via WebGL2 3D raymarching. */
  volumes?: ParsedVolumeObject[];
  /** Live `OceanModifierData` Phillips-spectrum ocean surfaces evaluated in real time. */
  oceanSurfaces?: ParsedOceanSurface[];
  /** Live ballistic / gravity `PARTICLE_SYSTEM` emitters driven via GPU `InstancedMesh`. */
  particleEmitters?: ParsedParticleEmitter[];
  curvePaths: ParsedCurvePath[];
  pointCaches: ParsedPointCache[];
  rigidBodies: SerializedRigidBody[];
  constraints: SerializedConstraint[];
}

export interface ParseStats {
  inputBytes: number;
  uncompressedBytes: number;
  parseMs: number;
  sceneCount: number;
  objectCount: number;
  meshCount: number;
  primitiveCount: number;
  vertexCount: number;
  triangleCount: number;
  materialCount: number;
  proceduralMaterialCount: number;
  imageCount: number;
  packedImageCount: number;
  cameraCount: number;
  lightCount: number;
  areaLightCount: number;
  armatureCount: number;
  animationCount: number;
  shapeKeyCount: number;
  evaluatedModifierCount: number;
  geoNodesInstanceCount: number;
  fluidDomainCount: number;
  volumeCount?: number;
  oceanCount?: number;
  particleEmitterCount?: number;
  rigidBodyCount: number;
  pointCacheCount: number;
  curveCount: number;
  collectionInstanceCount: number;
  constraintCount: number;
  customPropertyCount: number;
}

/**
 * Complete engine-agnostic, zero-GLB, Web-Worker-Transferable AST of a `.blend` file.
 * Consumed directly by `plugblend/three` or any third-party renderer (Babylon.js, PlayCanvas, WebGPU).
 */
export interface ParsedBlendScene {
  header: BlendHeader;
  activeSceneIndex: number;
  images: ParsedImage[];
  materials: ParsedMaterial[];
  meshes: ParsedMesh[];
  cameras: ParsedCamera[];
  lights: ParsedLight[];
  worlds: ParsedWorld[];
  armatures: ParsedArmature[];
  scenes: ParsedSceneDescriptor[];
  animations: ParsedAnimationClip[];
  warnings: BlendWarning[];
  stats: ParseStats;
}

// ---------------------------------------------------------------------------
// 4. Parser, Worker & Performance Configuration Types (Engine-Agnostic)
// ---------------------------------------------------------------------------

export type LoadStage =
  | 'downloading'
  | 'decompressing'
  | 'parsing-header'
  | 'parsing-sdna'
  | 'extracting-meshes'
  | 'evaluating-modifiers'
  | 'extracting-materials'
  | 'extracting-animations'
  | 'building-scene'
  | 'complete';

export interface LoadProgressEvent {
  stage: LoadStage;
  /** Normalized progress in `[0, 1]`. */
  progress: number;
  /** Bytes loaded during `'downloading'` stage, if known. */
  loadedBytes?: number;
  /** Total byte size during `'downloading'` stage, if known. */
  totalBytes?: number;
  message: string;
}

export interface ParseBlendOptions {
  sceneName?: string;
  allScenes?: boolean;
  includeHidden?: boolean;
  includeLights?: boolean;
  includeCameras?: boolean;
  evaluateModifiers?: boolean;
  includeAnimations?: boolean;
  includeProceduralShaders?: boolean;
  tessellateCurves?: boolean;
  expandCollectionInstances?: boolean;
  /** Optional pluggable Zstandard decompressor hook (overrides built-in `fzstd`). */
  decompressZstd?: BlendDecompressorHook;
  /** Optional pluggable Gzip decompressor hook (overrides native `DecompressionStream` / `fflate`). */
  decompressGzip?: BlendDecompressorHook;
  /** Disable built-in `fzstd` fallback if you strictly want custom/external Zstd handling (default: true). */
  allowBuiltinZstd?: boolean;
  /** Optional isolated extension registry (defaults to `defaultExtensionRegistry`). */
  extensions?: PlugBlendExtensionRegistry;
  /** Optional progress listener invoked at each parsing stage. */
  onProgress?: (event: LoadProgressEvent) => void;
  /** Optional max LRU cache budget (bytes) when streaming huge >160MB Seekable Zstd .blend files (default: 64MB). */
  pagedCacheBytes?: number;
  /** Skip unpacking raw bytes for huge unused images over this threshold (bytes) if unreferenced by active scene materials. */
  skipUnusedImages?: boolean;
  /** Optional soft triangle budget per mesh / scene during parsing for extreme multi-million-poly studio files. */
  maxTriangles?: number;
}

export interface BlendWorkerParserOptions extends ParseBlendOptions {
  /** Parse off-main-thread in a Web Worker using Transferable buffers (default: true). */
  useWorker?: boolean;
  /** Optional custom Worker URL or factory for custom bundler setups. */
  workerUrl?: string | URL;
  workerFactory?: () => Worker;
  /** Optional AbortSignal to cancel in-flight downloads or worker parses. */
  signal?: AbortSignal;
  /** Completion lifecycle hook. */
  onLoad?: (scene: ParsedBlendScene) => void;
  /** Error lifecycle hook. */
  onError?: (error: Error) => void;
}

export type PerformancePreset = 'auto' | 'low' | 'medium' | 'high' | 'ultra';
export type ShadowQuality = 'off' | 'low' | 'medium' | 'high';
export type RenderMode = 'continuous' | 'on-demand';
export type ShadingMode = 'pbr' | 'clay' | 'normals' | 'wireframe';
export type WorldMode = 'studio' | 'blender';

export interface PerformanceSettings {
  preset: PerformancePreset;
  maxPixelRatio: number;
  antialias: boolean;
  shadowQuality: ShadowQuality;
  targetFPS: number;
  powerPreference: WebGLPowerPreference;
  useWorker: boolean;
  pauseWhenOffscreen: boolean;
  autoScaleDPR: boolean;
  renderMode: RenderMode;
  /** Automatically collapse repeated static meshes into InstancedMesh (default: true). */
  autoInstance: boolean;
  /** Minimum identical instances required before auto-instancing kicks in (default: 2). */
  autoInstanceThreshold: number;
  /** Enable progressive, time-sliced GPU hydration & lazy texture decoding (default: true). */
  lazyLoad: boolean;
  /** Prioritize & stream only meshes intersecting the active camera frustum first (default: true). */
  frustumStreaming: boolean;
  /** Geometry detail multiplier in `(0.15, 1.0]` for automatic LOD & mesh downscaling on heavy scenes. */
  lodBias: number;
  /** Maximum decoded texture width/height in pixels (downscales oversized 4K/8K packed images). */
  maxTextureSize: number;
  /** Soft scene triangle budget above which ultra-dense meshes auto-generate simplified LOD tiers. */
  maxTriangles: number;
  /** Max main-thread GPU upload time budget per animation frame during streaming (ms). */
  uploadBudgetMs: number;
}

export type PerformanceConfig = Partial<PerformanceSettings>;

export interface PerformanceMetrics {
  fps: number;
  frameTimeMs: number;
  renderTimeMs: number;
  pixelRatio: number;
  targetPixelRatio: number;
  drawCalls: number;
  triangles: number;
  geometries: number;
  textures: number;
  instancedBatches: number;
  paused: boolean;
  pauseReason: 'none' | 'offscreen' | 'hidden' | 'idle' | 'manual';
  memoryMB: number | null;
  /** Number of mesh nodes currently hydrated onto GPU (when lazy/frustum streaming is active). */
  hydratedMeshes?: number;
  /** Total mesh nodes registered for lazy/frustum streaming. */
  totalStreamMeshes?: number;
  /** Meshes currently deferred outside camera frustum. */
  culledStreamMeshes?: number;
}
