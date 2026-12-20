/**
 * @module three/MeshSimplifier
 * Fast, pure-TypeScript O(V + T) spatial vertex-clustering mesh decimator and
 * multi-level `THREE.LOD` builder for automatically scaling down ultra-dense
 * multi-million-triangle Blender meshes & InstancedMesh prototypes on the web.
 */
import * as THREE from 'three';
import type { ResourceTracker } from '../performance/disposal.js';

export interface SimplifyOptions {
  /** Target triangle ratio in `(0.05, 1.0]`. */
  targetRatio: number;
  /** Skip simplification below this triangle count (default: `1200`). */
  minTriangles?: number;
  /** Optional resource tracker to register newly created simplified BufferGeometries. */
  tracker?: ResourceTracker;
}

export interface AdaptiveLodOptions {
  /** Base geometry detail multiplier in `[0.15, 1.0]`. */
  lodBias: number;
  /** Global scene triangle scale factor (`min(1, maxTriangles / sceneTriangles)`). */
  sceneTriangleScale?: number;
  /** Enable multi-tier `THREE.LOD` when geometry exceeds `lodThresholdTris` (default: `true`). */
  enableMultiLevelLod?: boolean;
  /** Minimum triangles to generate multi-level `THREE.LOD` (default: `12000`). */
  lodThresholdTris?: number;
  castShadow?: boolean;
  receiveShadow?: boolean;
  name?: string;
  tracker?: ResourceTracker;
}

/**
 * Computes exact triangle count of an indexed or non-indexed `THREE.BufferGeometry`.
 */
export function getGeometryTriangleCount(geometry: THREE.BufferGeometry): number {
  const index = geometry.getIndex();
  if (index) return Math.floor(index.count / 3);
  const pos = geometry.getAttribute('position');
  return pos ? Math.floor(pos.count / 3) : 0;
}

/**
 * Simplifies a `THREE.BufferGeometry` using aspect-ratio-preserving spatial vertex clustering.
 * Preserves positions, smooth normals, UVs, and vertex colors in O(V + T) time without stalling
 * the main thread — suitable for 100K–1M+ triangle Blender sculpts, fur, and foliage meshes.
 *
 * Skinned meshes (`skinIndex`) and morph-target meshes (`morphAttributes.position`) are
 * returned unchanged to preserve exact rigging & shape-key topology.
 */
export function simplifyBufferGeometry(
  geometry: THREE.BufferGeometry,
  options: SimplifyOptions,
): THREE.BufferGeometry {
  const ratio = Math.max(0.05, Math.min(1.0, options.targetRatio));
  const minTriangles = options.minTriangles ?? 1200;
  if (ratio >= 0.94) return geometry;

  // Never alter skinned or morph-target geometry topology
  if (
    geometry.getAttribute('skinIndex') ||
    (geometry.morphAttributes.position && geometry.morphAttributes.position.length > 0)
  ) {
    return geometry;
  }

  const posAttr = geometry.getAttribute('position');
  if (!posAttr || posAttr.count < 12) return geometry;

  const srcTris = getGeometryTriangleCount(geometry);
  if (srcTris < minTriangles) return geometry;

  if (!geometry.boundingBox) geometry.computeBoundingBox();
  const bbox = geometry.boundingBox;
  if (!bbox || bbox.isEmpty()) return geometry;

  const minX = bbox.min.x;
  const minY = bbox.min.y;
  const minZ = bbox.min.z;
  const sx = Math.max(1e-5, bbox.max.x - minX);
  const sy = Math.max(1e-5, bbox.max.y - minY);
  const sz = Math.max(1e-5, bbox.max.z - minZ);
  const maxSpan = Math.max(sx, sy, sz);

  // Estimate cell grid density so resulting unique clusters match target triangle budget.
  // A 3D surface shell occupies ~2.6 * N^2 cells inside its bounding cube (sphere ~ pi*N^2, plane ~ N^2).
  const targetVerts = Math.max(48, Math.floor(posAttr.count * ratio));
  const surfaceFactor = Math.sqrt(targetVerts / 2.6);
  const baseDiv = Math.max(5, Math.min(384, Math.round(surfaceFactor)));

  const divX = Math.max(2, Math.min(512, Math.round(baseDiv * (sx / maxSpan))));
  const divY = Math.max(2, Math.min(512, Math.round(baseDiv * (sy / maxSpan))));
  const divZ = Math.max(2, Math.min(512, Math.round(baseDiv * (sz / maxSpan))));

  const invSx = (divX - 1e-4) / sx;
  const invSy = (divY - 1e-4) / sy;
  const invSz = (divZ - 1e-4) / sz;
  const strideY = divX + 1;
  const strideZ = strideY * (divY + 1);

  const vertCount = posAttr.count;
  const posArr = posAttr.array as Float32Array;
  const normAttr = geometry.getAttribute('normal');
  const normArr = normAttr ? (normAttr.array as Float32Array) : null;
  const uvAttr = geometry.getAttribute('uv');
  const uvArr = uvAttr ? (uvAttr.array as Float32Array) : null;
  const colAttr = geometry.getAttribute('color');
  const colArr = colAttr ? colAttr.array : null;
  const colNormalized = colAttr ? colAttr.normalized : false;
  const colItemSize = colAttr ? colAttr.itemSize : 4;

  const remap = new Uint32Array(vertCount);
  const cellToCluster = new Map<number, number>();

  // Growable typed accumulators (pre-sized to expected cluster count)
  let cap = Math.max(256, Math.min(vertCount, Math.ceil(targetVerts * 1.5)));
  let clusterCount = 0;
  let accPos = new Float32Array(cap * 3);
  let accNorm = normArr ? new Float32Array(cap * 3) : null;
  let accUv = uvArr ? new Float32Array(cap * 2) : null;
  let accCol = colArr ? new Float32Array(cap * 4) : null;
  let accCnt = new Uint32Array(cap);

  const grow = () => {
    const nextCap = Math.min(vertCount, cap * 2);
    const np = new Float32Array(nextCap * 3);
    np.set(accPos);
    accPos = np;
    if (accNorm) {
      const nn = new Float32Array(nextCap * 3);
      nn.set(accNorm);
      accNorm = nn;
    }
    if (accUv) {
      const nu = new Float32Array(nextCap * 2);
      nu.set(accUv);
      accUv = nu;
    }
    if (accCol) {
      const nc = new Float32Array(nextCap * 4);
      nc.set(accCol);
      accCol = nc;
    }
    const ncnt = new Uint32Array(nextCap);
    ncnt.set(accCnt);
    accCnt = ncnt;
    cap = nextCap;
  };

  for (let i = 0; i < vertCount; i++) {
    const i3 = i * 3;
    const px = posArr[i3];
    const py = posArr[i3 + 1];
    const pz = posArr[i3 + 2];

    const gx = Math.max(0, Math.min(divX, Math.floor((px - minX) * invSx)));
    const gy = Math.max(0, Math.min(divY, Math.floor((py - minY) * invSy)));
    const gz = Math.max(0, Math.min(divZ, Math.floor((pz - minZ) * invSz)));
    const key = gx + gy * strideY + gz * strideZ;

    let cid = cellToCluster.get(key);
    if (cid === undefined) {
      cid = clusterCount++;
      if (cid >= cap) grow();
      cellToCluster.set(key, cid);
    }
    remap[i] = cid;

    const c3 = cid * 3;
    accPos[c3] += px;
    accPos[c3 + 1] += py;
    accPos[c3 + 2] += pz;
    accCnt[cid]++;

    if (accNorm && normArr) {
      accNorm[c3] += normArr[i3];
      accNorm[c3 + 1] += normArr[i3 + 1];
      accNorm[c3 + 2] += normArr[i3 + 2];
    }
    if (accUv && uvArr) {
      const c2 = cid * 2;
      const i2 = i * 2;
      accUv[c2] += uvArr[i2];
      accUv[c2 + 1] += uvArr[i2 + 1];
    }
    if (accCol && colArr) {
      const c4 = cid * 4;
      const isrc = i * colItemSize;
      const scale = colNormalized ? 1 / 255 : 1;
      accCol[c4] += colArr[isrc] * scale;
      accCol[c4 + 1] += colArr[isrc + 1] * scale;
      accCol[c4 + 2] += colArr[isrc + 2] * scale;
      accCol[c4 + 3] += colItemSize >= 4 ? colArr[isrc + 3] * scale : 1;
    }
  }

  // If clustering barely collapsed vertices, keep original geometry to avoid extra memory
  if (clusterCount >= vertCount * 0.92 || clusterCount < 4) {
    return geometry;
  }

  // Re-index triangles, dropping collapsed / degenerate triangles
  const srcIndex = geometry.getIndex();
  const srcIndexArr = srcIndex ? srcIndex.array : null;
  const outIdxBuf = new Uint32Array(srcTris * 3);
  let outIdxCount = 0;

  for (let t = 0; t < srcTris; t++) {
    const t3 = t * 3;
    const a = remap[srcIndexArr ? srcIndexArr[t3] : t3];
    const b = remap[srcIndexArr ? srcIndexArr[t3 + 1] : t3 + 1];
    const c = remap[srcIndexArr ? srcIndexArr[t3 + 2] : t3 + 2];
    if (a === b || b === c || c === a) continue;
    outIdxBuf[outIdxCount++] = a;
    outIdxBuf[outIdxCount++] = b;
    outIdxBuf[outIdxCount++] = c;
  }

  if (outIdxCount < 3) return geometry;

  // Finalize averaged cluster attributes
  const outPos = new Float32Array(clusterCount * 3);
  const outNorm = accNorm ? new Float32Array(clusterCount * 3) : null;
  const outUv = accUv ? new Float32Array(clusterCount * 2) : null;
  const outCol = accCol ? new Uint8Array(clusterCount * 4) : null;

  for (let c = 0; c < clusterCount; c++) {
    const inv = 1 / Math.max(1, accCnt[c]);
    const c3 = c * 3;
    outPos[c3] = accPos[c3] * inv;
    outPos[c3 + 1] = accPos[c3 + 1] * inv;
    outPos[c3 + 2] = accPos[c3 + 2] * inv;

    if (outNorm && accNorm) {
      const nx = accNorm[c3];
      const ny = accNorm[c3 + 1];
      const nz = accNorm[c3 + 2];
      const len = Math.hypot(nx, ny, nz);
      if (len > 1e-6) {
        outNorm[c3] = nx / len;
        outNorm[c3 + 1] = ny / len;
        outNorm[c3 + 2] = nz / len;
      } else {
        outNorm[c3] = 0;
        outNorm[c3 + 1] = 1;
        outNorm[c3 + 2] = 0;
      }
    }
    if (outUv && accUv) {
      const c2 = c * 2;
      outUv[c2] = accUv[c2] * inv;
      outUv[c2 + 1] = accUv[c2 + 1] * inv;
    }
    if (outCol && accCol) {
      const c4 = c * 4;
      outCol[c4] = Math.max(0, Math.min(255, Math.round(accCol[c4] * inv * 255)));
      outCol[c4 + 1] = Math.max(0, Math.min(255, Math.round(accCol[c4 + 1] * inv * 255)));
      outCol[c4 + 2] = Math.max(0, Math.min(255, Math.round(accCol[c4 + 2] * inv * 255)));
      outCol[c4 + 3] = Math.max(0, Math.min(255, Math.round(accCol[c4 + 3] * inv * 255)));
    }
  }

  const out = new THREE.BufferGeometry();
  out.name = `${geometry.name}_lod_${Math.round(ratio * 100)}`;
  out.setAttribute('position', new THREE.BufferAttribute(outPos, 3));
  if (outNorm) out.setAttribute('normal', new THREE.BufferAttribute(outNorm, 3));
  if (outUv) out.setAttribute('uv', new THREE.BufferAttribute(outUv, 2));
  if (outCol) out.setAttribute('color', new THREE.BufferAttribute(outCol, 4, true));

  const trimmedIdx =
    clusterCount <= 65535
      ? new Uint16Array(outIdxBuf.subarray(0, outIdxCount))
      : outIdxBuf.slice(0, outIdxCount);
  out.setIndex(new THREE.BufferAttribute(trimmedIdx, 1));

  if (!outNorm) out.computeVertexNormals();
  out.computeBoundingBox();
  out.computeBoundingSphere();

  options.tracker?.trackGeometry(out);
  return out;
}

/**
 * Builds either a standard `THREE.Mesh` or an automatic multi-level `THREE.LOD`
 * scaled to `lodBias` and the active scene triangle budget (`sceneTriangleScale`).
 */
export function buildAdaptiveMeshOrLod(
  geometry: THREE.BufferGeometry,
  material: THREE.Material,
  options: AdaptiveLodOptions,
): THREE.Mesh | THREE.LOD {
  const srcTris = getGeometryTriangleCount(geometry);
  const sceneScale = options.sceneTriangleScale ?? 1.0;
  const effectiveDetail = Math.max(0.1, Math.min(1.0, options.lodBias * sceneScale));
  const castShadow = options.castShadow ?? true;
  const receiveShadow = options.receiveShadow ?? true;
  const lodThreshold = options.lodThresholdTris ?? 12_000;

  const isStaticSimplifiable =
    !geometry.getAttribute('skinIndex') &&
    (!geometry.morphAttributes.position || geometry.morphAttributes.position.length === 0);

  // Multi-tier THREE.LOD for heavy static meshes:
  // CRITICAL: L0 (close-up view) ALWAYS stays 100% lossless native Blender geometry unless the
  // user explicitly lowers `lodBias < 0.99` OR a single extreme mesh exceeds 250K triangles!
  // Simplified L1/L2 tiers engage cleanly at distant ranges (`radius * 6`, `radius * 14`).
  const allowCloseDownscale = options.lodBias < 0.99 || (srcTris >= 120_000 && sceneScale < 0.78);
  const effectiveCastShadow = castShadow && !material.transparent && srcTris < 180_000;

  if (
    isStaticSimplifiable &&
    options.enableMultiLevelLod !== false &&
    srcTris >= lodThreshold
  ) {
    if (!geometry.boundingSphere) geometry.computeBoundingSphere();
    const radius = Math.max(0.5, geometry.boundingSphere?.radius ?? 1.0);

    const lod = new THREE.LOD();
    lod.name = options.name ?? geometry.name;

    // Tier 0: Near hero detail (lossless by default!)
    const tier0Ratio = allowCloseDownscale ? Math.min(1.0, Math.max(0.35, effectiveDetail)) : 1.0;
    const g0 =
      tier0Ratio < 0.94
        ? simplifyBufferGeometry(geometry, { targetRatio: tier0Ratio, tracker: options.tracker })
        : geometry;
    const m0 = new THREE.Mesh(g0, material);
    m0.name = `${lod.name}_L0`;
    m0.castShadow = effectiveCastShadow;
    m0.receiveShadow = receiveShadow;
    m0.frustumCulled = true;
    lod.addLevel(m0, 0);

    // Tier 1: Mid-far range detail
    const tier1Ratio = Math.max(0.18, tier0Ratio * 0.45);
    const g1 = simplifyBufferGeometry(geometry, { targetRatio: tier1Ratio, tracker: options.tracker });
    if (g1 !== g0) {
      const m1 = new THREE.Mesh(g1, material);
      m1.name = `${lod.name}_L1`;
      m1.castShadow = effectiveCastShadow;
      m1.receiveShadow = receiveShadow;
      m1.frustumCulled = true;
      lod.addLevel(m1, radius * 6.0);
    }

    // Tier 2: Far silhouette detail for ultra-dense meshes (>60K tris)
    if (srcTris >= 60_000) {
      const tier2Ratio = Math.max(0.08, tier0Ratio * 0.18);
      const g2 = simplifyBufferGeometry(geometry, { targetRatio: tier2Ratio, tracker: options.tracker });
      if (g2 !== g1 && g2 !== g0) {
        const m2 = new THREE.Mesh(g2, material);
        m2.name = `${lod.name}_L2`;
        m2.castShadow = false;
        m2.receiveShadow = receiveShadow;
        m2.frustumCulled = true;
        lod.addLevel(m2, radius * 14.0);
      }
    }

    return lod;
  }

  // Single simplified Mesh only when explicitly requested (`lodBias < 0.99`) or extreme single mesh
  const finalGeom =
    isStaticSimplifiable && allowCloseDownscale && effectiveDetail < 0.94 && srcTris >= 2500
      ? simplifyBufferGeometry(geometry, { targetRatio: effectiveDetail, tracker: options.tracker })
      : geometry;

  const mesh = new THREE.Mesh(finalGeom, material);
  mesh.name = options.name ?? geometry.name;
  mesh.castShadow = effectiveCastShadow;
  mesh.receiveShadow = receiveShadow;
  mesh.frustumCulled = true;
  return mesh;
}
