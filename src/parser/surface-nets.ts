/**
 * @module parser/surface-nets
 * Pure-TS, engine-agnostic 3D Naive Surface Nets isosurface extractor + Taubin
 * volume-preserving smoothing for real-time glossy liquid surface reconstruction.
 *
 * Advantages over Marching Cubes for real-time WebGL fluids:
 * - Zero lookup tables & 100% topologically watertight manifold output
 * - Indexed vertex buffer (shared vertices across quads -> ~3x fewer verts, fast GPU upload)
 * - Volume-preserving Taubin (`lambda/mu`) smoothing eliminates voxel staircasing cleanly
 * - Guaranteed outward CCW winding + smooth area-weighted vertex normals
 */

export interface SurfaceNetsResult {
  /** Tight slice of vertex positions (`3 * vertexCount`) in local/domain space. */
  positions: Float32Array;
  /** Tight slice of unit vertex normals (`3 * vertexCount`). */
  normals: Float32Array;
  /** Tight slice of triangle indices (`3 * triangleCount`). */
  indices: Uint32Array;
  vertexCount: number;
  triangleCount: number;
}

// 12 edges of a unit cube connecting the 8 corner indices `c = x + (y<<1) + (z<<2)`
const CUBE_EDGES: ReadonlyArray<[number, number]> = [
  [0, 1], [2, 3], [4, 5], [6, 7], // X edges
  [0, 2], [1, 3], [4, 6], [5, 7], // Y edges
  [0, 4], [1, 5], [2, 6], [3, 7], // Z edges
];

const CORNER_OFFSETS: ReadonlyArray<[number, number, number]> = [
  [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
  [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
];

/**
 * Reusable Surface Nets mesher with pre-allocated scratch buffers so real-time
 * 30–60 FPS liquid updates create minimal garbage collection pressure.
 */
export class SurfaceNetsMesher {
  private cellVertIndex: Int32Array;
  private positions: Float32Array;
  private normals: Float32Array;
  private indices: Uint32Array;
  private smoothAccum: Float32Array;
  private smoothCounts: Uint16Array;

  constructor(maxCells = 64 * 64 * 64) {
    this.cellVertIndex = new Int32Array(maxCells);
    this.positions = new Float32Array(32768 * 3);
    this.normals = new Float32Array(32768 * 3);
    this.indices = new Uint32Array(65536 * 3);
    this.smoothAccum = new Float32Array(32768 * 3);
    this.smoothCounts = new Uint16Array(32768);
  }

  private ensureVertCapacity(needed: number): void {
    if (needed * 3 <= this.positions.length) return;
    let cap = this.positions.length / 3;
    while (cap < needed) cap *= 2;
    const nextPos = new Float32Array(cap * 3);
    nextPos.set(this.positions);
    this.positions = nextPos;
    this.normals = new Float32Array(cap * 3);
    this.smoothAccum = new Float32Array(cap * 3);
    this.smoothCounts = new Uint16Array(cap);
  }

  private ensureIndexCapacity(needed: number): void {
    if (needed <= this.indices.length) return;
    let cap = this.indices.length;
    while (cap < needed) cap *= 2;
    const nextIdx = new Uint32Array(cap);
    nextIdx.set(this.indices);
    this.indices = nextIdx;
  }

  /**
   * Extracts a smooth, watertight, outward-facing liquid surface mesh from a 3D scalar density grid.
   *
   * @param field Flat scalar grid of length `nx * ny * nz` indexed by `x + nx * (y + ny * z)`.
   *   Inside liquid: `field > isoLevel`; outside air: `field < isoLevel`.
   *   The outer 1-voxel shell of `field` should be `0` to guarantee a closed manifold at domain boundaries.
   * @param nx Grid samples along X (>= 4)
   * @param ny Grid samples along Y (>= 4)
   * @param nz Grid samples along Z (>= 4)
   * @param originX World/local X of grid sample `(0, 0, 0)`
   * @param originY World/local Y of grid sample `(0, 0, 0)`
   * @param originZ World/local Z of grid sample `(0, 0, 0)`
   * @param dx Voxel spacing along X
   * @param dy Voxel spacing along Y
   * @param dz Voxel spacing along Z
   * @param isoLevel Isosurface threshold (typically `0.45`–`0.55`)
   * @param smoothIterations Number of volume-preserving Taubin smoothing passes (default: `2`)
   */
  extract(
    field: Float32Array,
    nx: number,
    ny: number,
    nz: number,
    originX: number,
    originY: number,
    originZ: number,
    dx: number,
    dy: number,
    dz: number,
    isoLevel = 0.5,
    smoothIterations = 2,
  ): SurfaceNetsResult {
    const cxCount = nx - 1;
    const cyCount = ny - 1;
    const czCount = nz - 1;
    const totalCells = cxCount * cyCount * czCount;
    if (this.cellVertIndex.length < totalCells) {
      this.cellVertIndex = new Int32Array(totalCells);
    }
    this.cellVertIndex.fill(-1, 0, totalCells);

    const strideY = nx;
    const strideZ = nx * ny;
    const cStrideY = cxCount;
    const cStrideZ = cxCount * cyCount;
    const cornerVals = new Float32Array(8);

    let vertCount = 0;

    // 1. Place one dual vertex per active cell that straddles `isoLevel`
    for (let z = 0; z < czCount; z++) {
      const zOff = z * strideZ;
      const czOff = z * cStrideZ;
      for (let y = 0; y < cyCount; y++) {
        const yzOff = zOff + y * strideY;
        const cyzOff = czOff + y * cStrideY;
        for (let x = 0; x < cxCount; x++) {
          const idx0 = yzOff + x;
          const v0 = field[idx0];
          const v1 = field[idx0 + 1];
          const v2 = field[idx0 + strideY];
          const v3 = field[idx0 + strideY + 1];
          const v4 = field[idx0 + strideZ];
          const v5 = field[idx0 + strideZ + 1];
          const v6 = field[idx0 + strideZ + strideY];
          const v7 = field[idx0 + strideZ + strideY + 1];

          let mask = 0;
          if (v0 >= isoLevel) mask |= 1;
          if (v1 >= isoLevel) mask |= 2;
          if (v2 >= isoLevel) mask |= 4;
          if (v3 >= isoLevel) mask |= 8;
          if (v4 >= isoLevel) mask |= 16;
          if (v5 >= isoLevel) mask |= 32;
          if (v6 >= isoLevel) mask |= 64;
          if (v7 >= isoLevel) mask |= 128;

          if (mask === 0 || mask === 255) continue;

          cornerVals[0] = v0;
          cornerVals[1] = v1;
          cornerVals[2] = v2;
          cornerVals[3] = v3;
          cornerVals[4] = v4;
          cornerVals[5] = v5;
          cornerVals[6] = v6;
          cornerVals[7] = v7;

          // Average all edge-crossing points along the 12 cube edges
          let sx = 0;
          let sy = 0;
          let sz = 0;
          let crossCount = 0;
          for (let e = 0; e < 12; e++) {
            const c0 = CUBE_EDGES[e][0];
            const c1 = CUBE_EDGES[e][1];
            const in0 = (mask & (1 << c0)) !== 0;
            const in1 = (mask & (1 << c1)) !== 0;
            if (in0 === in1) continue;
            const f0 = cornerVals[c0];
            const f1 = cornerVals[c1];
            const denom = f1 - f0;
            const t = Math.abs(denom) > 1e-7 ? Math.max(0, Math.min(1, (isoLevel - f0) / denom)) : 0.5;
            const o0 = CORNER_OFFSETS[c0];
            const o1 = CORNER_OFFSETS[c1];
            sx += o0[0] + t * (o1[0] - o0[0]);
            sy += o0[1] + t * (o1[1] - o0[1]);
            sz += o0[2] + t * (o1[2] - o0[2]);
            crossCount++;
          }

          const inv = crossCount > 0 ? 1 / crossCount : 0.5;
          const vx = originX + (x + sx * inv) * dx;
          const vy = originY + (y + sy * inv) * dy;
          const vz = originZ + (z + sz * inv) * dz;

          this.ensureVertCapacity(vertCount + 1);
          const pOff = vertCount * 3;
          this.positions[pOff] = vx;
          this.positions[pOff + 1] = vy;
          this.positions[pOff + 2] = vz;
          this.cellVertIndex[cyzOff + x] = vertCount;
          vertCount++;
        }
      }
    }

    if (vertCount === 0) {
      return {
        positions: new Float32Array(0),
        normals: new Float32Array(0),
        indices: new Uint32Array(0),
        vertexCount: 0,
        triangleCount: 0,
      };
    }

    // 2. Emit one quad (2 triangles) per interior grid edge straddling `isoLevel`
    let idxCount = 0;
    const emitQuad = (a: number, b: number, c: number, d: number, flip: boolean) => {
      if (a < 0 || b < 0 || c < 0 || d < 0) return;
      this.ensureIndexCapacity(idxCount + 6);
      if (!flip) {
        this.indices[idxCount++] = a;
        this.indices[idxCount++] = b;
        this.indices[idxCount++] = c;
        this.indices[idxCount++] = a;
        this.indices[idxCount++] = c;
        this.indices[idxCount++] = d;
      } else {
        this.indices[idxCount++] = a;
        this.indices[idxCount++] = c;
        this.indices[idxCount++] = b;
        this.indices[idxCount++] = a;
        this.indices[idxCount++] = d;
        this.indices[idxCount++] = c;
      }
    };

    for (let z = 0; z < czCount; z++) {
      const zOff = z * strideZ;
      const czOff = z * cStrideZ;
      for (let y = 0; y < cyCount; y++) {
        const yzOff = zOff + y * strideY;
        const cyzOff = czOff + y * cStrideY;
        for (let x = 0; x < cxCount; x++) {
          const gIdx = yzOff + x;
          const vHere = field[gIdx] >= isoLevel;

          // X-edge: (x, y, z) -> (x + 1, y, z) — needs y >= 1 && z >= 1 (x >= 0 is valid!)
          // Shared by 4 cells at x: (y-1,z-1), (y,z-1), (y,z), (y-1,z) -> CCW normal +X
          if (y >= 1 && z >= 1) {
            const vX = field[gIdx + 1] >= isoLevel;
            if (vHere !== vX) {
              const a = this.cellVertIndex[cyzOff - cStrideY - cStrideZ + x];
              const b = this.cellVertIndex[cyzOff - cStrideZ + x];
              const c = this.cellVertIndex[cyzOff + x];
              const d = this.cellVertIndex[cyzOff - cStrideY + x];
              emitQuad(a, b, c, d, !vHere);
            }
          }

          // Y-edge: (x, y, z) -> (x, y + 1, z) — needs x >= 1 && z >= 1 (y >= 0 is valid!)
          // Shared by 4 cells at y: (x-1,z-1), (x-1,z), (x,z), (x,z-1) -> CCW normal +Y
          if (x >= 1 && z >= 1) {
            const vY = field[gIdx + strideY] >= isoLevel;
            if (vHere !== vY) {
              const a = this.cellVertIndex[cyzOff - cStrideZ + (x - 1)];
              const b = this.cellVertIndex[cyzOff + (x - 1)];
              const c = this.cellVertIndex[cyzOff + x];
              const d = this.cellVertIndex[cyzOff - cStrideZ + x];
              emitQuad(a, b, c, d, !vHere);
            }
          }

          // Z-edge: (x, y, z) -> (x, y, z + 1) — needs x >= 1 && y >= 1 (z >= 0 is valid!)
          // Shared by 4 cells at z: (x-1,y-1), (x,y-1), (x,y), (x-1,y) -> CCW normal +Z
          if (x >= 1 && y >= 1) {
            const vZ = field[gIdx + strideZ] >= isoLevel;
            if (vHere !== vZ) {
              const a = this.cellVertIndex[cyzOff - cStrideY + (x - 1)];
              const b = this.cellVertIndex[cyzOff - cStrideY + x];
              const c = this.cellVertIndex[cyzOff + x];
              const d = this.cellVertIndex[cyzOff + (x - 1)];
              emitQuad(a, b, c, d, !vHere);
            }
          }
        }
      }
    }

    const triCount = idxCount / 3;
    if (triCount === 0) {
      return {
        positions: new Float32Array(0),
        normals: new Float32Array(0),
        indices: new Uint32Array(0),
        vertexCount: 0,
        triangleCount: 0,
      };
    }

    // 3. Volume-preserving Taubin smoothing (`lambda = +0.5`, `mu = -0.52`) for silky liquid sheen!
    const pos = this.positions;
    const idx = this.indices;
    const accum = this.smoothAccum;
    const counts = this.smoothCounts;

    const smoothStep = (factor: number) => {
      accum.fill(0, 0, vertCount * 3);
      counts.fill(0, 0, vertCount);
      for (let t = 0; t < idxCount; t += 3) {
        const i0 = idx[t];
        const i1 = idx[t + 1];
        const i2 = idx[t + 2];
        const o0 = i0 * 3, o1 = i1 * 3, o2 = i2 * 3;
        const x0 = pos[o0], y0 = pos[o0 + 1], z0 = pos[o0 + 2];
        const x1 = pos[o1], y1 = pos[o1 + 1], z1 = pos[o1 + 2];
        const x2 = pos[o2], y2 = pos[o2 + 1], z2 = pos[o2 + 2];

        accum[o0] += x1 + x2; accum[o0 + 1] += y1 + y2; accum[o0 + 2] += z1 + z2; counts[i0] += 2;
        accum[o1] += x0 + x2; accum[o1 + 1] += y0 + y2; accum[o1 + 2] += z0 + z2; counts[i1] += 2;
        accum[o2] += x0 + x1; accum[o2 + 1] += y0 + y1; accum[o2 + 2] += z0 + z1; counts[i2] += 2;
      }
      for (let v = 0; v < vertCount; v++) {
        const c = counts[v];
        if (c === 0) continue;
        const o = v * 3;
        const invC = 1 / c;
        pos[o] += factor * (accum[o] * invC - pos[o]);
        pos[o + 1] += factor * (accum[o + 1] * invC - pos[o + 1]);
        pos[o + 2] += factor * (accum[o + 2] * invC - pos[o + 2]);
      }
    };

    for (let it = 0; it < smoothIterations; it++) {
      smoothStep(0.5);
      smoothStep(-0.52);
    }

    // 4. Smooth area-weighted vertex normals
    const nrm = this.normals;
    nrm.fill(0, 0, vertCount * 3);
    for (let t = 0; t < idxCount; t += 3) {
      const i0 = idx[t] * 3;
      const i1 = idx[t + 1] * 3;
      const i2 = idx[t + 2] * 3;
      const ax = pos[i1] - pos[i0], ay = pos[i1 + 1] - pos[i0 + 1], az = pos[i1 + 2] - pos[i0 + 2];
      const bx = pos[i2] - pos[i0], by = pos[i2 + 1] - pos[i0 + 1], bz = pos[i2 + 2] - pos[i0 + 2];
      const nxv = ay * bz - az * by;
      const nyv = az * bx - ax * bz;
      const nzv = ax * by - ay * bx;
      nrm[i0] += nxv; nrm[i0 + 1] += nyv; nrm[i0 + 2] += nzv;
      nrm[i1] += nxv; nrm[i1 + 1] += nyv; nrm[i1 + 2] += nzv;
      nrm[i2] += nxv; nrm[i2 + 1] += nyv; nrm[i2 + 2] += nzv;
    }
    for (let v = 0; v < vertCount; v++) {
      const o = v * 3;
      const len = Math.hypot(nrm[o], nrm[o + 1], nrm[o + 2]);
      if (len > 1e-8) {
        const inv = 1 / len;
        nrm[o] *= inv;
        nrm[o + 1] *= inv;
        nrm[o + 2] *= inv;
      } else {
        nrm[o] = 0;
        nrm[o + 1] = 1;
        nrm[o + 2] = 0;
      }
    }

    return {
      positions: pos.slice(0, vertCount * 3),
      normals: nrm.slice(0, vertCount * 3),
      indices: idx.slice(0, idxCount),
      vertexCount: vertCount,
      triangleCount: triCount,
    };
  }
}
