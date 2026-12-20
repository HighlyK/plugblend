import { readBlockStruct, readCStringFromSource, readPointerArray, resolveBlock, type StructReader } from './sdna.js';
import type {
  BlendCurvePath,
  BlendFile,
  BlendObjectData,
  RawMeshData,
} from '../core/types.js';

interface SplineSample {
  x: number;
  y: number;
  z: number;
  radius: number;
}

interface EvaluatedSpline {
  points: SplineSample[];
  closed: boolean;
  matIndex: number;
}

// Minimal crisp vector stroke font for pure-TS 3D Text (`OB_FONT`) tessellation (0..1 glyph box)
const VECTOR_FONT: Record<string, Array<Array<[number, number]>>> = {
  A: [[[0, 0], [0.4, 1], [0.8, 0]], [[0.18, 0.38], [0.62, 0.38]]],
  B: [[[0, 0], [0, 1], [0.55, 1], [0.72, 0.85], [0.72, 0.62], [0.55, 0.5], [0, 0.5]], [[0.55, 0.5], [0.75, 0.38], [0.75, 0.14], [0.55, 0], [0, 0]]],
  C: [[[0.75, 0.82], [0.55, 1], [0.22, 1], [0, 0.78], [0, 0.22], [0.22, 0], [0.55, 0], [0.75, 0.18]]],
  D: [[[0, 0], [0, 1], [0.48, 1], [0.75, 0.76], [0.75, 0.24], [0.48, 0], [0, 0]]],
  E: [[[0.72, 1], [0, 1], [0, 0], [0.72, 0]], [[0, 0.5], [0.58, 0.5]]],
  F: [[[0.72, 1], [0, 1], [0, 0]], [[0, 0.52], [0.56, 0.52]]],
  G: [[[0.75, 0.82], [0.55, 1], [0.22, 1], [0, 0.78], [0, 0.22], [0.22, 0], [0.58, 0], [0.75, 0.18], [0.75, 0.48], [0.42, 0.48]]],
  H: [[[0, 0], [0, 1]], [[0.75, 0], [0.75, 1]], [[0, 0.5], [0.75, 0.5]]],
  I: [[[0.15, 1], [0.6, 1]], [[0.38, 1], [0.38, 0]], [[0.15, 0], [0.6, 0]]],
  J: [[[0.2, 1], [0.72, 1]], [[0.58, 1], [0.58, 0.22], [0.38, 0], [0.15, 0], [0, 0.18]]],
  K: [[[0, 0], [0, 1]], [[0.75, 1], [0, 0.48], [0.75, 0]]],
  L: [[[0, 1], [0, 0], [0.72, 0]]],
  M: [[[0, 0], [0, 1], [0.4, 0.42], [0.8, 1], [0.8, 0]]],
  N: [[[0, 0], [0, 1], [0.75, 0], [0.75, 1]]],
  O: [[[0.22, 1], [0.56, 1], [0.78, 0.78], [0.78, 0.22], [0.56, 0], [0.22, 0], [0, 0.22], [0, 0.78], [0.22, 1]]],
  P: [[[0, 0], [0, 1], [0.56, 1], [0.75, 0.82], [0.75, 0.6], [0.56, 0.45], [0, 0.45]]],
  Q: [[[0.22, 1], [0.56, 1], [0.78, 0.78], [0.78, 0.22], [0.56, 0], [0.22, 0], [0, 0.22], [0, 0.78], [0.22, 1]], [[0.5, 0.24], [0.82, -0.05]]],
  R: [[[0, 0], [0, 1], [0.56, 1], [0.75, 0.82], [0.75, 0.6], [0.56, 0.48], [0, 0.48]], [[0.45, 0.48], [0.76, 0]]],
  S: [[[0.72, 0.85], [0.54, 1], [0.2, 1], [0.04, 0.84], [0.04, 0.64], [0.22, 0.52], [0.56, 0.46], [0.75, 0.32], [0.75, 0.14], [0.55, 0], [0.18, 0], [0, 0.15]]],
  T: [[[0, 1], [0.78, 1]], [[0.39, 1], [0.39, 0]]],
  U: [[[0, 1], [0, 0.22], [0.22, 0], [0.56, 0], [0.78, 0.22], [0.78, 1]]],
  V: [[[0, 1], [0.39, 0], [0.78, 1]]],
  W: [[[0, 1], [0.18, 0], [0.42, 0.56], [0.66, 0], [0.84, 1]]],
  X: [[[0, 1], [0.76, 0]], [[0.76, 1], [0, 0]]],
  Y: [[[0, 1], [0.38, 0.5], [0.76, 1]], [[0.38, 0.5], [0.38, 0]]],
  Z: [[[0, 1], [0.75, 1], [0, 0], [0.75, 0]]],
  '0': [[[0.2, 1], [0.55, 1], [0.75, 0.78], [0.75, 0.22], [0.55, 0], [0.2, 0], [0, 0.22], [0, 0.78], [0.2, 1]], [[0.14, 0.18], [0.62, 0.82]]],
  '1': [[[0.18, 0.82], [0.42, 1], [0.42, 0]], [[0.15, 0], [0.68, 0]]],
  '2': [[[0.04, 0.8], [0.22, 1], [0.56, 1], [0.74, 0.82], [0.74, 0.6], [0, 0], [0.75, 0]]],
  '3': [[[0.06, 0.84], [0.24, 1], [0.56, 1], [0.74, 0.82], [0.74, 0.62], [0.52, 0.5], [0.28, 0.5]], [[0.52, 0.5], [0.75, 0.36], [0.75, 0.16], [0.55, 0], [0.22, 0], [0.04, 0.16]]],
  '4': [[[0.58, 0], [0.58, 1], [0, 0.32], [0.76, 0.32]]],
  '5': [[[0.72, 1], [0.08, 1], [0.05, 0.56], [0.54, 0.56], [0.74, 0.4], [0.74, 0.16], [0.54, 0], [0.18, 0], [0, 0.14]]],
  '6': [[[0.68, 0.86], [0.5, 1], [0.22, 1], [0, 0.76], [0, 0.22], [0.22, 0], [0.56, 0], [0.75, 0.2], [0.75, 0.42], [0.55, 0.56], [0, 0.56]]],
  '7': [[[0, 1], [0.76, 1], [0.24, 0]]],
  '8': [[[0.22, 0.52], [0.06, 0.66], [0.06, 0.84], [0.24, 1], [0.54, 1], [0.72, 0.84], [0.72, 0.66], [0.54, 0.52], [0.22, 0.52], [0, 0.36], [0, 0.16], [0.22, 0], [0.56, 0], [0.76, 0.16], [0.76, 0.36], [0.54, 0.52]]],
  '9': [[[0.75, 0.5], [0.22, 0.5], [0.02, 0.66], [0.02, 0.84], [0.22, 1], [0.56, 1], [0.75, 0.8], [0.75, 0.2], [0.54, 0], [0.18, 0]]],
  '-': [[[0.1, 0.5], [0.65, 0.5]]],
  '.': [[[0.3, 0], [0.42, 0], [0.42, 0.12], [0.3, 0.12], [0.3, 0]]],
  '!': [[[0.38, 1], [0.38, 0.28]], [[0.38, 0.1], [0.38, 0]]],
  '?': [[[0.1, 0.82], [0.26, 1], [0.56, 1], [0.72, 0.82], [0.72, 0.64], [0.4, 0.46], [0.4, 0.28]], [[0.4, 0.1], [0.4, 0]]],
  '+': [[[0.38, 0.22], [0.38, 0.78]], [[0.1, 0.5], [0.66, 0.5]]],
  '/': [[[0.08, 0], [0.68, 1]]],
  '_': [[[0, 0], [0.75, 0]]],
};

function evaluateBezierNurb(file: BlendFile, nurb: StructReader, defaultResolu: number): EvaluatedSpline | null {
  const pntsu = nurb.int('pntsu', 0);
  const beztAddr = nurb.ptr('bezt');
  if (pntsu < 2 || beztAddr === 0n) return null;

  const beztBlock = resolveBlock(file, beztAddr, nurb.ownerAddress);
  const beztStruct = file.dna.structsByName.get('BezTriple');
  if (!beztBlock || !beztStruct) return null;

  const vecOff = beztStruct.fieldMap.get('vec')?.offset ?? 0;
  const radOff = beztStruct.fieldMap.get('radius')?.offset ?? -1;
  const stride = beztStruct.size;
  const count = Math.min(pntsu, Math.floor(beztBlock.size / stride));
  if (count < 2) return null;

  const le = file.header.endianness === 'little';
  const flagu = nurb.int('flagu', 0);
  const closed = (flagu & 1) !== 0; // CU_NURB_CYCLIC = 1
  const resolu = Math.max(1, Math.min(64, nurb.int('resolu', defaultResolu) || defaultResolu));

  interface BPt {
    hl: [number, number, number];
    p: [number, number, number];
    hr: [number, number, number];
    radius: number;
  }
  const ctrl: BPt[] = [];
  const { view: bzView, offset: bzBase } = file.source.sliceView(beztBlock.dataOffset, count * stride);
  for (let i = 0; i < count; i++) {
    const base = bzBase + i * stride;
    const vo = base + vecOff;
    const r = radOff >= 0 ? bzView.getFloat32(base + radOff, le) : 1;
    ctrl.push({
      hl: [bzView.getFloat32(vo, le), bzView.getFloat32(vo + 4, le), bzView.getFloat32(vo + 8, le)],
      p: [bzView.getFloat32(vo + 12, le), bzView.getFloat32(vo + 16, le), bzView.getFloat32(vo + 20, le)],
      hr: [bzView.getFloat32(vo + 24, le), bzView.getFloat32(vo + 28, le), bzView.getFloat32(vo + 32, le)],
      radius: Number.isFinite(r) && r > 0 ? r : 1,
    });
  }

  const segCount = closed ? count : count - 1;
  const points: SplineSample[] = [];

  for (let seg = 0; seg < segCount; seg++) {
    const a = ctrl[seg];
    const b = ctrl[(seg + 1) % count];
    const steps = seg === segCount - 1 && !closed ? resolu : resolu - 1;
    for (let s = 0; s <= steps; s++) {
      const t = s / resolu;
      const u = 1 - t;
      const b0 = u * u * u;
      const b1 = 3 * u * u * t;
      const b2 = 3 * u * t * t;
      const b3 = t * t * t;
      points.push({
        x: b0 * a.p[0] + b1 * a.hr[0] + b2 * b.hl[0] + b3 * b.p[0],
        y: b0 * a.p[1] + b1 * a.hr[1] + b2 * b.hl[1] + b3 * b.p[1],
        z: b0 * a.p[2] + b1 * a.hr[2] + b2 * b.hl[2] + b3 * b.p[2],
        radius: a.radius * (1 - t) + b.radius * t,
      });
    }
  }

  return { points, closed, matIndex: nurb.int('mat_nr', 0) };
}

function bSplineBasis(i: number, k: number, t: number, knots: number[]): number {
  if (k === 1) {
    return t >= knots[i] && t < knots[i + 1] ? 1 : 0;
  }
  const d1 = knots[i + k - 1] - knots[i];
  const d2 = knots[i + k] - knots[i + 1];
  let res = 0;
  if (d1 > 1e-9) res += ((t - knots[i]) / d1) * bSplineBasis(i, k - 1, t, knots);
  if (d2 > 1e-9) res += ((knots[i + k] - t) / d2) * bSplineBasis(i + 1, k - 1, t, knots);
  return res;
}

function evaluatePolyOrNurbs(file: BlendFile, nurb: StructReader, defaultResolu: number): EvaluatedSpline | null {
  const pntsu = nurb.int('pntsu', 0);
  const bpAddr = nurb.ptr('bp');
  if (pntsu < 2 || bpAddr === 0n) return null;

  const bpBlock = resolveBlock(file, bpAddr, nurb.ownerAddress);
  const bpStruct = file.dna.structsByName.get('BPoint');
  if (!bpBlock || !bpStruct) return null;

  const vecOff = bpStruct.fieldMap.get('vec')?.offset ?? 0;
  const radOff = bpStruct.fieldMap.get('radius')?.offset ?? -1;
  const stride = bpStruct.size;
  const count = Math.min(pntsu, Math.floor(bpBlock.size / stride));
  if (count < 2) return null;

  const le = file.header.endianness === 'little';
  const nurbType = nurb.int('type', 0) & 7;
  const flagu = nurb.int('flagu', 0);
  const closed = (flagu & 1) !== 0;

  const pts: Array<{ x: number; y: number; z: number; w: number; r: number }> = [];
  const { view: bpView, offset: bpBase } = file.source.sliceView(bpBlock.dataOffset, count * stride);
  for (let i = 0; i < count; i++) {
    const base = bpBase + i * stride;
    const vo = base + vecOff;
    const r = radOff >= 0 ? bpView.getFloat32(base + radOff, le) : 1;
    const w = bpView.getFloat32(vo + 12, le);
    pts.push({
      x: bpView.getFloat32(vo, le),
      y: bpView.getFloat32(vo + 4, le),
      z: bpView.getFloat32(vo + 8, le),
      w: Number.isFinite(w) && Math.abs(w) > 1e-6 ? w : 1,
      r: Number.isFinite(r) && r > 0 ? r : 1,
    });
  }

  // Poly spline (type === 0)
  if (nurbType === 0 || count <= 2) {
    return {
      points: pts.map((p) => ({ x: p.x, y: p.y, z: p.z, radius: p.r })),
      closed,
      matIndex: nurb.int('mat_nr', 0),
    };
  }

  // NURBS spline (type === 4) using Cox-de Boor rational B-spline evaluation
  const order = Math.max(2, Math.min(count, nurb.int('orderu', 4)));
  const resolu = Math.max(2, Math.min(32, nurb.int('resolu', defaultResolu) || defaultResolu));

  // Build clamped uniform knot vector
  const m = count + order;
  const knots: number[] = new Array(m);
  for (let i = 0; i < m; i++) {
    if (i < order) knots[i] = 0;
    else if (i >= count) knots[i] = count - order + 1;
    else knots[i] = i - order + 1;
  }

  const tMin = knots[order - 1];
  const tMax = knots[count];
  const samples = Math.max(2, (count - 1) * resolu);
  const out: SplineSample[] = [];

  for (let s = 0; s <= samples; s++) {
    const t = s === samples ? tMax - 1e-6 : tMin + ((tMax - tMin) * s) / samples;
    let sx = 0, sy = 0, sz = 0, sr = 0, sw = 0;
    for (let i = 0; i < count; i++) {
      const basis = bSplineBasis(i, order, t, knots) * pts[i].w;
      sx += pts[i].x * basis;
      sy += pts[i].y * basis;
      sz += pts[i].z * basis;
      sr += pts[i].r * basis;
      sw += basis;
    }
    if (sw > 1e-9) {
      out.push({ x: sx / sw, y: sy / sw, z: sz / sw, radius: sr / sw });
    }
  }

  return { points: out, closed, matIndex: nurb.int('mat_nr', 0) };
}

/**
 * Tessellates evaluated splines into a Blender-space `RawMeshData` (tube sweep via Parallel Transport
 * frames when `bevelDepth > 0`, vertical ribbon when `extrude > 0`, or flat filled 2D polygon).
 */
function tessellateSplinesToRawMesh(
  name: string,
  address: bigint,
  splines: EvaluatedSpline[],
  bevelDepth: number,
  bevelResolution: number,
  extrude: number,
  materialSlots: (bigint | null)[],
): RawMeshData | null {
  const verts: number[] = [];
  const loopVerts: number[] = [];
  const polyStarts: number[] = [];
  const polyCounts: number[] = [];
  const polyMats: number[] = [];
  const polySmooth: number[] = [];
  const loopUVs: number[] = [];

  const addQuad = (
    v0: number,
    v1: number,
    v2: number,
    v3: number,
    uv0: [number, number],
    uv1: [number, number],
    uv2: [number, number],
    uv3: [number, number],
    mat: number,
    smooth: number,
  ) => {
    polyStarts.push(loopVerts.length);
    polyCounts.push(4);
    polyMats.push(mat);
    polySmooth.push(smooth);
    loopVerts.push(v0, v1, v2, v3);
    loopUVs.push(uv0[0], uv0[1], uv1[0], uv1[1], uv2[0], uv2[1], uv3[0], uv3[1]);
  };

  for (const sp of splines) {
    const pts = sp.points;
    if (pts.length < 2) continue;

    if (bevelDepth > 1e-6) {
      // Tube sweep along spline using Parallel Transport (Bishop) frames
      const ringSegs = Math.max(4, Math.min(32, (bevelResolution + 1) * 4));
      const n = pts.length;
      const baseVert = verts.length / 3;

      // Initial tangent & perpendicular normal
      const getTan = (i: number): [number, number, number] => {
        const prev = i > 0 ? pts[i - 1] : sp.closed ? pts[n - 1] : pts[0];
        const next = i < n - 1 ? pts[i + 1] : sp.closed ? pts[0] : pts[n - 1];
        const dx = next.x - prev.x, dy = next.y - prev.y, dz = next.z - prev.z;
        const l = Math.hypot(dx, dy, dz) || 1;
        return [dx / l, dy / l, dz / l];
      };

      let tan = getTan(0);
      const ref: [number, number, number] = Math.abs(tan[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
      let nx = tan[1] * ref[2] - tan[2] * ref[1];
      let ny = tan[2] * ref[0] - tan[0] * ref[2];
      let nz = tan[0] * ref[1] - tan[1] * ref[0];
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;

      for (let i = 0; i < n; i++) {
        const curTan = getTan(i);
        // Parallel transport previous normal onto plane perpendicular to curTan
        const dotTN = nx * curTan[0] + ny * curTan[1] + nz * curTan[2];
        nx -= dotTN * curTan[0];
        ny -= dotTN * curTan[1];
        nz -= dotTN * curTan[2];
        const lenN = Math.hypot(nx, ny, nz);
        if (lenN > 1e-6) {
          nx /= lenN; ny /= lenN; nz /= lenN;
        }
        const bx = curTan[1] * nz - curTan[2] * ny;
        const by = curTan[2] * nx - curTan[0] * nz;
        const bz = curTan[0] * ny - curTan[1] * nx;

        const r = bevelDepth * pts[i].radius;
        for (let j = 0; j < ringSegs; j++) {
          const ang = (j / ringSegs) * Math.PI * 2;
          const ca = Math.cos(ang) * r;
          const sa = Math.sin(ang) * r;
          verts.push(
            pts[i].x + nx * ca + bx * sa,
            pts[i].y + ny * ca + by * sa,
            pts[i].z + nz * ca + bz * sa,
          );
        }
        tan = curTan;
      }
      void tan;

      const ringCount = sp.closed ? n : n - 1;
      for (let i = 0; i < ringCount; i++) {
        const nextI = (i + 1) % n;
        const u0 = i / Math.max(1, ringCount);
        const u1 = (i + 1) / Math.max(1, ringCount);
        for (let j = 0; j < ringSegs; j++) {
          const nextJ = (j + 1) % ringSegs;
          const v0 = j / ringSegs;
          const v1 = (j + 1) / ringSegs;
          const a = baseVert + i * ringSegs + j;
          const b = baseVert + i * ringSegs + nextJ;
          const c = baseVert + nextI * ringSegs + nextJ;
          const d = baseVert + nextI * ringSegs + j;
          addQuad(a, b, c, d, [u0, v0], [u0, v1], [u1, v1], [u1, v0], sp.matIndex, 1);
        }
      }
    } else if (extrude > 1e-6) {
      // Extruded ribbon along local ±Z
      const n = pts.length;
      const baseVert = verts.length / 3;
      for (let i = 0; i < n; i++) {
        verts.push(pts[i].x, pts[i].y, pts[i].z - extrude);
        verts.push(pts[i].x, pts[i].y, pts[i].z + extrude);
      }
      const segCount = sp.closed ? n : n - 1;
      for (let i = 0; i < segCount; i++) {
        const ni = (i + 1) % n;
        const u0 = i / Math.max(1, segCount);
        const u1 = (i + 1) / Math.max(1, segCount);
        addQuad(
          baseVert + i * 2,
          baseVert + ni * 2,
          baseVert + ni * 2 + 1,
          baseVert + i * 2 + 1,
          [u0, 0],
          [u1, 0],
          [u1, 1],
          [u0, 1],
          sp.matIndex,
          0,
        );
      }
    } else if (sp.closed && pts.length >= 3) {
      // Filled closed 2D loop
      const baseVert = verts.length / 3;
      for (const p of pts) verts.push(p.x, p.y, p.z);
      polyStarts.push(loopVerts.length);
      polyCounts.push(pts.length);
      polyMats.push(sp.matIndex);
      polySmooth.push(0);
      for (let i = 0; i < pts.length; i++) {
        loopVerts.push(baseVert + i);
        loopUVs.push(pts[i].x, pts[i].y);
      }
    }
  }

  if (polyCounts.length === 0) return null;

  return {
    name,
    address,
    layout: 'legacy-mvert',
    totVert: verts.length / 3,
    totLoop: loopVerts.length,
    totPoly: polyCounts.length,
    positionsBlender: new Float32Array(verts),
    legacyNormalsBlender: null,
    loopVerts: new Int32Array(loopVerts),
    polyLoopStarts: new Int32Array(polyStarts),
    polyLoopCounts: new Int32Array(polyCounts),
    polyMatIndex: new Int16Array(polyMats),
    polySmooth: new Uint8Array(polySmooth),
    loopUVsBlender: new Float32Array(loopUVs),
    loopColors: null,
    deformWeights: null,
    shapeKeys: [],
    materialSlots,
    keyAddress: 0n,
  };
}

/**
 * Tessellates a Blender 3D Text object (`OB_FONT` -> `Curve.str`) into genuine 3D extruded glyph boxes
 * along vector glyph strokes with zero external font dependency.
 */
function tessellate3DTextToRawMesh(
  name: string,
  address: bigint,
  text: string,
  fontSize: number,
  extrudeDepth: number,
  alignX: number,
  materialSlots: (bigint | null)[],
): RawMeshData | null {
  if (!text) return null;
  const scale = Math.max(0.05, fontSize || 1.0);
  const strokeHalfW = 0.065 * scale;
  const halfDepth = Math.max(0.02 * scale, extrudeDepth || 0.06 * scale);
  const charAdvance = 0.96 * scale;
  const lineHeight = 1.35 * scale;

  const verts: number[] = [];
  const loopVerts: number[] = [];
  const polyStarts: number[] = [];
  const polyCounts: number[] = [];
  const polyMats: number[] = [];
  const polySmooth: number[] = [];
  const loopUVs: number[] = [];

  const emitQuad = (a: number, b: number, c: number, d: number) => {
    polyStarts.push(loopVerts.length);
    polyCounts.push(4);
    polyMats.push(0);
    polySmooth.push(0);
    loopVerts.push(a, b, c, d);
    loopUVs.push(0, 0, 1, 0, 1, 1, 0, 1);
  };

  const emitStrokeBox = (x0: number, y0: number, x1: number, y1: number) => {
    const dx = x1 - x0;
    const dy = y1 - y0;
    const len = Math.hypot(dx, dy);
    const ux = len > 1e-6 ? dx / len : 1;
    const uy = len > 1e-6 ? dy / len : 0;
    const px = -uy * strokeHalfW;
    const py = ux * strokeHalfW;
    const ex = ux * strokeHalfW * 0.5;
    const ey = uy * strokeHalfW * 0.5;

    const base = verts.length / 3;
    const corners: Array<[number, number]> = [
      [x0 - ex - px, y0 - ey - py],
      [x1 + ex - px, y1 + ey - py],
      [x1 + ex + px, y1 + ey + py],
      [x0 - ex + px, y0 - ey + py],
    ];
    for (const [cx, cy] of corners) verts.push(cx, cy, -halfDepth);
    for (const [cx, cy] of corners) verts.push(cx, cy, halfDepth);

    // Front (+Z), Back (-Z), and 4 sides
    emitQuad(base + 4, base + 5, base + 6, base + 7);
    emitQuad(base + 3, base + 2, base + 1, base + 0);
    emitQuad(base + 0, base + 1, base + 5, base + 4);
    emitQuad(base + 1, base + 2, base + 6, base + 5);
    emitQuad(base + 2, base + 3, base + 7, base + 6);
    emitQuad(base + 3, base + 0, base + 4, base + 7);
  };

  const lines = text.split(/\r?\n/);
  for (let li = 0; li < lines.length; li++) {
    const line = lines[li];
    const lineW = line.length * charAdvance;
    const xStart = alignX === 1 ? -lineW * 0.5 : alignX === 2 ? -lineW : 0;
    const yBase = -li * lineHeight;

    for (let ci = 0; ci < line.length; ci++) {
      const ch = line[ci].toUpperCase();
      const strokes = VECTOR_FONT[ch];
      if (!strokes) continue;
      const ox = xStart + ci * charAdvance;
      for (const poly of strokes) {
        for (let k = 0; k < poly.length - 1; k++) {
          emitStrokeBox(
            ox + poly[k][0] * scale,
            yBase + poly[k][1] * scale,
            ox + poly[k + 1][0] * scale,
            yBase + poly[k + 1][1] * scale,
          );
        }
      }
    }
  }

  if (polyCounts.length === 0) return null;

  return {
    name,
    address,
    layout: 'legacy-mvert',
    totVert: verts.length / 3,
    totLoop: loopVerts.length,
    totPoly: polyCounts.length,
    positionsBlender: new Float32Array(verts),
    legacyNormalsBlender: null,
    loopVerts: new Int32Array(loopVerts),
    polyLoopStarts: new Int32Array(polyStarts),
    polyLoopCounts: new Int32Array(polyCounts),
    polyMatIndex: new Int16Array(polyMats),
    polySmooth: new Uint8Array(polySmooth),
    loopUVsBlender: new Float32Array(loopUVs),
    loopColors: null,
    deformWeights: null,
    shapeKeys: [],
    materialSlots,
    keyAddress: 0n,
  };
}

/**
 * Extracts all `CU` (`Curve` & 3D `Font` text) blocks:
 * - Tessellates beveled/extruded curves and 3D Text into `RawMeshData`
 * - Emits evaluated world-space 3D polyline paths (`BlendCurvePath`) for `FollowPath` constraints & scroll rails
 */
export function extractCurvesAndText(
  file: BlendFile,
  objects: Map<bigint, BlendObjectData>,
): {
  curveRawMeshes: Map<bigint, RawMeshData>;
  curvePaths: BlendCurvePath[];
} {
  const curveRawMeshes = new Map<bigint, RawMeshData>();
  const curvePaths: BlendCurvePath[] = [];
  const curveBlocks = file.blocksByCode.get('CU') ?? [];
  if (curveBlocks.length === 0) return { curveRawMeshes, curvePaths };

  const evaluatedByAddr = new Map<
    bigint,
    { name: string; splines: EvaluatedSpline[]; isText: boolean; textContent?: string }
  >();

  for (const block of curveBlocks) {
    const cu = readBlockStruct(file, block);
    if (!cu) continue;

    const name = cu.idName(true) || `Curve_${block.oldAddress.toString(16)}`;
    const totcol = cu.int('totcol', 0);
    const materialSlots = readPointerArray(file, cu.ptr('mat'), totcol, cu.ownerAddress).map((a) => (a !== 0n ? a : null));
    const resolu = Math.max(1, cu.int('resolu', 12));
    // Blender DNA uses ext1 for extrude and ext2 for bevel_depth (modern may also expose extrude/bevel_radius)
    const extrude = Math.max(0, cu.float('extrude', cu.float('ext1', 0)));
    const bevelDepth = Math.max(0, cu.float('bevel_depth', cu.float('bevel_radius', cu.float('ext2', 0))));
    const bevelRes = Math.max(0, cu.int('bevresol', 4));

    const strPtr = cu.ptr('str');
    if (strPtr !== 0n) {
      const strBlk = resolveBlock(file, strPtr, cu.ownerAddress);
      const textContent = strBlk ? readCStringFromSource(file.source, strBlk.dataOffset, strBlk.size) : '';
      const fsize = cu.float('fsize', 1.0);
      const spacemode = cu.int('spacemode', 0);
      const textMesh = tessellate3DTextToRawMesh(
        name,
        block.oldAddress,
        textContent,
        fsize,
        extrude,
        spacemode,
        materialSlots,
      );
      if (textMesh) curveRawMeshes.set(block.oldAddress, textMesh);
      evaluatedByAddr.set(block.oldAddress, { name, splines: [], isText: true, textContent });
      continue;
    }

    const splines: EvaluatedSpline[] = [];
    for (const nurb of cu.listBase('nurb', 'Nurb')) {
      const nType = nurb.int('type', 0) & 7;
      const ev =
        nType === 1
          ? evaluateBezierNurb(file, nurb, resolu)
          : evaluatePolyOrNurbs(file, nurb, resolu);
      if (ev && ev.points.length >= 2) splines.push(ev);
    }

    evaluatedByAddr.set(block.oldAddress, { name, splines, isText: false });

    const mesh = tessellateSplinesToRawMesh(
      name,
      block.oldAddress,
      splines,
      bevelDepth,
      bevelRes,
      extrude,
      materialSlots,
    );
    if (mesh) curveRawMeshes.set(block.oldAddress, mesh);
  }

  // Emit world-space glTF Y-up paths for all CURVE/FONT objects
  for (const obj of objects.values()) {
    if (obj.type !== 'CURVE' && obj.type !== 'FONT') continue;
    const ev = evaluatedByAddr.get(obj.dataAddress);
    if (!ev) continue;

    const primary = ev.splines[0];
    const pts = primary?.points ?? [];
    const worldGltf = new Float32Array(pts.length * 3);
    const m = obj.matrixWorldBlender;
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      const wx = m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12];
      const wy = m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13];
      const wz = m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14];
      worldGltf[i * 3] = wx;
      worldGltf[i * 3 + 1] = wz;
      worldGltf[i * 3 + 2] = -wy;
    }

    curvePaths.push({
      name: ev.name,
      address: obj.dataAddress,
      objectName: obj.name,
      objectAddress: obj.address,
      closed: primary?.closed ?? false,
      pointsGltf: worldGltf,
      pointCount: pts.length,
      isText: ev.isText,
      textContent: ev.textContent,
    });
  }

  return { curveRawMeshes, curvePaths };
}
