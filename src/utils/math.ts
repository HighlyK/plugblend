/**
 * @module utils/math
 * Column-major 4x4 matrix, quaternion, and TRS decomposition utilities for
 * Blender Z-up -> WebGL/Three.js Y-up coordinate space transforms.
 */

export type Mat4 = number[]; // length 16, column-major
export type Vec3 = [number, number, number];
export type Quat = [number, number, number, number]; // [x, y, z, w]

export function mat4Identity(): Mat4 {
  return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
}

export function mat4Multiply(a: readonly number[], b: readonly number[]): Mat4 {
  const out = new Array<number>(16);
  for (let col = 0; col < 4; col++) {
    const b0 = b[col * 4];
    const b1 = b[col * 4 + 1];
    const b2 = b[col * 4 + 2];
    const b3 = b[col * 4 + 3];
    out[col * 4] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

export function mat4Invert(m: readonly number[]): Mat4 | null {
  const out = new Array<number>(16);
  const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
  const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
  const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];

  const b00 = a00 * a11 - a01 * a10;
  const b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11;
  const b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30;
  const b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31;
  const b11 = a22 * a33 - a23 * a32;

  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (Math.abs(det) < 1e-12) return null;
  det = 1.0 / det;

  out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
  out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
  out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
  out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
  out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
  out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
  out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
  out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
  out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
  out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
  out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
  out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
  out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
  out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
  out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
  out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
  return out;
}

/** Rotation matrix C = Rx(-90 deg) converting Blender Z-up (x, y, z) to Y-up (x, z, -y). */
export const MAT4_BLENDER_TO_YUP: Mat4 = [
  1, 0, 0, 0,
  0, 0, -1, 0,
  0, 1, 0, 0,
  0, 0, 0, 1,
];

/** Inverse C^-1 = Rx(+90 deg) converting Y-up to Blender Z-up. */
export const MAT4_YUP_TO_BLENDER: Mat4 = [
  1, 0, 0, 0,
  0, 0, 1, 0,
  0, -1, 0, 0,
  0, 0, 0, 1,
];

/** Quaternion for Rx(-90 deg), matching MAT4_BLENDER_TO_YUP. */
export const QUAT_BLENDER_TO_YUP: Quat = [-Math.SQRT1_2, 0, 0, Math.SQRT1_2];

/** Similarity transform C * M_blender * C^-1 for mesh/empty/armature nodes. */
export function blenderMatrixToYUp(m: readonly number[]): Mat4 {
  return mat4Multiply(mat4Multiply(MAT4_BLENDER_TO_YUP, m), MAT4_YUP_TO_BLENDER);
}

/** Direct transform C * M_blender for cameras & lights whose local forward (-Z) and up (+Y) match Three.js. */
export function blenderCameraOrLightMatrixToYUp(m: readonly number[]): Mat4 {
  return mat4Multiply(MAT4_BLENDER_TO_YUP, m);
}

// Backwards-compatible internal aliases
export const MAT4_BLENDER_TO_GLTF = MAT4_BLENDER_TO_YUP;
export const MAT4_GLTF_TO_BLENDER = MAT4_YUP_TO_BLENDER;
export const QUAT_BLENDER_TO_GLTF = QUAT_BLENDER_TO_YUP;
export const blenderMatrixToGltf = blenderMatrixToYUp;
export const blenderCameraOrLightMatrixToGltf = blenderCameraOrLightMatrixToYUp;

export function composeBlenderLocalMatrix(params: {
  loc: readonly number[];
  dloc: readonly number[];
  rot: readonly number[];
  drot: readonly number[];
  quat: readonly number[];
  dquat: readonly number[];
  rotAxis: readonly number[];
  rotAngle: number;
  rotMode: number;
  scale: readonly number[];
  dscale: readonly number[];
}): Mat4 {
  const tx = (params.loc[0] || 0) + (params.dloc[0] || 0);
  const ty = (params.loc[1] || 0) + (params.dloc[1] || 0);
  const tz = (params.loc[2] || 0) + (params.dloc[2] || 0);

  const sx = (params.scale[0] ?? 1) * (params.dscale[0] ?? 1);
  const sy = (params.scale[1] ?? 1) * (params.dscale[1] ?? 1);
  const sz = (params.scale[2] ?? 1) * (params.dscale[2] ?? 1);

  let q: Quat;
  if (params.rotMode === 0) {
    const qBase = normalizeQuat([
      params.quat[1] ?? 0,
      params.quat[2] ?? 0,
      params.quat[3] ?? 0,
      params.quat[0] ?? 1,
    ]);
    const qDelta = normalizeQuat([
      params.dquat[1] ?? 0,
      params.dquat[2] ?? 0,
      params.dquat[3] ?? 0,
      params.dquat[0] ?? 1,
    ]);
    q = quatMultiply(qDelta, qBase);
  } else if (params.rotMode === -1) {
    q = axisAngleToQuat(params.rotAxis, params.rotAngle || 0);
    const qDelta = eulerToQuat(params.drot[0] || 0, params.drot[1] || 0, params.drot[2] || 0, 1);
    q = quatMultiply(qDelta, q);
  } else {
    const qBase = eulerToQuat(
      params.rot[0] || 0,
      params.rot[1] || 0,
      params.rot[2] || 0,
      params.rotMode || 1,
    );
    const qDelta = eulerToQuat(
      params.drot[0] || 0,
      params.drot[1] || 0,
      params.drot[2] || 0,
      params.rotMode || 1,
    );
    q = quatMultiply(qDelta, qBase);
  }

  return composeTRS([tx, ty, tz], q, [sx, sy, sz]);
}

export function normalizeQuat(q: Quat): Quat {
  const len = Math.hypot(q[0], q[1], q[2], q[3]);
  if (len < 1e-12) return [0, 0, 0, 1];
  return [q[0] / len, q[1] / len, q[2] / len, q[3] / len];
}

export function quatMultiply(a: Quat, b: Quat): Quat {
  const ax = a[0], ay = a[1], az = a[2], aw = a[3];
  const bx = b[0], by = b[1], bz = b[2], bw = b[3];
  return [
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
    aw * bw - ax * bx - ay * by - az * bz,
  ];
}

function axisAngleToQuat(axis: readonly number[], angle: number): Quat {
  const len = Math.hypot(axis[0] || 0, axis[1] || 0, axis[2] || 0);
  if (len < 1e-12) return [0, 0, 0, 1];
  const half = angle * 0.5;
  const s = Math.sin(half) / len;
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(half)];
}

export function eulerToQuat(x: number, y: number, z: number, rotMode: number): Quat {
  const qx: Quat = [Math.sin(x * 0.5), 0, 0, Math.cos(x * 0.5)];
  const qy: Quat = [0, Math.sin(y * 0.5), 0, Math.cos(y * 0.5)];
  const qz: Quat = [0, 0, Math.sin(z * 0.5), Math.cos(z * 0.5)];

  switch (rotMode) {
    case 2:
      return quatMultiply(qy, quatMultiply(qz, qx));
    case 3:
      return quatMultiply(qz, quatMultiply(qx, qy));
    case 4:
      return quatMultiply(qx, quatMultiply(qz, qy));
    case 5:
      return quatMultiply(qy, quatMultiply(qx, qz));
    case 6:
      return quatMultiply(qx, quatMultiply(qy, qz));
    case 1:
    default:
      return quatMultiply(qz, quatMultiply(qy, qx));
  }
}

export function composeTRS(t: Vec3, q: Quat, s: Vec3): Mat4 {
  const x = q[0], y = q[1], z = q[2], w = q[3];
  const x2 = x + x, y2 = y + y, z2 = z + z;
  const xx = x * x2, xy = x * y2, xz = x * z2;
  const yy = y * y2, yz = y * z2, zz = z * z2;
  const wx = w * x2, wy = w * y2, wz = w * z2;

  const sx = s[0], sy = s[1], sz = s[2];
  return [
    (1 - (yy + zz)) * sx, (xy + wz) * sx, (xz - wy) * sx, 0,
    (xy - wz) * sy, (1 - (xx + zz)) * sy, (yz + wx) * sy, 0,
    (xz + wy) * sz, (yz - wx) * sz, (1 - (xx + yy)) * sz, 0,
    t[0], t[1], t[2], 1,
  ];
}

export function isValidAffineMatrix(m: readonly number[]): boolean {
  if (m.length !== 16) return false;
  for (let i = 0; i < 16; i++) {
    if (!Number.isFinite(m[i])) return false;
  }
  if (Math.abs(m[15] - 1) > 1e-3) return false;
  const det =
    m[0] * (m[5] * m[10] - m[6] * m[9]) -
    m[4] * (m[1] * m[10] - m[2] * m[9]) +
    m[8] * (m[1] * m[6] - m[2] * m[5]);
  return Math.abs(det) > 1e-12;
}

export function tryDecomposeTRS(
  m: readonly number[],
): { translation: Vec3; rotation: Quat; scale: Vec3 } | null {
  const sx = Math.hypot(m[0], m[1], m[2]);
  const sy = Math.hypot(m[4], m[5], m[6]);
  const sz = Math.hypot(m[8], m[9], m[10]);

  if (sx < 1e-8 || sy < 1e-8 || sz < 1e-8) return null;

  const ux = m[0] / sx, uy = m[1] / sx, uz = m[2] / sx;
  const vx = m[4] / sy, vy = m[5] / sy, vz = m[6] / sy;
  const wx = m[8] / sz, wy = m[9] / sz, wz = m[10] / sz;

  const dotUV = ux * vx + uy * vy + uz * vz;
  const dotUW = ux * wx + uy * wy + uz * wz;
  const dotVW = vx * wx + vy * wy + vz * wz;
  if (Math.abs(dotUV) > 1e-3 || Math.abs(dotUW) > 1e-3 || Math.abs(dotVW) > 1e-3) {
    return null;
  }

  const det =
    ux * (vy * wz - vz * wy) -
    vx * (uy * wz - uz * wy) +
    wx * (uy * vz - uz * vy);

  let r00 = ux, r10 = uy, r20 = uz;
  let finalSx = sx;
  if (det < 0) {
    finalSx = -sx;
    r00 = -ux;
    r10 = -uy;
    r20 = -uz;
  }

  const r01 = vx, r11 = vy, r21 = vz;
  const r02 = wx, r12 = wy, r22 = wz;

  const trace = r00 + r11 + r22;
  let qx: number, qy: number, qz: number, qw: number;
  if (trace > 0) {
    const s = 0.5 / Math.sqrt(trace + 1.0);
    qw = 0.25 / s;
    qx = (r21 - r12) * s;
    qy = (r02 - r20) * s;
    qz = (r10 - r01) * s;
  } else if (r00 > r11 && r00 > r22) {
    const s = 2.0 * Math.sqrt(1.0 + r00 - r11 - r22);
    qw = (r21 - r12) / s;
    qx = 0.25 * s;
    qy = (r01 + r10) / s;
    qz = (r02 + r20) / s;
  } else if (r11 > r22) {
    const s = 2.0 * Math.sqrt(1.0 + r11 - r00 - r22);
    qw = (r02 - r20) / s;
    qx = (r01 + r10) / s;
    qy = 0.25 * s;
    qz = (r12 + r21) / s;
  } else {
    const s = 2.0 * Math.sqrt(1.0 + r22 - r00 - r11);
    qw = (r10 - r01) / s;
    qx = (r02 + r20) / s;
    qy = (r12 + r21) / s;
    qz = 0.25 * s;
  }

  return {
    translation: [m[12], m[13], m[14]],
    rotation: normalizeQuat([qx, qy, qz, qw]),
    scale: [finalSx, sy, sz],
  };
}
