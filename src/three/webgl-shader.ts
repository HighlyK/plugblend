/**
 * @module three/webgl-shader
 * Production Blender Shader Node -> GLSL compiler for Three.js WebGLRenderer (`onBeforeCompile`).
 *
 * Key guarantees:
 * - Proper SSA local variable memoization: every Blender node output is evaluated AT MOST ONCE
 *   per pixel (eliminating exponential noise/Voronoi duplication & deep-chain truncation).
 * - Exact Blender `DNA_node_types.h` / `DNA_material_types.h` opcodes for Math, VectorMath (0..27
 *   including SCALE=10, NORMALIZE=11, REFRACT=24, POWER=27), Gradient (RADIAL=4), MixRGB/Mix
 *   (MIX..LINEAR_LIGHT), MapRange, ColorRamp, HueSaturation, BrightContrast, Gamma, Invert,
 *   Separate/Combine RGB/Color/XYZ/HSV, RGBCurve, AmbientOcclusion, ObjectInfo, NewGeometry,
 *   SceneTime, Attribute (`rest_length`, `edge_length`, `Group2`, `border`, stretch), and
 *   procedural `ShaderNodeTexImage` sampling with computed UVs.
 */
import * as THREE from 'three';
import type { ProceduralNodeIR, ProceduralShaderIR } from '../core/types.js';

const GLSL_HELPERS = /* glsl */ `
uniform float uBlendTime;
uniform float uBlendFrame;
varying vec3 vBlendLocalPos;
varying vec3 vBlendWorldPos;
varying vec3 vBlendWorldNormal;
varying vec3 vBlendObjPos;
varying vec2 vBlendUv;
varying vec3 vBlendColor;
varying float vBlendStretch;
varying float vBlendGroup2;
varying float vBlendBorder;

float bwHash3(vec3 p) {
  return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453123);
}

vec3 bwHash3v(vec3 p) {
  return vec3(
    bwHash3(p),
    bwHash3(p + vec3(17.3, 31.7, 11.1)),
    bwHash3(p + vec3(53.1, 7.9, 29.3))
  );
}

float bwValueNoise(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  vec3 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(
      mix(bwHash3(i + vec3(0.0,0.0,0.0)), bwHash3(i + vec3(1.0,0.0,0.0)), u.x),
      mix(bwHash3(i + vec3(0.0,1.0,0.0)), bwHash3(i + vec3(1.0,1.0,0.0)), u.x),
      u.y
    ),
    mix(
      mix(bwHash3(i + vec3(0.0,0.0,1.0)), bwHash3(i + vec3(1.0,0.0,1.0)), u.x),
      mix(bwHash3(i + vec3(0.0,1.0,1.0)), bwHash3(i + vec3(1.0,1.0,1.0)), u.x),
      u.y
    ),
    u.z
  );
}

float bwFbmNoise(vec3 p) {
  return bwValueNoise(p) * 0.57 + bwValueNoise(p * 2.03) * 0.28 + bwValueNoise(p * 4.07) * 0.15;
}

float bwVoronoi(vec3 p) {
  vec3 n = floor(p);
  vec3 f = fract(p);
  float md = 8.0;
  for (int k = -1; k <= 1; k++) {
    for (int j = -1; j <= 1; j++) {
      for (int i = -1; i <= 1; i++) {
        vec3 g = vec3(float(i), float(j), float(k));
        vec3 o = bwHash3v(n + g);
        vec3 r = g + o - f;
        md = min(md, dot(r, r));
      }
    }
  }
  return sqrt(md);
}

float bwGradient(vec3 p, int gtype) {
  if (gtype == 4) {
    // SHD_BLEND_RADIAL = 4: atan2(y, x) / (2*pi) + 0.5
    return atan(p.y, p.x) / 6.28318530718 + 0.5;
  }
  if (gtype == 5 || gtype == 6) {
    float r = max(1.0 - length(p), 0.0);
    return gtype == 5 ? r * r : r;
  }
  if (gtype == 3) return clamp((p.x + p.y) * 0.5, 0.0, 1.0);
  if (gtype == 1) { float x = clamp(p.x, 0.0, 1.0); return x * x; }
  if (gtype == 2) { float x = clamp(p.x, 0.0, 1.0); return x * x * (3.0 - 2.0 * x); }
  return clamp(p.x, 0.0, 1.0);
}

float bwMapRange(float v, float fMin, float fMax, float tMin, float tMax, bool doClamp, int interp) {
  float denom = fMax - fMin;
  float t = abs(denom) > 1e-6 ? (v - fMin) / denom : 0.0;
  if (doClamp || interp >= 2) t = clamp(t, 0.0, 1.0);
  if (interp == 2) t = t * t * (3.0 - 2.0 * t);
  else if (interp == 3) t = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
  float r = mix(tMin, tMax, t);
  if (doClamp) r = clamp(r, min(tMin, tMax), max(tMin, tMax));
  return r;
}

vec3 bwRgbToHsv(vec3 c) {
  c = max(c, vec3(0.0));
  float cmax = max(c.r, max(c.g, c.b));
  float cmin = min(c.r, min(c.g, c.b));
  float cdelta = cmax - cmin;
  float v = cmax;
  float s = cmax > 1e-6 ? cdelta / cmax : 0.0;
  float h = 0.0;
  if (cdelta > 1e-6) {
    vec3 d = (vec3(cmax) - c) / cdelta;
    if (c.r >= cmax) h = d.b - d.g;
    else if (c.g >= cmax) h = 2.0 + d.r - d.b;
    else h = 4.0 + d.g - d.r;
    h = fract(h / 6.0);
  }
  return vec3(h, s, v);
}

vec3 bwHsvToRgb(vec3 hsv) {
  float h = fract(hsv.x);
  float s = clamp(hsv.y, 0.0, 1.0);
  float v = max(hsv.z, 0.0);
  if (s <= 1e-6) return vec3(v);
  float h6 = h * 6.0;
  float i = floor(h6);
  float f = h6 - i;
  float p = v * (1.0 - s);
  float q = v * (1.0 - s * f);
  float t = v * (1.0 - s * (1.0 - f));
  if (i < 1.0) return vec3(v, t, p);
  if (i < 2.0) return vec3(q, v, p);
  if (i < 3.0) return vec3(p, v, t);
  if (i < 4.0) return vec3(p, q, v);
  if (i < 5.0) return vec3(t, p, v);
  return vec3(v, p, q);
}

float bwSafeDiv(float a, float b) {
  return abs(b) > 1e-6 ? a / b : 0.0;
}

vec3 bwSafeDiv3(vec3 a, vec3 b) {
  return vec3(bwSafeDiv(a.x, b.x), bwSafeDiv(a.y, b.y), bwSafeDiv(a.z, b.z));
}

float bwWrap1(float v, float mx, float mn) {
  float lo = min(mx, mn);
  float hi = max(mx, mn);
  float r = hi - lo;
  return r > 1e-6 ? lo + mod(v - lo, r) : lo;
}

vec3 bwWrap3(vec3 v, vec3 mx, vec3 mn) {
  return vec3(bwWrap1(v.x, mx.x, mn.x), bwWrap1(v.y, mx.y, mn.y), bwWrap1(v.z, mx.z, mn.z));
}

vec3 bwSafeRefract(vec3 i, vec3 n, float eta) {
  vec3 ni = normalize(i + vec3(1e-7));
  vec3 nn = normalize(n + vec3(1e-7));
  vec3 r = refract(ni, nn, max(eta, 0.01));
  return dot(r, r) > 1e-6 ? r : ni;
}

float bwSmoothMin(float a, float b, float c) {
  if (c > 1e-5) {
    float h = max(c - abs(a - b), 0.0) / c;
    return min(a, b) - h * h * h * c * (1.0 / 6.0);
  }
  return min(a, b);
}

float bwSmoothMax(float a, float b, float c) {
  return -bwSmoothMin(-a, -b, c);
}

vec3 bwRotateEulerXYZ(vec3 v, vec3 r) {
  float cx = cos(r.x), sx = sin(r.x);
  float cy = cos(r.y), sy = sin(r.y);
  float cz = cos(r.z), sz = sin(r.z);
  vec3 a = vec3(v.x, v.y * cx - v.z * sx, v.y * sx + v.z * cx);
  vec3 b = vec3(a.x * cy + a.z * sy, a.y, -a.x * sy + a.z * cy);
  return vec3(b.x * cz - b.y * sz, b.x * sz + b.y * cz, b.z);
}

vec4 bwSampleUdim(sampler2D tex, vec2 uv, vec2 grid) {
  float col = clamp(floor(uv.x), 0.0, grid.x - 1.0);
  float row = clamp(floor(uv.y), 0.0, grid.y - 1.0);
  float lu = clamp(uv.x - col, 0.001, 0.999);
  float lv = clamp(1.0 - (uv.y - row), 0.001, 0.999);
  return texture2D(tex, vec2((col + lu) / grid.x, (row + lv) / grid.y));
}

vec3 bwRotateAxisAngle(vec3 v, vec3 axis, float angle) {
  float alen = length(axis);
  if (alen < 1e-6) return v;
  vec3 k = axis / alen;
  float c = cos(angle), s = sin(angle);
  return v * c + cross(k, v) * s + k * dot(k, v) * (1.0 - c);
}

vec3 bwBlendColor(vec3 c1, vec3 c2, float fac, int mode) {
  float f = clamp(fac, 0.0, 1.0);
  if (mode == 1) return mix(c1, c1 + c2, f); // ADD
  if (mode == 2) return mix(c1, c1 * c2, f); // MULT
  if (mode == 3) return mix(c1, c1 - c2, f); // SUB
  if (mode == 4) return mix(c1, vec3(1.0) - (vec3(1.0) - c1) * (vec3(1.0) - c2), f); // SCREEN
  if (mode == 5) return mix(c1, bwSafeDiv3(c1, max(c2, vec3(1e-4))), f); // DIV
  if (mode == 6) return mix(c1, abs(c1 - c2), f); // DIFF
  if (mode == 7) return mix(c1, min(c1, c2), f); // DARK
  if (mode == 8) return mix(c1, max(c1, c2), f); // LIGHT
  if (mode == 9) { // OVERLAY
    vec3 lo = 2.0 * c1 * c2;
    vec3 hi = vec3(1.0) - 2.0 * (vec3(1.0) - c1) * (vec3(1.0) - c2);
    return mix(c1, mix(lo, hi, step(vec3(0.5), c1)), f);
  }
  if (mode == 10) { // DODGE (exact Blender ramp_blend: c1 / (1 - f*c2), clamped!)
    vec3 denom = vec3(1.0) - f * c2;
    vec3 res = vec3(
      c1.r <= 0.0 ? 0.0 : (denom.r <= 1e-4 ? 1.0 : min(c1.r / denom.r, 1.0)),
      c1.g <= 0.0 ? 0.0 : (denom.g <= 1e-4 ? 1.0 : min(c1.g / denom.g, 1.0)),
      c1.b <= 0.0 ? 0.0 : (denom.b <= 1e-4 ? 1.0 : min(c1.b / denom.b, 1.0))
    );
    return res;
  }
  if (mode == 11) { // BURN (exact Blender ramp_blend)
    vec3 denom = max(vec3(1.0) - f * (vec3(1.0) - c2), vec3(1e-4));
    return clamp(vec3(1.0) - (vec3(1.0) - c1) / denom, vec3(0.0), vec3(1.0));
  }
  if (mode == 12) { // HUE (MA_RAMP_HUE)
    vec3 h1 = bwRgbToHsv(c1);
    vec3 h2 = bwRgbToHsv(c2);
    return mix(c1, h2.y > 1e-4 ? bwHsvToRgb(vec3(h2.x, h1.y, h1.z)) : c1, f);
  }
  if (mode == 13) { // SATURATION (MA_RAMP_SAT)
    vec3 h1 = bwRgbToHsv(c1);
    vec3 h2 = bwRgbToHsv(c2);
    return mix(c1, h1.y > 1e-4 ? bwHsvToRgb(vec3(h1.x, mix(h1.y, h2.y, f), h1.z)) : c1, f);
  }
  if (mode == 14) { // VALUE (MA_RAMP_VAL)
    vec3 h1 = bwRgbToHsv(c1);
    vec3 h2 = bwRgbToHsv(c2);
    return bwHsvToRgb(vec3(h1.x, h1.y, mix(h1.z, h2.z, f)));
  }
  if (mode == 15) { // COLOR (MA_RAMP_COLOR)
    vec3 h1 = bwRgbToHsv(c1);
    vec3 h2 = bwRgbToHsv(c2);
    return mix(c1, h2.y > 1e-4 ? bwHsvToRgb(vec3(h2.x, h2.y, h1.z)) : c1, f);
  }
  if (mode == 16) { // SOFT_LIGHT (exact Blender MA_RAMP_SOFT)
    vec3 scr = vec3(1.0) - (vec3(1.0) - c2) * (vec3(1.0) - c1);
    return mix(c1, ((vec3(1.0) - c1) * c2 + scr) * c1, f);
  }
  if (mode == 17) return c1 + f * (2.0 * c2 - vec3(1.0)); // LINEAR_LIGHT (exact Blender MA_RAMP_LINEAR)
  return mix(c1, c2, f); // MIX (0)
}
`;

function fLit(n: number): string {
  if (!Number.isFinite(n)) return '0.0';
  return n.toFixed(5);
}

function v3Lit(x: number, y: number, z: number): string {
  return `vec3(${fLit(x)}, ${fLit(y)}, ${fLit(z)})`;
}

interface ShaderEvalResult {
  albedo: string;
  emissive: string;
  roughness: string;
  metallic: string;
  alpha: string;
  hasAlpha: boolean;
  isEmissiveOnly: boolean;
}

/**
 * Compiles a Blender `ProceduralShaderIR` into SSA-memoized GLSL injected via `onBeforeCompile`.
 * Returns the custom program cache key if compiled, or `null` if no procedural graph applies.
 */
export function applyProceduralShaderToStandardMaterial(
  ir: ProceduralShaderIR,
  material: THREE.MeshStandardMaterial,
  texturesByImageId?: Map<number, THREE.Texture>,
): string | null {
  if (!ir.isProcedural || ir.nodes.length === 0) return null;

  const nodeMap = new Map<string, ProceduralNodeIR>(ir.nodes.map((n) => [n.id, n]));
  const linkByTo = new Map<string, { fromNode: string; fromSocket: string }>();
  for (const l of ir.links) {
    linkByTo.set(`${l.toNode}:${l.toSocket}`, { fromNode: l.fromNode, fromSocket: l.fromSocket });
  }

  const texUniforms: Record<string, { value: THREE.Texture }> = {};
  const texUniformNameByImageId = new Map<number, string>();
  const ensureImageUniform = (imageId: number | null | undefined): string | null => {
    if (imageId === null || imageId === undefined) return null;
    const tex = texturesByImageId?.get(imageId);
    if (!tex) return null;
    let uName = texUniformNameByImageId.get(imageId);
    if (!uName) {
      uName = `uBlendTex_${texUniformNameByImageId.size}`;
      texUniformNameByImageId.set(imageId, uName);
      texUniforms[uName] = { value: tex };
    }
    return uName;
  };

  /** Emits a `vec4` sample of a `ShaderNodeTexImage` uniform, honoring multi-tile UDIM atlases! */
  const emitSampleTex4 = (imageId: number | null | undefined, coordExpr: string): string | null => {
    const uTex = ensureImageUniform(imageId);
    if (!uTex) return null;
    const tex = imageId !== null && imageId !== undefined ? texturesByImageId?.get(imageId) : undefined;
    const udimGrid = tex?.userData?.udimGrid as [number, number] | undefined;
    if (udimGrid && (udimGrid[0] > 1 || udimGrid[1] > 1)) {
      return `bwSampleUdim(${uTex}, (${coordExpr}).xy, vec2(${fLit(udimGrid[0])}, ${fLit(udimGrid[1])}))`;
    }
    return `texture2D(${uTex}, vec2((${coordExpr}).x, 1.0 - (${coordExpr}).y))`;
  };

  // Precompute whether a socket name is unique on a node (CRITICAL: prevents Math/VectorMath
  // Value_001 from accidentally inheriting Value's link when Value_001 is unlinked!)
  const hasUniqueInputName = (node: ProceduralNodeIR, name: string): boolean => {
    let count = 0;
    for (const s of node.inputs) {
      if (s.name === name) count++;
    }
    return count === 1;
  };

  const getLinkForSocket = (
    node: ProceduralNodeIR,
    sock: { name: string; identifier: string },
  ) => {
    const byId = linkByTo.get(`${node.id}:${sock.identifier}`);
    if (byId) return byId;
    if (sock.identifier === sock.name || hasUniqueInputName(node, sock.name)) {
      return linkByTo.get(`${node.id}:${sock.name}`) ?? null;
    }
    return null;
  };

  const getInput = (node: ProceduralNodeIR, names: string[], indexFallback = -1) => {
    // Pass 1: exact identifier match (handles Value_001, Vector_001, Shader_001, A_Color, A_Float)
    for (const nm of names) {
      const sock = node.inputs.find((s) => s.identifier === nm);
      if (sock) return { sock, link: getLinkForSocket(node, sock) };
    }
    // Pass 2: exact name match (only when unambiguous or first match when indexFallback < 0)
    for (const nm of names) {
      const matches = node.inputs.filter((s) => s.name === nm);
      if (matches.length === 1) {
        return { sock: matches[0], link: getLinkForSocket(node, matches[0]) };
      }
      if (matches.length > 1 && indexFallback < 0) {
        return { sock: matches[0], link: getLinkForSocket(node, matches[0]) };
      }
    }
    // Pass 3: index fallback
    if (indexFallback >= 0 && indexFallback < node.inputs.length) {
      const sock = node.inputs[indexFallback];
      return { sock, link: getLinkForSocket(node, sock) };
    }
    return { sock: null, link: null };
  };

  const getInputByIndex = (node: ProceduralNodeIR, idx: number) => {
    const sock = node.inputs[idx] ?? null;
    if (!sock) return { sock: null, link: null };
    return { sock, link: getLinkForSocket(node, sock) };
  };

  // Resolve NodeReroute chains cleanly
  const resolveLink = (
    link: { fromNode: string; fromSocket: string } | null,
    seen = new Set<string>(),
  ): { src: ProceduralNodeIR; fromSocket: string } | null => {
    if (!link) return null;
    const key = `${link.fromNode}:${link.fromSocket}`;
    if (seen.has(key)) return null;
    seen.add(key);
    const src = nodeMap.get(link.fromNode);
    if (!src) return null;
    if (src.idname === 'NodeReroute') {
      const inner = getInputByIndex(src, 0);
      return resolveLink(inner.link, seen);
    }
    return { src, fromSocket: link.fromSocket };
  };

  const matchSocketName = (src: ProceduralNodeIR, fromSocket: string, expected: string): boolean => {
    if (fromSocket === expected) return true;
    const out = src.outputs.find((s) => s.identifier === fromSocket || s.name === fromSocket);
    return out ? out.name === expected || out.identifier === expected : false;
  };

  // SSA local declaration buffer & memoization map
  const ssaDecls: string[] = [];
  const ssaMemo = new Map<string, string>();
  const visiting = new Set<string>();
  const customFloatAttrNames = new Set<string>();
  const customVec3AttrNames = new Set<string>();
  let usesDefaultVertexColor = false;
  let usesBackfacing = false;
  let usesGlassSpecAlpha = false;
  let ssaCounter = 0;

  /** Emits piecewise-linear GLSL evaluation for a Blender `CurveMap` point list `[[x, y], ...]`. */
  const emitCurve1D = (xExpr: string, pts: Array<[number, number]> | undefined): string => {
    if (!pts || pts.length === 0) return xExpr;
    if (pts.length === 1) return fLit(pts[0][1]);
    const xVar = memoize(`CRV_X:${ssaCounter}:${xExpr}`, 'float', () => xExpr, xExpr);
    let expr = fLit(pts[pts.length - 1][1]);
    for (let i = pts.length - 2; i >= 0; i--) {
      const [x0, y0] = pts[i];
      const [x1, y1] = pts[i + 1];
      const dx = Math.max(1e-5, x1 - x0);
      const seg = `mix(${fLit(y0)}, ${fLit(y1)}, clamp(((${xVar}) - ${fLit(x0)}) / ${fLit(dx)}, 0.0, 1.0))`;
      expr = i === 0 ? `((${xVar}) <= ${fLit(x1)} ? ${seg} : ${expr})` : `((${xVar}) <= ${fLit(x1)} ? ${seg} : ${expr})`;
    }
    return `((${xVar}) <= ${fLit(pts[0][0])} ? ${fLit(pts[0][1])} : ${expr})`;
  };

  const memoize = (
    cacheKey: string,
    glslType: 'float' | 'vec3',
    buildExpr: () => string,
    cycleFallback: string,
  ): string => {
    const existing = ssaMemo.get(cacheKey);
    if (existing) return existing;
    if (visiting.has(cacheKey)) return cycleFallback;
    visiting.add(cacheKey);
    const expr = buildExpr();
    visiting.delete(cacheKey);
    // Avoid trivial literal wrappers
    if (/^[a-zA-Z0-9_.\-+() ]{1,26}$/.test(expr) && !expr.includes('bw') && !expr.includes('texture2D')) {
      ssaMemo.set(cacheKey, expr);
      return expr;
    }
    const varName = `_bw${ssaCounter++}`;
    ssaDecls.push(`${glslType} ${varName} = ${expr};`);
    ssaMemo.set(cacheKey, varName);
    return varName;
  };

  // Blender Z-up coordinate expressions from Three.js Y-up varyings.
  // Flip world normal for backfacing polygons (gl_FrontFacing) to match Blender Geometry.Normal!
  const BLENDER_WORLD_NORMAL =
    'normalize(vec3(vBlendWorldNormal.x, -vBlendWorldNormal.z, vBlendWorldNormal.y) * (gl_FrontFacing ? 1.0 : -1.0))';
  const BLENDER_WORLD_POS = 'vec3(vBlendWorldPos.x, -vBlendWorldPos.z, vBlendWorldPos.y)';
  const BLENDER_LOCAL_POS = 'vec3(vBlendLocalPos.x, -vBlendLocalPos.z, vBlendLocalPos.y)';
  const BLENDER_GENERATED_POS = `(${BLENDER_LOCAL_POS} * 0.5 + 0.5)`;
  const BLENDER_INCOMING = 'normalize(vec3(cameraPosition.x - vBlendWorldPos.x, -(cameraPosition.z - vBlendWorldPos.z), cameraPosition.y - vBlendWorldPos.y))';
  const BLENDER_UV3 = 'vec3(vBlendUv.x, 1.0 - vBlendUv.y, 0.0)';

  /** Implicit coordinate input for procedural/image texture `Vector` sockets (defaults to Generated/UV when unlinked, never `[0,0,0]`). */
  const emitTexCoord = (node: ProceduralNodeIR, fallbackExpr = BLENDER_GENERATED_POS): string => {
    const { link } = getInput(node, ['Vector'], 0);
    if (!link) return fallbackExpr;
    const res = resolveLink(link);
    return res ? emitNodeVec(res.src, res.fromSocket) : fallbackExpr;
  };

  const emitVec = (
    node: ProceduralNodeIR,
    names: string[],
    fallbackExpr = BLENDER_LOCAL_POS,
    indexFallback = -1,
  ): string => {
    const { sock, link } = getInput(node, names, indexFallback);
    if (!link) {
      if (Array.isArray(sock?.defaultValue) && sock.defaultValue.length >= 3) {
        return v3Lit(sock.defaultValue[0], sock.defaultValue[1], sock.defaultValue[2]);
      }
      if (typeof sock?.defaultValue === 'number') {
        return `vec3(${fLit(sock.defaultValue)})`;
      }
      return fallbackExpr;
    }
    const res = resolveLink(link);
    if (!res) return fallbackExpr;
    return emitNodeVec(res.src, res.fromSocket);
  };

  const emitNodeVec = (src: ProceduralNodeIR, fromSocket: string): string => {
    const cacheKey = `V:${src.id}:${fromSocket}`;
    return memoize(
      cacheKey,
      'vec3',
      () => {
        if (src.muted) {
          // Muted ShaderNodeGroup / filter node bypasses its primary matching input
          const bypass =
            src.inputs.find((s) => s.type === 'vector' || s.name === 'Vector') ?? src.inputs[0];
          if (bypass) return emitVec(src, [bypass.identifier, bypass.name], BLENDER_LOCAL_POS);
        }
        switch (src.idname) {
          case 'ShaderNodeTexCoord': {
            if (matchSocketName(src, fromSocket, 'UV')) return BLENDER_UV3;
            if (matchSocketName(src, fromSocket, 'Normal')) return BLENDER_WORLD_NORMAL;
            if (matchSocketName(src, fromSocket, 'Generated')) return `(${BLENDER_LOCAL_POS} * 0.5 + 0.5)`;
            if (matchSocketName(src, fromSocket, 'Reflection')) {
              return `reflect(-(${BLENDER_INCOMING}), ${BLENDER_WORLD_NORMAL})`;
            }
            return BLENDER_LOCAL_POS;
          }
          case 'ShaderNodeUVMap':
            return BLENDER_UV3;
          case 'ShaderNodeNewGeometry': {
            if (matchSocketName(src, fromSocket, 'Normal') || matchSocketName(src, fromSocket, 'True Normal')) {
              return BLENDER_WORLD_NORMAL;
            }
            if (matchSocketName(src, fromSocket, 'Incoming')) return BLENDER_INCOMING;
            if (matchSocketName(src, fromSocket, 'Position')) return BLENDER_WORLD_POS;
            return BLENDER_WORLD_POS;
          }
          case 'ShaderNodeHairInfo': {
            if (matchSocketName(src, fromSocket, 'Tangent Normal')) {
              return BLENDER_WORLD_NORMAL;
            }
            return `vec3(${emitNodeFloat(src, fromSocket, 0.5)})`;
          }
          case 'ShaderNodeObjectInfo': {
            if (matchSocketName(src, fromSocket, 'Location')) {
              return 'vec3(vBlendObjPos.x, -vBlendObjPos.z, vBlendObjPos.y)';
            }
            if (matchSocketName(src, fromSocket, 'Color')) return 'vec3(1.0)';
            return 'vec3(0.0)';
          }
          case 'FunctionNodeInputVector': {
            const def = src.outputs[0]?.defaultValue;
            if (Array.isArray(def) && def.length >= 3) return v3Lit(def[0], def[1], def[2]);
            return 'vec3(0.0)';
          }
          case 'ShaderNodeCombineXYZ':
          case 'ShaderNodeCombineRGB':
          case 'ShaderNodeCombineColor': {
            const x = emitFloat(src, ['X', 'R', 'Red', 'Hue'], 0, 0);
            const y = emitFloat(src, ['Y', 'G', 'Green', 'Saturation'], 0, 1);
            const z = emitFloat(src, ['Z', 'B', 'Blue', 'Value'], 0, 2);
            return `vec3(${x}, ${y}, ${z})`;
          }
          case 'ShaderNodeCombineHSV': {
            const h = emitFloat(src, ['H', 'Hue'], 0, 0);
            const s = emitFloat(src, ['S', 'Saturation'], 0, 1);
            const v = emitFloat(src, ['V', 'Value'], 0, 2);
            return `bwHsvToRgb(vec3(${h}, ${s}, ${v}))`;
          }
          case 'ShaderNodeMapping': {
            const v = emitVec(src, ['Vector'], BLENDER_UV3, 0);
            const hasLocSock = src.inputs.some((s) => s.name === 'Location' || s.identifier === 'Location');
            const hasRotSock = src.inputs.some((s) => s.name === 'Rotation' || s.identifier === 'Rotation');
            const hasSclSock = src.inputs.some((s) => s.name === 'Scale' || s.identifier === 'Scale');
            const loc = hasLocSock
              ? emitVec(src, ['Location'], 'vec3(0.0)', 1)
              : src.texMapping
                ? v3Lit(src.texMapping.loc[0], src.texMapping.loc[1], src.texMapping.loc[2])
                : 'vec3(0.0)';
            const rot = hasRotSock
              ? emitVec(src, ['Rotation'], 'vec3(0.0)', 2)
              : src.texMapping
                ? v3Lit(src.texMapping.rot[0], src.texMapping.rot[1], src.texMapping.rot[2])
                : 'vec3(0.0)';
            const scl = hasSclSock
              ? emitVec(src, ['Scale'], 'vec3(1.0)', 3)
              : src.texMapping
                ? v3Lit(src.texMapping.scale[0], src.texMapping.scale[1], src.texMapping.scale[2])
                : 'vec3(1.0)';
            const scaled = `((${v}) * (${scl}))`;
            const rotated =
              rot === 'vec3(0.0)' || rot === 'vec3(0.00000, 0.00000, 0.00000)'
                ? scaled
                : `bwRotateEulerXYZ(${scaled}, ${rot})`;
            return `((${rotated}) + (${loc}))`;
          }
          case 'ShaderNodeVectorRotate': {
            if (src.muted) return emitVec(src, ['Vector'], BLENDER_LOCAL_POS, 0);
            const v = emitVec(src, ['Vector'], BLENDER_LOCAL_POS, 0);
            const center = emitVec(src, ['Center'], 'vec3(0.0)', 1);
            const centered = `((${v}) - (${center}))`;
            const invSign = src.custom2 !== 0 ? '-1.0' : '1.0';
            const mode = src.custom1; // 0=AXIS_ANGLE, 1=X, 2=Y, 3=Z, 4=EULER_XYZ
            let rotated: string;
            if (mode === 4) {
              const rot = emitVec(src, ['Rotation'], 'vec3(0.0)', 4);
              rotated = `bwRotateEulerXYZ(${centered}, (${rot}) * (${invSign}))`;
            } else {
              const ang = `((${emitFloat(src, ['Angle'], 0.0, 3)}) * (${invSign}))`;
              const axis =
                mode === 1
                  ? 'vec3(1.0, 0.0, 0.0)'
                  : mode === 2
                    ? 'vec3(0.0, 1.0, 0.0)'
                    : mode === 3
                      ? 'vec3(0.0, 0.0, 1.0)'
                      : emitVec(src, ['Axis'], 'vec3(0.0, 0.0, 1.0)', 2);
              rotated = `bwRotateAxisAngle(${centered}, ${axis}, ${ang})`;
            }
            return `((${rotated}) + (${center}))`;
          }
          case 'ShaderNodeVectorMath': {
            // Exact Blender DNA_node_types.h NodeVectorMathOperation enum (0..27)
            const a = emitVec(src, ['Vector'], 'vec3(0.0)', 0);
            const op = src.custom1;
            const b =
              op === 0 || op === 1 || op === 2 || op === 3 || op === 4 || op === 5 || op === 6 ||
              op === 12 || op === 15 || op === 18 || op === 19 || op === 20 || op === 24 || op === 25 || op === 26 || op === 27
                ? emitVec(src, ['Vector_001'], 'vec3(0.0)', 1)
                : 'vec3(0.0)';
            const c = op === 20 || op === 25 || op === 26 ? emitVec(src, ['Vector_002'], 'vec3(0.0)', 2) : 'vec3(0.0)';
            const sc = op === 10 || op === 24 ? emitFloat(src, ['Scale'], 1.0, 3) : '1.0';
            switch (op) {
              case 0: return `((${a}) + (${b}))`; // ADD
              case 1: return `((${a}) - (${b}))`; // SUBTRACT
              case 2: return `((${a}) * (${b}))`; // MULTIPLY
              case 3: return `bwSafeDiv3(${a}, ${b})`; // DIVIDE
              case 4: return `cross(${a}, ${b})`; // CROSS_PRODUCT
              case 5: return `(dot(${a}, ${b}) / max(dot(${b}, ${b}), 1e-6) * (${b}))`; // PROJECT
              case 6: return `reflect(${a}, normalize((${b}) + vec3(1e-7)))`; // REFLECT
              case 10: return `((${a}) * (${sc}))`; // SCALE
              case 11: return `normalize((${a}) + vec3(1e-7))`; // NORMALIZE
              case 12: return `(floor(bwSafeDiv3(${a}, max(abs(${b}), vec3(1e-6)))) * (${b}))`; // SNAP
              case 13: return `floor(${a})`; // FLOOR
              case 14: return `ceil(${a})`; // CEIL
              case 15: return `mod(${a}, max(abs(${b}), vec3(1e-6)))`; // MODULO
              case 16: return `fract(${a})`; // FRACTION
              case 17: return `abs(${a})`; // ABSOLUTE
              case 18: return `min(${a}, ${b})`; // MINIMUM
              case 19: return `max(${a}, ${b})`; // MAXIMUM
              case 20: return `bwWrap3(${a}, ${b}, ${c})`; // WRAP (val, max, min)
              case 21: return `sin(${a})`; // SINE
              case 22: return `cos(${a})`; // COSINE
              case 23: return `tan(${a})`; // TANGENT
              case 24: return `bwSafeRefract(${a}, ${b}, ${sc})`; // REFRACT
              case 25: return `faceforward(${a}, ${b}, ${c})`; // FACEFORWARD
              case 26: return `((${a}) * (${b}) + (${c}))`; // MULTIPLY_ADD
              case 27: return `pow(max(${a}, vec3(0.0)), ${b})`; // POWER
              default: return `(${a})`;
            }
          }
          case 'ShaderNodeTexImage': {
            const coord = emitTexCoord(src, BLENDER_UV3);
            const sample = emitSampleTex4(src.imageId, coord);
            if (!sample) return 'vec3(0.5)';
            return `${sample}.rgb`;
          }
          case 'ShaderNodeMix': {
            const isVectorMix =
              src.mixDataType === 1 ||
              fromSocket === 'Result_Vector' ||
              Boolean(getInput(src, ['A_Vector'], 4).link) ||
              Boolean(getInput(src, ['B_Vector'], 5).link);
            if (isVectorMix) {
              const facVecLink = getInput(src, ['Factor_Vector'], 1).link;
              const fac = facVecLink
                ? emitVec(src, ['Factor_Vector'], 'vec3(0.5)', 1)
                : `vec3(clamp(${emitFloat(src, ['Factor_Float', 'Factor', 'Fac'], 0.5, 0)}, 0.0, 1.0))`;
              const va = emitVec(src, ['A_Vector'], 'vec3(0.0)', 4);
              const vb = emitVec(src, ['B_Vector'], 'vec3(0.0)', 5);
              return `mix(${va}, ${vb}, clamp(${fac}, vec3(0.0), vec3(1.0)))`;
            }
            return emitNodeColor(src, fromSocket, [0.5, 0.5, 0.5]);
          }
          case 'ShaderNodeTexWhiteNoise':
          case 'ShaderNodeMixRGB':
          case 'ShaderNodeValToRGB':
          case 'ShaderNodeRGB':
          case 'ShaderNodeHueSaturation':
          case 'ShaderNodeBrightContrast':
          case 'ShaderNodeGamma':
          case 'ShaderNodeInvert':
          case 'ShaderNodeRGBCurve':
          case 'ShaderNodeAmbientOcclusion':
            return emitNodeColor(src, fromSocket, [0.5, 0.5, 0.5]);
          case 'ShaderNodeVertexColor':
            return emitNodeColor(src, fromSocket, [1.0, 1.0, 1.0]);
          case 'ShaderNodeAttribute': {
            const rawAttr = (src.attributeName ?? '').trim();
            const aname = rawAttr.toLowerCase();
            if (
              aname === 'uv_map' ||
              aname === 'uv_map2' ||
              aname === 'uvmap' ||
              aname === 'surface_uv_coordinate'
            ) {
              return BLENDER_UV3;
            }
            if (matchSocketName(src, fromSocket, 'Color') || matchSocketName(src, fromSocket, 'Vector')) {
              return emitAttributeVec3(rawAttr);
            }
            return `vec3(${emitAttributeFloat(rawAttr)})`;
          }
          default: {
            const f = emitNodeFloat(src, fromSocket, 0);
            return `vec3(${f})`;
          }
        }
      },
      BLENDER_LOCAL_POS,
    );
  };

  const emitAttributeVec3 = (rawName: string | undefined): string => {
    const trimmed = (rawName ?? '').trim();
    if (trimmed.length === 0) {
      usesDefaultVertexColor = true;
      return 'vBlendColor';
    }
    const safe = trimmed.replace(/[^a-zA-Z0-9_]/g, '_');
    if (safe.length > 0) {
      customVec3AttrNames.add(safe);
      return `vBlendAttrV_${safe}`;
    }
    usesDefaultVertexColor = true;
    return 'vBlendColor';
  };

  const emitAttributeFloat = (rawName: string | undefined): string => {
    const trimmed = (rawName ?? '').trim();
    const aname = trimmed.toLowerCase();
    if (aname === 'rest_length') return '1.0';
    if (aname === 'edge_length') return '(1.0 + vBlendStretch)';
    if (aname === 'group2') return 'vBlendGroup2';
    if (aname === 'border') return 'vBlendBorder';
    if (aname === 'uv_map' || aname === 'uv_map2' || aname === 'uvmap' || aname === 'surface_uv_coordinate') {
      return 'vBlendUv.x';
    }
    if (trimmed.length > 0) {
      const safe = trimmed.replace(/[^a-zA-Z0-9_]/g, '_');
      if (safe.length > 0) {
        customFloatAttrNames.add(safe);
        return `vBlendAttr_${safe}`;
      }
    }
    return 'vBlendStretch';
  };

  const emitFloat = (
    node: ProceduralNodeIR,
    names: string[],
    fallback = 0,
    indexFallback = -1,
  ): string => {
    const { sock, link } = getInput(node, names, indexFallback);
    if (!link) {
      if (typeof sock?.defaultValue === 'number') return fLit(sock.defaultValue);
      if (Array.isArray(sock?.defaultValue) && sock.defaultValue.length >= 1) {
        return fLit(sock.defaultValue[0]);
      }
      return fLit(fallback);
    }
    const res = resolveLink(link);
    if (!res) return fLit(fallback);
    return emitNodeFloat(res.src, res.fromSocket, fallback);
  };

  const emitNodeFloat = (
    src: ProceduralNodeIR,
    fromSocket: string,
    fallback: number,
  ): string => {
    const cacheKey = `F:${src.id}:${fromSocket}`;
    return memoize(
      cacheKey,
      'float',
      () => {
        switch (src.idname) {
          case 'ShaderNodeValue': {
            const def = src.outputs[0]?.defaultValue;
            return fLit(typeof def === 'number' ? def : fallback);
          }
          case 'GeometryNodeInputSceneTime': {
            if (matchSocketName(src, fromSocket, 'Frame')) return 'uBlendFrame';
            return 'uBlendTime';
          }
          case 'ShaderNodeHairInfo': {
            if (matchSocketName(src, fromSocket, 'Intercept')) {
              customFloatAttrNames.add('hair_intercept');
              return 'vBlendAttr_hair_intercept';
            }
            if (matchSocketName(src, fromSocket, 'Random')) {
              customFloatAttrNames.add('hair_random');
              return 'vBlendAttr_hair_random';
            }
            if (matchSocketName(src, fromSocket, 'Length')) {
              customFloatAttrNames.add('hair_length');
              return 'vBlendAttr_hair_length';
            }
            if (matchSocketName(src, fromSocket, 'Is Strand')) return '1.0';
            if (matchSocketName(src, fromSocket, 'Thickness')) return '0.001';
            return '0.5';
          }
          case 'ShaderNodeObjectInfo': {
            if (matchSocketName(src, fromSocket, 'Random')) {
              return 'bwHash3(vBlendObjPos)';
            }
            return '0.0';
          }
          case 'ShaderNodeVertexColor': {
            const col = emitAttributeVec3(src.attributeName);
            return `dot(${col}, vec3(0.2126, 0.7152, 0.0722))`;
          }
          case 'ShaderNodeAttribute': {
            if (matchSocketName(src, fromSocket, 'Color') || matchSocketName(src, fromSocket, 'Vector')) {
              const col = emitAttributeVec3(src.attributeName);
              return `dot(${col}, vec3(0.2126, 0.7152, 0.0722))`;
            }
            return emitAttributeFloat(src.attributeName);
          }
          case 'ShaderNodeNewGeometry': {
            if (matchSocketName(src, fromSocket, 'Backfacing')) {
              usesBackfacing = true;
              return '(gl_FrontFacing ? 0.0 : 1.0)';
            }
            if (matchSocketName(src, fromSocket, 'Pointiness')) return '0.5';
            return '0.5';
          }
          case 'ShaderNodeLightPath': {
            if (matchSocketName(src, fromSocket, 'Is Camera Ray')) return '1.0';
            return '0.0';
          }
          case 'ShaderNodeSeparateXYZ':
          case 'ShaderNodeSeparateRGB':
          case 'ShaderNodeSeparateColor': {
            const v = emitVec(src, ['Vector', 'Image', 'Color'], BLENDER_LOCAL_POS, 0);
            if (
              matchSocketName(src, fromSocket, 'Y') ||
              matchSocketName(src, fromSocket, 'G') ||
              matchSocketName(src, fromSocket, 'Green')
            ) {
              return `(${v}).y`;
            }
            if (
              matchSocketName(src, fromSocket, 'Z') ||
              matchSocketName(src, fromSocket, 'B') ||
              matchSocketName(src, fromSocket, 'Blue')
            ) {
              return `(${v}).z`;
            }
            return `(${v}).x`;
          }
          case 'ShaderNodeSeparateHSV': {
            const c = emitColor(src, ['Color'], [0.5, 0.5, 0.5], 0);
            const hsv = memoize(`HSV:${src.id}`, 'vec3', () => `bwRgbToHsv(${c})`, 'vec3(0.0)');
            if (matchSocketName(src, fromSocket, 'S')) return `(${hsv}).y`;
            if (matchSocketName(src, fromSocket, 'V')) return `(${hsv}).z`;
            return `(${hsv}).x`;
          }
          case 'ShaderNodeRGBToBW': {
            const c = emitColor(src, ['Color'], [0.5, 0.5, 0.5], 0);
            return `dot(${c}, vec3(0.2126, 0.7152, 0.0722))`;
          }
          case 'ShaderNodeVectorRotate':
            return `length(${emitNodeVec(src, fromSocket)})`;
          case 'ShaderNodeVectorMath': {
            const a = emitVec(src, ['Vector'], 'vec3(0.0)', 0);
            const op = src.custom1;
            if (op === 7) {
              const b = emitVec(src, ['Vector_001'], 'vec3(0.0)', 1);
              return `dot(${a}, ${b})`; // DOT_PRODUCT = 7
            }
            if (op === 8) {
              const b = emitVec(src, ['Vector_001'], 'vec3(0.0)', 1);
              return `distance(${a}, ${b})`; // DISTANCE = 8
            }
            if (op === 9) return `length(${a})`; // LENGTH = 9
            return `length(${emitNodeVec(src, fromSocket)})`;
          }
          case 'ShaderNodeTexNoise': {
            const sc = emitFloat(src, ['Scale'], 5.0, 2);
            if (src.noiseDimensions === 1) {
              const w = emitFloat(src, ['W'], 0.0, 1);
              return `bwFbmNoise(vec3((${w}) * (${sc}), 0.37, 0.71))`;
            }
            const c = emitTexCoord(src, BLENDER_GENERATED_POS);
            if (src.noiseDimensions === 4) {
              const w = emitFloat(src, ['W'], 0.0, 1);
              return `bwFbmNoise((${c}) * (${sc}) + vec3(${w}) * vec3(0.713, 1.137, 0.419))`;
            }
            return `bwFbmNoise((${c}) * (${sc}))`;
          }
          case 'ShaderNodeTexWhiteNoise': {
            if (src.custom1 === 1) {
              const w = emitFloat(src, ['W'], 0.0, 1);
              return `bwHash3(vec3(${w}, 0.37, 0.71))`;
            }
            const c = emitTexCoord(src, BLENDER_GENERATED_POS);
            return `bwHash3(${c})`;
          }
          case 'ShaderNodeTexVoronoi': {
            const c = emitTexCoord(src, BLENDER_GENERATED_POS);
            const sc = emitFloat(src, ['Scale'], 5.0, 2);
            return `clamp(bwVoronoi((${c}) * (${sc})), 0.0, 1.0)`;
          }
          case 'ShaderNodeTexWave': {
            const c = emitTexCoord(src, BLENDER_GENERATED_POS);
            const sc = emitFloat(src, ['Scale'], 5.0, 1);
            const dist = emitFloat(src, ['Distortion'], 0.0, 2);
            const phase = emitFloat(src, ['Phase Offset'], 0.0, 6);
            const coord = src.waveType === 1 ? `length(${c})` : `(${c}).x`;
            return `(sin((${coord}) * (${sc}) * 6.2831853 + (${phase}) + (${dist}) * bwFbmNoise((${c}) * 2.0) * 6.2831853) * 0.5 + 0.5)`;
          }
          case 'ShaderNodeTexChecker': {
            const c = emitTexCoord(src, BLENDER_GENERATED_POS);
            const sc = emitFloat(src, ['Scale'], 5.0, 3);
            return `mod(dot(floor(((${c}) + vec3(0.00073)) * (${sc})), vec3(1.0)), 2.0)`;
          }
          case 'ShaderNodeTexGradient': {
            const c = emitTexCoord(src, BLENDER_GENERATED_POS);
            const gt = src.gradientType ?? 0;
            return `bwGradient(${c}, ${gt})`;
          }
          case 'ShaderNodeTexImage': {
            const coord = emitTexCoord(src, BLENDER_UV3);
            const sample = emitSampleTex4(src.imageId, coord);
            if (!sample) return fLit(fallback);
            if (matchSocketName(src, fromSocket, 'Alpha')) {
              return `${sample}.a`;
            }
            return `dot(${sample}.rgb, vec3(0.2126, 0.7152, 0.0722))`;
          }
          case 'ShaderNodeFresnel': {
            const ior = emitFloat(src, ['IOR'], 1.45, 0);
            return `(pow(((${ior}) - 1.0) / ((${ior}) + 1.0), 2.0) + (1.0 - pow(((${ior}) - 1.0) / ((${ior}) + 1.0), 2.0)) * pow(1.0 - clamp(abs(dot(normalize(vBlendWorldNormal), normalize(cameraPosition - vBlendWorldPos))), 0.0, 1.0), 5.0))`;
          }
          case 'ShaderNodeLayerWeight': {
            const blend = emitFloat(src, ['Blend'], 0.5, 0);
            return `pow(1.0 - clamp(abs(dot(normalize(vBlendWorldNormal), normalize(cameraPosition - vBlendWorldPos))), 0.0, 1.0), max(0.05, 1.0 - clamp(${blend}, 0.0, 0.99)) * 4.0)`;
          }
          case 'ShaderNodeAmbientOcclusion':
            return `clamp(0.42 + 0.40 * dot(normalize(vBlendWorldNormal), vec3(0.0, 1.0, 0.0)) + 0.28 * (bwFbmNoise(${BLENDER_LOCAL_POS} * 2.5) - 0.5), 0.0, 1.0)`;
          case 'ShaderNodeMapRange': {
            const val = emitFloat(src, ['Value'], 0, 0);
            const fMin = emitFloat(src, ['From Min'], 0, 1);
            const fMax = emitFloat(src, ['From Max'], 1, 2);
            const tMin = emitFloat(src, ['To Min'], 0, 3);
            const tMax = emitFloat(src, ['To Max'], 1, 4);
            const clampFlag = src.mapRangeClamp !== false ? 'true' : 'false';
            const interp = src.mapRangeInterpolation ?? 0;
            return `bwMapRange(${val}, ${fMin}, ${fMax}, ${tMin}, ${tMax}, ${clampFlag}, ${interp})`;
          }
          case 'ShaderNodeClamp': {
            const v = emitFloat(src, ['Value'], 0, 0);
            const mn = emitFloat(src, ['Min'], 0, 1);
            const mx = emitFloat(src, ['Max'], 1, 2);
            return `clamp(${v}, ${mn}, ${mx})`;
          }
          case 'ShaderNodeMix': {
            const isColorMix =
              src.mixDataType === 2 ||
              src.mixDataType === 6 ||
              fromSocket === 'Result_Color' ||
              matchSocketName(src, fromSocket, 'Result_Color');
            if (isColorMix) {
              const col = emitNodeColor(src, fromSocket, [fallback, fallback, fallback]);
              return `dot(${col}, vec3(0.2126, 0.7152, 0.0722))`;
            }
            const fac = emitFloat(src, ['Factor_Float', 'Factor', 'Fac'], 0.5, 0);
            const a = emitFloat(src, ['A_Float', 'A'], 0, 2);
            const b = emitFloat(src, ['B_Float', 'B'], 1, 3);
            const expr = `mix(${a}, ${b}, clamp(${fac}, 0.0, 1.0))`;
            return src.mixClampResult ? `clamp(${expr}, 0.0, 1.0)` : expr;
          }
          case 'ShaderNodeMath': {
            // Exact Blender DNA_node_types.h NodeMathOperation enum (0..40)
            const op = src.custom1;
            const a = emitFloat(src, ['Value'], 0, 0);
            const needsB =
              op === 0 || op === 1 || op === 2 || op === 3 || op === 10 || op === 11 ||
              op === 12 || op === 13 || op === 15 || op === 16 || op === 17 || op === 19 ||
              op === 33 || op === 34 || op === 35 || op === 36 || op === 37 || op === 38 || op === 39 || op === 40;
            const b = needsB ? emitFloat(src, ['Value_001'], 0, 1) : '0.0';
            const needsC = op === 34 || op === 35 || op === 36 || op === 38 || op === 39;
            const c = needsC ? emitFloat(src, ['Value_002'], 0, 2) : '0.0';
            let expr: string;
            switch (op) {
              case 0: expr = `((${a}) + (${b}))`; break; // ADD
              case 1: expr = `((${a}) - (${b}))`; break; // SUBTRACT
              case 2: expr = `((${a}) * (${b}))`; break; // MULTIPLY
              case 3: expr = `bwSafeDiv(${a}, ${b})`; break; // DIVIDE
              case 4: expr = `sin(${a})`; break; // SINE
              case 5: expr = `cos(${a})`; break; // COSINE
              case 6: expr = `tan(${a})`; break; // TANGENT
              case 7: expr = `asin(clamp(${a}, -1.0, 1.0))`; break; // ARCSINE
              case 8: expr = `acos(clamp(${a}, -1.0, 1.0))`; break; // ARCCOSINE
              case 9: expr = `atan(${a})`; break; // ARCTANGENT
              case 10: expr = `pow(max(${a}, 0.0), ${b})`; break; // POWER
              case 11: expr = `bwSafeDiv(log(max(${a}, 1e-6)), log(max(${b}, 1e-6)))`; break; // LOGARITHM
              case 12: expr = `min(${a}, ${b})`; break; // MINIMUM
              case 13: expr = `max(${a}, ${b})`; break; // MAXIMUM
              case 14: expr = `floor((${a}) + 0.5)`; break; // ROUND
              case 15: expr = `((${a}) < (${b}) ? 1.0 : 0.0)`; break; // LESS_THAN
              case 16: expr = `((${a}) > (${b}) ? 1.0 : 0.0)`; break; // GREATER_THAN
              case 17: expr = `mod(${a}, max(abs(${b}), 1e-6))`; break; // MODULO
              case 18: expr = `abs(${a})`; break; // ABSOLUTE
              case 19: expr = `atan(${a}, ${b})`; break; // ARCTAN2
              case 20: expr = `floor(${a})`; break; // FLOOR
              case 21: expr = `ceil(${a})`; break; // CEIL
              case 22: expr = `fract(${a})`; break; // FRACTION
              case 23: expr = `sqrt(max(${a}, 0.0))`; break; // SQRT
              case 24: expr = `inversesqrt(max(${a}, 1e-6))`; break; // INV_SQRT
              case 25: expr = `sign(${a})`; break; // SIGN
              case 26: expr = `exp(clamp(${a}, -20.0, 20.0))`; break; // EXPONENT
              case 27: expr = `((${a}) * 0.0174532925)`; break; // RADIANS
              case 28: expr = `((${a}) * 57.2957795)`; break; // DEGREES
              case 29: expr = `((exp(clamp(${a}, -10.0, 10.0)) - exp(clamp(-(${a}), -10.0, 10.0))) * 0.5)`; break; // SINH
              case 30: expr = `((exp(clamp(${a}, -10.0, 10.0)) + exp(clamp(-(${a}), -10.0, 10.0))) * 0.5)`; break; // COSH
              case 31: expr = `((exp(clamp(2.0 * (${a}), -10.0, 10.0)) - 1.0) / (exp(clamp(2.0 * (${a}), -10.0, 10.0)) + 1.0))`; break; // TANH
              case 32: expr = `((${a}) - fract(${a}))`; break; // TRUNC
              case 33: expr = `(floor(bwSafeDiv(${a}, max(abs(${b}), 1e-6))) * (${b}))`; break; // SNAP
              case 34: expr = `bwWrap1(${a}, ${b}, ${c})`; break; // WRAP
              case 35: expr = `(abs((${a}) - (${b})) <= max(abs(${c}), 1e-5) ? 1.0 : 0.0)`; break; // COMPARE
              case 36: expr = `((${a}) * (${b}) + (${c}))`; break; // MULTIPLY_ADD
              case 37: expr = `(abs(mod((${a}) + abs(${b}), max(2.0 * abs(${b}), 1e-6)) - abs(${b})))`; break; // PINGPONG
              case 38: expr = `bwSmoothMin(${a}, ${b}, ${c})`; break; // SMOOTH_MIN
              case 39: expr = `bwSmoothMax(${a}, ${b}, ${c})`; break; // SMOOTH_MAX
              case 40: expr = `((${a}) - floor(bwSafeDiv(${a}, max(abs(${b}), 1e-6))) * (${b}))`; break; // FLOORED_MODULO
              default: expr = `(${a})`; break;
            }
            return src.custom2 !== 0 ? `clamp(${expr}, 0.0, 1.0)` : expr;
          }
          case 'ShaderNodeValToRGB':
          case 'ShaderNodeMixRGB':
          case 'ShaderNodeCombineRGB':
          case 'ShaderNodeCombineColor':
          case 'ShaderNodeCombineHSV':
          case 'ShaderNodeGamma':
          case 'ShaderNodeRGBCurve':
          case 'ShaderNodeInvert':
          case 'ShaderNodeHueSaturation':
          case 'ShaderNodeBrightContrast': {
            const col = emitNodeColor(src, fromSocket, [fallback, fallback, fallback]);
            return `dot(${col}, vec3(0.2126, 0.7152, 0.0722))`;
          }
          default:
            return fLit(fallback);
        }
      },
      fLit(fallback),
    );
  };

  const emitColor = (
    node: ProceduralNodeIR,
    names: string[],
    fallback: [number, number, number] = [0.8, 0.8, 0.8],
    indexFallback = -1,
  ): string => {
    const { sock, link } = getInput(node, names, indexFallback);
    if (!link) {
      if (Array.isArray(sock?.defaultValue) && sock.defaultValue.length >= 3) {
        return v3Lit(sock.defaultValue[0], sock.defaultValue[1], sock.defaultValue[2]);
      }
      if (typeof sock?.defaultValue === 'number') {
        return `vec3(${fLit(sock.defaultValue)})`;
      }
      return v3Lit(fallback[0], fallback[1], fallback[2]);
    }
    const res = resolveLink(link);
    if (!res) return v3Lit(fallback[0], fallback[1], fallback[2]);
    return emitNodeColor(res.src, res.fromSocket, fallback);
  };

  const emitNodeColor = (
    src: ProceduralNodeIR,
    fromSocket: string,
    fallback: [number, number, number],
  ): string => {
    const cacheKey = `C:${src.id}:${fromSocket}`;
    return memoize(
      cacheKey,
      'vec3',
      () => {
        if (src.muted) {
          const bypass =
            src.inputs.find((s) => s.type === 'rgba' || s.name === 'Color' || s.name === 'Color1' || s.name === 'A') ??
            src.inputs[0];
          if (bypass) return emitColor(src, [bypass.identifier, bypass.name], fallback);
        }
        switch (src.idname) {
          case 'ShaderNodeRGB': {
            const def = src.outputs[0]?.defaultValue;
            if (Array.isArray(def) && def.length >= 3) return v3Lit(def[0], def[1], def[2]);
            return v3Lit(fallback[0], fallback[1], fallback[2]);
          }
          case 'ShaderNodeTexImage': {
            const coord = emitTexCoord(src, BLENDER_UV3);
            const sample = emitSampleTex4(src.imageId, coord);
            if (!sample) return v3Lit(fallback[0], fallback[1], fallback[2]);
            return `${sample}.rgb`;
          }
          case 'ShaderNodeVectorMath':
          case 'ShaderNodeCombineXYZ':
          case 'ShaderNodeCombineRGB':
          case 'ShaderNodeCombineColor':
          case 'ShaderNodeCombineHSV':
            return emitNodeVec(src, fromSocket);
          case 'ShaderNodeVertexColor':
            return emitAttributeVec3(src.attributeName);
          case 'ShaderNodeRGBCurve': {
            const baseCol = emitColor(src, ['Color'], fallback, 1);
            if (src.muted || !src.rgbCurves || src.rgbCurves.length < 4) return baseCol;
            const fac = emitFloat(src, ['Fac', 'Factor'], 1.0, 0);
            const cVar = memoize(`RGBC_IN:${src.id}`, 'vec3', () => baseCol, baseCol);
            const comb = src.rgbCurves[3];
            const cR = comb && comb.length >= 2 ? emitCurve1D(`(${cVar}).r`, comb) : `(${cVar}).r`;
            const cG = comb && comb.length >= 2 ? emitCurve1D(`(${cVar}).g`, comb) : `(${cVar}).g`;
            const cB = comb && comb.length >= 2 ? emitCurve1D(`(${cVar}).b`, comb) : `(${cVar}).b`;
            const rOut = src.rgbCurves[0] && src.rgbCurves[0].length >= 2 ? emitCurve1D(cR, src.rgbCurves[0]) : cR;
            const gOut = src.rgbCurves[1] && src.rgbCurves[1].length >= 2 ? emitCurve1D(cG, src.rgbCurves[1]) : cG;
            const bOut = src.rgbCurves[2] && src.rgbCurves[2].length >= 2 ? emitCurve1D(cB, src.rgbCurves[2]) : cB;
            const mapped = `vec3(${rOut}, ${gOut}, ${bOut})`;
            return `mix(${cVar}, ${mapped}, clamp(${fac}, 0.0, 1.0))`;
          }
          case 'ShaderNodeAmbientOcclusion':
            return emitColor(src, ['Color'], [1, 1, 1], 0);
          case 'ShaderNodeGamma': {
            const c = emitColor(src, ['Color'], fallback, 0);
            const g = emitFloat(src, ['Gamma'], 1.0, 1);
            return `pow(max(${c}, vec3(0.0)), vec3(max(${g}, 0.01)))`;
          }
          case 'ShaderNodeInvert': {
            const fac = emitFloat(src, ['Fac'], 1.0, 0);
            const c = emitColor(src, ['Color'], fallback, 1);
            return `mix(${c}, vec3(1.0) - (${c}), clamp(${fac}, 0.0, 1.0))`;
          }
          case 'ShaderNodeValToRGB': {
            const fac = emitFloat(src, ['Fac'], 0.5, 0);
            const stops = src.colorRamp?.stops ?? [];
            if (stops.length === 0) return `vec3(${fac})`;
            let expr = v3Lit(stops[0].color[0], stops[0].color[1], stops[0].color[2]);
            for (let i = 1; i < stops.length; i++) {
              const p0 = stops[i - 1].position;
              const p1 = Math.max(p0 + 1e-5, stops[i].position);
              const c1 = v3Lit(stops[i].color[0], stops[i].color[1], stops[i].color[2]);
              expr = `mix(${expr}, ${c1}, smoothstep(${fLit(p0)}, ${fLit(p1)}, ${fac}))`;
            }
            return expr;
          }
          case 'ShaderNodeMixRGB':
          case 'ShaderNodeMix': {
            const fac = emitFloat(src, ['Factor_Float', 'Factor', 'Fac'], 0.5, 0);
            const isModernColor =
              src.idname === 'ShaderNodeMix' &&
              (src.mixDataType === 6 || src.mixDataType === 2 || src.inputs.some((s) => s.identifier === 'A_Color'));
            const c1 = isModernColor
              ? emitColor(src, ['A_Color', 'A', 'Color1'], [0, 0, 0], 6)
              : emitColor(src, ['Color1', 'A'], [0, 0, 0], 1);
            const c2 = isModernColor
              ? emitColor(src, ['B_Color', 'B', 'Color2'], [1, 1, 1], 7)
              : emitColor(src, ['Color2', 'B'], [1, 1, 1], 2);
            const bt = src.idname === 'ShaderNodeMix' ? (src.mixBlendType ?? 0) : src.custom1;
            const out = `bwBlendColor(${c1}, ${c2}, ${fac}, ${bt})`;
            return src.mixClampResult || (src.idname === 'ShaderNodeMixRGB' && src.custom2 !== 0)
              ? `clamp(${out}, vec3(0.0), vec3(1.0))`
              : out;
          }
          case 'ShaderNodeAttribute':
            return emitNodeVec(src, fromSocket);
          case 'ShaderNodeHueSaturation': {
            const c = emitColor(src, ['Color'], fallback, 4);
            const h = emitFloat(src, ['Hue'], 0.5, 0);
            const s = emitFloat(src, ['Saturation'], 1.0, 1);
            const v = emitFloat(src, ['Value'], 1.0, 2);
            const f = emitFloat(src, ['Fac'], 1.0, 3);
            const hsv = memoize(`HS_HSV:${src.id}`, 'vec3', () => `bwRgbToHsv(${c})`, 'vec3(0.0)');
            return `max(mix(${c}, bwHsvToRgb(vec3(fract((${hsv}).x + (${h}) + 0.5), clamp((${hsv}).y * (${s}), 0.0, 1.0), (${hsv}).z * (${v}))), clamp(${f}, 0.0, 1.0)), vec3(0.0))`;
          }
          case 'ShaderNodeBrightContrast': {
            const c = emitColor(src, ['Color'], fallback, 0);
            const br = emitFloat(src, ['Bright'], 0.0, 1);
            const ct = emitFloat(src, ['Contrast'], 0.0, 2);
            return `max(((${c}) - 0.5) * (1.0 + (${ct})) + 0.5 + (${br}), vec3(0.0))`;
          }
          case 'ShaderNodeTexChecker': {
            const fac = emitNodeFloat(src, 'Fac', 0.5);
            const c1 = emitColor(src, ['Color1'], [0.8, 0.8, 0.8], 1);
            const c2 = emitColor(src, ['Color2'], [0.2, 0.2, 0.2], 2);
            return `mix(${c1}, ${c2}, step(0.5, ${fac}))`;
          }
          case 'ShaderNodeTexWhiteNoise': {
            const c = emitTexCoord(src, BLENDER_GENERATED_POS);
            if (src.custom1 === 1) {
              const w = emitFloat(src, ['W'], 0.0, 1);
              return `bwHash3v(vec3(${w}, 0.37, 0.71))`;
            }
            return `bwHash3v(${c})`;
          }
          case 'ShaderNodeHairInfo':
          case 'ShaderNodeTexNoise':
          case 'ShaderNodeTexVoronoi':
          case 'ShaderNodeTexWave':
          case 'ShaderNodeTexGradient':
          case 'ShaderNodeLayerWeight':
          case 'ShaderNodeFresnel':
          case 'ShaderNodeSeparateXYZ':
          case 'ShaderNodeSeparateRGB':
          case 'ShaderNodeSeparateColor':
          case 'ShaderNodeSeparateHSV':
          case 'ShaderNodeRGBToBW':
          case 'ShaderNodeLightPath':
          case 'ShaderNodeMath':
          case 'ShaderNodeMapRange':
          case 'ShaderNodeClamp':
          case 'ShaderNodeValue': {
            const f = emitNodeFloat(src, fromSocket, 0.5);
            return `vec3(${f})`;
          }
          case 'ShaderNodeObjectInfo':
          case 'ShaderNodeNewGeometry':
            if (matchSocketName(src, fromSocket, 'Random') || matchSocketName(src, fromSocket, 'Backfacing') || matchSocketName(src, fromSocket, 'Pointiness')) {
              return `vec3(${emitNodeFloat(src, fromSocket, 0.5)})`;
            }
            return emitNodeVec(src, fromSocket);
          default:
            return v3Lit(fallback[0], fallback[1], fallback[2]);
        }
      },
      v3Lit(fallback[0], fallback[1], fallback[2]),
    );
  };

  // Recursive Blender Shader closure evaluator
  const evalShader = (node: ProceduralNodeIR, seen = new Set<string>()): ShaderEvalResult => {
    if (seen.has(node.id)) {
      return {
        albedo: 'vec3(0.8)',
        emissive: 'vec3(0.0)',
        roughness: '0.5',
        metallic: '0.0',
        alpha: '1.0',
        hasAlpha: false,
        isEmissiveOnly: false,
      };
    }
    seen.add(node.id);

    if (node.idname === 'ShaderNodeBsdfPrincipled') {
      const alphaIn = getInput(node, ['Alpha'], 4);
      const alphaDefault = typeof alphaIn.sock?.defaultValue === 'number' ? alphaIn.sock.defaultValue : 1.0;
      const hasAlpha = Boolean(alphaIn.link) || alphaDefault < 0.999;
      const emisStrIn = getInput(node, ['Emission Strength']);
      const emisStrDefault = typeof emisStrIn.sock?.defaultValue === 'number' ? emisStrIn.sock.defaultValue : 0.0;
      const hasEmis =
        Boolean(getInput(node, ['Emission Color', 'Emission']).link) ||
        Boolean(emisStrIn.link) ||
        emisStrDefault > 1e-4;

      const albedo = emitColor(
        node,
        ['Base Color'],
        [material.color.r, material.color.g, material.color.b],
        0,
      );
      const roughness = `clamp(${emitFloat(node, ['Roughness'], material.roughness, 2)}, 0.04, 1.0)`;
      const metallic = `clamp(${emitFloat(node, ['Metallic'], material.metalness, 1)}, 0.0, 1.0)`;
      const alpha = hasAlpha ? `clamp(${emitFloat(node, ['Alpha'], 1.0, 4)}, 0.0, 1.0)` : '1.0';
      const emisColor = emitColor(node, ['Emission Color', 'Emission'], [0, 0, 0]);
      const emisStr = emitFloat(node, ['Emission Strength'], 0.0);
      const emissive = hasEmis ? `((${emisColor}) * max(${emisStr}, 0.0))` : 'vec3(0.0)';
      return { albedo, emissive, roughness, metallic, alpha, hasAlpha, isEmissiveOnly: false };
    }

    if (node.idname === 'ShaderNodeEmission') {
      const col = emitColor(node, ['Color'], [1, 1, 1], 0);
      const str = emitFloat(node, ['Strength'], 1.0, 1);
      return {
        albedo: 'vec3(0.0)',
        emissive: `((${col}) * max(${str}, 0.0))`,
        roughness: '1.0',
        metallic: '0.0',
        alpha: '1.0',
        hasAlpha: false,
        isEmissiveOnly: true,
      };
    }

    if (node.idname === 'ShaderNodeBsdfTransparent') {
      return {
        albedo: 'vec3(0.0)',
        emissive: 'vec3(0.0)',
        roughness: '1.0',
        metallic: '0.0',
        alpha: '0.0',
        hasAlpha: true,
        isEmissiveOnly: false,
      };
    }

    if (node.idname === 'ShaderNodeEeveeSpecular') {
      const transpLink = getInput(node, ['Transparency'], 4).link;
      const transpExpr = emitFloat(node, ['Transparency'], 0.0, 4);
      const hasTransp = Boolean(transpLink) || (typeof getInput(node, ['Transparency'], 4).sock?.defaultValue === 'number' && (getInput(node, ['Transparency'], 4).sock!.defaultValue as number) > 0.001);
      return {
        albedo: emitColor(node, ['Base Color'], [0.8, 0.8, 0.8], 0),
        emissive: emitColor(node, ['Emissive Color'], [0, 0, 0], 3),
        roughness: `clamp(${emitFloat(node, ['Roughness'], 0.2, 2)}, 0.04, 1.0)`,
        metallic: '0.0',
        alpha: hasTransp ? `clamp(1.0 - (${transpExpr}), 0.0, 1.0)` : '1.0',
        hasAlpha: hasTransp,
        isEmissiveOnly: false,
      };
    }

    if (node.idname === 'ShaderNodeBsdfDiffuse') {
      return {
        albedo: emitColor(node, ['Color'], [0.8, 0.8, 0.8], 0),
        emissive: 'vec3(0.0)',
        roughness: `clamp(${emitFloat(node, ['Roughness'], 0.85, 1)}, 0.04, 1.0)`,
        metallic: '0.0',
        alpha: '1.0',
        hasAlpha: false,
        isEmissiveOnly: false,
      };
    }

    if (node.idname === 'ShaderNodeBsdfTranslucent') {
      const c = emitColor(node, ['Color'], [0.55, 0.72, 0.25], 0);
      return {
        albedo: `((${c}) * 1.08)`,
        emissive: `((${c}) * 0.10)`,
        roughness: '0.72',
        metallic: '0.0',
        alpha: '1.0',
        hasAlpha: false,
        isEmissiveOnly: false,
      };
    }

    if (node.idname === 'ShaderNodeSubsurfaceScattering') {
      const c = emitColor(node, ['Color'], [0.8, 0.75, 0.7], 0);
      return {
        albedo: c,
        emissive: `((${c}) * 0.05)`,
        roughness: '0.65',
        metallic: '0.0',
        alpha: '1.0',
        hasAlpha: false,
        isEmissiveOnly: false,
      };
    }

    if (node.idname === 'ShaderNodeBsdfGlossy' || node.idname === 'ShaderNodeBsdfAnisotropic') {
      return {
        albedo: emitColor(node, ['Color'], [0.9, 0.9, 0.9], 0),
        emissive: 'vec3(0.0)',
        roughness: `clamp(${emitFloat(node, ['Roughness'], 0.15, 1)}, 0.04, 1.0)`,
        metallic: '0.35',
        alpha: '1.0',
        hasAlpha: false,
        isEmissiveOnly: false,
      };
    }

    if (node.idname === 'ShaderNodeBsdfGlass' || node.idname === 'ShaderNodeBsdfRefraction') {
      usesGlassSpecAlpha = true;
      const fresnelAlpha =
        'clamp(0.04 + 0.44 * pow(1.0 - clamp(abs(dot(normalize(vBlendWorldNormal), normalize(cameraPosition - vBlendWorldPos))), 0.0, 1.0), 3.0), 0.04, 0.52)';
      return {
        albedo: emitColor(node, ['Color'], [0.95, 0.98, 1.0], 0),
        emissive: 'vec3(0.0)',
        roughness: `clamp(${emitFloat(node, ['Roughness'], 0.04, 1)}, 0.02, 0.35)`,
        metallic: '0.0',
        alpha: fresnelAlpha,
        hasAlpha: true,
        isEmissiveOnly: false,
      };
    }

    if (node.idname === 'ShaderNodeBsdfHairPrincipled') {
      usesBackfacing = true; // Ensure DoubleSide rendering for 3D hair ribbons
      customFloatAttrNames.add('hair_intercept');
      const param = node.custom1; // 0=Direct Coloring, 1=Melanin Concentration, 2=Absorption Coefficient
      let baseCol: string;
      if (param === 1) {
        const mel = emitFloat(node, ['Melanin'], 0.5, 1);
        const red = emitFloat(node, ['Melanin Redness'], 0.5, 2);
        const tint = emitColor(node, ['Tint'], [1, 1, 1], 3);
        baseCol = `(exp(-(${mel}) * (${mel}) * 2.2 * mix(vec3(0.419, 0.697, 1.37), vec3(0.187, 0.400, 1.05), clamp(${red}, 0.0, 1.0))) * (${tint}))`;
      } else if (param === 2) {
        const absCoeff = emitColor(node, ['Absorption Coefficient'], [0.25, 0.52, 1.0], 4);
        baseCol = `exp(-max(${absCoeff}, vec3(0.0)))`;
      } else {
        baseCol = emitColor(node, ['Color'], [0.45, 0.30, 0.16], 0);
      }
      const rough = `clamp(${emitFloat(node, ['Roughness'], 0.38, 6)}, 0.14, 0.92)`;
      // Soft Chiang-2016 multi-scatter tone compression + root-to-tip AO + neutral grazing R-lobe sheen
      const hairCol = memoize(
        `HAIR_COL:${node.id}`,
        'vec3',
        () => `max(${baseCol}, vec3(0.0))`,
        'vec3(0.35, 0.24, 0.14)',
      );
      const softCol = `(${hairCol} / (vec3(1.0) + ${hairCol} * 0.35))`;
      const rootAo = '(0.76 + 0.32 * clamp(vBlendAttr_hair_intercept, 0.0, 1.0))';
      const rim =
        'pow(1.0 - clamp(abs(dot(normalize(vBlendWorldNormal), normalize(cameraPosition - vBlendWorldPos))), 0.0, 1.0), 2.4)';
      return {
        albedo: `((${softCol}) * ${rootAo})`,
        emissive: `((${softCol}) * (0.04 + 0.08 * ${rim} * (0.4 + 0.6 * clamp(vBlendAttr_hair_intercept, 0.0, 1.0))) + vec3(0.025, 0.023, 0.020) * ${rim})`,
        roughness: rough,
        metallic: '0.0',
        alpha: '1.0',
        hasAlpha: false,
        isEmissiveOnly: false,
      };
    }

    if (node.idname === 'ShaderNodeMixShader') {
      const facInput = getInput(node, ['Fac', 'Factor'], 0);
      const fac = memoize(
        `MS_FAC:${node.id}`,
        'float',
        () => `clamp(${emitFloat(node, ['Fac', 'Factor'], 0.5, 0)}, 0.0, 1.0)`,
        '0.5',
      );
      const s1Link = resolveLink(getInput(node, ['Shader'], 1).link);
      const s2Link = resolveLink(getInput(node, ['Shader_001'], 2).link);
      const r1 = s1Link
        ? evalShader(s1Link.src, new Set(seen))
        : { albedo: 'vec3(0.0)', emissive: 'vec3(0.0)', roughness: '0.5', metallic: '0.0', alpha: '1.0', hasAlpha: false, isEmissiveOnly: false };
      const r2 = s2Link
        ? evalShader(s2Link.src, new Set(seen))
        : { albedo: 'vec3(0.0)', emissive: 'vec3(0.0)', roughness: '0.5', metallic: '0.0', alpha: '1.0', hasAlpha: false, isEmissiveOnly: false };

      // Avoid double-multiplying by `fac` when mixing Transparent BSDF with Emission/Principled:
      // WebGL NormalBlending already multiplies outgoing RGB by `gl_FragColor.a` once!
      const is1Transp = s1Link?.src.idname === 'ShaderNodeBsdfTransparent';
      const is2Transp = s2Link?.src.idname === 'ShaderNodeBsdfTransparent';
      const constFac =
        !facInput.link && typeof facInput.sock?.defaultValue === 'number'
          ? facInput.sock.defaultValue
          : null;
      if (is1Transp && !is2Transp) {
        if (constFac !== null && constFac >= 0.45 && !r2.hasAlpha) {
          return {
            albedo: r2.albedo,
            emissive: r2.emissive,
            roughness: r2.roughness,
            metallic: r2.metallic,
            alpha: '1.0',
            hasAlpha: false,
            isEmissiveOnly: r2.isEmissiveOnly,
          };
        }
        return {
          albedo: r2.albedo,
          emissive: r2.emissive,
          roughness: r2.roughness,
          metallic: r2.metallic,
          alpha: `((${r2.alpha}) * (${fac}))`,
          hasAlpha: true,
          isEmissiveOnly: r2.isEmissiveOnly,
        };
      }
      if (is2Transp && !is1Transp) {
        // Foliage / moss shaders often mix Diffuse+Translucent with Transparent at constant 0.5
        // to simulate soft light pass-through in Cycles; keep depthWrite/opaque in WebGL so
        // thousands of overlapping moss blades never suffer transparent sorting artifacts!
        if (constFac !== null && constFac <= 0.55 && !r1.hasAlpha) {
          return {
            albedo: r1.albedo,
            emissive: r1.emissive,
            roughness: r1.roughness,
            metallic: r1.metallic,
            alpha: '1.0',
            hasAlpha: false,
            isEmissiveOnly: r1.isEmissiveOnly,
          };
        }
        return {
          albedo: r1.albedo,
          emissive: r1.emissive,
          roughness: r1.roughness,
          metallic: r1.metallic,
          alpha: `((${r1.alpha}) * (1.0 - (${fac})))`,
          hasAlpha: true,
          isEmissiveOnly: r1.isEmissiveOnly,
        };
      }

      // Cycles dielectric specular coat pattern: MixShader(Diffuse/Translucent/SSS, Glossy, Fresnel).
      // Keep the base dielectric albedo saturated instead of washing it out toward white diffuse!
      const is1Glossy =
        s1Link?.src.idname === 'ShaderNodeBsdfGlossy' ||
        s1Link?.src.idname === 'ShaderNodeBsdfAnisotropic';
      const is2Glossy =
        s2Link?.src.idname === 'ShaderNodeBsdfGlossy' ||
        s2Link?.src.idname === 'ShaderNodeBsdfAnisotropic';
      if (is2Glossy && !is1Glossy && !r1.isEmissiveOnly) {
        return {
          albedo: `mix(${r1.albedo}, ${r2.albedo}, (${fac}) * 0.08)`,
          emissive: r1.emissive,
          roughness: `mix(${r1.roughness}, ${r2.roughness}, (${fac}) * 0.65)`,
          metallic: r1.metallic,
          alpha: r1.alpha,
          hasAlpha: r1.hasAlpha,
          isEmissiveOnly: false,
        };
      }
      if (is1Glossy && !is2Glossy && !r2.isEmissiveOnly) {
        return {
          albedo: `mix(${r2.albedo}, ${r1.albedo}, (1.0 - (${fac})) * 0.08)`,
          emissive: r2.emissive,
          roughness: `mix(${r2.roughness}, ${r1.roughness}, (1.0 - (${fac})) * 0.65)`,
          metallic: r2.metallic,
          alpha: r2.alpha,
          hasAlpha: r2.hasAlpha,
          isEmissiveOnly: false,
        };
      }

      return {
        albedo: `mix(${r1.albedo}, ${r2.albedo}, ${fac})`,
        emissive: `mix(${r1.emissive}, ${r2.emissive}, ${fac})`,
        roughness: `mix(${r1.roughness}, ${r2.roughness}, ${fac})`,
        metallic: `mix(${r1.metallic}, ${r2.metallic}, ${fac})`,
        alpha: `mix(${r1.alpha}, ${r2.alpha}, ${fac})`,
        hasAlpha: r1.hasAlpha || r2.hasAlpha,
        isEmissiveOnly: r1.isEmissiveOnly && r2.isEmissiveOnly,
      };
    }

    if (node.idname === 'ShaderNodeAddShader') {
      const s1Link = resolveLink(getInput(node, ['Shader'], 0).link);
      const s2Link = resolveLink(getInput(node, ['Shader_001'], 1).link);
      const r1 = s1Link
        ? evalShader(s1Link.src, new Set(seen))
        : { albedo: 'vec3(0.0)', emissive: 'vec3(0.0)', roughness: '0.5', metallic: '0.0', alpha: '1.0', hasAlpha: false, isEmissiveOnly: false };
      const r2 = s2Link
        ? evalShader(s2Link.src, new Set(seen))
        : { albedo: 'vec3(0.0)', emissive: 'vec3(0.0)', roughness: '0.5', metallic: '0.0', alpha: '1.0', hasAlpha: false, isEmissiveOnly: false };
      return {
        albedo: `((${r1.albedo}) + (${r2.albedo}))`,
        emissive: `((${r1.emissive}) + (${r2.emissive}))`,
        roughness: r1.roughness,
        metallic: r1.metallic,
        alpha: `max(${r1.alpha}, ${r2.alpha})`,
        hasAlpha: r1.hasAlpha && r2.hasAlpha,
        isEmissiveOnly: r1.isEmissiveOnly && r2.isEmissiveOnly,
      };
    }

    return {
      albedo: v3Lit(material.color.r, material.color.g, material.color.b),
      emissive: 'vec3(0.0)',
      roughness: fLit(material.roughness),
      metallic: fLit(material.metalness),
      alpha: '1.0',
      hasAlpha: false,
      isEmissiveOnly: false,
    };
  };

  // Start from Material Output -> Surface
  const outputNode =
    (ir.outputNodeId ? nodeMap.get(ir.outputNodeId) : undefined) ??
    ir.nodes.find((n) => n.idname === 'ShaderNodeOutputMaterial');
  const surfaceLink = outputNode ? resolveLink(getInput(outputNode, ['Surface'], 0).link) : null;

  let albedoExpr: string | null = null;
  let emisExpr: string | null = null;
  let roughExpr: string | null = null;
  let metExpr: string | null = null;
  let alphaExpr: string | null = null;
  let hasDynamicAlpha = false;
  let isEmissiveOnly = false;

  if (surfaceLink) {
    const src = surfaceLink.src;
    if (src.idname === 'ShaderNodeBsdfPrincipled') {
      if (getInput(src, ['Base Color'], 0).link) {
        albedoExpr = emitColor(src, ['Base Color'], [0.8, 0.8, 0.8], 0);
      }
      if (getInput(src, ['Roughness'], 2).link) {
        roughExpr = `clamp(${emitFloat(src, ['Roughness'], material.roughness, 2)}, 0.04, 1.0)`;
      }
      if (getInput(src, ['Metallic'], 1).link) {
        metExpr = `clamp(${emitFloat(src, ['Metallic'], material.metalness, 1)}, 0.0, 1.0)`;
      }
      if (getInput(src, ['Alpha'], 4).link) {
        alphaExpr = `clamp(${emitFloat(src, ['Alpha'], 1.0, 4)}, 0.0, 1.0)`;
        hasDynamicAlpha = true;
      }
      if (getInput(src, ['Emission Color', 'Emission']).link || getInput(src, ['Emission Strength']).link) {
        const ec = emitColor(src, ['Emission Color', 'Emission'], [0, 0, 0]);
        const es = emitFloat(src, ['Emission Strength'], 1.0);
        emisExpr = `((${ec}) * max(${es}, 0.0))`;
      }
    } else {
      const res = evalShader(src);
      albedoExpr = res.albedo;
      emisExpr = res.emissive;
      roughExpr = res.roughness;
      metExpr = res.metallic;
      isEmissiveOnly = res.isEmissiveOnly;
      if (res.hasAlpha) {
        alphaExpr = res.alpha;
        hasDynamicAlpha = true;
      }
    }
  } else {
    const principled = ir.nodes.find((n) => n.idname === 'ShaderNodeBsdfPrincipled');
    if (!principled) return null;
    if (getInput(principled, ['Base Color'], 0).link) {
      albedoExpr = emitColor(principled, ['Base Color'], [0.8, 0.8, 0.8], 0);
    }
    if (getInput(principled, ['Roughness'], 2).link) {
      roughExpr = `clamp(${emitFloat(principled, ['Roughness'], material.roughness, 2)}, 0.04, 1.0)`;
    }
    if (getInput(principled, ['Metallic'], 1).link) {
      metExpr = `clamp(${emitFloat(principled, ['Metallic'], material.metalness, 1)}, 0.0, 1.0)`;
    }
  }

  if (!albedoExpr && !roughExpr && !metExpr && !emisExpr && !alphaExpr) {
    return null;
  }

  // Prevent Three.js standard maps from double-multiplying channels already evaluated in GLSL!
  if (albedoExpr && Object.keys(texUniforms).length > 0) {
    material.map = null;
  }
  if (roughExpr) material.roughnessMap = null;
  if (metExpr) material.metalnessMap = null;
  if (emisExpr) {
    material.emissiveMap = null;
    material.emissive.setRGB(1, 1, 1);
    material.emissiveIntensity = 1.0;
  }
  if (isEmissiveOnly || usesBackfacing || (hasDynamicAlpha && !usesGlassSpecAlpha)) {
    material.side = THREE.DoubleSide;
  }
  if (hasDynamicAlpha) {
    material.transparent = true;
    material.depthWrite = false;
    if (usesGlassSpecAlpha) {
      material.opacity = 1.0;
    }
  } else if (!(material instanceof THREE.MeshPhysicalMaterial && material.transmission > 0.01)) {
    material.transparent = false;
    material.depthWrite = true;
    material.opacity = 1.0;
  }

  const timeUniforms = {
    uBlendTime: { value: 0 },
    uBlendFrame: { value: 1 },
  };
  material.userData.plugblendUniforms = timeUniforms;

  const usesStretchAttr = ir.nodes.some((n) => n.idname === 'ShaderNodeAttribute');
  if (usesStretchAttr) {
    material.defines = { ...(material.defines ?? {}), USE_BLEND_ATTRS: 1 };
  }
  if (usesDefaultVertexColor) {
    material.vertexColors = true;
  }

  const customAttrList = Array.from(customFloatAttrNames).sort();
  const customVec3List = Array.from(customVec3AttrNames).sort();
  const vertCustomAttrDecls = [
    ...customAttrList.map((k) => `attribute float aBlendAttr_${k};\nvarying float vBlendAttr_${k};`),
    ...customVec3List.map((k) => `attribute vec3 aBlendAttrV_${k};\nvarying vec3 vBlendAttrV_${k};`),
  ].join('\n');
  const vertCustomAttrAssigns = [
    ...customAttrList.map((k) => `vBlendAttr_${k} = aBlendAttr_${k};`),
    ...customVec3List.map((k) => `vBlendAttrV_${k} = aBlendAttrV_${k};`),
  ].join('\n');
  const fragCustomAttrDecls = [
    ...customAttrList.map((k) => `varying float vBlendAttr_${k};`),
    ...customVec3List.map((k) => `varying vec3 vBlendAttrV_${k};`),
  ].join('\n');

  const texDecl = Object.keys(texUniforms)
    .map((k) => `uniform sampler2D ${k};`)
    .join('\n');

  const ssaBlock = ssaDecls.length > 0 ? ssaDecls.join('\n') : '';

  const cacheKey = `plugblend_ssa_${ir.materialName}_${ir.nodes.length}_${ssaDecls.length}_${Object.keys(texUniforms).length}_${usesStretchAttr ? 1 : 0}_${usesGlassSpecAlpha ? 1 : 0}_${customAttrList.join('_')}_${customVec3List.join('_')}`;
  material.customProgramCacheKey = () => cacheKey;
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uBlendTime = timeUniforms.uBlendTime;
    shader.uniforms.uBlendFrame = timeUniforms.uBlendFrame;
    for (const [k, u] of Object.entries(texUniforms)) {
      shader.uniforms[k] = u;
    }

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
varying vec3 vBlendLocalPos;
varying vec3 vBlendWorldPos;
varying vec3 vBlendWorldNormal;
varying vec3 vBlendObjPos;
varying vec2 vBlendUv;
varying vec3 vBlendColor;
varying float vBlendStretch;
varying float vBlendGroup2;
varying float vBlendBorder;
#ifdef USE_BLEND_ATTRS
attribute float aBlendStretch;
attribute float aBlendGroup2;
attribute float aBlendBorder;
#endif
${vertCustomAttrDecls}`,
      )
      .replace(
        '#include <skinning_vertex>',
        `#include <skinning_vertex>
vBlendLocalPos = position;
vec4 bwWp = vec4(transformed, 1.0);
vec3 bwWn = objectNormal;
vec3 bwObjP = vec3(0.0);
#ifdef USE_INSTANCING
  bwWp = instanceMatrix * bwWp;
  bwWn = mat3(instanceMatrix) * bwWn;
  bwObjP = (modelMatrix * vec4(instanceMatrix[3].xyz, 1.0)).xyz;
#else
  bwObjP = modelMatrix[3].xyz;
#endif
bwWp = modelMatrix * bwWp;
vBlendWorldPos = bwWp.xyz;
vBlendWorldNormal = normalize(mat3(modelMatrix) * bwWn);
vBlendObjPos = bwObjP;
vBlendUv = uv;
#if defined(USE_COLOR) || defined(USE_COLOR_ALPHA)
vBlendColor = color.rgb;
#else
vBlendColor = vec3(1.0);
#endif
#ifdef USE_BLEND_ATTRS
vBlendStretch = aBlendStretch;
vBlendGroup2 = aBlendGroup2;
vBlendBorder = aBlendBorder;
#else
vBlendStretch = 0.0;
vBlendGroup2 = 1.0;
vBlendBorder = 0.0;
#endif
${vertCustomAttrAssigns}`,
      );

    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <common>',
      `#include <common>\n${texDecl}\n${fragCustomAttrDecls}\n${GLSL_HELPERS}`,
    );

    // Emit all SSA node variables ONCE inside color_fragment so every downstream channel reuses them!
    const colorInject = albedoExpr
      ? `#include <color_fragment>\n${ssaBlock}\ndiffuseColor.rgb = max(${albedoExpr}, vec3(0.0));`
      : `#include <color_fragment>\n${ssaBlock}`;
    shader.fragmentShader = shader.fragmentShader.replace('#include <color_fragment>', colorInject);

    if (alphaExpr) {
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <alphamap_fragment>',
        `#include <alphamap_fragment>\ndiffuseColor.a *= clamp(${alphaExpr}, 0.0, 1.0);`,
      );
    }
    if (usesGlassSpecAlpha) {
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <opaque_fragment>',
        `float bwGlassSpec = max(reflectedLight.directSpecular.r, max(reflectedLight.directSpecular.g, reflectedLight.directSpecular.b)) + dot(reflectedLight.indirectSpecular, vec3(0.333)) * 0.45;\ndiffuseColor.a = clamp(max(diffuseColor.a, bwGlassSpec), 0.04, 1.0);\n#include <opaque_fragment>`,
      );
    }
    if (roughExpr) {
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>\nroughnessFactor = clamp(${roughExpr}, 0.04, 1.0);`,
      );
    }
    if (metExpr) {
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <metalnessmap_fragment>',
        `#include <metalnessmap_fragment>\nmetalnessFactor = clamp(${metExpr}, 0.0, 1.0);`,
      );
    }
    if (emisExpr) {
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <emissivemap_fragment>',
        `#include <emissivemap_fragment>\ntotalEmissiveRadiance = max(${emisExpr}, vec3(0.0));`,
      );
    }
  };
  material.needsUpdate = true;

  return cacheKey;
}
