import type { ProceduralNodeIR, ProceduralShaderIR } from '../core/types.js';
import type * as THREE from 'three';

const GLSL_NOISE_HELPERS = /* glsl */ `
varying vec3 vBlendLocalPos;
varying vec3 vBlendWorldPos;
varying vec3 vBlendWorldNormal;

float bwHash3(vec3 p) {
  return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453123);
}

float bwValueNoise(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  vec3 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(
      mix(bwHash3(i + vec3(0,0,0)), bwHash3(i + vec3(1,0,0)), u.x),
      mix(bwHash3(i + vec3(0,1,0)), bwHash3(i + vec3(1,1,0)), u.x),
      u.y
    ),
    mix(
      mix(bwHash3(i + vec3(0,0,1)), bwHash3(i + vec3(1,0,1)), u.x),
      mix(bwHash3(i + vec3(0,1,1)), bwHash3(i + vec3(1,1,1)), u.x),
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
        vec3 o = vec3(
          bwHash3(n + g),
          bwHash3(n + g + vec3(17.0, 31.0, 11.0)),
          bwHash3(n + g + vec3(53.0, 7.0, 29.0))
        );
        vec3 r = g + o - f;
        md = min(md, dot(r, r));
      }
    }
  }
  return sqrt(md);
}
`;

function fLit(n: number): string {
  const s = Number.isFinite(n) ? n.toFixed(5) : '0.0';
  return s.includes('.') ? s : `${s}.0`;
}

/**
 * Compiles a `ProceduralShaderIR` into GLSL expressions injected into a Three.js
 * `MeshStandardMaterial` / `MeshPhysicalMaterial` via `onBeforeCompile` for WebGLRenderer.
 */
export function applyProceduralShaderToStandardMaterial(
  ir: ProceduralShaderIR,
  material: THREE.MeshStandardMaterial,
): string {
  const nodeMap = new Map<string, ProceduralNodeIR>(ir.nodes.map((n) => [n.id, n]));
  const linkByTo = new Map<string, { fromNode: string; fromSocket: string }>();
  for (const l of ir.links) {
    linkByTo.set(`${l.toNode}:${l.toSocket}`, { fromNode: l.fromNode, fromSocket: l.fromSocket });
  }

  const getInput = (node: ProceduralNodeIR, names: string[]) => {
    for (const nm of names) {
      const sock = node.inputs.find((s) => s.name === nm || s.identifier === nm);
      if (sock) {
        const link =
          linkByTo.get(`${node.id}:${sock.identifier}`) ??
          linkByTo.get(`${node.id}:${sock.name}`) ??
          null;
        return { sock, link };
      }
    }
    return { sock: null, link: null };
  };

  const emitVec = (node: ProceduralNodeIR, names: string[], depth = 0): string => {
    if (depth > 10) return 'vBlendLocalPos';
    const { sock, link } = getInput(node, names);
    if (!link) {
      if (Array.isArray(sock?.defaultValue) && sock.defaultValue.length >= 3) {
        return `vec3(${fLit(sock.defaultValue[0])}, ${fLit(sock.defaultValue[1])}, ${fLit(sock.defaultValue[2])})`;
      }
      return 'vBlendLocalPos';
    }
    const src = nodeMap.get(link.fromNode);
    if (!src) return 'vBlendLocalPos';
    if (src.idname === 'ShaderNodeTexCoord') {
      if (link.fromSocket === 'Normal') return 'normalize(vBlendWorldNormal)';
      return 'vBlendLocalPos';
    }
    if (src.idname === 'ShaderNodeMapping') {
      const v = emitVec(src, ['Vector'], depth + 1);
      const loc = src.texMapping
        ? `vec3(${fLit(src.texMapping.loc[0])}, ${fLit(src.texMapping.loc[1])}, ${fLit(src.texMapping.loc[2])})`
        : emitVec(src, ['Location'], depth + 1);
      const scl = src.texMapping
        ? `vec3(${fLit(src.texMapping.scale[0])}, ${fLit(src.texMapping.scale[1])}, ${fLit(src.texMapping.scale[2])})`
        : (() => {
            const s = getInput(src, ['Scale']);
            if (!s.link && Array.isArray(s.sock?.defaultValue) && s.sock.defaultValue.length >= 3) {
              return `vec3(${fLit(s.sock.defaultValue[0])}, ${fLit(s.sock.defaultValue[1])}, ${fLit(s.sock.defaultValue[2])})`;
            }
            return s.link ? emitVec(src, ['Scale'], depth + 1) : 'vec3(1.0)';
          })();
      return `((${v}) * (${scl}) + (${loc}))`;
    }
    return 'vBlendLocalPos';
  };

  const emitFloat = (node: ProceduralNodeIR, names: string[], fallback = 0, depth = 0): string => {
    if (depth > 10) return fLit(fallback);
    const { sock, link } = getInput(node, names);
    if (!link) {
      return fLit(typeof sock?.defaultValue === 'number' ? sock.defaultValue : fallback);
    }
    const src = nodeMap.get(link.fromNode);
    if (!src) return fLit(fallback);

    switch (src.idname) {
      case 'ShaderNodeTexNoise': {
        const c = emitVec(src, ['Vector'], depth + 1);
        const sc = emitFloat(src, ['Scale'], 5.0, depth + 1);
        return `bwFbmNoise((${c}) * (${sc}))`;
      }
      case 'ShaderNodeTexVoronoi': {
        const c = emitVec(src, ['Vector'], depth + 1);
        const sc = emitFloat(src, ['Scale'], 5.0, depth + 1);
        return `clamp(bwVoronoi((${c}) * (${sc})), 0.0, 1.0)`;
      }
      case 'ShaderNodeTexWave': {
        const c = emitVec(src, ['Vector'], depth + 1);
        const sc = emitFloat(src, ['Scale'], 5.0, depth + 1);
        return `(sin((${c}).x * (${sc}) * 6.2831853) * 0.5 + 0.5)`;
      }
      case 'ShaderNodeTexChecker': {
        const c = emitVec(src, ['Vector'], depth + 1);
        const sc = emitFloat(src, ['Scale'], 5.0, depth + 1);
        return `mod(dot(floor((${c}) * (${sc})), vec3(1.0)), 2.0)`;
      }
      case 'ShaderNodeTexGradient': {
        const c = emitVec(src, ['Vector'], depth + 1);
        return `clamp((${c}).x, 0.0, 1.0)`;
      }
      case 'ShaderNodeFresnel': {
        const ior = emitFloat(src, ['IOR'], 1.45, depth + 1);
        return `(pow(((${ior}) - 1.0) / ((${ior}) + 1.0), 2.0) + (1.0 - pow(((${ior}) - 1.0) / ((${ior}) + 1.0), 2.0)) * pow(1.0 - clamp(abs(dot(normalize(vBlendWorldNormal), normalize(cameraPosition - vBlendWorldPos))), 0.0, 1.0), 5.0))`;
      }
      case 'ShaderNodeMath': {
        const a = emitFloat(src, ['Value'], 0, depth + 1);
        const b = fLit(typeof src.inputs[1]?.defaultValue === 'number' ? src.inputs[1].defaultValue : 0);
        if (src.custom1 === 1) return `((${a}) - (${b}))`;
        if (src.custom1 === 2) return `((${a}) * (${b}))`;
        if (src.custom1 === 3) return `((${a}) / max(${b}, 0.00001))`;
        return `((${a}) + (${b}))`;
      }
      default:
        return fLit(fallback);
    }
  };

  const emitColor = (
    node: ProceduralNodeIR,
    names: string[],
    fallback: [number, number, number] = [0.8, 0.8, 0.8],
    depth = 0,
  ): string => {
    if (depth > 10) return `vec3(${fLit(fallback[0])}, ${fLit(fallback[1])}, ${fLit(fallback[2])})`;
    const { sock, link } = getInput(node, names);
    if (!link) {
      if (Array.isArray(sock?.defaultValue) && sock.defaultValue.length >= 3) {
        return `vec3(${fLit(sock.defaultValue[0])}, ${fLit(sock.defaultValue[1])}, ${fLit(sock.defaultValue[2])})`;
      }
      return `vec3(${fLit(fallback[0])}, ${fLit(fallback[1])}, ${fLit(fallback[2])})`;
    }
    const src = nodeMap.get(link.fromNode);
    if (!src) return `vec3(${fLit(fallback[0])}, ${fLit(fallback[1])}, ${fLit(fallback[2])})`;

    switch (src.idname) {
      case 'ShaderNodeValToRGB': {
        const fac = emitFloat(src, ['Fac'], 0.5, depth + 1);
        const stops = src.colorRamp?.stops ?? [];
        if (stops.length === 0) return `vec3(${fac})`;
        let expr = `vec3(${fLit(stops[0].color[0])}, ${fLit(stops[0].color[1])}, ${fLit(stops[0].color[2])})`;
        for (let i = 1; i < stops.length; i++) {
          const p0 = stops[i - 1].position;
          const p1 = Math.max(p0 + 1e-5, stops[i].position);
          const c1 = `vec3(${fLit(stops[i].color[0])}, ${fLit(stops[i].color[1])}, ${fLit(stops[i].color[2])})`;
          expr = `mix(${expr}, ${c1}, smoothstep(${fLit(p0)}, ${fLit(p1)}, ${fac}))`;
        }
        return expr;
      }
      case 'ShaderNodeMixRGB':
      case 'ShaderNodeMix': {
        const fac = emitFloat(src, ['Fac', 'Factor'], 0.5, depth + 1);
        const c1 = emitColor(src, ['Color1', 'A'], [0, 0, 0], depth + 1);
        const c2 = emitColor(src, ['Color2', 'B'], [1, 1, 1], depth + 1);
        if (src.custom1 === 2) return `mix(${c1}, (${c1}) * (${c2}), ${fac})`;
        return `mix(${c1}, ${c2}, ${fac})`;
      }
      case 'ShaderNodeTexChecker': {
        const c = emitVec(src, ['Vector'], depth + 1);
        const sc = emitFloat(src, ['Scale'], 5.0, depth + 1);
        const c1 = emitColor(src, ['Color1'], [0.8, 0.8, 0.8], depth + 1);
        const c2 = emitColor(src, ['Color2'], [0.2, 0.2, 0.2], depth + 1);
        return `mix(${c1}, ${c2}, mod(dot(floor((${c}) * (${sc})), vec3(1.0)), 2.0))`;
      }
      case 'ShaderNodeGamma': {
        const c = emitColor(src, ['Color'], fallback, depth + 1);
        const g = emitFloat(src, ['Gamma'], 1.0, depth + 1);
        return `pow(max(${c}, vec3(0.0)), vec3(${g}))`;
      }
      case 'ShaderNodeInvert': {
        const c = emitColor(src, ['Color'], fallback, depth + 1);
        const f = emitFloat(src, ['Fac'], 1.0, depth + 1);
        return `mix(${c}, vec3(1.0) - (${c}), ${f})`;
      }
      default: {
        const v = emitFloat(node, names, 0.5, depth);
        return `vec3(${v})`;
      }
    }
  };

  const outNode = ir.outputNodeId
    ? nodeMap.get(ir.outputNodeId)
    : ir.nodes.find((n) => n.idname === 'ShaderNodeOutputMaterial');
  const surfLink = outNode ? getInput(outNode, ['Surface']).link : null;
  const shaderNode = surfLink
    ? nodeMap.get(surfLink.fromNode)
    : ir.nodes.find((n) => n.idname === 'ShaderNodeBsdfPrincipled');

  if (!shaderNode) return '';

  let colorExpr: string | null = null;
  let roughExpr: string | null = null;
  let metalExpr: string | null = null;
  let emissiveExpr: string | null = null;

  if (shaderNode.idname === 'ShaderNodeBsdfPrincipled') {
    if (getInput(shaderNode, ['Base Color']).link) {
      colorExpr = emitColor(shaderNode, ['Base Color'], [0.8, 0.8, 0.8], 0);
    }
    if (getInput(shaderNode, ['Roughness']).link) {
      roughExpr = emitFloat(shaderNode, ['Roughness'], material.roughness, 0);
    }
    if (getInput(shaderNode, ['Metallic']).link) {
      metalExpr = emitFloat(shaderNode, ['Metallic'], material.metalness, 0);
    }
  } else if (shaderNode.idname === 'ShaderNodeEmission') {
    emissiveExpr = `(${emitColor(shaderNode, ['Color'], [1, 1, 1], 0)}) * (${emitFloat(shaderNode, ['Strength'], 1.0, 0)})`;
  }

  const fragmentPatch = [
    colorExpr ? `diffuseColor.rgb = ${colorExpr};` : '',
    roughExpr ? `roughnessFactor = clamp(${roughExpr}, 0.04, 1.0);` : '',
    metalExpr ? `metalnessFactor = clamp(${metalExpr}, 0.0, 1.0);` : '',
    emissiveExpr ? `totalEmissiveRadiance = ${emissiveExpr};` : '',
  ]
    .filter(Boolean)
    .join('\n');

  if (!fragmentPatch) return '';

  material.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
varying vec3 vBlendLocalPos;
varying vec3 vBlendWorldPos;
varying vec3 vBlendWorldNormal;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
vBlendLocalPos = position;
vec4 bwWp = modelMatrix * vec4(transformed, 1.0);
vBlendWorldPos = bwWp.xyz;
vBlendWorldNormal = normalize(mat3(modelMatrix) * objectNormal);`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>\n${GLSL_NOISE_HELPERS}`)
      .replace('#include <color_fragment>', `#include <color_fragment>\n${colorExpr ? `diffuseColor.rgb = ${colorExpr};` : ''}`)
      .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>\n${roughExpr ? `roughnessFactor = clamp(${roughExpr}, 0.04, 1.0);` : ''}`)
      .replace('#include <metalnessmap_fragment>', `#include <metalnessmap_fragment>\n${metalExpr ? `metalnessFactor = clamp(${metalExpr}, 0.0, 1.0);` : ''}`)
      .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>\n${emissiveExpr ? `totalEmissiveRadiance = ${emissiveExpr};` : ''}`);
  };
  material.customProgramCacheKey = () => `blend-web-proc-${ir.materialName}`;
  material.needsUpdate = true;

  return fragmentPatch;
}
