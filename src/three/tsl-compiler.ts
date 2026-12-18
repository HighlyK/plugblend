import type { ProceduralNodeIR, ProceduralShaderIR } from '../core/types.js';
import type * as THREE from 'three';

type TslFn = (...args: unknown[]) => unknown;
type TslApi = Record<string, TslFn>;

/**
 * Compiles a PlugBlend `ProceduralShaderIR` into a genuine Three.js TSL
 * `MeshPhysicalNodeMaterial` (`three/tsl` + `three/webgpu`) for WebGPURenderer / NodeMaterial pipelines.
 */
export async function compileProceduralShaderToTSL(
  ir: ProceduralShaderIR,
  fallbackStandard?: THREE.MeshStandardMaterial,
): Promise<THREE.Material> {
  const [tslModule, webgpuModule] = (await Promise.all([
    import('three/tsl'),
    import('three/webgpu'),
  ])) as unknown as [
    TslApi,
    { MeshPhysicalNodeMaterial: new () => THREE.Material & Record<string, unknown> },
  ];

  const {
    float,
    vec3,
    color,
    uv,
    positionLocal,
    normalWorld,
    cameraPosition,
    positionWorld,
    mix,
    sin,
    floor,
    fract,
    dot,
    pow,
    clamp,
    abs,
    min,
    max,
    smoothstep,
    add,
    sub,
    mul,
    div,
    mod,
    normalize,
    length,
    Fn,
  } = tslModule;

  const mat = new webgpuModule.MeshPhysicalNodeMaterial();
  mat.name = ir.materialName;
  if (fallbackStandard) {
    mat.side = fallbackStandard.side;
    mat.transparent = fallbackStandard.transparent;
    mat.opacity = fallbackStandard.opacity;
  }

  const nodeMap = new Map<string, ProceduralNodeIR>(ir.nodes.map((n) => [n.id, n]));
  const linkByTo = new Map<string, { fromNode: string; fromSocket: string }>();
  for (const l of ir.links) {
    linkByTo.set(`${l.toNode}:${l.toSocket}`, { fromNode: l.fromNode, fromSocket: l.fromSocket });
  }

  // Pure TSL 3D value noise helper
  const hash3 = Fn(([p]: [unknown]) => {
    const d = dot(p, vec3(127.1, 311.7, 74.7));
    return fract(mul(sin(d), float(43758.5453123)));
  }) as TslFn;

  const valueNoise3 = Fn(([p]: [unknown]) => {
    const i = floor(p);
    const f = fract(p);
    const u = mul(mul(f, f), sub(vec3(3.0, 3.0, 3.0), mul(f, float(2.0))));

    const n000 = hash3(i);
    const n100 = hash3(add(i, vec3(1, 0, 0)));
    const n010 = hash3(add(i, vec3(0, 1, 0)));
    const n110 = hash3(add(i, vec3(1, 1, 0)));
    const n001 = hash3(add(i, vec3(0, 0, 1)));
    const n101 = hash3(add(i, vec3(1, 0, 1)));
    const n011 = hash3(add(i, vec3(0, 1, 1)));
    const n111 = hash3(add(i, vec3(1, 1, 1)));

    const ux = (u as Record<string, unknown>).x;
    const uy = (u as Record<string, unknown>).y;
    const uz = (u as Record<string, unknown>).z;

    const nx00 = mix(n000, n100, ux);
    const nx10 = mix(n010, n110, ux);
    const nx01 = mix(n001, n101, ux);
    const nx11 = mix(n011, n111, ux);

    const nxy0 = mix(nx00, nx10, uy);
    const nxy1 = mix(nx01, nx11, uy);
    return mix(nxy0, nxy1, uz);
  }) as TslFn;

  const getInputLink = (node: ProceduralNodeIR, names: string[]) => {
    for (const nm of names) {
      const sock = node.inputs.find((s) => s.name === nm || s.identifier === nm);
      if (sock) {
        const lk = linkByTo.get(`${node.id}:${sock.identifier}`) ?? linkByTo.get(`${node.id}:${sock.name}`);
        if (lk) return { sock, link: lk };
        return { sock, link: null };
      }
    }
    return { sock: null, link: null };
  };

  const evalVec = (node: ProceduralNodeIR, names: string[], depth = 0): unknown => {
    if (depth > 12) return positionLocal;
    const { sock, link } = getInputLink(node, names);
    if (!link) {
      if (Array.isArray(sock?.defaultValue) && sock.defaultValue.length >= 3) {
        return vec3(sock.defaultValue[0], sock.defaultValue[1], sock.defaultValue[2]);
      }
      return positionLocal;
    }
    const src = nodeMap.get(link.fromNode);
    if (!src) return positionLocal;

    if (src.idname === 'ShaderNodeTexCoord') {
      if (link.fromSocket === 'UV') {
        const u = uv() as Record<string, unknown>;
        return vec3(u.x, u.y, float(0));
      }
      if (link.fromSocket === 'Normal') return normalWorld;
      return positionLocal;
    }
    if (src.idname === 'ShaderNodeMapping') {
      const base = evalVec(src, ['Vector'], depth + 1);
      const loc = src.texMapping
        ? vec3(...src.texMapping.loc)
        : evalVec(src, ['Location'], depth + 1);
      const scl = src.texMapping
        ? vec3(...src.texMapping.scale)
        : (() => {
            const s = getInputLink(src, ['Scale']);
            if (!s.link && Array.isArray(s.sock?.defaultValue)) {
              return vec3(s.sock.defaultValue[0], s.sock.defaultValue[1], s.sock.defaultValue[2]);
            }
            return s.link ? evalVec(src, ['Scale'], depth + 1) : vec3(1, 1, 1);
          })();
      return add(mul(base, scl), loc);
    }
    return positionLocal;
  };

  const evalFloat = (node: ProceduralNodeIR, names: string[], fallback = 0, depth = 0): unknown => {
    if (depth > 12) return float(fallback);
    const { sock, link } = getInputLink(node, names);
    if (!link) {
      return float(typeof sock?.defaultValue === 'number' ? sock.defaultValue : fallback);
    }
    const src = nodeMap.get(link.fromNode);
    if (!src) return float(fallback);

    switch (src.idname) {
      case 'ShaderNodeTexNoise': {
        const coord = evalVec(src, ['Vector'], depth + 1);
        const scale = evalFloat(src, ['Scale'], 5.0, depth + 1);
        const p1 = mul(coord, scale);
        const o1 = valueNoise3(p1);
        const o2 = valueNoise3(mul(p1, float(2.03)));
        const o3 = valueNoise3(mul(p1, float(4.07)));
        return add(add(mul(o1, float(0.57)), mul(o2, float(0.28))), mul(o3, float(0.15)));
      }
      case 'ShaderNodeTexWave': {
        const coord = evalVec(src, ['Vector'], depth + 1) as Record<string, unknown>;
        const scale = evalFloat(src, ['Scale'], 5.0, depth + 1);
        return add(mul(sin(mul(coord.x, mul(scale, float(6.283185)))), float(0.5)), float(0.5));
      }
      case 'ShaderNodeTexChecker': {
        const coord = evalVec(src, ['Vector'], depth + 1);
        const scale = evalFloat(src, ['Scale'], 5.0, depth + 1);
        const p = floor(mul(coord, scale)) as Record<string, unknown>;
        return mod(add(add(p.x, p.y), p.z), float(2.0));
      }
      case 'ShaderNodeTexGradient': {
        const coord = evalVec(src, ['Vector'], depth + 1) as Record<string, unknown>;
        return clamp(coord.x, float(0), float(1));
      }
      case 'ShaderNodeTexVoronoi': {
        const coord = evalVec(src, ['Vector'], depth + 1);
        const scale = evalFloat(src, ['Scale'], 5.0, depth + 1);
        const p = mul(coord, scale);
        const f = sub(fract(p), vec3(0.5, 0.5, 0.5));
        return clamp(length(f), float(0), float(1));
      }
      case 'ShaderNodeFresnel': {
        const ior = evalFloat(src, ['IOR'], 1.45, depth + 1);
        const viewDir = normalize(sub(cameraPosition, positionWorld));
        const ndotv = clamp(abs(dot(normalWorld, viewDir)), float(0), float(1));
        const f0 = pow(div(sub(ior, float(1)), add(ior, float(1))), float(2));
        return add(f0, mul(sub(float(1), f0), pow(sub(float(1), ndotv), float(5))));
      }
      case 'ShaderNodeMath': {
        const a = evalFloat(src, ['Value'], 0, depth + 1);
        const b = src.inputs[1]
          ? float(typeof src.inputs[1].defaultValue === 'number' ? src.inputs[1].defaultValue : 0)
          : float(0);
        switch (src.custom1) {
          case 0: return add(a, b);
          case 1: return sub(a, b);
          case 2: return mul(a, b);
          case 3: return div(a, max(b, float(1e-5)));
          case 16: return min(a, b);
          case 17: return max(a, b);
          default: return add(a, b);
        }
      }
      case 'ShaderNodeMapRange': {
        const v = evalFloat(src, ['Value'], 0, depth + 1);
        const fromMin = evalFloat(src, ['From Min'], 0, depth + 1);
        const fromMax = evalFloat(src, ['From Max'], 1, depth + 1);
        const toMin = evalFloat(src, ['To Min'], 0, depth + 1);
        const toMax = evalFloat(src, ['To Max'], 1, depth + 1);
        const t = clamp(div(sub(v, fromMin), max(sub(fromMax, fromMin), float(1e-5))), float(0), float(1));
        return mix(toMin, toMax, t);
      }
      default:
        return float(fallback);
    }
  };

  const evalColor = (
    node: ProceduralNodeIR,
    names: string[],
    fallback: [number, number, number] = [0.8, 0.8, 0.8],
    depth = 0,
  ): unknown => {
    if (depth > 12) return color(fallback[0], fallback[1], fallback[2]);
    const { sock, link } = getInputLink(node, names);
    if (!link) {
      if (Array.isArray(sock?.defaultValue) && sock.defaultValue.length >= 3) {
        return color(sock.defaultValue[0], sock.defaultValue[1], sock.defaultValue[2]);
      }
      return color(fallback[0], fallback[1], fallback[2]);
    }
    const src = nodeMap.get(link.fromNode);
    if (!src) return color(fallback[0], fallback[1], fallback[2]);

    switch (src.idname) {
      case 'ShaderNodeValToRGB': {
        const fac = evalFloat(src, ['Fac'], 0.5, depth + 1);
        const stops = src.colorRamp?.stops ?? [];
        if (stops.length === 0) return vec3(fac, fac, fac);
        let acc: unknown = vec3(stops[0].color[0], stops[0].color[1], stops[0].color[2]);
        for (let i = 1; i < stops.length; i++) {
          const prev = stops[i - 1];
          const curr = stops[i];
          const t = smoothstep(float(prev.position), float(Math.max(prev.position + 1e-5, curr.position)), fac);
          acc = mix(acc, vec3(curr.color[0], curr.color[1], curr.color[2]), t);
        }
        return acc;
      }
      case 'ShaderNodeMixRGB':
      case 'ShaderNodeMix': {
        const fac = evalFloat(src, ['Fac', 'Factor'], 0.5, depth + 1);
        const c1 = evalColor(src, ['Color1', 'A'], [0, 0, 0], depth + 1);
        const c2 = evalColor(src, ['Color2', 'B'], [1, 1, 1], depth + 1);
        if (src.custom1 === 2) {
          return mix(c1, mul(c1, c2), fac);
        }
        return mix(c1, c2, fac);
      }
      case 'ShaderNodeTexChecker': {
        const fac = evalFloat(src, ['Scale'], 5, depth + 1);
        void fac;
        const coord = evalVec(src, ['Vector'], depth + 1);
        const scale = evalFloat(src, ['Scale'], 5.0, depth + 1);
        const p = floor(mul(coord, scale)) as Record<string, unknown>;
        const mask = mod(add(add(p.x, p.y), p.z), float(2.0));
        const c1 = evalColor(src, ['Color1'], [0.8, 0.8, 0.8], depth + 1);
        const c2 = evalColor(src, ['Color2'], [0.2, 0.2, 0.2], depth + 1);
        return mix(c1, c2, mask);
      }
      case 'ShaderNodeGamma': {
        const c = evalColor(src, ['Color'], fallback, depth + 1);
        const g = evalFloat(src, ['Gamma'], 1.0, depth + 1);
        return pow(max(c, vec3(0, 0, 0)), vec3(g, g, g));
      }
      case 'ShaderNodeInvert': {
        const c = evalColor(src, ['Color'], fallback, depth + 1);
        const fac = evalFloat(src, ['Fac'], 1.0, depth + 1);
        return mix(c, sub(vec3(1, 1, 1), c), fac);
      }
      case 'ShaderNodeTexNoise':
      case 'ShaderNodeTexWave':
      case 'ShaderNodeTexGradient':
      case 'ShaderNodeTexVoronoi':
      case 'ShaderNodeFresnel': {
        const v = evalFloat(node, names, 0.5, depth);
        return vec3(v, v, v);
      }
      default:
        return color(fallback[0], fallback[1], fallback[2]);
    }
  };

  // Wire from OutputMaterial -> Principled / Emission
  const outNode = ir.outputNodeId ? nodeMap.get(ir.outputNodeId) : ir.nodes.find((n) => n.idname === 'ShaderNodeOutputMaterial');
  const surfLink = outNode ? getInputLink(outNode, ['Surface']).link : null;
  const shaderNode = surfLink ? nodeMap.get(surfLink.fromNode) : ir.nodes.find((n) => n.idname === 'ShaderNodeBsdfPrincipled');

  if (shaderNode?.idname === 'ShaderNodeBsdfPrincipled') {
    mat.colorNode = evalColor(shaderNode, ['Base Color'], [0.8, 0.8, 0.8], 0);
    mat.roughnessNode = evalFloat(shaderNode, ['Roughness'], 0.5, 0);
    mat.metalnessNode = evalFloat(shaderNode, ['Metallic'], 0.0, 0);
  } else if (shaderNode?.idname === 'ShaderNodeEmission') {
    mat.colorNode = vec3(0, 0, 0);
    mat.emissiveNode = mul(
      evalColor(shaderNode, ['Color'], [1, 1, 1], 0),
      evalFloat(shaderNode, ['Strength'], 1.0, 0),
    );
  }

  return mat;
}
