import { serializeProceduralShaderTree } from './procedural-shaders.js';
import { readBlockStruct, readPointerStruct } from './sdna.js';
import type {
  BlendFile,
  BlendImageData,
  BlendMaterialData,
  BlendWarning,
  TextureTransform2D,
} from '../core/types.js';

interface ParsedSocket {
  address: bigint;
  name: string;
  identifier: string;
  type: number; // 0=FLOAT, 1=VECTOR, 2=RGBA, 3=SHADER, 4=BOOLEAN, 6=INT
  defaultFloat: number | null;
  defaultVector: [number, number, number] | null;
  defaultColor: [number, number, number, number] | null;
}

interface ParsedNode {
  address: bigint;
  idname: string;
  name: string;
  idPointer: bigint;
  storagePointer: bigint;
  custom1: number;
  custom2: number;
  inputs: ParsedSocket[];
  outputs: ParsedSocket[];
}

interface ParsedNodeTree {
  ownerAddress: bigint;
  nodes: Map<bigint, ParsedNode>;
  nodeTypes: string[];
  linkByToSocket: Map<bigint, { fromNode: bigint; fromSocket: bigint }>;
}

interface EvaluatedColor {
  color: [number, number, number, number] | null;
  texture: bigint | null;
  transform: TextureTransform2D | null;
  occlusionTexture: bigint | null;
  missingPaths: string[];
}

interface EvaluatedScalar {
  value: number | null;
  texture: bigint | null;
  missingPaths: string[];
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function rgbToHsv(r: number, g: number, b: number): [number, number, number] {
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const d = max - min;
  let h = 0;
  if (d > 1e-6) {
    if (max === r) h = ((g - b) / d + (g < b ? 6 : 0)) / 6;
    else if (max === g) h = ((b - r) / d + 2) / 6;
    else h = ((r - g) / d + 4) / 6;
  }
  const s = max > 1e-6 ? d / max : 0;
  return [h, s, max];
}

function hsvToRgb(h: number, s: number, v: number): [number, number, number] {
  const hh = ((h % 1) + 1) % 1;
  const i = Math.floor(hh * 6);
  const f = hh * 6 - i;
  const p = v * (1 - s);
  const q = v * (1 - f * s);
  const t = v * (1 - (1 - f) * s);
  switch (i % 6) {
    case 0: return [v, t, p];
    case 1: return [q, v, p];
    case 2: return [p, v, t];
    case 3: return [p, q, v];
    case 4: return [t, p, v];
    default: return [v, p, q];
  }
}

function isAoImageName(name: string, filepath: string): boolean {
  const s = `${name} ${filepath}`.toLowerCase();
  return s.includes('_ao') || s.includes('occlusion') || s.includes('ambient_occlusion');
}

function readSocketsList(
  file: BlendFile,
  readers: ReturnType<NonNullable<ReturnType<typeof readBlockStruct>>['listBase']>,
  ownerAddress: bigint,
): ParsedSocket[] {
  const out: ParsedSocket[] = [];
  for (const sr of readers) {
    const sAddr = sr.blockAddress;
    if (!sAddr) continue;
    const stype = sr.int('type', -1);
    const defAddr = sr.ptr('default_value');
    let defaultFloat: number | null = null;
    let defaultVector: [number, number, number] | null = null;
    let defaultColor: [number, number, number, number] | null = null;

    if (defAddr !== 0n) {
      if (stype === 0) {
        const sv = readPointerStruct(file, defAddr, 'bNodeSocketValueFloat', ownerAddress);
        if (sv) defaultFloat = sv.float('value', 0);
      } else if (stype === 1) {
        const sv = readPointerStruct(file, defAddr, 'bNodeSocketValueVector', ownerAddress);
        if (sv) {
          const arr = sv.floatArray('value');
          if (arr.length >= 3) defaultVector = [arr[0], arr[1], arr[2]];
        }
      } else if (stype === 2) {
        const sv = readPointerStruct(file, defAddr, 'bNodeSocketValueRGBA', ownerAddress);
        if (sv) {
          const arr = sv.floatArray('value');
          if (arr.length >= 4) defaultColor = [arr[0], arr[1], arr[2], arr[3]];
        }
      }
    }

    out.push({
      address: sAddr,
      name: sr.string('name'),
      identifier: sr.string('identifier'),
      type: stype,
      defaultFloat,
      defaultVector,
      defaultColor,
    });
  }
  return out;
}

function parseNodeTree(
  file: BlendFile,
  nodeTreeAddr: bigint,
  ownerAddress = 0n,
): ParsedNodeTree | null {
  const nt = readPointerStruct(file, nodeTreeAddr, 'bNodeTree', ownerAddress);
  if (!nt) return null;

  const treeOwner = nt.ownerAddress;
  const nodeReaders = nt.listBase('nodes', 'bNode');
  const linkReaders = nt.listBase('links', 'bNodeLink');

  const nodes = new Map<bigint, ParsedNode>();
  const nodeTypes: string[] = [];

  for (const nr of nodeReaders) {
    const addr = nr.blockAddress;
    if (!addr) continue;

    const idname = nr.string('idname');
    nodeTypes.push(idname);
    const inputs = readSocketsList(file, nr.listBase('inputs', 'bNodeSocket'), treeOwner);
    const outputs = readSocketsList(
      file,
      nr.listBase('outputs', 'bNodeSocket'),
      treeOwner,
    );

    nodes.set(addr, {
      address: addr,
      idname,
      name: nr.string('name'),
      idPointer: nr.ptr('id'),
      storagePointer: nr.ptr('storage'),
      custom1: nr.int('custom1', 0),
      custom2: nr.int('custom2', 0),
      inputs,
      outputs,
    });
  }

  const linkByToSocket = new Map<bigint, { fromNode: bigint; fromSocket: bigint }>();
  for (const lr of linkReaders) {
    const fromNode = lr.ptr('fromnode');
    const fromSocket = lr.ptr('fromsock');
    const toSocket = lr.ptr('tosock');
    if (toSocket !== 0n && fromNode !== 0n) {
      linkByToSocket.set(toSocket, { fromNode, fromSocket });
    }
  }

  return { ownerAddress: treeOwner, nodes, nodeTypes, linkByToSocket };
}

function findInput(node: ParsedNode, names: string[], preferredType?: number): ParsedSocket | null {
  for (const target of names) {
    const exact = node.inputs.find(
      (s) =>
        (s.name === target || s.identifier === target) &&
        (preferredType === undefined || s.type === preferredType),
    );
    if (exact) return exact;
  }
  for (const target of names) {
    const loose = node.inputs.find((s) => s.name === target || s.identifier === target);
    if (loose) return loose;
  }
  return null;
}

/**
 * Extracts `MA` (Material) blocks, evaluates Blender PBR shader node graphs
 * into glTF 2.0 Metallic-Roughness PBR + KHR extensions, and serializes procedural
 * shader graphs into `ProceduralShaderIR`.
 */
export function extractMaterials(
  file: BlendFile,
  images: Map<bigint, BlendImageData>,
  warnings: BlendWarning[],
  includeProceduralShaders = true,
): Map<bigint, BlendMaterialData> {
  const materials = new Map<bigint, BlendMaterialData>();
  const matBlocks = file.blocksByCode.get('MA') ?? [];

  for (const block of matBlocks) {
    const ma = readBlockStruct(file, block);
    if (!ma) continue;

    const name = ma.idName(true) || `Material_${block.oldAddress.toString(16)}`;
    const useNodes = ma.int('use_nodes', 0) !== 0;

    const legacyColor: [number, number, number, number] = [
      clamp01(ma.float('r', 0.8)),
      clamp01(ma.float('g', 0.8)),
      clamp01(ma.float('b', 0.8)),
      clamp01(ma.float('a', ma.float('alpha', 1.0))),
    ];
    const legacyMetallic = clamp01(ma.float('metallic', 0));
    const legacyRoughness = clamp01(ma.float('roughness', 0.5));
    const blendMethod = ma.int('blend_method', 0);
    const alphaThreshold = clamp01(ma.float('alpha_threshold', 0.5));

    const result: BlendMaterialData = {
      name,
      address: block.oldAddress,
      useNodes,
      baseColorFactor: [...legacyColor],
      metallicFactor: legacyMetallic,
      roughnessFactor: legacyRoughness,
      emissiveFactor: [0, 0, 0],
      emissiveStrength: 1.0,
      alphaMode:
        blendMethod === 3 ? 'MASK' : blendMethod === 4 || blendMethod === 5 ? 'BLEND' : 'OPAQUE',
      alphaCutoff: alphaThreshold,
      doubleSided: (ma.int('blend_flag', 0) & 1) === 0,
      transmissionFactor: 0,
      ior: 1.5,
      clearcoatFactor: 0,
      clearcoatRoughness: 0.03,
      specularFactor: 0.5,
      subsurfaceWeight: 0,
      subsurfaceScale: 0.05,
      subsurfaceRadius: [1.0, 0.2, 0.1],
      sheenWeight: 0,
      sheenRoughness: 0.5,
      volumeShader: null,
      baseColorTexture: null,
      baseColorTransform: null,
      normalTexture: null,
      normalScale: 1.0,
      metallicTexture: null,
      roughnessTexture: null,
      occlusionTexture: null,
      occlusionStrength: 1.0,
      emissiveTexture: null,
      nodeTypes: [],
      missingExternalTextures: [],
      proceduralShader: null,
    };

    const ntAddr = ma.ptr('nodetree');
    if (useNodes && ntAddr !== 0n) {
      const tree = parseNodeTree(file, ntAddr, ma.ownerAddress);
      if (tree) {
        result.nodeTypes = Array.from(new Set(tree.nodeTypes));
        evaluateShaderTree(file, tree, images, result, null, undefined, warnings);
      }
      if (includeProceduralShaders && result.baseColorFactor[3] > 0.001) {
        result.proceduralShader = serializeProceduralShaderTree(
          file,
          name,
          ntAddr,
          images,
          ma.ownerAddress,
        );
      }
    }

    result.missingExternalTextures = Array.from(new Set(result.missingExternalTextures));
    for (const missingPath of result.missingExternalTextures) {
      warnings.push({
        code: 'MISSING_EXTERNAL_TEXTURE',
        message: `Material "${name}" references unpacked external texture "${missingPath}" (fallback PBR values applied).`,
        materialName: name,
        imagePath: missingPath,
      });
    }

    materials.set(block.oldAddress, result);
  }

  return materials;
}

interface OuterGroupBinding {
  groupNode: ParsedNode;
  evalOuterColor: (sock: ParsedSocket | null, depth: number) => EvaluatedColor;
  evalOuterScalar: (sock: ParsedSocket | null, depth: number) => EvaluatedScalar;
  evalOuterNormal: (
    sock: ParsedSocket | null,
    depth: number,
  ) => { texture: bigint | null; scale: number; missingPaths: string[] };
}

function evaluateShaderTree(
  file: BlendFile,
  tree: ParsedNodeTree,
  images: Map<bigint, BlendImageData>,
  mat: BlendMaterialData,
  outerGroup: OuterGroupBinding | null = null,
  forcedEntryNodeAddr?: bigint,
  _warnings?: BlendWarning[],
): void {
  const { nodes, linkByToSocket, ownerAddress } = tree;

  let startNodeAddr: bigint | null = forcedEntryNodeAddr ?? null;
  if (startNodeAddr === null) {
    const outputs = Array.from(nodes.values()).filter(
      (n) => n.idname === 'ShaderNodeOutputMaterial',
    );
    outputs.sort((a, b) => {
      const aSurf = findInput(a, ['Surface']);
      const bSurf = findInput(b, ['Surface']);
      const aConn = aSurf !== null && linkByToSocket.has(aSurf.address) ? 10 : 0;
      const bConn = bSurf !== null && linkByToSocket.has(bSurf.address) ? 10 : 0;
      const aTgt = a.custom1 === 0 ? 3 : a.custom1 === 1 ? 2 : 1; // ALL > EEVEE > CYCLES
      const bTgt = b.custom1 === 0 ? 3 : b.custom1 === 1 ? 2 : 1;
      return (bConn + bTgt) - (aConn + aTgt);
    });
    const activeOutput = outputs[0];

    if (!activeOutput) return;
    const surfaceSock = findInput(activeOutput, ['Surface']);
    const surfaceLink = surfaceSock ? linkByToSocket.get(surfaceSock.address) : undefined;
    if (!surfaceLink) {
      const volSock = findInput(activeOutput, ['Volume']);
      const volLink = volSock ? linkByToSocket.get(volSock.address) : undefined;
      if (volLink) {
        const volNode = nodes.get(volLink.fromNode);
        const colSock = volNode ? findInput(volNode, ['Color']) : null;
        const densSock = volNode ? findInput(volNode, ['Density']) : null;
        const anisoSock = volNode ? findInput(volNode, ['Anisotropy']) : null;
        const emisStrSock = volNode ? findInput(volNode, ['Emission Strength']) : null;
        const emisColSock = volNode ? findInput(volNode, ['Emission Color']) : null;
        const bbIntSock = volNode ? findInput(volNode, ['Blackbody Intensity']) : null;
        const bbTintSock = volNode ? findInput(volNode, ['Blackbody Tint']) : null;
        const tempSock = volNode ? findInput(volNode, ['Temperature']) : null;

        const c = colSock?.defaultColor ?? [0.68, 0.65, 0.6, 1.0];
        const ec = emisColSock?.defaultColor ?? [1.0, 0.45, 0.12, 1.0];
        const bt = bbTintSock?.defaultColor ?? [1.0, 0.85, 0.6, 1.0];

        mat.volumeShader = {
          nodeType: volNode?.idname ?? 'ShaderNodeVolumePrincipled',
          density: Math.max(0.02, densSock?.defaultFloat ?? 1.0),
          color: [clamp01(c[0]), clamp01(c[1]), clamp01(c[2])],
          anisotropy: Math.max(-0.9, Math.min(0.9, anisoSock?.defaultFloat ?? 0.2)),
          emissionStrength: Math.max(0, emisStrSock?.defaultFloat ?? 0),
          emissionColor: [clamp01(ec[0]), clamp01(ec[1]), clamp01(ec[2])],
          blackbodyIntensity: Math.max(0, bbIntSock?.defaultFloat ?? 0),
          blackbodyTint: [clamp01(bt[0]), clamp01(bt[1]), clamp01(bt[2])],
          temperature: Math.max(100, tempSock?.defaultFloat ?? 1000),
        };
        mat.baseColorFactor = [0, 0, 0, 0];
        mat.alphaMode = 'BLEND';
      }
      return;
    }
    startNodeAddr = surfaceLink.fromNode;
  }

  const resolveOuterSocketForGroupInput = (
    groupInputNode: ParsedNode,
    fromSocketAddr: bigint,
  ): ParsedSocket | null => {
    if (!outerGroup) return null;
    const outSock = groupInputNode.outputs.find((s) => s.address === fromSocketAddr);
    if (!outSock) return null;
    return findInput(outerGroup.groupNode, [outSock.name, outSock.identifier], outSock.type);
  };

  const evalTextureTransform = (texNode: ParsedNode, depth = 0): TextureTransform2D | null => {
    if (depth > 8) return null;
    const vecSock = findInput(texNode, ['Vector']);
    if (!vecSock) return null;
    let lk = linkByToSocket.get(vecSock.address);
    let hops = 0;
    while (lk && hops++ < 8) {
      const src = nodes.get(lk.fromNode);
      if (!src) return null;
      if (src.idname === 'NodeReroute' || src.idname === 'ShaderNodeGroup') {
        const nextIn = findInput(src, ['Vector', 'Input']) ?? src.inputs[0] ?? null;
        lk = nextIn ? linkByToSocket.get(nextIn.address) : undefined;
        continue;
      }
      if (src.idname !== 'ShaderNodeMapping') return null;

      let loc: [number, number, number] = [0, 0, 0];
      let rot: [number, number, number] = [0, 0, 0];
      let scale: [number, number, number] = [1, 1, 1];

      const locSock = findInput(src, ['Location']);
      const rotSock = findInput(src, ['Rotation']);
      const scaleSock = findInput(src, ['Scale']);
      if (locSock?.defaultVector) loc = locSock.defaultVector;
      if (rotSock?.defaultVector) rot = rotSock.defaultVector;
      if (scaleSock?.defaultVector) scale = scaleSock.defaultVector;

      if (src.storagePointer !== 0n && !locSock && !scaleSock) {
        const tm = readPointerStruct(file, src.storagePointer, 'TexMapping', ownerAddress);
        if (tm) {
          const l = tm.floatArray('loc');
          const r = tm.floatArray('rot');
          const s = tm.floatArray('size');
          loc = [l[0] ?? 0, l[1] ?? 0, l[2] ?? 0];
          rot = [r[0] ?? 0, r[1] ?? 0, r[2] ?? 0];
          scale = [s[0] ?? 1, s[1] ?? 1, s[2] ?? 1];
        }
      }

      const isIdentity =
        Math.abs(loc[0]) < 1e-5 &&
        Math.abs(loc[1]) < 1e-5 &&
        Math.abs(rot[2]) < 1e-5 &&
        Math.abs(scale[0] - 1) < 1e-5 &&
        Math.abs(scale[1] - 1) < 1e-5;
      if (isIdentity) return null;

      // Convert Blender UV transform (bottom-left V) to glTF KHR_texture_transform (top-left V)
      return {
        offset: [loc[0], 1 - scale[1] - loc[1]],
        rotation: -rot[2],
        scale: [scale[0], scale[1]],
      };
    }
    return null;
  };

  const evalImageNode = (
    node: ParsedNode,
  ): { imageAddr: bigint | null; transform: TextureTransform2D | null; missingPath: string | null } => {
    if (node.idPointer === 0n) return { imageAddr: null, transform: null, missingPath: null };
    const img = images.get(node.idPointer);
    if (!img) return { imageAddr: null, transform: null, missingPath: null };
    if ((img.bytes || img.packed) && img.mimeType) {
      return { imageAddr: img.address, transform: evalTextureTransform(node), missingPath: null };
    }
    if (img.packed && img.isHdr) {
      return { imageAddr: null, transform: null, missingPath: null };
    }
    return { imageAddr: null, transform: null, missingPath: img.filepath || img.name };
  };

  const evalColorSocket = (sock: ParsedSocket | null, depth = 0): EvaluatedColor => {
    if (!sock || depth > 12) {
      return { color: null, texture: null, transform: null, occlusionTexture: null, missingPaths: [] };
    }
    const link = linkByToSocket.get(sock.address);
    if (!link) {
      return {
        color: sock.defaultColor ? [...sock.defaultColor] : null,
        texture: null,
        transform: null,
        occlusionTexture: null,
        missingPaths: [],
      };
    }
    const src = nodes.get(link.fromNode);
    if (!src) {
      return {
        color: sock.defaultColor ? [...sock.defaultColor] : null,
        texture: null,
        transform: null,
        occlusionTexture: null,
        missingPaths: [],
      };
    }

    switch (src.idname) {
      case 'NodeGroupInput': {
        const outerSock = resolveOuterSocketForGroupInput(src, link.fromSocket);
        if (outerGroup && outerSock) {
          return outerGroup.evalOuterColor(outerSock, depth + 1);
        }
        return {
          color: sock.defaultColor ? [...sock.defaultColor] : null,
          texture: null,
          transform: null,
          occlusionTexture: null,
          missingPaths: [],
        };
      }
      case 'NodeReroute':
        return evalColorSocket(src.inputs[0] ?? null, depth + 1);
      case 'ShaderNodeRGBCurve':
        return evalColorSocket(findInput(src, ['Color']), depth + 1);
      case 'ShaderNodeSeparateXYZ':
        return evalColorSocket(findInput(src, ['Vector']), depth + 1);
      case 'ShaderNodeCombineXYZ': {
        for (const inp of src.inputs) {
          const ev = evalColorSocket(inp, depth + 1);
          if (ev.texture) return ev;
        }
        return { color: null, texture: null, transform: null, occlusionTexture: null, missingPaths: [] };
      }
      case 'ShaderNodeGroup': {
        for (const inp of src.inputs) {
          if (inp.type === 1 || inp.type === 2) {
            const ev = evalColorSocket(inp, depth + 1);
            if (ev.texture || ev.color) return ev;
          }
        }
        return { color: null, texture: null, transform: null, occlusionTexture: null, missingPaths: [] };
      }
      case 'ShaderNodeTexImage': {
        const { imageAddr, transform, missingPath } = evalImageNode(src);
        return {
          color: null,
          texture: imageAddr,
          transform,
          occlusionTexture: null,
          missingPaths: missingPath ? [missingPath] : [],
        };
      }
      case 'ShaderNodeMixRGB':
      case 'ShaderNodeMix': {
        const facSock = findInput(src, ['Fac', 'Factor'], 0);
        const c1Sock = findInput(src, ['Color1', 'A'], 2);
        const c2Sock = findInput(src, ['Color2', 'B'], 2);
        const fac = facSock?.defaultFloat ?? 0.5;
        const c1 = evalColorSocket(c1Sock, depth + 1);
        const c2 = evalColorSocket(c2Sock, depth + 1);
        const missingPaths = [...c1.missingPaths, ...c2.missingPaths];

        let tex: bigint | null = null;
        let transform: TextureTransform2D | null = null;
        let aoTex: bigint | null = c1.occlusionTexture ?? c2.occlusionTexture;

        if (c1.texture && c2.texture) {
          const img1 = images.get(c1.texture);
          const img2 = images.get(c2.texture);
          if (img1 && isAoImageName(img1.name, img1.filepath)) {
            aoTex = c1.texture;
            tex = c2.texture;
            transform = c2.transform;
          } else if (img2 && isAoImageName(img2.name, img2.filepath)) {
            aoTex = c2.texture;
            tex = c1.texture;
            transform = c1.transform;
          } else {
            tex = fac >= 0.5 ? c2.texture : c1.texture;
            transform = fac >= 0.5 ? c2.transform : c1.transform;
          }
        } else if (c1.texture || c2.texture) {
          const onlyTex = c1.texture ?? c2.texture!;
          const img = images.get(onlyTex);
          if (src.custom1 === 2 && img && isAoImageName(img.name, img.filepath)) {
            aoTex = onlyTex;
          } else {
            tex = onlyTex;
            transform = c1.texture ? c1.transform : c2.transform;
          }
        }

        let color: [number, number, number, number] | null = null;
        if (c1.color && c2.color) {
          const f = clamp01(fac);
          if (src.custom1 === 2) {
            color = [
              c1.color[0] * (1 - f + f * c2.color[0]),
              c1.color[1] * (1 - f + f * c2.color[1]),
              c1.color[2] * (1 - f + f * c2.color[2]),
              1,
            ];
          } else {
            color = [
              c1.color[0] * (1 - f) + c2.color[0] * f,
              c1.color[1] * (1 - f) + c2.color[1] * f,
              c1.color[2] * (1 - f) + c2.color[2] * f,
              1,
            ];
          }
        } else if (c1.color && !c2.texture) {
          color = c1.color;
        } else if (c2.color && !c1.texture) {
          color = c2.color;
        }

        return { color, texture: tex, transform, occlusionTexture: aoTex, missingPaths };
      }
      case 'ShaderNodeBrightContrast': {
        const inner = evalColorSocket(findInput(src, ['Color']), depth + 1);
        const bright = findInput(src, ['Bright'])?.defaultFloat ?? 0;
        const contrast = findInput(src, ['Contrast'])?.defaultFloat ?? 0;
        if (inner.color) {
          const c = inner.color;
          const a = 1 + contrast;
          const b = bright - contrast * 0.5;
          inner.color = [clamp01(c[0] * a + b), clamp01(c[1] * a + b), clamp01(c[2] * a + b), c[3]];
        }
        return inner;
      }
      case 'ShaderNodeHueSaturation': {
        const inner = evalColorSocket(findInput(src, ['Color']), depth + 1);
        const hue = findInput(src, ['Hue'])?.defaultFloat ?? 0.5;
        const sat = findInput(src, ['Saturation'])?.defaultFloat ?? 1.0;
        const val = findInput(src, ['Value'])?.defaultFloat ?? 1.0;
        if (inner.color) {
          const [h, s, v] = rgbToHsv(inner.color[0], inner.color[1], inner.color[2]);
          const [nr, ng, nb] = hsvToRgb(h + (hue - 0.5), clamp01(s * sat), clamp01(v * val));
          inner.color = [nr, ng, nb, inner.color[3]];
        }
        return inner;
      }
      case 'ShaderNodeGamma': {
        const inner = evalColorSocket(findInput(src, ['Color']), depth + 1);
        const gamma = findInput(src, ['Gamma'])?.defaultFloat ?? 1.0;
        if (inner.color && gamma > 0) {
          inner.color = [
            Math.pow(clamp01(inner.color[0]), gamma),
            Math.pow(clamp01(inner.color[1]), gamma),
            Math.pow(clamp01(inner.color[2]), gamma),
            inner.color[3],
          ];
        }
        return inner;
      }
      case 'ShaderNodeInvert': {
        const inner = evalColorSocket(findInput(src, ['Color']), depth + 1);
        const fac = clamp01(findInput(src, ['Fac'])?.defaultFloat ?? 1.0);
        if (inner.color) {
          inner.color = [
            inner.color[0] * (1 - fac) + (1 - inner.color[0]) * fac,
            inner.color[1] * (1 - fac) + (1 - inner.color[1]) * fac,
            inner.color[2] * (1 - fac) + (1 - inner.color[2]) * fac,
            inner.color[3],
          ];
        }
        return inner;
      }
      case 'ShaderNodeValToRGB': {
        const facIn = evalScalarSocket(findInput(src, ['Fac']), depth + 1);
        let sampledColor: [number, number, number, number] | null = null;
        if (src.storagePointer !== 0n && facIn.texture === null) {
          const cb = readPointerStruct(file, src.storagePointer, 'ColorBand', ownerAddress);
          const tot = cb ? Math.max(0, Math.min(32, cb.int('tot', 0))) : 0;
          const dataF = cb?.field('data');
          const cbd = file.dna.structsByName.get('CBData');
          if (cb && dataF && cbd && tot > 0) {
            const t = clamp01(facIn.value ?? 0.5);
            const le = file.header.endianness === 'little';
            const stops: Array<{ pos: number; c: [number, number, number, number] }> = [];
            const { view: cbView, offset: cbBase } = file.source.sliceView(
              cb.baseOffset + dataF.offset,
              tot * cbd.size,
            );
            for (let i = 0; i < tot; i++) {
              const o = cbBase + i * cbd.size;
              stops.push({
                pos: cbView.getFloat32(o + (cbd.fieldMap.get('pos')?.offset ?? 16), le),
                c: [
                  cbView.getFloat32(o + (cbd.fieldMap.get('r')?.offset ?? 0), le),
                  cbView.getFloat32(o + (cbd.fieldMap.get('g')?.offset ?? 4), le),
                  cbView.getFloat32(o + (cbd.fieldMap.get('b')?.offset ?? 8), le),
                  cbView.getFloat32(o + (cbd.fieldMap.get('a')?.offset ?? 12), le),
                ],
              });
            }
            stops.sort((a, b) => a.pos - b.pos);
            if (t <= stops[0].pos) sampledColor = [...stops[0].c];
            else if (t >= stops[stops.length - 1].pos) sampledColor = [...stops[stops.length - 1].c];
            else {
              for (let i = 0; i < stops.length - 1; i++) {
                if (t >= stops[i].pos && t <= stops[i + 1].pos) {
                  const span = Math.max(1e-6, stops[i + 1].pos - stops[i].pos);
                  const f = (t - stops[i].pos) / span;
                  sampledColor = [
                    stops[i].c[0] * (1 - f) + stops[i + 1].c[0] * f,
                    stops[i].c[1] * (1 - f) + stops[i + 1].c[1] * f,
                    stops[i].c[2] * (1 - f) + stops[i + 1].c[2] * f,
                    stops[i].c[3] * (1 - f) + stops[i + 1].c[3] * f,
                  ];
                  break;
                }
              }
            }
          }
        }
        return {
          color: sampledColor,
          texture: facIn.texture,
          transform: null,
          occlusionTexture: null,
          missingPaths: facIn.missingPaths,
        };
      }
      default:
        return { color: null, texture: null, transform: null, occlusionTexture: null, missingPaths: [] };
    }
  };

  const evalScalarSocket = (sock: ParsedSocket | null, depth = 0): EvaluatedScalar => {
    if (!sock || depth > 12) return { value: null, texture: null, missingPaths: [] };
    const link = linkByToSocket.get(sock.address);
    if (!link) return { value: sock.defaultFloat, texture: null, missingPaths: [] };
    const src = nodes.get(link.fromNode);
    if (!src) return { value: sock.defaultFloat, texture: null, missingPaths: [] };

    switch (src.idname) {
      case 'NodeGroupInput': {
        const outerSock = resolveOuterSocketForGroupInput(src, link.fromSocket);
        if (outerGroup && outerSock) {
          return outerGroup.evalOuterScalar(outerSock, depth + 1);
        }
        return { value: sock.defaultFloat, texture: null, missingPaths: [] };
      }
      case 'NodeReroute':
        return evalScalarSocket(src.inputs[0] ?? null, depth + 1);
      case 'ShaderNodeValue':
        return {
          value: src.outputs[0]?.defaultFloat ?? sock.defaultFloat,
          texture: null,
          missingPaths: [],
        };
      case 'ShaderNodeSeparateColor':
      case 'ShaderNodeSeparateRGB': {
        const cIn = evalColorSocket(findInput(src, ['Color', 'Image']), depth + 1);
        return { value: null, texture: cIn.texture, missingPaths: cIn.missingPaths };
      }
      case 'ShaderNodeRGBCurve': {
        const cIn = evalColorSocket(findInput(src, ['Color']), depth + 1);
        return { value: null, texture: cIn.texture, missingPaths: cIn.missingPaths };
      }
      case 'ShaderNodeTexImage': {
        const { imageAddr, missingPath } = evalImageNode(src);
        return { value: null, texture: imageAddr, missingPaths: missingPath ? [missingPath] : [] };
      }
      case 'ShaderNodeGamma':
      case 'ShaderNodeInvert': {
        const cIn = evalColorSocket(findInput(src, ['Color']), depth + 1);
        return { value: null, texture: cIn.texture, missingPaths: cIn.missingPaths };
      }
      case 'ShaderNodeMath': {
        const v0 = evalScalarSocket(src.inputs[0] ?? null, depth + 1);
        const v1 = evalScalarSocket(src.inputs[1] ?? null, depth + 1);
        return {
          value: v0.value ?? v1.value,
          texture: v0.texture ?? v1.texture,
          missingPaths: [...v0.missingPaths, ...v1.missingPaths],
        };
      }
      case 'ShaderNodeMapRange':
        return evalScalarSocket(findInput(src, ['Value']), depth + 1);
      default:
        return { value: sock.defaultFloat, texture: null, missingPaths: [] };
    }
  };

  const evalNormalSocket = (
    sock: ParsedSocket | null,
    depth = 0,
  ): { texture: bigint | null; scale: number; missingPaths: string[] } => {
    if (!sock || depth > 10) return { texture: null, scale: 1.0, missingPaths: [] };
    const link = linkByToSocket.get(sock.address);
    if (!link) return { texture: null, scale: 1.0, missingPaths: [] };
    const src = nodes.get(link.fromNode);
    if (!src) return { texture: null, scale: 1.0, missingPaths: [] };

    if (src.idname === 'NodeGroupInput') {
      const outerSock = resolveOuterSocketForGroupInput(src, link.fromSocket);
      if (outerGroup && outerSock) {
        return outerGroup.evalOuterNormal(outerSock, depth + 1);
      }
      return { texture: null, scale: 1.0, missingPaths: [] };
    }

    if (src.idname === 'NodeReroute') {
      return evalNormalSocket(src.inputs[0] ?? null, depth + 1);
    }

    if (src.idname === 'ShaderNodeMix' || src.idname === 'ShaderNodeMixRGB') {
      for (const inp of src.inputs) {
        const ev = evalNormalSocket(inp, depth + 1);
        if (ev.texture) return ev;
      }
      return { texture: null, scale: 1.0, missingPaths: [] };
    }

    if (src.idname === 'ShaderNodeNormalMap') {
      const strength = findInput(src, ['Strength'])?.defaultFloat ?? 1.0;
      const colorEval = evalColorSocket(findInput(src, ['Color']), depth + 1);
      return { texture: colorEval.texture, scale: strength, missingPaths: colorEval.missingPaths };
    }

    if (src.idname === 'ShaderNodeBump') {
      const normalIn = evalNormalSocket(findInput(src, ['Normal']), depth + 1);
      const heightIn = evalScalarSocket(findInput(src, ['Height']), depth + 1);
      return {
        texture: normalIn.texture,
        scale: normalIn.scale,
        missingPaths: [...normalIn.missingPaths, ...heightIn.missingPaths],
      };
    }

    return { texture: null, scale: 1.0, missingPaths: [] };
  };

  const evalShaderNode = (nodeAddr: bigint, depth = 0): void => {
    if (depth > 10) return;
    const node = nodes.get(nodeAddr);
    if (!node) return;

    if (node.idname === 'NodeReroute') {
      const lk = node.inputs[0] ? linkByToSocket.get(node.inputs[0].address) : undefined;
      if (lk) evalShaderNode(lk.fromNode, depth + 1);
      return;
    }

    if (node.idname === 'ShaderNodeGroup' && node.idPointer !== 0n && depth < 6) {
      const groupTree = parseNodeTree(file, node.idPointer, 0n);
      if (groupTree) {
        const groupOut = Array.from(groupTree.nodes.values()).find(
          (n) => n.idname === 'NodeGroupOutput',
        );
        if (groupOut) {
          const outSock =
            groupOut.inputs.find(
              (s) => (s.type === 3 || s.name === 'BSDF' || s.name === 'Shader' || s.name === 'Surface') && groupTree.linkByToSocket.has(s.address),
            ) ?? groupOut.inputs.find((s) => groupTree.linkByToSocket.has(s.address));
          const lk = outSock ? groupTree.linkByToSocket.get(outSock.address) : undefined;
          if (lk) {
            evaluateShaderTree(
              file,
              groupTree,
              images,
              mat,
              {
                groupNode: node,
                evalOuterColor: (s, d) => evalColorSocket(s, d),
                evalOuterScalar: (s, d) => evalScalarSocket(s, d),
                evalOuterNormal: (s, d) => evalNormalSocket(s, d),
              },
              lk.fromNode,
            );
          }
        }
      }
      return;
    }

    if (node.idname === 'ShaderNodeMixShader') {
      const facSock = findInput(node, ['Fac']);
      const fac = facSock?.defaultFloat ?? 0.5;
      const shaderInputs = node.inputs.filter((s) => s.type === 3 || s.name === 'Shader');
      const s1Link = shaderInputs[0] ? linkByToSocket.get(shaderInputs[0].address) : undefined;
      const s2Link = shaderInputs[1] ? linkByToSocket.get(shaderInputs[1].address) : undefined;
      const n1 = s1Link ? nodes.get(s1Link.fromNode) : undefined;
      const n2 = s2Link ? nodes.get(s2Link.fromNode) : undefined;

      if (n1 && n2) {
        if (n2.idname === 'ShaderNodeBsdfTransparent') {
          evalShaderNode(n1.address, depth + 1);
          if (fac > 0.001) {
            mat.baseColorFactor[3] *= clamp01(1 - fac);
            if (mat.alphaMode === 'OPAQUE') mat.alphaMode = 'BLEND';
          }
          return;
        }
        if (n1.idname === 'ShaderNodeBsdfTransparent') {
          evalShaderNode(n2.address, depth + 1);
          if (fac < 0.999) {
            mat.baseColorFactor[3] *= clamp01(fac);
            if (mat.alphaMode === 'OPAQUE') mat.alphaMode = 'BLEND';
          }
          return;
        }
      }
      const chosen = fac >= 0.5 && s2Link ? s2Link : s1Link ?? s2Link;
      if (chosen) evalShaderNode(chosen.fromNode, depth + 1);
      return;
    }

    if (node.idname === 'ShaderNodeAddShader') {
      const shaderInputs = node.inputs.filter((s) => s.type === 3 || s.name === 'Shader');
      for (const s of shaderInputs) {
        const lk = linkByToSocket.get(s.address);
        if (lk) evalShaderNode(lk.fromNode, depth + 1);
      }
      return;
    }

    if (node.idname === 'ShaderNodeBsdfPrincipled') {
      const baseColor = evalColorSocket(findInput(node, ['Base Color']));
      mat.missingExternalTextures.push(...baseColor.missingPaths);
      if (baseColor.texture) {
        mat.baseColorTexture = baseColor.texture;
        mat.baseColorTransform = baseColor.transform;
        mat.baseColorFactor = [1, 1, 1, 1];
      } else if (baseColor.color) {
        mat.baseColorFactor = [
          clamp01(baseColor.color[0]),
          clamp01(baseColor.color[1]),
          clamp01(baseColor.color[2]),
          clamp01(baseColor.color[3]),
        ];
      }
      if (baseColor.occlusionTexture) mat.occlusionTexture = baseColor.occlusionTexture;

      const metallic = evalScalarSocket(findInput(node, ['Metallic']));
      mat.missingExternalTextures.push(...metallic.missingPaths);
      if (metallic.texture) {
        mat.metallicTexture = metallic.texture;
        mat.metallicFactor = 1.0;
      } else if (metallic.value !== null) {
        mat.metallicFactor = clamp01(metallic.value);
      }

      const roughness = evalScalarSocket(findInput(node, ['Roughness']));
      mat.missingExternalTextures.push(...roughness.missingPaths);
      if (roughness.texture) {
        mat.roughnessTexture = roughness.texture;
        mat.roughnessFactor = 1.0;
      } else if (roughness.value !== null) {
        mat.roughnessFactor = clamp01(roughness.value);
      }

      const alphaSock = findInput(node, ['Alpha']);
      const alpha = evalScalarSocket(alphaSock);
      mat.missingExternalTextures.push(...alpha.missingPaths);
      if (alpha.value !== null && alpha.value < 0.999) {
        mat.baseColorFactor[3] = clamp01(alpha.value);
        if (mat.alphaMode === 'OPAQUE') mat.alphaMode = 'BLEND';
      } else if (alphaSock && linkByToSocket.has(alphaSock.address)) {
        // Cycles renders linked Alpha (e.g. PNG alpha cards like `birds1.png`) even when EEVEE blend_method=OPAQUE;
        // conversely, opaque JPEG planes (e.g. Images-as-Planes `.jpg` backdrops whose Alpha output is always 1.0)
        // stay strictly OPAQUE so depth testing never glitches behind transparent objects.
        const alphaImg = alpha.texture ? images.get(alpha.texture) : undefined;
        const isOpaqueJpeg = Boolean(
          alphaImg &&
            (alphaImg.mimeType === 'image/jpeg' || /\.jpe?g$/i.test(alphaImg.filepath || alphaImg.name)),
        );
        if (isOpaqueJpeg) {
          mat.alphaMode = 'OPAQUE';
        } else if (mat.alphaMode === 'OPAQUE') {
          mat.alphaMode = 'BLEND';
        }
      } else {
        // Blender 4.2–5.x defaults `blend_method = 5` (Dithered) even on 100% opaque materials.
        // If Principled BSDF has unlinked Alpha = 1.0, keep it strictly OPAQUE.
        mat.alphaMode = 'OPAQUE';
      }

      const emission = evalColorSocket(findInput(node, ['Emission Color', 'Emission']));
      const emissionStrength = evalScalarSocket(findInput(node, ['Emission Strength']));
      mat.missingExternalTextures.push(...emission.missingPaths);
      const eStrength = emissionStrength.value ?? 1.0;
      if (emission.texture) {
        mat.emissiveTexture = emission.texture;
        mat.emissiveFactor = [1, 1, 1];
        mat.emissiveStrength = Math.max(0, eStrength);
      } else if (emission.color) {
        const er = Math.max(0, emission.color[0]);
        const eg = Math.max(0, emission.color[1]);
        const eb = Math.max(0, emission.color[2]);
        if (er > 1e-4 || eg > 1e-4 || eb > 1e-4) {
          const maxC = Math.max(er, eg, eb, 1.0);
          mat.emissiveFactor = [er / maxC, eg / maxC, eb / maxC];
          mat.emissiveStrength = maxC * Math.max(0, eStrength);
        }
      }

      const transmission = evalScalarSocket(findInput(node, ['Transmission Weight', 'Transmission']));
      if (transmission.value !== null && transmission.value > 0.001) {
        mat.transmissionFactor = clamp01(transmission.value);
      }

      const ior = evalScalarSocket(findInput(node, ['IOR']));
      if (ior.value !== null && ior.value > 0) mat.ior = ior.value;

      const clearcoat = evalScalarSocket(findInput(node, ['Coat Weight', 'Clearcoat']));
      if (clearcoat.value !== null && clearcoat.value > 0.001) {
        mat.clearcoatFactor = clamp01(clearcoat.value);
      }
      const clearcoatRough = evalScalarSocket(findInput(node, ['Coat Roughness', 'Clearcoat Roughness']));
      if (clearcoatRough.value !== null) {
        mat.clearcoatRoughness = clamp01(clearcoatRough.value);
      }

      const spec = evalScalarSocket(findInput(node, ['Specular IOR Level', 'Specular']));
      if (spec.value !== null) {
        mat.specularFactor = clamp01(spec.value);
      }

      const sssWeight = evalScalarSocket(findInput(node, ['Subsurface Weight', 'Subsurface']));
      if (sssWeight.value !== null && sssWeight.value > 0.001) {
        mat.subsurfaceWeight = clamp01(sssWeight.value);
      }
      const sssScale = evalScalarSocket(findInput(node, ['Subsurface Scale']));
      if (sssScale.value !== null && sssScale.value > 0) {
        mat.subsurfaceScale = sssScale.value;
      }
      const sssRadSock = findInput(node, ['Subsurface Radius']);
      if (sssRadSock?.defaultVector) {
        mat.subsurfaceRadius = [
          Math.max(0, sssRadSock.defaultVector[0]),
          Math.max(0, sssRadSock.defaultVector[1]),
          Math.max(0, sssRadSock.defaultVector[2]),
        ];
      }

      const sheen = evalScalarSocket(findInput(node, ['Sheen Weight', 'Sheen']));
      if (sheen.value !== null && sheen.value > 0.001) {
        mat.sheenWeight = clamp01(sheen.value);
      }
      const sheenRough = evalScalarSocket(findInput(node, ['Sheen Roughness']));
      if (sheenRough.value !== null) {
        mat.sheenRoughness = clamp01(sheenRough.value);
      }

      const normal = evalNormalSocket(findInput(node, ['Normal']));
      mat.missingExternalTextures.push(...normal.missingPaths);
      if (normal.texture) {
        mat.normalTexture = normal.texture;
        mat.normalScale = normal.scale;
      }
      return;
    }

    if (node.idname === 'ShaderNodeEeveeSpecular') {
      const baseColor = evalColorSocket(findInput(node, ['Base Color']));
      mat.missingExternalTextures.push(...baseColor.missingPaths);
      if (baseColor.texture) {
        mat.baseColorTexture = baseColor.texture;
        mat.baseColorTransform = baseColor.transform;
        mat.baseColorFactor = [1, 1, 1, 1];
      } else if (baseColor.color) {
        mat.baseColorFactor = [
          clamp01(baseColor.color[0]),
          clamp01(baseColor.color[1]),
          clamp01(baseColor.color[2]),
          1.0,
        ];
      }

      const roughness = evalScalarSocket(findInput(node, ['Roughness']));
      mat.missingExternalTextures.push(...roughness.missingPaths);
      if (roughness.texture) {
        mat.roughnessTexture = roughness.texture;
        mat.roughnessFactor = 1.0;
      } else if (roughness.value !== null) {
        mat.roughnessFactor = clamp01(roughness.value);
      }

      const specCol = evalColorSocket(findInput(node, ['Specular']));
      if (specCol.color) {
        const specLum = Math.max(specCol.color[0], specCol.color[1], specCol.color[2]);
        mat.specularFactor = clamp01(specLum * 4.0 + 0.35);
      }

      const transp = evalScalarSocket(findInput(node, ['Transparency']));
      if (transp.value !== null && transp.value > 0.001) {
        mat.baseColorFactor[3] = clamp01(1 - transp.value);
        if (mat.alphaMode === 'OPAQUE') mat.alphaMode = 'BLEND';
      }

      const emis = evalColorSocket(findInput(node, ['Emissive Color']));
      if (emis.color && (emis.color[0] > 1e-4 || emis.color[1] > 1e-4 || emis.color[2] > 1e-4)) {
        mat.emissiveFactor = [clamp01(emis.color[0]), clamp01(emis.color[1]), clamp01(emis.color[2])];
        mat.emissiveStrength = 1.0;
      }

      const cc = evalScalarSocket(findInput(node, ['Clear Coat']));
      if (cc.value !== null && cc.value > 0.001) mat.clearcoatFactor = clamp01(cc.value);
      const ccR = evalScalarSocket(findInput(node, ['Clear Coat Roughness']));
      if (ccR.value !== null) mat.clearcoatRoughness = clamp01(ccR.value);

      const normal = evalNormalSocket(findInput(node, ['Normal']));
      mat.missingExternalTextures.push(...normal.missingPaths);
      if (normal.texture) {
        mat.normalTexture = normal.texture;
        mat.normalScale = normal.scale;
      }
      return;
    }

    if (node.idname === 'ShaderNodeEmission') {
      const col = evalColorSocket(findInput(node, ['Color']));
      const str = evalScalarSocket(findInput(node, ['Strength']));
      mat.missingExternalTextures.push(...col.missingPaths);
      const strength = Math.max(0, str.value ?? 1.0);
      mat.baseColorFactor = [0, 0, 0, 1];
      if (col.texture) {
        mat.emissiveTexture = col.texture;
        mat.emissiveFactor = [1, 1, 1];
        mat.emissiveStrength = strength;
      } else if (col.color) {
        mat.emissiveFactor = [clamp01(col.color[0]), clamp01(col.color[1]), clamp01(col.color[2])];
        mat.emissiveStrength = strength;
      }
      return;
    }

    if (node.idname === 'ShaderNodeBsdfDiffuse') {
      const col = evalColorSocket(findInput(node, ['Color']));
      const rough = evalScalarSocket(findInput(node, ['Roughness']));
      mat.missingExternalTextures.push(...col.missingPaths);
      if (col.texture) {
        mat.baseColorTexture = col.texture;
        mat.baseColorFactor = [1, 1, 1, 1];
      } else if (col.color) {
        mat.baseColorFactor = [clamp01(col.color[0]), clamp01(col.color[1]), clamp01(col.color[2]), 1];
      }
      mat.metallicFactor = 0;
      mat.roughnessFactor = clamp01(rough.value ?? 0.9);
      return;
    }

    if (node.idname === 'ShaderNodeBsdfGlossy') {
      const col = evalColorSocket(findInput(node, ['Color']));
      const rough = evalScalarSocket(findInput(node, ['Roughness']));
      mat.missingExternalTextures.push(...col.missingPaths);
      if (col.texture) {
        mat.baseColorTexture = col.texture;
        mat.baseColorFactor = [1, 1, 1, 1];
      } else if (col.color) {
        mat.baseColorFactor = [clamp01(col.color[0]), clamp01(col.color[1]), clamp01(col.color[2]), 1];
      }
      mat.metallicFactor = 1.0;
      mat.roughnessFactor = clamp01(rough.value ?? 0.2);
      return;
    }

    if (node.idname === 'ShaderNodeBsdfGlass' || node.idname === 'ShaderNodeBsdfRefraction') {
      const col = evalColorSocket(findInput(node, ['Color']));
      const rough = evalScalarSocket(findInput(node, ['Roughness']));
      const ior = evalScalarSocket(findInput(node, ['IOR']));
      if (col.color) {
        mat.baseColorFactor = [
          clamp01(col.color[0]),
          clamp01(col.color[1]),
          clamp01(col.color[2]),
          node.idname === 'ShaderNodeBsdfRefraction' ? 0.14 : 1.0,
        ];
      } else if (node.idname === 'ShaderNodeBsdfRefraction') {
        mat.baseColorFactor = [0.95, 0.98, 1.0, 0.14];
      }
      mat.metallicFactor = 0;
      mat.roughnessFactor = clamp01(rough.value ?? 0.05);
      mat.transmissionFactor = 0.95;
      mat.ior = ior.value ?? 1.45;
      if (node.idname === 'ShaderNodeBsdfRefraction') {
        mat.alphaMode = 'BLEND';
      }
      return;
    }

    if (
      node.idname === 'ShaderNodeBsdfTranslucent' ||
      node.idname === 'ShaderNodeSubsurfaceScattering'
    ) {
      const col = evalColorSocket(findInput(node, ['Color']));
      mat.missingExternalTextures.push(...col.missingPaths);
      if (col.texture) {
        mat.baseColorTexture = col.texture;
        mat.baseColorFactor = [1, 1, 1, 1];
      } else if (col.color) {
        mat.baseColorFactor = [clamp01(col.color[0]), clamp01(col.color[1]), clamp01(col.color[2]), 1];
      }
      mat.metallicFactor = 0;
      mat.roughnessFactor = node.idname === 'ShaderNodeBsdfTranslucent' ? 0.72 : 0.65;
      return;
    }

    if (node.idname === 'ShaderNodeBsdfHairPrincipled') {
      const stor =
        node.storagePointer !== 0n
          ? readPointerStruct(file, node.storagePointer, 'NodeShaderHairPrincipled', tree.ownerAddress)
          : null;
      const param = stor?.int('parametrization', node.custom1) ?? node.custom1;
      const col = evalColorSocket(findInput(node, ['Color']));
      const rough = evalScalarSocket(findInput(node, ['Roughness']));
      mat.missingExternalTextures.push(...col.missingPaths);

      if (param === 1) {
        // Melanin concentration -> Chiang 2016 physically based hair color fallback
        const mel = Math.max(0, Math.min(1, evalScalarSocket(findInput(node, ['Melanin'])).value ?? 0.5));
        const red = Math.max(0, Math.min(1, evalScalarSocket(findInput(node, ['Melanin Redness'])).value ?? 0.5));
        const tint = evalColorSocket(findInput(node, ['Tint'])).color ?? [1, 1, 1, 1];
        const m2 = mel * mel * 2.2;
        const ar = 0.419 * (1 - red) + 0.187 * red;
        const ag = 0.697 * (1 - red) + 0.400 * red;
        const ab = 1.370 * (1 - red) + 1.050 * red;
        mat.baseColorFactor = [
          clamp01(Math.exp(-m2 * ar) * tint[0]),
          clamp01(Math.exp(-m2 * ag) * tint[1]),
          clamp01(Math.exp(-m2 * ab) * tint[2]),
          1.0,
        ];
      } else if (col.texture) {
        mat.baseColorTexture = col.texture;
        mat.baseColorTransform = col.transform;
        mat.baseColorFactor = [1, 1, 1, 1];
      } else if (col.color) {
        mat.baseColorFactor = [
          clamp01(col.color[0]),
          clamp01(col.color[1]),
          clamp01(col.color[2]),
          1.0,
        ];
      }
      mat.metallicFactor = 0;
      mat.roughnessFactor = clamp01(rough.value ?? 0.38);
      mat.doubleSided = true;
      return;
    }

    if (node.idname === 'ShaderNodeBsdfTransparent') {
      mat.baseColorFactor = [1, 1, 1, 0];
      mat.alphaMode = 'BLEND';
    }
  };

  evalShaderNode(startNodeAddr, 0);
}
