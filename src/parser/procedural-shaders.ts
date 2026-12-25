import { readPointerStruct, resolveBlock } from './sdna.js';
import type {
  BlendFile,
  BlendImageData,
  ColorRampStop,
  ProceduralLinkIR,
  ProceduralNodeIR,
  ProceduralNodeSocketIR,
  ProceduralShaderIR,
} from '../core/types.js';

/** Blender `DNA_node_types.h`: `NODE_MUTED = (1 << 9) = 0x200` (512). */
const NODE_MUTED_FLAG = 0x200;

const PROCEDURAL_GENERATOR_NODES = new Set([
  'ShaderNodeTexNoise',
  'ShaderNodeTexVoronoi',
  'ShaderNodeTexWave',
  'ShaderNodeTexChecker',
  'ShaderNodeTexGradient',
  'ShaderNodeTexMagic',
  'ShaderNodeTexBrick',
  'ShaderNodeTexMusgrave',
  'ShaderNodeTexWhiteNoise',
  'ShaderNodeFresnel',
  'ShaderNodeLayerWeight',
  'ShaderNodeAmbientOcclusion',
  'ShaderNodeNewGeometry',
  'ShaderNodeAttribute',
  'ShaderNodeVertexColor',
  'ShaderNodeMixShader',
  'ShaderNodeAddShader',
  'ShaderNodeEmission',
  'ShaderNodeBsdfTransparent',
  'ShaderNodeBsdfGlass',
  'ShaderNodeBsdfRefraction',
  'ShaderNodeBsdfTranslucent',
  'ShaderNodeSubsurfaceScattering',
  'ShaderNodeBsdfHairPrincipled',
  'ShaderNodeHairInfo',
  'ShaderNodeRGBCurve',
  'ShaderNodeVectorRotate',
  'GeometryNodeInputSceneTime',
  'ShaderNodeMath',
  'ShaderNodeVectorMath',
  'ShaderNodeMapRange',
  'ShaderNodeValToRGB',
  'ShaderNodeGroup',
]);

function mapSocketType(typeCode: number): ProceduralNodeSocketIR['type'] {
  switch (typeCode) {
    case 0:
      return 'float';
    case 1:
      return 'vector';
    case 2:
      return 'rgba';
    case 3:
      return 'shader';
    case 4:
      return 'boolean';
    case 6:
      return 'int';
    default:
      return 'unknown';
  }
}

function readColorBand(
  file: BlendFile,
  addr: bigint,
  ownerAddress: bigint,
): ProceduralNodeIR['colorRamp'] | undefined {
  if (addr === 0n) return undefined;
  const cb = readPointerStruct(file, addr, 'ColorBand', ownerAddress);
  if (!cb) return undefined;
  const tot = Math.max(0, Math.min(32, cb.int('tot', 0)));
  const ipotype = cb.int('ipotype', 0);
  const dataField = cb.field('data');
  const cbDataStruct = file.dna.structsByName.get('CBData');
  if (!dataField || !cbDataStruct || tot === 0) return undefined;

  const rOff = cbDataStruct.fieldMap.get('r')?.offset ?? 0;
  const gOff = cbDataStruct.fieldMap.get('g')?.offset ?? 4;
  const bOff = cbDataStruct.fieldMap.get('b')?.offset ?? 8;
  const aOff = cbDataStruct.fieldMap.get('a')?.offset ?? 12;
  const posOff = cbDataStruct.fieldMap.get('pos')?.offset ?? 16;
  const le = file.header.endianness === 'little';
  const stops: ColorRampStop[] = [];
  const { view: cbView, offset: cbBase } = file.source.sliceView(
    cb.baseOffset + dataField.offset,
    tot * cbDataStruct.size,
  );

  for (let i = 0; i < tot; i++) {
    const base = cbBase + i * cbDataStruct.size;
    stops.push({
      position: cbView.getFloat32(base + posOff, le),
      color: [
        cbView.getFloat32(base + rOff, le),
        cbView.getFloat32(base + gOff, le),
        cbView.getFloat32(base + bOff, le),
        cbView.getFloat32(base + aOff, le),
      ],
    });
  }
  stops.sort((a, b) => a.position - b.position);
  return { interpolation: ipotype, stops };
}

/**
 * Reads Blender `CurveMapping.cm[0..3]` (`[R, G, B, Combined]`) control points (`CurveMapPoint[]`)
 * so `ShaderNodeRGBCurve` compiles accurately in WebGL GLSL.
 */
function readCurveMapping(
  file: BlendFile,
  addr: bigint,
  ownerAddress: bigint,
): Array<Array<[number, number]>> | undefined {
  if (addr === 0n) return undefined;
  const cm = readPointerStruct(file, addr, 'CurveMapping', ownerAddress);
  if (!cm) return undefined;
  const cmField = cm.field('cm');
  const curveMapStruct = file.dna.structsByName.get('CurveMap');
  const ptStruct = file.dna.structsByName.get('CurveMapPoint');
  if (!cmField || !curveMapStruct || !ptStruct) return undefined;

  const totOff = curveMapStruct.fieldMap.get('totpoint')?.offset ?? 0;
  const curvePtrOff = curveMapStruct.fieldMap.get('curve')?.offset ?? -1;
  const xOff = ptStruct.fieldMap.get('x')?.offset ?? 0;
  const yOff = ptStruct.fieldMap.get('y')?.offset ?? 4;
  if (curvePtrOff < 0) return undefined;

  const le = file.header.endianness === 'little';
  const ptrSize = file.header.pointerSize;
  const curves: Array<Array<[number, number]>> = [];
  let hasAnyNonIdentity = false;

  for (let ch = 0; ch < 4; ch++) {
    const chBase = cm.baseOffset + cmField.offset + ch * curveMapStruct.size;
    const tot = Math.max(0, Math.min(32, file.source.getInt16(chBase + totOff, le)));
    const ptPtr =
      ptrSize === 8
        ? file.source.getBigUint64(chBase + curvePtrOff, le)
        : BigInt(file.source.getUint32(chBase + curvePtrOff, le));
    const pts: Array<[number, number]> = [];
    if (tot > 0 && ptPtr !== 0n) {
      const ptBlk = resolveBlock(file, ptPtr, cm.ownerAddress);
      if (ptBlk && ptBlk.size >= tot * ptStruct.size) {
        const { view, offset } = file.source.sliceView(ptBlk.dataOffset, tot * ptStruct.size);
        for (let i = 0; i < tot; i++) {
          const o = offset + i * ptStruct.size;
          const x = view.getFloat32(o + xOff, le);
          const y = view.getFloat32(o + yOff, le);
          if (Number.isFinite(x) && Number.isFinite(y)) {
            pts.push([x, y]);
            if (Math.abs(x - y) > 1e-3) hasAnyNonIdentity = true;
          }
        }
        pts.sort((a, b) => a[0] - b[0]);
      }
    }
    curves.push(pts);
  }
  return hasAnyNonIdentity ? curves : undefined;
}

function readSocketDefault(
  file: BlendFile,
  socketType: number,
  defaultValAddr: bigint,
  ownerAddress: bigint,
): number | number[] | boolean | null {
  if (defaultValAddr === 0n) return null;
  switch (socketType) {
    case 0:
      return (
        readPointerStruct(file, defaultValAddr, 'bNodeSocketValueFloat', ownerAddress)?.float(
          'value',
          0,
        ) ?? null
      );
    case 1: {
      const arr =
        readPointerStruct(file, defaultValAddr, 'bNodeSocketValueVector', ownerAddress)?.floatArray(
          'value',
        ) ?? [];
      return arr.length >= 3 ? [arr[0], arr[1], arr[2]] : null;
    }
    case 2: {
      const arr =
        readPointerStruct(file, defaultValAddr, 'bNodeSocketValueRGBA', ownerAddress)?.floatArray(
          'value',
        ) ?? [];
      return arr.length >= 4 ? [arr[0], arr[1], arr[2], arr[3]] : null;
    }
    case 4: {
      const b = readPointerStruct(file, defaultValAddr, 'bNodeSocketValueBoolean', ownerAddress);
      return b ? b.int('value', 0) !== 0 : null;
    }
    case 6:
      return (
        readPointerStruct(file, defaultValAddr, 'bNodeSocketValueInt', ownerAddress)?.int(
          'value',
          0,
        ) ?? null
      );
    default:
      return null;
  }
}

interface RawFlatGraph {
  nodes: ProceduralNodeIR[];
  links: ProceduralLinkIR[];
  outputNodeId: string | null;
  hasProceduralGenerator: boolean;
  groupInputNodes: ProceduralNodeIR[];
  groupOutputNodes: ProceduralNodeIR[];
}

function serializeTreeInternal(
  file: BlendFile,
  nodeTreeAddr: bigint,
  images: Map<bigint, BlendImageData>,
  ownerAddress: bigint,
  prefix: string,
  depth: number,
): RawFlatGraph | null {
  if (nodeTreeAddr === 0n || depth > 5) return null;
  const nt = readPointerStruct(file, nodeTreeAddr, 'bNodeTree', ownerAddress);
  if (!nt) return null;
  const treeOwner = nt.ownerAddress;

  const nodes: ProceduralNodeIR[] = [];
  const nodeIdByAddr = new Map<bigint, string>();
  const socketIdentByAddr = new Map<bigint, string>();
  const groupNodeSubtrees = new Map<string, { idPtr: bigint; node: ProceduralNodeIR }>();
  const groupInputNodes: ProceduralNodeIR[] = [];
  const groupOutputNodes: ProceduralNodeIR[] = [];
  let outputNodeId: string | null = null;
  let hasProceduralGenerator = false;

  const nodeReaders = nt.listBase('nodes', 'bNode');
  let counter = 0;

  for (const nr of nodeReaders) {
    const addr = nr.blockAddress;
    if (!addr) continue;

    const id = `${prefix}n${counter++}`;
    const idname = nr.string('idname');
    const name = nr.string('name') || idname;
    const isMuted = (nr.int('flag', 0) & NODE_MUTED_FLAG) !== 0;
    nodeIdByAddr.set(addr, id);

    if (PROCEDURAL_GENERATOR_NODES.has(idname) && !isMuted) {
      hasProceduralGenerator = true;
    }

    const readSockets = (field: 'inputs' | 'outputs'): ProceduralNodeSocketIR[] => {
      const list: ProceduralNodeSocketIR[] = [];
      for (const sr of nr.listBase(field, 'bNodeSocket')) {
        const sAddr = sr.blockAddress;
        const sName = sr.string('name');
        const sIdent = sr.string('identifier') || sName;
        if (sAddr) socketIdentByAddr.set(sAddr, sIdent);
        const stype = sr.int('type', -1);
        list.push({
          name: sName,
          identifier: sIdent,
          type: mapSocketType(stype),
          // Read default_value on BOTH inputs and outputs so ShaderNodeRGB, ShaderNodeValue,
          // and FunctionNodeInputVector preserve their live Blender values!
          defaultValue: readSocketDefault(file, stype, sr.ptr('default_value'), treeOwner),
        });
      }
      return list;
    };

    const nodeIR: ProceduralNodeIR = {
      id,
      idname,
      name,
      custom1: nr.int('custom1', 0),
      custom2: nr.int('custom2', 0),
      ...(isMuted ? { muted: true } : {}),
      inputs: readSockets('inputs'),
      outputs: readSockets('outputs'),
    };

    const idPtr = nr.ptr('id');
    if (idname === 'ShaderNodeTexImage' && idPtr !== 0n) {
      const img = images.get(idPtr);
      if (img) {
        nodeIR.imageName = img.name;
        nodeIR.imageAddress = img.address.toString(16);
      }
    } else if (idname === 'ShaderNodeGroup' && idPtr !== 0n && !isMuted) {
      groupNodeSubtrees.set(id, { idPtr, node: nodeIR });
    }

    const storagePtr = nr.ptr('storage');
    if (idname === 'ShaderNodeValToRGB' && storagePtr !== 0n) {
      nodeIR.colorRamp = readColorBand(file, storagePtr, treeOwner);
    } else if (idname === 'ShaderNodeRGBCurve' && storagePtr !== 0n) {
      nodeIR.rgbCurves = readCurveMapping(file, storagePtr, treeOwner);
    } else if (idname === 'ShaderNodeVertexColor' && storagePtr !== 0n) {
      const vcs = readPointerStruct(file, storagePtr, 'NodeShaderVertexColor', treeOwner);
      nodeIR.attributeName = vcs?.string('layer_name') ?? '';
    } else if (idname === 'ShaderNodeMapping' && storagePtr !== 0n) {
      const tm = readPointerStruct(file, storagePtr, 'TexMapping', treeOwner);
      if (tm) {
        const loc = tm.floatArray('loc');
        const rot = tm.floatArray('rot');
        const scl = tm.floatArray('size');
        nodeIR.texMapping = {
          loc: [loc[0] ?? 0, loc[1] ?? 0, loc[2] ?? 0],
          rot: [rot[0] ?? 0, rot[1] ?? 0, rot[2] ?? 0],
          scale: [scl[0] ?? 1, scl[1] ?? 1, scl[2] ?? 1],
          type: tm.int('type', 0),
        };
      }
    } else if (idname === 'ShaderNodeTexNoise' && storagePtr !== 0n) {
      const ns = readPointerStruct(file, storagePtr, 'NodeTexNoise', treeOwner);
      nodeIR.noiseDimensions = ns?.int('dimensions', 3) ?? 3;
    } else if (idname === 'ShaderNodeTexVoronoi' && storagePtr !== 0n) {
      const vs = readPointerStruct(file, storagePtr, 'NodeTexVoronoi', treeOwner);
      nodeIR.voronoiFeature = vs?.int('feature', 0) ?? 0;
      nodeIR.voronoiDistance = vs?.int('distance', 0) ?? 0;
    } else if (idname === 'ShaderNodeTexWave' && storagePtr !== 0n) {
      const ws = readPointerStruct(file, storagePtr, 'NodeTexWave', treeOwner);
      nodeIR.waveType = ws?.int('wave_type', 0) ?? 0;
      nodeIR.waveProfile = ws?.int('wave_profile', 0) ?? 0;
    } else if (idname === 'ShaderNodeTexGradient' && storagePtr !== 0n) {
      const gs = readPointerStruct(file, storagePtr, 'NodeTexGradient', treeOwner);
      nodeIR.gradientType = gs?.int('gradient_type', 0) ?? 0;
    } else if (idname === 'ShaderNodeAttribute' && storagePtr !== 0n) {
      const as = readPointerStruct(file, storagePtr, 'NodeShaderAttribute', treeOwner);
      nodeIR.attributeName = as?.string('name') ?? '';
    } else if (idname === 'ShaderNodeUVMap' && storagePtr !== 0n) {
      const us = readPointerStruct(file, storagePtr, 'NodeShaderUVMap', treeOwner);
      nodeIR.uvMapName = us?.string('uv_map') ?? '';
    } else if (idname === 'ShaderNodeMix' && storagePtr !== 0n) {
      const ms = readPointerStruct(file, storagePtr, 'NodeShaderMix', treeOwner);
      if (ms) {
        nodeIR.mixDataType = ms.int('data_type', 0);
        nodeIR.mixBlendType = ms.int('blend_type', 0);
        nodeIR.mixClampResult = ms.int('clamp_result', 0) !== 0;
      }
    } else if (idname === 'ShaderNodeBsdfHairPrincipled' && storagePtr !== 0n) {
      const hs = readPointerStruct(file, storagePtr, 'NodeShaderHairPrincipled', treeOwner);
      if (hs && hs.has('parametrization')) {
        nodeIR.custom1 = hs.int('parametrization', nodeIR.custom1);
      }
    } else if (idname === 'ShaderNodeMapRange') {
      const mr = storagePtr !== 0n ? readPointerStruct(file, storagePtr, 'NodeMapRange', treeOwner) : null;
      if (mr) {
        nodeIR.mapRangeClamp = mr.int('clamp', nodeIR.custom1) !== 0;
        nodeIR.mapRangeInterpolation = mr.int('interpolation_type', nodeIR.custom2);
      } else {
        nodeIR.mapRangeClamp = nodeIR.custom1 !== 0;
        nodeIR.mapRangeInterpolation = nodeIR.custom2;
      }
    }

    if (idname === 'NodeGroupInput') groupInputNodes.push(nodeIR);
    if (idname === 'NodeGroupOutput') groupOutputNodes.push(nodeIR);

    nodes.push(nodeIR);
  }

  let links: ProceduralLinkIR[] = [];
  for (const lr of nt.listBase('links', 'bNodeLink')) {
    const fn = lr.ptr('fromnode');
    const fs = lr.ptr('fromsock');
    const tn = lr.ptr('tonode');
    const ts = lr.ptr('tosock');
    const fromNode = nodeIdByAddr.get(fn);
    const toNode = nodeIdByAddr.get(tn);
    if (!fromNode || !toNode) continue;
    links.push({
      fromNode,
      fromSocket: socketIdentByAddr.get(fs) ?? '',
      toNode,
      toSocket: socketIdentByAddr.get(ts) ?? '',
    });
  }

  // Pick the best active Material Output (prefer connected Surface with target ALL=0 > EEVEE=1 > CYCLES=2)
  const matOutputs = nodes.filter((n) => n.idname === 'ShaderNodeOutputMaterial' && !n.muted);
  if (matOutputs.length > 0) {
    const scoreOutput = (o: ProceduralNodeIR): number => {
      const hasSurface = links.some((l) => l.toNode === o.id && l.toSocket === 'Surface');
      const targetScore = o.custom1 === 0 ? 3 : o.custom1 === 1 ? 2 : 1; // ALL > EEVEE > CYCLES
      return (hasSurface ? 10 : 0) + targetScore;
    };
    matOutputs.sort((a, b) => scoreOutput(b) - scoreOutput(a));
    outputNodeId = matOutputs[0].id;
  }

  // Inline `ShaderNodeGroup` subtrees cleanly so nested Blender shader groups compile natively!
  if (groupNodeSubtrees.size > 0 && depth < 4) {
    const groupNodesById = new Set<string>();
    const extraNodes: ProceduralNodeIR[] = [];
    const rewrittenLinks: ProceduralLinkIR[] = [];

    // Pre-index outer links into/out of group nodes
    const incomingToGroup = new Map<string, ProceduralLinkIR>();
    for (const l of links) {
      if (groupNodeSubtrees.has(l.toNode)) {
        incomingToGroup.set(`${l.toNode}:${l.toSocket}`, l);
      }
    }

    const groupOutputResolvers = new Map<string, ProceduralLinkIR>();

    for (const [gId, { idPtr, node: gNode }] of groupNodeSubtrees.entries()) {
      const sub = serializeTreeInternal(file, idPtr, images, 0n, `${gId}_`, depth + 1);
      if (!sub || sub.nodes.length === 0) continue;
      groupNodesById.add(gId);
      if (sub.hasProceduralGenerator) hasProceduralGenerator = true;

      // Map inner GroupInput output socket identifiers -> outer incoming link OR default value
      const subGroupInIds = new Set(sub.groupInputNodes.map((n) => n.id));
      const subGroupOutIds = new Set(sub.groupOutputNodes.map((n) => n.id));
      const subNodesById = new Map(sub.nodes.map((n) => [n.id, n]));

      for (const sn of sub.nodes) {
        if (!subGroupInIds.has(sn.id) && !subGroupOutIds.has(sn.id)) {
          extraNodes.push(sn);
        }
      }

      // Wire inner links
      for (const sl of sub.links) {
        if (subGroupInIds.has(sl.fromNode)) {
          // Match by identifier or name on outer `gNode.inputs`
          const giNode = subNodesById.get(sl.fromNode);
          const giSock = giNode?.outputs.find(
            (s) => s.identifier === sl.fromSocket || s.name === sl.fromSocket,
          );
          const outerSock = gNode.inputs.find(
            (s) =>
              s.identifier === sl.fromSocket ||
              (giSock && (s.name === giSock.name || s.identifier === giSock.identifier)),
          );
          const outerLink = outerSock
            ? incomingToGroup.get(`${gId}:${outerSock.identifier}`) ??
              incomingToGroup.get(`${gId}:${outerSock.name}`)
            : undefined;
          if (outerLink) {
            rewrittenLinks.push({
              fromNode: outerLink.fromNode,
              fromSocket: outerLink.fromSocket,
              toNode: sl.toNode,
              toSocket: sl.toSocket,
            });
          } else if (outerSock && outerSock.defaultValue !== null) {
            // Propagate group input default value onto target inner node socket
            const dstNode = subNodesById.get(sl.toNode);
            const dstSock = dstNode?.inputs.find(
              (s) => s.identifier === sl.toSocket || s.name === sl.toSocket,
            );
            if (dstSock) dstSock.defaultValue = outerSock.defaultValue;
          }
          continue;
        }

        if (subGroupOutIds.has(sl.toNode)) {
          const goNode = subNodesById.get(sl.toNode);
          const goSock = goNode?.inputs.find(
            (s) => s.identifier === sl.toSocket || s.name === sl.toSocket,
          );
          const outerOut = gNode.outputs.find(
            (s) =>
              s.identifier === sl.toSocket ||
              (goSock && (s.name === goSock.name || s.identifier === goSock.identifier)),
          );
          if (outerOut) {
            groupOutputResolvers.set(`${gId}:${outerOut.identifier}`, sl);
            groupOutputResolvers.set(`${gId}:${outerOut.name}`, sl);
          }
          continue;
        }

        rewrittenLinks.push(sl);
      }
    }

    // Rewire ALL links (both outer `links` AND group-to-group `rewrittenLinks`!) whose
    // `fromNode` points to a flattened `ShaderNodeGroup` node, chasing multi-hop group chains!
    const combinedLinks: ProceduralLinkIR[] = [];
    for (const l of links) {
      if (groupNodesById.has(l.toNode)) continue; // already wired into inner subtree
      combinedLinks.push(l);
    }
    combinedLinks.push(...rewrittenLinks);

    const finalLinks: ProceduralLinkIR[] = [];
    for (const l of combinedLinks) {
      let curFromNode = l.fromNode;
      let curFromSocket = l.fromSocket;
      let hops = 0;
      while (groupNodesById.has(curFromNode) && hops++ < 16) {
        const innerSrc = groupOutputResolvers.get(`${curFromNode}:${curFromSocket}`);
        if (!innerSrc) {
          curFromNode = '';
          break;
        }
        curFromNode = innerSrc.fromNode;
        curFromSocket = innerSrc.fromSocket;
      }
      if (curFromNode) {
        finalLinks.push({
          fromNode: curFromNode,
          fromSocket: curFromSocket,
          toNode: l.toNode,
          toSocket: l.toSocket,
        });
      }
    }

    const keptNodes = nodes.filter((n) => !groupNodesById.has(n.id));
    keptNodes.push(...extraNodes);
    nodes.length = 0;
    nodes.push(...keptNodes);
    links = finalLinks;
  }

  return {
    nodes,
    links,
    outputNodeId,
    hasProceduralGenerator,
    groupInputNodes,
    groupOutputNodes,
  };
}

/**
 * Serializes a Blender material `bNodeTree` (recursively flattening `ShaderNodeGroup` subtrees)
 * into a clean, JSON-serializable Intermediate Representation (IR) for WebGL GLSL or WebGPU TSL.
 */
export function serializeProceduralShaderTree(
  file: BlendFile,
  materialName: string,
  nodeTreeAddr: bigint,
  images: Map<bigint, BlendImageData>,
  ownerAddress = 0n,
): ProceduralShaderIR | null {
  const flat = serializeTreeInternal(file, nodeTreeAddr, images, ownerAddress, '', 0);
  if (!flat || flat.nodes.length === 0) return null;

  return {
    materialName,
    isProcedural: flat.hasProceduralGenerator,
    outputNodeId: flat.outputNodeId,
    nodes: flat.nodes,
    links: flat.links,
  };
}
