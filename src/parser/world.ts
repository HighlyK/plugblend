import { readBlockStruct, readPointerStruct } from './sdna.js';
import type {
  BlendFile,
  BlendImageData,
  BlendSkySettings,
  BlendWorldBranch,
  BlendWorldData,
  ColorRampStop,
} from '../core/types.js';

interface WorldSocket {
  addr: bigint;
  name: string;
  identifier: string;
  type: number;
  floatVal: number | null;
  vecVal: [number, number, number] | null;
  rgbaVal: [number, number, number, number] | null;
}

interface WorldNode {
  addr: bigint;
  idname: string;
  idPtr: bigint;
  storagePtr: bigint;
  inputs: WorldSocket[];
  outputs: WorldSocket[];
}

const SKY_MODEL_NAMES: Record<number, BlendSkySettings['model']> = {
  0: 'PREETHAM',
  1: 'HOSEK_WILKIE',
  2: 'NISHITA',
};

function readSocketList(
  file: BlendFile,
  nodeReader: NonNullable<ReturnType<typeof readBlockStruct>>,
  field: 'inputs' | 'outputs',
  ownerAddress: bigint,
): WorldSocket[] {
  const out: WorldSocket[] = [];
  for (const sr of nodeReader.listBase(field, 'bNodeSocket')) {
    const addr = sr.blockAddress;
    if (!addr) continue;
    const stype = sr.int('type', -1);
    const dv = sr.ptr('default_value');
    let floatVal: number | null = null;
    let vecVal: [number, number, number] | null = null;
    let rgbaVal: [number, number, number, number] | null = null;
    if (dv !== 0n) {
      if (stype === 0) {
        floatVal = readPointerStruct(file, dv, 'bNodeSocketValueFloat', ownerAddress)?.float('value', 0) ?? null;
      } else if (stype === 1) {
        const arr = readPointerStruct(file, dv, 'bNodeSocketValueVector', ownerAddress)?.floatArray('value') ?? [];
        if (arr.length >= 3) vecVal = [arr[0], arr[1], arr[2]];
      } else if (stype === 2) {
        const arr = readPointerStruct(file, dv, 'bNodeSocketValueRGBA', ownerAddress)?.floatArray('value') ?? [];
        if (arr.length >= 4) rgbaVal = [arr[0], arr[1], arr[2], arr[3]];
      }
    }
    out.push({
      addr,
      name: sr.string('name'),
      identifier: sr.string('identifier'),
      type: stype,
      floatVal,
      vecVal,
      rgbaVal,
    });
  }
  return out;
}

/**
 * Extracts all `WO` (World) blocks, evaluating `ShaderNodeOutputWorld`, `ShaderNodeBackground`,
 * `ShaderNodeTexEnvironment` (+ `ShaderNodeMapping` rotation), `ShaderNodeTexSky` (Nishita/Preetham/Hosek-Wilkie),
 * and `ShaderNodeLightPath` (`Is Camera Ray`) splits into separate lighting environment & camera background.
 */
export function extractWorlds(
  file: BlendFile,
  images: Map<bigint, BlendImageData>,
): Map<bigint, BlendWorldData> {
  const worlds = new Map<bigint, BlendWorldData>();
  const worldBlocks = file.blocksByCode.get('WO') ?? [];
  if (worldBlocks.length === 0) return worlds;

  for (const block of worldBlocks) {
    const wo = readBlockStruct(file, block);
    if (!wo) continue;

    const name = wo.idName(true) || `World_${block.oldAddress.toString(16)}`;
    const horizonColor: [number, number, number] = [
      Math.max(0, wo.float('horr', 0.05)),
      Math.max(0, wo.float('horg', 0.05)),
      Math.max(0, wo.float('horb', 0.05)),
    ];
    const useNodes = wo.int('use_nodes', 0) !== 0;

    let environment: BlendWorldBranch = {
      kind: 'solid',
      color: [...horizonColor],
      strength: 1.0,
    };
    let cameraBackground: BlendWorldBranch | null = null;
    let hasLightPathSplit = false;

    const ntAddr = wo.ptr('nodetree');
    if (useNodes && ntAddr !== 0n) {
      const nt = readPointerStruct(file, ntAddr, 'bNodeTree', wo.ownerAddress);
      if (nt) {
        const treeOwner = nt.ownerAddress;
        const nodes = new Map<bigint, WorldNode>();
        for (const nr of nt.listBase('nodes', 'bNode')) {
          const addr = nr.blockAddress;
          if (!addr) continue;
          nodes.set(addr, {
            addr,
            idname: nr.string('idname'),
            idPtr: nr.ptr('id'),
            storagePtr: nr.ptr('storage'),
            inputs: readSocketList(file, nr, 'inputs', treeOwner),
            outputs: readSocketList(file, nr, 'outputs', treeOwner),
          });
        }

        const linkByTo = new Map<bigint, { fromNode: bigint; fromSock: bigint }>();
        for (const lr of nt.listBase('links', 'bNodeLink')) {
          const fn = lr.ptr('fromnode');
          const fs = lr.ptr('fromsock');
          const ts = lr.ptr('tosock');
          if (fn !== 0n && ts !== 0n) linkByTo.set(ts, { fromNode: fn, fromSock: fs });
        }

        const evalMappingRotation = (vecSock: WorldSocket | undefined): [number, number, number] | undefined => {
          if (!vecSock) return undefined;
          const lk = linkByTo.get(vecSock.addr);
          if (!lk) return undefined;
          const src = nodes.get(lk.fromNode);
          if (!src || src.idname !== 'ShaderNodeMapping') return undefined;
          // Socket-driven (Blender 2.81+)
          const rotSock = src.inputs.find((s) => s.name === 'Rotation');
          if (rotSock?.vecVal) return [...rotSock.vecVal];
          // Legacy TexMapping storage
          if (src.storagePtr !== 0n) {
            const tm = readPointerStruct(file, src.storagePtr, 'TexMapping');
            const rot = tm?.floatArray('rot') ?? [];
            if (rot.length >= 3) return [rot[0], rot[1], rot[2]];
          }
          return undefined;
        };

        const resolveColorSource = (
          sock: WorldSocket | undefined,
          depth = 0,
        ): { node: WorldNode | undefined; strengthScale: number; colorScale: [number, number, number] } => {
          if (!sock || depth > 8) {
            return { node: undefined, strengthScale: 1, colorScale: [1, 1, 1] };
          }
          const lk = linkByTo.get(sock.addr);
          if (!lk) return { node: undefined, strengthScale: 1, colorScale: [1, 1, 1] };
          const src = nodes.get(lk.fromNode);
          if (!src) return { node: undefined, strengthScale: 1, colorScale: [1, 1, 1] };

          if (
            src.idname === 'ShaderNodeTexEnvironment' ||
            src.idname === 'ShaderNodeTexSky' ||
            src.idname === 'ShaderNodeValToRGB'
          ) {
            return { node: src, strengthScale: 1, colorScale: [1, 1, 1] };
          }

          if (src.idname === 'ShaderNodeHueSaturation') {
            const val = src.inputs.find((s) => s.name === 'Value')?.floatVal ?? 1.0;
            const fac = src.inputs.find((s) => s.name === 'Fac' || s.name === 'Factor')?.floatVal ?? 1.0;
            const mul = Math.max(0.05, 1.0 + (val - 1.0) * Math.max(0, Math.min(1, fac)));
            const inner = resolveColorSource(src.inputs.find((s) => s.name === 'Color'), depth + 1);
            return {
              node: inner.node,
              strengthScale: inner.strengthScale * mul,
              colorScale: inner.colorScale,
            };
          }

          if (
            src.idname === 'ShaderNodeBrightContrast' ||
            src.idname === 'ShaderNodeGamma' ||
            src.idname === 'ShaderNodeRGBCurve' ||
            src.idname === 'ShaderNodeInvert'
          ) {
            const inner = resolveColorSource(src.inputs.find((s) => s.name === 'Color'), depth + 1);
            return inner;
          }

          if (src.idname === 'ShaderNodeMixRGB' || src.idname === 'ShaderNodeMix') {
            const colInputs = src.inputs.filter(
              (s) => s.type === 2 || s.name === 'Color1' || s.name === 'Color2' || s.name === 'A' || s.name === 'B',
            );
            for (const ci of colInputs) {
              const inner = resolveColorSource(ci, depth + 1);
              if (inner.node) return inner;
            }
          }

          return { node: src, strengthScale: 1, colorScale: [1, 1, 1] };
        };

        const evalBackgroundNode = (nodeAddr: bigint, depth = 0): BlendWorldBranch => {
          if (depth > 8) return { kind: 'solid', color: [...horizonColor], strength: 1.0 };
          const node = nodes.get(nodeAddr);
          if (!node) return { kind: 'solid', color: [...horizonColor], strength: 1.0 };

          if (node.idname === 'ShaderNodeBackground' || node.idname === 'ShaderNodeEmission') {
            const colorSock = node.inputs.find((s) => s.name === 'Color');
            const strengthSock = node.inputs.find((s) => s.name === 'Strength');
            const baseStrength = Math.max(0, strengthSock?.floatVal ?? 1.0);
            const fallbackColor: [number, number, number] = colorSock?.rgbaVal
              ? [colorSock.rgbaVal[0], colorSock.rgbaVal[1], colorSock.rgbaVal[2]]
              : [...horizonColor];

            const resolved = resolveColorSource(colorSock, 0);
            const colorSrc = resolved.node;
            const strength = Math.max(0, baseStrength * resolved.strengthScale);

            if (colorSrc?.idname === 'ShaderNodeTexEnvironment') {
              const img = colorSrc.idPtr !== 0n ? images.get(colorSrc.idPtr) : undefined;
              const rot = evalMappingRotation(colorSrc.inputs.find((s) => s.name === 'Vector'));
              return {
                kind: 'environment',
                color: fallbackColor,
                strength,
                imageAddress: img?.address ?? null,
                imageName: img?.name,
                imagePath: img?.filepath,
                rotationEuler: rot,
              };
            }

            if (colorSrc?.idname === 'ShaderNodeValToRGB' && colorSrc.storagePtr !== 0n) {
              const band = readPointerStruct(file, colorSrc.storagePtr, 'ColorBand', treeOwner);
              if (band) {
                const tot = Math.max(0, Math.min(32, band.int('tot', 0)));
                const dataField = band.field('data');
                const cbStruct = file.dna.structsByName.get('CBData');
                const stops: ColorRampStop[] = [];
                if (dataField && cbStruct && tot > 0) {
                  const rOff = cbStruct.fieldMap.get('r')?.offset ?? 0;
                  const gOff = cbStruct.fieldMap.get('g')?.offset ?? 4;
                  const bOff = cbStruct.fieldMap.get('b')?.offset ?? 8;
                  const aOff = cbStruct.fieldMap.get('a')?.offset ?? 12;
                  const posOff = cbStruct.fieldMap.get('pos')?.offset ?? 16;
                  const le = file.header.endianness === 'little';
                  const { view: cbView, offset: cbBase } = file.source.sliceView(
                    band.baseOffset + dataField.offset,
                    tot * cbStruct.size,
                  );
                  for (let i = 0; i < tot; i++) {
                    const elemOff = cbBase + i * cbStruct.size;
                    stops.push({
                      position: cbView.getFloat32(elemOff + posOff, le),
                      color: [
                        Math.max(0, cbView.getFloat32(elemOff + rOff, le)),
                        Math.max(0, cbView.getFloat32(elemOff + gOff, le)),
                        Math.max(0, cbView.getFloat32(elemOff + bOff, le)),
                        Math.max(0, Math.min(1, cbView.getFloat32(elemOff + aOff, le))),
                      ],
                    });
                  }
                  stops.sort((a, b) => a.position - b.position);
                }
                if (stops.length >= 2) {
                  const mid = stops[Math.floor(stops.length / 2)].color;
                  return {
                    kind: 'gradient',
                    color: [mid[0], mid[1], mid[2]],
                    strength,
                    gradientStops: stops,
                  };
                }
              }
            }

            if (colorSrc?.idname === 'ShaderNodeTexSky') {
              const skyStor =
                colorSrc.storagePtr !== 0n
                  ? readPointerStruct(file, colorSrc.storagePtr, 'NodeTexSky', treeOwner)
                  : null;
              const modelCode = skyStor?.int('sky_model', 2) ?? 2;
              const dirArr = skyStor?.floatArray('sun_direction') ?? [];
              const sunElevation = skyStor?.float('sun_elevation', 0.2618) ?? 0.2618; // ~15 deg
              const sunRotation = skyStor?.float('sun_rotation', 0) ?? 0;
              // In Blender 2.9–5.3, Nishita / Single-Scattering (2) & Multiple-Scattering (3)
              // parameterize the sun via sun_elevation + sun_rotation while leaving sun_direction at [0,0,1].
              const isPhysicalSky = modelCode >= 2;
              const hasExplicitDir =
                !isPhysicalSky &&
                dirArr.length >= 3 &&
                Math.hypot(dirArr[0], dirArr[1], dirArr[2]) > 1e-4;
              const sunDirection: [number, number, number] = hasExplicitDir
                ? [dirArr[0], dirArr[1], dirArr[2]]
                : [
                    Math.cos(sunElevation) * Math.sin(sunRotation),
                    Math.cos(sunElevation) * Math.cos(sunRotation),
                    Math.sin(sunElevation),
                  ];
              const dustDensity = skyStor?.has('aerosol_density')
                ? skyStor.float('aerosol_density', 1.0)
                : skyStor?.float('dust_density', 1.0) ?? 1.0;
              return {
                kind: 'sky',
                color: fallbackColor,
                strength,
                sky: {
                  model: SKY_MODEL_NAMES[modelCode] ?? 'NISHITA',
                  sunDirection,
                  sunElevation,
                  sunRotation,
                  sunIntensity: skyStor?.float('sun_intensity', 1.0) ?? 1.0,
                  altitude: skyStor?.float('altitude', 0) ?? 0,
                  airDensity: skyStor?.float('air_density', 1.0) ?? 1.0,
                  dustDensity,
                  ozoneDensity: skyStor?.float('ozone_density', 1.0) ?? 1.0,
                  turbidity: skyStor?.float('turbidity', 2.2) ?? 2.2,
                  groundAlbedo: skyStor?.float('ground_albedo', 0.3) ?? 0.3,
                  sunDisc: (skyStor?.int('sun_disc', 1) ?? 1) !== 0,
                },
              };
            }

            return {
              kind: 'solid',
              color: fallbackColor,
              strength,
            };
          }

          if (node.idname === 'ShaderNodeMixShader') {
            const facSock = node.inputs.find((s) => s.name === 'Fac');
            const shaderInputs = node.inputs.filter((s) => s.type === 3 || s.name === 'Shader');
            const s1 = shaderInputs[0] ? linkByTo.get(shaderInputs[0].addr) : undefined;
            const s2 = shaderInputs[1] ? linkByTo.get(shaderInputs[1].addr) : undefined;

            // Detect Light Path -> Is Camera Ray split!
            const facLink = facSock ? linkByTo.get(facSock.addr) : undefined;
            if (facLink) {
              const facNode = nodes.get(facLink.fromNode);
              const facOutSock = facNode?.outputs.find((o) => o.addr === facLink.fromSock);
              if (
                facNode?.idname === 'ShaderNodeLightPath' &&
                (facOutSock?.name === 'Is Camera Ray' || facOutSock?.identifier === 'Is Camera Ray')
              ) {
                hasLightPathSplit = true;
                // Fac=0 -> lighting rays (Shader 1); Fac=1 -> camera rays (Shader 2)
                const envBranch = s1 ? evalBackgroundNode(s1.fromNode, depth + 1) : environment;
                const camBranch = s2 ? evalBackgroundNode(s2.fromNode, depth + 1) : null;
                cameraBackground = camBranch;
                return envBranch;
              }
            }

            const fac = facSock?.floatVal ?? 0.5;
            const chosen = fac >= 0.5 && s2 ? s2 : s1 ?? s2;
            if (chosen) return evalBackgroundNode(chosen.fromNode, depth + 1);
          }

          return { kind: 'solid', color: [...horizonColor], strength: 1.0 };
        };

        const output = Array.from(nodes.values()).find((n) => n.idname === 'ShaderNodeOutputWorld');
        const surfSock = output?.inputs.find((s) => s.name === 'Surface');
        const surfLink = surfSock ? linkByTo.get(surfSock.addr) : undefined;
        if (surfLink) {
          environment = evalBackgroundNode(surfLink.fromNode, 0);
        }
      }
    }

    worlds.set(block.oldAddress, {
      name,
      address: block.oldAddress,
      useNodes,
      horizonColor,
      environment,
      cameraBackground,
      hasLightPathSplit,
    });
  }

  return worlds;
}
