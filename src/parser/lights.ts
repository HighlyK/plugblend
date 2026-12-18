import { readBlockStruct, readPointerStruct } from './sdna.js';
import type { BlendAreaLightShape, BlendFile, BlendLightData } from '../core/types.js';

const LIGHT_TYPE_NAMES: Record<number, string> = {
  0: 'POINT',
  1: 'SUN',
  2: 'SPOT',
  3: 'HEMI',
  4: 'AREA',
};

const AREA_SHAPE_NAMES: Record<number, BlendAreaLightShape> = {
  0: 'SQUARE',
  1: 'RECTANGLE',
  4: 'DISK',
  5: 'ELLIPSE',
};

/**
 * Converts blackbody color temperature in Kelvin (1000K..40000K) to linear RGB
 * using Tanner Helland's approximation followed by sRGB -> linear decoding.
 */
export function kelvinToLinearRgb(kelvin: number): [number, number, number] {
  const temp = Math.max(1000, Math.min(40000, kelvin)) / 100;
  let r: number;
  let g: number;
  let b: number;

  if (temp <= 66) {
    r = 255;
    g = 99.4708025861 * Math.log(temp) - 161.1195681661;
    b = temp <= 19 ? 0 : 138.5177312231 * Math.log(temp - 10) - 305.0447927307;
  } else {
    r = 329.698727446 * Math.pow(temp - 60, -0.1332047592);
    g = 288.1221695283 * Math.pow(temp - 60, -0.0755148492);
    b = 255;
  }

  const srgbToLinear = (c: number) => {
    const v = Math.max(0, Math.min(1, c / 255));
    return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
  };

  return [srgbToLinear(r), srgbToLinear(g), srgbToLinear(b)];
}

/**
 * Evaluates a Light's shader node tree (e.g. `ShaderNodeOutputLight <- ShaderNodeEmission <- ShaderNodeBlackbody`).
 */
function evaluateLightNodeTree(
  file: BlendFile,
  nodeTreeAddr: bigint,
): {
  emissionColor?: [number, number, number];
  emissionStrength?: number;
  blackbodyKelvin?: number;
} {
  const nt = readPointerStruct(file, nodeTreeAddr, 'bNodeTree');
  if (!nt) return {};

  const offsetMap = new Map<number, bigint>();
  for (const blk of file.blocks) offsetMap.set(blk.dataOffset, blk.oldAddress);

  interface LNode {
    addr: bigint;
    idname: string;
    inputs: Array<{
      addr: bigint;
      name: string;
      type: number;
      floatVal: number | null;
      rgbaVal: [number, number, number, number] | null;
    }>;
  }

  const nodes = new Map<bigint, LNode>();
  for (const nr of nt.listBase('nodes', 'bNode')) {
    const addr = offsetMap.get(nr.baseOffset);
    if (!addr) continue;
    const inputs = [];
    for (const sr of nr.listBase('inputs', 'bNodeSocket')) {
      const sAddr = offsetMap.get(sr.baseOffset);
      if (!sAddr) continue;
      const stype = sr.int('type', -1);
      const dv = sr.ptr('default_value');
      let floatVal: number | null = null;
      let rgbaVal: [number, number, number, number] | null = null;
      if (dv !== 0n) {
        if (stype === 0) {
          floatVal = readPointerStruct(file, dv, 'bNodeSocketValueFloat')?.float('value', 0) ?? null;
        } else if (stype === 2) {
          const arr = readPointerStruct(file, dv, 'bNodeSocketValueRGBA')?.floatArray('value') ?? [];
          if (arr.length >= 4) rgbaVal = [arr[0], arr[1], arr[2], arr[3]];
        }
      }
      inputs.push({ addr: sAddr, name: sr.string('name'), type: stype, floatVal, rgbaVal });
    }
    nodes.set(addr, { addr, idname: nr.string('idname'), inputs });
  }

  const links = new Map<bigint, bigint>();
  for (const lr of nt.listBase('links', 'bNodeLink')) {
    const fn = lr.ptr('fromnode');
    const ts = lr.ptr('tosock');
    if (fn !== 0n && ts !== 0n) links.set(ts, fn);
  }

  const output = Array.from(nodes.values()).find((n) => n.idname === 'ShaderNodeOutputLight');
  if (!output) return {};
  const surf = output.inputs.find((s) => s.name === 'Surface');
  if (!surf) return {};
  const surfSrcAddr = links.get(surf.addr);
  if (!surfSrcAddr) return {};
  const surfNode = nodes.get(surfSrcAddr);
  if (!surfNode || surfNode.idname !== 'ShaderNodeEmission') return {};

  const strengthSock = surfNode.inputs.find((s) => s.name === 'Strength');
  const colorSock = surfNode.inputs.find((s) => s.name === 'Color');
  const emissionStrength = strengthSock?.floatVal ?? 1.0;

  let emissionColor: [number, number, number] | undefined;
  let blackbodyKelvin: number | undefined;

  if (colorSock) {
    const colorSrcAddr = links.get(colorSock.addr);
    const colorSrc = colorSrcAddr ? nodes.get(colorSrcAddr) : undefined;
    if (colorSrc && colorSrc.idname === 'ShaderNodeBlackbody') {
      const tempSock = colorSrc.inputs.find((s) => s.name === 'Temperature');
      blackbodyKelvin = tempSock?.floatVal ?? 6500;
      emissionColor = kelvinToLinearRgb(blackbodyKelvin);
    } else if (colorSock.rgbaVal) {
      emissionColor = [colorSock.rgbaVal[0], colorSock.rgbaVal[1], colorSock.rgbaVal[2]];
    }
  }

  return { emissionColor, emissionStrength, blackbodyKelvin };
}

/**
 * Extracts all `LA` (`Light` / legacy `Lamp`) blocks supporting POINT, SUN, SPOT, AREA,
 * and node-driven emission / blackbody lights.
 */
export function extractLights(file: BlendFile): Map<bigint, BlendLightData> {
  const lights = new Map<bigint, BlendLightData>();
  const blocks = file.blocksByCode.get('LA') ?? [];

  for (const block of blocks) {
    const la = readBlockStruct(file, block);
    if (!la) continue;

    const name = la.idName(true) || `Light_${block.oldAddress.toString(16)}`;
    const typeCode = la.int('type', 0);
    const blenderType = LIGHT_TYPE_NAMES[typeCode] ?? `TYPE_${typeCode}`;

    let r = Math.max(0, la.float('r', 1));
    let g = Math.max(0, la.float('g', 1));
    let b = Math.max(0, la.float('b', 1));
    const energy = Math.max(0, la.float('energy', 1));
    const shadowSoftSize = Math.max(
      0,
      la.float('shadow_soft_size', la.float('radius', la.float('area_size', 0.1))),
    );
    const sunAngle = Math.max(0, la.float('sun_angle', 0.00918));
    const useNodes = la.int('use_nodes', 0) !== 0;

    let nodeEmissionColor: [number, number, number] | undefined;
    let nodeEmissionStrength: number | undefined;
    let blackbodyKelvin: number | undefined;

    if (useNodes) {
      const ntAddr = la.ptr('nodetree');
      if (ntAddr !== 0n) {
        const evalRes = evaluateLightNodeTree(file, ntAddr);
        nodeEmissionColor = evalRes.emissionColor;
        nodeEmissionStrength = evalRes.emissionStrength;
        blackbodyKelvin = evalRes.blackbodyKelvin;
        if (nodeEmissionColor) {
          r *= nodeEmissionColor[0];
          g *= nodeEmissionColor[1];
          b *= nodeEmissionColor[2];
        }
      }
    }

    const effectiveEnergy = energy * (nodeEmissionStrength ?? 1.0);

    let type: 'point' | 'directional' | 'spot' | 'area';
    let intensity: number;
    let innerConeAngle: number | undefined;
    let outerConeAngle: number | undefined;
    let areaShape: BlendAreaLightShape | undefined;
    let areaSize: number | undefined;
    let areaSizeY: number | undefined;

    if (typeCode === 1) {
      // SUN -> directional
      type = 'directional';
      intensity = effectiveEnergy;
    } else if (typeCode === 2) {
      // SPOT
      type = 'spot';
      intensity = effectiveEnergy / (4 * Math.PI);
      const spotSize = la.float('spotsize', Math.PI / 4);
      const spotBlend = Math.min(1, Math.max(0, la.float('spotblend', 0.15)));
      outerConeAngle = Math.min(Math.PI / 2 - 1e-4, Math.max(1e-3, spotSize * 0.5));
      innerConeAngle = outerConeAngle * (1 - spotBlend);
    } else if (typeCode === 4) {
      // AREA -> true area light (hydrated as THREE.RectAreaLight + fallback point in KHR_lights_punctual)
      type = 'area';
      const shapeCode = la.int('area_shape', 0);
      areaShape = AREA_SHAPE_NAMES[shapeCode] ?? 'SQUARE';
      areaSize = Math.max(0.01, la.float('area_size', 1.0));
      areaSizeY =
        areaShape === 'RECTANGLE' || areaShape === 'ELLIPSE'
          ? Math.max(0.01, la.float('area_sizey', areaSize))
          : areaSize;
      // Convert Blender radiant flux (Watts) over area into luminous intensity (nit-like scale for RectAreaLight)
      const areaM2 = Math.max(0.001, areaSize * areaSizeY);
      intensity = effectiveEnergy / (Math.PI * areaM2);
    } else {
      // POINT / HEMI fallback
      type = 'point';
      intensity = effectiveEnergy / (4 * Math.PI);
    }

    lights.set(block.oldAddress, {
      name,
      address: block.oldAddress,
      type,
      color: [r, g, b],
      intensity,
      innerConeAngle,
      outerConeAngle,
      shadowSoftSize,
      sunAngle,
      areaShape,
      areaSize,
      areaSizeY,
      useNodes,
      nodeEmissionColor,
      nodeEmissionStrength,
      blackbodyKelvin,
      blenderType,
      blenderEnergy: energy,
    });
  }

  return lights;
}
