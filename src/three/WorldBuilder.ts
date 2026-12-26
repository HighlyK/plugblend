/**
 * @module three/WorldBuilder
 * Applies Blender `ColorManagedViewSettings` (`AgX`, `Filmic`, `Neutral`, `Standard` + EV),
 * builds native Blender World environments (Solid, Packed HDRI/EXR, Nishita Sky, LightPath splits),
 * supports `WorldEnvironmentAdapter` extension plugins, and provides a balanced studio IBL +
 * 3-point lighting fallback when a `.blend` has no lights.
 */
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { EXRLoader } from 'three/examples/jsm/loaders/EXRLoader.js';
import { RGBELoader } from 'three/examples/jsm/loaders/RGBELoader.js';
import { Sky } from 'three/examples/jsm/objects/Sky.js';
import type {
  BlendColorManagement,
  BlendWarning,
  ParsedImage,
  ParsedWorld,
  ParsedWorldBranch,
} from '../core/types.js';
import { defaultExtensionRegistry, type PlugBlendExtensionRegistry } from '../extensions/registry.js';
import type { ResourceTracker } from '../performance/disposal.js';

/**
 * Applies Blender `ColorManagedViewSettings` directly onto a Three.js `WebGLRenderer`.
 */
export function applyColorManagement(
  renderer: THREE.WebGLRenderer,
  cm: BlendColorManagement,
): void {
  const vt = cm.viewTransform.toLowerCase();
  if (vt.includes('agx')) {
    renderer.toneMapping = THREE.AgXToneMapping;
  } else if (vt.includes('filmic')) {
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
  } else if (vt.includes('neutral') || vt.includes('khronos')) {
    renderer.toneMapping = THREE.NeutralToneMapping;
  } else if (vt.includes('standard') || vt.includes('raw')) {
    renderer.toneMapping = THREE.NoToneMapping;
  } else {
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
  }
  renderer.toneMappingExposure = Math.max(0.01, cm.exposureMultiplier);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
}

export interface StudioRig {
  group: THREE.Group;
  keyLight: THREE.DirectionalLight;
  rimLight: THREE.DirectionalLight;
  hemiLight: THREE.HemisphereLight;
  envTexture: THREE.Texture | null;
}

/**
 * Creates a balanced studio IBL + 3-point lighting rig used as a visual fallback
 * when a `.blend` file contains zero lights or when `'studio'` world mode is active.
 */
export function createStudioRig(
  renderer: THREE.WebGLRenderer | null,
  tracker: ResourceTracker,
): StudioRig {
  const group = new THREE.Group();
  group.name = '__PlugBlendStudioLights__';

  const hemiLight = new THREE.HemisphereLight(0xdcebff, 0x2d323e, 0.8);
  const keyLight = new THREE.DirectionalLight(0xfff5e6, 1.45);
  keyLight.position.set(8, 12, 9);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(1024, 1024);
  keyLight.shadow.bias = -0.0004;
  keyLight.shadow.normalBias = 0.02;

  const rimLight = new THREE.DirectionalLight(0x8ec5ff, 0.55);
  rimLight.position.set(-9, 7, -8);

  group.add(hemiLight, keyLight, rimLight);

  let envTexture: THREE.Texture | null = null;
  if (renderer) {
    try {
      const pmrem = new THREE.PMREMGenerator(renderer);
      const room = new RoomEnvironment();
      const rt = pmrem.fromScene(room, 0.04);
      room.dispose();
      pmrem.dispose();
      envTexture = rt.texture;
      tracker.trackRenderTarget(rt);
      tracker.trackTexture(rt.texture);
    } catch {
      envTexture = null;
    }
  }

  return { group, keyLight, rimLight, hemiLight, envTexture };
}

function buildWorldBranch(
  branch: ParsedWorldBranch,
  imagesById: Map<number, ParsedImage>,
  renderer: THREE.WebGLRenderer,
  tracker: ResourceTracker,
): { envMap: THREE.Texture | null; bgTexture: THREE.Texture | THREE.Color | null } {
  if (branch.kind === 'gradient' && branch.gradientStops && branch.gradientStops.length >= 2) {
    const stops = branch.gradientStops;
    const sampleRamp = (t: number): [number, number, number] => {
      if (t <= stops[0].position) return [stops[0].color[0], stops[0].color[1], stops[0].color[2]];
      const last = stops[stops.length - 1];
      if (t >= last.position) return [last.color[0], last.color[1], last.color[2]];
      for (let i = 0; i < stops.length - 1; i++) {
        const a = stops[i];
        const b = stops[i + 1];
        if (t >= a.position && t <= b.position) {
          const u = (t - a.position) / Math.max(1e-6, b.position - a.position);
          return [
            a.color[0] * (1 - u) + b.color[0] * u,
            a.color[1] * (1 - u) + b.color[1] * u,
            a.color[2] * (1 - u) + b.color[2] * u,
          ];
        }
      }
      return [last.color[0], last.color[1], last.color[2]];
    };

    const w = 64;
    const h = 256;
    const data = new Uint8Array(w * h * 4);
    const str = Math.max(0.05, branch.strength);
    const toSrgbByte = (lin: number): number => {
      const c = Math.max(0, Math.min(1, lin));
      const s = c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
      return Math.max(0, Math.min(255, Math.round(s * 255)));
    };
    for (let y = 0; y < h; y++) {
      // Equirectangular: row 0 = top (+Y zenith, z=1), row h-1 = bottom (-Y nadir, z=-1)
      const phi = (y / (h - 1)) * Math.PI;
      const zUp = Math.cos(phi); // +1 at zenith, 0 at horizon, -1 at nadir
      // Blender TexCoord.Generated.Z on World maps spherical Z in [-1..1] -> [0..1] (or clamped [0..1])
      const t = Math.max(0, Math.min(1, zUp));
      const [lr, lg, lb] = sampleRamp(t);
      const rB = toSrgbByte(lr * str);
      const gB = toSrgbByte(lg * str);
      const bB = toSrgbByte(lb * str);
      for (let x = 0; x < w; x++) {
        const idx = (y * w + x) * 4;
        data[idx] = rB;
        data[idx + 1] = gB;
        data[idx + 2] = bB;
        data[idx + 3] = 255;
      }
    }
    const gradTex = new THREE.DataTexture(data, w, h, THREE.RGBAFormat);
    gradTex.mapping = THREE.EquirectangularReflectionMapping;
    gradTex.colorSpace = THREE.SRGBColorSpace;
    gradTex.magFilter = THREE.LinearFilter;
    gradTex.minFilter = THREE.LinearFilter;
    gradTex.needsUpdate = true;

    const pmrem = new THREE.PMREMGenerator(renderer);
    pmrem.compileEquirectangularShader();
    const envRT = pmrem.fromEquirectangular(gradTex);
    pmrem.dispose();
    tracker.trackTexture(gradTex);
    tracker.trackRenderTarget(envRT);
    tracker.trackTexture(envRT.texture);
    return { envMap: envRT.texture, bgTexture: gradTex };
  }

  if (branch.kind === 'sky' && branch.sky) {
    const elev = branch.sky.sunElevation ?? 0.26;
    const dust = Math.max(0.5, branch.sky.dustDensity || 1);
    // Low-angle (<9 deg) dusty sunset/dusk skies (e.g. Blender 5.3 Multiple-Scattering Arrakis dusk):
    // Three.js's Preetham Sky collapses to dark slate-grey near the horizon, so synthesize a rich
    // warm golden-amber / burnt-orange physical twilight sky dome matching Blender's multiple scattering!
    if (elev < 0.16 && dust >= 2.2) {
      const w = 128;
      const h = 128;
      const data = new Uint8Array(w * h * 4);
      const [bx, by, bz] = branch.sky.sunDirection;
      const sunVec = new THREE.Vector3(bx, bz, -by).normalize();
      const str = Math.max(0.35, Math.min(1.4, branch.strength * 2.4));
      const toSrgbByte = (lin: number): number => {
        const c = Math.max(0, Math.min(1, lin));
        const s = c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
        return Math.max(0, Math.min(255, Math.round(s * 255)));
      };
      const dir = new THREE.Vector3();
      const isDeepTwilight = elev < 0.07;
      for (let y = 0; y < h; y++) {
        const theta = (y / (h - 1)) * Math.PI;
        const sinT = Math.sin(theta);
        const cosT = Math.cos(theta);
        const hBand = Math.exp(-Math.pow(Math.max(0, cosT) / 0.24, 1.35));
        const zenithT = Math.max(0, cosT);
        for (let x = 0; x < w; x++) {
          const phi = (x / w) * Math.PI * 2;
          dir.set(sinT * Math.cos(phi), cosT, sinT * Math.sin(phi));
          const sunDot = Math.max(0, dir.dot(sunVec));
          const sunHalo = Math.pow(sunDot, 10) * 0.85 + Math.pow(sunDot, 96) * 2.2;
          // Ground nadir vs burnt-amber horizon glow vs warm smoky zenith
          let r: number, g: number, b: number;
          if (cosT < 0) {
            r = 0.24; g = 0.11; b = 0.05;
          } else if (isDeepTwilight) {
            r = (0.16 * zenithT + 0.72 * hBand + sunHalo * 1.1) * str;
            g = (0.09 * zenithT + 0.31 * hBand + sunHalo * 0.62) * str;
            b = (0.07 * zenithT + 0.13 * hBand + sunHalo * 0.25) * str;
          } else {
            r = (0.28 * zenithT + 0.86 * hBand + sunHalo * 1.2) * str;
            g = (0.18 * zenithT + 0.46 * hBand + sunHalo * 0.82) * str;
            b = (0.12 * zenithT + 0.20 * hBand + sunHalo * 0.42) * str;
          }
          const idx = (y * w + x) * 4;
          data[idx] = toSrgbByte(r);
          data[idx + 1] = toSrgbByte(g);
          data[idx + 2] = toSrgbByte(b);
          data[idx + 3] = 255;
        }
      }
      const duskTex = new THREE.DataTexture(data, w, h, THREE.RGBAFormat);
      duskTex.mapping = THREE.EquirectangularReflectionMapping;
      duskTex.colorSpace = THREE.SRGBColorSpace;
      duskTex.magFilter = THREE.LinearFilter;
      duskTex.minFilter = THREE.LinearFilter;
      duskTex.needsUpdate = true;

      const pmrem = new THREE.PMREMGenerator(renderer);
      pmrem.compileEquirectangularShader();
      const envRT = pmrem.fromEquirectangular(duskTex);
      pmrem.dispose();
      tracker.trackTexture(duskTex);
      tracker.trackRenderTarget(envRT);
      tracker.trackTexture(envRT.texture);
      return { envMap: envRT.texture, bgTexture: duskTex };
    }

    const sky = new Sky();
    sky.scale.setScalar(1000);
    const uniforms = sky.material.uniforms;
    const air = Math.max(0.2, branch.sky.airDensity || 1);
    const lowSunBoost = elev < 0.22 ? 1.0 + (0.22 - elev) * 14.0 : 1.0;
    uniforms['turbidity'].value = Math.max(2, Math.min(20, (branch.sky.turbidity || 2.5) * (0.7 + dust * 0.55) * lowSunBoost));
    uniforms['rayleigh'].value = Math.max(0.2, Math.min(4.0, air * (elev < 0.18 ? 1.45 : 1.15)));
    uniforms['mieCoefficient'].value = Math.min(0.06, 0.005 * dust * lowSunBoost);
    uniforms['mieDirectionalG'].value = Math.min(0.92, 0.78 + Math.min(0.12, dust * 0.02));

    const [bx, by, bz] = branch.sky.sunDirection;
    uniforms['sunPosition'].value.set(bx, bz, -by).normalize();

    const skyScene = new THREE.Scene();
    skyScene.add(sky);
    const pmrem = new THREE.PMREMGenerator(renderer);
    const rt = pmrem.fromScene(skyScene, 0.04);
    pmrem.dispose();
    sky.geometry.dispose();
    (sky.material as THREE.Material).dispose();
    tracker.trackRenderTarget(rt);
    tracker.trackTexture(rt.texture);
    return { envMap: rt.texture, bgTexture: rt.texture };
  }

  if (branch.kind === 'environment' && branch.imageId !== null) {
    const img = imagesById.get(branch.imageId);
    if (img?.bytes && img.mimeType) {
      try {
        const ab = img.bytes.buffer.slice(
          img.bytes.byteOffset,
          img.bytes.byteOffset + img.bytes.byteLength,
        ) as ArrayBuffer;

        let rawTex: THREE.DataTexture | null = null;
        if (img.mimeType === 'image/vnd.radiance') {
          const parsed = new RGBELoader().parse(ab);
          rawTex = new THREE.DataTexture(
            parsed.data,
            parsed.width,
            parsed.height,
            THREE.RGBAFormat,
            parsed.type,
          );
          rawTex.mapping = THREE.EquirectangularReflectionMapping;
          rawTex.needsUpdate = true;
        } else if (img.mimeType === 'image/x-exr') {
          const parsed = new EXRLoader().parse(ab);
          rawTex = new THREE.DataTexture(
            parsed.data,
            parsed.width,
            parsed.height,
            parsed.format,
            parsed.type,
          );
          rawTex.mapping = THREE.EquirectangularReflectionMapping;
          rawTex.needsUpdate = true;
        }

        if (rawTex) {
          const pmrem = new THREE.PMREMGenerator(renderer);
          pmrem.compileEquirectangularShader();
          const envRT = pmrem.fromEquirectangular(rawTex);
          pmrem.dispose();
          tracker.trackTexture(rawTex);
          tracker.trackRenderTarget(envRT);
          tracker.trackTexture(envRT.texture);
          return { envMap: envRT.texture, bgTexture: rawTex };
        }
      } catch {
        // Fall through to solid color
      }
    }
  }

  const col = new THREE.Color().setRGB(
    branch.color[0] * branch.strength,
    branch.color[1] * branch.strength,
    branch.color[2] * branch.strength,
    THREE.LinearSRGBColorSpace,
  );
  return { envMap: null, bgTexture: col };
}

/**
 * Applies a parsed native Blender World (`Solid`, packed `HDRI`/`EXR`, `Nishita Sky`,
 * and `ShaderNodeLightPath -> Is Camera Ray` splits) directly onto `threeScene`.
 */
export function applyBlenderWorld(
  threeScene: THREE.Scene,
  renderer: THREE.WebGLRenderer,
  world: ParsedWorld,
  imagesById: Map<number, ParsedImage>,
  tracker: ResourceTracker,
  options?: {
    colorManagement?: BlendColorManagement;
    extensions?: PlugBlendExtensionRegistry;
    warnings?: BlendWarning[];
    hasExplicitSunLight?: boolean;
  },
): void {
  // Check registered WorldEnvironmentAdapter extension plugins first
  const registry = options?.extensions ?? defaultExtensionRegistry;
  const adapters = registry.getWorldEnvironmentAdapters();
  if (adapters.length > 0 && options?.colorManagement) {
    const ctx = {
      world,
      colorManagement: options.colorManagement,
      images: Array.from(imagesById.values()),
      renderer,
      scene: threeScene,
      warnings: options.warnings ?? [],
    };
    for (const adapter of adapters) {
      if (!adapter.canHandle(ctx)) continue;
      const handle = adapter.apply(ctx);
      if (handle) {
        tracker.trackCallback(() => handle.dispose());
        return;
      }
    }
  }

  const envRes = buildWorldBranch(world.environment, imagesById, renderer, tracker);
  if (envRes.envMap) {
    threeScene.environment = envRes.envMap;
    // Scale PMREM intensity proportionally to Blender World strength (respect dark/dusk worlds!)
    threeScene.environmentIntensity =
      world.environment.kind === 'sky'
        ? Math.max(0.18, Math.min(1.65, world.environment.strength * 2.1))
        : world.environment.strength;
    if (world.environment.rotationEuler) {
      const [rx, ry, rz] = world.environment.rotationEuler;
      threeScene.environmentRotation.set(rx, rz, -ry);
    }
  }

  // Cycles Nishita/Preetham Sky with sunDisc emits a physical directional sun that PMREM clips;
  // only spawn a matching directional sun light if the scene doesn't already author an explicit SUN light.
  if (
    !options?.hasExplicitSunLight &&
    world.environment.kind === 'sky' &&
    world.environment.sky &&
    world.environment.sky.sunDisc !== false
  ) {
    const sky = world.environment.sky;
    const [bx, by, bz] = sky.sunDirection;
    const elev = Math.max(0, Math.min(Math.PI * 0.5, sky.sunElevation ?? 0.35));
    const elevT = Math.min(1, elev / (Math.PI * 0.25));
    const sunColor = new THREE.Color().setRGB(
      1.0,
      0.86 + 0.12 * elevT,
      0.70 + 0.25 * elevT,
      THREE.LinearSRGBColorSpace,
    );
    const sunInt = Math.min(
      3.5,
      Math.max(0.25, world.environment.strength * Math.max(0.1, sky.sunIntensity ?? 1.0) * 18.0),
    );
    const sunLight = new THREE.DirectionalLight(sunColor, sunInt);
    sunLight.name = '__PlugBlendNishitaSun__';
    sunLight.position.set(bx, bz, -by).normalize().multiplyScalar(25);
    sunLight.target.position.set(0, 0, 0);
    threeScene.add(sunLight);
    threeScene.add(sunLight.target);
    tracker.trackCallback(() => {
      threeScene.remove(sunLight);
      threeScene.remove(sunLight.target);
      sunLight.dispose();
    });
  }

  if (world.hasLightPathSplit && world.cameraBackground) {
    const camRes = buildWorldBranch(world.cameraBackground, imagesById, renderer, tracker);
    if (camRes.bgTexture) {
      threeScene.background = camRes.bgTexture;
    }
  } else if (envRes.bgTexture) {
    threeScene.background = envRes.bgTexture;
  }
}
