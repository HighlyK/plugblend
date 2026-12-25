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
  if (branch.kind === 'sky' && branch.sky) {
    const sky = new Sky();
    sky.scale.setScalar(1000);
    const uniforms = sky.material.uniforms;
    uniforms['turbidity'].value = Math.max(1, Math.min(20, branch.sky.turbidity || 2.5));
    uniforms['rayleigh'].value = Math.max(0.1, Math.min(4, (branch.sky.airDensity || 1) * 2));
    uniforms['mieCoefficient'].value = 0.005 * (branch.sky.dustDensity || 1);
    uniforms['mieDirectionalG'].value = 0.8;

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
    // Three.js Preetham Sky PMREM is SDR-clamped (~3x dimmer than Cycles physical Nishita Sky radiance)
    threeScene.environmentIntensity =
      world.environment.kind === 'sky'
        ? Math.max(0.45, Math.min(2.2, world.environment.strength * 3.0))
        : world.environment.strength;
    if (world.environment.rotationEuler) {
      const [rx, ry, rz] = world.environment.rotationEuler;
      threeScene.environmentRotation.set(rx, rz, -ry);
    }
  }

  // Cycles Nishita/Preetham Sky with sunDisc emits a physical directional sun that PMREM clips;
  // add a matching directional sun light so sky-lit scenes receive warm solar key illumination.
  if (world.environment.kind === 'sky' && world.environment.sky && world.environment.sky.sunDisc !== false) {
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
