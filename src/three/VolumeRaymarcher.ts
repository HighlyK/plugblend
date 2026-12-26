/**
 * @module three/VolumeRaymarcher
 * WebGL2 3D Volumetric Raymarching renderer for Blender `VOLUME` (`VO` / OpenVDB)
 * and Mantaflow GAS domains using `ShaderNodeVolumePrincipled` parameters
 * (Beer-Lambert absorption, Henyey-Greenstein phase scattering, procedural 3D
 * `Data3DTexture` curl-turbulent density/temperature fields, and Planckian
 * blackbody fire emission).
 */
import * as THREE from 'three';
import type { ParsedVolumeObject } from '../core/types.js';
import type { ResourceTracker } from '../performance/disposal.js';

let sharedNoiseVolume3D: THREE.Data3DTexture | null = null;

/** Fast deterministic 3D value-noise + FBM baked into a lightweight 32³ RGBA `Data3DTexture`. */
function getSharedVolumeNoise3D(): THREE.Data3DTexture {
  if (sharedNoiseVolume3D) return sharedNoiseVolume3D;
  const N = 32;
  const data = new Uint8Array(N * N * N * 4);

  const hash3 = (x: number, y: number, z: number, seed: number): number => {
    let h =
      Math.imul(x & 31, 374761393) ^
      Math.imul(y & 31, 668265263) ^
      Math.imul(z & 31, 2147483647) ^
      Math.imul(seed, 1274126177);
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  };

  const sampleTileNoise = (fx: number, fy: number, fz: number, freq: number, seed: number): number => {
    const px = ((fx * freq) % freq + freq) % freq;
    const py = ((fy * freq) % freq + freq) % freq;
    const pz = ((fz * freq) % freq + freq) % freq;
    const x0 = Math.floor(px);
    const y0 = Math.floor(py);
    const z0 = Math.floor(pz);
    const x1 = (x0 + 1) % freq;
    const y1 = (y0 + 1) % freq;
    const z1 = (z0 + 1) % freq;
    const tx = px - x0;
    const ty = py - y0;
    const tz = pz - z0;
    const sx = tx * tx * (3 - 2 * tx);
    const sy = ty * ty * (3 - 2 * ty);
    const sz = tz * tz * (3 - 2 * tz);

    const c000 = hash3(x0, y0, z0, seed);
    const c100 = hash3(x1, y0, z0, seed);
    const c010 = hash3(x0, y1, z0, seed);
    const c110 = hash3(x1, y1, z0, seed);
    const c001 = hash3(x0, y0, z1, seed);
    const c101 = hash3(x1, y0, z1, seed);
    const c011 = hash3(x0, y1, z1, seed);
    const c111 = hash3(x1, y1, z1, seed);

    const x00 = c000 + (c100 - c000) * sx;
    const x10 = c010 + (c110 - c010) * sx;
    const x01 = c001 + (c101 - c001) * sx;
    const x11 = c011 + (c111 - c011) * sx;
    const y0v = x00 + (x10 - x00) * sy;
    const y1v = x01 + (x11 - x01) * sy;
    return y0v + (y1v - y0v) * sz;
  };

  for (let z = 0; z < N; z++) {
    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        const fx = x / N;
        const fy = y / N;
        const fz = z / N;
        const n1 = sampleTileNoise(fx, fy, fz, 4, 11);
        const n2 = sampleTileNoise(fx, fy, fz, 8, 29);
        const n3 = sampleTileNoise(fx, fy, fz, 16, 73);
        const fbm = n1 * 0.54 + n2 * 0.30 + n3 * 0.16;
        const billow = Math.abs(sampleTileNoise(fx, fy, fz, 4, 97) * 2 - 1) * 0.65 + n2 * 0.35;
        const detail = n2 * 0.55 + n3 * 0.45;
        const idx = (z * N * N + y * N + x) * 4;
        data[idx] = Math.max(0, Math.min(255, Math.round(fbm * 255)));
        data[idx + 1] = Math.max(0, Math.min(255, Math.round(billow * 255)));
        data[idx + 2] = Math.max(0, Math.min(255, Math.round(detail * 255)));
        data[idx + 3] = 255;
      }
    }
  }

  const tex = new THREE.Data3DTexture(data, N, N, N);
  tex.format = THREE.RGBAFormat;
  tex.type = THREE.UnsignedByteType;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.wrapR = THREE.RepeatWrapping;
  tex.unpackAlignment = 1;
  tex.needsUpdate = true;
  sharedNoiseVolume3D = tex;
  return tex;
}

const VOLUME_VERT = /* glsl */ `
  varying vec3 vLocalPos;
  varying vec3 vWorldPos;
  void main() {
    vLocalPos = position;
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const VOLUME_FRAG = /* glsl */ `
  precision highp float;
  precision highp sampler3D;

  uniform sampler3D uNoise3D;
  uniform vec3 uCamLocal;
  uniform vec3 uColor;
  uniform vec3 uEmissionColor;
  uniform vec3 uBlackbodyTint;
  uniform vec3 uLightDir;
  uniform float uDensity;
  uniform float uAnisotropy;
  uniform float uEmissionStrength;
  uniform float uBlackbodyIntensity;
  uniform float uTime;
  uniform float uSeed;

  varying vec3 vLocalPos;
  varying vec3 vWorldPos;

  vec2 intersectBox(vec3 ro, vec3 rd) {
    vec3 invR = 1.0 / rd;
    vec3 tbot = invR * (vec3(-0.5) - ro);
    vec3 ttop = invR * (vec3(0.5) - ro);
    vec3 tmin = min(ttop, tbot);
    vec3 tmax = max(ttop, tbot);
    float t0 = max(max(tmin.x, tmin.y), tmin.z);
    float t1 = min(min(tmax.x, tmax.y), tmax.z);
    return vec2(max(t0, 0.0), t1);
  }

  // Approximate Planckian fire ramp (deep crimson -> amber -> white-hot core)
  vec3 blackbodyRamp(float temp) {
    float t = clamp(temp, 0.0, 1.0);
    vec3 c0 = vec3(0.42, 0.04, 0.005);
    vec3 c1 = vec3(0.96, 0.28, 0.02);
    vec3 c2 = vec3(1.00, 0.72, 0.22);
    vec3 c3 = vec3(1.00, 0.96, 0.84);
    if (t < 0.35) return mix(c0, c1, t / 0.35);
    if (t < 0.72) return mix(c1, c2, (t - 0.35) / 0.37);
    return mix(c2, c3, (t - 0.72) / 0.28);
  }

  float hgPhase(float cosTheta, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * 3.14159265 * pow(max(0.05, 1.0 + g2 - 2.0 * g * cosTheta), 1.5));
  }

  vec2 sampleVolumeField(vec3 p) {
    // p in [-0.5, 0.5]^3; plume expands gently upward with turbulent curl advection
    float h = clamp(p.y + 0.5, 0.0, 1.0);
    vec3 uv = p + 0.5;
    vec3 drift = vec3(uSeed * 0.17, -uTime * 0.14, uSeed * 0.31);
    vec3 nA = texture(uNoise3D, uv * 1.15 + drift).rgb;
    vec3 nB = texture(uNoise3D, uv * 2.45 + drift * 1.6 + (nA - 0.5) * 0.22).rgb;

    // Sculpt realistic billowing plume envelope (wider mushrooming top, grounded base)
    float radScale = mix(0.42, 0.50, smoothstep(0.0, 0.75, h));
    vec3 warped = p + (nA - 0.5) * 0.26 + (nB - 0.5) * 0.11;
    float radial = length(vec3(warped.x / radScale, (warped.y + 0.04) / 0.52, warped.z / radScale));
    float mask = smoothstep(1.0, 0.22, radial);
    float fbm = nA.r * 0.62 + nB.g * 0.28 + nB.b * 0.10;
    float density = max(0.0, (fbm - 0.26) * 2.2) * mask;

    // Hot turbulent fire core sits lower-center and flickers upward
    float coreDist = length(vec3(warped.x / 0.30, (warped.y + 0.12) / 0.36, warped.z / 0.30));
    float temp = smoothstep(0.95, 0.10, coreDist) * smoothstep(0.32, 0.85, fbm);
    return vec2(density, temp);
  }

  void main() {
    vec3 ro = uCamLocal;
    vec3 rd = normalize(vLocalPos - ro);
    vec2 hit = intersectBox(ro, rd);
    if (hit.y <= hit.x) discard;

    const int STEPS = 32;
    float marchLen = hit.y - hit.x;
    float stepSize = marchLen / float(STEPS);

    // Blue-noise-like screen-space jitter removes step banding cleanly
    float jitter = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
    float t = hit.x + jitter * stepSize;

    float transmittance = 1.0;
    vec3 accumLight = vec3(0.0);
    float cosTheta = dot(rd, normalize(uLightDir));
    float phase = mix(0.65, 1.35, clamp(hgPhase(cosTheta, clamp(uAnisotropy, -0.75, 0.75)) * 4.0, 0.0, 1.0));
    float fireWeight = max(uBlackbodyIntensity, uEmissionStrength * 0.35);

    for (int i = 0; i < STEPS; i++) {
      vec3 p = ro + rd * t;
      vec2 field = sampleVolumeField(p);
      float d = field.x * uDensity;

      if (d > 0.002) {
        // Two-tap directional self-shadowing toward sun/key light
        vec2 shadowTap = sampleVolumeField(p + normalize(uLightDir) * 0.14);
        float lightTrans = exp(-shadowTap.x * uDensity * 2.4);
        float powder = 1.0 - exp(-d * 3.0);
        vec3 scatter = uColor * (0.28 + 0.92 * lightTrans * phase * (0.45 + 0.55 * powder));

        // Fire blackbody + emissive glow
        vec3 emit = vec3(0.0);
        if (fireWeight > 0.001) {
          float heat = clamp(field.y * (1.0 + uBlackbodyIntensity * 0.45), 0.0, 1.0);
          emit += blackbodyRamp(heat) * uBlackbodyTint * (uBlackbodyIntensity * 2.4) * pow(heat, 1.35);
          emit += uEmissionColor * (uEmissionStrength * 0.45) * field.y;
        }

        float stepAlpha = 1.0 - exp(-d * stepSize * 4.2);
        accumLight += transmittance * (scatter * stepAlpha + emit * stepSize * 2.2);
        transmittance *= (1.0 - stepAlpha);
        if (transmittance < 0.02) break;
      }
      t += stepSize;
    }

    float alpha = clamp(1.0 - transmittance, 0.0, 1.0);
    if (alpha < 0.006) discard;
    gl_FragColor = vec4(accumLight, alpha);
  }
`;

export interface BoundVolumeMesh {
  mesh: THREE.Mesh;
  material: THREE.ShaderMaterial;
  descriptor: ParsedVolumeObject;
}

/**
 * Runtime controller for WebGL2 3D Volumetric Raymarching domains (`VO` OpenVDB & Mantaflow GAS).
 */
export class VolumeRaymarchController {
  public enabled = true;
  private readonly items: BoundVolumeMesh[] = [];
  private readonly tmpInvMat = new THREE.Matrix4();
  private readonly tmpCamLocal = new THREE.Vector3();
  private readonly tmpLightDir = new THREE.Vector3(0.45, 0.78, 0.42).normalize();
  private elapsed = 0;

  constructor(
    root: THREE.Object3D,
    volumes: readonly ParsedVolumeObject[],
    tracker: ResourceTracker,
  ) {
    if (volumes.length === 0) return;

    const unitBox = new THREE.BoxGeometry(1, 1, 1);
    tracker.trackGeometry(unitBox);
    const noiseTex = getSharedVolumeNoise3D();

    volumes.forEach((vol, idx) => {
      const min = vol.boundsMinYUp;
      const max = vol.boundsMaxYUp;
      const sx = Math.max(0.1, max[0] - min[0]);
      const sy = Math.max(0.1, max[1] - min[1]);
      const sz = Math.max(0.1, max[2] - min[2]);
      const cx = (min[0] + max[0]) * 0.5;
      const cy = (min[1] + max[1]) * 0.5;
      const cz = (min[2] + max[2]) * 0.5;

      const mat = new THREE.ShaderMaterial({
        name: `PlugBlendVolume_${vol.objectName}`,
        vertexShader: VOLUME_VERT,
        fragmentShader: VOLUME_FRAG,
        side: THREE.BackSide,
        transparent: true,
        depthWrite: false,
        depthTest: true,
        uniforms: {
          uNoise3D: { value: noiseTex },
          uCamLocal: { value: new THREE.Vector3(0, 0, 2) },
          uColor: { value: new THREE.Color().setRGB(vol.shader.color[0], vol.shader.color[1], vol.shader.color[2]) },
          uEmissionColor: {
            value: new THREE.Color().setRGB(
              vol.shader.emissionColor[0],
              vol.shader.emissionColor[1],
              vol.shader.emissionColor[2],
            ),
          },
          uBlackbodyTint: {
            value: new THREE.Color().setRGB(
              vol.shader.blackbodyTint[0],
              vol.shader.blackbodyTint[1],
              vol.shader.blackbodyTint[2],
            ),
          },
          uLightDir: { value: this.tmpLightDir.clone() },
          uDensity: { value: Math.max(0.1, Math.min(6.0, vol.shader.density)) },
          uAnisotropy: { value: vol.shader.anisotropy },
          uEmissionStrength: { value: vol.shader.emissionStrength },
          uBlackbodyIntensity: { value: vol.shader.blackbodyIntensity },
          uTime: { value: 0 },
          uSeed: { value: idx + 1.37 },
        },
      });
      tracker.trackMaterial(mat);

      const mesh = new THREE.Mesh(unitBox, mat);
      mesh.name = `${vol.objectName}_VolumeRaymarch`;
      mesh.frustumCulled = true;
      mesh.renderOrder = 12;
      mesh.userData.blenderType = 'VOLUME_RAYMARCH';

      // Compose exact world matrix = volumeObjectWorld * Translate(boundsCenter) * Scale(boundsSize)
      const worldMat = new THREE.Matrix4().fromArray(vol.matrixWorldYUp);
      const localBoundsMat = new THREE.Matrix4().compose(
        new THREE.Vector3(cx, cy, cz),
        new THREE.Quaternion(),
        new THREE.Vector3(sx, sy, sz),
      );
      worldMat.multiply(localBoundsMat);
      worldMat.decompose(mesh.position, mesh.quaternion, mesh.scale);
      mesh.updateMatrixWorld(true);

      root.add(mesh);
      this.items.push({ mesh, material: mat, descriptor: vol });
    });
  }

  get count(): number {
    return this.items.length;
  }

  setVisible(visible: boolean): void {
    this.enabled = visible;
    for (const item of this.items) {
      item.mesh.visible = visible;
    }
  }

  update(deltaSeconds: number, camera: THREE.Camera): void {
    if (!this.enabled || this.items.length === 0) return;
    this.elapsed += Math.min(0.05, Math.max(0, deltaSeconds));
    camera.updateMatrixWorld();

    for (let i = 0; i < this.items.length; i++) {
      const item = this.items[i];
      item.mesh.updateMatrixWorld();
      this.tmpInvMat.copy(item.mesh.matrixWorld).invert();
      camera.getWorldPosition(this.tmpCamLocal).applyMatrix4(this.tmpInvMat);
      item.material.uniforms['uCamLocal'].value.copy(this.tmpCamLocal);
      item.material.uniforms['uTime'].value = this.elapsed;
    }
  }
}
