/**
 * @module renderer/PostProcessingManager
 * Native Blender Compositor (`Glare`, `ColorBalance`, `LensDistortion`, `Defocus`) and
 * `CameraDOFSettings` post-processing pipeline built on Three.js `EffectComposer`.
 */
import * as THREE from 'three';
import { BokehPass } from 'three/examples/jsm/postprocessing/BokehPass.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { ShaderPass } from 'three/examples/jsm/postprocessing/ShaderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import type { BlendCompositorIR, SerializedCameraDof } from '../core/types.js';

const BlenderGradeLensShader = {
  uniforms: {
    tDiffuse: { value: null as THREE.Texture | null },
    uLift: { value: new THREE.Vector3(1, 1, 1) },
    uGamma: { value: new THREE.Vector3(1, 1, 1) },
    uGain: { value: new THREE.Vector3(1, 1, 1) },
    uDistortion: { value: 0.0 },
    uDispersion: { value: 0.0 },
    uFit: { value: 0.0 },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse;
    uniform vec3 uLift;
    uniform vec3 uGamma;
    uniform vec3 uGain;
    uniform float uDistortion;
    uniform float uDispersion;
    uniform float uFit;
    varying vec2 vUv;

    vec2 distortUv(vec2 uv, float k) {
      vec2 p = uv * 2.0 - 1.0;
      float r2 = dot(p, p);
      float scale = mix(1.0, 1.0 / (1.0 + max(k, 0.0)), uFit);
      vec2 dp = p * (1.0 + k * r2) * scale;
      return dp * 0.5 + 0.5;
    }

    vec3 sampleSafe(vec2 uv) {
      if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) return vec3(0.0);
      return texture2D(tDiffuse, uv).rgb;
    }

    void main() {
      vec4 baseSample = texture2D(tDiffuse, vUv);
      vec3 col;
      if (abs(uDistortion) > 0.0001 || abs(uDispersion) > 0.0001) {
        vec2 uvR = distortUv(vUv, uDistortion + uDispersion * 0.5);
        vec2 uvG = distortUv(vUv, uDistortion);
        vec2 uvB = distortUv(vUv, uDistortion - uDispersion * 0.5);
        col = vec3(sampleSafe(uvR).r, sampleSafe(uvG).g, sampleSafe(uvB).b);
      } else {
        col = baseSample.rgb;
      }
      col = max(vec3(0.0), col * uGain + (uLift - 1.0) * (1.0 - col));
      col = pow(col, 1.0 / max(uGamma, vec3(0.01)));
      gl_FragColor = vec4(col, baseSample.a);
    }
  `,
};

function computeBokehAperture(fstop: number): number {
  return Math.min(0.008, 0.0009 / Math.max(0.5, fstop));
}

export class PostProcessingManager {
  public readonly composer: EffectComposer;
  public readonly activePasses: string[] = ['RenderPass'];
  public enabled = false;

  private readonly renderPass: RenderPass;
  private readonly bokehPass: BokehPass | null = null;
  private readonly bloomPass: UnrealBloomPass | null = null;
  private readonly gradeLensPass: ShaderPass | null = null;
  private readonly outputPass: OutputPass;
  private readonly compositorIR: BlendCompositorIR | null;

  private currentCamera: THREE.Camera;
  private currentDof: SerializedCameraDof | null;
  private readonly tmpCamPos = new THREE.Vector3();
  private readonly tmpTargetPos = new THREE.Vector3();

  constructor(
    renderer: THREE.WebGLRenderer,
    scene: THREE.Scene,
    camera: THREE.Camera,
    compositor: BlendCompositorIR | null,
    cameraDof: SerializedCameraDof | null = null,
    width?: number,
    height?: number,
  ) {
    this.compositorIR = compositor;
    this.currentCamera = camera;
    this.currentDof = cameraDof;

    const size = renderer.getSize(new THREE.Vector2());
    const w = Math.max(1, width ?? size.x);
    const h = Math.max(1, height ?? size.y);

    this.composer = new EffectComposer(renderer);
    this.composer.setPixelRatio(renderer.getPixelRatio());
    this.composer.setSize(w, h);

    this.renderPass = new RenderPass(scene, camera);
    this.composer.addPass(this.renderPass);

    if (cameraDof?.enabled || (compositor?.enabled && compositor.defocus)) {
      const fstop = cameraDof?.enabled
        ? cameraDof.apertureFstop
        : (compositor?.defocus?.fstop ?? 2.8);
      const focus = cameraDof?.focusDistance ?? 10;
      const maxblur = compositor?.defocus
        ? Math.min(0.03, compositor.defocus.maxBlur / 1000)
        : 0.006;
      this.bokehPass = new BokehPass(scene, camera, {
        focus,
        aperture: computeBokehAperture(fstop),
        maxblur,
      });
      this.composer.addPass(this.bokehPass);
      this.activePasses.push(`BokehPass(f/${fstop.toFixed(1)})`);
    }

    if (compositor?.enabled && compositor.bloom) {
      const g = compositor.bloom;
      const strength = Math.max(0.05, Math.min(2.0, (g.mix + 1.0) * 0.45));
      const radius = Math.max(0.1, Math.min(1.0, (g.size / 9) * g.fade));
      this.bloomPass = new UnrealBloomPass(
        new THREE.Vector2(w, h),
        strength,
        radius,
        Math.max(0, g.threshold),
      );
      this.composer.addPass(this.bloomPass);
      this.activePasses.push(`UnrealBloomPass(${g.type})`);
    }

    const hasCB = Boolean(compositor?.enabled && compositor.colorBalance);
    const hasLD = Boolean(compositor?.enabled && compositor.lensDistortion);
    if (hasCB || hasLD) {
      this.gradeLensPass = new ShaderPass(BlenderGradeLensShader);
      if (compositor?.colorBalance) {
        const cb = compositor.colorBalance;
        (this.gradeLensPass.uniforms['uLift'].value as THREE.Vector3).set(cb.lift[0], cb.lift[1], cb.lift[2]);
        (this.gradeLensPass.uniforms['uGamma'].value as THREE.Vector3).set(cb.gamma[0], cb.gamma[1], cb.gamma[2]);
        (this.gradeLensPass.uniforms['uGain'].value as THREE.Vector3).set(cb.gain[0], cb.gain[1], cb.gain[2]);
      }
      if (compositor?.lensDistortion) {
        const ld = compositor.lensDistortion;
        this.gradeLensPass.uniforms['uDistortion'].value = ld.distortion;
        this.gradeLensPass.uniforms['uDispersion'].value = ld.dispersion;
        this.gradeLensPass.uniforms['uFit'].value = ld.fit ? 1.0 : 0.0;
      }
      this.composer.addPass(this.gradeLensPass);
      this.activePasses.push(hasCB && hasLD ? 'ColorBalance+LensDist' : hasCB ? 'ColorBalance' : 'LensDistortion');
    }

    this.outputPass = new OutputPass();
    this.composer.addPass(this.outputPass);
    this.activePasses.push('OutputPass');
  }

  setSize(width: number, height: number, pixelRatio?: number): void {
    const w = Math.max(1, Math.floor(width));
    const h = Math.max(1, Math.floor(height));
    if (pixelRatio !== undefined) this.composer.setPixelRatio(pixelRatio);
    this.composer.setSize(w, h);
    this.bloomPass?.resolution.set(w, h);
  }

  setCamera(camera: THREE.Camera, dof?: SerializedCameraDof | null): void {
    this.currentCamera = camera;
    this.renderPass.camera = camera;
    if (this.bokehPass) this.bokehPass.camera = camera;
    if (dof !== undefined) {
      this.currentDof = dof;
      if (this.bokehPass) {
        this.bokehPass.enabled = Boolean(dof?.enabled || this.compositorIR?.defocus);
        if (dof) {
          const u = this.bokehPass.uniforms as Record<string, { value: number }>;
          if (u['focus']) u['focus'].value = dof.focusDistance;
          if (u['aperture']) u['aperture'].value = computeBokehAperture(dof.apertureFstop);
        }
      }
    }
  }

  updateFocus(sceneRoot: THREE.Object3D): void {
    if (!this.bokehPass || !this.currentDof?.enabled || !this.currentDof.focusObjectName) return;
    const target = sceneRoot.getObjectByName(this.currentDof.focusObjectName);
    if (!target) return;
    this.currentCamera.getWorldPosition(this.tmpCamPos);
    target.getWorldPosition(this.tmpTargetPos);
    const dist = Math.max(0.05, this.tmpCamPos.distanceTo(this.tmpTargetPos));
    const u = this.bokehPass.uniforms as Record<string, { value: number }>;
    if (u['focus']) u['focus'].value = dist;
  }

  render(): void {
    this.composer.render();
  }

  dispose(): void {
    this.bokehPass?.dispose();
    this.bloomPass?.dispose();
    this.gradeLensPass?.dispose();
    this.outputPass.dispose();
    this.composer.dispose();
  }
}
