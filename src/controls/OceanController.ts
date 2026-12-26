/**
 * @module controls/OceanController
 * Real-time Phillips/Tessendorf multi-directional Gerstner spectrum evaluator for
 * Blender `OceanModifierData` surfaces. Animates ocean height, horizontal choppiness,
 * smooth vertex normals, and whitecap foam vertex colors directly in Three.js.
 */
import * as THREE from 'three';
import type { ParsedOceanSurface } from '../core/types.js';
import { findObjectByBlendName } from './ConstraintSolver.js';

interface WaveComponent {
  kx: number;
  kz: number;
  omega: number;
  amp: number;
  phase: number;
  steepness: number;
}

interface BoundOceanSurface {
  descriptor: ParsedOceanSurface;
  mesh: THREE.Mesh;
  basePositions: Float32Array;
  waves: WaveComponent[];
  normalTick: number;
}

function buildPhillipsWaveSpectrum(desc: ParsedOceanSurface): WaveComponent[] {
  let state = ((desc.seed || 7) * 2654435761) >>> 0;
  const rand = () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };

  const windSpeed = Math.max(1.0, Math.min(45.0, desc.windVelocity || 18.0));
  const waveScale = Math.max(0.05, Math.min(5.0, desc.waveScale || 1.0));
  const chop = Math.max(0, Math.min(2.5, desc.choppiness || 1.0));
  const dirAngle = desc.waveDirection || 0;
  const align = Math.max(0.05, Math.min(4.0, desc.waveAlignment || 1.0));
  const L = (windSpeed * windSpeed) / 9.81;
  const spatial = Math.max(8, desc.spatialSize || 50);

  const components: WaveComponent[] = [];
  const waveCount = 12;

  for (let i = 0; i < waveCount; i++) {
    const t = (i + 0.5) / waveCount;
    const wavelength = Math.max(
      Math.max(1.2, desc.smallestWave || 0.05),
      spatial * (0.08 + 0.85 * t * t),
    );
    const k = (Math.PI * 2) / wavelength;
    const spread = (rand() - 0.5) * (Math.PI / (0.65 + align * 0.75));
    const theta = dirAngle + spread;
    const kx = Math.cos(theta) * k;
    const kz = Math.sin(theta) * k;
    const omega = Math.sqrt(9.81 * k * Math.tanh(k * Math.max(5, desc.depth || 200)));

    // Phillips energy weighting proportional to exp(-1/(k*L)^2) / k^2
    const kL = Math.max(0.15, k * L);
    const phillips = Math.sqrt(Math.exp(-1 / (kL * kL)) / (k * k));
    const amp = Math.min(2.2, phillips * waveScale * (0.35 + 0.3 * rand()));
    const steepness = Math.min(0.65 / (waveCount * k * Math.max(0.02, amp)), chop * 0.26);

    components.push({
      kx,
      kz,
      omega,
      amp,
      phase: rand() * Math.PI * 2,
      steepness,
    });
  }

  return components;
}

/**
 * Evaluates Blender `OceanModifierData` wave displacement at a given time `t`
 * directly onto an existing Y-up `Float32Array` position buffer.
 */
export function evaluateOceanDisplacementYUp(
  basePositions: Float32Array,
  outPositions: Float32Array,
  waves: readonly WaveComponent[],
  timeSec: number,
  foamOut?: Float32Array,
  foamCoverage = 0,
): void {
  const count = Math.floor(basePositions.length / 3);
  const nw = waves.length;
  for (let i = 0; i < count; i++) {
    const i3 = i * 3;
    const bx = basePositions[i3];
    const by = basePositions[i3 + 1];
    const bz = basePositions[i3 + 2];

    let dx = 0;
    let dy = 0;
    let dz = 0;
    let jacobian = 0;

    for (let w = 0; w < nw; w++) {
      const wc = waves[w];
      const ph = wc.kx * bx + wc.kz * bz - wc.omega * timeSec + wc.phase;
      const c = Math.cos(ph);
      const s = Math.sin(ph);
      dx += -wc.kx * wc.steepness * wc.amp * s;
      dz += -wc.kz * wc.steepness * wc.amp * s;
      dy += wc.amp * c;
      jacobian += wc.steepness * c;
    }

    outPositions[i3] = bx + dx;
    outPositions[i3 + 1] = by + dy;
    outPositions[i3 + 2] = bz + dz;

    if (foamOut) {
      const f = Math.max(0, Math.min(1, jacobian * 0.65 + foamCoverage * 0.55));
      foamOut[i3] = 0.08 + f * 0.62;
      foamOut[i3 + 1] = 0.13 + f * 0.66;
      foamOut[i3 + 2] = 0.18 + f * 0.68;
    }
  }
}

export class OceanController {
  public enabled = true;
  private readonly oceans: BoundOceanSurface[] = [];
  private elapsed = 0;

  constructor(root: THREE.Object3D, surfaces: readonly ParsedOceanSurface[]) {
    for (const desc of surfaces) {
      const obj = findObjectByBlendName(root, desc.objectName);
      let mesh: THREE.Mesh | null = null;
      if (obj instanceof THREE.Mesh) mesh = obj;
      else if (obj) {
        obj.traverse((c) => {
          if (!mesh && c instanceof THREE.Mesh) mesh = c;
        });
      }
      if (!mesh) continue;
      const posAttr = mesh.geometry.getAttribute('position');
      if (!(posAttr instanceof THREE.BufferAttribute) || posAttr.count < 9) continue;

      posAttr.setUsage(THREE.DynamicDrawUsage);
      const basePositions = new Float32Array(posAttr.array as Float32Array);
      const waves = buildPhillipsWaveSpectrum(desc);
      this.oceans.push({
        descriptor: desc,
        mesh,
        basePositions,
        waves,
        normalTick: 0,
      });
    }
    if (this.oceans.length > 0) {
      this.update(0);
    }
  }

  get count(): number {
    return this.oceans.length;
  }

  update(deltaSeconds: number): boolean {
    if (!this.enabled || this.oceans.length === 0) return false;
    this.elapsed += Math.min(0.05, Math.max(0, deltaSeconds));

    for (const oc of this.oceans) {
      const posAttr = oc.mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
      const colorAttr = oc.mesh.geometry.getAttribute('color') as THREE.BufferAttribute | undefined;
      const t = oc.descriptor.time + this.elapsed;

      evaluateOceanDisplacementYUp(
        oc.basePositions,
        posAttr.array as Float32Array,
        oc.waves,
        t,
        colorAttr ? (colorAttr.array as Float32Array) : undefined,
        oc.descriptor.foamCoverage,
      );
      posAttr.needsUpdate = true;
      if (colorAttr) colorAttr.needsUpdate = true;

      if ((oc.normalTick++ & 1) === 0 || deltaSeconds === 0) {
        oc.mesh.geometry.computeVertexNormals();
      }
    }
    return true;
  }
}
