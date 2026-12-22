/**
 * @module three/GeometryOptimizer
 * Directly constructs deduplicated, indexed `THREE.BufferGeometry` instances from
 * zero-copy transferred `ParsedMesh` typed arrays, computes bounding volumes for
 * frustum culling, and plans automatic `THREE.InstancedMesh` batching for repeated objects.
 */
import * as THREE from 'three';
import type { ParsedMesh, ParsedMeshPrimitive, ParsedSceneNode } from '../core/types.js';
import type { ResourceTracker } from '../performance/disposal.js';

export interface BuiltPrimitiveGeometry {
  geometry: THREE.BufferGeometry;
  materialSlot: number;
  morphTargetNames: string[];
  morphTargetDefaults: number[];
}

export interface AutoInstanceGroup {
  parentId: number;
  meshId: number;
  primitiveIndex: number;
  materialId: number | null;
  nodes: ParsedSceneNode[];
}

/**
 * Deduplicates shared Blender mesh datablocks into cached indexed `THREE.BufferGeometry`
 * instances and detects repeatable static mesh occurrences eligible for `THREE.InstancedMesh`.
 */
export class GeometryOptimizer {
  private readonly meshCache = new Map<number, BuiltPrimitiveGeometry[]>();
  private readonly tracker: ResourceTracker;

  constructor(tracker: ResourceTracker) {
    this.tracker = tracker;
  }

  /**
   * Returns cached indexed `THREE.BufferGeometry` primitives for `mesh`, building them once
   * directly from the transferred typed arrays without intermediate copying.
   */
  getOrBuildMesh(mesh: ParsedMesh): BuiltPrimitiveGeometry[] {
    const cached = this.meshCache.get(mesh.id);
    if (cached) return cached;

    const built: BuiltPrimitiveGeometry[] = mesh.primitives.map((prim) =>
      this.buildPrimitiveGeometry(mesh, prim),
    );
    this.meshCache.set(mesh.id, built);
    return built;
  }

  private buildPrimitiveGeometry(
    mesh: ParsedMesh,
    prim: ParsedMeshPrimitive,
  ): BuiltPrimitiveGeometry {
    const geom = new THREE.BufferGeometry();
    geom.name = `${mesh.name}_p${prim.materialSlot}`;

    geom.setAttribute('position', new THREE.BufferAttribute(prim.positions, 3));
    geom.setAttribute('normal', new THREE.BufferAttribute(prim.normals, 3));

    if (prim.uvs) {
      geom.setAttribute('uv', new THREE.BufferAttribute(prim.uvs, 2));
    }
    if (prim.colors) {
      geom.setAttribute('color', new THREE.BufferAttribute(prim.colors, 4, true));
    }
    if (prim.joints && prim.weights) {
      geom.setAttribute('skinIndex', new THREE.BufferAttribute(prim.joints, 4));
      geom.setAttribute('skinWeight', new THREE.BufferAttribute(prim.weights, 4));
    }

    // Bind Blender custom point & face-corner attributes (e.g. `Group2`, `height`, `uv_map2`) and shader attribute bridges
    if (prim.customAttributes) {
      for (const [attrName, attrData] of Object.entries(prim.customAttributes)) {
        if (attrData.array && attrData.array.length > 0) {
          const bufAttr = new THREE.BufferAttribute(attrData.array, attrData.itemSize);
          geom.setAttribute(attrName, bufAttr);
          const safeName = attrName.replace(/[^a-zA-Z0-9_]/g, '_');
          if (safeName) {
            geom.setAttribute(`aBlendAttr_${safeName}`, bufAttr);
            if (attrData.itemSize === 3) {
              geom.setAttribute(`aBlendAttrV_${safeName}`, bufAttr);
            }
          }
        }
      }
      const vCount = prim.positions.length / 3;
      if (prim.customAttributes['Group2'] || prim.customAttributes['rest_position']) {
        const stretch = new Float32Array(vCount);
        const stretchAttr = new THREE.BufferAttribute(stretch, 1);
        stretchAttr.setUsage(THREE.DynamicDrawUsage);
        geom.setAttribute('aBlendStretch', stretchAttr);

        const group2Src = prim.customAttributes['Group2']?.array;
        const g2Arr = new Float32Array(vCount);
        if (group2Src && group2Src.length >= vCount) {
          g2Arr.set(group2Src.subarray(0, vCount));
        } else {
          g2Arr.fill(1.0);
        }
        geom.setAttribute('aBlendGroup2', new THREE.BufferAttribute(g2Arr, 1));

        const borderArr = new Float32Array(vCount);
        const borderAttr = new THREE.BufferAttribute(borderArr, 1);
        borderAttr.setUsage(THREE.DynamicDrawUsage);
        geom.setAttribute('aBlendBorder', borderAttr);
      }
    }

    geom.setIndex(new THREE.BufferAttribute(prim.indices, 1));

    // Native Shape Keys -> Three.js morphAttributes (zero glTF!)
    const morphTargetNames: string[] = [];
    const morphTargetDefaults: number[] = [];
    if (prim.morphTargets.length > 0) {
      const posMorphs: THREE.BufferAttribute[] = [];
      for (const mt of prim.morphTargets) {
        const attr = new THREE.BufferAttribute(mt.positionDeltas, 3);
        attr.name = mt.name;
        posMorphs.push(attr);
        morphTargetNames.push(mt.name);
        morphTargetDefaults.push(mt.weight);
      }
      geom.morphAttributes.position = posMorphs;
      geom.morphTargetsRelative = true;
    }

    geom.computeBoundingBox();
    geom.computeBoundingSphere();

    this.tracker.trackGeometry(geom);
    return {
      geometry: geom,
      materialSlot: prim.materialSlot,
      morphTargetNames,
      morphTargetDefaults,
    };
  }

  /**
   * Analyzes scene nodes to find static, non-skinned, non-animated leaf mesh nodes sharing
   * identical `(parentId, meshId, materialSignature)` that can be collapsed into single
   * `THREE.InstancedMesh` draw calls while preserving parent-hierarchy animation inheritance!
   */
  planAutoInstancing(
    nodes: ParsedSceneNode[],
    meshesById: Map<number, ParsedMesh>,
    excludedNodeIds: Set<number>,
    threshold = 2,
  ): {
    instancedNodeIds: Set<number>;
    groups: AutoInstanceGroup[];
  } {
    const instancedNodeIds = new Set<number>();
    const groups: AutoInstanceGroup[] = [];
    if (threshold < 2) return { instancedNodeIds, groups };

    // Identify parent nodes (nodes that have children cannot be collapsed into an InstancedMesh leaf)
    const hasChildren = new Set<number>();
    for (const n of nodes) {
      if (n.parentId !== -1) hasChildren.add(n.parentId);
    }

    const buckets = new Map<string, ParsedSceneNode[]>();
    for (const node of nodes) {
      if (node.meshId === null) continue;
      if (node.skin !== null || node.cameraId !== null || node.lightId !== null) continue;
      if (excludedNodeIds.has(node.id) || hasChildren.has(node.id)) continue;

      const mesh = meshesById.get(node.meshId);
      if (!mesh || mesh.hasSkinning || mesh.shapeKeyNames.length > 0) continue;

      const matSig = node.materialIds.map((m) => (m === null ? '_' : String(m))).join(',');
      const key = `${node.parentId}|${node.meshId}|${matSig}`;
      let list = buckets.get(key);
      if (!list) {
        list = [];
        buckets.set(key, list);
      }
      list.push(node);
    }

    for (const list of buckets.values()) {
      if (list.length < threshold) continue;
      const sample = list[0];
      const mesh = meshesById.get(sample.meshId!)!;
      for (const n of list) instancedNodeIds.add(n.id);

      mesh.primitives.forEach((prim, primIdx) => {
        const matId = sample.materialIds[prim.materialSlot] ?? mesh.materialIds[prim.materialSlot] ?? null;
        groups.push({
          parentId: sample.parentId,
          meshId: sample.meshId!,
          primitiveIndex: primIdx,
          materialId: matId,
          nodes: list,
        });
      });
    }

    return { instancedNodeIds, groups };
  }

  get uniqueGeometryCount(): number {
    let count = 0;
    for (const list of this.meshCache.values()) count += list.length;
    return count;
  }
}
