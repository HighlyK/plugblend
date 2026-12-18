import { mat4Multiply } from '../utils/math.js';
import { readPointerStruct, type StructReader } from './sdna.js';
import type {
  BlendCollectionInfo,
  BlendCollectionInstance,
  BlendFile,
  BlendObjectData,
} from '../core/types.js';

/**
 * Extracts ViewLayer -> LayerCollection exclusion flags (`LAYER_COLLECTION_EXCLUDE = 1`)
 * for a Scene so excluded collections can be properly filtered out.
 */
export function extractExcludedCollections(
  _file: BlendFile,
  sceneReader: StructReader,
): Set<bigint> {
  const excluded = new Set<bigint>();
  const viewLayers = sceneReader.listBase('view_layers', 'ViewLayer');
  const primaryVl = viewLayers[0];
  if (!primaryVl) return excluded;

  const walkLC = (lc: StructReader) => {
    const colAddr = lc.ptr('collection');
    const flag = lc.int('flag', 0);
    if (colAddr !== 0n && (flag & 1) !== 0) {
      excluded.add(colAddr);
    }
    for (const child of lc.listBase('layer_collections', 'LayerCollection')) {
      walkLC(child);
    }
  };

  for (const lc of primaryVl.listBase('layer_collections', 'LayerCollection')) {
    walkLC(lc);
  }
  return excluded;
}

/**
 * Recursively parses a `Collection` hierarchy, capturing `instance_offset` / `dupli_ofs`
 * and honoring `ViewLayer` exclusions.
 */
export function readCollectionTree(
  file: BlendFile,
  colAddr: bigint,
  objects: Map<bigint, BlendObjectData>,
  excludedCollections: Set<bigint>,
  objectSet: Set<bigint>,
  visited = new Set<bigint>(),
): BlendCollectionInfo | null {
  if (colAddr === 0n || visited.has(colAddr)) return null;
  visited.add(colAddr);

  const col = readPointerStruct(file, colAddr, 'Collection');
  if (!col) return null;

  const colName = col.idName(true) || 'Collection';
  const flag = col.int('flag', 0);
  const hidden = (flag & 1) !== 0 && (flag & 8) !== 0;
  const excludedInViewLayer = excludedCollections.has(colAddr);

  const ofsArr = col.has('instance_offset')
    ? col.floatArray('instance_offset')
    : col.floatArray('dupli_ofs');
  const instanceOffset: [number, number, number] = [
    ofsArr[0] ?? 0,
    ofsArr[1] ?? 0,
    ofsArr[2] ?? 0,
  ];

  const objAddrs: bigint[] = [];
  for (const go of col.listBase('gobject', 'CollectionObject')) {
    const obAddr = go.ptr('ob');
    if (obAddr !== 0n && objects.has(obAddr)) {
      objAddrs.push(obAddr);
      if (!excludedInViewLayer) {
        objectSet.add(obAddr);
      }
      const obj = objects.get(obAddr)!;
      if (!obj.collections.includes(colName)) obj.collections.push(colName);
    }
  }

  const children: BlendCollectionInfo[] = [];
  for (const ch of col.listBase('children', 'CollectionChild')) {
    const parsed = readCollectionTree(
      file,
      ch.ptr('collection'),
      objects,
      excludedCollections,
      objectSet,
      visited,
    );
    if (parsed) children.push(parsed);
  }

  return {
    name: colName,
    address: colAddr,
    objectAddresses: objAddrs,
    children,
    hidden,
    excludedInViewLayer,
    instanceOffset,
  };
}

/**
 * Resolves `Object.instance_collection` / `Object.dup_group` Collection Instances
 * recursively, applying each Collection's `instance_offset` / `dupli_ofs` and computing
 * final world matrices for all instanced member mesh/curve objects.
 */
export function extractCollectionInstances(
  file: BlendFile,
  objects: Map<bigint, BlendObjectData>,
): BlendCollectionInstance[] {
  const results: BlendCollectionInstance[] = [];

  for (const obj of objects.values()) {
    if (obj.instanceCollectionAddress === 0n) continue;

    const rootCol = readPointerStruct(file, obj.instanceCollectionAddress, 'Collection');
    if (!rootCol) continue;

    const colName = rootCol.idName(true) || 'Collection';
    const members: BlendCollectionInstance['members'] = [];

    const collectMembers = (
      colAddr: bigint,
      parentWorldB: number[],
      depth: number,
      visited: Set<bigint>,
    ) => {
      if (colAddr === 0n || depth > 8 || visited.has(colAddr)) return;
      visited.add(colAddr);
      const col = readPointerStruct(file, colAddr, 'Collection');
      if (!col) return;

      const ofsArr = col.has('instance_offset')
        ? col.floatArray('instance_offset')
        : col.floatArray('dupli_ofs');
      const ox = ofsArr[0] ?? 0;
      const oy = ofsArr[1] ?? 0;
      const oz = ofsArr[2] ?? 0;
      const offsetMat = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -ox, -oy, -oz, 1];
      const baseMat = mat4Multiply(parentWorldB, offsetMat);

      for (const go of col.listBase('gobject', 'CollectionObject')) {
        const memAddr = go.ptr('ob');
        const memObj = memAddr !== 0n ? objects.get(memAddr) : undefined;
        if (!memObj) continue;

        const memberWorldB = mat4Multiply(baseMat, memObj.matrixWorldBlender);
        if (memObj.type === 'MESH' || memObj.type === 'CURVE' || memObj.type === 'FONT') {
          members.push({
            memberObjectAddress: memObj.address,
            memberObjectName: memObj.name,
            meshAddress: memObj.dataAddress,
            matrixWorldBlender: memberWorldB,
          });
        } else if (memObj.instanceCollectionAddress !== 0n) {
          collectMembers(memObj.instanceCollectionAddress, memberWorldB, depth + 1, new Set(visited));
        }
      }

      for (const ch of col.listBase('children', 'CollectionChild')) {
        collectMembers(ch.ptr('collection'), baseMat, depth + 1, visited);
      }
    };

    collectMembers(obj.instanceCollectionAddress, obj.matrixWorldBlender, 0, new Set());

    if (members.length > 0) {
      results.push({
        instancerObjectName: obj.name,
        instancerObjectAddress: obj.address,
        collectionName: colName,
        collectionAddress: obj.instanceCollectionAddress,
        members,
      });
    }
  }

  return results;
}
