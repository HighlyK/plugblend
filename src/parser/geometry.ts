import { extractMeshDeformWeights, extractMeshShapeKeys } from './rigging.js';
import {
  readBlockStruct,
  readCStringFromSource,
  readPointerArray,
  resolveBlock,
  StructReader,
} from './sdna.js';
import type {
  BlendBlock,
  BlendFile,
  BlendMeshData,
  BlendMorphTarget,
  BlendPrimitive,
  BlendWarning,
  RawMeshData,
} from '../core/types.js';

const CD_MDEFORMVERT = 2;
const CD_MLOOPUV = 16;
const CD_MLOOPCOL = 17;
const CD_PROP_COLOR = 47;
const CD_PROP_FLOAT2 = 49;
const CD_PROP_BYTE_COLOR = 52;

interface CustomDataLayerInfo {
  type: number;
  name: string;
  active: number;
  activeRnd: number;
  dataAddress: bigint;
  block: BlendBlock | null;
}

function readCustomDataLayers(
  file: BlendFile,
  meshReader: NonNullable<ReturnType<typeof readBlockStruct>>,
  domainField: 'vdata' | 'edata' | 'pdata' | 'ldata',
): CustomDataLayerInfo[] {
  const cd = meshReader.sub(domainField);
  if (!cd) return [];
  const totlayer = cd.int('totlayer', 0);
  const layersAddr = cd.ptr('layers');
  if (totlayer <= 0 || layersAddr === 0n) return [];
  const layersBlock = resolveBlock(file, layersAddr, meshReader.ownerAddress);
  if (!layersBlock) return [];
  const layerStruct = file.dna.structsByName.get('CustomDataLayer');
  if (!layerStruct) return [];

  const result: CustomDataLayerInfo[] = [];
  const count = Math.min(totlayer, Math.floor(layersBlock.size / layerStruct.size));
  for (let i = 0; i < count; i++) {
    const lr = readBlockStruct(file, layersBlock, 'CustomDataLayer', i);
    if (!lr) continue;
    const dataAddress = lr.ptr('data');
    result.push({
      type: lr.int('type', -1),
      name: lr.string('name'),
      active: lr.int('active', 0),
      activeRnd: lr.int('active_rnd', 0),
      dataAddress,
      block:
        dataAddress !== 0n ? resolveBlock(file, dataAddress, meshReader.ownerAddress) ?? null : null,
    });
  }
  return result;
}

interface Blender5AttributeInfo {
  name: string;
  domain: number; // 0=POINT, 1=EDGE, 2=FACE, 3=CORNER
  dataType: number; // 0=BOOL, 1=FLOAT_COLOR, 2=BYTE_COLOR, 3=INT32, 4=INT32_2D, 5=FLOAT, 6=FLOAT2, 7=FLOAT3
  isSingle: boolean;
  size: number;
  block: BlendBlock;
}

/**
 * Reads Blender 5.0+ `Mesh.attribute_storage` (`AttributeStorage` -> `Attribute[]` -> `AttributeArray` / `AttributeSingle`).
 */
function readBlender5Attributes(
  file: BlendFile,
  meshReader: StructReader,
): Blender5AttributeInfo[] {
  const storage = meshReader.sub('attribute_storage');
  if (!storage) return [];
  const count = storage.int('dna_attributes_num', 0);
  const attrsAddr = storage.ptr('dna_attributes');
  if (count <= 0 || attrsAddr === 0n) return [];

  const owner = meshReader.ownerAddress;
  const attrsBlock = resolveBlock(file, attrsAddr, owner);
  const attrStruct = file.dna.structsByName.get('Attribute');
  if (!attrsBlock || !attrStruct) return [];

  const actualCount = Math.min(count, Math.floor(attrsBlock.size / attrStruct.size));
  const out: Blender5AttributeInfo[] = [];

  for (let i = 0; i < actualCount; i++) {
    const ar = new StructReader(file, attrStruct, attrsBlock.dataOffset + i * attrStruct.size, owner);
    const nameAddr = ar.ptr('name');
    const nameBlock = resolveBlock(file, nameAddr, owner);
    const name = nameBlock ? readCStringFromSource(file.source, nameBlock.dataOffset, nameBlock.size) : '';
    const domain = ar.int('domain', -1);
    const dataType = ar.int('data_type', -1);
    const storageType = ar.int('storage_type', 0);
    const dataPtr = ar.ptr('data');
    const dataBlock = resolveBlock(file, dataPtr, owner);
    if (!dataBlock) continue;

    const dataStructName = file.dna.structs[dataBlock.sdnaIndex]?.name;
    const dr = readBlockStruct(file, dataBlock);
    if (!dr) continue;

    const isSingle = storageType === 1 || dataStructName === 'AttributeSingle';
    const payloadAddr = dr.ptr('data');
    const payloadBlock = resolveBlock(file, payloadAddr, owner);
    if (!payloadBlock) continue;

    out.push({
      name,
      domain,
      dataType,
      isSingle,
      size: isSingle ? 1 : dr.int('size', 0),
      block: payloadBlock,
    });
  }

  return out;
}

class Float32Builder {
  data: Float32Array;
  length = 0;
  constructor(initialCapacity: number) {
    this.data = new Float32Array(Math.max(16, initialCapacity));
  }
  private grow(minLen: number): void {
    let cap = this.data.length;
    while (cap < minLen) cap *= 2;
    const next = new Float32Array(cap);
    next.set(this.data.subarray(0, this.length));
    this.data = next;
  }
  push2(a: number, b: number): void {
    const n = this.length + 2;
    if (n > this.data.length) this.grow(n);
    this.data[this.length] = a;
    this.data[this.length + 1] = b;
    this.length = n;
  }
  push3(a: number, b: number, c: number): void {
    const n = this.length + 3;
    if (n > this.data.length) this.grow(n);
    this.data[this.length] = a;
    this.data[this.length + 1] = b;
    this.data[this.length + 2] = c;
    this.length = n;
  }
  push4(a: number, b: number, c: number, d: number): void {
    const n = this.length + 4;
    if (n > this.data.length) this.grow(n);
    this.data[this.length] = a;
    this.data[this.length + 1] = b;
    this.data[this.length + 2] = c;
    this.data[this.length + 3] = d;
    this.length = n;
  }
  toArray(): Float32Array {
    return this.data.subarray(0, this.length);
  }
}

class Uint16Builder {
  data: Uint16Array;
  length = 0;
  constructor(initialCapacity: number) {
    this.data = new Uint16Array(Math.max(16, initialCapacity));
  }
  private grow(minLen: number): void {
    let cap = this.data.length;
    while (cap < minLen) cap *= 2;
    const next = new Uint16Array(cap);
    next.set(this.data.subarray(0, this.length));
    this.data = next;
  }
  push4(a: number, b: number, c: number, d: number): void {
    const n = this.length + 4;
    if (n > this.data.length) this.grow(n);
    this.data[this.length] = a;
    this.data[this.length + 1] = b;
    this.data[this.length + 2] = c;
    this.data[this.length + 3] = d;
    this.length = n;
  }
  toArray(): Uint16Array {
    return this.data.subarray(0, this.length);
  }
}

class Uint8Builder {
  data: Uint8Array;
  length = 0;
  constructor(initialCapacity: number) {
    this.data = new Uint8Array(Math.max(16, initialCapacity));
  }
  private grow(minLen: number): void {
    let cap = this.data.length;
    while (cap < minLen) cap *= 2;
    const next = new Uint8Array(cap);
    next.set(this.data.subarray(0, this.length));
    this.data = next;
  }
  push4(a: number, b: number, c: number, d: number): void {
    const n = this.length + 4;
    if (n > this.data.length) this.grow(n);
    this.data[this.length] = a;
    this.data[this.length + 1] = b;
    this.data[this.length + 2] = c;
    this.data[this.length + 3] = d;
    this.length = n;
  }
  toArray(): Uint8Array {
    return this.data.subarray(0, this.length);
  }
}

class Int32Builder {
  data: Int32Array;
  length = 0;
  constructor(initialCapacity: number) {
    this.data = new Int32Array(Math.max(16, initialCapacity));
  }
  private grow(minLen: number): void {
    let cap = this.data.length;
    while (cap < minLen) cap *= 2;
    const next = new Int32Array(cap);
    next.set(this.data.subarray(0, this.length));
    this.data = next;
  }
  push(v: number): void {
    const n = this.length + 1;
    if (n > this.data.length) this.grow(n);
    this.data[this.length] = v;
    this.length = n;
  }
  push3(a: number, b: number, c: number): void {
    const n = this.length + 3;
    if (n > this.data.length) this.grow(n);
    this.data[this.length] = a;
    this.data[this.length + 1] = b;
    this.data[this.length + 2] = c;
    this.length = n;
  }
}

function triangulateNgon(
  cornerOutIndices: Int32Array,
  cornerCount: number,
  positions: Float32Array,
  nx: number,
  ny: number,
  nz: number,
  outIndices: Int32Builder,
): void {
  const ax = Math.abs(nx);
  const ay = Math.abs(ny);
  const az = Math.abs(nz);

  let uAxis = 0;
  let vAxis = 1;
  let flipSign = 1;
  if (ax >= ay && ax >= az) {
    uAxis = 1;
    vAxis = 2;
    flipSign = nx >= 0 ? 1 : -1;
  } else if (ay >= ax && ay >= az) {
    uAxis = 2;
    vAxis = 0;
    flipSign = ny >= 0 ? 1 : -1;
  } else {
    uAxis = 0;
    vAxis = 1;
    flipSign = nz >= 0 ? 1 : -1;
  }

  const px = new Float64Array(cornerCount);
  const py = new Float64Array(cornerCount);
  for (let i = 0; i < cornerCount; i++) {
    const vi = cornerOutIndices[i] * 3;
    px[i] = positions[vi + uAxis];
    py[i] = positions[vi + vAxis] * flipSign;
  }

  let signedArea = 0;
  for (let i = 0; i < cornerCount; i++) {
    const j = (i + 1) % cornerCount;
    signedArea += px[i] * py[j] - px[j] * py[i];
  }
  const orient = signedArea >= 0 ? 1 : -1;

  const poly = new Int32Array(cornerCount);
  for (let i = 0; i < cornerCount; i++) poly[i] = i;
  let remaining = cornerCount;

  const cross2 = (a: number, b: number, c: number): number =>
    orient * ((px[b] - px[a]) * (py[c] - py[a]) - (py[b] - py[a]) * (px[c] - px[a]));

  const pointInTri = (p: number, a: number, b: number, c: number): boolean => {
    const c1 = cross2(a, b, p);
    const c2 = cross2(b, c, p);
    const c3 = cross2(c, a, p);
    return c1 >= -1e-9 && c2 >= -1e-9 && c3 >= -1e-9;
  };

  let guard = cornerCount * cornerCount;
  while (remaining > 3 && guard-- > 0) {
    let earFound = false;
    for (let i = 0; i < remaining; i++) {
      const prev = poly[(i + remaining - 1) % remaining];
      const curr = poly[i];
      const next = poly[(i + 1) % remaining];

      if (cross2(prev, curr, next) <= 1e-10) continue;

      let containsOther = false;
      for (let k = 0; k < remaining; k++) {
        const test = poly[k];
        if (test === prev || test === curr || test === next) continue;
        if (pointInTri(test, prev, curr, next)) {
          containsOther = true;
          break;
        }
      }

      if (!containsOther) {
        outIndices.push3(
          cornerOutIndices[prev],
          cornerOutIndices[curr],
          cornerOutIndices[next],
        );
        for (let m = i; m < remaining - 1; m++) {
          poly[m] = poly[m + 1];
        }
        remaining--;
        earFound = true;
        break;
      }
    }

    if (!earFound) {
      for (let i = 1; i < remaining - 1; i++) {
        outIndices.push3(
          cornerOutIndices[poly[0]],
          cornerOutIndices[poly[i]],
          cornerOutIndices[poly[i + 1]],
        );
      }
      return;
    }
  }

  if (remaining === 3) {
    outIndices.push3(
      cornerOutIndices[poly[0]],
      cornerOutIndices[poly[1]],
      cornerOutIndices[poly[2]],
    );
  }
}

function readRawLegacyMesh(
  file: BlendFile,
  me: NonNullable<ReturnType<typeof readBlockStruct>>,
  name: string,
  address: bigint,
  materialSlots: (bigint | null)[],
  keyAddress: bigint,
  needDeformWeights = true,
): RawMeshData | null {
  const mvertAddr = me.ptr('mvert');
  const mloopAddr = me.ptr('mloop');
  const mpolyAddr = me.ptr('mpoly');
  const totVert = me.int('totvert', 0);
  const totLoop = me.int('totloop', 0);
  const totPoly = me.int('totpoly', 0);

  if (mvertAddr === 0n || mloopAddr === 0n || mpolyAddr === 0n) return null;
  if (totVert <= 0 || totLoop <= 0 || totPoly <= 0) return null;

  const mvertBlock = resolveBlock(file, mvertAddr, me.ownerAddress);
  const mloopBlock = resolveBlock(file, mloopAddr, me.ownerAddress);
  const mpolyBlock = resolveBlock(file, mpolyAddr, me.ownerAddress);
  if (!mvertBlock || !mloopBlock || !mpolyBlock) return null;

  const mvertSt = file.dna.structsByName.get('MVert');
  const mloopSt = file.dna.structsByName.get('MLoop');
  const mpolySt = file.dna.structsByName.get('MPoly');
  if (!mvertSt || !mloopSt || !mpolySt) return null;

  const le = file.header.endianness === 'little';
  const owner = me.ownerAddress;

  const coOff = mvertSt.fieldMap.get('co')?.offset ?? 0;
  const noField = mvertSt.fieldMap.get('no');
  const noOff = noField ? noField.offset : -1;
  const actualVerts = Math.min(totVert, Math.floor(mvertBlock.size / mvertSt.size));

  const positionsBlender = new Float32Array(actualVerts * 3);
  const legacyNormalsBlender = noOff >= 0 ? new Float32Array(actualVerts * 3) : null;

  {
    const { view: mvView, offset: mvBase } = file.source.sliceView(
      mvertBlock.dataOffset,
      actualVerts * mvertSt.size,
    );
    for (let i = 0; i < actualVerts; i++) {
      const o = mvBase + i * mvertSt.size + coOff;
      positionsBlender[i * 3] = mvView.getFloat32(o, le);
      positionsBlender[i * 3 + 1] = mvView.getFloat32(o + 4, le);
      positionsBlender[i * 3 + 2] = mvView.getFloat32(o + 8, le);

      if (legacyNormalsBlender) {
        const noO = mvBase + i * mvertSt.size + noOff;
        const nx = mvView.getInt16(noO, le) / 32767;
        const ny = mvView.getInt16(noO + 2, le) / 32767;
        const nz = mvView.getInt16(noO + 4, le) / 32767;
        const len = Math.hypot(nx, ny, nz);
        if (len > 1e-6) {
          legacyNormalsBlender[i * 3] = nx / len;
          legacyNormalsBlender[i * 3 + 1] = ny / len;
          legacyNormalsBlender[i * 3 + 2] = nz / len;
        }
      }
    }
  }

  const vFieldOff = mloopSt.fieldMap.get('v')?.offset ?? 0;
  const actualLoops = Math.min(totLoop, Math.floor(mloopBlock.size / mloopSt.size));
  const loopVerts = new Int32Array(actualLoops);
  {
    const { view: mlView, offset: mlBase } = file.source.sliceView(
      mloopBlock.dataOffset,
      actualLoops * mloopSt.size,
    );
    for (let i = 0; i < actualLoops; i++) {
      loopVerts[i] = mlView.getInt32(mlBase + i * mloopSt.size + vFieldOff, le);
    }
  }

  const lsOff = mpolySt.fieldMap.get('loopstart')?.offset ?? 0;
  const tlOff = mpolySt.fieldMap.get('totloop')?.offset ?? 4;
  const matOff = mpolySt.fieldMap.get('mat_nr')?.offset ?? 8;
  const flagOff = mpolySt.fieldMap.get('flag')?.offset ?? 10;
  const actualPolys = Math.min(totPoly, Math.floor(mpolyBlock.size / mpolySt.size));

  const polyLoopStarts = new Int32Array(actualPolys);
  const polyLoopCounts = new Int32Array(actualPolys);
  const polyMatIndex = new Int16Array(actualPolys);
  const polySmooth = new Uint8Array(actualPolys);
  {
    const { bytes: mpBytes, view: mpView, offset: mpBase } = file.source.sliceView(
      mpolyBlock.dataOffset,
      actualPolys * mpolySt.size,
    );
    for (let i = 0; i < actualPolys; i++) {
      const o = mpBase + i * mpolySt.size;
      polyLoopStarts[i] = mpView.getInt32(o + lsOff, le);
      polyLoopCounts[i] = mpView.getInt32(o + tlOff, le);
      polyMatIndex[i] = mpView.getInt16(o + matOff, le);
      polySmooth[i] = (mpBytes[o + flagOff] & 1) !== 0 ? 1 : 0;
    }
  }

  const vdataLayers = readCustomDataLayers(file, me, 'vdata');
  const ldataLayers = readCustomDataLayers(file, me, 'ldata');

  const uvLayers = ldataLayers.filter((l) => l.type === CD_MLOOPUV && l.block !== null);
  const chosenUvLayer =
    uvLayers.find((l) => l.activeRnd !== 0) ??
    uvLayers.find((l) => l.active !== 0) ??
    uvLayers[0] ??
    null;

  let uvBlock: BlendBlock | null = chosenUvLayer?.block ?? null;
  if (!uvBlock) {
    const addr = me.ptr('mloopuv');
    if (addr !== 0n) uvBlock = resolveBlock(file, addr, owner) ?? null;
  }

  let loopUVsBlender: Float32Array | null = null;
  const mloopuvSt = file.dna.structsByName.get('MLoopUV');
  if (uvBlock && mloopuvSt && uvBlock.size >= actualLoops * mloopuvSt.size) {
    const uvOff = mloopuvSt.fieldMap.get('uv')?.offset ?? 0;
    loopUVsBlender = new Float32Array(actualLoops * 2);
    const { view: uvView, offset: uvBase } = file.source.sliceView(
      uvBlock.dataOffset,
      actualLoops * mloopuvSt.size,
    );
    for (let i = 0; i < actualLoops; i++) {
      const o = uvBase + i * mloopuvSt.size + uvOff;
      loopUVsBlender[i * 2] = uvView.getFloat32(o, le);
      loopUVsBlender[i * 2 + 1] = uvView.getFloat32(o + 4, le);
    }
  }

  let loopColors: Uint8Array | null = null;
  let loopVec3Attrs: Record<string, Float32Array> | undefined;
  const colLayers = ldataLayers.filter((l) => l.type === CD_MLOOPCOL && l.block !== null);
  const chosenCol =
    colLayers.find((l) => l.activeRnd !== 0) ??
    colLayers.find((l) => l.active !== 0) ??
    colLayers[0] ??
    null;
  let colBlock: BlendBlock | null = chosenCol?.block ?? null;
  if (!colBlock) {
    const addr = me.ptr('mloopcol');
    if (addr !== 0n) colBlock = resolveBlock(file, addr, owner) ?? null;
  }
  if (colBlock && colBlock.size >= actualLoops * 4) {
    loopColors = new Uint8Array(actualLoops * 4);
    loopColors.set(file.source.readBytes(colBlock.dataOffset, actualLoops * 4));
  }
  if (actualLoops <= 250_000 && colLayers.length > 0) {
    for (const cl of colLayers) {
      if (!cl.block || !cl.name || cl.block.size < actualLoops * 4) continue;
      const bytes = file.source.readBytes(cl.block.dataOffset, actualLoops * 4);
      const lin = new Float32Array(actualLoops * 3);
      for (let i = 0; i < actualLoops; i++) {
        const r = bytes[i * 4] / 255;
        const g = bytes[i * 4 + 1] / 255;
        const b = bytes[i * 4 + 2] / 255;
        lin[i * 3] = r <= 0.04045 ? r / 12.92 : Math.pow((r + 0.055) / 1.055, 2.4);
        lin[i * 3 + 1] = g <= 0.04045 ? g / 12.92 : Math.pow((g + 0.055) / 1.055, 2.4);
        lin[i * 3 + 2] = b <= 0.04045 ? b / 12.92 : Math.pow((b + 0.055) / 1.055, 2.4);
      }
      if (!loopVec3Attrs) loopVec3Attrs = {};
      loopVec3Attrs[cl.name] = lin;
    }
  }

  const vertexGroupNames = me.has('vertex_group_names')
    ? me.listBase('vertex_group_names', 'bDeformGroup').map((g) => g.string('name'))
    : [];

  const deformLayer = needDeformWeights
    ? vdataLayers.find((l) => l.type === CD_MDEFORMVERT && l.dataAddress !== 0n)
    : undefined;
  const deformWeights = needDeformWeights
    ? extractMeshDeformWeights(file, me, actualVerts, deformLayer?.dataAddress ?? 0n)
    : null;
  const shapeKeys = extractMeshShapeKeys(file, keyAddress, actualVerts);

  return {
    name,
    address,
    layout: 'legacy-mvert',
    totVert: actualVerts,
    totLoop: actualLoops,
    totPoly: actualPolys,
    positionsBlender,
    legacyNormalsBlender,
    loopVerts,
    polyLoopStarts,
    polyLoopCounts,
    polyMatIndex,
    polySmooth,
    loopUVsBlender,
    loopColors,
    deformWeights,
    shapeKeys,
    materialSlots,
    keyAddress,
    ...(loopVec3Attrs ? { loopVec3Attrs } : {}),
    ...(vertexGroupNames.length > 0 ? { vertexGroupNames } : {}),
  };
}

function readRawModernSoaMesh(
  file: BlendFile,
  me: NonNullable<ReturnType<typeof readBlockStruct>>,
  name: string,
  address: bigint,
  materialSlots: (bigint | null)[],
  keyAddress: bigint,
  needDeformWeights = true,
): RawMeshData | null {
  const totVert = me.int('verts_num', me.int('totvert', 0));
  const totLoop = me.int('corners_num', me.int('totloop', 0));
  const totPoly = me.int('faces_num', me.int('totpoly', 0));
  if (totVert <= 0 || totLoop <= 0 || totPoly <= 0) return null;

  const owner = me.ownerAddress;
  const le = file.header.endianness === 'little';

  // Support BOTH Blender 5.0+ `attribute_storage` AND Blender 3.6-4.5 `CustomDataLayer` (`vdata`/`ldata`/`pdata`)
  const b5Attrs = readBlender5Attributes(file, me);
  const vdata = readCustomDataLayers(file, me, 'vdata');
  const ldata = readCustomDataLayers(file, me, 'ldata');
  const pdata = readCustomDataLayers(file, me, 'pdata');

  const b5Pos = b5Attrs.find((a) => a.name === 'position' && a.domain === 0);
  const b5CornerVert = b5Attrs.find((a) => a.name === '.corner_vert' && a.domain === 3);

  const posBlock = b5Pos?.block ?? vdata.find((l) => l.name === 'position' && l.block !== null)?.block ?? null;
  const cornerVertBlock =
    b5CornerVert?.block ?? ldata.find((l) => l.name === '.corner_vert' && l.block !== null)?.block ?? null;
  if (!posBlock || !cornerVertBlock) return null;

  const actualVerts = Math.min(totVert, Math.floor(posBlock.size / 12));
  const positionsBlender = new Float32Array(actualVerts * 3);
  {
    const { view: pv, offset: po } = file.source.sliceView(posBlock.dataOffset, actualVerts * 12);
    for (let i = 0; i < actualVerts; i++) {
      const o = po + i * 12;
      positionsBlender[i * 3] = pv.getFloat32(o, le);
      positionsBlender[i * 3 + 1] = pv.getFloat32(o + 4, le);
      positionsBlender[i * 3 + 2] = pv.getFloat32(o + 8, le);
    }
  }

  const actualLoops = Math.min(totLoop, Math.floor(cornerVertBlock.size / 4));
  const loopVerts = new Int32Array(actualLoops);
  {
    const { view: lv, offset: lo } = file.source.sliceView(cornerVertBlock.dataOffset, actualLoops * 4);
    for (let i = 0; i < actualLoops; i++) {
      loopVerts[i] = lv.getInt32(lo + i * 4, le);
    }
  }

  const faceOffsetsAddr =
    me.ptr('face_offset_indices') || me.ptr('poly_offset_indices');
  const faceOffsetsBlock =
    faceOffsetsAddr !== 0n ? resolveBlock(file, faceOffsetsAddr, owner) ?? null : null;
  if (!faceOffsetsBlock || faceOffsetsBlock.size < (totPoly + 1) * 4) return null;

  const polyLoopStarts = new Int32Array(totPoly);
  const polyLoopCounts = new Int32Array(totPoly);
  {
    const { view: fv, offset: fo } = file.source.sliceView(
      faceOffsetsBlock.dataOffset,
      (totPoly + 1) * 4,
    );
    for (let i = 0; i < totPoly; i++) {
      const s = fv.getInt32(fo + i * 4, le);
      const e = fv.getInt32(fo + (i + 1) * 4, le);
      polyLoopStarts[i] = s;
      polyLoopCounts[i] = Math.max(0, e - s);
    }
  }

  const polyMatIndex = new Int16Array(totPoly);
  const b5Mat = b5Attrs.find((a) => a.name === 'material_index' && a.domain === 2);
  if (b5Mat) {
    if (b5Mat.isSingle && b5Mat.block.size >= 4) {
      polyMatIndex.fill(file.source.getInt32(b5Mat.block.dataOffset, le));
    } else if (b5Mat.block.size >= totPoly * 4) {
      const { view: mv, offset: mo } = file.source.sliceView(b5Mat.block.dataOffset, totPoly * 4);
      for (let i = 0; i < totPoly; i++) {
        polyMatIndex[i] = mv.getInt32(mo + i * 4, le);
      }
    }
  } else {
    const matLayer = pdata.find((l) => l.name === 'material_index' && l.block !== null);
    if (matLayer?.block && matLayer.block.size >= totPoly * 4) {
      const { view: mv, offset: mo } = file.source.sliceView(matLayer.block.dataOffset, totPoly * 4);
      for (let i = 0; i < totPoly; i++) {
        polyMatIndex[i] = mv.getInt32(mo + i * 4, le);
      }
    }
  }

  const polySmooth = new Uint8Array(totPoly);
  polySmooth.fill(1);
  const b5Sharp = b5Attrs.find((a) => a.name === 'sharp_face' && a.domain === 2);
  if (b5Sharp) {
    if (b5Sharp.isSingle && b5Sharp.block.size >= 1) {
      polySmooth.fill(file.source.getUint8(b5Sharp.block.dataOffset) !== 0 ? 0 : 1);
    } else if (b5Sharp.block.size >= totPoly) {
      const sharpBytes = file.source.readBytes(b5Sharp.block.dataOffset, totPoly);
      for (let i = 0; i < totPoly; i++) {
        polySmooth[i] = sharpBytes[i] !== 0 ? 0 : 1;
      }
    }
  } else {
    const sharpLayer = pdata.find((l) => l.name === 'sharp_face' && l.block !== null);
    if (sharpLayer?.block && sharpLayer.block.size >= totPoly) {
      const sharpBytes = file.source.readBytes(sharpLayer.block.dataOffset, totPoly);
      for (let i = 0; i < totPoly; i++) {
        polySmooth[i] = sharpBytes[i] !== 0 ? 0 : 1;
      }
    }
  }

  let loopUVsBlender: Float32Array | null = null;
  const b5UvAttrs = b5Attrs.filter(
    (a) => a.domain === 3 && a.dataType === 6 && !a.name.startsWith('.') && !a.isSingle,
  );
  if (b5UvAttrs.length > 0) {
    const readMeshAttrName = (fieldName: string): string => {
      const p = me.ptr(fieldName);
      const blk = resolveBlock(file, p, owner);
      return blk ? readCStringFromSource(file.source, blk.dataOffset, blk.size) : '';
    };
    const defaultUvName =
      readMeshAttrName('default_uv_map_attribute') || readMeshAttrName('active_uv_map_attribute');
    const chosenB5Uv =
      (defaultUvName ? b5UvAttrs.find((a) => a.name === defaultUvName) : undefined) ??
      b5UvAttrs.find((a) => a.name === 'UVMap') ??
      b5UvAttrs[0];
    if (chosenB5Uv && chosenB5Uv.block.size >= actualLoops * 8) {
      loopUVsBlender = new Float32Array(actualLoops * 2);
      const { view: uvView, offset: uvBase } = file.source.sliceView(
        chosenB5Uv.block.dataOffset,
        actualLoops * 8,
      );
      for (let i = 0; i < actualLoops; i++) {
        const o = uvBase + i * 8;
        loopUVsBlender[i * 2] = uvView.getFloat32(o, le);
        loopUVsBlender[i * 2 + 1] = uvView.getFloat32(o + 4, le);
      }
    }
  } else {
    const uvLayers = ldata.filter(
      (l) => (l.type === CD_PROP_FLOAT2 || l.type === CD_MLOOPUV) && !l.name.startsWith('.') && l.block !== null,
    );
    const chosenUv =
      uvLayers.find((l) => l.activeRnd !== 0) ??
      uvLayers.find((l) => l.active !== 0) ??
      uvLayers[0] ??
      null;

    if (chosenUv?.block) {
      if (chosenUv.type === CD_PROP_FLOAT2 && chosenUv.block.size >= actualLoops * 8) {
        loopUVsBlender = new Float32Array(actualLoops * 2);
        const { view: uvView, offset: uvBase } = file.source.sliceView(
          chosenUv.block.dataOffset,
          actualLoops * 8,
        );
        for (let i = 0; i < actualLoops; i++) {
          const o = uvBase + i * 8;
          loopUVsBlender[i * 2] = uvView.getFloat32(o, le);
          loopUVsBlender[i * 2 + 1] = uvView.getFloat32(o + 4, le);
        }
      } else if (chosenUv.type === CD_MLOOPUV) {
        const stride = file.dna.structsByName.get('MLoopUV')?.size ?? 12;
        if (chosenUv.block.size >= actualLoops * stride) {
          loopUVsBlender = new Float32Array(actualLoops * 2);
          const { view: uvView, offset: uvBase } = file.source.sliceView(
            chosenUv.block.dataOffset,
            actualLoops * stride,
          );
          for (let i = 0; i < actualLoops; i++) {
            const o = uvBase + i * stride;
            loopUVsBlender[i * 2] = uvView.getFloat32(o, le);
            loopUVsBlender[i * 2 + 1] = uvView.getFloat32(o + 4, le);
          }
        }
      }
    }
  }

  let loopColors: Uint8Array | null = null;
  let loopVec3Attrs: Record<string, Float32Array> | undefined;
  const srgbByteToLin = (b: number): number => {
    const c = b / 255;
    return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  };
  // Blender 5.0+ AttributeStorage: dataType 8 = ColorFloat (16B RGBA), 9 = ColorByte (4B RGBA sRGB)
  // (Legacy pre-5.0 experimental codes 1/2 kept for compatibility)
  const b5ColorAttrs = b5Attrs.filter(
    (a) =>
      (a.domain === 3 || a.domain === 0) &&
      (a.dataType === 8 || a.dataType === 9 || a.dataType === 1 || a.dataType === 2) &&
      !a.name.startsWith('.') &&
      !a.isSingle,
  );
  if (b5ColorAttrs.length > 0) {
    const readAttrName = (fieldName: string): string => {
      const p = me.ptr(fieldName);
      const blk = resolveBlock(file, p, owner);
      return blk ? readCStringFromSource(file.source, blk.dataOffset, blk.size) : '';
    };
    const defaultColName =
      readAttrName('default_color_name') || readAttrName('active_color_name');
    const chosenB5Col =
      (defaultColName ? b5ColorAttrs.find((a) => a.name === defaultColName) : undefined) ??
      b5ColorAttrs.find((a) => a.name === 'Col') ??
      b5ColorAttrs[0];

    const decodeB5Color = (
      attr: Blender5AttributeInfo,
    ): { bytes: Uint8Array; linearRgb: Float32Array } | null => {
      const isFloat = attr.dataType === 8 || attr.dataType === 1;
      if (attr.domain === 3) {
        if (isFloat && attr.block.size >= actualLoops * 16) {
          const bytes = new Uint8Array(actualLoops * 4);
          const linearRgb = new Float32Array(actualLoops * 3);
          const { view: cv, offset: co } = file.source.sliceView(
            attr.block.dataOffset,
            actualLoops * 16,
          );
          for (let i = 0; i < actualLoops; i++) {
            const o = co + i * 16;
            const r = cv.getFloat32(o, le);
            const g = cv.getFloat32(o + 4, le);
            const b = cv.getFloat32(o + 8, le);
            const a = cv.getFloat32(o + 12, le);
            linearRgb[i * 3] = r;
            linearRgb[i * 3 + 1] = g;
            linearRgb[i * 3 + 2] = b;
            bytes[i * 4] = Math.max(0, Math.min(255, Math.round(r * 255)));
            bytes[i * 4 + 1] = Math.max(0, Math.min(255, Math.round(g * 255)));
            bytes[i * 4 + 2] = Math.max(0, Math.min(255, Math.round(b * 255)));
            bytes[i * 4 + 3] = Math.max(0, Math.min(255, Math.round(a * 255)));
          }
          return { bytes, linearRgb };
        }
        if (!isFloat && attr.block.size >= actualLoops * 4) {
          const bytes = new Uint8Array(actualLoops * 4);
          bytes.set(file.source.readBytes(attr.block.dataOffset, actualLoops * 4));
          const linearRgb = new Float32Array(actualLoops * 3);
          for (let i = 0; i < actualLoops; i++) {
            linearRgb[i * 3] = srgbByteToLin(bytes[i * 4]);
            linearRgb[i * 3 + 1] = srgbByteToLin(bytes[i * 4 + 1]);
            linearRgb[i * 3 + 2] = srgbByteToLin(bytes[i * 4 + 2]);
          }
          return { bytes, linearRgb };
        }
      } else if (attr.domain === 0) {
        if (isFloat && attr.block.size >= actualVerts * 16) {
          const bytes = new Uint8Array(actualLoops * 4);
          const linearRgb = new Float32Array(actualLoops * 3);
          const { view: cv, offset: co } = file.source.sliceView(
            attr.block.dataOffset,
            actualVerts * 16,
          );
          for (let i = 0; i < actualLoops; i++) {
            const vIdx = loopVerts[i];
            const o = co + vIdx * 16;
            const r = cv.getFloat32(o, le);
            const g = cv.getFloat32(o + 4, le);
            const b = cv.getFloat32(o + 8, le);
            const a = cv.getFloat32(o + 12, le);
            linearRgb[i * 3] = r;
            linearRgb[i * 3 + 1] = g;
            linearRgb[i * 3 + 2] = b;
            bytes[i * 4] = Math.max(0, Math.min(255, Math.round(r * 255)));
            bytes[i * 4 + 1] = Math.max(0, Math.min(255, Math.round(g * 255)));
            bytes[i * 4 + 2] = Math.max(0, Math.min(255, Math.round(b * 255)));
            bytes[i * 4 + 3] = Math.max(0, Math.min(255, Math.round(a * 255)));
          }
          return { bytes, linearRgb };
        }
        if (!isFloat && attr.block.size >= actualVerts * 4) {
          const colBytes = file.source.readBytes(attr.block.dataOffset, actualVerts * 4);
          const bytes = new Uint8Array(actualLoops * 4);
          const linearRgb = new Float32Array(actualLoops * 3);
          for (let i = 0; i < actualLoops; i++) {
            const srcO = loopVerts[i] * 4;
            const rb = colBytes[srcO], gb = colBytes[srcO + 1], bb = colBytes[srcO + 2];
            bytes[i * 4] = rb;
            bytes[i * 4 + 1] = gb;
            bytes[i * 4 + 2] = bb;
            bytes[i * 4 + 3] = colBytes[srcO + 3];
            linearRgb[i * 3] = srgbByteToLin(rb);
            linearRgb[i * 3 + 1] = srgbByteToLin(gb);
            linearRgb[i * 3 + 2] = srgbByteToLin(bb);
          }
          return { bytes, linearRgb };
        }
      }
      return null;
    };

    for (const ca of b5ColorAttrs) {
      if (actualLoops > 250_000 && ca !== chosenB5Col) continue;
      const decoded = decodeB5Color(ca);
      if (!decoded) continue;
      if (ca === chosenB5Col) loopColors = decoded.bytes;
      if (actualLoops <= 250_000 && ca.name) {
        if (!loopVec3Attrs) loopVec3Attrs = {};
        loopVec3Attrs[ca.name] = decoded.linearRgb;
      }
    }
  } else {
    const lColorLayers = ldata.filter(
      (l) =>
        (l.type === CD_PROP_BYTE_COLOR || l.type === CD_PROP_COLOR || l.type === CD_MLOOPCOL) &&
        !l.name.startsWith('.') &&
        l.block !== null,
    );
    const chosenCol =
      lColorLayers.find((l) => l.activeRnd !== 0) ??
      lColorLayers.find((l) => l.active !== 0) ??
      lColorLayers[0] ??
      null;
    for (const cl of lColorLayers) {
      if (!cl.block) continue;
      if (actualLoops > 250_000 && cl !== chosenCol) continue;
      if (cl.type === CD_PROP_COLOR && cl.block.size >= actualLoops * 16) {
        const bytes = new Uint8Array(actualLoops * 4);
        const linearRgb = new Float32Array(actualLoops * 3);
        const { view: cv, offset: co } = file.source.sliceView(cl.block.dataOffset, actualLoops * 16);
        for (let i = 0; i < actualLoops; i++) {
          const o = co + i * 16;
          const r = cv.getFloat32(o, le), g = cv.getFloat32(o + 4, le), b = cv.getFloat32(o + 8, le), a = cv.getFloat32(o + 12, le);
          linearRgb[i * 3] = r; linearRgb[i * 3 + 1] = g; linearRgb[i * 3 + 2] = b;
          bytes[i * 4] = Math.max(0, Math.min(255, Math.round(r * 255)));
          bytes[i * 4 + 1] = Math.max(0, Math.min(255, Math.round(g * 255)));
          bytes[i * 4 + 2] = Math.max(0, Math.min(255, Math.round(b * 255)));
          bytes[i * 4 + 3] = Math.max(0, Math.min(255, Math.round(a * 255)));
        }
        if (cl === chosenCol) loopColors = bytes;
        if (actualLoops <= 250_000 && cl.name) {
          if (!loopVec3Attrs) loopVec3Attrs = {};
          loopVec3Attrs[cl.name] = linearRgb;
        }
      } else if (cl.block.size >= actualLoops * 4) {
        const bytes = new Uint8Array(actualLoops * 4);
        bytes.set(file.source.readBytes(cl.block.dataOffset, actualLoops * 4));
        if (cl === chosenCol) loopColors = bytes;
        if (actualLoops <= 250_000 && cl.name) {
          const linearRgb = new Float32Array(actualLoops * 3);
          for (let i = 0; i < actualLoops; i++) {
            linearRgb[i * 3] = srgbByteToLin(bytes[i * 4]);
            linearRgb[i * 3 + 1] = srgbByteToLin(bytes[i * 4 + 1]);
            linearRgb[i * 3 + 2] = srgbByteToLin(bytes[i * 4 + 2]);
          }
          if (!loopVec3Attrs) loopVec3Attrs = {};
          loopVec3Attrs[cl.name] = linearRgb;
        }
      }
    }
  }

  // Extract useful custom named Blender 5.x point attributes (e.g. `Group2`, `rest_position`, `tear`)
  // Limit to lightweight/non-massive meshes (<250k verts) so 1M+ fur meshes don't retain extra attr RAM
  let pointFloatAttrs: Record<string, Float32Array> | undefined;
  let pointVec3Attrs: Record<string, Float32Array> | undefined;
  let edgeVerts: Int32Array | null | undefined;
  let tearEdgeMask: Uint8Array | null | undefined;
  if (b5Attrs.length > 0 && actualVerts <= 250_000) {
    for (const attr of b5Attrs) {
      if (attr.isSingle || attr.name === 'position' || attr.name.startsWith('.')) continue;
      if (attr.domain === 0 && attr.dataType === 5 && attr.block.size >= actualVerts * 4) {
        const arr = new Float32Array(actualVerts);
        const { view: av, offset: ao } = file.source.sliceView(attr.block.dataOffset, actualVerts * 4);
        for (let i = 0; i < actualVerts; i++) arr[i] = av.getFloat32(ao + i * 4, le);
        if (!pointFloatAttrs) pointFloatAttrs = {};
        pointFloatAttrs[attr.name] = arr;
      } else if (attr.domain === 0 && attr.dataType === 7 && attr.block.size >= actualVerts * 12) {
        const arr = new Float32Array(actualVerts * 3);
        const { view: av, offset: ao } = file.source.sliceView(attr.block.dataOffset, actualVerts * 12);
        for (let i = 0; i < actualVerts * 3; i++) arr[i] = av.getFloat32(ao + i * 4, le);
        if (!pointVec3Attrs) pointVec3Attrs = {};
        pointVec3Attrs[attr.name] = arr;
      } else if (attr.domain === 1 && attr.name === 'tear' && attr.dataType === 0 && attr.block.size > 0) {
        tearEdgeMask = file.source.readBytes(attr.block.dataOffset, attr.block.size).slice();
      }
    }
    if (tearEdgeMask) {
      const evAttr = b5Attrs.find((a) => a.name === '.edge_verts' && a.domain === 1 && !a.isSingle);
      if (evAttr && evAttr.block.size >= 8) {
        const edgeCount = Math.floor(evAttr.block.size / 8);
        edgeVerts = new Int32Array(edgeCount * 2);
        const { view: ev, offset: eo } = file.source.sliceView(evAttr.block.dataOffset, edgeCount * 8);
        for (let i = 0; i < edgeCount * 2; i++) edgeVerts[i] = ev.getInt32(eo + i * 4, le);
      }
    }
  }

  const vertexGroupNames = me.has('vertex_group_names')
    ? me.listBase('vertex_group_names', 'bDeformGroup').map((g) => g.string('name'))
    : [];

  const deformLayer = needDeformWeights
    ? vdata.find((l) => l.type === CD_MDEFORMVERT && l.dataAddress !== 0n)
    : undefined;
  const deformWeights = needDeformWeights
    ? extractMeshDeformWeights(file, me, actualVerts, deformLayer?.dataAddress ?? 0n)
    : null;
  const shapeKeys = extractMeshShapeKeys(file, keyAddress, actualVerts);

  return {
    name,
    address,
    layout: 'modern-soa',
    totVert: actualVerts,
    totLoop: actualLoops,
    totPoly,
    positionsBlender,
    legacyNormalsBlender: null,
    loopVerts,
    polyLoopStarts,
    polyLoopCounts,
    polyMatIndex,
    polySmooth,
    loopUVsBlender,
    loopColors,
    deformWeights,
    shapeKeys,
    materialSlots,
    keyAddress,
    pointFloatAttrs,
    pointVec3Attrs,
    ...(loopVec3Attrs ? { loopVec3Attrs } : {}),
    edgeVerts,
    tearEdgeMask,
    ...(vertexGroupNames.length > 0 ? { vertexGroupNames } : {}),
  };
}

/**
 * Extracts raw Blender-space mesh topology + deform weights + shape keys for `ME` blocks.
 * When `allowedMeshAddrs` is provided, skips unreferenced/hidden meshes completely (critical
 * for >300MB / 1.73GB paged `.blend` files!).
 * When `deformMeshAddrs` is provided, only reads heavy `MDeformVert`/`MDeformWeight` arrays
 * for meshes actually skinned or deformed by vertex-group modifiers.
 */
export function extractRawMeshes(
  file: BlendFile,
  warnings: BlendWarning[],
  allowedMeshAddrs?: Set<bigint>,
  deformMeshAddrs?: Set<bigint>,
  ignoreEmptyMeshAddrs?: Set<bigint>,
): Map<bigint, RawMeshData> {
  const rawMeshes = new Map<bigint, RawMeshData>();
  const meshBlocks = file.blocksByCode.get('ME') ?? [];

  for (const block of meshBlocks) {
    if (allowedMeshAddrs && !allowedMeshAddrs.has(block.oldAddress)) continue;
    const me = readBlockStruct(file, block);
    if (!me) continue;

    const name = me.idName(true) || `Mesh_${block.oldAddress.toString(16)}`;
    const totcol = me.int('totcol', 0);
    const rawMats = readPointerArray(file, me.ptr('mat'), totcol, me.ownerAddress);
    const materialSlots: (bigint | null)[] = rawMats.map((addr) => (addr !== 0n ? addr : null));
    const keyAddress = me.ptr('key');
    const needDeform = !deformMeshAddrs || deformMeshAddrs.has(block.oldAddress);

    const raw =
      readRawLegacyMesh(file, me, name, block.oldAddress, materialSlots, keyAddress, needDeform) ??
      readRawModernSoaMesh(file, me, name, block.oldAddress, materialSlots, keyAddress, needDeform);

    if (!raw) {
      if (!ignoreEmptyMeshAddrs || !ignoreEmptyMeshAddrs.has(block.oldAddress)) {
        warnings.push({
          code: 'EMPTY_MESH',
          message: `Mesh "${name}" has no polygon geometry and was skipped.`,
          objectName: name,
        });
      }
      continue;
    }

    rawMeshes.set(block.oldAddress, raw);
  }

  return rawMeshes;
}

/**
 * Converts a `RawMeshData` (in Blender Z-up space) into glTF Y-up triangulated,
 * indexed, multi-material `BlendMeshData` — preserving optional skinning weights
 * (`JOINTS_0`/`WEIGHTS_0`) and Shape Key morph target position deltas.
 */
export function buildMeshFromRaw(
  raw: RawMeshData,
  skinData?: { joints: Uint16Array; weights: Float32Array } | null,
): BlendMeshData {
  const {
    totVert,
    totLoop,
    totPoly,
    positionsBlender,
    legacyNormalsBlender,
    loopVerts,
    polyLoopStarts,
    polyLoopCounts,
    polyMatIndex,
    polySmooth,
    loopUVsBlender,
    loopColors,
    shapeKeys,
    materialSlots,
  } = raw;

  // Convert Blender Z-up -> glTF Y-up: (x, z, -y)
  const positions = new Float32Array(totVert * 3);
  for (let i = 0; i < totVert; i++) {
    positions[i * 3] = positionsBlender[i * 3];
    positions[i * 3 + 1] = positionsBlender[i * 3 + 2];
    positions[i * 3 + 2] = -positionsBlender[i * 3 + 1];
  }

  const legacyNormals = legacyNormalsBlender ? new Float32Array(totVert * 3) : null;
  if (legacyNormals && legacyNormalsBlender) {
    for (let i = 0; i < totVert; i++) {
      legacyNormals[i * 3] = legacyNormalsBlender[i * 3];
      legacyNormals[i * 3 + 1] = legacyNormalsBlender[i * 3 + 2];
      legacyNormals[i * 3 + 2] = -legacyNormalsBlender[i * 3 + 1];
    }
  }

  // Precompute Shape Key deltas per source vertex in glTF Y-up space
  const shapeKeyDeltasGltf = shapeKeys.map((sk) => {
    const deltas = new Float32Array(totVert * 3);
    const skPos = sk.positionsBlender;
    for (let v = 0; v < totVert; v++) {
      const dx = skPos[v * 3] - positionsBlender[v * 3];
      const dy = skPos[v * 3 + 1] - positionsBlender[v * 3 + 1];
      const dz = skPos[v * 3 + 2] - positionsBlender[v * 3 + 2];
      deltas[v * 3] = dx;
      deltas[v * 3 + 1] = dz;
      deltas[v * 3 + 2] = -dy;
    }
    return deltas;
  });

  // Compute Newell face normals + area-weighted smooth normals
  const faceNormals = new Float32Array(totPoly * 3);
  const smoothNormals = new Float32Array(totVert * 3);

  for (let p = 0; p < totPoly; p++) {
    const start = polyLoopStarts[p];
    const count = polyLoopCounts[p];
    if (count < 3 || start < 0 || start + count > totLoop) continue;

    let nx = 0, ny = 0, nz = 0;
    if (count === 3) {
      const i0 = loopVerts[start] * 3;
      const i1 = loopVerts[start + 1] * 3;
      const i2 = loopVerts[start + 2] * 3;
      const ux = positions[i1] - positions[i0], uy = positions[i1 + 1] - positions[i0 + 1], uz = positions[i1 + 2] - positions[i0 + 2];
      const vx = positions[i2] - positions[i0], vy = positions[i2 + 1] - positions[i0 + 1], vz = positions[i2 + 2] - positions[i0 + 2];
      nx = uy * vz - uz * vy;
      ny = uz * vx - ux * vz;
      nz = ux * vy - uy * vx;
    } else if (count === 4) {
      const i0 = loopVerts[start] * 3;
      const i1 = loopVerts[start + 1] * 3;
      const i2 = loopVerts[start + 2] * 3;
      const i3 = loopVerts[start + 3] * 3;
      const ux = positions[i2] - positions[i0], uy = positions[i2 + 1] - positions[i0 + 1], uz = positions[i2 + 2] - positions[i0 + 2];
      const vx = positions[i3] - positions[i1], vy = positions[i3 + 1] - positions[i1 + 1], vz = positions[i3 + 2] - positions[i1 + 2];
      nx = uy * vz - uz * vy;
      ny = uz * vx - ux * vz;
      nz = ux * vy - uy * vx;
    } else {
      for (let k = 0; k < count; k++) {
        const curr = loopVerts[start + k] * 3;
        const next = loopVerts[start + ((k + 1) % count)] * 3;
        const cx = positions[curr], cy = positions[curr + 1], cz = positions[curr + 2];
        const dx = positions[next], dy = positions[next + 1], dz = positions[next + 2];
        nx += (cy - dy) * (cz + dz);
        ny += (cz - dz) * (cx + dx);
        nz += (cx - dx) * (cy + dy);
      }
    }

    if (polySmooth[p] !== 0) {
      for (let k = 0; k < count; k++) {
        const vi = loopVerts[start + k] * 3;
        smoothNormals[vi] += nx;
        smoothNormals[vi + 1] += ny;
        smoothNormals[vi + 2] += nz;
      }
    }

    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-12) {
      faceNormals[p * 3] = nx / len;
      faceNormals[p * 3 + 1] = ny / len;
      faceNormals[p * 3 + 2] = nz / len;
    } else {
      faceNormals[p * 3 + 1] = 1;
    }
  }

  for (let v = 0; v < totVert; v++) {
    const o = v * 3;
    const len = Math.hypot(smoothNormals[o], smoothNormals[o + 1], smoothNormals[o + 2]);
    if (len > 1e-12) {
      smoothNormals[o] /= len;
      smoothNormals[o + 1] /= len;
      smoothNormals[o + 2] /= len;
    } else if (legacyNormals) {
      const llen = Math.hypot(legacyNormals[o], legacyNormals[o + 1], legacyNormals[o + 2]);
      if (llen > 1e-6) {
        smoothNormals[o] = legacyNormals[o];
        smoothNormals[o + 1] = legacyNormals[o + 1];
        smoothNormals[o + 2] = legacyNormals[o + 2];
      } else {
        smoothNormals[o + 1] = 1;
      }
    } else {
      smoothNormals[o + 1] = 1;
    }
  }

  const slotCount = Math.max(1, materialSlots.length);
  const matCounts = new Int32Array(slotCount);
  const clampedMat = new Int16Array(totPoly);
  for (let p = 0; p < totPoly; p++) {
    if (polyLoopCounts[p] < 3) {
      clampedMat[p] = -1;
      continue;
    }
    let m = polyMatIndex[p];
    if (m < 0 || m >= slotCount) m = 0;
    clampedMat[p] = m;
    matCounts[m]++;
  }

  const smoothHead = new Int32Array(totVert);
  let scratchCorners = new Int32Array(16);
  const primitives: BlendPrimitive[] = [];

  for (let slot = 0; slot < slotCount; slot++) {
    const polyInSlot = matCounts[slot];
    if (polyInSlot === 0) continue;

    smoothHead.fill(-1);
    const estVerts = Math.min(totVert * 2, Math.max(64, polyInSlot * 2));
    const outPos = new Float32Builder(estVerts * 3);
    const outNorm = new Float32Builder(estVerts * 3);
    const outUV = loopUVsBlender ? new Float32Builder(estVerts * 2) : null;
    const outCol = loopColors ? new Uint8Builder(estVerts * 4) : null;
    const outJoints = skinData ? new Uint16Builder(estVerts * 4) : null;
    const outWeights = skinData ? new Float32Builder(estVerts * 4) : null;
    const outMorphs = shapeKeyDeltasGltf.map(() => new Float32Builder(estVerts * 3));
    const customFloatKeys = raw.pointFloatAttrs ? Object.keys(raw.pointFloatAttrs) : [];
    const customVec3Keys = raw.pointVec3Attrs ? Object.keys(raw.pointVec3Attrs) : [];
    const customLoopFloatKeys = raw.loopFloatAttrs ? Object.keys(raw.loopFloatAttrs) : [];
    const customLoopVec3Keys = raw.loopVec3Attrs ? Object.keys(raw.loopVec3Attrs) : [];
    const outCustomFloats = customFloatKeys.map(() => new Float32Builder(estVerts));
    const outCustomVec3s = customVec3Keys.map(() => new Float32Builder(estVerts * 3));
    const outCustomLoopFloats = customLoopFloatKeys.map(() => new Float32Builder(estVerts));
    const outCustomLoopVec3s = customLoopVec3Keys.map(() => new Float32Builder(estVerts * 3));
    const morphBounds = shapeKeyDeltasGltf.map(() => ({
      min: [Infinity, Infinity, Infinity] as [number, number, number],
      max: [-Infinity, -Infinity, -Infinity] as [number, number, number],
    }));

    const outIdx = new Int32Builder(polyInSlot * 6);
    const smoothNext = new Int32Builder(estVerts);

    let outVertCount = 0;
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

    const emitVertex = (
      vIdx: number,
      nx: number,
      ny: number,
      nz: number,
      loopIdx: number,
      allowDedupe: boolean,
    ): number => {
      const u = loopUVsBlender ? loopUVsBlender[loopIdx * 2] : 0;
      const v = loopUVsBlender ? 1.0 - loopUVsBlender[loopIdx * 2 + 1] : 0;
      const r = loopColors ? loopColors[loopIdx * 4] : 255;
      const g = loopColors ? loopColors[loopIdx * 4 + 1] : 255;
      const b = loopColors ? loopColors[loopIdx * 4 + 2] : 255;
      const a = loopColors ? loopColors[loopIdx * 4 + 3] : 255;

      if (allowDedupe) {
        let existing = smoothHead[vIdx];
        while (existing !== -1) {
          let match = true;
          if (outUV) {
            const du = outUV.data[existing * 2] - u;
            const dv = outUV.data[existing * 2 + 1] - v;
            if (du * du + dv * dv > 1e-10) match = false;
          }
          if (match && outCol) {
            const co = existing * 4;
            if (
              outCol.data[co] !== r ||
              outCol.data[co + 1] !== g ||
              outCol.data[co + 2] !== b ||
              outCol.data[co + 3] !== a
            ) {
              match = false;
            }
          }
          if (match && raw.loopFloatAttrs && customLoopFloatKeys.length > 0) {
            for (let ci = 0; ci < customLoopFloatKeys.length; ci++) {
              const srcVal = raw.loopFloatAttrs[customLoopFloatKeys[ci]][loopIdx] ?? 0;
              if (Math.abs(outCustomLoopFloats[ci].data[existing] - srcVal) > 1e-5) {
                match = false;
                break;
              }
            }
          }
          if (match && raw.loopVec3Attrs && customLoopVec3Keys.length > 0) {
            for (let ci = 0; ci < customLoopVec3Keys.length; ci++) {
              const srcArr = raw.loopVec3Attrs[customLoopVec3Keys[ci]];
              const sx = srcArr[loopIdx * 3] ?? 0;
              const sy = srcArr[loopIdx * 3 + 1] ?? 0;
              const sz = srcArr[loopIdx * 3 + 2] ?? 0;
              const b = outCustomLoopVec3s[ci].data;
              const dx = b[existing * 3] - sx;
              const dy = b[existing * 3 + 1] - sy;
              const dz = b[existing * 3 + 2] - sz;
              if (dx * dx + dy * dy + dz * dz > 1e-8) {
                match = false;
                break;
              }
            }
          }
          if (match) return existing;
          existing = smoothNext.data[existing];
        }
      }

      const id = outVertCount++;
      const px = positions[vIdx * 3];
      const py = positions[vIdx * 3 + 1];
      const pz = positions[vIdx * 3 + 2];

      outPos.push3(px, py, pz);
      outNorm.push3(nx, ny, nz);
      if (outUV) outUV.push2(u, v);
      if (outCol) outCol.push4(r, g, b, a);
      if (outJoints && outWeights && skinData) {
        const jo = vIdx * 4;
        outJoints.push4(
          skinData.joints[jo],
          skinData.joints[jo + 1],
          skinData.joints[jo + 2],
          skinData.joints[jo + 3],
        );
        outWeights.push4(
          skinData.weights[jo],
          skinData.weights[jo + 1],
          skinData.weights[jo + 2],
          skinData.weights[jo + 3],
        );
      }

      for (let m = 0; m < shapeKeyDeltasGltf.length; m++) {
        const dArr = shapeKeyDeltasGltf[m];
        const dx = dArr[vIdx * 3];
        const dy = dArr[vIdx * 3 + 1];
        const dz = dArr[vIdx * 3 + 2];
        outMorphs[m].push3(dx, dy, dz);
        const mb = morphBounds[m];
        if (dx < mb.min[0]) mb.min[0] = dx;
        if (dy < mb.min[1]) mb.min[1] = dy;
        if (dz < mb.min[2]) mb.min[2] = dz;
        if (dx > mb.max[0]) mb.max[0] = dx;
        if (dy > mb.max[1]) mb.max[1] = dy;
        if (dz > mb.max[2]) mb.max[2] = dz;
      }

      if (raw.pointFloatAttrs && customFloatKeys.length > 0) {
        for (let ci = 0; ci < customFloatKeys.length; ci++) {
          const srcArr = raw.pointFloatAttrs[customFloatKeys[ci]];
          const b = outCustomFloats[ci];
          const n = b.length + 1;
          if (n > b.data.length) {
            const next = new Float32Array(Math.max(n, b.data.length * 2));
            next.set(b.data.subarray(0, b.length));
            b.data = next;
          }
          b.data[b.length] = srcArr[vIdx] ?? 0;
          b.length = n;
        }
      }
      if (raw.pointVec3Attrs && customVec3Keys.length > 0) {
        for (let ci = 0; ci < customVec3Keys.length; ci++) {
          const srcArr = raw.pointVec3Attrs[customVec3Keys[ci]];
          // Convert Blender Z-up vec3 -> Y-up (x, z, -y) unless it's a UV/color/local attribute
          const keyLower = customVec3Keys[ci].toLowerCase();
          if (keyLower.includes('uv') || keyLower.startsWith('__')) {
            outCustomVec3s[ci].push3(
              srcArr[vIdx * 3] ?? 0,
              srcArr[vIdx * 3 + 1] ?? 0,
              srcArr[vIdx * 3 + 2] ?? 0,
            );
          } else {
            outCustomVec3s[ci].push3(
              srcArr[vIdx * 3] ?? 0,
              srcArr[vIdx * 3 + 2] ?? 0,
              -(srcArr[vIdx * 3 + 1] ?? 0),
            );
          }
        }
      }
      if (raw.loopFloatAttrs && customLoopFloatKeys.length > 0) {
        for (let ci = 0; ci < customLoopFloatKeys.length; ci++) {
          const srcArr = raw.loopFloatAttrs[customLoopFloatKeys[ci]];
          const b = outCustomLoopFloats[ci];
          const n = b.length + 1;
          if (n > b.data.length) {
            const next = new Float32Array(Math.max(n, b.data.length * 2));
            next.set(b.data.subarray(0, b.length));
            b.data = next;
          }
          b.data[b.length] = srcArr[loopIdx] ?? 0;
          b.length = n;
        }
      }
      if (raw.loopVec3Attrs && customLoopVec3Keys.length > 0) {
        for (let ci = 0; ci < customLoopVec3Keys.length; ci++) {
          const srcArr = raw.loopVec3Attrs[customLoopVec3Keys[ci]];
          outCustomLoopVec3s[ci].push3(
            srcArr[loopIdx * 3] ?? 0,
            srcArr[loopIdx * 3 + 1] ?? 0,
            srcArr[loopIdx * 3 + 2] ?? 0,
          );
        }
      }

      if (px < minX) minX = px;
      if (py < minY) minY = py;
      if (pz < minZ) minZ = pz;
      if (px > maxX) maxX = px;
      if (py > maxY) maxY = py;
      if (pz > maxZ) maxZ = pz;

      if (allowDedupe) {
        smoothNext.push(smoothHead[vIdx]);
        smoothHead[vIdx] = id;
      } else {
        smoothNext.push(-1);
      }
      return id;
    };

    for (let p = 0; p < totPoly; p++) {
      if (clampedMat[p] !== slot) continue;
      const start = polyLoopStarts[p];
      const count = polyLoopCounts[p];
      if (count < 3 || start < 0 || start + count > totLoop) continue;

      if (count > scratchCorners.length) {
        scratchCorners = new Int32Array(count * 2);
      }

      const isSmooth = polySmooth[p] !== 0;
      const fnx = faceNormals[p * 3];
      const fny = faceNormals[p * 3 + 1];
      const fnz = faceNormals[p * 3 + 2];

      for (let k = 0; k < count; k++) {
        const loopIdx = start + k;
        const vIdx = loopVerts[loopIdx];
        if (vIdx < 0 || vIdx >= totVert) {
          scratchCorners[k] = 0;
          continue;
        }
        if (isSmooth) {
          scratchCorners[k] = emitVertex(
            vIdx,
            smoothNormals[vIdx * 3],
            smoothNormals[vIdx * 3 + 1],
            smoothNormals[vIdx * 3 + 2],
            loopIdx,
            true,
          );
        } else {
          scratchCorners[k] = emitVertex(vIdx, fnx, fny, fnz, loopIdx, false);
        }
      }

      if (count === 3) {
        outIdx.push3(scratchCorners[0], scratchCorners[1], scratchCorners[2]);
      } else if (count === 4) {
        const c0 = scratchCorners[0], c1 = scratchCorners[1], c2 = scratchCorners[2], c3 = scratchCorners[3];
        const p0x = outPos.data[c0 * 3], p0y = outPos.data[c0 * 3 + 1], p0z = outPos.data[c0 * 3 + 2];
        const p1x = outPos.data[c1 * 3], p1y = outPos.data[c1 * 3 + 1], p1z = outPos.data[c1 * 3 + 2];
        const p2x = outPos.data[c2 * 3], p2y = outPos.data[c2 * 3 + 1], p2z = outPos.data[c2 * 3 + 2];
        const p3x = outPos.data[c3 * 3], p3y = outPos.data[c3 * 3 + 1], p3z = outPos.data[c3 * 3 + 2];

        const a1x = p1x - p0x, a1y = p1y - p0y, a1z = p1z - p0z;
        const b1x = p2x - p0x, b1y = p2y - p0y, b1z = p2z - p0z;
        const n1 = (a1y * b1z - a1z * b1y) * fnx + (a1z * b1x - a1x * b1z) * fny + (a1x * b1y - a1y * b1x) * fnz;

        const a2x = p2x - p0x, a2y = p2y - p0y, a2z = p2z - p0z;
        const b2x = p3x - p0x, b2y = p3y - p0y, b2z = p3z - p0z;
        const n2 = (a2y * b2z - a2z * b2y) * fnx + (a2z * b2x - a2x * b2z) * fny + (a2x * b2y - a2y * b2x) * fnz;

        if (n1 >= 0 && n2 >= 0) {
          outIdx.push3(c0, c1, c2);
          outIdx.push3(c0, c2, c3);
        } else {
          outIdx.push3(c1, c2, c3);
          outIdx.push3(c1, c3, c0);
        }
      } else {
        triangulateNgon(scratchCorners, count, outPos.data, fnx, fny, fnz, outIdx);
      }
    }

    if (outVertCount === 0 || outIdx.length === 0) continue;

    let indices: Uint16Array | Uint32Array;
    if (outVertCount <= 65535) {
      indices = new Uint16Array(outIdx.length);
      for (let i = 0; i < outIdx.length; i++) indices[i] = outIdx.data[i];
    } else {
      indices = new Uint32Array(outIdx.length);
      for (let i = 0; i < outIdx.length; i++) indices[i] = outIdx.data[i];
    }

    const morphTargets: BlendMorphTarget[] = shapeKeys.map((sk, idx) => ({
      name: sk.name,
      weight: sk.value,
      positionDeltas: outMorphs[idx].toArray(),
      min: morphBounds[idx].min,
      max: morphBounds[idx].max,
    }));

    let customAttributes: Record<string, { itemSize: number; array: Float32Array }> | undefined;
    if (
      customFloatKeys.length > 0 ||
      customVec3Keys.length > 0 ||
      customLoopFloatKeys.length > 0 ||
      customLoopVec3Keys.length > 0
    ) {
      customAttributes = {};
      for (let ci = 0; ci < customFloatKeys.length; ci++) {
        customAttributes[customFloatKeys[ci]] = {
          itemSize: 1,
          array: outCustomFloats[ci].toArray(),
        };
      }
      for (let ci = 0; ci < customVec3Keys.length; ci++) {
        customAttributes[customVec3Keys[ci]] = {
          itemSize: 3,
          array: outCustomVec3s[ci].toArray(),
        };
      }
      for (let ci = 0; ci < customLoopFloatKeys.length; ci++) {
        customAttributes[customLoopFloatKeys[ci]] = {
          itemSize: 1,
          array: outCustomLoopFloats[ci].toArray(),
        };
      }
      for (let ci = 0; ci < customLoopVec3Keys.length; ci++) {
        customAttributes[customLoopVec3Keys[ci]] = {
          itemSize: 3,
          array: outCustomLoopVec3s[ci].toArray(),
        };
      }
    }

    primitives.push({
      materialSlot: slot,
      positions: outPos.toArray(),
      normals: outNorm.toArray(),
      uvs: outUV ? outUV.toArray() : null,
      colors: outCol ? outCol.toArray() : null,
      joints: outJoints ? outJoints.toArray() : null,
      weights: outWeights ? outWeights.toArray() : null,
      morphTargets,
      indices,
      customAttributes,
      min: [minX, minY, minZ],
      max: [maxX, maxY, maxZ],
    });
  }

  let totalVertices = 0;
  let totalTriangles = 0;
  for (const p of primitives) {
    totalVertices += p.positions.length / 3;
    totalTriangles += p.indices.length / 3;
  }

  return {
    name: raw.name,
    address: raw.address,
    primitives,
    vertexCount: totalVertices,
    polygonCount: raw.totPoly,
    triangleCount: totalTriangles,
    hasUVs: raw.loopUVsBlender !== null,
    hasVertexColors: raw.loopColors !== null,
    hasSkinning: Boolean(skinData),
    shapeKeyNames: shapeKeys.map((s) => s.name),
    shapeKeyDefaults: shapeKeys.map((s) => s.value),
    layout: raw.layout,
    materialSlots: raw.materialSlots,
    keyAddress: raw.keyAddress,
  };
}
