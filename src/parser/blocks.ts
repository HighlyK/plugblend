import type { BlendBlock, BlendHeader } from '../core/types.js';

export interface ParsedBlocks {
  blocks: BlendBlock[];
  blockByAddress: Map<bigint, BlendBlock>;
  localBlocksByOwner: Map<bigint, Map<bigint, BlendBlock>>;
  blocksByCode: Map<string, BlendBlock[]>;
}

function readBlockCode(bytes: Uint8Array, offset: number): string {
  let out = '';
  for (let i = 0; i < 4; i++) {
    const ch = bytes[offset + i];
    if (ch === 0) break;
    out += String.fromCharCode(ch);
  }
  return out;
}

/**
 * Scans all file blocks (`BHead4`, `SmallBHead8`, or Blender 5.0+ `LargeBHead8`)
 * starting right after the header until `ENDB`.
 */
export function parseBlocks(
  bytes: Uint8Array,
  view: DataView,
  header: BlendHeader,
): ParsedBlocks {
  const le = header.endianness === 'little';
  const blocks: BlendBlock[] = [];
  const blockByAddress = new Map<bigint, BlendBlock>();
  const localBlocksByOwner = new Map<bigint, Map<bigint, BlendBlock>>();
  const blocksByCode = new Map<string, BlendBlock[]>();
  let currentOwnerAddress = 0n;
  let currentLocalMap: Map<bigint, BlendBlock> | null = null;

  const bheadSize = header.isLargeBHead ? 32 : header.pointerSize === 8 ? 24 : 20;
  let offset = header.headerSize;
  const totalLen = bytes.byteLength;

  while (offset + bheadSize <= totalLen) {
    const code = readBlockCode(bytes, offset);
    let size: number;
    let oldAddress: bigint;
    let sdnaIndex: number;
    let count: number;
    let dataOffset: number;

    if (header.isLargeBHead) {
      // LargeBHead8 (32 bytes): code(4), SDNAnr(4), old(8), len(8), nr(8)
      sdnaIndex = view.getInt32(offset + 4, le);
      oldAddress = view.getBigUint64(offset + 8, le);
      size = Number(view.getBigInt64(offset + 16, le));
      count = Number(view.getBigInt64(offset + 24, le));
      dataOffset = offset + 32;
    } else if (header.pointerSize === 8) {
      // SmallBHead8 (24 bytes): code(4), len(4), old(8), SDNAnr(4), nr(4)
      size = view.getInt32(offset + 4, le);
      oldAddress = view.getBigUint64(offset + 8, le);
      sdnaIndex = view.getInt32(offset + 16, le);
      count = view.getInt32(offset + 20, le);
      dataOffset = offset + 24;
    } else {
      // BHead4 (20 bytes): code(4), len(4), old(4), SDNAnr(4), nr(4)
      size = view.getInt32(offset + 4, le);
      oldAddress = BigInt(view.getUint32(offset + 8, le));
      sdnaIndex = view.getInt32(offset + 12, le);
      count = view.getInt32(offset + 16, le);
      dataOffset = offset + 20;
    }

    if (size < 0 || dataOffset + size > totalLen) {
      if (code === 'ENDB') {
        size = 0;
      } else {
        throw new Error(
          `Corrupt block "${code}" at offset ${offset}: size=${size}, fileLength=${totalLen}`,
        );
      }
    }

    const isIdScopeStarter =
      code !== 'DATA' && code !== 'DNA1' && code !== 'ENDB' && code !== 'TEST' && code !== 'REND';
    if (isIdScopeStarter) {
      currentOwnerAddress = oldAddress;
      currentLocalMap = localBlocksByOwner.get(currentOwnerAddress) ?? new Map<bigint, BlendBlock>();
      localBlocksByOwner.set(currentOwnerAddress, currentLocalMap);
    }

    const block: BlendBlock = {
      code,
      size,
      oldAddress,
      ownerAddress: code === 'DATA' ? currentOwnerAddress : oldAddress,
      sdnaIndex,
      count,
      dataOffset,
    };
    blocks.push(block);

    if (oldAddress !== 0n && code !== 'ENDB' && code !== 'DNA1') {
      if (code === 'DATA' && currentLocalMap) {
        currentLocalMap.set(oldAddress, block);
      }
      // Never let a reused DATA block overwrite a top-level ID block in the global map
      const existing = blockByAddress.get(oldAddress);
      if (!existing || code !== 'DATA') {
        blockByAddress.set(oldAddress, block);
      }
    }

    let list = blocksByCode.get(code);
    if (!list) {
      list = [];
      blocksByCode.set(code, list);
    }
    list.push(block);

    offset = dataOffset + size;
    if (code === 'ENDB') {
      break;
    }
  }

  return { blocks, blockByAddress, localBlocksByOwner, blocksByCode };
}
