/**
 * @module parser/blend.worker
 * Dedicated ES Module Web Worker that decompresses and parses native `.blend` binary files
 * completely off the main thread, transferring geometry & texture `ArrayBuffer`s back zero-copy.
 */
import type { LoadProgressEvent, ParseBlendOptions, ParsedBlendScene } from '../core/types.js';
import { PlugBlendError, type PlugBlendErrorCode } from '../utils/errors.js';
import { parseBlendScene } from './parseBlendScene.js';
import { collectTransferables } from './transferable.js';

export type SerializableParseOptions = Omit<
  ParseBlendOptions,
  'decompressZstd' | 'decompressGzip' | 'extensions' | 'onProgress'
>;

export interface WorkerParseRequest {
  id: number;
  type: 'parse';
  buffer: ArrayBuffer;
  options: SerializableParseOptions;
}

export type WorkerParseResponse =
  | { id: number; type: 'progress'; event: LoadProgressEvent }
  | { id: number; type: 'result'; scene: ParsedBlendScene }
  | { id: number; type: 'error'; message: string; code?: PlugBlendErrorCode; stack?: string };

interface WorkerGlobalLike {
  onmessage: ((ev: MessageEvent<WorkerParseRequest>) => void) | null;
  postMessage: (message: WorkerParseResponse, transfer?: Transferable[]) => void;
}

const workerScope = self as unknown as WorkerGlobalLike;

workerScope.onmessage = async (ev: MessageEvent<WorkerParseRequest>) => {
  const msg = ev.data;
  if (!msg || msg.type !== 'parse') return;

  try {
    const scene = await parseBlendScene(msg.buffer, msg.options, (event) => {
      workerScope.postMessage({ id: msg.id, type: 'progress', event });
    });

    const transferables = collectTransferables(scene);
    workerScope.postMessage({ id: msg.id, type: 'result', scene }, transferables);
  } catch (err) {
    const error = err instanceof Error ? err : new Error(String(err));
    const code = err instanceof PlugBlendError ? err.code : undefined;
    workerScope.postMessage({
      id: msg.id,
      type: 'error',
      message: error.message,
      code,
      stack: error.stack,
    });
  }
};
