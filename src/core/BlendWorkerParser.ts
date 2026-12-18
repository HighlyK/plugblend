/**
 * @module core/BlendWorkerParser
 * Engine-agnostic, off-main-thread native `.blend` binary parser (`plugblend/core`).
 * Streams `.blend` URLs / Blobs / Files / Buffers, delegates decompression + SDNA/geometry
 * parsing into a dedicated Web Worker with zero-copy Transferable `ArrayBuffer`s, and falls
 * back gracefully to the main thread when `useWorker: false` or Workers are unavailable.
 */
import { defaultExtensionRegistry } from '../extensions/registry.js';
import type {
  SerializableParseOptions,
  WorkerParseRequest,
  WorkerParseResponse,
} from '../parser/blend.worker.js';
import { parseBlendScene } from '../parser/parseBlendScene.js';
import { PlugBlendError } from '../utils/errors.js';
import { logger } from '../utils/logger.js';
import type {
  BlendSource,
  BlendWorkerParserOptions,
  LoadProgressEvent,
  ParsedBlendScene,
} from './types.js';

export interface BlendWorkerParseMeta {
  usedWorker: boolean;
  downloadMs: number;
  parseMs: number;
  totalMs: number;
  sourceLabel: string;
}

export interface BlendWorkerParseResult {
  scene: ParsedBlendScene;
  meta: BlendWorkerParseMeta;
}

interface PendingJob {
  resolve: (scene: ParsedBlendScene) => void;
  reject: (err: Error) => void;
  onProgress?: (event: LoadProgressEvent) => void;
}

function nowMs(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

function isAbortError(err: unknown): boolean {
  return err instanceof Error && err.name === 'AbortError';
}

function canUseWorkers(): boolean {
  return typeof Worker !== 'undefined' && typeof self !== 'undefined';
}

function hasMainThreadOnlyHooks(opts: BlendWorkerParserOptions): boolean {
  return Boolean(
    opts.decompressZstd ||
      opts.decompressGzip ||
      opts.extensions?.hasParserExtensions() ||
      defaultExtensionRegistry.hasParserExtensions(),
  );
}

/**
 * Reusable engine-agnostic `.blend` loader & off-main-thread Web Worker parser.
 * Zero Three.js dependencies — suitable for Three.js, Babylon.js, PlayCanvas, or custom WebGPU engines.
 */
export class BlendWorkerParser {
  private worker: Worker | null = null;
  private nextJobId = 1;
  private readonly pending = new Map<number, PendingJob>();
  private readonly defaults: BlendWorkerParserOptions;
  private disposed = false;

  constructor(defaults: BlendWorkerParserOptions = {}) {
    this.defaults = { useWorker: true, ...defaults };
  }

  /**
   * Loads and parses a `.blend` file from a URL, `ArrayBuffer`, `Uint8Array`, `File`, or `Blob`,
   * returning the engine-agnostic `ParsedBlendScene` AST.
   */
  async load(
    source: BlendSource,
    options: BlendWorkerParserOptions = {},
  ): Promise<ParsedBlendScene> {
    const { scene } = await this.loadWithMeta(source, options);
    return scene;
  }

  /**
   * Parses raw in-memory `.blend` bytes (`ArrayBuffer` or `Uint8Array`), off-main-thread
   * in a Web Worker when enabled and supported.
   */
  async parse(
    buffer: ArrayBuffer | Uint8Array,
    options: BlendWorkerParserOptions = {},
  ): Promise<ParsedBlendScene> {
    const { scene } = await this.loadWithMeta(buffer, options);
    return scene;
  }

  /**
   * Loads & parses a `.blend` source and returns both the parsed AST and timing metadata.
   */
  async loadWithMeta(
    source: BlendSource,
    options: BlendWorkerParserOptions = {},
  ): Promise<BlendWorkerParseResult> {
    if (this.disposed) {
      throw new PlugBlendError('DISPOSED', 'BlendWorkerParser has been disposed.');
    }

    const opts: BlendWorkerParserOptions = { ...this.defaults, ...options };
    const tStart = nowMs();
    const sourceLabel = this.describeSource(source);

    const report = (event: LoadProgressEvent) => {
      try {
        opts.onProgress?.(event);
      } catch {
        // Ignore user callback errors during progress notifications
      }
    };

    try {
      this.throwIfAborted(opts.signal);

      // 1. Acquire raw .blend ArrayBuffer with streaming progress
      const tDownload0 = nowMs();
      const { buffer, ownsBuffer } = await this.acquireBuffer(source, opts.signal, report);
      const downloadMs = +(nowMs() - tDownload0).toFixed(2);
      this.throwIfAborted(opts.signal);

      // 2. Parse off-main-thread in Web Worker (zero-copy Transferables), with safe fallback
      const parseOpts: SerializableParseOptions = {
        sceneName: opts.sceneName,
        allScenes: opts.allScenes,
        includeHidden: opts.includeHidden,
        includeLights: opts.includeLights,
        includeCameras: opts.includeCameras,
        evaluateModifiers: opts.evaluateModifiers,
        includeAnimations: opts.includeAnimations,
        includeProceduralShaders: opts.includeProceduralShaders,
        tessellateCurves: opts.tessellateCurves,
        expandCollectionInstances: opts.expandCollectionInstances,
        allowBuiltinZstd: opts.allowBuiltinZstd,
      };

      const wantWorker =
        opts.useWorker !== false && canUseWorkers() && !hasMainThreadOnlyHooks(opts);

      let usedWorker = false;
      let scene: ParsedBlendScene;
      const tParse0 = nowMs();

      if (wantWorker) {
        try {
          const workerBuf = ownsBuffer ? buffer : buffer.slice(0);
          scene = await this.parseInWorker(workerBuf, parseOpts, opts, report);
          usedWorker = true;
        } catch (workerErr) {
          if (isAbortError(workerErr) || workerErr instanceof PlugBlendError) {
            throw workerErr;
          }
          // Fallback transparently to main thread if Worker fails to instantiate (e.g. strict CSP)
          this.terminateWorker();
          logger.warn(
            `Web Worker unavailable (${workerErr instanceof Error ? workerErr.message : String(workerErr)}); falling back to main-thread parser.`,
          );
          scene = await parseBlendScene(buffer, opts, (ev) => {
            report({ ...ev, progress: 0.35 + ev.progress * 0.65 });
          });
          scene.warnings.push({
            code: 'WORKER_FALLBACK',
            message: `Web Worker unavailable (${workerErr instanceof Error ? workerErr.message : String(workerErr)}); parsed on main thread.`,
          });
        }
      } else {
        scene = await parseBlendScene(buffer, opts, (ev) => {
          report({ ...ev, progress: 0.35 + ev.progress * 0.65 });
        });
      }

      this.throwIfAborted(opts.signal);
      const parseMs = +(nowMs() - tParse0).toFixed(2);
      const totalMs = +(nowMs() - tStart).toFixed(2);

      report({
        stage: 'complete',
        progress: 1,
        message: `Parsed ${sourceLabel} (${scene.stats.triangleCount.toLocaleString()} tris)`,
      });

      opts.onLoad?.(scene);
      return {
        scene,
        meta: { usedWorker, downloadMs, parseMs, totalMs, sourceLabel },
      };
    } catch (err) {
      const error = err instanceof Error ? err : new Error(String(err));
      opts.onError?.(error);
      throw error;
    }
  }

  /** Terminates any active Web Worker and rejects pending jobs. */
  dispose(): void {
    this.disposed = true;
    const err = new PlugBlendError('DISPOSED', 'BlendWorkerParser disposed while parsing.');
    for (const job of this.pending.values()) {
      job.reject(err);
    }
    this.pending.clear();
    this.terminateWorker();
  }

  private terminateWorker(): void {
    if (this.worker) {
      try {
        this.worker.terminate();
      } catch {
        // Ignore termination failures
      }
      this.worker = null;
    }
  }

  private describeSource(source: BlendSource): string {
    if (typeof source === 'string') return source.split('/').pop()?.split('?')[0] || source;
    if (source instanceof URL) return source.pathname.split('/').pop() || source.href;
    if (typeof File !== 'undefined' && source instanceof File) return source.name;
    if (typeof Blob !== 'undefined' && source instanceof Blob) return 'blob.blend';
    return 'memory.blend';
  }

  private throwIfAborted(signal?: AbortSignal): void {
    if (signal?.aborted) {
      const err = new Error('Blend parse aborted');
      err.name = 'AbortError';
      throw err;
    }
  }

  private async acquireBuffer(
    source: BlendSource,
    signal: AbortSignal | undefined,
    report: (ev: LoadProgressEvent) => void,
  ): Promise<{ buffer: ArrayBuffer; ownsBuffer: boolean }> {
    if (source instanceof ArrayBuffer) {
      report({
        stage: 'downloading',
        progress: 0.35,
        loadedBytes: source.byteLength,
        totalBytes: source.byteLength,
        message: 'Reading in-memory .blend buffer…',
      });
      return { buffer: source, ownsBuffer: false };
    }

    if (source instanceof Uint8Array) {
      const owns = source.byteOffset === 0 && source.byteLength === source.buffer.byteLength;
      const buf = owns
        ? (source.buffer as ArrayBuffer)
        : (source.buffer.slice(source.byteOffset, source.byteOffset + source.byteLength) as ArrayBuffer);
      report({
        stage: 'downloading',
        progress: 0.35,
        loadedBytes: buf.byteLength,
        totalBytes: buf.byteLength,
        message: 'Reading in-memory .blend bytes…',
      });
      return { buffer: buf, ownsBuffer: !owns };
    }

    if (typeof Blob !== 'undefined' && source instanceof Blob) {
      report({
        stage: 'downloading',
        progress: 0.12,
        totalBytes: source.size,
        message: `Reading ${(source.size / 1024 / 1024).toFixed(2)} MB .blend file…`,
      });
      const buffer = await source.arrayBuffer();
      report({
        stage: 'downloading',
        progress: 0.35,
        loadedBytes: buffer.byteLength,
        totalBytes: buffer.byteLength,
        message: 'File read complete',
      });
      return { buffer, ownsBuffer: true };
    }

    // URL string or URL object — stream with fetch()
    const url = source instanceof URL ? source.href : String(source);
    report({
      stage: 'downloading',
      progress: 0.02,
      message: `Fetching ${this.describeSource(source)}…`,
    });

    const response = await fetch(url, { signal });
    if (!response.ok) {
      throw new PlugBlendError(
        'NETWORK_ERROR',
        `Failed to fetch .blend asset (${response.status} ${response.statusText}): ${url}`,
        { hint: 'Verify the file exists and is served with a 200 OK binary response.' },
      );
    }

    const totalHeader = response.headers.get('content-length');
    const totalBytes = totalHeader ? Number.parseInt(totalHeader, 10) : 0;

    if (!response.body || typeof response.body.getReader !== 'function') {
      const buffer = await response.arrayBuffer();
      report({
        stage: 'downloading',
        progress: 0.35,
        loadedBytes: buffer.byteLength,
        totalBytes: buffer.byteLength,
        message: 'Download complete',
      });
      return { buffer, ownsBuffer: true };
    }

    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let loadedBytes = 0;

    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        chunks.push(value);
        loadedBytes += value.byteLength;
        const frac = totalBytes > 0 ? Math.min(1, loadedBytes / totalBytes) : 0.5;
        report({
          stage: 'downloading',
          progress: 0.02 + frac * 0.33,
          loadedBytes,
          totalBytes: totalBytes || undefined,
          message:
            totalBytes > 0
              ? `Downloading .blend (${(loadedBytes / 1024 / 1024).toFixed(1)} / ${(totalBytes / 1024 / 1024).toFixed(1)} MB)…`
              : `Downloading .blend (${(loadedBytes / 1024 / 1024).toFixed(1)} MB)…`,
        });
      }
    }

    const combined = new Uint8Array(loadedBytes);
    let offset = 0;
    for (const chunk of chunks) {
      combined.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return { buffer: combined.buffer, ownsBuffer: true };
  }

  private ensureWorker(opts: BlendWorkerParserOptions): Worker {
    if (this.worker) return this.worker;

    const w = opts.workerFactory
      ? opts.workerFactory()
      : opts.workerUrl
        ? new Worker(opts.workerUrl, { type: 'module' })
        : new Worker(new URL('../parser/blend.worker.js', import.meta.url), { type: 'module' });

    w.onmessage = (ev: MessageEvent<WorkerParseResponse>) => {
      const msg = ev.data;
      if (!msg) return;
      const job = this.pending.get(msg.id);
      if (!job) return;

      if (msg.type === 'progress') {
        job.onProgress?.(msg.event);
      } else if (msg.type === 'result') {
        this.pending.delete(msg.id);
        job.resolve(msg.scene);
      } else if (msg.type === 'error') {
        this.pending.delete(msg.id);
        const err = msg.code
          ? new PlugBlendError(msg.code, msg.message)
          : new Error(msg.message);
        if (msg.stack) err.stack = msg.stack;
        job.reject(err);
      }
    };

    w.onerror = (ev: ErrorEvent) => {
      const err = new Error(ev.message || 'PlugBlend Web Worker failed to execute');
      for (const job of this.pending.values()) {
        job.reject(err);
      }
      this.pending.clear();
      this.terminateWorker();
    };

    this.worker = w;
    return w;
  }

  private parseInWorker(
    buffer: ArrayBuffer,
    parseOpts: SerializableParseOptions,
    loaderOpts: BlendWorkerParserOptions,
    report: (ev: LoadProgressEvent) => void,
  ): Promise<ParsedBlendScene> {
    const worker = this.ensureWorker(loaderOpts);
    const id = this.nextJobId++;

    return new Promise<ParsedBlendScene>((resolve, reject) => {
      const onAbort = () => {
        this.pending.delete(id);
        this.terminateWorker();
        const err = new Error('Blend worker parse aborted');
        err.name = 'AbortError';
        reject(err);
      };

      if (loaderOpts.signal) {
        if (loaderOpts.signal.aborted) {
          onAbort();
          return;
        }
        loaderOpts.signal.addEventListener('abort', onAbort, { once: true });
      }

      this.pending.set(id, {
        resolve: (scene) => {
          loaderOpts.signal?.removeEventListener('abort', onAbort);
          resolve(scene);
        },
        reject: (err) => {
          loaderOpts.signal?.removeEventListener('abort', onAbort);
          reject(err);
        },
        onProgress: (ev) => {
          report({ ...ev, progress: 0.35 + ev.progress * 0.65 });
        },
      });

      const req: WorkerParseRequest = {
        id,
        type: 'parse',
        buffer,
        options: parseOpts,
      };
      // Zero-copy transfer of the raw .blend buffer into the Web Worker
      worker.postMessage(req, [buffer]);
    });
  }
}
