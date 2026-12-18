/**
 * @module utils/errors
 * Actionable, typed error hierarchy for PlugBlend binary parsing, compression,
 * header version validation, and scene loading.
 */

export type PlugBlendErrorCode =
  | 'INVALID_INPUT'
  | 'UNSUPPORTED_COMPRESSION'
  | 'DECOMPRESSION_FAILED'
  | 'INVALID_HEADER'
  | 'UNSUPPORTED_VERSION'
  | 'MISSING_DNA'
  | 'CORRUPT_BLOCK'
  | 'NETWORK_ERROR'
  | 'WORKER_ERROR'
  | 'DISPOSED';

/**
 * Base error class thrown by PlugBlend for all recoverable and non-recoverable
 * parsing, compression, network, and lifecycle failures.
 */
export class PlugBlendError extends Error {
  readonly code: PlugBlendErrorCode;
  readonly hint?: string;
  override readonly cause?: unknown;

  constructor(
    code: PlugBlendErrorCode,
    message: string,
    options?: { hint?: string; cause?: unknown },
  ) {
    const fullMessage = options?.hint ? `${message} Hint: ${options.hint}` : message;
    super(fullMessage);
    this.name = 'PlugBlendError';
    this.code = code;
    this.hint = options?.hint;
    this.cause = options?.cause;
  }
}

/**
 * Thrown when a `.blend` file uses an unrecognized or unconfigured compression stream,
 * or when Gzip / Zstandard decompression fails.
 */
export class PlugBlendCompressionError extends PlugBlendError {
  readonly detectedFormat: string;

  constructor(
    code: 'UNSUPPORTED_COMPRESSION' | 'DECOMPRESSION_FAILED',
    detectedFormat: string,
    message: string,
    options?: { hint?: string; cause?: unknown },
  ) {
    super(code, message, options);
    this.name = 'PlugBlendCompressionError';
    this.detectedFormat = detectedFormat;
  }
}

/**
 * Thrown when `.blend` header magic bytes, pointer size flags, endianness flags,
 * or Blender binary format versions are invalid or unsupported.
 */
export class PlugBlendHeaderError extends PlugBlendError {
  readonly magicHex?: string;
  readonly formatVersion?: number;

  constructor(
    code: 'INVALID_HEADER' | 'UNSUPPORTED_VERSION',
    message: string,
    options?: { magicHex?: string; formatVersion?: number; hint?: string; cause?: unknown },
  ) {
    super(code, message, options);
    this.name = 'PlugBlendHeaderError';
    this.magicHex = options?.magicHex;
    this.formatVersion = options?.formatVersion;
  }
}

/**
 * Thrown when required binary structures (such as `DNA1` SDNA schemas) are missing
 * or structurally corrupted.
 */
export class PlugBlendFormatError extends PlugBlendError {
  constructor(
    code: 'MISSING_DNA' | 'CORRUPT_BLOCK' | 'INVALID_INPUT',
    message: string,
    options?: { hint?: string; cause?: unknown },
  ) {
    super(code, message, options);
    this.name = 'PlugBlendFormatError';
  }
}
