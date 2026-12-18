/**
 * @module utils/logger
 * Lightweight scoped logger for PlugBlend diagnostics, fallback notices, and warnings.
 */

export type LogLevel = 'silent' | 'error' | 'warn' | 'info' | 'debug';

const LEVEL_PRIORITY: Record<LogLevel, number> = {
  silent: 0,
  error: 1,
  warn: 2,
  info: 3,
  debug: 4,
};

export interface PlugBlendLogger {
  readonly level: LogLevel;
  setLevel(level: LogLevel): void;
  error(message: string, ...args: unknown[]): void;
  warn(message: string, ...args: unknown[]): void;
  info(message: string, ...args: unknown[]): void;
  debug(message: string, ...args: unknown[]): void;
}

class ScopedLogger implements PlugBlendLogger {
  private _level: LogLevel;
  private readonly prefix: string;

  constructor(prefix: string, level: LogLevel = 'warn') {
    this.prefix = prefix;
    this._level = level;
  }

  get level(): LogLevel {
    return this._level;
  }

  setLevel(level: LogLevel): void {
    this._level = level;
  }

  private canLog(level: LogLevel): boolean {
    return LEVEL_PRIORITY[level] <= LEVEL_PRIORITY[this._level];
  }

  error(message: string, ...args: unknown[]): void {
    if (this.canLog('error')) console.error(`${this.prefix} ${message}`, ...args);
  }

  warn(message: string, ...args: unknown[]): void {
    if (this.canLog('warn')) console.warn(`${this.prefix} ${message}`, ...args);
  }

  info(message: string, ...args: unknown[]): void {
    if (this.canLog('info')) console.info(`${this.prefix} ${message}`, ...args);
  }

  debug(message: string, ...args: unknown[]): void {
    if (this.canLog('debug')) console.debug(`${this.prefix} ${message}`, ...args);
  }
}

export function createLogger(scope = 'PlugBlend', level: LogLevel = 'warn'): PlugBlendLogger {
  return new ScopedLogger(`[${scope}]`, level);
}

/** Shared library logger (defaults to `'warn'` so fallback notices stay informative without noise). */
export const logger: PlugBlendLogger = createLogger('PlugBlend', 'warn');
