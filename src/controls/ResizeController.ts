/**
 * @module controls/ResizeController
 * Throttled `ResizeObserver` (with `window.resize` fallback) keeping renderer,
 * camera projection, and post-processing targets responsive without layout thrash.
 */

export interface ResizeControllerOptions {
  /** Debounce/throttle interval in milliseconds (default: `80`). */
  throttleMs?: number;
  /** Callback invoked with non-zero integer container width & height. */
  onResize: (width: number, height: number) => void;
}

export class ResizeController {
  private readonly element: HTMLElement;
  private readonly throttleMs: number;
  private readonly onResize: (width: number, height: number) => void;
  private observer: ResizeObserver | null = null;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private active = false;
  private lastW = 0;
  private lastH = 0;

  private readonly boundTrigger = () => this.schedule();

  constructor(element: HTMLElement, options: ResizeControllerOptions) {
    this.element = element;
    this.throttleMs = options.throttleMs ?? 80;
    this.onResize = options.onResize;
  }

  /** Starts observing container size changes. */
  attach(): void {
    if (this.active) return;
    this.active = true;

    if (typeof ResizeObserver !== 'undefined') {
      this.observer = new ResizeObserver(() => this.schedule());
      this.observer.observe(this.element);
    } else if (typeof window !== 'undefined') {
      window.addEventListener('resize', this.boundTrigger, { passive: true });
    }
  }

  /** Stops observing container size changes and cancels pending resize ticks. */
  detach(): void {
    if (!this.active) return;
    this.active = false;

    if (this.observer) {
      this.observer.disconnect();
      this.observer = null;
    }
    if (typeof window !== 'undefined') {
      window.removeEventListener('resize', this.boundTrigger);
    }
    if (this.timer !== null) {
      clearTimeout(this.timer);
      this.timer = null;
    }
  }

  /** Immediately measures and notifies if dimensions changed. */
  measureNow(): { width: number; height: number } {
    const width = Math.max(1, Math.floor(this.element.clientWidth || 1));
    const height = Math.max(1, Math.floor(this.element.clientHeight || 1));
    this.lastW = width;
    this.lastH = height;
    this.onResize(width, height);
    return { width, height };
  }

  dispose(): void {
    this.detach();
  }

  private schedule(): void {
    if (this.timer !== null) return;
    this.timer = setTimeout(() => {
      this.timer = null;
      if (!this.active) return;
      const width = Math.max(1, Math.floor(this.element.clientWidth || 1));
      const height = Math.max(1, Math.floor(this.element.clientHeight || 1));
      if (width !== this.lastW || height !== this.lastH) {
        this.lastW = width;
        this.lastH = height;
        this.onResize(width, height);
      }
    }, this.throttleMs);
  }
}
