/**
 * @module scene/FeatureManager
 * Unified runtime feature-toggle system allowing all 9 PlugBlend subsystems to be
 * enabled or disabled at init or live at runtime without breaking the render loop.
 */
import type { FeatureFlags, PlugBlendFeature } from '../core/types.js';
import { DEFAULT_FEATURE_FLAGS } from './defaults.js';

export type { FeatureFlags, PlugBlendFeature };

export type FeatureChangeListener = (
  feature: PlugBlendFeature,
  enabled: boolean,
  allFlags: Readonly<FeatureFlags>,
) => void;

export const ALL_PLUGBLEND_FEATURES: readonly PlugBlendFeature[] = [
  'lighting',
  'shadows',
  'postProcessing',
  'animations',
  'scrollSync',
  'physics',
  'orbitControls',
  'autoResize',
  'debugHUD',
] as const;

/**
 * Manages live boolean state and subscriber dispatch for all 9 `PlugBlendFeature` flags.
 */
export class FeatureManager {
  private readonly flags: FeatureFlags;
  private readonly perFeature = new Map<PlugBlendFeature, Set<(enabled: boolean) => void>>();
  private readonly globalListeners = new Set<FeatureChangeListener>();

  constructor(initial?: Partial<FeatureFlags>) {
    this.flags = { ...DEFAULT_FEATURE_FLAGS, ...initial };
  }

  /** Returns `true` if `feature` is currently enabled. */
  isEnabled(feature: PlugBlendFeature): boolean {
    return this.flags[feature];
  }

  /** Returns an immutable snapshot of all 9 feature flags. */
  getAll(): Readonly<FeatureFlags> {
    return { ...this.flags };
  }

  /**
   * Toggles `feature` to `enabled` (or flips its current value when omitted) and
   * notifies subsystem handlers cleanly.
   */
  toggle(feature: PlugBlendFeature, enabled?: boolean): boolean {
    const next = enabled !== undefined ? Boolean(enabled) : !this.flags[feature];
    if (this.flags[feature] === next) return next;
    this.flags[feature] = next;

    const handlers = this.perFeature.get(feature);
    if (handlers) {
      for (const fn of handlers) {
        try {
          fn(next);
        } catch (err) {
          console.error(`[PlugBlend] Feature handler failed for "${feature}":`, err);
        }
      }
    }

    const snapshot = this.getAll();
    for (const listener of this.globalListeners) {
      try {
        listener(feature, next, snapshot);
      } catch (err) {
        console.error('[PlugBlend] Feature change listener error:', err);
      }
    }
    return next;
  }

  /** Applies multiple feature flags in a single call. */
  setMany(partial: Partial<FeatureFlags>): Readonly<FeatureFlags> {
    for (const key of ALL_PLUGBLEND_FEATURES) {
      if (partial[key] !== undefined) {
        this.toggle(key, partial[key]);
      }
    }
    return this.getAll();
  }

  /** Subscribes to changes on a single feature flag. Returns an unsubscribe function. */
  onFeature(feature: PlugBlendFeature, handler: (enabled: boolean) => void): () => void {
    let set = this.perFeature.get(feature);
    if (!set) {
      set = new Set();
      this.perFeature.set(feature, set);
    }
    set.add(handler);
    return () => set!.delete(handler);
  }

  /** Subscribes to any feature flag change. Returns an unsubscribe function. */
  onChange(listener: FeatureChangeListener): () => void {
    this.globalListeners.add(listener);
    return () => this.globalListeners.delete(listener);
  }

  clearListeners(): void {
    this.perFeature.clear();
    this.globalListeners.clear();
  }
}
