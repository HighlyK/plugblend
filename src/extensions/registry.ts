/**
 * @module extensions/registry
 * Central typed plugin registry for PlugBlend's v1.x–v2.0 extension hooks.
 * Supports both a shared default registry and isolated per-scene / per-parse registries.
 */
import type { AnimationRigAdapter } from './AnimationRigAdapter.js';
import type { GeometryNodeHook } from './GeometryNodeHook.js';
import type { MaterialNodeTranslator } from './MaterialNodeTranslator.js';
import type { ModifierEvaluator } from './ModifierEvaluator.js';
import type { WorldEnvironmentAdapter } from './WorldEnvironmentAdapter.js';

function insertByPriority<T extends { id: string; priority?: number }>(list: T[], item: T): () => void {
  const existingIdx = list.findIndex((entry) => entry.id === item.id);
  if (existingIdx >= 0) list.splice(existingIdx, 1);
  list.push(item);
  list.sort((a, b) => (b.priority ?? 0) - (a.priority ?? 0));
  return () => {
    const idx = list.findIndex((entry) => entry.id === item.id);
    if (idx >= 0) list.splice(idx, 1);
  };
}

/**
 * Typed registry managing optional PlugBlend extension plugins without mutating
 * the core binary `.blend` parser.
 */
export class PlugBlendExtensionRegistry {
  private readonly materialTranslators: MaterialNodeTranslator[] = [];
  private readonly modifierEvaluators: ModifierEvaluator[] = [];
  private readonly animationAdapters: AnimationRigAdapter[] = [];
  private readonly worldAdapters: WorldEnvironmentAdapter[] = [];
  private readonly geometryNodeHooks: GeometryNodeHook[] = [];

  registerMaterialNodeTranslator(translator: MaterialNodeTranslator): () => void {
    return insertByPriority(this.materialTranslators, translator);
  }

  registerModifierEvaluator(evaluator: ModifierEvaluator): () => void {
    return insertByPriority(this.modifierEvaluators, evaluator);
  }

  registerAnimationRigAdapter(adapter: AnimationRigAdapter): () => void {
    return insertByPriority(this.animationAdapters, adapter);
  }

  registerWorldEnvironmentAdapter(adapter: WorldEnvironmentAdapter): () => void {
    return insertByPriority(this.worldAdapters, adapter);
  }

  registerGeometryNodeHook(hook: GeometryNodeHook): () => void {
    return insertByPriority(this.geometryNodeHooks, hook);
  }

  getMaterialNodeTranslators(): readonly MaterialNodeTranslator[] {
    return this.materialTranslators;
  }

  getModifierEvaluators(modifierType?: string): readonly ModifierEvaluator[] {
    if (!modifierType) return this.modifierEvaluators;
    return this.modifierEvaluators.filter(
      (ev) => ev.modifierTypes.includes('*') || ev.modifierTypes.includes(modifierType),
    );
  }

  getAnimationRigAdapters(): readonly AnimationRigAdapter[] {
    return this.animationAdapters;
  }

  getWorldEnvironmentAdapters(): readonly WorldEnvironmentAdapter[] {
    return this.worldAdapters;
  }

  getGeometryNodeHooks(nodeGroupName?: string): readonly GeometryNodeHook[] {
    if (!nodeGroupName) return this.geometryNodeHooks;
    return this.geometryNodeHooks.filter((hook) => {
      if (!hook.nodeGroups || hook.nodeGroups.length === 0 || hook.nodeGroups.includes('*')) {
        return true;
      }
      return hook.nodeGroups.includes(nodeGroupName);
    });
  }

  /**
   * Returns `true` if any parse-time JS plugin hook is registered
   * (`MaterialNodeTranslator`, `ModifierEvaluator`, `AnimationRigAdapter`, or `GeometryNodeHook`).
   * Used by `BlendWorkerParser` to keep Web Workers enabled when the registry is empty.
   */
  hasParserExtensions(): boolean {
    return (
      this.materialTranslators.length > 0 ||
      this.modifierEvaluators.length > 0 ||
      this.animationAdapters.length > 0 ||
      this.geometryNodeHooks.length > 0
    );
  }

  /** Removes all registered plugins from this registry instance. */
  clear(): void {
    this.materialTranslators.length = 0;
    this.modifierEvaluators.length = 0;
    this.animationAdapters.length = 0;
    this.worldAdapters.length = 0;
    this.geometryNodeHooks.length = 0;
  }
}

/** Shared default extension registry used when no custom registry is passed in options. */
export const defaultExtensionRegistry = new PlugBlendExtensionRegistry();

/** Convenience helper registering a custom `MaterialNodeTranslator` on the default registry. */
export function registerMaterialNodeTranslator(translator: MaterialNodeTranslator): () => void {
  return defaultExtensionRegistry.registerMaterialNodeTranslator(translator);
}

/** Convenience helper registering a custom `ModifierEvaluator` on the default registry. */
export function registerModifierEvaluator(evaluator: ModifierEvaluator): () => void {
  return defaultExtensionRegistry.registerModifierEvaluator(evaluator);
}

/** Convenience helper registering a custom `AnimationRigAdapter` on the default registry. */
export function registerAnimationRigAdapter(adapter: AnimationRigAdapter): () => void {
  return defaultExtensionRegistry.registerAnimationRigAdapter(adapter);
}

/** Convenience helper registering a custom `WorldEnvironmentAdapter` on the default registry. */
export function registerWorldEnvironmentAdapter(adapter: WorldEnvironmentAdapter): () => void {
  return defaultExtensionRegistry.registerWorldEnvironmentAdapter(adapter);
}

/** Convenience helper registering a custom `GeometryNodeHook` on the default registry. */
export function registerGeometryNodeHook(hook: GeometryNodeHook): () => void {
  return defaultExtensionRegistry.registerGeometryNodeHook(hook);
}
