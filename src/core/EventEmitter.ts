/**
 * @module core/EventEmitter
 * Minimal, zero-dependency, strongly-typed event bus for EasyblendWeb lifecycle & telemetry hooks.
 */

export type EventMap = Record<string, unknown>;
export type EventHandler<T> = (payload: T) => void;

export class EventEmitter<TEvents extends EventMap> {
  private listeners = new Map<keyof TEvents, Set<EventHandler<unknown>>>();

  /** Subscribes a handler to `event` and returns an unsubscribe function. */
  on<K extends keyof TEvents>(event: K, handler: EventHandler<TEvents[K]>): () => void {
    let set = this.listeners.get(event);
    if (!set) {
      set = new Set();
      this.listeners.set(event, set);
    }
    set.add(handler as EventHandler<unknown>);
    return () => this.off(event, handler);
  }

  /** Subscribes a handler that automatically unsubscribes after firing once. */
  once<K extends keyof TEvents>(event: K, handler: EventHandler<TEvents[K]>): () => void {
    const wrapper: EventHandler<TEvents[K]> = (payload) => {
      this.off(event, wrapper);
      handler(payload);
    };
    return this.on(event, wrapper);
  }

  /** Unsubscribes a previously registered handler. */
  off<K extends keyof TEvents>(event: K, handler: EventHandler<TEvents[K]>): void {
    const set = this.listeners.get(event);
    if (!set) return;
    set.delete(handler as EventHandler<unknown>);
    if (set.size === 0) this.listeners.delete(event);
  }

  /** Emits an event payload synchronously to all current listeners. */
  emit<K extends keyof TEvents>(event: K, payload: TEvents[K]): void {
    const set = this.listeners.get(event);
    if (!set || set.size === 0) return;
    for (const fn of Array.from(set)) {
      try {
        (fn as EventHandler<TEvents[K]>)(payload);
      } catch (err) {
        console.error(`[EasyblendWeb] Error inside "${String(event)}" listener:`, err);
      }
    }
  }

  /** Removes all registered listeners across all events. */
  clear(): void {
    this.listeners.clear();
  }
}
