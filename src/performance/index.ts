/**
 * @module performance/index
 * Performance presets, adaptive DPR scaling, smart offscreen/tab-aware render loop,
 * lightweight debugHUD, and strict GPU resource disposal utilities (`plugblend/performance`).
 */
export { profileDevice, type DeviceProfile } from './DeviceProfiler.js';
export { ResourceTracker, type Disposable } from './disposal.js';
export { PerformanceHUD } from './PerformanceHUD.js';
export {
  PERFORMANCE_PRESETS,
  PerformanceManager,
  resolvePerformanceSettings,
  SHADOW_MAP_SIZES,
} from './PerformanceManager.js';
export { RenderLoop, type RenderLoopCallbacks } from './RenderLoop.js';
export {
  StreamingManager,
  type StreamingManagerOptions,
  type StreamingStats,
  type StreamMeshDescriptor,
} from './StreamingManager.js';
