/**
 * @module controls/AnimationController
 * Native Three.js `AnimationMixer` wrapper driving clips built directly from Blender F-Curves.
 */
import * as THREE from 'three';

export interface PlayAnimationOptions {
  loop?: THREE.AnimationActionLoopStyles;
  speed?: number;
  startTime?: number;
  fadeInSeconds?: number;
}

export class AnimationController {
  public readonly mixer: THREE.AnimationMixer;
  public readonly clips: THREE.AnimationClip[];
  public enabled = true;
  public playing = false;

  private activeAction: THREE.AnimationAction | null = null;
  private activeActions: THREE.AnimationAction[] = [];
  private activeIndex = -1;
  private speed = 1.0;

  constructor(root: THREE.Object3D, clips: THREE.AnimationClip[]) {
    this.mixer = new THREE.AnimationMixer(root);
    this.clips = clips;
    if (clips.length > 0) {
      this.activeIndex = 0;
      this.activeAction = this.mixer.clipAction(clips[0]);
      this.activeActions = [this.activeAction];
      this.activeAction.play();
      this.mixer.update(0);
    }
  }

  /**
   * Plays all scene object action clips simultaneously (matching Blender's timeline playback
   * where multiple objects each own an active Action, e.g. CameraAction + EmptyAction).
   */
  playAll(opts: PlayAnimationOptions = {}): THREE.AnimationAction[] {
    if (this.clips.length === 0) return [];
    this.mixer.stopAllAction();
    this.activeActions = [];
    this.speed = opts.speed ?? this.speed;
    let longestIdx = 0;
    let longestDur = -1;

    for (let i = 0; i < this.clips.length; i++) {
      const clip = this.clips[i];
      const action = this.mixer.clipAction(clip);
      action.setLoop(opts.loop ?? THREE.LoopRepeat, Infinity);
      action.timeScale = this.speed;
      action.reset().play();
      if (opts.startTime !== undefined) {
        action.time = Math.max(0, Math.min(clip.duration, opts.startTime));
      }
      this.activeActions.push(action);
      if (clip.duration > longestDur) {
        longestDur = clip.duration;
        longestIdx = i;
      }
    }

    this.activeIndex = longestIdx;
    this.activeAction = this.activeActions[longestIdx] ?? null;
    this.playing = true;
    this.mixer.update(0);
    return this.activeActions;
  }

  get clipCount(): number {
    return this.clips.length;
  }

  get activeClip(): THREE.AnimationClip | null {
    return this.activeIndex >= 0 ? (this.clips[this.activeIndex] ?? null) : null;
  }

  get currentTime(): number {
    if (!this.activeAction || !this.activeClip) return 0;
    const dur = Math.max(1e-6, this.activeClip.duration);
    return this.activeAction.time % dur;
  }

  get duration(): number {
    return this.activeClip?.duration ?? 0;
  }

  play(nameOrIndex: string | number = 0, opts: PlayAnimationOptions = {}): THREE.AnimationAction | null {
    if (this.clips.length === 0) return null;
    const idx =
      typeof nameOrIndex === 'number'
        ? Math.max(0, Math.min(this.clips.length - 1, nameOrIndex))
        : this.clips.findIndex((c) => c.name === nameOrIndex);
    if (idx === -1) return null;

    const clip = this.clips[idx];
    const nextAction = this.mixer.clipAction(clip);
    nextAction.setLoop(opts.loop ?? THREE.LoopRepeat, Infinity);
    this.speed = opts.speed ?? this.speed;
    nextAction.timeScale = this.speed;

    if (this.activeAction && this.activeAction !== nextAction) {
      if (opts.fadeInSeconds && opts.fadeInSeconds > 0) {
        nextAction.reset().fadeIn(opts.fadeInSeconds).play();
        this.activeAction.fadeOut(opts.fadeInSeconds);
      } else {
        this.activeAction.stop();
        nextAction.reset().play();
      }
    } else {
      nextAction.play();
    }

    if (opts.startTime !== undefined) {
      nextAction.time = Math.max(0, Math.min(clip.duration, opts.startTime));
    }

    this.activeAction = nextAction;
    this.activeActions = [nextAction];
    this.activeIndex = idx;
    this.playing = true;
    this.mixer.update(0);
    return nextAction;
  }

  pause(): void {
    this.playing = false;
  }

  resume(): void {
    if (this.activeAction) this.playing = true;
  }

  setSpeed(rate: number): void {
    this.speed = rate;
    for (const act of this.activeActions) act.timeScale = rate;
  }

  seek(seconds: number): void {
    if (!this.activeAction || !this.activeClip) return;
    for (const act of this.activeActions) {
      const dur = act.getClip().duration;
      act.time = dur > 0 ? Math.max(0, Math.min(dur, seconds % Math.max(dur, 1e-4))) : 0;
    }
    this.activeAction.time = Math.max(0, Math.min(this.activeClip.duration, seconds));
    this.mixer.update(0);
  }

  setNormalizedTime(t01: number): void {
    if (!this.activeClip) return;
    this.seek(Math.max(0, Math.min(1, t01)) * this.activeClip.duration);
  }

  update(deltaSeconds: number): boolean {
    if (!this.enabled || !this.playing || !this.activeAction) return false;
    this.mixer.update(deltaSeconds);
    return true;
  }

  dispose(): void {
    this.mixer.stopAllAction();
    this.mixer.uncacheRoot(this.mixer.getRoot());
    this.activeAction = null;
    this.playing = false;
  }
}
