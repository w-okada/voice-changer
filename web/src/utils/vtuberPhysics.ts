/**
 * Real-time VTuber Secondary Physics, Wind, Cursor Gaze & Motion Engine.
 *
 * Powers realistic 2nd-order spring-damper inertia, 3-link hair/outfit pendulum
 * chains, gusting wind fields, involuntary kitsune/neko ear twitches, interactive
 * cursor tracking, rhythmic idol groove, and stream emote gestures across all
 * three KageVox render engines (VRM 3D, 2.5D Art, and Procedural Vector Rig).
 */

import type { MotionPresetId, TrackingTuning } from '../types';
import type { PoseData } from './poseExtractor';

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

export interface Spring1D {
  position: number;
  velocity: number;
}

export interface PendulumChain3 {
  root: Spring1D;
  mid: Spring1D;
  tip: Spring1D;
}

export interface WindSample {
  /** Horizontal lateral wind force (-1.5 .. 1.5). */
  x: number;
  /** Subtle vertical uplift force (-0.5 .. 0.5). */
  y: number;
  /** Fore/aft depth breeze for 3D VRM spring bones (-1 .. 1). */
  z: number;
  /** Instantaneous gust envelope (0 .. 1). */
  gust: number;
}

export interface MotionOffsets {
  activePreset: MotionPresetId | null;
  headPitch: number;
  headYaw: number;
  headRoll: number;
  bodyX: number;
  bodyY: number;
  waveAmount: number;
  waveSwing: number;
  smileBoost: number;
  browBoost: number;
}

export interface VtuberPhysicsFrame {
  dt: number;
  elapsedSec: number;
  /** 3-segment hair/ribbon/cloth sway (-1.5 .. 1.5) with progressive phase lag. */
  hairRoot: number;
  hairMid: number;
  hairTip: number;
  /** Vertical spring bounce (-1 .. 1) driven by speech, nods, and jump emotes. */
  verticalBounce: number;
  /** Asymmetric organic chest breathing wave (-1 .. 1). */
  chestBreath: number;
  /** World/stage lateral torso sway (-1 .. 1). */
  bodySwayX: number;
  /** World/stage vertical torso bob (-1 .. 1). */
  bodyBobY: number;
  /** Subtle torso counter-roll (-1 .. 1). */
  bodyRoll: number;
  /** Left & right accessory/ear spring deflection + organic ear flicks. */
  earLeft: number;
  earRight: number;
  /** Multi-frequency gusting breeze sample. */
  wind: WindSample;
  /** Smoothed interactive pointer target (-1 .. 1). */
  cursorX: number;
  cursorY: number;
  cursorWeight: number;
  /** Active emote/groove motion offsets. */
  motion: MotionOffsets;
}

export interface VtuberPhysicsStepInput {
  /** Tracked or synthesized pose for the current frame (null when webcam is standby). */
  pose: PoseData | null;
  /** True when live webcam landmarks are actively driving the character. */
  webcamActive: boolean;
  /** Current voice/microphone mouth openness (0 .. 1). */
  audioMouth: number;
  /** User tracking & physics tuning settings. */
  tuning: TrackingTuning;
}

interface ActiveMotionState {
  preset: MotionPresetId;
  startedAtSec: number;
  durationSec: number;
}

const MOTION_DURATIONS: Record<MotionPresetId, number> = {
  bounce: 1.05,
  nod: 1.15,
  tilt: 1.45,
  wave: 1.95,
};

/**
 * Advance a 1D Hooke's-law spring-damper with semi-implicit Euler substepping.
 * Guaranteed stable across arbitrary frame drops (`dt` clamped & subdivided).
 */
export function stepSpring1D(
  spring: Spring1D,
  target: number,
  stiffness: number,
  damping: number,
  dt: number,
): void {
  const safeDt = clamp(Number.isFinite(dt) && dt > 0 ? dt : 1 / 60, 0.0005, 0.1);
  const steps = Math.max(1, Math.ceil(safeDt / (1 / 90)));
  const h = safeDt / steps;
  for (let i = 0; i < steps; i++) {
    const force = stiffness * (target - spring.position) - damping * spring.velocity;
    spring.velocity += force * h;
    spring.position += spring.velocity * h;
  }
  if (!Number.isFinite(spring.position) || !Number.isFinite(spring.velocity)) {
    spring.position = target;
    spring.velocity = 0;
  }
}

/**
 * Sample a non-repeating multi-harmonic anime breeze field.
 */
export function sampleWindField(elapsedSec: number, windStrength = 0.35): WindSample {
  const strength = clamp(windStrength, 0, 1.5);
  if (strength <= 0.001) {
    return { x: 0, y: 0, z: 0, gust: 0 };
  }
  const gust =
    0.38 +
    0.62 *
      (0.5 +
        0.32 * Math.sin(elapsedSec * 0.62) +
        0.18 * Math.sin(elapsedSec * 1.47 + 1.1));
  const waveX =
    Math.sin(elapsedSec * 1.85) * 0.52 +
    Math.sin(elapsedSec * 3.4 + 0.8) * 0.28 +
    Math.cos(elapsedSec * 0.95 + 2.1) * 0.32;
  const waveY = Math.sin(elapsedSec * 2.3 + 0.4) * 0.24;
  const waveZ =
    Math.cos(elapsedSec * 1.55 + 0.6) * 0.45 + Math.sin(elapsedSec * 2.9 + 1.7) * 0.22;

  return {
    x: waveX * gust * strength,
    y: waveY * gust * strength,
    z: waveZ * gust * strength,
    gust: clamp(gust * strength, 0, 1.5),
  };
}

/**
 * Sample an organic asymmetric breathing wave (gentle inhale, relaxed exhale).
 */
export function sampleOrganicBreath(elapsedSec: number): number {
  const phase = elapsedSec * 1.85;
  const primary = Math.sin(phase);
  const harmonic = Math.sin(phase * 2 - 0.6) * 0.18;
  return clamp(primary + harmonic, -1.15, 1.15);
}

/**
 * Sample one-shot emote presets + continuous rhythmic idol groove.
 */
export function sampleMotionOffsets(
  elapsedSec: number,
  active: ActiveMotionState | null,
  grooveMode = false,
): MotionOffsets {
  let headPitch = 0;
  let headYaw = 0;
  let headRoll = 0;
  let bodyX = 0;
  let bodyY = 0;
  let waveAmount = 0;
  let waveSwing = 0;
  let smileBoost = 0;
  let browBoost = 0;
  let activePreset: MotionPresetId | null = null;

  if (grooveMode) {
    const beat = elapsedSec * 4.2;
    bodyX += Math.sin(beat * 0.5) * 0.42;
    bodyY += Math.abs(Math.sin(beat)) * 0.34 - 0.12;
    headRoll += Math.sin(beat * 0.5) * 0.16;
    headYaw += Math.sin(beat * 0.5 + 0.4) * 0.12;
    headPitch += -Math.abs(Math.cos(beat)) * 0.08 + 0.04;
    smileBoost = Math.max(smileBoost, 0.35);
  }

  if (active) {
    const u = (elapsedSec - active.startedAtSec) / active.durationSec;
    if (u >= 0 && u < 1) {
      activePreset = active.preset;
      const env = Math.sin(Math.PI * u);
      const easeOut = 1 - (1 - u) * (1 - u);

      switch (active.preset) {
        case 'bounce': {
          // Two cheerful elastic hops
          const hop = Math.sin(u * Math.PI * 2.5) * (1 - u * 0.65);
          bodyY += hop * 0.85;
          headPitch += -hop * 0.16;
          smileBoost = Math.max(smileBoost, env * 0.65);
          browBoost = Math.max(browBoost, env * 0.45);
          break;
        }
        case 'nod': {
          // Friendly double-nod affirmation
          const nodWave = Math.sin(u * Math.PI * 4) * env;
          headPitch += nodWave * 0.28;
          bodyY += -Math.abs(nodWave) * 0.22;
          smileBoost = Math.max(smileBoost, env * 0.75);
          break;
        }
        case 'tilt': {
          // Expressive anime head-tilt + curious brow lift
          const hold = Math.sin(Math.PI * Math.pow(u, 0.75));
          headRoll += hold * 0.32;
          headYaw += hold * 0.14;
          bodyX += hold * 0.32;
          smileBoost = Math.max(smileBoost, hold * 0.55);
          browBoost = Math.max(browBoost, hold * 0.6);
          break;
        }
        case 'wave': {
          // Raise right hand & wave cheerfully with gentle side lean
          const liftEnv =
            u < 0.18
              ? u / 0.18
              : u > 0.8
                ? Math.max(0, (1 - u) / 0.2)
                : 1;
          waveAmount = clamp(liftEnv, 0, 1);
          waveSwing = Math.sin(easeOut * Math.PI * 6.5) * waveAmount;
          headRoll += -0.15 * waveAmount + waveSwing * 0.04;
          headYaw += 0.08 * waveAmount;
          bodyX += -0.22 * waveAmount;
          bodyY += Math.abs(waveSwing) * 0.16;
          smileBoost = Math.max(smileBoost, waveAmount * 0.85);
          browBoost = Math.max(browBoost, waveAmount * 0.35);
          break;
        }
      }
    }
  }

  return {
    activePreset,
    headPitch,
    headYaw,
    headRoll,
    bodyX,
    bodyY,
    waveAmount,
    waveSwing,
    smileBoost,
    browBoost,
  };
}

export class VtuberPhysicsController {
  private elapsedSec = 0;

  // Pointer / cursor tracking state (-1..1 normalized from stage center)
  private rawCursorX = 0;
  private rawCursorY = 0;
  private lastCursorMoveSec = -10;
  private cursorActive = false;
  private cursorSpringX: Spring1D = { position: 0, velocity: 0 };
  private cursorSpringY: Spring1D = { position: 0, velocity: 0 };
  private cursorWeight = 0;

  // Coupled 3-link hair/cloth pendulum chain
  private hairChain: PendulumChain3 = {
    root: { position: 0, velocity: 0 },
    mid: { position: 0, velocity: 0 },
    tip: { position: 0, velocity: 0 },
  };

  // Body & vertical bounce springs
  private verticalSpring: Spring1D = { position: 0, velocity: 0 };
  private bodyXSpring: Spring1D = { position: 0, velocity: 0 };
  private bodyYSpring: Spring1D = { position: 0, velocity: 0 };
  private bodyRollSpring: Spring1D = { position: 0, velocity: 0 };

  // Accessory / Kitsune / Neko ear springs
  private earLeftSpring: Spring1D = { position: 0, velocity: 0 };
  private earRightSpring: Spring1D = { position: 0, velocity: 0 };
  private nextEarFlickSec = 1.6;
  private earFlickTargetSide: -1 | 1 | 0 = 1;

  // Natural idle eye micro-saccades so eyes feel consciously alive
  private saccadeX = 0;
  private saccadeY = 0;
  private saccadeSpringX: Spring1D = { position: 0, velocity: 0 };
  private saccadeSpringY: Spring1D = { position: 0, velocity: 0 };
  private nextSaccadeSec = 1.4;

  // Previous pose state for angular/linear velocity estimation
  private prevHeadYaw = 0;
  private prevHeadPitch = 0;
  private prevHeadRoll = 0;
  private prevBodyX = 0;
  private prevAudioMouth = 0;
  private initializedPose = false;

  private activeMotion: ActiveMotionState | null = null;

  /** Update normalized pointer coordinates (-1..1 around stage center). */
  setPointerNormalized(nx: number, ny: number): void {
    this.rawCursorX = clamp(nx, -1, 1);
    this.rawCursorY = clamp(ny, -1, 1);
    this.lastCursorMoveSec = this.elapsedSec;
    this.cursorActive = true;
  }

  /** Smoothly release pointer focus when cursor leaves window/stage. */
  releasePointer(): void {
    this.cursorActive = false;
  }

  /** Inject an instant physical impulse (e.g. character switch or emote). */
  addImpulse(lateralVelocity = 0, verticalVelocity = 0): void {
    this.hairChain.root.velocity += lateralVelocity;
    this.hairChain.mid.velocity += lateralVelocity * 1.25;
    this.hairChain.tip.velocity += lateralVelocity * 1.5;
    this.verticalSpring.velocity += verticalVelocity;
    this.earLeftSpring.velocity += verticalVelocity * 0.6 + lateralVelocity * 0.4;
    this.earRightSpring.velocity += verticalVelocity * 0.6 - lateralVelocity * 0.4;
  }

  /** Trigger a named stream motion / physics preset. */
  triggerMotion(preset: MotionPresetId): void {
    this.activeMotion = {
      preset,
      startedAtSec: this.elapsedSec,
      durationSec: MOTION_DURATIONS[preset],
    };
    if (preset === 'bounce') {
      this.addImpulse(0.4, 5.2);
    } else if (preset === 'nod') {
      this.addImpulse(0.25, -3.2);
    } else if (preset === 'tilt') {
      this.addImpulse(-3.6, 1.4);
    } else if (preset === 'wave') {
      this.addImpulse(2.4, 2.2);
    }
  }

  /**
   * Synthesize a lively, organic PoseData when webcam tracking is standby,
   * combining interactive cursor tracking, multi-harmonic idle motion,
   * rhythmic groove, active motion presets, and audio lip-sync.
   */
  synthesizeStandbyPose(
    tuning: TrackingTuning,
    audioMouth: number,
    autoBlinkVal: number,
  ): PoseData {
    const idleGain = tuning.idleBreathing ? clamp(tuning.idleMotion ?? 1, 0, 2) : 0;
    const t = this.elapsedSec;
    const breath = sampleOrganicBreath(t) * idleGain;

    const useCursor = (tuning.cursorFollow ?? true) && this.cursorWeight > 0.005;
    const cx = useCursor ? this.cursorSpringX.position * this.cursorWeight : 0;
    const cy = useCursor ? this.cursorSpringY.position * this.cursorWeight : 0;

    // Multi-harmonic organic drift so character feels genuinely alive even hands-free
    const idleYaw =
      (Math.sin(t * 0.78) * 0.145 + Math.cos(t * 1.61 + 0.7) * 0.055) * idleGain;
    const idlePitch =
      (Math.sin(t * 0.62 + 0.5) * 0.078 + breath * 0.042) * idleGain;
    const idleRoll =
      (Math.sin(t * 0.94 + 0.3) * 0.092 + Math.cos(t * 0.45) * 0.036) * idleGain;
    const idleGazeX =
      (Math.sin(t * 0.47) * 0.24 +
        Math.sin(t * 1.9 + 0.7) * 0.09 +
        this.saccadeSpringX.position * (1 - this.cursorWeight)) *
      idleGain;
    const idleGazeY =
      (Math.sin(t * 0.39 + 1.1) * 0.15 +
        this.saccadeSpringY.position * (1 - this.cursorWeight)) *
      idleGain;

    // Subtle expressive speech nod when talking via mic / Voice Changer
    const safeMouth = clamp(Number.isFinite(audioMouth) ? audioMouth : 0, 0, 1);
    const speechNod = safeMouth > 0.05 ? -Math.sin(t * 8.5) * safeMouth * 0.075 : 0;
    const speechRoll = safeMouth > 0.05 ? Math.cos(t * 5.2) * safeMouth * 0.038 : 0;

    const motion = sampleMotionOffsets(t, this.activeMotion, tuning.grooveMode ?? false);

    const yAngle = clamp(idleYaw + cx * 0.38 + motion.headYaw, -0.75, 0.75);
    const xAngle = clamp(idlePitch + cy * 0.26 + speechNod + motion.headPitch, -0.65, 0.65);
    const zAngle = clamp(
      idleRoll + cx * 0.11 + speechRoll + motion.headRoll,
      -0.55,
      0.55,
    );

    return {
      eyeLHTemp: clamp(autoBlinkVal, 0, 1),
      eyeRHTemp: clamp(autoBlinkVal, 0, 1),
      mouthRatio: safeMouth,
      eyeXRatio: clamp(idleGazeX + cx * 0.85, -1.2, 1.2),
      eyeYRatio: clamp(idleGazeY + cy * 0.75, -1.0, 1.0),
      xAngle,
      yAngle,
      zAngle,
      headX: clamp(
        Math.sin(t * 0.68) * 0.12 * idleGain + cx * 0.24 + motion.bodyX * 0.35,
        -1,
        1,
      ),
      headY: clamp(breath * 0.08 + cy * 0.12 - motion.bodyY * 0.25, -1, 1),
      headZ: 0,
    };
  }

  /**
   * Step all coupled secondary physics springs for one animation frame.
   */
  step(rawDt: number, input: VtuberPhysicsStepInput): VtuberPhysicsFrame {
    const dt = clamp(Number.isFinite(rawDt) && rawDt > 0 ? rawDt : 1 / 60, 0.001, 0.08);
    this.elapsedSec += dt;
    const t = this.elapsedSec;

    if (
      this.activeMotion &&
      t - this.activeMotion.startedAtSec >= this.activeMotion.durationSec
    ) {
      this.activeMotion = null;
    }

    const physGain = clamp(input.tuning.physicsStrength ?? 1.25, 0, 2.5);
    const windStrength = clamp(input.tuning.windStrength ?? 0.35, 0, 1.5);
    const idleGain = input.tuning.idleBreathing ? clamp(input.tuning.idleMotion ?? 1, 0, 2) : 0;

    // Smoothly track cursor when active, and relax gently back to center after 6s idle
    const idleSinceMove = t - this.lastCursorMoveSec;
    const targetCursorWeight =
      !input.webcamActive &&
      (input.tuning.cursorFollow ?? true) &&
      this.cursorActive &&
      idleSinceMove < 8
        ? idleSinceMove > 5
          ? 1 - (idleSinceMove - 5) / 3
          : 1
        : 0;
    this.cursorWeight = lerp(this.cursorWeight, targetCursorWeight, clamp(dt * 4.5, 0, 1));
    stepSpring1D(this.cursorSpringX, this.cursorActive ? this.rawCursorX : 0, 42, 11.5, dt);
    stepSpring1D(this.cursorSpringY, this.cursorActive ? this.rawCursorY : 0, 42, 11.5, dt);

    // Natural eye micro-saccades during hands-free idle
    if (t >= this.nextSaccadeSec) {
      if (Math.random() < 0.35) {
        this.saccadeX = 0;
        this.saccadeY = 0;
      } else {
        this.saccadeX = (Math.random() * 2 - 1) * 0.32;
        this.saccadeY = (Math.random() * 2 - 1) * 0.18;
      }
      this.nextSaccadeSec = t + 1.4 + Math.random() * 2.6;
    }
    stepSpring1D(this.saccadeSpringX, this.saccadeX, 140, 18, dt);
    stepSpring1D(this.saccadeSpringY, this.saccadeY, 140, 18, dt);

    const wind = sampleWindField(t, windStrength);
    const chestBreath = sampleOrganicBreath(t) * (input.tuning.idleBreathing ? 1 : 0);
    const motion = sampleMotionOffsets(t, this.activeMotion, input.tuning.grooveMode ?? false);

    const yaw = (input.pose?.yAngle ?? 0) + (input.webcamActive ? motion.headYaw : 0);
    const pitch = (input.pose?.xAngle ?? 0) + (input.webcamActive ? motion.headPitch : 0);
    const roll = (input.pose?.zAngle ?? 0) + (input.webcamActive ? motion.headRoll : 0);
    const headX = input.pose?.headX ?? 0;

    if (!this.initializedPose) {
      this.prevHeadYaw = yaw;
      this.prevHeadPitch = pitch;
      this.prevHeadRoll = roll;
      this.prevBodyX = headX;
      this.initializedPose = true;
    }

    const yawVel = clamp((yaw - this.prevHeadYaw) / dt, -14, 14);
    const pitchVel = clamp((pitch - this.prevHeadPitch) / dt, -14, 14);
    const rollVel = clamp((roll - this.prevHeadRoll) / dt, -14, 14);
    const bodyXVel = clamp((headX - this.prevBodyX) / dt, -10, 10);

    this.prevHeadYaw = yaw;
    this.prevHeadPitch = pitch;
    this.prevHeadRoll = roll;
    this.prevBodyX = headX;

    // Voice syllable transient impulse
    const safeMouth = clamp(Number.isFinite(input.audioMouth) ? input.audioMouth : 0, 0, 1);
    const mouthDelta = Math.max(0, safeMouth - this.prevAudioMouth);
    this.prevAudioMouth = safeMouth;

    // 1. Torso / Hip Sway & Vertical Bounce Springs
    const targetBodyX =
      headX * 0.55 +
      yaw * 0.42 +
      Math.sin(t * 0.76) * 0.28 * idleGain +
      motion.bodyX;
    const targetBodyY =
      chestBreath * 0.22 * Math.max(0.4, idleGain) +
      safeMouth * 0.18 +
      motion.bodyY;
    const targetBodyRoll =
      roll * 0.42 + Math.sin(t * 0.88 + 0.5) * 0.08 * idleGain + motion.headRoll * 0.45;

    stepSpring1D(this.bodyXSpring, targetBodyX, 34, 7.2, dt);
    stepSpring1D(this.bodyYSpring, targetBodyY, 38, 7.6, dt);
    stepSpring1D(this.bodyRollSpring, targetBodyRoll, 32, 7.0, dt);

    // Vertical bounce reacts to speech transients, pitch velocity, and jump emotes
    this.verticalSpring.velocity +=
      (mouthDelta * 5.8 - pitchVel * 0.32) * Math.min(physGain, 1.8);
    const verticalTarget = safeMouth * 0.22 + motion.bodyY * 0.65 + chestBreath * 0.08;
    const bounceDamping = Math.max(4.2, 8.2 - physGain * 1.6);
    stepSpring1D(this.verticalSpring, verticalTarget, 68, bounceDamping, dt);

    // 2. Coupled 3-Segment Hair / Outfit Pendulum Chain
    if (physGain <= 0.01) {
      this.hairChain.root.position = 0;
      this.hairChain.root.velocity = 0;
      this.hairChain.mid.position = 0;
      this.hairChain.mid.velocity = 0;
      this.hairChain.tip.position = 0;
      this.hairChain.tip.velocity = 0;
    } else {
      const inertiaDrive = (-yawVel * 0.16 - bodyXVel * 0.18 - rollVel * 0.09) * physGain;
      const gravityTilt = (-roll * 0.85 - yaw * 0.22) * Math.min(physGain, 1.6);

      this.hairChain.root.velocity += inertiaDrive * 14 * dt * 60 * 0.06;
      const rootTarget = gravityTilt * 0.65 + wind.x * 0.35;
      const rootDamp = Math.max(3.6, 7.4 - physGain * 1.35);
      stepSpring1D(this.hairChain.root, rootTarget, 58, rootDamp, dt);

      this.hairChain.mid.velocity += inertiaDrive * 18 * dt * 60 * 0.06;
      const midTarget = this.hairChain.root.position * 1.18 + wind.x * 0.55;
      const midDamp = Math.max(2.9, 6.0 - physGain * 1.25);
      stepSpring1D(this.hairChain.mid, midTarget, 42, midDamp, dt);

      this.hairChain.tip.velocity += inertiaDrive * 22 * dt * 60 * 0.06;
      const tipTarget = this.hairChain.mid.position * 1.22 + wind.x * 0.78;
      const tipDamp = Math.max(2.3, 4.9 - physGain * 1.1);
      stepSpring1D(this.hairChain.tip, tipTarget, 30, tipDamp, dt);
    }

    // 3. Kitsune / Neko Ear Springs + Involuntary Cute Ear Flicks
    if (t >= this.nextEarFlickSec && physGain > 0.1) {
      const flickImpulse = (1.6 + Math.random() * 1.5) * Math.min(physGain, 1.6);
      if (this.earFlickTargetSide >= 0) {
        this.earRightSpring.velocity += flickImpulse;
      }
      if (this.earFlickTargetSide <= 0) {
        this.earLeftSpring.velocity += flickImpulse;
      }
      const r = Math.random();
      this.earFlickTargetSide = r < 0.4 ? 1 : r < 0.8 ? -1 : 0;
      this.nextEarFlickSec = t + 2.6 + Math.random() * 4.2;
    }

    const earInertiaL = (-pitchVel * 0.08 + yawVel * 0.07 - rollVel * 0.08) * physGain;
    const earInertiaR = (-pitchVel * 0.08 - yawVel * 0.07 + rollVel * 0.08) * physGain;
    this.earLeftSpring.velocity += earInertiaL;
    this.earRightSpring.velocity += earInertiaR;
    stepSpring1D(
      this.earLeftSpring,
      wind.x * 0.18 * physGain + this.verticalSpring.position * 0.2,
      72,
      5.8,
      dt,
    );
    stepSpring1D(
      this.earRightSpring,
      -wind.x * 0.18 * physGain + this.verticalSpring.position * 0.2,
      72,
      5.8,
      dt,
    );

    return {
      dt,
      elapsedSec: t,
      hairRoot: clamp(this.hairChain.root.position, -1.6, 1.6),
      hairMid: clamp(this.hairChain.mid.position, -1.8, 1.8),
      hairTip: clamp(this.hairChain.tip.position, -2.0, 2.0),
      verticalBounce: clamp(this.verticalSpring.position, -1.2, 1.2),
      chestBreath: clamp(chestBreath, -1.15, 1.15),
      bodySwayX: clamp(this.bodyXSpring.position, -1.2, 1.2),
      bodyBobY: clamp(this.bodyYSpring.position, -1.2, 1.2),
      bodyRoll: clamp(this.bodyRollSpring.position, -1.0, 1.0),
      earLeft: clamp(this.earLeftSpring.position, -1.2, 1.2),
      earRight: clamp(this.earRightSpring.position, -1.2, 1.2),
      wind,
      cursorX: clamp(this.cursorSpringX.position, -1, 1),
      cursorY: clamp(this.cursorSpringY.position, -1, 1),
      cursorWeight: this.cursorWeight,
      motion,
    };
  }
}
