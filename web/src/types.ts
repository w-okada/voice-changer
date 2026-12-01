/**
 * Shared view-model types.
 *
 * Lives outside `hooks/useVtuber.ts` so that renderers and components can
 * import them without pulling in the React hook module (which would otherwise
 * create an import cycle: hook -> renderer -> hook).
 */

export interface ExpressionState {
  mouthOpen: number;
  eyebrowRaise: number;
  eyeSmile: number;
  cheekPuff: number;
  angry?: number;
  sad?: number;
  relaxed?: number;
}

export type BackgroundType = 'none' | 'gradient' | 'blur' | 'image';

export interface OverlayItem {
  id: string;
  type: 'image' | 'emoji' | 'text';
  content: string;
  x: number;
  y: number;
  scale: number;
  rotation: number;
  opacity: number;
}

export interface HotkeyAction {
  key: string;
  ctrl?: boolean;
  alt?: boolean;
  shift?: boolean;
  action: string;
  label: string;
}

/** MediaPipe's face landmarker delegate. */
export type InferenceDelegate = 'GPU' | 'CPU';

export interface StageCameraConfig {
  zoom: number;
  offsetX: number;
  offsetY: number;
  orbitYaw: number;
}

export interface StageLightingConfig {
  preset: 'studio' | 'neon' | 'sunset' | 'moonlight';
  keyIntensity: number;
  rimIntensity: number;
  ambientIntensity: number;
  keyColor: string;
  rimColor: string;
}

export type MotionPresetId = 'wave' | 'nod' | 'bounce' | 'tilt';

export interface TrackingTuning {
  headSensitivity: number;
  smoothing: number;
  autoBlink: boolean;
  idleBreathing: boolean;
  /** Overall spring-bone / hair / body secondary physics multiplier (0 = off, 1.25 = studio default, 2 = ultra bouncy). */
  physicsStrength?: number;
  /** Ambient hair & cloth breeze / wind turbulence (0 = calm, 0.35 = gentle breeze, 1 = windy). */
  windStrength?: number;
  /** Interactive mouse/pointer gaze & head follow when webcam tracking is standby. */
  cursorFollow?: boolean;
  /** Organic idle sway, weight-shift & micro-motion liveliness (0 = minimal, 1 = natural, 2 = energetic). */
  idleMotion?: number;
  /** Continuous rhythmic idol sway / groove mode. */
  grooveMode?: boolean;
  /** Track upper-body arms, shoulders & fingers via MediaPipe Pose + Hand landmarkers. */
  bodyTracking?: boolean;
}

export type AvatarMode = 'live2d' | 'vrm' | 'png' | 'studio';

export type AvatarAccessory = 'none' | 'fox-ears' | 'cat-ears' | 'halo' | 'glasses' | 'horns';

export type AvatarHairStyle = 'long' | 'braid' | 'hime' | 'bob' | 'twintails';

export type AvatarEyeStyle = 'standard' | 'ringed' | 'cross' | 'pearl';

export type AvatarOutfitStyle = 'sailor' | 'suit' | 'scarf' | 'choker' | 'shinobi';

export type AvatarPresetId =
  | 'makima'
  | 'power'
  | 'hinata'
  | 'mikasa'
  | 'misa'
  | 'yae-miko'
  | 'raiden'
  | 'maki'
  | 'gojo'
  | 'sakura'
  | 'kitsune'
  | 'neko'
  | 'cyber'
  | 'midnight'
  | 'custom';

export type WorkspaceView = 'studio' | 'voice' | 'stage';

export interface VoiceProfileSnapshot {
  mode?: 'onnx' | 'browser' | 'server';
  onnxModelId?: string;
  onnxPitch?: number;
  dspPresetId?: string;
  personaId?: string;
}

export interface AvatarAppearance {
  presetId: AvatarPresetId;
  hairColor: string;
  hairDark: string;
  hairLight: string;
  eyeColor: string;
  eyeDark: string;
  skinColor: string;
  skinShade: string;
  outfitColor: string;
  outfitAccent: string;
  accessory: AvatarAccessory;
  hairStyle: AvatarHairStyle;
  eyeStyle: AvatarEyeStyle;
  outfitStyle: AvatarOutfitStyle;
}

export interface PngAvatarConfig {
  name: string;
  bounceStrength: number;
  talkThreshold: number;
  parallaxStrength: number;
}

export interface StudioProfileData {
  expression: ExpressionState;
  background: BackgroundType;
  backgroundValue: string;
  overlays: OverlayItem[];
  camera: StageCameraConfig;
  lighting: StageLightingConfig;
  tuning: TrackingTuning;
  mirrored: boolean;
  appearance?: AvatarAppearance;
  voice?: VoiceProfileSnapshot;
}

export interface StudioProfile {
  id: string;
  name: string;
  updatedAt: number;
  data: StudioProfileData;
}
