import type { ExpressionState, PngAvatarConfig } from '../types';
import type { PoseData } from '../utils/poseExtractor';
import { CANVAS_SIZE } from './spec';

export interface PngAvatarSprites {
  idle: HTMLImageElement | null;
  talking: HTMLImageElement | null;
  blinking: HTMLImageElement | null;
}

export const DEFAULT_PNG_AVATAR_CONFIG: PngAvatarConfig = {
  name: '',
  bounceStrength: 0.7,
  talkThreshold: 0.14,
  parallaxStrength: 0.75,
};

export interface PngRenderState {
  bounce: number;
  talkPhase: number;
}

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

/**
 * Render a reactive 2.5D illustrated anime VTuber / PNGTuber onto a 512×512 logical canvas.
 *
 * Anchors the bust cleanly to the lower broadcast edge so shoulders frame like a Live2D
 * stream rig, applies smooth head yaw/pitch/roll parallax, organic idle breathing & sway,
 * elastic voice-reactive bounce, subtle character-colored speech rim glow, and optional
 * multi-state sprites (Idle / Talking / Blinking).
 */
export function drawPngAvatar(
  ctx: CanvasRenderingContext2D,
  sprites: PngAvatarSprites,
  pose: PoseData | null,
  expression: ExpressionState,
  audioMouth: number,
  config: PngAvatarConfig,
  renderState: PngRenderState,
  nowMs: number,
  accentHex?: string,
): boolean {
  const idle = sprites.idle;
  if (!idle || !idle.complete || idle.naturalWidth === 0) {
    return false;
  }

  const effectiveMouth = Math.max(pose?.mouthRatio ?? 0, audioMouth, expression.mouthOpen);
  const isTalking = effectiveMouth >= clamp(config.talkThreshold, 0.02, 0.8);
  const blinkLevel = Math.max(pose?.eyeLHTemp ?? 0, pose?.eyeRHTemp ?? 0);
  const isBlinking = blinkLevel > 0.65 || expression.eyeSmile > 0.5;

  let activeImg: HTMLImageElement = idle;
  if (
    isBlinking &&
    sprites.blinking &&
    sprites.blinking.complete &&
    sprites.blinking.naturalWidth > 0 &&
    !isTalking
  ) {
    activeImg = sprites.blinking;
  } else if (
    isTalking &&
    sprites.talking &&
    sprites.talking.complete &&
    sprites.talking.naturalWidth > 0
  ) {
    activeImg = sprites.talking;
  }

  // Elastic voice-reactive bounce envelope
  if (isTalking) {
    renderState.talkPhase += 0.36;
    const pulse =
      (0.45 + 0.55 * Math.sin(renderState.talkPhase)) * clamp(effectiveMouth * 1.45, 0.28, 1);
    renderState.bounce = lerp(renderState.bounce, pulse, 0.44);
  } else {
    renderState.bounce = lerp(renderState.bounce, 0, 0.2);
  }

  const parallax = clamp(config.parallaxStrength, 0, 1.5);
  const bounceGain = clamp(config.bounceStrength, 0, 1.5);

  const yaw = clamp(pose?.yAngle ?? 0, -0.7, 0.7);
  const pitch = clamp(pose?.xAngle ?? 0, -0.6, 0.6);
  const roll = clamp(pose?.zAngle ?? 0, -0.5, 0.5);

  // Subtle organic idle motion even when webcam tracking is standby
  const idleSway = Math.sin(nowMs * 0.0011) * 0.014;
  const breath = Math.sin(nowMs * 0.0022) * 0.011;

  const offsetX = yaw * 26 * parallax + Math.sin(nowMs * 0.0009) * 2.2;
  const offsetY = pitch * 18 * parallax - renderState.bounce * 14 * bounceGain;
  const rotation = roll * 0.24 * parallax + idleSway;

  const squashX = 1 - renderState.bounce * 0.025 * bounceGain;
  const stretchY = 1 + renderState.bounce * 0.038 * bounceGain + breath;
  const turnScaleX = 1 - Math.abs(yaw) * 0.075 * parallax;

  // Frame bust crisply edge-to-bottom like a real Live2D VTuber stream model
  const maxW = CANVAS_SIZE * 0.96;
  const maxH = CANVAS_SIZE * 0.97;
  const aspect = activeImg.naturalWidth / Math.max(activeImg.naturalHeight, 1);
  let drawW = maxW;
  let drawH = drawW / aspect;
  if (drawH > maxH) {
    drawH = maxH;
    drawW = drawH * aspect;
  }

  // Anchor bust base slightly past the bottom edge so breathing/bounce never exposes a floating gap
  const pivotX = CANVAS_SIZE / 2 + offsetX;
  const pivotY = CANVAS_SIZE + 14 + offsetY;

  ctx.save();
  ctx.translate(pivotX, pivotY);
  ctx.rotate(rotation);
  ctx.scale(squashX * turnScaleX, stretchY);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';

  // Soft voice-reactive character rim aura when speaking
  if (accentHex && renderState.bounce > 0.04) {
    ctx.shadowColor = accentHex;
    ctx.shadowBlur = 14 + renderState.bounce * 22;
  }

  ctx.drawImage(activeImg, -drawW / 2, -drawH, drawW, drawH);

  // Clear shadow before optional expressive overlays
  ctx.shadowColor = 'transparent';
  ctx.shadowBlur = 0;

  // Subtle expressive cheek blush when Shy/Happy expression is dialed up
  const blushAmt = clamp((expression.cheekPuff ?? 0) * 0.65 + (expression.eyeSmile ?? 0) * 0.25, 0, 0.7);
  if (blushAmt > 0.12 && typeof ctx.createRadialGradient === 'function') {
    const faceY = -drawH * 0.5;
    const cheekDx = drawW * 0.115;
    const r = drawW * 0.065;
    for (const dir of [-1, 1]) {
      const cx = dir * cheekDx;
      const g = ctx.createRadialGradient(cx, faceY, 0, cx, faceY, r);
      g.addColorStop(0, `rgba(255, 110, 145, ${(blushAmt * 0.42).toFixed(3)})`);
      g.addColorStop(1, 'rgba(255, 110, 145, 0)');
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(cx, faceY, r, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  ctx.restore();
  return true;
}
