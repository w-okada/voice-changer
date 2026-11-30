import type { ExpressionState, PngAvatarConfig } from '../types';
import type { PoseData } from '../utils/poseExtractor';
import { stepSpring1D, type Spring1D, type VtuberPhysicsFrame } from '../utils/vtuberPhysics';
import { getSharedLive2DMeshRenderer } from './live2dMeshRenderer';
import { CANVAS_SIZE } from './spec';

export interface PngAvatarSprites {
  idle: HTMLImageElement | null;
  talking: HTMLImageElement | null;
  blinking: HTMLImageElement | null;
}

export const DEFAULT_PNG_AVATAR_CONFIG: PngAvatarConfig = {
  name: '',
  bounceStrength: 0.75,
  talkThreshold: 0.14,
  parallaxStrength: 0.85,
};

export interface PngRenderState {
  bounce: number;
  talkPhase: number;
  lastNowMs?: number;
  springX?: Spring1D;
  springY?: Spring1D;
  springRot?: Spring1D;
  springBounce?: Spring1D;
}

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

/**
 * Render an illustrated portrait with smooth 2.5D horizontal-slice mesh warp
 * so shoulders remain grounded while chest breathes and head/hair sway with
 * genuine pendulum follow-through (Live2D vertical warp deformer feel).
 */
function drawSoftWarpedPortrait(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement,
  drawW: number,
  drawH: number,
  headShiftX: number,
  hairWhipX: number,
  chestExpand: number,
): void {
  const SLICES = 16;
  const natW = img.naturalWidth;
  const natH = img.naturalHeight;
  // Tiny subpixel overlap prevents transparent hairline seams between strips
  const dstOverlap = 0.85;

  for (let i = 0; i < SLICES; i++) {
    const u0 = i / SLICES; // 0 = top crown, 1 = bottom bust edge
    const u1 = (i + 1) / SLICES;
    const uMid = (u0 + u1) * 0.5;
    // Height factor from bottom anchor: 0 at bottom shoulders, 1 at top hair crown
    const heightFromBase = 1 - uMid;

    // Smooth quadratic bend from grounded shoulders up to head + flowing hair tips
    const headBend = heightFromBase * heightFromBase;
    // Hair tips (both crown ahoge & mid-flowing locks) catch secondary whip & breeze
    const hairZone = Math.sin(clamp(heightFromBase * 1.15, 0, 1) * Math.PI * 0.85);
    const sliceDx = headShiftX * headBend + hairWhipX * hairZone;

    // Subtle chest ribcage expansion around mid-bust during inhale
    const chestBell = Math.exp(-Math.pow((heightFromBase - 0.36) / 0.2, 2));
    const sliceScaleW = 1 + chestExpand * chestBell;
    const sliceW = drawW * sliceScaleW;

    const sy = u0 * natH;
    const sh = Math.max(1, (u1 - u0) * natH);
    const dy = -drawH + u0 * drawH - (i > 0 ? dstOverlap * 0.5 : 0);
    const dh = (u1 - u0) * drawH + (i < SLICES - 1 ? dstOverlap : 0);

    ctx.drawImage(img, 0, sy, natW, sh, -sliceW / 2 + sliceDx, dy, sliceW, dh);
  }
}

/**
 * Render a reactive 2.5D illustrated anime VTuber / PNGTuber onto a 512×512 logical canvas.
 *
 * Uses 2nd-order spring-damper physics for head/body momentum, voice-reactive elastic
 * squash & stretch, cursor/webcam head parallax, wind-driven hair sway, and soft 2.5D
 * horizontal mesh deformation so portraits feel alive even when webcam tracking is off.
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
  physicsFrame?: VtuberPhysicsFrame,
): boolean {
  const idle = sprites.idle;
  if (!idle || !idle.complete || idle.naturalWidth === 0) {
    return false;
  }

  const prevMs = renderState.lastNowMs ?? nowMs - 16.67;
  const dt = clamp((nowMs - prevMs) / 1000, 0.001, 0.08);
  renderState.lastNowMs = nowMs;

  if (!renderState.springX) renderState.springX = { position: 0, velocity: 0 };
  if (!renderState.springY) renderState.springY = { position: 0, velocity: 0 };
  if (!renderState.springRot) renderState.springRot = { position: 0, velocity: 0 };
  if (!renderState.springBounce) renderState.springBounce = { position: 0, velocity: 0 };

  const effectiveMouth = Math.max(pose?.mouthRatio ?? 0, audioMouth, expression.mouthOpen);
  const isTalking = effectiveMouth >= clamp(config.talkThreshold, 0.02, 0.8);
  const smileBoost = physicsFrame?.motion.smileBoost ?? 0;
  const blinkLevel = Math.max(pose?.eyeLHTemp ?? 0, pose?.eyeRHTemp ?? 0);
  const isBlinking =
    blinkLevel > 0.65 || expression.eyeSmile > 0.5 || smileBoost > 0.65;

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

  // Elastic voice-reactive + emote bounce envelope with spring overshoot
  let targetBounce = 0;
  if (isTalking) {
    renderState.talkPhase += dt * 21;
    targetBounce =
      (0.48 + 0.52 * Math.sin(renderState.talkPhase)) * clamp(effectiveMouth * 1.45, 0.3, 1);
  }
  if (physicsFrame) {
    targetBounce = Math.max(targetBounce, clamp(physicsFrame.verticalBounce * 0.85, -0.4, 1.1));
  }
  stepSpring1D(renderState.springBounce, targetBounce, 95, 7.5, dt);
  renderState.bounce = isTalking
    ? Math.max(0.02, lerp(renderState.bounce, Math.max(targetBounce, renderState.springBounce.position), 0.5))
    : lerp(renderState.bounce, Math.max(0, renderState.springBounce.position), 0.25);

  const parallax = clamp(config.parallaxStrength, 0, 1.5);
  const bounceGain = clamp(config.bounceStrength, 0, 1.5);

  const yaw = clamp(pose?.yAngle ?? 0, -0.75, 0.75);
  const pitch = clamp(pose?.xAngle ?? 0, -0.65, 0.65);
  const roll = clamp(pose?.zAngle ?? 0, -0.55, 0.55);

  // Rich organic idle motion + physics sway so 2.5D portraits visibly breathe & sway
  const tSec = nowMs * 0.001;
  const idleSwayX =
    (Math.sin(tSec * 0.85) * 6.5 + Math.sin(tSec * 1.7 + 0.9) * 2.8) * Math.max(0.45, parallax);
  const idleRot =
    Math.sin(tSec * 0.92) * 0.026 + Math.cos(tSec * 0.48) * 0.012;
  const breath = physicsFrame
    ? physicsFrame.chestBreath * 0.018
    : (Math.sin(tSec * 1.95) + 0.18 * Math.sin(tSec * 3.9 - 0.6)) * 0.016;

  const targetX =
    yaw * 30 * parallax +
    (physicsFrame ? physicsFrame.bodySwayX * 14 * parallax : idleSwayX);
  const targetY =
    pitch * 20 * parallax -
    renderState.springBounce.position * 16 * bounceGain -
    breath * 140;
  const targetRot =
    roll * 0.28 * parallax +
    idleRot +
    (physicsFrame ? physicsFrame.bodyRoll * 0.08 : 0);

  stepSpring1D(renderState.springX, targetX, 54, 7.2, dt);
  stepSpring1D(renderState.springY, targetY, 58, 7.6, dt);
  stepSpring1D(renderState.springRot, targetRot, 48, 6.8, dt);

  const offsetX = renderState.springX.position;
  const offsetY = renderState.springY.position;
  const rotation = renderState.springRot.position;

  const activeBounce = renderState.springBounce.position;
  const squashX = 1 - activeBounce * 0.028 * bounceGain + breath * 0.32;
  const stretchY = 1 + activeBounce * 0.042 * bounceGain + breath * 0.95;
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

  const blushAmt = clamp(
    (expression.cheekPuff ?? 0) * 0.65 +
      Math.max(expression.eyeSmile ?? 0, smileBoost) * 0.28,
    0,
    0.72,
  );

  // In live browser sessions with physicsFrame, prefer the 2,592-triangle WebGL 2.5D Live Mesh Rig
  if (physicsFrame) {
    const hasCustomBlinkSprite = Boolean(
      isBlinking &&
        sprites.blinking &&
        sprites.blinking.complete &&
        sprites.blinking.naturalWidth > 0 &&
        !isTalking,
    );
    const hasCustomTalkSprite = Boolean(
      isTalking &&
        sprites.talking &&
        sprites.talking.complete &&
        sprites.talking.naturalWidth > 0,
    );
    const meshCanvas = getSharedLive2DMeshRenderer().renderPortrait(activeImg, {
      yaw: yaw * parallax,
      pitch: pitch * parallax,
      roll: roll * parallax + physicsFrame.bodyRoll * 0.35,
      hairRoot: physicsFrame.hairRoot,
      hairMid: physicsFrame.hairMid,
      hairTip: physicsFrame.hairTip,
      earLeft: physicsFrame.earLeft,
      earRight: physicsFrame.earRight,
      windX: physicsFrame.wind.x,
      breath: physicsFrame.chestBreath,
      bounce: activeBounce * bounceGain,
      bodySwayX: physicsFrame.bodySwayX * parallax,
      blink: hasCustomBlinkSprite ? 0 : clamp(blinkLevel, 0, 1),
      smile: clamp(Math.max(expression.eyeSmile ?? 0, smileBoost), 0, 1),
      mouth: hasCustomTalkSprite ? 0 : clamp(effectiveMouth, 0, 1),
      blush: blushAmt,
      waveAmount: physicsFrame.motion.waveAmount,
      waveSwing: physicsFrame.motion.waveSwing,
      timeSec: physicsFrame.elapsedSec,
    });

    if (meshCanvas) {
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      if (accentHex && (renderState.bounce > 0.04 || physicsFrame.motion.waveAmount > 0.1)) {
        ctx.shadowColor = accentHex;
        ctx.shadowBlur =
          14 + Math.max(renderState.bounce, physicsFrame.motion.waveAmount) * 22;
      }
      ctx.drawImage(meshCanvas, 0, 0, CANVAS_SIZE, CANVAS_SIZE);
      ctx.restore();
      return true;
    }
  }

  // Anchor bust base slightly past the bottom edge so breathing/bounce never exposes a floating gap
  const pivotX = CANVAS_SIZE / 2 + offsetX * 0.55;
  const pivotY = CANVAS_SIZE + 18 + offsetY;

  ctx.save();
  ctx.translate(pivotX, pivotY);
  ctx.rotate(rotation);
  ctx.scale(squashX * turnScaleX, stretchY);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';

  // Soft voice-reactive character rim aura when speaking or emoting
  if (accentHex && (renderState.bounce > 0.04 || (physicsFrame?.motion.waveAmount ?? 0) > 0.1)) {
    ctx.shadowColor = accentHex;
    ctx.shadowBlur = 14 + Math.max(renderState.bounce, physicsFrame?.motion.waveAmount ?? 0) * 22;
  }

  if (physicsFrame) {
    const headShiftX = offsetX * 0.48 + yaw * 8 * parallax;
    const hairWhipX = (physicsFrame.hairTip * 7.5 + physicsFrame.wind.x * 5.5) * Math.max(0.5, parallax);
    const chestExpand = breath * 0.85;
    drawSoftWarpedPortrait(ctx, activeImg, drawW, drawH, headShiftX, hairWhipX, chestExpand);
  } else {
    ctx.drawImage(activeImg, -drawW / 2, -drawH, drawW, drawH);
  }

  // Clear shadow before optional expressive overlays
  ctx.shadowColor = 'transparent';
  ctx.shadowBlur = 0;

  // Subtle expressive cheek blush when Shy/Happy expression or emote is active
  if (blushAmt > 0.12 && typeof ctx.createRadialGradient === 'function') {
    const faceY = -drawH * 0.5;
    const cheekDx = drawW * 0.115;
    const r = drawW * 0.065;
    for (const dir of [-1, 1]) {
      const cx = dir * cheekDx + (physicsFrame ? offsetX * 0.25 : 0);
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
