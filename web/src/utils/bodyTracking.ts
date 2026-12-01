import { Hand, Pose } from 'kalidokit';

export interface BodyLandmark {
  x: number;
  y: number;
  z: number;
  visibility?: number;
}

export interface BodyTrackingFrame {
  /** 33 normalized image-space pose landmarks (0..1) from MediaPipe PoseLandmarker. */
  poseLandmarks: BodyLandmark[] | null;
  /** 33 metric world-space pose landmarks (meters) from MediaPipe PoseLandmarker. */
  poseWorldLandmarks: BodyLandmark[] | null;
  /** 21 landmarks for the avatar's left hand (user's right hand in mirror view). */
  leftHandLandmarks: BodyLandmark[] | null;
  /** 21 landmarks for the avatar's right hand (user's left hand in mirror view). */
  rightHandLandmarks: BodyLandmark[] | null;
  /** Monotonic timestamp (ms) when this frame was captured. */
  timestampMs: number;
}

export interface Euler3 {
  x: number;
  y: number;
  z: number;
}

export interface SolvedArmRig {
  shoulder: Euler3;
  upperArm: Euler3;
  lowerArm: Euler3;
  hand: Euler3;
  /** 0 = arm not tracked (fall back to idle posture), 1 = fully tracked. */
  confidence: number;
}

export type FingerBoneSuffix =
  | 'ThumbProximal'
  | 'ThumbIntermediate'
  | 'ThumbDistal'
  | 'IndexProximal'
  | 'IndexIntermediate'
  | 'IndexDistal'
  | 'MiddleProximal'
  | 'MiddleIntermediate'
  | 'MiddleDistal'
  | 'RingProximal'
  | 'RingIntermediate'
  | 'RingDistal'
  | 'LittleProximal'
  | 'LittleIntermediate'
  | 'LittleDistal';

export const FINGER_BONE_SUFFIXES: readonly FingerBoneSuffix[] = [
  'ThumbProximal',
  'ThumbIntermediate',
  'ThumbDistal',
  'IndexProximal',
  'IndexIntermediate',
  'IndexDistal',
  'MiddleProximal',
  'MiddleIntermediate',
  'MiddleDistal',
  'RingProximal',
  'RingIntermediate',
  'RingDistal',
  'LittleProximal',
  'LittleIntermediate',
  'LittleDistal',
];

export type SolvedFingerRig = Partial<Record<FingerBoneSuffix, Euler3>>;

export interface SolvedUpperBody {
  leftArm: SolvedArmRig;
  rightArm: SolvedArmRig;
  leftFingers: SolvedFingerRig | null;
  rightFingers: SolvedFingerRig | null;
  spine: Euler3 | null;
  /** Normalized 0..1 raise level of avatar's left arm (for Live2D / HUD). */
  leftArmRaise01: number;
  /** Normalized 0..1 raise level of avatar's right arm (for Live2D / HUD). */
  rightArmRaise01: number;
  /** 0..1 open palm score for avatar's left hand (when hand is visible). */
  leftHandOpen01: number;
  /** 0..1 open palm score for avatar's right hand (when hand is visible). */
  rightHandOpen01: number;
}

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const safeNum = (v: unknown, fallback = 0): number =>
  typeof v === 'number' && Number.isFinite(v) ? v : fallback;

const zeroEuler = (): Euler3 => ({ x: 0, y: 0, z: 0 });

const safeEuler = (v: { x?: number; y?: number; z?: number } | undefined | null): Euler3 => ({
  x: safeNum(v?.x, 0),
  y: safeNum(v?.y, 0),
  z: safeNum(v?.z, 0),
});

/**
 * Assign up to 2 detected MediaPipe hands to the avatar's Left and Right hands
 * (mirror-mapped so raising your right hand moves the avatar's left arm on the
 * right side of the screen, matching Kalidokit's mirrored pose convention).
 *
 * When Pose wrists (15 = user's left -> avatar Right, 16 = user's right -> avatar Left)
 * are visible, proximity matching prevents handedness flips; otherwise falls back to
 * MediaPipe handedness labels and horizontal image position.
 */
export function assignDetectedHands(
  handLandmarksList: readonly (readonly BodyLandmark[])[] | undefined,
  handednessList: readonly (readonly { categoryName?: string }[])[] | undefined,
  poseLandmarks: readonly BodyLandmark[] | null,
): {
  leftHandLandmarks: BodyLandmark[] | null;
  rightHandLandmarks: BodyLandmark[] | null;
} {
  if (!handLandmarksList || handLandmarksList.length === 0) {
    return { leftHandLandmarks: null, rightHandLandmarks: null };
  }

  let leftHandLandmarks: BodyLandmark[] | null = null;
  let rightHandLandmarks: BodyLandmark[] | null = null;

  const poseRightWrist =
    poseLandmarks && (poseLandmarks[15]?.visibility ?? 1) >= 0.35 ? poseLandmarks[15] : null;
  const poseLeftWrist =
    poseLandmarks && (poseLandmarks[16]?.visibility ?? 1) >= 0.35 ? poseLandmarks[16] : null;

  for (let i = 0; i < handLandmarksList.length; i++) {
    const rawHand = handLandmarksList[i];
    if (!rawHand || rawHand.length < 21) continue;
    const hand = rawHand.map((lm) => ({
      x: safeNum(lm.x),
      y: safeNum(lm.y),
      z: safeNum(lm.z),
      visibility: lm.visibility,
    }));
    const wrist = hand[0]!;

    let side: 'Left' | 'Right' | null = null;

    // 1. Prefer proximity to visible pose wrists (immune to selfie handedness flips)
    if (poseLeftWrist || poseRightWrist) {
      const distLeft = poseLeftWrist
        ? Math.hypot(wrist.x - poseLeftWrist.x, wrist.y - poseLeftWrist.y)
        : Infinity;
      const distRight = poseRightWrist
        ? Math.hypot(wrist.x - poseRightWrist.x, wrist.y - poseRightWrist.y)
        : Infinity;
      const bestDist = Math.min(distLeft, distRight);
      if (bestDist < 0.28) {
        side = distLeft <= distRight ? 'Left' : 'Right';
      }
    }

    // 2. Fall back to MediaPipe handedness label (in un-mirrored selfie frame,
    //    MediaPipe 'Left' corresponds to user's right hand = avatar's Left in mirror view)
    if (!side) {
      const label = handednessList?.[i]?.[0]?.categoryName;
      if (label === 'Left' || label === 'Right') {
        side = label;
      } else {
        side = wrist.x < 0.5 ? 'Left' : 'Right';
      }
    }

    if (side === 'Left') {
      if (!leftHandLandmarks) leftHandLandmarks = hand;
      else if (!rightHandLandmarks) rightHandLandmarks = hand;
    } else {
      if (!rightHandLandmarks) rightHandLandmarks = hand;
      else if (!leftHandLandmarks) leftHandLandmarks = hand;
    }
  }

  return { leftHandLandmarks, rightHandLandmarks };
}

/**
 * Compute an open-palm score (0 = fist, 1 = open hand) from 21 hand landmarks.
 */
export function computeHandOpenness(hand: readonly BodyLandmark[] | null): number {
  if (!hand || hand.length < 21) return 0;
  const wrist = hand[0]!;
  const middleMcp = hand[9]!;
  const palmLen = Math.max(0.02, Math.hypot(middleMcp.x - wrist.x, middleMcp.y - wrist.y));
  const tipIndices = [8, 12, 16, 20];
  let sumRatio = 0;
  for (const idx of tipIndices) {
    const tip = hand[idx]!;
    const dist = Math.hypot(tip.x - wrist.x, tip.y - wrist.y);
    sumRatio += clamp((dist / palmLen - 0.95) / 1.05, 0, 1);
  }
  return clamp(sumRatio / tipIndices.length, 0, 1);
}

/**
 * Synthesize an anatomical arm rig from 2D hand position alone when the user sits
 * close to a laptop webcam and raises their hand into view while their elbow is
 * cropped below the frame edge.
 *
 * Output matches Kalidokit's VRM 0.x normalized Euler convention:
 * - Avatar Left arm (`isLeft = true`): Z = +1.16 is down, Z = -0.8 is raised high.
 * - Avatar Right arm (`isLeft = false`): Z = -1.16 is down, Z = +0.8 is raised high.
 */
function synthesizeArmFromHand(
  hand: readonly BodyLandmark[],
  isLeft: boolean,
  shoulderAnchor?: BodyLandmark | null,
): SolvedArmRig {
  const wrist = hand[0]!;
  const middleMcp = hand[9]!;
  // Side sign matches Kalidokit VRM 0.x convention (+1 for Left arm, -1 for Right arm)
  const s = isLeft ? 1 : -1;

  // Height in camera frame: y=0.90 (bottom) -> raise=0, y=0.22 (near head) -> raise=1
  const shoulderY = shoulderAnchor ? clamp(shoulderAnchor.y, 0.42, 0.95) : 0.72;
  const raise = clamp((shoulderY + 0.14 - wrist.y) / 0.68, 0, 1.15);

  // Horizontal offset of wrist relative to shoulder in raw webcam space
  const defaultShoulderX = isLeft ? 0.34 : 0.66;
  const shoulderX = shoulderAnchor ? shoulderAnchor.x : defaultShoulderX;
  // Positive outward means away from torso centerline
  const outward = isLeft ? shoulderX - wrist.x : wrist.x - shoulderX;
  const lateralOffset = clamp(outward, -0.35, 0.45);

  // Estimate forearm tilt from wrist -> middle knuckle direction
  const dx = middleMcp.x - wrist.x;
  const dy = middleMcp.y - wrist.y;
  const palmTilt = clamp((dx / Math.max(0.03, Math.abs(dy) + 0.04)) * 0.45, -0.55, 0.55);

  // Smoothly lift upper arm from relaxed down (1.15) to raised/overhead (-0.65)
  const upperZ = s * clamp(1.05 - raise * 1.48, -0.85, 1.15);
  const upperY = -s * clamp(0.18 + raise * 0.36 - lateralOffset * 0.85, -0.7, 0.95);
  const upperX = clamp(-0.08 - raise * 0.14, -0.45, 0.35);

  // Bend elbow naturally upward so the raised hand sits clearly in frame
  const lowerZ = -s * clamp(0.35 + raise * 1.25, 0, 2.05);
  const lowerY = -s * clamp(0.18 + raise * 0.35 - lateralOffset * 0.65, -1.2, 1.2);
  const lowerX = clamp(0.12 + raise * 0.12, -0.3, 0.35);

  // Subtle scapulohumeral shoulder lift when raising hand high
  const shoulderZ = -s * clamp(Math.max(0, raise - 0.35) * 0.28, 0, 0.24);

  return {
    shoulder: { x: 0, y: 0, z: shoulderZ },
    upperArm: { x: upperX, y: upperY, z: upperZ },
    lowerArm: { x: lowerX, y: lowerY, z: lowerZ },
    hand: { x: 0, y: clamp(palmTilt * 0.6, -0.45, 0.45), z: -s * palmTilt * 0.65 },
    confidence: 0.92,
  };
}

function extractArmVisibility(
  poseLandmarks: readonly BodyLandmark[] | null,
  shoulderIdx: number,
  elbowIdx: number,
  wristIdx: number,
): number {
  if (!poseLandmarks || poseLandmarks.length < 25) return 0;
  const sh = poseLandmarks[shoulderIdx];
  const el = poseLandmarks[elbowIdx];
  const wr = poseLandmarks[wristIdx];
  if (!sh || !el || !wr) return 0;
  const shVis = sh.visibility ?? 1;
  const elVis = el.visibility ?? 1;
  const wrVis = wr.visibility ?? 1;
  // Require shoulder + elbow visible, and wrist at least partially inside the frame
  if (shVis < 0.45 || elVis < 0.42 || wrVis < 0.35) return 0;
  // If wrist is way off-frame below bottom edge, treat arm as resting out of view
  if (wr.y > 1.06 && el.y > 0.96) return 0;
  return clamp(Math.min(elVis, wrVis * 1.1), 0, 1);
}

function solveFingerRig(
  handLandmarks: readonly BodyLandmark[] | null,
  side: 'Left' | 'Right',
): SolvedFingerRig | null {
  if (!handLandmarks || handLandmarks.length < 21) return null;
  try {
    const solved = Hand.solve(
      handLandmarks.map((lm) => ({ x: lm.x, y: lm.y, z: lm.z })),
      side,
    );
    if (!solved) return null;
    const out: SolvedFingerRig = {};
    const record = solved as unknown as Record<string, { x?: number; y?: number; z?: number }>;
    for (const suffix of FINGER_BONE_SUFFIXES) {
      const val = record[`${side}${suffix}`];
      if (val) {
        out[suffix] = {
          x: clamp(safeNum(val.x), -1.8, 1.8),
          y: clamp(safeNum(val.y), -1.8, 1.8),
          z: clamp(safeNum(val.z), -2.4, 2.4),
        };
      }
    }
    return out;
  } catch {
    return null;
  }
}

function solveHandWrist(
  handLandmarks: readonly BodyLandmark[] | null,
  side: 'Left' | 'Right',
): Euler3 | null {
  if (!handLandmarks || handLandmarks.length < 21) return null;
  try {
    const solved = Hand.solve(
      handLandmarks.map((lm) => ({ x: lm.x, y: lm.y, z: lm.z })),
      side,
    );
    if (!solved) return null;
    const record = solved as unknown as Record<string, { x?: number; y?: number; z?: number }>;
    const w = record[`${side}Wrist`];
    if (!w) return null;
    return {
      x: clamp(safeNum(w.x), -0.7, 0.7),
      y: clamp(safeNum(w.y), -1.1, 1.1),
      z: clamp(safeNum(w.z), -0.9, 0.9),
    };
  } catch {
    return null;
  }
}

/**
 * Solve full upper-body VRM 0.x normalized Euler rotations from MediaPipe Pose + Hand
 * landmarks using Kalidokit, with seamless close-up webcam fallback when only hands
 * enter the frame.
 */
export function solveUpperBody(frame: BodyTrackingFrame | null): SolvedUpperBody | null {
  if (!frame) return null;
  const { poseLandmarks, poseWorldLandmarks, leftHandLandmarks, rightHandLandmarks } = frame;
  const hasPose = Boolean(
    poseLandmarks && poseLandmarks.length >= 25 && poseWorldLandmarks && poseWorldLandmarks.length >= 25,
  );
  if (!hasPose && !leftHandLandmarks && !rightHandLandmarks) {
    return null;
  }

  let riggedPose: ReturnType<typeof Pose.solve> | undefined;
  if (hasPose && poseLandmarks && poseWorldLandmarks) {
    try {
      const lm3d = poseWorldLandmarks.map((lm) => ({
        x: safeNum(lm.x),
        y: safeNum(lm.y),
        z: safeNum(lm.z),
        visibility: lm.visibility ?? 1,
      }));
      const lm2d = poseLandmarks.map((lm) => ({
        x: safeNum(lm.x),
        y: safeNum(lm.y),
        z: safeNum(lm.z),
        visibility: lm.visibility ?? 1,
      }));
      riggedPose = Pose.solve(lm3d, lm2d, {
        runtime: 'mediapipe',
        imageSize: { width: 640, height: 480 },
        enableLegs: false,
      });
    } catch {
      riggedPose = undefined;
    }
  }

  // Avatar Left arm = user's right arm (pose landmarks 12, 14, 16)
  // Avatar Right arm = user's left arm (pose landmarks 11, 13, 15)
  const leftPoseConf = extractArmVisibility(poseLandmarks, 12, 14, 16);
  const rightPoseConf = extractArmVisibility(poseLandmarks, 11, 13, 15);

  const emptyArm = (): SolvedArmRig => ({
    shoulder: zeroEuler(),
    upperArm: zeroEuler(),
    lowerArm: zeroEuler(),
    hand: zeroEuler(),
    confidence: 0,
  });

  let leftArm: SolvedArmRig = emptyArm();
  let rightArm: SolvedArmRig = emptyArm();

  if (riggedPose && leftPoseConf > 0.35) {
    const up = safeEuler(riggedPose.LeftUpperArm);
    const lo = safeEuler(riggedPose.LeftLowerArm);
    const ha = safeEuler(riggedPose.LeftHand);
    // Scapulohumeral lift: as LeftUpperArm.z drops below 0.3 (arm rising), raise left shoulder slightly
    const liftFactor = clamp((0.35 - up.z) / 1.4, 0, 1);
    leftArm = {
      shoulder: { x: 0, y: 0, z: -liftFactor * 0.24 },
      upperArm: {
        x: clamp(up.x, -1.2, 1.6),
        y: clamp(up.y, -1.5, 1.5),
        z: clamp(up.z, -1.35, 1.38),
      },
      lowerArm: {
        x: clamp(lo.x, -0.5, 0.5),
        y: clamp(lo.y, -2.2, 2.2),
        z: clamp(lo.z, -2.35, 0.25),
      },
      hand: {
        x: clamp(ha.x, -0.6, 0.6),
        y: clamp(ha.y, -0.8, 0.8),
        z: clamp(ha.z, -0.9, 0.9),
      },
      confidence: leftPoseConf,
    };
  } else if (leftHandLandmarks) {
    leftArm = synthesizeArmFromHand(leftHandLandmarks, true, poseLandmarks?.[12] ?? null);
  }

  if (riggedPose && rightPoseConf > 0.35) {
    const up = safeEuler(riggedPose.RightUpperArm);
    const lo = safeEuler(riggedPose.RightLowerArm);
    const ha = safeEuler(riggedPose.RightHand);
    const liftFactor = clamp((up.z + 0.35) / 1.4, 0, 1);
    rightArm = {
      shoulder: { x: 0, y: 0, z: liftFactor * 0.24 },
      upperArm: {
        x: clamp(up.x, -1.2, 1.6),
        y: clamp(up.y, -1.5, 1.5),
        z: clamp(up.z, -1.38, 1.35),
      },
      lowerArm: {
        x: clamp(lo.x, -0.5, 0.5),
        y: clamp(lo.y, -2.2, 2.2),
        z: clamp(lo.z, -0.25, 2.35),
      },
      hand: {
        x: clamp(ha.x, -0.6, 0.6),
        y: clamp(ha.y, -0.8, 0.8),
        z: clamp(ha.z, -0.9, 0.9),
      },
      confidence: rightPoseConf,
    };
  } else if (rightHandLandmarks) {
    rightArm = synthesizeArmFromHand(rightHandLandmarks, false, poseLandmarks?.[11] ?? null);
  }

  // Refine wrist rotations & finger bones from HandLandmarker when hands are visible
  const leftFingers = solveFingerRig(leftHandLandmarks, 'Left');
  const rightFingers = solveFingerRig(rightHandLandmarks, 'Right');

  const leftWrist = solveHandWrist(leftHandLandmarks, 'Left');
  if (leftWrist && leftArm.confidence > 0) {
    leftArm.hand = {
      x: leftWrist.x,
      y: leftWrist.y,
      z: leftArm.hand.z * 0.35 + leftWrist.z * 0.65,
    };
  }

  const rightWrist = solveHandWrist(rightHandLandmarks, 'Right');
  if (rightWrist && rightArm.confidence > 0) {
    rightArm.hand = {
      x: rightWrist.x,
      y: rightWrist.y,
      z: rightArm.hand.z * 0.35 + rightWrist.z * 0.65,
    };
  }

  const spine = riggedPose?.Spine
    ? {
        x: clamp(safeNum(riggedPose.Spine.x) * 0.45, -0.35, 0.35),
        y: clamp(safeNum(riggedPose.Spine.y) * 0.55, -0.45, 0.45),
        z: clamp(safeNum(riggedPose.Spine.z) * 0.55, -0.35, 0.35),
      }
    : null;

  // Normalized arm raise (0 = resting down, 1 = raised high) for Live2D rigs
  const leftArmRaise01 =
    leftArm.confidence > 0.25 ? clamp((1.15 - leftArm.upperArm.z) / 1.9, 0, 1) : 0;
  const rightArmRaise01 =
    rightArm.confidence > 0.25 ? clamp((1.15 + rightArm.upperArm.z) / 1.9, 0, 1) : 0;

  return {
    leftArm,
    rightArm,
    leftFingers,
    rightFingers,
    spine,
    leftArmRaise01,
    rightArmRaise01,
    leftHandOpen01: computeHandOpenness(leftHandLandmarks),
    rightHandOpen01: computeHandOpenness(rightHandLandmarks),
  };
}
