import { describe, expect, it } from 'vitest';
import {
  FINGER_BONE_SUFFIXES,
  assignDetectedHands,
  computeHandOpenness,
  solveUpperBody,
  type BodyLandmark,
} from './bodyTracking';

function makePoseLandmarks(overrides: Record<number, BodyLandmark> = {}): BodyLandmark[] {
  const lm: BodyLandmark[] = Array.from({ length: 33 }, () => ({
    x: 0,
    y: 0,
    z: 0,
    visibility: 1,
  }));
  // MediaPipe world space: +x = user left, +y = down, +z = away
  lm[11] = { x: 0.2, y: -0.2, z: 0, visibility: 1 };
  lm[12] = { x: -0.2, y: -0.2, z: 0, visibility: 1 };
  lm[23] = { x: 0.15, y: 0.3, z: 0, visibility: 1 };
  lm[24] = { x: -0.15, y: 0.3, z: 0, visibility: 1 };
  // Relaxed arms down by default
  lm[13] = { x: 0.25, y: 0.1, z: 0, visibility: 1 };
  lm[15] = { x: 0.25, y: 0.38, z: -0.05, visibility: 1 };
  lm[17] = { x: 0.26, y: 0.43, z: -0.05, visibility: 1 };
  lm[19] = { x: 0.24, y: 0.43, z: -0.05, visibility: 1 };

  lm[14] = { x: -0.25, y: 0.1, z: 0, visibility: 1 };
  lm[16] = { x: -0.25, y: 0.38, z: -0.05, visibility: 1 };
  lm[18] = { x: -0.26, y: 0.43, z: -0.05, visibility: 1 };
  lm[20] = { x: -0.24, y: 0.43, z: -0.05, visibility: 1 };

  for (const [k, v] of Object.entries(overrides)) {
    lm[Number(k)] = v;
  }
  return lm;
}

function makeHandLandmarks(wristX: number, wristY: number, open = true): BodyLandmark[] {
  const lm: BodyLandmark[] = Array.from({ length: 21 }, () => ({
    x: wristX,
    y: wristY,
    z: 0,
  }));
  const ext = open ? 0.14 : 0.03;
  // Palm knuckles
  lm[1] = { x: wristX + 0.03, y: wristY - 0.02, z: 0 };
  lm[2] = { x: wristX + 0.05, y: wristY - 0.04, z: 0 };
  lm[3] = { x: wristX + 0.06, y: wristY - 0.06, z: 0 };
  lm[4] = { x: wristX + 0.07, y: wristY - 0.08, z: 0 };

  const xOffsets = [-0.03, -0.01, 0.01, 0.03];
  const bases = [5, 9, 13, 17];
  bases.forEach((b, idx) => {
    const ox = xOffsets[idx]!;
    lm[b] = { x: wristX + ox, y: wristY - 0.06, z: 0 };
    if (open) {
      lm[b + 1] = { x: wristX + ox, y: wristY - 0.06 - ext * 0.4, z: 0 };
      lm[b + 2] = { x: wristX + ox, y: wristY - 0.06 - ext * 0.72, z: 0 };
      lm[b + 3] = { x: wristX + ox, y: wristY - 0.06 - ext, z: 0 };
    } else {
      // Closed fist curls fingertips back down toward the palm/wrist
      lm[b + 1] = { x: wristX + ox, y: wristY - 0.075, z: -0.02 };
      lm[b + 2] = { x: wristX + ox, y: wristY - 0.055, z: -0.03 };
      lm[b + 3] = { x: wristX + ox, y: wristY - 0.042, z: -0.02 };
    }
  });
  return lm;
}

describe('bodyTracking upper-body & hand solver', () => {
  it('assigns detected hands to avatar Left/Right using pose wrist proximity', () => {
    const pose2d = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility: 0.9 }));
    pose2d[16] = { x: 0.28, y: 0.42, z: 0, visibility: 0.95 }; // user right wrist -> avatar Left
    pose2d[15] = { x: 0.72, y: 0.44, z: 0, visibility: 0.95 }; // user left wrist -> avatar Right

    const handNearLeft = makeHandLandmarks(0.29, 0.43, true);
    const handNearRight = makeHandLandmarks(0.71, 0.45, false);

    // Even with swapped handedness labels, pose wrist proximity maps accurately
    const assigned = assignDetectedHands(
      [handNearLeft, handNearRight],
      [[{ categoryName: 'Right' }], [{ categoryName: 'Left' }]],
      pose2d,
    );
    expect(assigned.leftHandLandmarks?.[0]?.x).toBeCloseTo(0.29, 3);
    expect(assigned.rightHandLandmarks?.[0]?.x).toBeCloseTo(0.71, 3);
  });

  it('distinguishes open palm from closed fist cleanly', () => {
    const openHand = makeHandLandmarks(0.3, 0.4, true);
    const closedHand = makeHandLandmarks(0.3, 0.4, false);
    expect(computeHandOpenness(openHand)).toBeGreaterThan(0.75);
    expect(computeHandOpenness(closedHand)).toBeLessThan(0.35);
    expect(computeHandOpenness(null)).toBe(0);
  });

  it('raises the avatar Left arm when user raises their right arm in pose landmarks', () => {
    const relaxed3d = makePoseLandmarks();
    const relaxed2d = relaxed3d.map((p) => ({
      x: 0.5 + p.x * 0.5,
      y: 0.5 + p.y * 0.5,
      z: p.z,
      visibility: 1,
    }));

    const raised3d = makePoseLandmarks({
      14: { x: -0.35, y: -0.45, z: -0.05, visibility: 1 },
      16: { x: -0.38, y: -0.72, z: -0.08, visibility: 1 },
    });
    const raised2d = raised3d.map((p) => ({
      x: 0.5 + p.x * 0.5,
      y: 0.5 + p.y * 0.5,
      z: p.z,
      visibility: 1,
    }));

    const relaxed = solveUpperBody({
      poseLandmarks: relaxed2d,
      poseWorldLandmarks: relaxed3d,
      leftHandLandmarks: null,
      rightHandLandmarks: null,
      timestampMs: 1000,
    });
    const raised = solveUpperBody({
      poseLandmarks: raised2d,
      poseWorldLandmarks: raised3d,
      leftHandLandmarks: null,
      rightHandLandmarks: null,
      timestampMs: 1016,
    });

    expect(relaxed).not.toBeNull();
    expect(raised).not.toBeNull();
    // Avatar left arm raises: Z goes from positive (down) to negative (up)
    expect(raised!.leftArm.upperArm.z).toBeLessThan(relaxed!.leftArm.upperArm.z - 1.0);
    expect(raised!.leftArmRaise01).toBeGreaterThan(0.7);
    expect(raised!.rightArmRaise01).toBeLessThan(0.2);
  });

  it('synthesizes a raised arm + full 15-bone finger rig when only a hand enters close-up webcam view', () => {
    const raisedHand = makeHandLandmarks(0.26, 0.34, true);
    const solved = solveUpperBody({
      poseLandmarks: null,
      poseWorldLandmarks: null,
      leftHandLandmarks: raisedHand,
      rightHandLandmarks: null,
      timestampMs: 2000,
    });

    expect(solved).not.toBeNull();
    expect(solved!.leftArm.confidence).toBeGreaterThan(0.8);
    expect(solved!.leftArmRaise01).toBeGreaterThan(0.5);
    expect(solved!.rightArm.confidence).toBe(0);
    expect(solved!.leftFingers).not.toBeNull();
    for (const suffix of FINGER_BONE_SUFFIXES) {
      const joint = solved!.leftFingers?.[suffix];
      expect(joint).toBeDefined();
      expect(Number.isFinite(joint!.x)).toBe(true);
      expect(Number.isFinite(joint!.y)).toBe(true);
      expect(Number.isFinite(joint!.z)).toBe(true);
    }
  });

  it('gracefully drops arm confidence to 0 when elbows/wrists are out of camera view', () => {
    const hiddenPose = makePoseLandmarks({
      13: { x: 0.25, y: 1.2, z: 0, visibility: 0.1 },
      15: { x: 0.25, y: 1.4, z: 0, visibility: 0.05 },
      14: { x: -0.25, y: 1.2, z: 0, visibility: 0.1 },
      16: { x: -0.25, y: 1.4, z: 0, visibility: 0.05 },
    });
    const solved = solveUpperBody({
      poseLandmarks: hiddenPose,
      poseWorldLandmarks: hiddenPose,
      leftHandLandmarks: null,
      rightHandLandmarks: null,
      timestampMs: 3000,
    });
    expect(solved).not.toBeNull();
    expect(solved!.leftArm.confidence).toBe(0);
    expect(solved!.rightArm.confidence).toBe(0);
  });
});
