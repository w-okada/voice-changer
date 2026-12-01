import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import {
  LIVE2D_FRAGMENT_SHADER_SOURCE,
  LIVE2D_VERTEX_SHADER_SOURCE,
} from '../character/live2dMeshRenderer';
import {
  buildGithubApiRawFallback,
  fetchCachedVrmBlobUrl,
  fetchHeadersForUrl,
  isValidGlbBytes,
} from '../studio/vrmCatalog';
import { DEFAULT_TRACKING_TUNING } from './trackingFilters';
import { classifyVrmMaterialRole } from './vrmRenderer';
import {
  VtuberPhysicsController,
  sampleMotionOffsets,
  sampleOrganicBreath,
  sampleWindField,
  stepSpring1D,
  type Spring1D,
} from './vtuberPhysics';

describe('vtuberPhysics', () => {
  it('converges 2nd-order spring-damper smoothly toward target and is frame-rate consistent', () => {
    const s30: Spring1D = { position: 0, velocity: 0 };
    const s120: Spring1D = { position: 0, velocity: 0 };

    for (let i = 0; i < 30; i++) {
      stepSpring1D(s30, 1, 64, 11, 1 / 30);
    }
    for (let i = 0; i < 120; i++) {
      stepSpring1D(s120, 1, 64, 11, 1 / 120);
    }

    expect(s30.position).toBeCloseTo(1, 2);
    expect(s120.position).toBeCloseTo(1, 2);
    expect(Math.abs(s30.position - s120.position)).toBeLessThan(0.02);
  });

  it('produces underdamped spring overshoot for bouncy hair and ears', () => {
    const spring: Spring1D = { position: 0, velocity: 0 };
    let peak = 0;
    for (let i = 0; i < 60; i++) {
      stepSpring1D(spring, 0.5, 90, 5.2, 1 / 60);
      if (spring.position > peak) peak = spring.position;
    }
    expect(peak).toBeGreaterThan(0.6);
    expect(spring.position).toBeCloseTo(0.5, 1);
  });

  it('generates organic non-static standby poses and wind/breathing motion without a webcam', () => {
    const ctrl = new VtuberPhysicsController();
    const poses = [];
    const frames = [];

    for (let i = 0; i < 180; i++) {
      const pose = ctrl.synthesizeStandbyPose(DEFAULT_TRACKING_TUNING, 0, 0);
      const frame = ctrl.step(1 / 30, {
        pose,
        webcamActive: false,
        audioMouth: 0,
        tuning: DEFAULT_TRACKING_TUNING,
      });
      poses.push(pose);
      frames.push(frame);
    }

    const yaws = poses.map((p) => p.yAngle);
    expect(Math.max(...yaws) - Math.min(...yaws)).toBeGreaterThan(0.05);

    const hairTips = frames.map((f) => f.hairTip);
    expect(Math.max(...hairTips) - Math.min(...hairTips)).toBeGreaterThan(0.05);

    const breaths = frames.map((f) => f.chestBreath);
    expect(Math.max(...breaths) - Math.min(...breaths)).toBeGreaterThan(0.5);
  });

  it('smoothly steers gaze and head pose toward normalized cursor coordinates', () => {
    const ctrl = new VtuberPhysicsController();
    const cursorOnlyTuning = { ...DEFAULT_TRACKING_TUNING, idleMotion: 0 };
    ctrl.setPointerNormalized(0.85, -0.6);

    let lastPose = ctrl.synthesizeStandbyPose(cursorOnlyTuning, 0, 0);
    for (let i = 0; i < 45; i++) {
      lastPose = ctrl.synthesizeStandbyPose(cursorOnlyTuning, 0, 0);
      ctrl.step(1 / 60, {
        pose: lastPose,
        webcamActive: false,
        audioMouth: 0,
        tuning: cursorOnlyTuning,
      });
    }

    expect(lastPose.yAngle).toBeGreaterThan(0.15);
    expect(lastPose.xAngle).toBeLessThan(-0.08);
    expect(lastPose.eyeXRatio).toBeGreaterThan(0.35);
    expect(lastPose.eyeYRatio).toBeLessThan(-0.2);

    ctrl.releasePointer();
    for (let i = 0; i < 90; i++) {
      lastPose = ctrl.synthesizeStandbyPose(cursorOnlyTuning, 0, 0);
      ctrl.step(1 / 60, {
        pose: lastPose,
        webcamActive: false,
        audioMouth: 0,
        tuning: cursorOnlyTuning,
      });
    }
    expect(Math.abs(lastPose.eyeXRatio)).toBeLessThan(0.1);
  });

  it('propagates inertial whip through 3-link hair chain on sudden head yaw turn', () => {
    const ctrl = new VtuberPhysicsController();
    const zeroWindTuning = { ...DEFAULT_TRACKING_TUNING, windStrength: 0, idleMotion: 0 };
    const neutral = ctrl.synthesizeStandbyPose(zeroWindTuning, 0, 0);
    ctrl.step(1 / 60, {
      pose: { ...neutral, yAngle: 0, xAngle: 0, zAngle: 0, headX: 0 },
      webcamActive: true,
      audioMouth: 0,
      tuning: zeroWindTuning,
    });

    // Sudden head snap to +0.35 rad yaw should whip hair in opposite direction (-X)
    const snapFrame = ctrl.step(1 / 60, {
      pose: { ...neutral, yAngle: 0.35, xAngle: 0, zAngle: 0, headX: 0 },
      webcamActive: true,
      audioMouth: 0,
      tuning: zeroWindTuning,
    });
    expect(snapFrame.hairRoot).toBeLessThan(0);

    let minTip = 0;
    for (let i = 0; i < 18; i++) {
      const f = ctrl.step(1 / 60, {
        pose: { ...neutral, yAngle: 0.35, xAngle: 0, zAngle: 0, headX: 0 },
        webcamActive: true,
        audioMouth: 0,
        tuning: zeroWindTuning,
      });
      if (f.hairTip < minTip) minTip = f.hairTip;
    }
    expect(minTip).toBeLessThan(-0.08);
  });

  it('activates wave, nod, bounce, and tilt motion presets with smooth envelopes', () => {
    const waveMid = sampleMotionOffsets(0.7, {
      preset: 'wave',
      startedAtSec: 0,
      durationSec: 1.95,
    });
    expect(waveMid.waveAmount).toBeGreaterThan(0.8);
    expect(waveMid.smileBoost).toBeGreaterThan(0.5);

    const nodFirst = sampleMotionOffsets(0.15, {
      preset: 'nod',
      startedAtSec: 0,
      durationSec: 1.15,
    });
    expect(Math.abs(nodFirst.headPitch)).toBeGreaterThan(0.05);

    const ctrl = new VtuberPhysicsController();
    ctrl.triggerMotion('wave');
    let maxWave = 0;
    for (let i = 0; i < 45; i++) {
      const pose = ctrl.synthesizeStandbyPose(DEFAULT_TRACKING_TUNING, 0, 0);
      const frame = ctrl.step(1 / 60, {
        pose,
        webcamActive: false,
        audioMouth: 0,
        tuning: DEFAULT_TRACKING_TUNING,
      });
      if (frame.motion.waveAmount > maxWave) maxWave = frame.motion.waveAmount;
    }
    expect(maxWave).toBeGreaterThan(0.85);
  });

  it('samples bounded wind field and organic asymmetric breath waveform', () => {
    for (let t = 0; t < 20; t += 0.37) {
      const wind = sampleWindField(t, 0.8);
      expect(Math.abs(wind.x)).toBeLessThanOrEqual(1.5);
      expect(Math.abs(wind.z)).toBeLessThanOrEqual(1.5);
      const b = sampleOrganicBreath(t);
      expect(b).toBeGreaterThanOrEqual(-1.16);
      expect(b).toBeLessThanOrEqual(1.16);
    }
  });

  it('falls back cleanly to secondary VRM CDN when primary throws a network/CORS error', async () => {
    const origFetch = globalThis.fetch;
    const origCreateObjUrl = URL.createObjectURL;
    const mockFetch = vi.fn(async (input: RequestInfo | URL) => {
      const target = String(input);
      if (target.includes('primary.example')) {
        throw new TypeError('Failed to fetch');
      }
      return new Response(new Uint8Array([103, 108, 84, 70]), { status: 200 });
    });
    globalThis.fetch = mockFetch as unknown as typeof fetch;
    URL.createObjectURL = vi.fn(() => 'blob:kagevox-test-vrm');

    try {
      const blobUrl = await fetchCachedVrmBlobUrl(
        'https://primary.example/model.vrm',
        undefined,
        undefined,
        'https://fallback.example/model.vrm',
      );
      expect(blobUrl).toBe('blob:kagevox-test-vrm');
      expect(mockFetch).toHaveBeenCalledTimes(2);
    } finally {
      globalThis.fetch = origFetch;
      URL.createObjectURL = origCreateObjUrl;
    }
  });

  it('derives GitHub Contents Raw API fallback with CORS-safe Accept header and validates GLB magic bytes', async () => {
    const mirror = buildGithubApiRawFallback(
      'https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/beta/Sendagaya_Shino.vrm',
    );
    expect(mirror).toBe(
      'https://api.github.com/repos/madjin/vrm-samples/contents/vroid/beta/Sendagaya_Shino.vrm?ref=master',
    );
    expect(fetchHeadersForUrl(mirror!)).toEqual({ Accept: 'application/vnd.github.raw' });

    expect(isValidGlbBytes(new Uint8Array([0x67, 0x6c, 0x54, 0x46]).buffer)).toBe(true);
    expect(isValidGlbBytes(new TextEncoder().encode('<!DOCTYPE html>').buffer)).toBe(false);

    const origFetch = globalThis.fetch;
    globalThis.fetch = vi.fn(async () => new Response('<!DOCTYPE html>Error', { status: 200 })) as unknown as typeof fetch;
    try {
      await expect(fetchCachedVrmBlobUrl('https://bad.example/not-a-vrm.vrm')).rejects.toThrow(
        /not a valid glTF\/VRM binary/i,
      );
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it('keeps Live2D GLSL ES 1.00 shaders free of undefined negative pow() and inverted smoothstep() edges', () => {
    for (const shader of [LIVE2D_VERTEX_SHADER_SOURCE, LIVE2D_FRAGMENT_SHADER_SOURCE]) {
      expect(shader).not.toMatch(/\bpow\s*\(/);
      const smoothsteps = shader.matchAll(/smoothstep\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,/g);
      for (const m of smoothsteps) {
        const edge0 = Number(m[1]);
        const edge1 = Number(m[2]);
        expect(edge0).toBeLessThan(edge1);
      }
    }
  });

  it('protects VRoid MToon (Outline) materials from cosplay recoloring while classifying hair/brow/eye/cloth', () => {
    expect(classifyVrmMaterialRole('F00_001_01_Tops_01_CLOTH (Outline)', true)).toBe('other');
    expect(classifyVrmMaterialRole('F00_000_00_Face_00_SKIN (Outline)', false)).toBe('other');
    expect(classifyVrmMaterialRole('F00_000_Hair_00_HAIR_01', false)).toBe('hair');
    expect(classifyVrmMaterialRole('F00_000_Hair_00_HAIR_02', false)).toBe('hair');
    expect(classifyVrmMaterialRole('F00_000_Hairpin_01', false)).toBe('other');
    expect(classifyVrmMaterialRole('F00_001_01_AccessoryNeck_01_CLOTH', false)).toBe('accent');
    expect(classifyVrmMaterialRole('F00_000_00_FaceBrow_00_FACE', false)).toBe('brow');
    expect(classifyVrmMaterialRole('F00_000_00_EyeIris_00_EYE', false)).toBe('eye');
    expect(classifyVrmMaterialRole('F00_001_01_Tops_01_CLOTH', false)).toBe('cloth');
  });

  it('keeps web/index.html free of static CSP that blocks Vite @react-refresh preamble in dev mode', async () => {
    const devHtml = await readFile(join(__dirname, '..', '..', 'index.html'), 'utf8');
    expect(devHtml).not.toMatch(/http-equiv=["']Content-Security-Policy["']/i);
  });
});
