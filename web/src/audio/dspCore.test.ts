import { describe, expect, it } from "vitest";
import {
  DEFAULT_DSP_PARAMS,
  VOICE_PRESETS,
  VoiceProcessor,
  computeAutoPitchSemitones,
  computeFormantCompensationDb,
  detectVocalFundamentalHz,
  float32ToInt16,
  int16ToFloat32,
  resampleFloat32,
} from "./dspCore";
import { createWorkletModuleUrl } from "./workletSource";

const estimateFreqHz = (samples: Float32Array, sampleRate: number): number => {
  // Count positive-going zero crossings after warm-up transient
  const start = Math.floor(samples.length * 0.25);
  let crossings = 0;
  let first = -1;
  let last = -1;
  for (let i = start + 1; i < samples.length; i++) {
    const prev = samples[i - 1] ?? 0;
    const curr = samples[i] ?? 0;
    if (prev <= 0 && curr > 0) {
      if (first < 0) first = i;
      last = i;
      crossings++;
    }
  }
  if (crossings < 2 || last <= first) return 0;
  return ((crossings - 1) * sampleRate) / (last - first);
};

describe("VoiceProcessor DSP pitch & noise gate", () => {
  const sr = 48000;

  it("passes 0-semitone signal cleanly without distortion or NaN", () => {
    const proc = new VoiceProcessor(sr);
    const input = new Float32Array(4096);
    const output = new Float32Array(4096);
    for (let i = 0; i < input.length; i++) {
      input[i] = 0.35 * Math.sin((2 * Math.PI * 440 * i) / sr);
    }
    const { inPeak, outPeak } = proc.processBlock(input, output, {
      ...DEFAULT_DSP_PARAMS,
      semitones: 0,
      gateThresholdDb: -80,
      bypass: false,
    });
    expect(inPeak).toBeCloseTo(0.35, 1);
    expect(outPeak).toBeCloseTo(0.35, 1);
    expect(estimateFreqHz(output, sr)).toBeCloseTo(440, 0);
    expect(output.every(Number.isFinite)).toBe(true);
  });

  it("shifts pitch upward (+12 semitones doubles frequency) and downward (-12 halves)", () => {
    const makeSine = (len: number, freq: number) => {
      const buf = new Float32Array(len);
      for (let i = 0; i < len; i++) buf[i] = 0.4 * Math.sin((2 * Math.PI * freq * i) / sr);
      return buf;
    };

    const upProc = new VoiceProcessor(sr);
    const upIn = makeSine(16384, 300);
    const upOut = new Float32Array(upIn.length);
    upProc.processBlock(upIn, upOut, { ...DEFAULT_DSP_PARAMS, semitones: 12, gateThresholdDb: -80 });
    const upFreq = estimateFreqHz(upOut, sr);
    expect(upFreq).toBeGreaterThan(560);
    expect(upFreq).toBeLessThan(640);

    const downProc = new VoiceProcessor(sr);
    const downIn = makeSine(16384, 600);
    const downOut = new Float32Array(downIn.length);
    downProc.processBlock(downIn, downOut, { ...DEFAULT_DSP_PARAMS, semitones: -12, gateThresholdDb: -80 });
    const downFreq = estimateFreqHz(downOut, sr);
    expect(downFreq).toBeGreaterThan(280);
    expect(downFreq).toBeLessThan(320);
  });

  it("attenuates quiet floor signals below the noise gate threshold", () => {
    const proc = new VoiceProcessor(sr);
    const quiet = new Float32Array(8192).fill(0.0005); // ~ -66 dBFS
    const out = new Float32Array(quiet.length);
    const res = proc.processBlock(quiet, out, {
      ...DEFAULT_DSP_PARAMS,
      semitones: 0,
      gateThresholdDb: -30,
    });
    expect(res.outPeak).toBeLessThan(0.0001);
    let tailPeak = 0;
    for (let i = 4096; i < out.length; i++) {
      tailPeak = Math.max(tailPeak, Math.abs(out[i] ?? 0));
    }
    expect(tailPeak).toBeLessThan(0.00003);
  });

  it("resamples and round-trips Int16 PCM safely", () => {
    const src = new Float32Array([0, 0.5, -0.5, 1.5, -1.5]);
    const i16 = float32ToInt16(src);
    expect(i16[3]).toBe(32767);
    expect(i16[4]).toBe(-32768);
    const f32 = int16ToFloat32(i16);
    expect(f32[1]).toBeCloseTo(0.5, 3);
    const up = resampleFloat32(new Float32Array([0, 1]), 24000, 48000);
    expect(up.length).toBe(4);
  });

  it("builds AudioWorklet module URL cleanly", () => {
    const origCreate = URL.createObjectURL;
    let seenBlob: Blob | null = null;
    URL.createObjectURL = ((obj: Blob) => {
      seenBlob = obj;
      return "blob:vc-test";
    }) as typeof URL.createObjectURL;
    try {
      expect(createWorkletModuleUrl()).toBe("blob:vc-test");
      expect(seenBlob).not.toBeNull();
    } finally {
      URL.createObjectURL = origCreate;
    }
  });

  it("exposes honest AudioWorklet DSP presets with valid finite processing", () => {
    const ids = VOICE_PRESETS.map((p) => p.id);
    expect(ids).toEqual(
      expect.arrayContaining([
        "natural-fem",
        "anime-bright",
        "velvet-alto",
        "deep-baritone",
        "studio-clean",
        "cyber-radio",
        "droid-synth",
        "bypass",
      ]),
    );
    const input = new Float32Array(2048);
    for (let i = 0; i < input.length; i++) {
      input[i] = 0.25 * Math.sin((2 * Math.PI * 220 * i) / sr);
    }
    for (const preset of VOICE_PRESETS) {
      const proc = new VoiceProcessor(sr);
      const output = new Float32Array(input.length);
      proc.processBlock(input, output, preset.params);
      expect(output.every(Number.isFinite)).toBe(true);
    }
  });

  it("detects Male & Female vocal fundamental frequencies and auto-calibrates character semitone shifts", () => {
    const makeHarmonicVoice = (f0Hz: number) => {
      const buf = new Float32Array(4096);
      for (let i = 0; i < buf.length; i++) {
        const t = i / sr;
        buf[i] =
          0.32 * Math.sin(2 * Math.PI * f0Hz * t) +
          0.16 * Math.sin(2 * Math.PI * f0Hz * 2 * t) +
          0.08 * Math.sin(2 * Math.PI * f0Hz * 3 * t);
      }
      return buf;
    };

    const maleF0 = detectVocalFundamentalHz(makeHarmonicVoice(120), sr);
    expect(maleF0).not.toBeNull();
    expect(maleF0!).toBeGreaterThan(116);
    expect(maleF0!).toBeLessThan(124);

    const femaleF0 = detectVocalFundamentalHz(makeHarmonicVoice(218), sr);
    expect(femaleF0).not.toBeNull();
    expect(femaleF0!).toBeGreaterThan(212);
    expect(femaleF0!).toBeLessThan(224);

    expect(detectVocalFundamentalHz(new Float32Array(4096), sr)).toBeNull();

    // Male (120 Hz) -> Yae Miko (215 Hz) ~= +10.1 st
    const maleToYae = computeAutoPitchSemitones(215, "auto", 120, 0, 4.5);
    expect(maleToYae).toBeGreaterThan(9.5);
    expect(maleToYae).toBeLessThan(10.6);

    // Female (210 Hz) -> Yae Miko (215 Hz) ~= +0.4 st (no double-chipmunk shift!)
    const femaleToYae = computeAutoPitchSemitones(215, "female", 210, 0, 4.5);
    expect(Math.abs(femaleToYae)).toBeLessThan(1.0);

    // Female (215 Hz) -> Gojo (126 Hz) ~= -9.2 st
    const femaleToGojo = computeAutoPitchSemitones(126, "auto", 215, 0, 0);
    expect(femaleToGojo).toBeLessThan(-8.5);
    expect(femaleToGojo).toBeGreaterThan(-10.0);

    // Anti-chipmunk formant compensation boosts warm body and attenuates 3.1 kHz glare when shifting upward
    const upEq = computeFormantCompensationDb(10.1, 2.4);
    expect(upEq.bodyDb).toBeGreaterThan(2.5);
    expect(upEq.deChipDb).toBeLessThan(-2.5);

    const downEq = computeFormantCompensationDb(-9.2, -0.6);
    expect(downEq.bodyDb).toBeLessThan(-2.0);
    expect(downEq.deChipDb).toBeGreaterThan(2.0);
  });

  it("holds noise gate open across brief inter-syllable gaps so speech does not chop", () => {
    const proc = new VoiceProcessor(sr);
    const total = Math.floor(sr * 0.25); // 250ms
    const input = new Float32Array(total);
    // 0..80ms loud speech, 80..120ms 40ms brief pause, 120..200ms soft consonant tail
    for (let i = 0; i < total; i++) {
      const t = i / sr;
      if (t < 0.08) {
        input[i] = 0.4 * Math.sin(2 * Math.PI * 220 * t);
      } else if (t >= 0.12 && t < 0.2) {
        input[i] = 0.008 * Math.sin(2 * Math.PI * 220 * t);
      }
    }
    const output = new Float32Array(total);
    proc.processBlock(input, output, {
      ...DEFAULT_DSP_PARAMS,
      semitones: 0,
      gateThresholdDb: -36, // threshold ~0.0158 > 0.008 soft tail
    });
    // Because the 140ms hold timer keeps the gate open across the 40ms gap,
    // the soft consonant tail at 120..160ms should pass cleanly without chopping to 0.03x.
    let tailPeak = 0;
    const startIdx = Math.floor(sr * 0.125);
    const endIdx = Math.floor(sr * 0.16);
    for (let i = startIdx; i < endIdx; i++) {
      tailPeak = Math.max(tailPeak, Math.abs(output[i] ?? 0));
    }
    expect(tailPeak).toBeGreaterThan(0.005);
  });
});
