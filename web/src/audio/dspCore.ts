export type DSPParams = {
  semitones: number;
  formantShift: number;
  highpassHz: number;
  presenceDb: number;
  gateThresholdDb: number;
  robotMix: number;
  echoMix: number;
  wetMix: number;
  inputGain: number;
  outputGain: number;
  bypass: boolean;
};

/** How the engine adapts pitch from the user's natural voice to the selected character's vocal register. */
export type InputVoiceProfile = "auto" | "male" | "female" | "manual";

export type VoicePreset = {
  id: string;
  name: string;
  badge: string;
  category: "character" | "studio";
  description: string;
  /** Target character vocal fundamental frequency in Hz (null = relative/manual studio effect). */
  targetF0Hz: number | null;
  params: DSPParams;
};

export const DEFAULT_DSP_PARAMS: DSPParams = {
  semitones: 3.5,
  formantShift: 2.5,
  highpassHz: 95,
  presenceDb: 2.5,
  gateThresholdDb: -62,
  robotMix: 0,
  echoMix: 0,
  wetMix: 1,
  inputGain: 1,
  outputGain: 1,
  bypass: false,
};

/** Typical adult vocal fundamental centers in Hz used before live mic F0 locks on. */
export const DEFAULT_MALE_SPEAKER_HZ = 122;
export const DEFAULT_FEMALE_SPEAKER_HZ = 212;

export const VOICE_PRESETS: VoicePreset[] = [
  // ---- Hololive-class stream voice archetypes (Live DSP, zero latency) ----
  {
    id: "hololive-idol-bright",
    name: "Idol Bright (Hololive-class)",
    badge: "268 Hz",
    category: "character",
    description: "Sparkly high idol soprano with airy presence — shark-idol / idol-stream archetype",
    targetF0Hz: 268,
    params: {
      ...DEFAULT_DSP_PARAMS,
      semitones: 6.0,
      formantShift: 3.8,
      highpassHz: 130,
      presenceDb: 4.0,
      gateThresholdDb: -50,
    },
  },
  {
    id: "hololive-healer-soft",
    name: "Nature Healer Soft (Hololive-class)",
    badge: "228 Hz",
    category: "character",
    description: "Gentle ASMR healer alto — kirin/nature-healer stream archetype",
    targetF0Hz: 228,
    params: {
      ...DEFAULT_DSP_PARAMS,
      semitones: 3.0,
      formantShift: 2.0,
      highpassHz: 90,
      presenceDb: 2.2,
      gateThresholdDb: -56,
    },
  },
  {
    id: "hololive-genki-host",
    name: "Genki Host (Hololive-class)",
    badge: "252 Hz",
    category: "character",
    description: "Energetic variety-stream host — bright, punchy, expressive",
    targetF0Hz: 252,
    params: {
      ...DEFAULT_DSP_PARAMS,
      semitones: 5.0,
      formantShift: 3.0,
      highpassHz: 118,
      presenceDb: 4.2,
      gateThresholdDb: -48,
    },
  },
  {
    id: "hololive-cool-diva",
    name: "Cool Diva (Hololive-class)",
    badge: "196 Hz",
    category: "character",
    description: "Low, calm diva register — gothic/jazz stream archetype",
    targetF0Hz: 196,
    params: {
      ...DEFAULT_DSP_PARAMS,
      semitones: 1.5,
      formantShift: 1.2,
      highpassHz: 80,
      presenceDb: 1.8,
      gateThresholdDb: -58,
    },
  },
  {
    id: "yae-miko-dsp",
    name: "Yae Miko",
    badge: "215 Hz",
    category: "character",
    description: "Teasing kitsune shrine-maiden alto — velvety chest warmth with silky breath presence",
    targetF0Hz: 215,
    params: {
      ...DEFAULT_DSP_PARAMS,
      semitones: 4.5,
      formantShift: 2.4,
      highpassHz: 98,
      presenceDb: 3.0,
    },
  },
  {
    id: "makima-dsp",
    name: "Makima",
    badge: "204 Hz",
    category: "character",
    description: "Calm, soft-spoken commanding alto with smooth intimate resonance",
    targetF0Hz: 204,
    params: {
      ...DEFAULT_DSP_PARAMS,
      semitones: 3.0,
      formantShift: 1.8,
      highpassHz: 86,
      presenceDb: 2.0,
    },
  },
  {
    id: "power-dsp",
    name: "Power",
    badge: "256 Hz",
    category: "character",
    description: "Loud, chaotic bright anime voice with punchy energetic projection",
    targetF0Hz: 256,
    params: {
      ...DEFAULT_DSP_PARAMS,
      semitones: 6.0,
      formantShift: 3.5,
      highpassHz: 125,
      presenceDb: 4.2,
    },
  },
  {
    id: "hinata-dsp",
    name: "Hinata",
    badge: "248 Hz",
    category: "character",
    description: "Gentle airy feminine register with soft breathy shimmer",
    targetF0Hz: 248,
    params: {
      ...DEFAULT_DSP_PARAMS,
      semitones: 5.0,
      formantShift: 3.2,
      highpassHz: 112,
      presenceDb: 2.6,
    },
  },
  {
    id: "mikasa-dsp",
    name: "Mikasa",
    badge: "208 Hz",
    category: "character",
    description: "Cool, composed mezzo-alto with focused midrange clarity",
    targetF0Hz: 208,
    params: {
      ...DEFAULT_DSP_PARAMS,
      semitones: 2.5,
      formantShift: 1.8,
      highpassHz: 92,
      presenceDb: 2.4,
    },
  },
  {
    id: "misa-dsp",
    name: "Misa",
    badge: "266 Hz",
    category: "character",
    description: "High bubbly pop-idol soprano with sparkling upper presence",
    targetF0Hz: 266,
    params: {
      ...DEFAULT_DSP_PARAMS,
      semitones: 6.5,
      formantShift: 3.8,
      highpassHz: 132,
      presenceDb: 4.2,
    },
  },
  {
    id: "raiden-dsp",
    name: "Raiden",
    badge: "198 Hz",
    category: "character",
    description: "Regal, resonant Shogun contralto with subtle ethereal hall presence",
    targetF0Hz: 198,
    params: {
      ...DEFAULT_DSP_PARAMS,
      semitones: 2.0,
      formantShift: 1.5,
      highpassHz: 84,
      presenceDb: 2.8,
      echoMix: 0.06,
    },
  },
  {
    id: "maki-dsp",
    name: "Maki",
    badge: "210 Hz",
    category: "character",
    description: "Sharp, assertive athletic alto with crisp transient articulation",
    targetF0Hz: 210,
    params: {
      ...DEFAULT_DSP_PARAMS,
      semitones: 3.5,
      formantShift: 2.0,
      highpassHz: 100,
      presenceDb: 3.6,
    },
  },
  {
    id: "gojo-dsp",
    name: "Gojo",
    badge: "126 Hz",
    category: "character",
    description: "Confident charismatic anime tenor with effortless broadcast polish",
    targetF0Hz: 126,
    params: {
      ...DEFAULT_DSP_PARAMS,
      semitones: -1.5,
      formantShift: -0.6,
      highpassHz: 75,
      presenceDb: 3.2,
    },
  },
  {
    id: "natural-fem",
    name: "Soft Feminine DSP",
    badge: "224 Hz",
    category: "studio",
    description: "Warm natural feminine register with anti-chipmunk formant body",
    targetF0Hz: 224,
    params: { ...DEFAULT_DSP_PARAMS },
  },
  {
    id: "anime-bright",
    name: "High Soprano DSP",
    badge: "262 Hz",
    category: "studio",
    description: "Bright high-register anime soprano with balanced vocal tract EQ",
    targetF0Hz: 262,
    params: {
      ...DEFAULT_DSP_PARAMS,
      semitones: 5.5,
      formantShift: 3.6,
      highpassHz: 125,
      presenceDb: 3.8,
      gateThresholdDb: -60,
    },
  },
  {
    id: "velvet-alto",
    name: "Velvet Alto DSP",
    badge: "205 Hz",
    category: "studio",
    description: "Smooth feminine alto contour with rich chest resonance",
    targetF0Hz: 205,
    params: {
      ...DEFAULT_DSP_PARAMS,
      semitones: 1.5,
      formantShift: 1.4,
      highpassHz: 85,
      presenceDb: 2.6,
      gateThresholdDb: -62,
    },
  },
  {
    id: "deep-baritone",
    name: "Deep Baritone DSP",
    badge: "96 Hz",
    category: "studio",
    description: "Lowered chest register with warm resonant baritone body",
    targetF0Hz: 96,
    params: {
      ...DEFAULT_DSP_PARAMS,
      semitones: -4.5,
      formantShift: -2.8,
      highpassHz: 60,
      presenceDb: 1.8,
    },
  },
  {
    id: "studio-clean",
    name: "Studio Broadcast",
    badge: "0 st",
    category: "studio",
    description: "Natural pitch with noise gate, rumble filter, and air EQ",
    targetF0Hz: null,
    params: {
      ...DEFAULT_DSP_PARAMS,
      semitones: 0,
      formantShift: 0.5,
      highpassHz: 90,
      presenceDb: 3.5,
      gateThresholdDb: -60,
    },
  },
  {
    id: "cyber-radio",
    name: "Cyber Comms",
    badge: "-1.5 st",
    category: "studio",
    description: "Focused tactical radio presence with subtle echo tail",
    targetF0Hz: null,
    params: {
      ...DEFAULT_DSP_PARAMS,
      semitones: -1.5,
      formantShift: 1.5,
      highpassHz: 260,
      presenceDb: 6.0,
      echoMix: 0.18,
      robotMix: 0.15,
    },
  },
  {
    id: "droid-synth",
    name: "Holo Synth",
    badge: "-3.0 st",
    category: "studio",
    description: "Robotic carrier modulation + octave shimmer",
    targetF0Hz: null,
    params: {
      ...DEFAULT_DSP_PARAMS,
      semitones: -3.0,
      formantShift: -1.5,
      highpassHz: 110,
      presenceDb: 3.0,
      robotMix: 0.72,
      echoMix: 0.22,
    },
  },
  {
    id: "bypass",
    name: "Raw Bypass",
    badge: "Dry",
    category: "studio",
    description: "Direct dry signal monitor for instant A/B comparison",
    targetF0Hz: null,
    params: {
      ...DEFAULT_DSP_PARAMS,
      semitones: 0,
      formantShift: 0,
      bypass: true,
    },
  },
];

export const clamp = (v: number, min: number, max: number): number => (v < min ? min : v > max ? max : v);

export const dbToLinear = (db: number): number => Math.pow(10, db / 20);

export const linearToDb = (lin: number): number => 20 * Math.log10(Math.max(lin, 1e-6));

/**
 * Fast, allocation-light YIN / CMNDF vocal pitch estimator (72 Hz .. 360 Hz).
 * Returns fundamental frequency in Hz for voiced speech frames, or null during silence/unvoiced consonants.
 */
export const detectVocalFundamentalHz = (samples: Float32Array, sampleRate: number): number | null => {
  if (samples.length < 512 || sampleRate < 8000) return null;

  const decimate = Math.max(1, Math.round(sampleRate / 16000));
  const sr = sampleRate / decimate;
  const n = Math.min(800, Math.floor(samples.length / decimate));
  if (n < 220) return null;

  let energy = 0;
  const buf = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const s = samples[i * decimate] ?? 0;
    buf[i] = s;
    energy += s * s;
  }
  const rms = Math.sqrt(energy / n);
  if (rms < 0.01) return null;

  const tauMin = Math.max(4, Math.floor(sr / 360));
  const tauMax = Math.min(Math.floor(n * 0.5), Math.ceil(sr / 72));
  if (tauMax <= tauMin + 2) return null;

  const winLen = n - tauMax;
  const diff = new Float32Array(tauMax + 1);
  for (let tau = 1; tau <= tauMax; tau++) {
    let sum = 0;
    for (let j = 0; j < winLen; j++) {
      const d = (buf[j] ?? 0) - (buf[j + tau] ?? 0);
      sum += d * d;
    }
    diff[tau] = sum;
  }

  const cmndf = new Float32Array(tauMax + 1);
  cmndf[0] = 1;
  let runningSum = 0;
  for (let tau = 1; tau <= tauMax; tau++) {
    runningSum += diff[tau] ?? 0;
    cmndf[tau] = runningSum > 1e-12 ? ((diff[tau] ?? 0) * tau) / runningSum : 1;
  }

  const threshold = 0.18;
  let bestTau = -1;
  for (let tau = tauMin; tau <= tauMax; tau++) {
    if ((cmndf[tau] ?? 1) < threshold) {
      while (tau + 1 <= tauMax && (cmndf[tau + 1] ?? 1) < (cmndf[tau] ?? 1)) {
        tau++;
      }
      bestTau = tau;
      break;
    }
  }

  if (bestTau < 0) {
    let minVal = 1;
    for (let tau = tauMin; tau <= tauMax; tau++) {
      const v = cmndf[tau] ?? 1;
      if (v < minVal) {
        minVal = v;
        bestTau = tau;
      }
    }
    if (minVal > 0.32 || bestTau < 0) return null;
  }

  let refinedTau = bestTau;
  if (bestTau > tauMin && bestTau < tauMax) {
    const s0 = cmndf[bestTau - 1] ?? 1;
    const s1 = cmndf[bestTau] ?? 1;
    const s2 = cmndf[bestTau + 1] ?? 1;
    const denom = 2 * (2 * s1 - s2 - s0);
    if (Math.abs(denom) > 1e-9) {
      refinedTau = bestTau + clamp((s2 - s0) / denom, -0.5, 0.5);
    }
  }

  const f0 = sr / refinedTau;
  return f0 >= 72 && f0 <= 360 ? f0 : null;
};

/**
 * Compute exact semitone shift needed to place the speaker's vocal fundamental at `targetF0Hz`,
 * plus any user fine-tune offset (`fineOffsetSemitones`).
 */
export const computeAutoPitchSemitones = (
  targetF0Hz: number | null | undefined,
  profile: InputVoiceProfile,
  detectedSpeakerHz: number | null,
  fineOffsetSemitones = 0,
  manualSemitones = 0,
): number => {
  if (profile === "manual" || !targetF0Hz || targetF0Hz <= 0) {
    return clamp(manualSemitones, -16, 16);
  }

  let refHz: number;
  if (profile === "male") {
    refHz =
      detectedSpeakerHz && detectedSpeakerHz >= 72 && detectedSpeakerHz <= 178
        ? detectedSpeakerHz
        : DEFAULT_MALE_SPEAKER_HZ;
  } else if (profile === "female") {
    refHz =
      detectedSpeakerHz && detectedSpeakerHz >= 155 && detectedSpeakerHz <= 330
        ? detectedSpeakerHz
        : DEFAULT_FEMALE_SPEAKER_HZ;
  } else {
    refHz =
      detectedSpeakerHz && detectedSpeakerHz >= 72 && detectedSpeakerHz <= 350
        ? detectedSpeakerHz
        : DEFAULT_MALE_SPEAKER_HZ;
  }

  const rawShift = 12 * Math.log2(targetF0Hz / refHz) + fineOffsetSemitones;
  return clamp(Math.round(rawShift * 10) / 10, -16, 16);
};

/**
 * Compute inverse formant-envelope EQ gains that counteract unnatural chipmunk/monster vocal-tract
 * stretching caused by time-domain pitch shifting (`effectiveSemitones` vs `desiredFormantShift`).
 */
export const computeFormantCompensationDb = (
  effectiveSemitones: number,
  desiredFormantShift: number,
): {
  bodyFreq: number;
  bodyDb: number;
  midDb: number;
  deChipFreq: number;
  deChipDb: number;
} => {
  const excessSt = effectiveSemitones - desiredFormantShift;
  if (excessSt > 0.25) {
    // Upward shift (e.g. Male -> Yae Miko/Makima/Power): restore warm adult chest/pharynx F1/F2 & notch 3.1 kHz chipmunk glare
    return {
      bodyFreq: 520,
      bodyDb: clamp(excessSt * 0.56, 0, 5.4),
      midDb: clamp(excessSt * 0.32, 0, 3.2),
      deChipFreq: 3150,
      deChipDb: -clamp(excessSt * 0.62, 0, 5.8),
    };
  }
  if (excessSt < -0.25) {
    // Downward shift (e.g. Female -> Gojo): tighten muddy low chest boom & restore crisp consonant articulation
    const down = -excessSt;
    return {
      bodyFreq: 360,
      bodyDb: -clamp(down * 0.52, 0, 4.8),
      midDb: -clamp(down * 0.22, 0, 2.2),
      deChipFreq: 2450,
      deChipDb: clamp(down * 0.44, 0, 4.2),
    };
  }
  return {
    bodyFreq: 500,
    bodyDb: clamp(-desiredFormantShift * 0.45, -4, 4),
    midDb: 0,
    deChipFreq: 2900,
    deChipDb: clamp(desiredFormantShift * 0.45, -4, 4),
  };
};

/**
 * Real-time WSOLA phase-synchronized dual-tap granular pitch shifter + RMS noise gate + ring mod + echo.
 * Aligns incoming grains at every wrap-around using glottal waveform cross-correlation so pitch shifts up to
 * +/-16 semitones stay smooth and free of dual-voice warble or metallic comb filtering.
 */
export class VoiceProcessor {
  private readonly bufferSize: number;
  private readonly buffer: Float32Array;
  private readonly echoSize: number;
  private readonly echoBuf: Float32Array;
  private writeIdx = 0;
  private echoIdx = 0;
  private phase = 0;
  private offsetA = 0;
  private offsetB = 0;
  private prevHalf = 0;
  private robotPhase = 0;
  private gateEnv = 0.03;
  private rmsEnv = 0;

  constructor(
    private readonly sampleRate = 48000,
    bufferSeconds = 0.25,
  ) {
    this.bufferSize = Math.max(4096, Math.ceil(sampleRate * bufferSeconds));
    this.buffer = new Float32Array(this.bufferSize);
    this.echoSize = Math.max(4096, Math.ceil(sampleRate * 0.22));
    this.echoBuf = new Float32Array(this.echoSize);
  }

  reset(): void {
    this.buffer.fill(0);
    this.echoBuf.fill(0);
    this.writeIdx = 0;
    this.echoIdx = 0;
    this.phase = 0;
    this.offsetA = 0;
    this.offsetB = 0;
    this.prevHalf = 0;
    this.robotPhase = 0;
    this.gateEnv = 0.03;
    this.rmsEnv = 0;
  }

  private readFrac(delaySamples: number): number {
    let pos = this.writeIdx - delaySamples;
    while (pos < 0) pos += this.bufferSize;
    while (pos >= this.bufferSize) pos -= this.bufferSize;
    const i0 = Math.floor(pos);
    const i1 = (i0 + 1) % this.bufferSize;
    const frac = pos - i0;
    const s0 = this.buffer[i0] ?? 0;
    const s1 = this.buffer[i1] ?? 0;
    return s0 + (s1 - s0) * frac;
  }

  /** Find glottal-cycle offset that phase-locks the incoming grain to the active grain. */
  private findBestPhaseOffset(refDelay: number, nominalNewDelay: number, maxSeek: number): number {
    let bestOffset = 0;
    let bestScore = -1e9;
    const corrPoints = 24;
    const corrStride = 3;
    for (let off = -maxSeek; off <= maxSeek; off += 4) {
      const candDelay = nominalNewDelay + off;
      if (candDelay < 4 || candDelay + corrPoints * corrStride >= this.bufferSize - 4) continue;
      let score = 0;
      for (let k = 0; k < corrPoints; k++) {
        const d = k * corrStride;
        score += this.readFrac(refDelay + d) * this.readFrac(candDelay + d);
      }
      if (score > bestScore) {
        bestScore = score;
        bestOffset = off;
      }
    }
    return bestOffset;
  }

  processBlock(input: Float32Array, output: Float32Array, params: DSPParams): { inPeak: number; outPeak: number } {
    const n = Math.min(input.length, output.length);
    const grainSamples = Math.min(Math.floor(this.sampleRate * 0.036), Math.floor(this.bufferSize * 0.35));
    const maxSeek = Math.min(280, Math.floor(this.sampleRate / 170));
    const baseDelay = maxSeek + 8;

    const semitones = clamp(params.semitones, -16, 16);
    const pitchRatio = Math.pow(2, semitones / 12);
    const phaseStep = (1 - pitchRatio) / grainSamples;
    const gateThresh = params.gateThresholdDb <= -79 ? 0 : dbToLinear(params.gateThresholdDb);
    const inGain = clamp(params.inputGain, 0, 3);
    const outGain = clamp(params.outputGain, 0, 3);
    const robotMix = clamp(params.robotMix, 0, 1);
    const echoMix = clamp(params.echoMix, 0, 1);
    const wetMix = clamp(params.wetMix, 0, 1);
    const robotStep = (2 * Math.PI * 115) / this.sampleRate;

    let inPeak = 0;
    let outPeak = 0;

    for (let i = 0; i < n; i++) {
      const raw = (input[i] ?? 0) * inGain;
      const absRaw = raw < 0 ? -raw : raw;
      if (absRaw > inPeak) inPeak = absRaw;

      this.rmsEnv = this.rmsEnv * 0.992 + absRaw * 0.008;
      const gateTarget = this.rmsEnv >= gateThresh ? 1 : 0.03;
      const coeff = gateTarget > this.gateEnv ? 0.08 : 0.003;
      this.gateEnv += (gateTarget - this.gateEnv) * coeff;

      const gated = raw * this.gateEnv;
      this.buffer[this.writeIdx] = gated;

      let pitched: number;
      if (params.bypass || Math.abs(semitones) < 0.01) {
        pitched = gated;
      } else {
        const phaseA = this.phase;
        const phaseB = (phaseA + 0.5) % 1;
        const curHalf = phaseA < 0.5 ? 0 : 1;

        if (curHalf !== this.prevHalf) {
          if (curHalf === 0) {
            const refDelay = baseDelay + 0.5 * grainSamples + this.offsetB;
            const nomDelay = baseDelay + phaseA * grainSamples;
            this.offsetA = this.findBestPhaseOffset(refDelay, nomDelay, maxSeek);
          } else {
            const refDelay = baseDelay + 0.5 * grainSamples + this.offsetA;
            const nomDelay = baseDelay + phaseB * grainSamples;
            this.offsetB = this.findBestPhaseOffset(refDelay, nomDelay, maxSeek);
          }
          this.prevHalf = curHalf;
        }

        const winA = Math.sin(Math.PI * phaseA);
        const wA = winA * winA;
        const wB = 1 - wA;
        const delayA = clamp(baseDelay + phaseA * grainSamples + this.offsetA, 2, this.bufferSize - 4);
        const delayB = clamp(baseDelay + phaseB * grainSamples + this.offsetB, 2, this.bufferSize - 4);
        const sA = this.readFrac(delayA);
        const sB = this.readFrac(delayB);
        pitched = sA * wA + sB * wB;
      }

      this.phase += phaseStep;
      if (this.phase >= 1) this.phase -= Math.floor(this.phase);
      else if (this.phase < 0) this.phase += Math.ceil(-this.phase);

      let effected = pitched;
      if (!params.bypass && robotMix > 0) {
        const carrier = 0.65 * Math.sin(this.robotPhase) + 0.35 * Math.sin(this.robotPhase * 2);
        this.robotPhase += robotStep;
        if (this.robotPhase > 2 * Math.PI) this.robotPhase -= 2 * Math.PI;
        effected = effected * (1 - robotMix) + effected * carrier * 1.45 * robotMix;
      }

      const prevEcho = this.echoBuf[this.echoIdx] ?? 0;
      this.echoBuf[this.echoIdx] = effected + prevEcho * 0.32;
      this.echoIdx = (this.echoIdx + 1) % this.echoSize;

      if (!params.bypass && echoMix > 0) {
        effected += prevEcho * echoMix;
      }

      let mixed = params.bypass ? raw : gated * (1 - wetMix) + effected * wetMix;
      mixed *= outGain;
      if (mixed > 0.92 || mixed < -0.92) {
        mixed = Math.tanh(mixed);
      }

      output[i] = mixed;
      const absOut = mixed < 0 ? -mixed : mixed;
      if (absOut > outPeak) outPeak = absOut;

      this.writeIdx = (this.writeIdx + 1) % this.bufferSize;
    }

    return { inPeak, outPeak };
  }
}

export const resampleFloat32 = (input: Float32Array, fromRate: number, toRate: number): Float32Array => {
  if (fromRate === toRate || input.length === 0) return input;
  const outLen = Math.max(1, Math.round((input.length * toRate) / fromRate));
  const out = new Float32Array(outLen);
  if (input.length === 1) {
    out.fill(input[0] ?? 0);
    return out;
  }
  const ratio = fromRate / toRate;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(i0 + 1, input.length - 1);
    const s0 = input[i0] ?? 0;
    const s1 = input[i1] ?? 0;
    out[i] = s0 + (s1 - s0) * (pos - i0);
  }
  return out;
};

export const float32ToInt16 = (input: Float32Array): Int16Array => {
  const out = new Int16Array(input.length);
  for (let i = 0; i < input.length; i++) {
    const s = clamp(input[i] ?? 0, -1, 1);
    out[i] = s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff);
  }
  return out;
};

export const int16ToFloat32 = (input: Int16Array): Float32Array => {
  const out = new Float32Array(input.length);
  for (let i = 0; i < input.length; i++) {
    out[i] = (input[i] ?? 0) / 32768.0;
  }
  return out;
};
