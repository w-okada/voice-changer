export const WORKLET_PROCESSOR_NAME = "vc-dsp-processor";

export const createWorkletModuleUrl = (): string => {
  const source = `
class VoiceChangerDspWorklet extends AudioWorkletProcessor {
  static get parameterDescriptors() {
    return [
      { name: "semitones", defaultValue: 3.5, minValue: -16, maxValue: 16, automationRate: "k-rate" },
      { name: "gateThresholdDb", defaultValue: -54, minValue: -80, maxValue: -10, automationRate: "k-rate" },
      { name: "semitones", defaultValue: 3.5, minValue: -12, maxValue: 12, automationRate: "k-rate" },
      { name: "gateThresholdDb", defaultValue: -62, minValue: -80, maxValue: -10, automationRate: "k-rate" },
      { name: "robotMix", defaultValue: 0, minValue: 0, maxValue: 1, automationRate: "k-rate" },
      { name: "echoMix", defaultValue: 0, minValue: 0, maxValue: 1, automationRate: "k-rate" },
      { name: "wetMix", defaultValue: 1, minValue: 0, maxValue: 1, automationRate: "k-rate" },
      { name: "inputGain", defaultValue: 1, minValue: 0, maxValue: 3, automationRate: "k-rate" },
      { name: "outputGain", defaultValue: 1, minValue: 0, maxValue: 3, automationRate: "k-rate" },
      { name: "bypass", defaultValue: 0, minValue: 0, maxValue: 1, automationRate: "k-rate" }
    ];
  }

  constructor() {
    super();
    this.bufferSize = Math.max(4096, Math.ceil(sampleRate * 0.25));
    this.buffer = new Float32Array(this.bufferSize);
    this.echoSize = Math.max(4096, Math.ceil(sampleRate * 0.22));
    this.echoBuf = new Float32Array(this.echoSize);
    this.writeIdx = 0;
    this.echoIdx = 0;
    this.phase = 0;
    this.offsetA = 0;
    this.offsetB = 0;
    this.prevHalf = 0;
    this.phaseA = 0;
    this.phaseB = 0.5;
    this.offsetA = 0;
    this.offsetB = 0;
    this.robotPhase = 0;
    this.gateEnv = 0.03;
    this.gateHoldSamples = 0;
    this.rmsEnv = 0;
    this.meterFrames = 0;
    this.meterInMax = 0;
    this.meterOutMax = 0;
    this.recording = false;
    this.port.onmessage = (ev) => {
      if (ev.data && ev.data.type === "set-recording") {
        this.recording = !!ev.data.recording;
      } else if (ev.data && ev.data.type === "reset") {
        this.buffer.fill(0);
        this.echoBuf.fill(0);
        this.phase = 0;
        this.offsetA = 0;
        this.offsetB = 0;
        this.prevHalf = 0;
        this.phaseA = 0;
        this.phaseB = 0.5;
        this.offsetA = 0;
        this.offsetB = 0;
        this.gateHoldSamples = 0;
      }
    };
  }

  readAtInt(delaySamples) {
    let idx = (this.writeIdx - delaySamples) % this.bufferSize;
    if (idx < 0) idx += this.bufferSize;
    return this.buffer[idx];
  }

  readCubic(delaySamples) {
    let pos = this.writeIdx - delaySamples;
    while (pos < 0) pos += this.bufferSize;
    while (pos >= this.bufferSize) pos -= this.bufferSize;
    const i0 = Math.floor(pos);
    const frac = pos - i0;
    const size = this.bufferSize;
    const xm1 = this.buffer[(i0 - 1 + size) % size];
    const x0 = this.buffer[i0];
    const x1 = this.buffer[(i0 + 1) % size];
    const x2 = this.buffer[(i0 + 2) % size];
    const c = (x1 - xm1) * 0.5;
    const v = x0 - x1;
    const w = c + v;
    const a = w + v + (x2 - x0) * 0.5;
    const bNeg = w + a;
    return ((a * frac - bNeg) * frac + c) * frac + x0;
  }

  findAlignedOffset(nominalDelay, refDelay, searchHalf, corrLen) {
    const stride = 4;
    const step = 4;
    const refBase = Math.round(refDelay);
    const nomBase = Math.round(nominalDelay);

    let refEnergy = 0;
    for (let k = 0; k < corrLen; k += stride) {
      const r = this.readAtInt(refBase + k);
      refEnergy += r * r;
    }
    if (refEnergy < 1e-7) return 0;

    let bestScore = -Infinity;
    let bestLag = 0;
    for (let lag = -searchHalf; lag <= searchHalf; lag += step) {
      const candBase = nomBase + lag;
      if (candBase < 4) continue;
      let dot = 0;
      let candEnergy = 0;
      for (let k = 0; k < corrLen; k += stride) {
        const r = this.readAtInt(refBase + k);
        const c = this.readAtInt(candBase + k);
        dot += r * c;
        candEnergy += c * c;
      }
      const score = dot / (Math.sqrt(refEnergy * candEnergy) + 1e-8);
      if (score > bestScore) {
        bestScore = score;
        bestLag = lag;
      }
    }
    return bestLag;
  }

  findBestPhaseOffset(refDelay, nominalNewDelay, maxSeek) {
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

  process(inputs, outputs, parameters) {
    const inCh = inputs[0] && inputs[0][0];
    const outCh = outputs[0] && outputs[0][0];
    if (!outCh) return true;
    const n = outCh.length;
    if (!inCh) {
      outCh.fill(0);
      return true;
    }

    const semitones = Math.max(-16, Math.min(16, parameters.semitones[0]));
    const bypass = parameters.bypass[0] >= 0.5;
    const gateDb = parameters.gateThresholdDb[0];
    const gateThresh = gateDb <= -79 ? 0 : Math.pow(10, gateDb / 20);
    const robotMix = Math.max(0, Math.min(1, parameters.robotMix[0]));
    const echoMix = Math.max(0, Math.min(1, parameters.echoMix[0]));
    const wetMix = Math.max(0, Math.min(1, parameters.wetMix[0]));
    const inGain = Math.max(0, Math.min(3, parameters.inputGain[0]));
    const outGain = Math.max(0, Math.min(3, parameters.outputGain[0]));

    const grainSamples = Math.min(Math.floor(sampleRate * 0.036), Math.floor(this.bufferSize * 0.35));
    const maxSeek = Math.min(280, Math.floor(sampleRate / 170));
    const baseDelay = maxSeek + 8;
    const grainSamples = Math.min(Math.floor(sampleRate * 0.034), Math.floor(this.bufferSize * 0.35));
    const searchHalf = Math.min(Math.floor(sampleRate * 0.008), Math.floor(grainSamples * 0.45));
    const corrLen = Math.min(Math.floor(sampleRate * 0.006), Math.floor(grainSamples * 0.35));
    const baseDelay = searchHalf + 6;
    const holdLength = Math.floor(sampleRate * 0.14);
    const gateAttack = 1 - Math.exp(-1 / Math.max(1, sampleRate * 0.003));
    const gateRelease = 1 - Math.exp(-1 / Math.max(1, sampleRate * 0.085));

    const pitchRatio = Math.pow(2, semitones / 12);
    const phaseStep = (1 - pitchRatio) / grainSamples;
    const robotStep = (2 * Math.PI * 115) / sampleRate;

    for (let i = 0; i < n; i++) {
      const raw = inCh[i] * inGain;
      const absRaw = raw < 0 ? -raw : raw;
      if (absRaw > this.meterInMax) this.meterInMax = absRaw;

      this.rmsEnv = this.rmsEnv * 0.99 + absRaw * 0.01;
      if (gateThresh <= 0 || this.rmsEnv >= gateThresh) {
        this.gateHoldSamples = holdLength;
      } else if (this.gateHoldSamples > 0) {
        this.gateHoldSamples--;
      }
      const gateTarget = this.gateHoldSamples > 0 ? 1 : 0.03;
      const coeff = gateTarget > this.gateEnv ? gateAttack : gateRelease;
      this.gateEnv += (gateTarget - this.gateEnv) * coeff;

      const gated = raw * this.gateEnv;
      this.buffer[this.writeIdx] = gated;

      let pitched;
      if (bypass || Math.abs(semitones) < 0.01) {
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
        const delayA = Math.max(2, Math.min(this.bufferSize - 4, baseDelay + phaseA * grainSamples + this.offsetA));
        const delayB = Math.max(2, Math.min(this.bufferSize - 4, baseDelay + phaseB * grainSamples + this.offsetB));
        const sA = this.readFrac(delayA);
        const sB = this.readFrac(delayB);
        pitched = sA * wA + sB * wB;
        const winA = Math.sin(Math.PI * this.phaseA);
        const wA = winA * winA;
        const winB = Math.sin(Math.PI * this.phaseB);
        const wB = winB * winB;
        const wSum = wA + wB || 1;
        const delayA = Math.max(4, baseDelay + this.phaseA * grainSamples + this.offsetA);
        const delayB = Math.max(4, baseDelay + this.phaseB * grainSamples + this.offsetB);
        const sA = this.readCubic(delayA);
        const sB = this.readCubic(delayB);
        pitched = (sA * wA + sB * wB) / wSum;
      }

      this.phaseA += phaseStep;
      let wrappedA = false;
      if (this.phaseA >= 1) {
        this.phaseA -= Math.floor(this.phaseA);
        wrappedA = true;
      } else if (this.phaseA < 0) {
        this.phaseA += Math.ceil(-this.phaseA);
        wrappedA = true;
      }

      this.phaseB += phaseStep;
      let wrappedB = false;
      if (this.phaseB >= 1) {
        this.phaseB -= Math.floor(this.phaseB);
        wrappedB = true;
      } else if (this.phaseB < 0) {
        this.phaseB += Math.ceil(-this.phaseB);
        wrappedB = true;
      }

      if (!bypass && Math.abs(semitones) >= 0.01) {
        if (wrappedA) {
          const nomA = baseDelay + this.phaseA * grainSamples;
          const refB = baseDelay + this.phaseB * grainSamples + this.offsetB;
          this.offsetA = this.findAlignedOffset(nomA, refB, searchHalf, corrLen);
        }
        if (wrappedB) {
          const nomB = baseDelay + this.phaseB * grainSamples;
          const refA = baseDelay + this.phaseA * grainSamples + this.offsetA;
          this.offsetB = this.findAlignedOffset(nomB, refA, searchHalf, corrLen);
        }
      }

      let effected = pitched;
      if (!bypass && robotMix > 0) {
        const carrier = 0.65 * Math.sin(this.robotPhase) + 0.35 * Math.sin(this.robotPhase * 2);
        this.robotPhase += robotStep;
        if (this.robotPhase > 2 * Math.PI) this.robotPhase -= 2 * Math.PI;
        effected = effected * (1 - robotMix) + effected * carrier * 1.45 * robotMix;
      }

      const prevEcho = this.echoBuf[this.echoIdx];
      this.echoBuf[this.echoIdx] = effected + prevEcho * 0.32;
      this.echoIdx = (this.echoIdx + 1) % this.echoSize;

      if (!bypass && echoMix > 0) {
        effected += prevEcho * echoMix;
      }

      let mixed = (bypass ? raw : gated * (1 - wetMix) + effected * wetMix) * outGain;
      if (mixed > 0.92 || mixed < -0.92) {
        mixed = Math.tanh(mixed);
      }

      outCh[i] = mixed;
      const absOut = mixed < 0 ? -mixed : mixed;
      if (absOut > this.meterOutMax) this.meterOutMax = absOut;
      this.writeIdx = (this.writeIdx + 1) % this.bufferSize;
    }

    if (this.recording) {
      const copy = new Float32Array(outCh);
      this.port.postMessage({ type: "record-chunk", samples: copy.buffer }, [copy.buffer]);
    }

    this.meterFrames += n;
    if (this.meterFrames >= Math.floor(sampleRate / 30)) {
      this.port.postMessage({ type: "meters", inPeak: this.meterInMax, outPeak: this.meterOutMax });
      this.meterFrames = 0;
      this.meterInMax = 0;
      this.meterOutMax = 0;
    }
    return true;
  }
}
registerProcessor("${WORKLET_PROCESSOR_NAME}", VoiceChangerDspWorklet);
`;
  const blob = new Blob([source], { type: "application/javascript" });
  return URL.createObjectURL(blob);
};
