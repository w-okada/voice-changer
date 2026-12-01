import {
  DSPParams,
  InputVoiceProfile,
  VoiceProcessor,
  clamp,
  computeAutoPitchSemitones,
  computeFormantCompensationDb,
  dbToLinear,
  detectVocalFundamentalHz,
  float32ToInt16,
  int16ToFloat32,
  resampleFloat32,
} from "./dspCore";
import { concatFloat32, encodeWav } from "./wavEncoder";
import { WORKLET_PROCESSOR_NAME, createWorkletModuleUrl } from "./workletSource";

export type AudioSourceKind = "mic" | "sample" | "file";
export type EngineMode = "onnx" | "browser" | "server";

export type AutoPitchConfig = {
  profile: InputVoiceProfile;
  targetF0Hz: number | null;
  fineOffsetSt: number;
};

export type OnnxLiveChunkResult = {
  audio: Float32Array;
  sampleRate: number;
  detectedMedianHz: number | null;
  appliedSemitones: number;
};

export type OnnxLiveConvertFn = (audio16k: Float32Array, sampleRate: number) => Promise<OnnxLiveChunkResult>;

export const extractMonoFloat32 = (buf: AudioBuffer): Float32Array => {
  if (buf.numberOfChannels === 1) {
    return buf.getChannelData(0).slice();
  }
  const ch0 = buf.getChannelData(0);
  const ch1 = buf.getChannelData(1);
  const mono = new Float32Array(buf.length);
  for (let i = 0; i < buf.length; i++) {
    mono[i] = ((ch0[i] ?? 0) + (ch1[i] ?? 0)) * 0.5;
  }
  return mono;
};

/**
 * Estimate a speaker's median vocal fundamental frequency (Hz) across an uploaded AudioBuffer
 * so Male/Female -> Character auto-pitch calibration works immediately on uploaded audio files.
 */
export const estimateBufferSpeakerF0Hz = (buf: AudioBuffer): number | null => {
  const mono = extractMonoFloat32(buf);
  const winLen = 2048;
  if (mono.length < winLen) return null;
  const maxProbes = 28;
  const step = Math.max(winLen, Math.floor((mono.length - winLen) / maxProbes));
  const detected: number[] = [];
  for (let pos = 0; pos + winLen <= mono.length && detected.length < maxProbes; pos += step) {
    const f0 = detectVocalFundamentalHz(mono.subarray(pos, pos + winLen), buf.sampleRate);
    if (f0 !== null && f0 >= 65 && f0 <= 520) {
      detected.push(f0);
    }
  }
  if (detected.length === 0) return null;
  detected.sort((a, b) => a - b);
  const mid = Math.floor(detected.length * 0.5);
  const median =
    detected.length % 2 === 1
      ? detected[mid]!
      : ((detected[mid - 1] ?? detected[mid]!) + detected[mid]!) * 0.5;
  return Math.round(median * 10) / 10;
};

/** Sequential chunked conversion via KageVox Server /test so slow CPUs never drop frames. */
export const convertBufferViaServer = async (
  mono: Float32Array,
  sampleRate: number,
  convertFn: ServerConvertFn,
  onProgress?: (doneBlocks: number, totalBlocks: number) => void,
  onDecodedAudio?: (samples: Float32Array, sampleRate: number) => void,
): Promise<Blob> => {
  const at48k = resampleFloat32(mono, sampleRate, 48000);
  const blockSize = 9600; // 200 ms @ 48 kHz per request
  const totalBlocks = Math.max(1, Math.ceil(at48k.length / blockSize));
  const outChunks: Float32Array[] = [];

  for (let idx = 0; idx < totalBlocks; idx++) {
    const start = idx * blockSize;
    const end = Math.min(at48k.length, start + blockSize);
    const chunk = at48k.subarray(start, end);
    const padded = new Float32Array(blockSize);
    padded.set(chunk);
    const pcm16 = float32ToInt16(padded);
    const { output } = await convertFn(pcm16.buffer as ArrayBuffer);
    const f32 = int16ToFloat32(new Int16Array(output));
    outChunks.push(f32.subarray(0, Math.min(f32.length, chunk.length)));
    onProgress?.(idx + 1, totalBlocks);
  }
  const fullPcm = concatFloat32(outChunks);
  onDecodedAudio?.(fullPcm, 48000);
  return encodeWav(fullPcm, 48000);
};

export type TelemetrySnapshot = {
  running: boolean;
  inPeak: number;
  outPeak: number;
  sampleRate: number;
  latencyMs: number;
  serverRttMs: number | null;
  engineKind: "AudioWorklet" | "ScriptProcessor" | "Neural ONNX Live" | "AI Server Bridge" | "Idle";
  detectedF0Hz?: number | null;
  effectiveSemitones?: number;
};

export type ServerConvertFn = (pcm16Buffer: ArrayBuffer) => Promise<{ output: ArrayBuffer; rttMs: number }>;

const generateSynthesizedVocalSample = (sampleRate: number): AudioBuffer => {
  // 2.6 second natural-cadence vowel contour ("ah -> eh -> oo -> ah") synthesized cleanly via Web Audio math
  const seconds = 2.6;
  const len = Math.floor(sampleRate * seconds);
  const tmpCtx = new OfflineAudioContext(1, len, sampleRate);
  const buffer = tmpCtx.createBuffer(1, len, sampleRate);
  const data = buffer.getChannelData(0);

  let phase = 0;
  for (let i = 0; i < len; i++) {
    const t = i / sampleRate;
    const phraseIdx = t < 0.75 ? 0 : t < 1.5 ? 1 : t < 2.2 ? 2 : 3;
    const localT = t % 0.75;
    const pause = localT > 0.62 ? 0 : Math.sin((localT / 0.62) * Math.PI);
    const f0 = 132 + 16 * Math.sin(t * 2.4) + 3.2 * Math.sin(t * 32) - phraseIdx * 5;
    phase += (2 * Math.PI * f0) / sampleRate;

    let sample = 0;
    const formants =
      phraseIdx === 0
        ? [720, 1180, 2600]
        : phraseIdx === 1
          ? [530, 1780, 2550]
          : phraseIdx === 2
            ? [340, 880, 2350]
            : [640, 1120, 2520];
    for (let h = 1; h <= 18; h++) {
      const freq = f0 * h;
      if (freq > sampleRate * 0.42) break;
      let resonance = 0.25;
      for (const f of formants) {
        const dist = (freq - f) / 260;
        resonance += Math.exp(-dist * dist) * 0.9;
      }
      sample += (Math.sin(phase * h) / (1 + 0.14 * h)) * resonance;
    }
    data[i] = clamp(sample * 0.22 * pause, -0.88, 0.88);
  }
  return buffer;
};

export class BrowserVoiceEngine {
  private ctx: AudioContext | null = null;
  private workletLoadedCtx: AudioContext | null = null;
  private sourceNode: AudioNode | null = null;
  private micStream: MediaStream | null = null;
  private fileSourceNode: AudioBufferSourceNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private scriptNode: ScriptProcessorNode | null = null;
  private fallbackProc: VoiceProcessor | null = null;

  private hpfNode: BiquadFilterNode | null = null;
  private formantBodyNode: BiquadFilterNode | null = null;
  private formantMidNode: BiquadFilterNode | null = null;
  private deChipmunkNode: BiquadFilterNode | null = null;
  private formantLowNode: BiquadFilterNode | null = null;
  private formantMidNode: BiquadFilterNode | null = null;
  private formantHighNode: BiquadFilterNode | null = null;
  private presenceNode: BiquadFilterNode | null = null;
  private compNode: DynamicsCompressorNode | null = null;
  private monitorGainNode: GainNode | null = null;
  private streamDestNode: MediaStreamAudioDestinationNode | null = null;
  private clipSourceNode: AudioBufferSourceNode | null = null;
  private clipPlaying = false;

  public inputAnalyser: AnalyserNode | null = null;
  public outputAnalyser: AnalyserNode | null = null;

  private currentMode: EngineMode = "browser";
  private currentSource: AudioSourceKind = "sample";
  private params: DSPParams;
  private monitorEnabled = true;
  private monitorVolume = 1;

  private recording = false;
  private recordedChunks: Float32Array[] = [];

  private serverBridgeNode: ScriptProcessorNode | null = null;
  private serverConvertFn: ServerConvertFn | null = null;
  private serverQueue: Float32Array[] = [];
  private serverInFlight = false;
  private serverRttMs: number | null = null;
  private cachedSampleBuffer: AudioBuffer | null = null;
  private uploadedBuffer: AudioBuffer | null = null;

  private onnxCaptureNode: ScriptProcessorNode | null = null;
  private onnxPlaybackBus: GainNode | null = null;
  private onnxZeroSink: GainNode | null = null;
  private onnxActiveSources: Set<AudioBufferSourceNode> = new Set();
  private onnxInFlight = false;
  private onnxNextPlayTime = 0;
  private onnxPrevTail: Float32Array | null = null;
  private onnxLiveConvertFn: OnnxLiveConvertFn | null = null;
  private onnxLiveHop16k = 11520;

  private pitchTrackerTimer: number | null = null;
  private pitchFrameBuf: Float32Array<ArrayBuffer> | null = null;
  private outMeterBuf: Float32Array<ArrayBuffer> | null = null;
  private pitchHistoryHz: number[] = [];
  private autoPitch: AutoPitchConfig = {
    profile: "auto",
    targetF0Hz: null,
    fineOffsetSt: 0,
  };

  private telemetry: TelemetrySnapshot = {
    running: false,
    inPeak: 0,
    outPeak: 0,
    sampleRate: 48000,
    latencyMs: 0,
    serverRttMs: null,
    engineKind: "Idle",
    detectedF0Hz: null,
    effectiveSemitones: 3.5,
  };
  private onTelemetry?: (snap: TelemetrySnapshot) => void;
  private onFileEnded?: () => void;
  private onClipStateChange?: (playing: boolean) => void;

  constructor(
    initialParams: DSPParams,
    callbacks?: {
      onTelemetry?: (snap: TelemetrySnapshot) => void;
      onFileEnded?: () => void;
      onClipStateChange?: (playing: boolean) => void;
    },
  ) {
    this.params = { ...initialParams };
    this.telemetry.effectiveSemitones = initialParams.semitones;
    this.onTelemetry = callbacks?.onTelemetry;
    this.onFileEnded = callbacks?.onFileEnded;
    this.onClipStateChange = callbacks?.onClipStateChange;
  }

  getOutputStream(): MediaStream | null {
    return this.streamDestNode?.stream ?? null;
  }

  getOutputAnalyser(): AnalyserNode | null {
    return this.outputAnalyser;
  }

  getDetectedSpeakerHz(): number | null {
    return this.telemetry.detectedF0Hz ?? null;
  }

  isPlayingClip(): boolean {
    return this.clipPlaying;
  }

  setAutoPitchConfig(cfg: Partial<AutoPitchConfig>): void {
    this.autoPitch = {
      ...this.autoPitch,
      ...cfg,
    };
    this.recomputeEffectivePitch();
  }

  private recomputeEffectivePitch(): void {
    let effectiveSt = clamp(this.params.semitones, -16, 16);
    if (
      this.autoPitch.profile !== "manual" &&
      this.autoPitch.targetF0Hz !== null &&
      this.autoPitch.targetF0Hz > 0
    ) {
      effectiveSt = computeAutoPitchSemitones(
        this.autoPitch.targetF0Hz,
        this.autoPitch.profile,
        this.telemetry.detectedF0Hz ?? null,
        this.autoPitch.fineOffsetSt,
        this.params.semitones,
      );
    }
    this.telemetry.effectiveSemitones = effectiveSt;

    const ctx = this.ctx;
    if (!ctx) return;

    if (this.workletNode) {
      this.workletNode.parameters.get("semitones")?.setTargetAtTime(effectiveSt, ctx.currentTime, 0.035);
    }

    const eq = computeFormantCompensationDb(effectiveSt, this.params.formantShift);
    const bypass = this.params.bypass;
    if (this.formantBodyNode) {
      this.formantBodyNode.frequency.setTargetAtTime(eq.bodyFreq, ctx.currentTime, 0.03);
      this.formantBodyNode.gain.setTargetAtTime(bypass ? 0 : eq.bodyDb, ctx.currentTime, 0.03);
    }
    if (this.formantMidNode) {
      this.formantMidNode.gain.setTargetAtTime(bypass ? 0 : eq.midDb, ctx.currentTime, 0.03);
    }
    if (this.deChipmunkNode) {
      this.deChipmunkNode.frequency.setTargetAtTime(eq.deChipFreq, ctx.currentTime, 0.03);
      this.deChipmunkNode.gain.setTargetAtTime(bypass ? 0 : eq.deChipDb, ctx.currentTime, 0.03);
    }
    if (this.presenceNode) {
      this.presenceNode.gain.setTargetAtTime(bypass ? 0 : this.params.presenceDb, ctx.currentTime, 0.025);
    }
  }

  /**
   * Play a converted Float32 PCM buffer (e.g. from Browser Neural ONNX) through the shared
   * outputAnalyser + monitorGainNode + MediaStreamDestinationNode so the VTuber avatar
   * lip-syncs live and stage recording captures the converted anime voice.
   */
  async playConvertedClip(samples: Float32Array, sampleRate: number): Promise<void> {
    this.stopConvertedClip();
    if (samples.length === 0) return;

    if (!this.ctx || this.ctx.state === "closed") {
      this.ctx = new AudioContext({ latencyHint: "interactive" });
    }
    if (this.ctx.state === "suspended") {
      await this.ctx.resume();
    }
    const ctx = this.ctx;

    if (!this.outputAnalyser) {
      this.outputAnalyser = ctx.createAnalyser();
      this.outputAnalyser.fftSize = 1024;
    }
    if (!this.monitorGainNode) {
      this.monitorGainNode = ctx.createGain();
      this.monitorGainNode.gain.value = this.monitorEnabled ? this.monitorVolume : 0;
      this.outputAnalyser.connect(this.monitorGainNode);
      this.monitorGainNode.connect(ctx.destination);
    }
    if (!this.streamDestNode && typeof ctx.createMediaStreamDestination === "function") {
      this.streamDestNode = ctx.createMediaStreamDestination();
      this.outputAnalyser.connect(this.streamDestNode);
    }

    const buf = ctx.createBuffer(1, samples.length, clamp(Math.round(sampleRate), 8000, 96000));
    buf.getChannelData(0).set(samples);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.outputAnalyser);
    this.clipSourceNode = src;
    this.clipPlaying = true;
    this.onClipStateChange?.(true);

    src.onended = () => {
      if (this.clipSourceNode === src) {
        try {
          src.disconnect();
        } catch {
          // ignore disconnect on already-detached node
        }
        this.clipSourceNode = null;
        this.clipPlaying = false;
        this.onClipStateChange?.(false);
      }
    };
    src.start();
  }

  stopConvertedClip(): void {
    if (this.clipSourceNode) {
      const src = this.clipSourceNode;
      this.clipSourceNode = null;
      src.onended = null;
      try {
        src.stop();
      } catch {
        // ignore if already stopped
      }
      try {
        src.disconnect();
      } catch {
        // ignore
      }
    }
    if (this.clipPlaying) {
      this.clipPlaying = false;
      this.onClipStateChange?.(false);
    }
  }

  getUploadedBuffer(): AudioBuffer | null {
    return this.uploadedBuffer;
  }

  getOrCreateSampleBuffer(sampleRate = 48000): AudioBuffer {
    if (!this.cachedSampleBuffer || this.cachedSampleBuffer.sampleRate !== sampleRate) {
      this.cachedSampleBuffer = generateSynthesizedVocalSample(sampleRate);
    }
    return this.cachedSampleBuffer;
  }

  async decodeUploadedFile(
    file: File,
  ): Promise<{ buffer: AudioBuffer; duration: number; detectedF0Hz: number | null }> {
    const ctx = this.ctx ?? new AudioContext();
    if (!this.ctx) {
      this.ctx = ctx;
    }
    const raw = await file.arrayBuffer();
    const decoded = await ctx.decodeAudioData(raw);
    this.uploadedBuffer = decoded;
    const detectedF0Hz = estimateBufferSpeakerF0Hz(decoded);
    if (detectedF0Hz !== null) {
      this.telemetry.detectedF0Hz = detectedF0Hz;
      this.recomputeEffectivePitch();
      this.emitTelemetry();
    }
    return { buffer: decoded, duration: decoded.duration, detectedF0Hz };
  }

  setMonitor(enabled: boolean, volume = this.monitorVolume): void {
    this.monitorEnabled = enabled;
    this.monitorVolume = clamp(volume, 0, 1.5);
    if (this.monitorGainNode && this.ctx) {
      this.monitorGainNode.gain.setTargetAtTime(
        this.monitorEnabled ? this.monitorVolume : 0,
        this.ctx.currentTime,
        0.015,
      );
    }
  }

  updateParams(next: DSPParams): void {
    this.params = { ...next };
    const ctx = this.ctx;
    if (!ctx) {
      this.recomputeEffectivePitch();
      return;
    }

    if (this.workletNode) {
      const p = this.workletNode.parameters;
      p.get("gateThresholdDb")?.setValueAtTime(next.gateThresholdDb, ctx.currentTime);
      p.get("robotMix")?.setValueAtTime(next.robotMix, ctx.currentTime);
      p.get("echoMix")?.setValueAtTime(next.echoMix, ctx.currentTime);
      p.get("wetMix")?.setValueAtTime(next.wetMix, ctx.currentTime);
      p.get("inputGain")?.setValueAtTime(next.inputGain, ctx.currentTime);
      p.get("outputGain")?.setValueAtTime(next.outputGain, ctx.currentTime);
      p.get("bypass")?.setValueAtTime(next.bypass ? 1 : 0, ctx.currentTime);
    }

    if (this.hpfNode) {
      this.hpfNode.frequency.setTargetAtTime(next.bypass ? 10 : clamp(next.highpassHz, 20, 400), ctx.currentTime, 0.02);
    }
    this.recomputeEffectivePitch();
    if (this.formantLowNode) {
      this.formantLowNode.frequency.setTargetAtTime(clamp(300 + next.formantShift * 22, 160, 480), ctx.currentTime, 0.02);
      this.formantLowNode.gain.setTargetAtTime(next.bypass ? 0 : -next.formantShift * 1.35, ctx.currentTime, 0.02);
    }
    if (this.formantMidNode) {
      this.formantMidNode.frequency.setTargetAtTime(clamp(1550 + next.formantShift * 145, 900, 2600), ctx.currentTime, 0.02);
      this.formantMidNode.gain.setTargetAtTime(next.bypass ? 0 : next.formantShift * 0.85, ctx.currentTime, 0.02);
    }
    if (this.formantHighNode) {
      this.formantHighNode.frequency.setTargetAtTime(clamp(2850 + next.formantShift * 185, 1900, 4400), ctx.currentTime, 0.02);
      this.formantHighNode.gain.setTargetAtTime(next.bypass ? 0 : next.formantShift * 1.05, ctx.currentTime, 0.02);
    }
    if (this.presenceNode) {
      this.presenceNode.gain.setTargetAtTime(next.bypass ? 0 : next.presenceDb, ctx.currentTime, 0.02);
    }
  }

  startRecording(): void {
    this.recordedChunks = [];
    this.recording = true;
    this.workletNode?.port.postMessage({ type: "set-recording", recording: true });
  }

  stopRecording(): { blob: Blob; durationSec: number } | null {
    this.recording = false;
    this.workletNode?.port.postMessage({ type: "set-recording", recording: false });
    if (this.recordedChunks.length === 0 || !this.ctx) {
      return null;
    }
    const merged = concatFloat32(this.recordedChunks);
    this.recordedChunks = [];
    if (merged.length === 0) return null;
    const blob = encodeWav(merged, this.ctx.sampleRate);
    return { blob, durationSec: merged.length / this.ctx.sampleRate };
  }

  async start(opts: {
    mode: EngineMode;
    source: AudioSourceKind;
    deviceId?: string;
    echoCancellation?: boolean;
    noiseSuppression?: boolean;
    autoPitch?: AutoPitchConfig;
    onnxLiveConvert?: OnnxLiveConvertFn;
    onnxLiveHop16k?: number;
    serverConvert?: ServerConvertFn;
    monitorEnabled: boolean;
    monitorVolume: number;
  }): Promise<void> {
    await this.stop();

    this.currentMode = opts.mode;
    this.currentSource = opts.source;
    this.monitorEnabled = opts.monitorEnabled;
    this.monitorVolume = clamp(opts.monitorVolume, 0, 1.5);
    this.onnxLiveConvertFn = opts.onnxLiveConvert ?? null;
    this.onnxLiveHop16k = opts.onnxLiveHop16k ?? 11520;
    this.serverConvertFn = opts.serverConvert ?? null;
    if (opts.autoPitch) {
      this.autoPitch = { ...opts.autoPitch };
    }
    this.pitchHistoryHz = [];

    if (!this.ctx || this.ctx.state === "closed") {
      this.ctx = new AudioContext({ latencyHint: "interactive" });
    }
    if (this.ctx.state === "suspended") {
      await this.ctx.resume();
    }
    const ctx = this.ctx;

    this.inputAnalyser = ctx.createAnalyser();
    this.inputAnalyser.fftSize = 2048;
    this.outputAnalyser = ctx.createAnalyser();
    this.outputAnalyser.fftSize = 1024;

    this.monitorGainNode = ctx.createGain();
    this.monitorGainNode.gain.value = this.monitorEnabled ? this.monitorVolume : 0;

    if (typeof ctx.createMediaStreamDestination === "function") {
      this.streamDestNode = ctx.createMediaStreamDestination();
    }

    if (this.currentSource === "mic") {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Microphone capture requires HTTPS or localhost.");
      }
      this.micStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          deviceId: opts.deviceId ? { exact: opts.deviceId } : undefined,
          echoCancellation: opts.echoCancellation ?? true,
          noiseSuppression: opts.noiseSuppression ?? false,
          autoGainControl: false,
          channelCount: 1,
        },
      });
      this.sourceNode = ctx.createMediaStreamSource(this.micStream);
    } else if (this.currentSource === "file") {
      if (!this.uploadedBuffer) {
        throw new Error("Please select an audio file first.");
      }
      const src = ctx.createBufferSource();
      src.buffer = this.uploadedBuffer;
      src.loop = true;
      src.onended = () => this.onFileEnded?.();
      this.fileSourceNode = src;
      this.sourceNode = src;
    } else {
      if (!this.cachedSampleBuffer || this.cachedSampleBuffer.sampleRate !== ctx.sampleRate) {
        this.cachedSampleBuffer = generateSynthesizedVocalSample(ctx.sampleRate);
      }
      const src = ctx.createBufferSource();
      src.buffer = this.cachedSampleBuffer;
      src.loop = true;
      this.fileSourceNode = src;
      this.sourceNode = src;
    }

    this.sourceNode.connect(this.inputAnalyser);

    if (this.currentMode === "onnx" && this.onnxLiveConvertFn) {
      await this.setupOnnxLiveStreamGraph(ctx);
    } else if (this.currentMode === "server" && this.serverConvertFn) {
      await this.setupServerBridgeGraph(ctx);
    } else {
      await this.setupBrowserDspGraph(ctx);
    }

    this.fileSourceNode?.start();
    this.startPitchTrackerLoop(ctx);

    const baseLatency = ((ctx.baseLatency ?? 0.01) + (ctx.outputLatency ?? 0.01)) * 1000;
    this.telemetry = {
      ...this.telemetry,
      running: true,
      sampleRate: ctx.sampleRate,
      latencyMs: Math.round(
        baseLatency + (this.currentMode === "onnx" ? 720 : this.currentMode === "server" ? 85 : 36),
      ),
    };
    this.recomputeEffectivePitch();
    this.emitTelemetry();
  }

  private startPitchTrackerLoop(ctx: AudioContext): void {
    this.stopPitchTrackerLoop();
    if (typeof window === "undefined") return;
    this.pitchFrameBuf = new Float32Array(new ArrayBuffer(2048 * 4));
    this.outMeterBuf = new Float32Array(new ArrayBuffer(1024 * 4));

    this.pitchTrackerTimer = window.setInterval(() => {
      if (!this.inputAnalyser || !this.pitchFrameBuf) return;
      this.inputAnalyser.getFloatTimeDomainData(this.pitchFrameBuf);
      const detected = detectVocalFundamentalHz(this.pitchFrameBuf, ctx.sampleRate);
      if (detected !== null) {
        this.pitchHistoryHz.push(detected);
        if (this.pitchHistoryHz.length > 11) {
          this.pitchHistoryHz.shift();
        }
        const sorted = [...this.pitchHistoryHz].sort((a, b) => a - b);
        const median = sorted[Math.floor(sorted.length * 0.5)] ?? detected;
        const prev = this.telemetry.detectedF0Hz ?? null;
        const smoothed = prev !== null ? prev * 0.6 + median * 0.4 : median;
        this.telemetry.detectedF0Hz = Math.round(smoothed * 10) / 10;
        if (this.currentMode === "browser" && this.autoPitch.profile !== "manual") {
          this.recomputeEffectivePitch();
        }
      }

      if (this.currentMode === "onnx" && this.outputAnalyser && this.outMeterBuf) {
        this.outputAnalyser.getFloatTimeDomainData(this.outMeterBuf);
        let peak = 0;
        for (let i = 0; i < this.outMeterBuf.length; i++) {
          const a = Math.abs(this.outMeterBuf[i] ?? 0);
          if (a > peak) peak = a;
        }
        this.telemetry.outPeak = peak;
      }

      this.emitTelemetry();
    }, 68);
  }

  private stopPitchTrackerLoop(): void {
    if (this.pitchTrackerTimer !== null && typeof window !== "undefined") {
      window.clearInterval(this.pitchTrackerTimer);
      this.pitchTrackerTimer = null;
    }
  }

  private async setupBrowserDspGraph(ctx: AudioContext): Promise<void> {
    if (!this.sourceNode || !this.outputAnalyser || !this.monitorGainNode) return;

    const hpf = ctx.createBiquadFilter();
    hpf.type = "highpass";
    hpf.frequency.value = this.params.bypass ? 10 : clamp(this.params.highpassHz, 20, 400);
    this.hpfNode = hpf;

    // Anti-chipmunk inverse vocal-tract formant compensation EQ
    const formantBody = ctx.createBiquadFilter();
    formantBody.type = "peaking";
    formantBody.frequency.value = 520;
    formantBody.Q.value = 0.85;
    this.formantBodyNode = formantBody;

    const formantMid = ctx.createBiquadFilter();
    formantMid.type = "peaking";
    formantMid.frequency.value = 1180;
    formantMid.Q.value = 0.9;
    this.formantMidNode = formantMid;

    const deChipmunk = ctx.createBiquadFilter();
    deChipmunk.type = "peaking";
    deChipmunk.frequency.value = 3150;
    deChipmunk.Q.value = 1.15;
    this.deChipmunkNode = deChipmunk;

    const presence = ctx.createBiquadFilter();
    presence.type = "highshelf";
    presence.frequency.value = 6200;
    const formantLow = ctx.createBiquadFilter();
    formantLow.type = "lowshelf";
    formantLow.frequency.value = clamp(300 + this.params.formantShift * 22, 160, 480);
    formantLow.gain.value = this.params.bypass ? 0 : -this.params.formantShift * 1.35;
    this.formantLowNode = formantLow;

    const formantMid = ctx.createBiquadFilter();
    formantMid.type = "peaking";
    formantMid.frequency.value = clamp(1550 + this.params.formantShift * 145, 900, 2600);
    formantMid.Q.value = 1.2;
    formantMid.gain.value = this.params.bypass ? 0 : this.params.formantShift * 0.85;
    this.formantMidNode = formantMid;

    const formantHigh = ctx.createBiquadFilter();
    formantHigh.type = "peaking";
    formantHigh.frequency.value = clamp(2850 + this.params.formantShift * 185, 1900, 4400);
    formantHigh.Q.value = 1.3;
    formantHigh.gain.value = this.params.bypass ? 0 : this.params.formantShift * 1.05;
    this.formantHighNode = formantHigh;

    const presence = ctx.createBiquadFilter();
    presence.type = "highshelf";
    presence.frequency.value = 6000;
    presence.gain.value = this.params.bypass ? 0 : this.params.presenceDb;
    this.presenceNode = presence;

    const comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -18;
    comp.knee.value = 12;
    comp.ratio.value = 2.6;
    comp.attack.value = 0.006;
    comp.release.value = 0.12;
    this.compNode = comp;

    let processorNode: AudioNode | null = null;
    if (typeof ctx.audioWorklet !== "undefined") {
      try {
        if (this.workletLoadedCtx !== ctx) {
          const moduleUrl = createWorkletModuleUrl();
          try {
            await ctx.audioWorklet.addModule(moduleUrl);
            this.workletLoadedCtx = ctx;
          } finally {
            URL.revokeObjectURL(moduleUrl);
          }
        }
        const worklet = new AudioWorkletNode(ctx, WORKLET_PROCESSOR_NAME, {
          numberOfInputs: 1,
          numberOfOutputs: 1,
          outputChannelCount: [1],
        });
        worklet.port.onmessage = (ev: MessageEvent) => {
          if (ev.data?.type === "meters") {
            this.telemetry.inPeak = ev.data.inPeak ?? 0;
            this.telemetry.outPeak = ev.data.outPeak ?? 0;
            this.emitTelemetry();
          } else if (ev.data?.type === "record-chunk" && this.recording && ev.data.samples instanceof ArrayBuffer) {
            this.recordedChunks.push(new Float32Array(ev.data.samples));
          }
        };
        worklet.port.postMessage({ type: "set-recording", recording: this.recording });
        this.workletNode = worklet;
        processorNode = worklet;
        this.telemetry.engineKind = "AudioWorklet";
        this.updateParams(this.params);
      } catch (workletErr) {
        console.warn("VoiceEngine: AudioWorklet unavailable, falling back to ScriptProcessor:", workletErr);
        processorNode = null;
      }
    }

    if (!processorNode) {
      const block = ctx.createScriptProcessor(2048, 1, 1);
      const proc = new VoiceProcessor(ctx.sampleRate);
      this.fallbackProc = proc;
      block.onaudioprocess = (ev) => {
        const inp = ev.inputBuffer.getChannelData(0);
        const out = ev.outputBuffer.getChannelData(0);
        const effectiveParams: DSPParams = {
          ...this.params,
          semitones: this.telemetry.effectiveSemitones ?? this.params.semitones,
        };
        const { inPeak, outPeak } = proc.processBlock(inp, out, effectiveParams);
        if (this.recording) {
          this.recordedChunks.push(out.slice());
        }
        this.telemetry.inPeak = inPeak;
        this.telemetry.outPeak = outPeak;
        this.emitTelemetry();
      };
      this.scriptNode = block;
      processorNode = block;
      this.telemetry.engineKind = "ScriptProcessor";
      this.updateParams(this.params);
    }

    this.sourceNode.connect(hpf);
    hpf.connect(processorNode);
    processorNode.connect(formantBody);
    formantBody.connect(formantMid);
    formantMid.connect(deChipmunk);
    deChipmunk.connect(presence);
    processorNode.connect(formantLow);
    formantLow.connect(formantMid);
    formantMid.connect(formantHigh);
    formantHigh.connect(presence);
    presence.connect(comp);
    comp.connect(this.outputAnalyser);
    this.outputAnalyser.connect(this.monitorGainNode);
    this.monitorGainNode.connect(ctx.destination);
    if (this.streamDestNode) {
      this.outputAnalyser.connect(this.streamDestNode);
    }
  }

  /**
   * Real-time streaming Neural ONNX RVC v2 voice conversion!
   * Captures rolling 16 kHz speech hops with 160 ms left context, runs ContentVec + RVC v2 ONNX
   * with automatic Male/Female speaker-to-character pitch transposition, and schedules seamless
   * equal-power crossfaded audio chunks directly into outputAnalyser + headphones + VTuber lip-sync.
   */
  private async setupOnnxLiveStreamGraph(ctx: AudioContext): Promise<void> {
    if (!this.sourceNode || !this.outputAnalyser || !this.monitorGainNode || !this.onnxLiveConvertFn) return;

    this.telemetry.engineKind = "Neural ONNX Live";
    this.telemetry.serverRttMs = null;
    this.onnxInFlight = false;
    this.onnxNextPlayTime = 0;
    this.onnxPrevTail = null;
    this.onnxActiveSources.clear();

    const convertFn = this.onnxLiveConvertFn;
    const playbackBus = ctx.createGain();
    playbackBus.gain.value = 1;
    this.onnxPlaybackBus = playbackBus;

    playbackBus.connect(this.outputAnalyser);
    this.outputAnalyser.connect(this.monitorGainNode);
    this.monitorGainNode.connect(ctx.destination);
    if (this.streamDestNode) {
      this.outputAnalyser.connect(this.streamDestNode);
    }

    const CONTEXT_16K = 2560; // 160 ms left context (8 ContentVec frames)
    const HOP_16K = clamp(Math.round(this.onnxLiveHop16k / 320) * 320, 6400, 19200);
    const contextRing = new Float32Array(CONTEXT_16K);
    let pending16k = new Float32Array(0);

    const capture = ctx.createScriptProcessor(2048, 1, 1);
    this.onnxCaptureNode = capture;

    capture.onaudioprocess = (ev) => {
      const inp = ev.inputBuffer.getChannelData(0);
      const silentOut = ev.outputBuffer.getChannelData(0);
      silentOut.fill(0);

      let inPeak = 0;
      const inGain = clamp(this.params.inputGain, 0, 3);
      const gained = new Float32Array(inp.length);
      for (let i = 0; i < inp.length; i++) {
        const s = clamp((inp[i] ?? 0) * inGain, -1, 1);
        gained[i] = s;
        const a = Math.abs(s);
        if (a > inPeak) inPeak = a;
      }
      this.telemetry.inPeak = inPeak;

      if (this.params.bypass) {
        if (this.onnxPlaybackBus && this.ctx) {
          const buf = ctx.createBuffer(1, gained.length, ctx.sampleRate);
          buf.getChannelData(0).set(gained);
          const src = ctx.createBufferSource();
          src.buffer = buf;
          src.connect(this.onnxPlaybackBus);
          src.start();
        }
        return;
      }

      const chunk16k = resampleFloat32(gained, ctx.sampleRate, 16000);
      const combined = new Float32Array(pending16k.length + chunk16k.length);
      combined.set(pending16k, 0);
      combined.set(chunk16k, pending16k.length);
      pending16k = combined;

      if (pending16k.length > HOP_16K * 2) {
        pending16k = pending16k.slice(pending16k.length - HOP_16K);
      }

      if (pending16k.length >= HOP_16K && !this.onnxInFlight) {
        const hop = pending16k.slice(0, HOP_16K);
        pending16k = pending16k.slice(HOP_16K);

        let hopRmsSq = 0;
        let hopPeak = 0;
        for (let i = 0; i < hop.length; i++) {
          const v = hop[i] ?? 0;
          hopRmsSq += v * v;
          const av = Math.abs(v);
          if (av > hopPeak) hopPeak = av;
        }
        const hopRms = Math.sqrt(hopRmsSq / Math.max(1, hop.length));
        const gateLinear = this.params.gateThresholdDb <= -79 ? 0 : dbToLinear(this.params.gateThresholdDb);

        const inferenceWindow = new Float32Array(CONTEXT_16K + HOP_16K);
        inferenceWindow.set(contextRing, 0);
        inferenceWindow.set(hop, CONTEXT_16K);
        contextRing.set(hop.subarray(HOP_16K - CONTEXT_16K));

        if (hopRms < Math.max(0.003, gateLinear * 0.85) && hopPeak < 0.015) {
          this.onnxPrevTail = null;
          return;
        }

        this.onnxInFlight = true;
        const t0 = performance.now();
        void convertFn(inferenceWindow, 16000)
          .then((res) => {
            if (!this.onnxPlaybackBus || !this.ctx) return;
            const elapsedMs = Math.round(performance.now() - t0);
            this.telemetry.serverRttMs = elapsedMs;
            if (res.detectedMedianHz !== null) {
              this.telemetry.detectedF0Hz = Math.round(res.detectedMedianHz * 10) / 10;
            }
            this.telemetry.effectiveSemitones = res.appliedSemitones;

            const outSr = res.sampleRate;
            const trimSamples = Math.min(
              Math.floor(res.audio.length * 0.35),
              Math.round((CONTEXT_16K / 16000) * outSr),
            );
            const rawFresh = res.audio.subarray(trimSamples);
            if (rawFresh.length < 64) return;

            const outGain = clamp(this.params.outputGain, 0, 3);
            const fadeLen = Math.min(Math.round(0.026 * outSr), Math.floor(rawFresh.length / 4));
            const playLen = rawFresh.length - fadeLen;
            if (playLen < 32) return;

            const shaped = new Float32Array(playLen);
            for (let i = 0; i < playLen; i++) {
              shaped[i] = clamp((rawFresh[i] ?? 0) * outGain, -1, 1);
            }

            if (this.onnxPrevTail && this.onnxPrevTail.length === fadeLen) {
              for (let i = 0; i < fadeLen; i++) {
                const phase = (i / fadeLen) * Math.PI * 0.5;
                const wIn = Math.sin(phase);
                const wPrev = Math.cos(phase);
                shaped[i] = clamp((shaped[i] ?? 0) * wIn + (this.onnxPrevTail[i] ?? 0) * wPrev, -1, 1);
              }
            } else {
              const shortIn = Math.min(fadeLen, 256);
              for (let i = 0; i < shortIn; i++) {
                shaped[i] = (shaped[i] ?? 0) * (i / shortIn);
              }
            }

            const nextTail = new Float32Array(fadeLen);
            for (let i = 0; i < fadeLen; i++) {
              nextTail[i] = clamp((rawFresh[playLen + i] ?? 0) * outGain, -1, 1);
            }
            this.onnxPrevTail = nextTail;

            if (this.recording) {
              const recAtCtx = resampleFloat32(shaped, outSr, ctx.sampleRate);
              this.recordedChunks.push(recAtCtx);
            }

            const audioBuf = ctx.createBuffer(1, shaped.length, outSr);
            audioBuf.getChannelData(0).set(shaped);
            const src = ctx.createBufferSource();
            src.buffer = audioBuf;
            src.connect(this.onnxPlaybackBus);
            this.onnxActiveSources.add(src);
            src.onended = () => {
              this.onnxActiveSources.delete(src);
              try {
                src.disconnect();
              } catch {
                // ignore
              }
            };

            const now = ctx.currentTime;
            const startAt = Math.max(now + 0.03, this.onnxNextPlayTime);
            src.start(startAt);
            this.onnxNextPlayTime = startAt + audioBuf.duration;
          })
          .catch((err) => {
            console.warn("Neural ONNX live chunk skipped:", err);
          })
          .finally(() => {
            this.onnxInFlight = false;
            this.emitTelemetry();
          });
      }
    };

    const zeroSink = ctx.createGain();
    zeroSink.gain.value = 0;
    this.onnxZeroSink = zeroSink;
    this.sourceNode.connect(capture);
    capture.connect(zeroSink);
    zeroSink.connect(ctx.destination);
  }

  private async setupServerBridgeGraph(ctx: AudioContext): Promise<void> {
    if (!this.sourceNode || !this.outputAnalyser || !this.monitorGainNode || !this.serverConvertFn) return;

    this.telemetry.engineKind = "AI Server Bridge";
    this.serverQueue = [];
    this.serverInFlight = false;
    this.serverRttMs = null;

    const proc = ctx.createScriptProcessor(4096, 1, 1);
    this.serverBridgeNode = proc;
    const convert = this.serverConvertFn;

    proc.onaudioprocess = (ev) => {
      const inp = ev.inputBuffer.getChannelData(0);
      const out = ev.outputBuffer.getChannelData(0);

      let inPeak = 0;
      for (let i = 0; i < inp.length; i++) {
        const a = Math.abs(inp[i] ?? 0);
        if (a > inPeak) inPeak = a;
      }

      if (this.params.bypass) {
        out.set(inp);
      } else {
        const queued = this.serverQueue.shift();
        if (queued) {
          out.set(queued.subarray(0, out.length));
          if (queued.length < out.length) out.fill(0, queued.length);
        } else {
          out.fill(0);
        }
      }

      let outPeak = 0;
      for (let i = 0; i < out.length; i++) {
        const a = Math.abs(out[i] ?? 0);
        if (a > outPeak) outPeak = a;
      }
      if (this.recording) {
        this.recordedChunks.push(out.slice());
      }
      this.telemetry.inPeak = inPeak;
      this.telemetry.outPeak = outPeak;
      this.telemetry.serverRttMs = this.serverRttMs;
      this.emitTelemetry();

      if (!this.params.bypass && !this.serverInFlight && this.serverQueue.length < 3) {
        this.serverInFlight = true;
        const scaled = new Float32Array(inp.length);
        const gain = clamp(this.params.inputGain, 0, 3);
        for (let i = 0; i < inp.length; i++) scaled[i] = (inp[i] ?? 0) * gain;
        const at48k = resampleFloat32(scaled, ctx.sampleRate, 48000);
        const pcm16 = float32ToInt16(at48k);
        void convert(pcm16.buffer as ArrayBuffer)
          .then(({ output, rttMs }) => {
            this.serverRttMs = rttMs;
            const i16 = new Int16Array(output);
            const f32 = int16ToFloat32(i16);
            const atCtxRate = resampleFloat32(f32, 48000, ctx.sampleRate);
            const outGain = clamp(this.params.outputGain, 0, 3);
            for (let i = 0; i < atCtxRate.length; i++) {
              atCtxRate[i] = clamp((atCtxRate[i] ?? 0) * outGain, -1, 1);
            }
            this.serverQueue.push(atCtxRate);
            if (this.serverQueue.length > 4) this.serverQueue.shift();
          })
          .catch(() => {
            // Transient server drop leaves buffer underrun silent cleanly
          })
          .finally(() => {
            this.serverInFlight = false;
          });
      }
    };

    this.sourceNode.connect(proc);
    proc.connect(this.outputAnalyser);
    this.outputAnalyser.connect(this.monitorAnalyserFallback(ctx));
    this.outputAnalyser.connect(this.monitorGainNode);
    this.monitorGainNode.connect(ctx.destination);
    if (this.streamDestNode) {
      this.outputAnalyser.connect(this.streamDestNode);
    }
  }

  private monitorAnalyserFallback(ctx: AudioContext): GainNode {
    const g = ctx.createGain();
    g.gain.value = 0;
    g.connect(ctx.destination);
    return g;
  }

  async stop(): Promise<void> {
    this.stopPitchTrackerLoop();
    this.stopConvertedClip();

    for (const src of this.onnxActiveSources) {
      try {
        src.stop();
      } catch {
        // ignore
      }
      try {
        src.disconnect();
      } catch {
        // ignore
      }
    }
    this.onnxActiveSources.clear();
    this.onnxCaptureNode?.disconnect();
    this.onnxCaptureNode = null;
    this.onnxPlaybackBus?.disconnect();
    this.onnxPlaybackBus = null;
    this.onnxZeroSink?.disconnect();
    this.onnxZeroSink = null;
    this.onnxInFlight = false;
    this.onnxPrevTail = null;

    this.fileSourceNode?.stop();
    this.fileSourceNode?.disconnect();
    this.fileSourceNode = null;

    this.sourceNode?.disconnect();
    this.sourceNode = null;

    if (this.micStream) {
      for (const track of this.micStream.getTracks()) track.stop();
      this.micStream = null;
    }

    this.workletNode?.disconnect();
    this.workletNode = null;
    this.scriptNode?.disconnect();
    this.scriptNode = null;
    this.serverBridgeNode?.disconnect();
    this.serverBridgeNode = null;
    this.fallbackProc?.reset();
    this.fallbackProc = null;

    this.hpfNode?.disconnect();
    this.hpfNode = null;
    this.formantBodyNode?.disconnect();
    this.formantBodyNode = null;
    this.formantMidNode?.disconnect();
    this.formantMidNode = null;
    this.deChipmunkNode?.disconnect();
    this.deChipmunkNode = null;
    this.formantLowNode?.disconnect();
    this.formantLowNode = null;
    this.formantMidNode?.disconnect();
    this.formantMidNode = null;
    this.formantHighNode?.disconnect();
    this.formantHighNode = null;
    this.presenceNode?.disconnect();
    this.presenceNode = null;
    this.compNode?.disconnect();
    this.compNode = null;
    this.inputAnalyser?.disconnect();
    this.inputAnalyser = null;
    this.outputAnalyser?.disconnect();
    this.outputAnalyser = null;
    this.monitorGainNode?.disconnect();
    this.monitorGainNode = null;
    this.streamDestNode?.disconnect();
    this.streamDestNode = null;

    this.telemetry = {
      ...this.telemetry,
      running: false,
      inPeak: 0,
      outPeak: 0,
      serverRttMs: null,
      engineKind: "Idle",
    };
    this.emitTelemetry();
  }

  async dispose(): Promise<void> {
    await this.stop();
    if (this.ctx && this.ctx.state !== "closed") {
      await this.ctx.close();
      this.ctx = null;
      this.workletLoadedCtx = null;
    }
  }

  private emitTelemetry(): void {
    this.onTelemetry?.({ ...this.telemetry });
  }
}
