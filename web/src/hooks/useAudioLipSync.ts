import { useCallback, useEffect, useRef, useState } from 'react';
import { computeAudioMouthEnvelope } from '../utils/trackingFilters';

export interface ExternalLipSyncSource {
  active: boolean;
  analyser: AnalyserNode | null;
  stream: MediaStream | null;
  label: string;
}

export interface AudioLipSyncState {
  enabled: boolean;
  usingExternal: boolean;
  sourceLabel: string;
  level: number;
  sensitivity: number;
  noiseGate: number;
  error: string | null;
  levelRef: React.MutableRefObject<number>;
  streamRef: React.MutableRefObject<MediaStream | null>;
  recordingStreamRef: React.MutableRefObject<MediaStream | null>;
  start: () => Promise<void>;
  stop: () => void;
  toggle: () => void;
  setSensitivity: (value: number) => void;
  setNoiseGate: (value: number) => void;
}

/**
 * Real-time lip-sync powered by the Web Audio API AnalyserNode.
 *
 * Automatically prioritizes an active external audio source (e.g. KageVox's
 * converted VoiceChanger DSP / Neural ONNX / AI Server output) when provided,
 * falling back to direct microphone capture when toggled on standalone.
 * Drives `levelRef` at display refresh rate for zero-jank rendering and syncs
 * throttled VU bar updates to React state.
 */
export function useAudioLipSync(externalSource?: ExternalLipSyncSource): AudioLipSyncState {
  const [micEnabled, setMicEnabled] = useState(false);
  const [level, setLevel] = useState(0);
  const [sensitivity, setSensitivityState] = useState(2.2);
  const [noiseGate, setNoiseGateState] = useState(0.02);
  const [error, setError] = useState<string | null>(null);

  const levelRef = useRef(0);
  const streamRef = useRef<MediaStream | null>(null);
  const recordingStreamRef = useRef<MediaStream | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);
  const micAnalyserRef = useRef<AnalyserNode | null>(null);
  const rafRef = useRef(0);
  const sensitivityRef = useRef(sensitivity);
  const noiseGateRef = useRef(noiseGate);

  const externalActive = Boolean(externalSource?.active && externalSource.analyser);
  const externalAnalyser = externalActive ? (externalSource?.analyser ?? null) : null;
  const externalStream = externalActive ? (externalSource?.stream ?? null) : null;
  const externalLabel = externalActive ? (externalSource?.label ?? 'Converted Voice') : '';

  const setSensitivity = useCallback((value: number) => {
    const clamped = Math.max(0.5, Math.min(8, value));
    sensitivityRef.current = clamped;
    setSensitivityState(clamped);
  }, []);

  const setNoiseGate = useCallback((value: number) => {
    const clamped = Math.max(0, Math.min(0.2, value));
    noiseGateRef.current = clamped;
    setNoiseGateState(clamped);
  }, []);

  const stop = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (ctxRef.current) {
      void ctxRef.current.close().catch(() => {});
      ctxRef.current = null;
    }
    micAnalyserRef.current = null;
    setMicEnabled(false);
  }, []);

  const start = useCallback(async () => {
    stop();
    setError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Microphone API unavailable in this browser context.');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: false,
        },
      });
      const AudioCtx = window.AudioContext;
      const audioCtx = new AudioCtx();
      if (audioCtx.state === 'suspended') {
        await audioCtx.resume();
      }
      const source = audioCtx.createMediaStreamSource(stream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 512;
      analyser.smoothingTimeConstant = 0.2;
      source.connect(analyser);

      streamRef.current = stream;
      ctxRef.current = audioCtx;
      micAnalyserRef.current = analyser;
      setMicEnabled(true);
    } catch (err) {
      stop();
      const msg =
        err instanceof DOMException && err.name === 'NotAllowedError'
          ? 'Microphone permission denied.'
          : err instanceof Error
            ? err.message
            : String(err);
      setError(msg);
    }
  }, [stop]);

  const toggle = useCallback(() => {
    if (micEnabled) {
      stop();
    } else {
      void start();
    }
  }, [micEnabled, start, stop]);

  // Keep recordingStreamRef synced with whichever audio source is actively driving lip-sync.
  useEffect(() => {
    recordingStreamRef.current = externalActive ? externalStream : streamRef.current;
  }, [externalActive, externalStream, micEnabled]);

  // Single display-rate envelope sampler for either external VoiceChanger output or standalone mic.
  useEffect(() => {
    const activeAnalyser = externalActive ? externalAnalyser : micEnabled ? micAnalyserRef.current : null;
    if (!activeAnalyser) {
      if (rafRef.current) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = 0;
      }
      levelRef.current = 0;
      setLevel(0);
      return;
    }

    const buffer = new Float32Array(activeAnalyser.fftSize);
    let lastUiSync = 0;
    let cancelled = false;

    const sample = () => {
      if (cancelled) return;
      activeAnalyser.getFloatTimeDomainData(buffer);
      const { mouth } = computeAudioMouthEnvelope(
        buffer,
        levelRef.current,
        sensitivityRef.current,
        noiseGateRef.current,
      );
      levelRef.current = mouth;
      const now = performance.now();
      if (now - lastUiSync > 60) {
        lastUiSync = now;
        setLevel(mouth);
      }
      rafRef.current = requestAnimationFrame(sample);
    };

    rafRef.current = requestAnimationFrame(sample);
    return () => {
      cancelled = true;
      if (rafRef.current) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = 0;
      }
    };
  }, [externalActive, externalAnalyser, micEnabled]);

  useEffect(() => {
    return () => stop();
  }, [stop]);

  const enabled = externalActive || micEnabled;
  const sourceLabel = externalActive ? externalLabel : micEnabled ? 'Direct Mic' : 'Off';

  return {
    enabled,
    usingExternal: externalActive,
    sourceLabel,
    level,
    sensitivity,
    noiseGate,
    error,
    levelRef,
    streamRef,
    recordingStreamRef,
    start,
    stop,
    toggle,
    setSensitivity,
    setNoiseGate,
  };
}
