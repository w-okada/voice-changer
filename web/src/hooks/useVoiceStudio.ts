import { ChangeEvent, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  CURATED_AI_MODELS,
  SampleModelEntry,
  ServerHealth,
  ServerInfo,
  SoundboardStatus,
  VCServerClient,
  VoicePresetMap,
  normalizeServerUrl,
} from '../api/vcServerClient';
import {
  DEFAULT_DSP_PARAMS,
  DSPParams,
  InputVoiceProfile,
  VOICE_PRESETS,
  computeAutoPitchSemitones,
  linearToDb,
} from '../audio/dspCore';
import {
  BROWSER_ONNX_MODELS,
  BrowserOnnxRvcEngine,
  CONTENTVEC_ONNX_URL,
  CREPE_TINY_ONNX_URL,
  OnnxVoiceModel,
  PitchMethod,
} from '../audio/onnxRvcEngine';
import {
  AudioSourceKind,
  BrowserVoiceEngine,
  EngineMode,
  TelemetrySnapshot,
  convertBufferViaServer,
  extractMonoFloat32,
} from '../audio/voiceEngine';
import { concatFloat32, encodeWav, renderOfflineDsp } from '../audio/wavEncoder';
import type { CharacterPersona } from '../studio/characterPersonas';

export const formatDb = (peak: number): string => {
  if (peak < 0.0005) return '-inf dB';
  return `${Math.round(linearToDb(peak))} dB`;
};

export const meterPercent = (peak: number): number => {
  if (peak <= 0.0001) return 0;
  const db = linearToDb(peak);
  return Math.max(0, Math.min(100, ((db + 60) / 60) * 100));
};

export interface UseVoiceStudioOptions {
  /** Initial paired ONNX model ID (e.g. from URL ?avatar=gojo). */
  initialOnnxModelId?: string;
  initialOnnxTune?: number;
  initialDspPresetId?: string;
  initialServerSampleId?: string;
  /** Whether Low-End PC / Eco hardware budget is active. */
  lowSpecMode?: boolean;
  onnxLowMemory?: boolean;
  onnxLiveHop16k?: number;
  /** Called right before KageVox opens the microphone so standalone mic lip-sync can yield cleanly. */
  onBeforeMicStart?: () => void;
  /** Called when the user explicitly chooses an ONNX voice model (so linked Avatar can follow). */
  onOnnxModelSelected?: (modelId: string) => void;
  /** Called when the user explicitly clicks a Live DSP preset (so linked Avatar & ONNX voice can follow). */
  onDspPresetSelected?: (presetId: string) => void;
}

export interface ModelVoiceBinding {
  dspPresetId: string;
  onnxModelId: string;
  pitch: number;
  serverSampleId?: string;
  displayName?: string;
}

export function useVoiceStudio(options?: UseVoiceStudioOptions) {
  const lowSpecMode = Boolean(options?.lowSpecMode);
  const onnxLowMemory = Boolean(options?.onnxLowMemory ?? lowSpecMode);
  const onnxLiveHop16k = options?.onnxLiveHop16k ?? (lowSpecMode ? 14400 : 11520);

  const onBeforeMicStartRef = useRef(options?.onBeforeMicStart);
  const onOnnxModelSelectedRef = useRef(options?.onOnnxModelSelected);
  const onDspPresetSelectedRef = useRef(options?.onDspPresetSelected);
  useEffect(() => {
    onBeforeMicStartRef.current = options?.onBeforeMicStart;
    onOnnxModelSelectedRef.current = options?.onOnnxModelSelected;
    onDspPresetSelectedRef.current = options?.onDspPresetSelected;
  }, [options?.onBeforeMicStart, options?.onOnnxModelSelected, options?.onDspPresetSelected]);

  const initialPreset =
    VOICE_PRESETS.find((p) => p.id === options?.initialDspPresetId) ??
    VOICE_PRESETS.find((p) => p.id === 'yae-miko-dsp') ??
    VOICE_PRESETS[0];

  const [mode, setModeState] = useState<EngineMode>(lowSpecMode ? 'browser' : 'onnx');
  const [source, setSource] = useState<AudioSourceKind>('mic');
  const [params, setParams] = useState<DSPParams>(initialPreset?.params ?? DEFAULT_DSP_PARAMS);
  const [activePresetId, setActivePresetId] = useState<string>(
    initialPreset?.id ?? 'yae-miko-dsp',
  );
  const [presetQuery, setPresetQuery] = useState<string>('');
  const [inputVoiceProfile, setInputVoiceProfile] = useState<InputVoiceProfile>('auto');
  const [finePitchOffsetSt, setFinePitchOffsetSt] = useState<number>(0);
  const [personaTargetF0Hz, setPersonaTargetF0Hz] = useState<number | null>(
    initialPreset?.targetF0Hz ?? 215,
  );
  const [personaVoiceName, setPersonaVoiceName] = useState<string>(
    initialPreset?.name ?? 'Yae Miko',
  );
  const [activeServerSampleId, setActiveServerSampleId] = useState<string | null>(
    options?.initialServerSampleId ?? 'YaeMiko_RVC',
  );
  const isWindowsBundledRuntime = useMemo(() => {
    if (typeof window === 'undefined') return false;
    return (
      window.location.port === '18888' ||
      window.location.pathname.startsWith('/studio')
    );
  }, []);

  const [monitorEnabled, setMonitorEnabled] = useState<boolean>(true);
  const [monitorVolume, setMonitorVolume] = useState<number>(1.0);
  const [echoCancellation, setEchoCancellation] = useState<boolean>(true);
  const [noiseSuppression, setNoiseSuppression] = useState<boolean>(false);

  const [mics, setMics] = useState<MediaDeviceInfo[]>([]);
  const [selectedMicId, setSelectedMicId] = useState<string>('');
  const [uploadedName, setUploadedName] = useState<string>('');
  const [uploadedDuration, setUploadedDuration] = useState<number>(0);

  const [telemetry, setTelemetry] = useState<TelemetrySnapshot>({
    running: false,
    inPeak: 0,
    outPeak: 0,
    sampleRate: 48000,
    latencyMs: 0,
    serverRttMs: null,
    engineKind: 'Idle',
  });

  const [recording, setRecording] = useState<boolean>(false);
  const [clipPlaying, setClipPlaying] = useState<boolean>(false);
  const [analysers, setAnalysers] = useState<{
    input: AnalyserNode | null;
    output: AnalyserNode | null;
  }>({
    input: null,
    output: null,
  });
  const [outputStream, setOutputStream] = useState<MediaStream | null>(null);
  const [recordedUrl, setRecordedUrl] = useState<string | null>(null);
  const [recordedSeconds, setRecordedSeconds] = useState<number>(0);
  const [exportedFileUrl, setExportedFileUrl] = useState<string | null>(null);
  const [exportBusy, setExportBusy] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Server Bridge State
  const [serverUrl, setServerUrl] = useState<string>(() => {
    if (
      typeof window !== 'undefined' &&
      window.location.origin.startsWith('http') &&
      (window.location.port === '18888' || window.location.pathname.startsWith('/studio'))
    ) {
      return window.location.origin;
    }
    return 'http://127.0.0.1:18888';
  });
  const [accessToken, setAccessToken] = useState<string>('');
  const [serverConnecting, setServerConnecting] = useState<boolean>(false);
  const [serverHealth, setServerHealth] = useState<ServerHealth | null>(null);
  const [serverInfo, setServerInfo] = useState<ServerInfo | null>(null);
  const [serverPresets, setServerPresets] = useState<VoicePresetMap>({});
  const [soundboardFiles, setSoundboardFiles] = useState<string[]>([]);
  const [soundboardStatus, setSoundboardStatus] = useState<SoundboardStatus | null>(null);
  const [copiedCmd, setCopiedCmd] = useState<boolean>(false);
  const [targetSlot, setTargetSlot] = useState<number>(0);
  const [busySampleId, setBusySampleId] = useState<string | null>(null);
  const [catalogQuery, setCatalogQuery] = useState<string>('');
  const [useIndexOnInstall, setUseIndexOnInstall] = useState<boolean>(true);
  const [uploadProgress, setUploadProgress] = useState<string>('');
  const [serverNote, setServerNote] = useState<string | null>(null);
  const [serverConvertBusy, setServerConvertBusy] = useState<boolean>(false);
  const [exportingOnnx, setExportingOnnx] = useState<boolean>(false);

  // Browser Neural ONNX RVC State
  const [selectedOnnxId, setSelectedOnnxId] = useState<string>(
    options?.initialOnnxModelId ?? 'TokinaShigure_o',
  );
  const [onnxCustomName, setOnnxCustomName] = useState<string>('');
  const [contentVecReady, setContentVecReady] = useState<boolean>(false);
  const [onnxVoiceReady, setOnnxVoiceReady] = useState<boolean>(false);
  const [crepeReady, setCrepeReady] = useState<boolean>(false);
  const [onnxPitchMethod, setOnnxPitchMethod] = useState<PitchMethod>('yin');
  const [onnxTune, setOnnxTune] = useState<number>(options?.initialOnnxTune ?? 10);
  const [onnxStatus, setOnnxStatus] = useState<string>(
    'Click Start Live AI Mic for real-time neural character voice, or Record Clip for studio phrase conversion (weights cache once in browser).',
  );
  const [onnxBusy, setOnnxBusy] = useState<boolean>(false);
  const [onnxResultUrl, setOnnxResultUrl] = useState<string | null>(null);
  const [onnxMicRecording, setOnnxMicRecording] = useState<boolean>(false);
  const [onnxLiveStreaming, setOnnxLiveStreaming] = useState<boolean>(false);
  const [hasOnnxClip, setHasOnnxClip] = useState<boolean>(false);

  const engineRef = useRef<BrowserVoiceEngine | null>(null);
  const onnxEngineRef = useRef<BrowserOnnxRvcEngine | null>(null);
  const onnxLastAudioRef = useRef<{ samples: Float32Array; sampleRate: number } | null>(null);
  const onnxResultUrlRef = useRef<string | null>(null);
  const onnxLiveActiveRef = useRef<boolean>(false);
  const onnxLiveStreamRef = useRef<MediaStream | null>(null);
  const onnxLiveCtxRef = useRef<AudioContext | null>(null);
  const onnxLiveProcRef = useRef<ScriptProcessorNode | null>(null);
  const onnxLiveQueueRef = useRef<Array<{ pcm: Float32Array; sampleRate: number }>>([]);
  const onnxLiveProcessingRef = useRef<boolean>(false);
  const onnxTuneRef = useRef<number>(onnxTune);
  const onnxPitchMethodRef = useRef<PitchMethod>(onnxPitchMethod);
  const selectedOnnxIdRef = useRef<string>(selectedOnnxId);
  const onnxCustomNameRef = useRef<string>(onnxCustomName);
  const serverInfoRef = useRef<ServerInfo | null>(serverInfo);
  const monitorVolumeRef = useRef<number>(monitorVolume);
  useEffect(() => {
    onnxTuneRef.current = onnxTune;
    onnxPitchMethodRef.current = onnxPitchMethod;
    selectedOnnxIdRef.current = selectedOnnxId;
    onnxCustomNameRef.current = onnxCustomName;
    serverInfoRef.current = serverInfo;
    monitorVolumeRef.current = monitorVolume;
  }, [onnxTune, onnxPitchMethod, selectedOnnxId, onnxCustomName, serverInfo, monitorVolume]);
  const mediaRecRef = useRef<MediaRecorder | null>(null);
  const mediaChunksRef = useRef<BlobPart[]>([]);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const serverClientRef = useRef<VCServerClient | null>(null);
  const recordedUrlRef = useRef<string | null>(null);
  const exportedUrlRef = useRef<string | null>(null);
  const initialParamsRef = useRef<DSPParams>(initialPreset?.params ?? DEFAULT_DSP_PARAMS);
  const runOnnxConvertRef = useRef<
    ((overrideBuffer?: AudioBuffer, autoPlayOnAvatar?: boolean) => Promise<void>) | null
  >(null);

  useEffect(() => {
    const engine = new BrowserVoiceEngine(initialParamsRef.current, {
      onTelemetry: (snap) => setTelemetry(snap),
      onClipStateChange: (playing) => {
        setClipPlaying(playing);
        if (playing && engineRef.current) {
          setAnalysers({
            input: engineRef.current.inputAnalyser,
            output: engineRef.current.outputAnalyser,
          });
          setOutputStream(engineRef.current.getOutputStream());
        }
      },
    });
    engineRef.current = engine;
    onnxEngineRef.current = new BrowserOnnxRvcEngine();
    return () => {
      if (recordedUrlRef.current) URL.revokeObjectURL(recordedUrlRef.current);
      if (exportedUrlRef.current) URL.revokeObjectURL(exportedUrlRef.current);
      if (onnxResultUrlRef.current) URL.revokeObjectURL(onnxResultUrlRef.current);
      if (mediaStreamRef.current) {
        for (const t of mediaStreamRef.current.getTracks()) t.stop();
      }
      onnxLiveActiveRef.current = false;
      onnxLiveQueueRef.current = [];
      onnxLiveProcRef.current?.disconnect();
      onnxLiveProcRef.current = null;
      if (onnxLiveStreamRef.current) {
        for (const t of onnxLiveStreamRef.current.getTracks()) t.stop();
        onnxLiveStreamRef.current = null;
      }
      if (onnxLiveCtxRef.current && onnxLiveCtxRef.current.state !== 'closed') {
        void onnxLiveCtxRef.current.close();
        onnxLiveCtxRef.current = null;
      }
      void onnxEngineRef.current?.dispose();
      void engine.dispose();
    };
  }, []);

  const refreshMics = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const audioIns = devices.filter((d) => d.kind === 'audioinput');
      setMics(audioIns);
      if (!selectedMicId && audioIns[0]?.deviceId) {
        setSelectedMicId(audioIns[0].deviceId);
      }
    } catch {
      // Permission not yet granted
    }
  }, [selectedMicId]);

  useEffect(() => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    let cancelled = false;
    navigator.mediaDevices
      .enumerateDevices()
      .then((devices) => {
        if (cancelled) return;
        const audioIns = devices.filter((d) => d.kind === 'audioinput');
        setMics(audioIns);
        if (audioIns[0]?.deviceId) {
          setSelectedMicId((prev) => prev || audioIns[0]!.deviceId);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  const stopOnnxLiveStream = useCallback(() => {
    onnxLiveActiveRef.current = false;
    onnxLiveQueueRef.current = [];
    onnxLiveProcessingRef.current = false;
    onnxLiveProcRef.current?.disconnect();
    onnxLiveProcRef.current = null;
    if (onnxLiveStreamRef.current) {
      for (const t of onnxLiveStreamRef.current.getTracks()) t.stop();
      onnxLiveStreamRef.current = null;
    }
    if (onnxLiveCtxRef.current && onnxLiveCtxRef.current.state !== 'closed') {
      void onnxLiveCtxRef.current.close();
      onnxLiveCtxRef.current = null;
    }
    setOnnxLiveStreaming(false);
    setTelemetry((prev) => ({ ...prev, inPeak: 0 }));
  }, []);

  const setMode = useCallback(
    (nextMode: EngineMode) => {
      if (onnxLiveActiveRef.current) {
        stopOnnxLiveStream();
      }
      if (telemetry.running) {
        void engineRef.current?.stop();
        setAnalysers({ input: null, output: null });
        setOutputStream(null);
      }
      setModeState(nextMode);
    },
    [stopOnnxLiveStream, telemetry.running],
  );

  const updateParams = useCallback((patch: Partial<DSPParams>, clearPreset = true) => {
    setParams((prev) => {
      const next = { ...prev, ...patch };
      engineRef.current?.updateParams(next);
      return next;
    });
    if (clearPreset) setActivePresetId('');
  }, []);

  const activeTargetF0Hz = useMemo<number | null>(() => {
    if (personaTargetF0Hz && personaTargetF0Hz > 0) return personaTargetF0Hz;
    if (mode === 'onnx') {
      return BROWSER_ONNX_MODELS.find((m) => m.id === selectedOnnxId)?.targetF0Hz ?? 215;
    }
    return VOICE_PRESETS.find((p) => p.id === activePresetId)?.targetF0Hz ?? null;
  }, [activePresetId, mode, personaTargetF0Hz, selectedOnnxId]);

  const inputProfileRef = useRef<InputVoiceProfile>(inputVoiceProfile);
  const activeTargetF0Ref = useRef<number | null>(activeTargetF0Hz);
  const finePitchOffsetRef = useRef<number>(finePitchOffsetSt);
  const onnxTuneRef = useRef<number>(onnxTune);

  useEffect(() => {
    inputProfileRef.current = inputVoiceProfile;
    activeTargetF0Ref.current = activeTargetF0Hz;
    finePitchOffsetRef.current = finePitchOffsetSt;
    onnxTuneRef.current = onnxTune;
    engineRef.current?.setAutoPitchConfig({
      profile: inputVoiceProfile,
      targetF0Hz: activeTargetF0Hz,
      fineOffsetSt: finePitchOffsetSt,
    });
  }, [activeTargetF0Hz, finePitchOffsetSt, inputVoiceProfile, onnxTune]);

  const applyPreset = useCallback((id: string) => {
    const preset = VOICE_PRESETS.find((p) => p.id === id);
    if (!preset) return;
    setActivePresetId(preset.id);
    setPersonaTargetF0Hz(preset.targetF0Hz);
    setPersonaVoiceName(preset.name);
    const next = { ...preset.params };
    setParams(next);
    engineRef.current?.updateParams(next);
    if (notify) {
      onDspPresetSelectedRef.current?.(preset.id);
    }
  }, []);

  const selectOnnxModel = useCallback((modelId: string, notify = true) => {
    const found = BROWSER_ONNX_MODELS.find((m) => m.id === modelId);
    if (!found) return;
    setOnnxCustomName('');
    setSelectedOnnxId(found.id);
    setOnnxTune(found.recommendedTune);
    setPersonaTargetF0Hz(found.targetF0Hz);
    setPersonaVoiceName(found.name.split('—')[0]?.trim() || found.name);
    setOnnxVoiceReady(false);
    if (notify) {
      onOnnxModelSelectedRef.current?.(found.id);
    }
  }, []);

  const syncServerSlotForModel = useCallback(
    (binding: { serverSampleId?: string; displayName?: string; pitch?: number }) => {
      const client = serverClientRef.current;
      const info = serverInfoRef.current;
      if (!client || !info) return;
      const slots = (info.modelSlots ?? []).filter((s) => Boolean(s.modelFile));
      const targetSample = binding.serverSampleId?.toLowerCase();
      const targetName = binding.displayName?.toLowerCase();
      const matched = slots.find((s) => {
        if (targetSample && s.sampleId?.toLowerCase() === targetSample) return true;
        if (targetName && s.name?.toLowerCase().includes(targetName)) return true;
        return false;
      });
      if (matched) {
        void (async () => {
          try {
            let updated = await client.updateSetting('modelSlotIndex', matched.slotIndex);
            if (typeof binding.pitch === 'number') {
              updated = await client.updateSetting('tran', binding.pitch);
            }
            setServerInfo(updated);
            setServerNote(
              `AI Server synced to Slot #${matched.slotIndex} (${matched.name || binding.displayName || 'Model'}).`,
            );
          } catch {
            // Non-fatal server sync error
          }
        })();
      } else if (binding.serverSampleId && binding.displayName) {
        setServerNote(
          `"${binding.displayName}" is not installed on AI Server yet — click Install on ${binding.displayName} in RVC Catalog to load its exact character voice.`,
        );
      }
    },
    [],
  );

  const applyModelVoice = useCallback(
    (binding: ModelVoiceBinding) => {
      applyPreset(binding.dspPresetId, false);
      setOnnxCustomName('');
      setSelectedOnnxId(binding.onnxModelId);
      setOnnxTune(binding.pitch);
      setOnnxVoiceReady(onnxEngineRef.current?.isRvcModelLoaded(binding.onnxModelId) ?? false);
      syncServerSlotForModel({
        serverSampleId: binding.serverSampleId,
        displayName: binding.displayName,
        pitch: binding.pitch,
      });
    },
    [applyPreset, syncServerSlotForModel],
  );

  const applyPersonaVoice = useCallback(
    (persona: CharacterPersona) => {
      const preset = VOICE_PRESETS.find((p) => p.id === persona.dspPresetId);
      if (preset) {
        setActivePresetId(preset.id);
        const next = { ...preset.params };
        setParams(next);
        engineRef.current?.updateParams(next);
      }
      setPersonaTargetF0Hz(persona.targetF0Hz);
      setPersonaVoiceName(persona.shortName);
      setActiveServerSampleId(persona.serverSampleId ?? null);
      setFinePitchOffsetSt(0);
      setOnnxCustomName('');
      setSelectedOnnxId(persona.onnxModelId);
      setOnnxTune(persona.recommendedPitch);
      setOnnxVoiceReady(false);
    },
    [],
  );

  // Hot-swap the active RVC .onnx character model seamlessly if the user switches characters while Live Neural Mic is running!
  useEffect(() => {
    if (!telemetry.running || mode !== 'onnx' || onnxCustomName) return;
    const onnxEngine = onnxEngineRef.current;
    const chosen = BROWSER_ONNX_MODELS.find((m) => m.id === selectedOnnxId);
    if (!onnxEngine || !chosen) return;
    let cancelled = false;
    void (async () => {
      try {
        setOnnxStatus(`Switching live AI voice to ${chosen.name}...`);
        await onnxEngine.ensureRvcModel(chosen.id, chosen.modelUrls ?? chosen.modelUrl, chosen.sampleRate);
        if (!cancelled) {
          setOnnxVoiceReady(true);
          setOnnxStatus(
            `Live Neural RVC active (${personaVoiceName}${activeTargetF0Hz ? ` · ${activeTargetF0Hz} Hz` : ''}) — speak into your mic!`,
          );
        }
      } catch (err) {
        if (!cancelled) {
          setErrorMsg(err instanceof Error ? err.message : String(err));
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [activeTargetF0Hz, mode, onnxCustomName, personaVoiceName, selectedOnnxId, telemetry.running]);

  const handleSourceSwitch = useCallback(
    (nextSource: AudioSourceKind) => {
      setSource(nextSource);
      const autoMonitor = nextSource !== 'mic' ? true : monitorEnabled;
      setMonitorEnabled(autoMonitor);
      const engine = engineRef.current;
      engine?.setMonitor(autoMonitor, monitorVolume);
      // If Live DSP / Server bridge is already running, smoothly hot-switch to the new source
      if (telemetry.running && engine && mode !== 'onnx') {
        if (nextSource === 'file' && !engine.getUploadedBuffer()) return;
        setErrorMsg(null);
        void (async () => {
          try {
            if (nextSource === 'mic') onBeforeMicStartRef.current?.();
            let serverConvert;
            if (mode === 'server' && serverClientRef.current) {
              const client = serverClientRef.current;
              serverConvert = (pcm: ArrayBuffer) => client.convertVoicePcm16(pcm);
            }
            engine.updateParams(params);
            await engine.start({
              mode,
              source: nextSource,
              deviceId: selectedMicId || undefined,
              echoCancellation,
              noiseSuppression,
              serverConvert,
              monitorEnabled: autoMonitor,
              monitorVolume,
            });
            setAnalysers({ input: engine.inputAnalyser, output: engine.outputAnalyser });
            setOutputStream(engine.getOutputStream());
          } catch (err) {
            setErrorMsg(err instanceof Error ? err.message : String(err));
          }
        })();
      }
    },
    [
      echoCancellation,
      mode,
      monitorEnabled,
      monitorVolume,
      noiseSuppression,
      params,
      selectedMicId,
      telemetry.running,
    ],
  );

  const setMonitor = useCallback(
    (enabled: boolean, volume = monitorVolume) => {
      setMonitorEnabled(enabled);
      setMonitorVolume(volume);
      engineRef.current?.setMonitor(enabled, volume);
    },
    [monitorVolume],
  );

  const handleConnectServer = useCallback(async () => {
    setServerConnecting(true);
    setErrorMsg(null);
    try {
      const client = new VCServerClient(serverUrl, accessToken);
      serverClientRef.current = client;
      const health = await client.getHealth();
      setServerHealth(health);
      const info = await client.getInfo();
      setServerInfo(info);
      const firstEmpty = (info.modelSlots ?? []).find((s) => !s.modelFile);
      if (firstEmpty !== undefined && typeof firstEmpty.slotIndex === 'number') {
        setTargetSlot(firstEmpty.slotIndex);
      } else if (typeof info.modelSlotIndex === 'number') {
        setTargetSlot(info.modelSlotIndex);
      }
      try {
        const presets = await client.getPresets();
        setServerPresets(presets.presets ?? {});
      } catch {
        setServerPresets({});
      }
      try {
        const [sbList, sbStatus] = await Promise.all([
          client.getSoundboardList(),
          client.getSoundboardStatus(),
        ]);
        setSoundboardFiles(sbList.files ?? []);
        setSoundboardStatus(sbStatus);
      } catch {
        setSoundboardFiles([]);
      }
    } catch (err) {
      setServerHealth(null);
      setServerInfo(null);
      const originHint =
        typeof window !== 'undefined' ? window.location.origin : 'https://nimuthuganegoda.github.io';
      const detail = err instanceof Error ? err.message : String(err);
      setErrorMsg(
        `Could not connect to KageVox AI Server (${detail}). Run with --allowed-origins ${originHint} and valid bearer token if enabled.`,
      );
    } finally {
      setServerConnecting(false);
    }
  }, [serverUrl, accessToken]);

  const handleOnnxMicToggle = useCallback(async () => {
    if (onnxMicRecording) {
      mediaRecRef.current?.stop();
      setOnnxMicRecording(false);
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      setErrorMsg(
        'Browser microphone recording is unavailable here; upload a WAV/MP3 speech file instead.',
      );
      return;
    }
    setErrorMsg(null);
    onBeforeMicStartRef.current?.();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
      mediaStreamRef.current = stream;
      mediaChunksRef.current = [];
      const rec = new MediaRecorder(stream);
      mediaRecRef.current = rec;
      rec.ondataavailable = (ev) => {
        if (ev.data.size > 0) mediaChunksRef.current.push(ev.data);
      };
      rec.onstop = () => {
        for (const t of stream.getTracks()) t.stop();
        mediaStreamRef.current = null;
        const blob = new Blob(mediaChunksRef.current, { type: rec.mimeType || 'audio/webm' });
        const file = new File([blob], 'mic-phrase.webm', { type: blob.type });
        void engineRef.current
          ?.decodeUploadedFile(file)
          .then(({ buffer, duration }) => {
            setUploadedName('Recorded Mic Speech');
            setUploadedDuration(duration);
            setOnnxStatus(`Captured ${duration.toFixed(1)}s mic speech — converting with Neural ONNX...`);
            return runOnnxConvertRef.current?.(buffer, true);
          })
          .catch((decodeErr) => {
            setErrorMsg(
              `Could not decode recorded mic audio: ${decodeErr instanceof Error ? decodeErr.message : String(decodeErr)}`,
            );
          });
      };
      rec.start();
      setOnnxMicRecording(true);
      setOnnxStatus('Recording microphone... click Stop Recording when done.');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  }, [onnxMicRecording]);

  useEffect(() => {
    onnxEngineRef.current?.setLowMemoryMode(onnxLowMemory);
  }, [onnxLowMemory]);

  const handleApplyLowEndVoiceMode = useCallback(async () => {
    setErrorMsg(null);
    setOnnxPitchMethod('yin');
    onnxEngineRef.current?.setLowMemoryMode(true);
    const client = serverClientRef.current;
    if (client && serverInfo) {
      const hasDiscreteGpu = (serverInfo.gpus?.length ?? 0) > 0;
      const fastF0 = hasDiscreteGpu ? 'rmvpe_onnx' : 'dio';
      setServerNote('Applying Low-End PC RVC optimizations (EXTRA=1024, Index=0, fast F0)...');
      try {
        await client.updateSetting('extraConvertSize', 1024);
        await client.updateSetting('indexRatio', 0);
        await client.updateSetting('silentThreshold', 0.0001);
        const updated = await client.updateSetting('f0Detector', fastF0);
        setServerInfo(updated);
        setServerNote(
          `Low-End PC Server Mode active (EXTRA=1024, FAISS Index=0, F0=${fastF0})!`,
        );
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      }
      return;
    }
    setModeState('browser');
  }, [serverInfo]);

  const playOnnxOutput = useCallback(async () => {
    const engine = engineRef.current;
    const clip = onnxLastAudioRef.current;
    if (!engine || !clip) return;
    if (engine.isPlayingClip()) {
      engine.stopConvertedClip();
      return;
    }
    setMonitorEnabled(true);
    engine.setMonitor(true, monitorVolume);
    await engine.playConvertedClip(clip.samples, clip.sampleRate);
  }, [monitorVolume]);

  const stopOnnxOutput = useCallback(() => {
    engineRef.current?.stopConvertedClip();
  }, []);

  const ensureOnnxModelsReady = useCallback(async (): Promise<BrowserOnnxRvcEngine> => {
    const onnxEngine = onnxEngineRef.current;
    if (!onnxEngine) {
      throw new Error('Neural ONNX engine not initialized.');
    }
    if (!onnxEngine.hasContentVec()) {
      setOnnxStatus('Downloading & caching ContentVec ONNX (~378 MB, one-time in browser cache)...');
      await onnxEngine.ensureContentVec(CONTENTVEC_ONNX_URL, (loaded, total) => {
        const mb = (loaded / (1024 * 1024)).toFixed(1);
        const tot = total ? `${(total / (1024 * 1024)).toFixed(0)} MB` : '~378 MB';
        setOnnxStatus(`Downloading ContentVec encoder: ${mb} / ${tot} (cached once)...`);
  const ensureOnnxModelsLoaded = useCallback(async () => {
    const onnxEngine = onnxEngineRef.current;
    if (!onnxEngine) throw new Error('Neural ONNX engine is not initialized.');
    if (!onnxEngine.hasContentVec()) {
      setOnnxStatus('Downloading & caching ContentVec ONNX (~378 MB, one-time)...');
      await onnxEngine.ensureContentVec(CONTENTVEC_ONNX_URL, (loaded, total) => {
        const mb = (loaded / (1024 * 1024)).toFixed(1);
        const tot = total ? `${(total / (1024 * 1024)).toFixed(0)} MB` : '? MB';
        setOnnxStatus(`Downloading ContentVec ONNX: ${mb} / ${tot} (cached once)...`);
      });
      setContentVecReady(true);
    }

    if (onnxPitchMethod === 'crepe' && !crepeReady) {
      setOnnxStatus('Downloading CREPE-tiny pitch model (~2 MB)...');
      await onnxEngine.ensureCrepe(CREPE_TINY_ONNX_URL);
      setCrepeReady(true);
    }

    if (!onnxCustomName) {
      const chosen: OnnxVoiceModel =
        BROWSER_ONNX_MODELS.find((m) => m.id === selectedOnnxId) ?? BROWSER_ONNX_MODELS[0]!;
      setOnnxStatus(`Loading neural RVC character voice ${chosen.name}...`);
      setOnnxStatus(`Loading neural RVC voice ${chosen.name}...`);
      await onnxEngine.ensureRvcModel(
        chosen.id,
        chosen.modelUrls ?? chosen.modelUrl,
        chosen.sampleRate,
        (loaded, total) => {
          const mb = (loaded / (1024 * 1024)).toFixed(1);
          const tot = total ? `${(total / (1024 * 1024)).toFixed(0)} MB` : '~55 MB';
          setOnnxStatus(`Loading ${chosen.name}: ${mb} / ${tot}...`);
        },
      );
      setOnnxVoiceReady(true);
    }
    return onnxEngine;
  }, [crepeReady, onnxCustomName, onnxPitchMethod, selectedOnnxId]);

  const handleOnnxLiveToggle = useCallback(async () => {
    if (onnxLiveActiveRef.current) {
      stopOnnxLiveStream();
      setOnnxStatus('Live Neural ONNX stopped.');
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      setErrorMsg('Microphone API unavailable (requires HTTPS or localhost).');
      return;
    }
    setErrorMsg(null);
    setOnnxBusy(true);
    onBeforeMicStartRef.current?.();
    try {
      const onnxEngine = await ensureOnnxModelsLoaded();
      const audioConstraints: MediaTrackConstraints = {
        echoCancellation,
        noiseSuppression,
        autoGainControl: false,
      };
      if (selectedMicId) {
        audioConstraints.deviceId = { exact: selectedMicId };
      }
      const stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints, video: false });
      const ctx = new AudioContext({ latencyHint: 'interactive' });
      if (ctx.state === 'suspended') {
        await ctx.resume();
      }
      const src = ctx.createMediaStreamSource(stream);
      const proc = ctx.createScriptProcessor(2048, 1, 1);
      const silentGain = ctx.createGain();
      silentGain.gain.value = 0;

      onnxLiveStreamRef.current = stream;
      onnxLiveCtxRef.current = ctx;
      onnxLiveProcRef.current = proc;
      onnxLiveActiveRef.current = true;
      onnxLiveQueueRef.current = [];
      onnxLiveProcessingRef.current = false;
      setOnnxLiveStreaming(true);
      setOnnxBusy(false);
      setOnnxStatus('Live Neural ONNX listening — speak naturally; each phrase converts automatically.');

      const sr = ctx.sampleRate;
      const preRollMax = 4; // ~170ms pre-roll
      const preRoll: Float32Array[] = [];
      let phraseChunks: Float32Array[] = [];
      let speechSamples = 0;
      let silenceSamples = 0;
      let speaking = false;
      const speechRmsThresh = 0.015;
      const minSpeechSamples = Math.floor(sr * 0.28);
      const endSilenceSamples = Math.floor(sr * 0.36);
      const maxPhraseSamples = Math.floor(sr * 3.0);

      const drainQueue = () => {
        if (!onnxLiveActiveRef.current || onnxLiveProcessingRef.current) return;
        const item = onnxLiveQueueRef.current.shift();
        if (!item) return;
        onnxLiveProcessingRef.current = true;
        void (async () => {
          try {
            // Hot-reload RVC ONNX voice if the user switched characters/models while live mic is active
            if (!onnxCustomNameRef.current) {
              const targetId = selectedOnnxIdRef.current;
              if (!onnxEngine.isRvcModelLoaded(targetId)) {
                const chosen =
                  BROWSER_ONNX_MODELS.find((m) => m.id === targetId) ?? BROWSER_ONNX_MODELS[0]!;
                setOnnxStatus(`Switching live Neural ONNX voice to ${chosen.name}...`);
                await onnxEngine.ensureRvcModel(
                  chosen.id,
                  chosen.modelUrls ?? chosen.modelUrl,
                  chosen.sampleRate,
                  (loaded, total) => {
                    const mb = (loaded / (1024 * 1024)).toFixed(1);
                    const tot = total ? `${(total / (1024 * 1024)).toFixed(0)} MB` : '~55 MB';
                    setOnnxStatus(`Loading ${chosen.name}: ${mb} / ${tot}...`);
                  },
                );
                setOnnxVoiceReady(true);
              }
            }
            if (!onnxLiveActiveRef.current) return;
            setOnnxStatus('Synthesizing live phrase with Neural ONNX...');
            const { audio, sampleRate } = await onnxEngine.convertMonoAudio(
              item.pcm,
              item.sampleRate,
              {
                transposeSemitones: onnxTuneRef.current,
                pitchMethod: onnxPitchMethodRef.current,
              },
            );
            if (!onnxLiveActiveRef.current) return;
            onnxLastAudioRef.current = { samples: audio, sampleRate };
            setHasOnnxClip(true);
            if (engineRef.current) {
              setMonitorEnabled(true);
              engineRef.current.setMonitor(true, monitorVolumeRef.current);
              await engineRef.current.playConvertedClip(audio, sampleRate);
            }
            setOnnxStatus('Live Neural ONNX listening — speak naturally...');
          } catch (err) {
            if (onnxLiveActiveRef.current) {
              setErrorMsg(err instanceof Error ? err.message : String(err));
            }
          } finally {
            onnxLiveProcessingRef.current = false;
            if (onnxLiveActiveRef.current && onnxLiveQueueRef.current.length > 0) {
              drainQueue();
            }
          }
        })();
      };

      const flushPhrase = () => {
        if (speechSamples >= minSpeechSamples && phraseChunks.length > 0) {
          const merged = concatFloat32(phraseChunks);
          onnxLiveQueueRef.current.push({ pcm: merged, sampleRate: sr });
          if (onnxLiveQueueRef.current.length > 2) {
            onnxLiveQueueRef.current.shift();
          }
          drainQueue();
        }
        phraseChunks = [];
        speechSamples = 0;
        silenceSamples = 0;
        speaking = false;
      };

      proc.onaudioprocess = (ev) => {
        if (!onnxLiveActiveRef.current) return;
        const inp = ev.inputBuffer.getChannelData(0);
        let sumSq = 0;
        let peak = 0;
        for (let i = 0; i < inp.length; i++) {
          const v = inp[i] ?? 0;
          sumSq += v * v;
          const a = v < 0 ? -v : v;
          if (a > peak) peak = a;
        }
        const rms = Math.sqrt(sumSq / Math.max(1, inp.length));
        setTelemetry((prev) => ({ ...prev, inPeak: peak }));

        const copy = new Float32Array(inp);
        if (!speaking) {
          preRoll.push(copy);
          if (preRoll.length > preRollMax) preRoll.shift();
          if (rms >= speechRmsThresh) {
            speaking = true;
            phraseChunks = [...preRoll];
            speechSamples = copy.length;
            silenceSamples = 0;
          }
        } else {
          phraseChunks.push(copy);
          if (rms >= speechRmsThresh * 0.72) {
            speechSamples += copy.length;
            silenceSamples = 0;
          } else {
            silenceSamples += copy.length;
          }
          const totalSamples = phraseChunks.length * copy.length;
          if (silenceSamples >= endSilenceSamples || totalSamples >= maxPhraseSamples) {
            flushPhrase();
          }
        }
      };

      src.connect(proc);
      proc.connect(silentGain);
      silentGain.connect(ctx.destination);
      await refreshMics();
    } catch (err) {
      stopOnnxLiveStream();
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setOnnxBusy(false);
    }
  }, [
    echoCancellation,
    ensureOnnxModelsLoaded,
    noiseSuppression,
    refreshMics,
    selectedMicId,
    stopOnnxLiveStream,
  ]);

  const handleRunOnnxConvert = useCallback(
    async (overrideBuffer?: AudioBuffer, autoPlayOnAvatar = true) => {
      const buf =
        overrideBuffer ??
        (source === 'sample'
          ? engineRef.current?.getOrCreateSampleBuffer(48000)
          : (engineRef.current?.getUploadedBuffer() ??
            engineRef.current?.getOrCreateSampleBuffer(48000)));
      if (!onnxEngineRef.current) return;
      if (!buf) {
        setErrorMsg('Record your mic or upload a voice audio file (.wav/.mp3/.m4a) first.');
        return;
      }
      setOnnxBusy(true);
      setErrorMsg(null);
      try {
        const onnxEngine = await ensureOnnxModelsReady();
        const onnxEngine = await ensureOnnxModelsLoaded();
        const mono = extractMonoFloat32(buf);
        const { audio, sampleRate, detectedMedianHz, appliedSemitones } =
          await onnxEngine.convertMonoAudio(mono, buf.sampleRate, {
            transposeSemitones: onnxTune,
            pitchMethod: onnxPitchMethod,
            inputProfile: inputVoiceProfile,
            autoTargetF0Hz: activeTargetF0Hz,
            speakerHintHz: engineRef.current?.getDetectedSpeakerHz() ?? null,
            fineTuneOffsetSt: finePitchOffsetSt,
            onStage: (msg) => setOnnxStatus(msg),
          });
        onnxLastAudioRef.current = { samples: audio, sampleRate };
        setHasOnnxClip(true);
        const wavBlob = encodeWav(audio, sampleRate);
        if (onnxResultUrlRef.current) URL.revokeObjectURL(onnxResultUrlRef.current);
        const url = URL.createObjectURL(wavBlob);
        onnxResultUrlRef.current = url;
        setOnnxResultUrl(url);
        if (source === 'file') {
          if (exportedUrlRef.current) URL.revokeObjectURL(exportedUrlRef.current);
          const fileUrl = URL.createObjectURL(wavBlob);
          exportedUrlRef.current = fileUrl;
          setExportedFileUrl(fileUrl);
        }
        const pitchSummary =
          detectedMedianHz !== null
            ? ` · Speaker ${Math.round(detectedMedianHz)} Hz -> ${appliedSemitones >= 0 ? `+${appliedSemitones}` : appliedSemitones} st`
            : ` · ${appliedSemitones >= 0 ? `+${appliedSemitones}` : appliedSemitones} st`;
        setOnnxStatus(
          `KageVox neural conversion complete (${sampleRate} Hz${pitchSummary} · synced to avatar).`,
        );
        if (autoPlayOnAvatar && engineRef.current) {
          setMonitorEnabled(true);
          engineRef.current.setMonitor(true, monitorVolume);
          await engineRef.current.playConvertedClip(audio, sampleRate);
        }
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      } finally {
        setOnnxBusy(false);
      }
    },
    [
      activeTargetF0Hz,
      ensureOnnxModelsReady,
      finePitchOffsetSt,
      inputVoiceProfile,
      monitorVolume,
      onnxPitchMethod,
      onnxTune,
      source,
    ],
    [ensureOnnxModelsLoaded, monitorVolume, onnxPitchMethod, onnxTune, source],
  );

  useEffect(() => {
    runOnnxConvertRef.current = handleRunOnnxConvert;
  }, [handleRunOnnxConvert]);

  const handleQuickTestVoice = useCallback(async () => {
    const engine = engineRef.current;
    if (!engine) return;
    setErrorMsg(null);
    if (telemetry.running && source === 'sample') {
      await engine.stop();
      setAnalysers({ input: null, output: null });
      setOutputStream(null);
      return;
    }
    if (mode === 'onnx') {
      if (engine.isPlayingClip()) {
        engine.stopConvertedClip();
        return;
      }
      const sampleBuf = engine.getOrCreateSampleBuffer(48000);
      await handleRunOnnxConvert(sampleBuf, true);
      return;
    }
    setModeState('browser');
    setSource('sample');
    setMonitorEnabled(true);
    try {
      engine.updateParams({ ...params, bypass: false });
      await engine.start({
        mode: 'browser',
        source: 'sample',
        autoPitch: {
          profile: inputVoiceProfile,
          targetF0Hz: activeTargetF0Hz,
          fineOffsetSt: finePitchOffsetSt,
        },
        monitorEnabled: true,
        monitorVolume: Math.max(monitorVolume, 0.85),
      });
      setAnalysers({ input: engine.inputAnalyser, output: engine.outputAnalyser });
      setOutputStream(engine.getOutputStream());
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  }, [
    activeTargetF0Hz,
    finePitchOffsetSt,
    handleRunOnnxConvert,
    inputVoiceProfile,
    mode,
    monitorVolume,
    params,
    source,
    telemetry.running,
  ]);

  const handleToggleStart = useCallback(async () => {
    const engine = engineRef.current;
    if (!engine) return;
    setErrorMsg(null);

    if (telemetry.running) {
      if (recording) {
        const res = engine.stopRecording();
        setRecording(false);
        if (res) {
          if (recordedUrlRef.current) URL.revokeObjectURL(recordedUrlRef.current);
          const url = URL.createObjectURL(res.blob);
          recordedUrlRef.current = url;
          setRecordedUrl(url);
          setRecordedSeconds(res.durationSec);
        }
      }
      await engine.stop();
      setAnalysers({ input: null, output: null });
      setOutputStream(null);
      if (mode === 'onnx') {
        setOnnxStatus('Live Neural ONNX mic stopped.');
      }
      return;
    }

    if (onnxMicRecording) {
      mediaRecRef.current?.stop();
      setOnnxMicRecording(false);
      return;
    }

    // In Neural ONNX mode: File source runs full-file conversion; Mic / Sample runs continuous LIVE Neural RVC streaming!
    if (mode === 'onnx' && source === 'file') {
      await handleRunOnnxConvert();
    if (mode === 'onnx') {
      if (source === 'mic') {
        await handleOnnxLiveToggle();
      } else {
        await handleRunOnnxConvert();
      }
      return;
    }

    try {
      let onnxLiveConvert;
      if (mode === 'onnx') {
        setOnnxBusy(true);
        let onnxEngine: BrowserOnnxRvcEngine;
        try {
          onnxEngine = await ensureOnnxModelsReady();
        } finally {
          setOnnxBusy(false);
        }
        setOnnxStatus(
          `Live Neural RVC active (${personaVoiceName}${activeTargetF0Hz ? ` · ${activeTargetF0Hz} Hz` : ''}) — speak into your mic!`,
        );
        onnxLiveConvert = (window16k: Float32Array, sr: number) =>
          onnxEngine.convertMonoAudio(window16k, sr, {
            transposeSemitones: onnxTuneRef.current,
            pitchMethod: 'yin',
            inputProfile: inputProfileRef.current,
            autoTargetF0Hz: activeTargetF0Ref.current,
            speakerHintHz: engineRef.current?.getDetectedSpeakerHz() ?? null,
            fineTuneOffsetSt: finePitchOffsetRef.current,
          });
      }

      if (source === 'mic') {
        onBeforeMicStartRef.current?.();
      }

      let serverConvert;
      if (mode === 'server') {
        const client = serverClientRef.current ?? new VCServerClient(serverUrl, accessToken);
        serverClientRef.current = client;
        if (!serverInfo) {
          await handleConnectServer();
        }
        serverConvert = (pcm: ArrayBuffer) => client.convertVoicePcm16(pcm);
      }

      engine.updateParams(params);
      await engine.start({
        mode,
        source,
        deviceId: selectedMicId || undefined,
        echoCancellation,
        noiseSuppression,
        autoPitch: {
          profile: inputVoiceProfile,
          targetF0Hz: activeTargetF0Hz,
          fineOffsetSt: finePitchOffsetSt,
        },
        onnxLiveConvert,
        onnxLiveHop16k,
        serverConvert,
        monitorEnabled,
        monitorVolume,
      });
      setAnalysers({ input: engine.inputAnalyser, output: engine.outputAnalyser });
      setOutputStream(engine.getOutputStream());
      await refreshMics();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  }, [
    accessToken,
    activeTargetF0Hz,
    echoCancellation,
    ensureOnnxModelsReady,
    finePitchOffsetSt,
    handleConnectServer,
    handleOnnxLiveToggle,
    handleRunOnnxConvert,
    inputVoiceProfile,
    mode,
    monitorEnabled,
    monitorVolume,
    noiseSuppression,
    onnxLiveHop16k,
    onnxMicRecording,
    params,
    personaVoiceName,
    recording,
    refreshMics,
    selectedMicId,
    serverInfo,
    serverUrl,
    source,
    telemetry.running,
  ]);

  const ingestUploadedAudioFile = useCallback(
    async (file: File) => {
      if (!engineRef.current) return;
      setErrorMsg(null);
      try {
        const { buffer, duration, detectedF0Hz } = await engineRef.current.decodeUploadedFile(file);
        setUploadedName(file.name);
        setUploadedDuration(duration);
        handleSourceSwitch('file');
        if (exportedUrlRef.current) {
          URL.revokeObjectURL(exportedUrlRef.current);
          exportedUrlRef.current = null;
        }
        setExportedFileUrl(null);
        const pitchBadge = detectedF0Hz !== null ? ` · speaker ~${Math.round(detectedF0Hz)} Hz` : '';
        if (mode === 'onnx') {
          setOnnxStatus(
            `Uploaded "${file.name}" (${duration.toFixed(1)}s${pitchBadge}) — ready to convert.`,
          );
          if (onnxEngineRef.current?.hasContentVec()) {
            await handleRunOnnxConvert(buffer, true);
          }
        } else if (mode === 'server') {
          setServerNote(
            `Uploaded "${file.name}" (${duration.toFixed(1)}s${pitchBadge}) — click Convert Uploaded Audio below.`,
          );
        }
      } catch (err) {
        setErrorMsg(
          `Failed to decode uploaded audio file: ${err instanceof Error ? err.message : String(err)}`,
        );
      }
    },
    [handleRunOnnxConvert, handleSourceSwitch, mode],
  );

  const handleFileUpload = useCallback(
    async (ev: ChangeEvent<HTMLInputElement>) => {
      const file = ev.target.files?.[0];
      ev.target.value = '';
      if (!file) return;
      await ingestUploadedAudioFile(file);
    },
    [ingestUploadedAudioFile],
  );

  const handleDropAudioFile = useCallback(
    async (file: File) => {
      await ingestUploadedAudioFile(file);
    },
    [ingestUploadedAudioFile],
  );

  const handleOfflineExport = useCallback(async () => {
    const engine = engineRef.current;
    const buf = engine?.getUploadedBuffer();
    if (!engine || !buf) {
      setErrorMsg('Upload an audio file (.wav/.mp3/.m4a/.ogg) first.');
      return;
    }
    setExportBusy(true);
    setErrorMsg(null);
    try {
      const calibratedSemitones =
        inputVoiceProfile !== 'manual' && activeTargetF0Hz !== null
          ? computeAutoPitchSemitones(
              activeTargetF0Hz,
              inputVoiceProfile,
              engine.getDetectedSpeakerHz(),
              finePitchOffsetSt,
              params.semitones,
            )
          : params.semitones;
      const wav = await renderOfflineDsp(buf, {
        ...params,
        bypass: false,
        semitones: calibratedSemitones,
      });
      if (exportedUrlRef.current) URL.revokeObjectURL(exportedUrlRef.current);
      const url = URL.createObjectURL(wav);
      exportedUrlRef.current = url;
      setExportedFileUrl(url);
      try {
        const renderedArr = await wav.arrayBuffer();
        const tmpCtx = new AudioContext();
        try {
          const decodedOut = await tmpCtx.decodeAudioData(renderedArr);
          setMonitorEnabled(true);
          engine.setMonitor(true, monitorVolume);
          await engine.playConvertedClip(
            extractMonoFloat32(decodedOut),
            decodedOut.sampleRate,
          );
        } finally {
          void tmpCtx.close().catch(() => {});
        }
      } catch {
        // Non-fatal if browser blocks autoplay
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setExportBusy(false);
    }
  }, [
    activeTargetF0Hz,
    finePitchOffsetSt,
    inputVoiceProfile,
    monitorVolume,
    params,
  ]);

  const handleLoadLocalOnnxEncoder = useCallback(async (ev: ChangeEvent<HTMLInputElement>) => {
    const file = ev.target.files?.[0];
    ev.target.value = '';
    if (!file || !onnxEngineRef.current) return;
    setOnnxBusy(true);
    setErrorMsg(null);
    setOnnxStatus(`Loading ContentVec encoder from ${file.name}...`);
    try {
      const bytes = await file.arrayBuffer();
      await onnxEngineRef.current.ensureContentVec(bytes);
      setContentVecReady(true);
      setOnnxStatus(`ContentVec encoder loaded from ${file.name}.`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setOnnxBusy(false);
    }
  }, []);

  const handleLoadLocalOnnxVoice = useCallback(async (ev: ChangeEvent<HTMLInputElement>) => {
    const file = ev.target.files?.[0];
    ev.target.value = '';
    if (!file || !onnxEngineRef.current) return;
    setOnnxBusy(true);
    setErrorMsg(null);
    setOnnxStatus(`Loading custom ONNX voice ${file.name}...`);
    try {
      const bytes = await file.arrayBuffer();
      const meta = await onnxEngineRef.current.ensureRvcModel(`local:${file.name}`, bytes);
      setOnnxVoiceReady(true);
      setOnnxCustomName(file.name);
      setOnnxStatus(
        `Loaded "${file.name}" (${meta.sampleRate} Hz, ${meta.embChannels} ch) — ready for in-browser inference.`,
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setOnnxBusy(false);
    }
  }, []);

  const handleServerConvertFile = useCallback(async () => {
    const client = serverClientRef.current;
    const engine = engineRef.current;
    const buf = engine?.getUploadedBuffer();
    if (!client || !serverInfo) {
      setErrorMsg('Connect to your KageVox AI server first.');
      return;
    }
    if (!engine || !buf) {
      setErrorMsg('Upload or record an audio file first.');
      return;
    }
    setServerConvertBusy(true);
    setErrorMsg(null);
    const calibratedSt =
      inputVoiceProfile !== 'manual' && activeTargetF0Hz !== null
        ? Math.round(
            computeAutoPitchSemitones(
              activeTargetF0Hz,
              inputVoiceProfile,
              engine.getDetectedSpeakerHz(),
              finePitchOffsetSt,
              onnxTune,
            ),
          )
        : Math.round(onnxTune);
    setServerNote(
      `Converting uploaded file via KageVox RVC v2 (${calibratedSt >= 0 ? `+${calibratedSt}` : calibratedSt} st)...`,
    );
    try {
      await client.updateSetting('tran', calibratedSt).catch(() => {});
      const mono = extractMonoFloat32(buf);
      let convertedPcm: { samples: Float32Array; sr: number } | null = null;
      const wav = await convertBufferViaServer(
        mono,
        buf.sampleRate,
        (pcm) => client.convertVoicePcm16(pcm),
        (done, total) => {
          setServerNote(`KageVox RVC v2 upload conversion: block ${done}/${total}...`);
        },
        (samples, sr) => {
          convertedPcm = { samples, sr };
        },
      );
      if (exportedUrlRef.current) URL.revokeObjectURL(exportedUrlRef.current);
      const url = URL.createObjectURL(wav);
      exportedUrlRef.current = url;
      setExportedFileUrl(url);
      setServerNote(
        `KageVox RVC v2 conversion complete (${calibratedSt >= 0 ? `+${calibratedSt}` : calibratedSt} st) — synced to avatar & ready to save!`,
      );
      if (convertedPcm !== null) {
        const { samples, sr } = convertedPcm as { samples: Float32Array; sr: number };
        setMonitorEnabled(true);
        engine.setMonitor(true, monitorVolume);
        await engine.playConvertedClip(samples, sr);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setServerConvertBusy(false);
    }
  }, [
    activeTargetF0Hz,
    finePitchOffsetSt,
    inputVoiceProfile,
    monitorVolume,
    onnxTune,
    serverInfo,
  ]);

  const handleConvertUploadedFile = useCallback(async () => {
    if (mode === 'onnx') {
      await handleRunOnnxConvert(undefined, true);
    } else if (mode === 'server') {
      await handleServerConvertFile();
    } else {
      await handleOfflineExport();
    }
  }, [handleOfflineExport, handleRunOnnxConvert, handleServerConvertFile, mode]);

  const handleExportSlotToBrowserOnnx = useCallback(async () => {
    const client = serverClientRef.current;
    if (!client || !serverInfo) return;
    setExportingOnnx(true);
    setErrorMsg(null);
    setServerNote('Exporting active PyTorch RVC slot -> simplified ONNX (can take 15-45s)...');
    try {
      const res = await client.exportSlotOnnx();
      if (res.status !== 'ok' || !res.path) {
        throw new Error(
          res.msg ||
            'Slot could not be exported to ONNX (slot must be a PyTorch RVC v1/v2 checkpoint).',
        );
      }
      setServerNote(
        `Fetching exported ${res.filename || 'model.onnx'} into Browser Neural Engine...`,
      );
      const bytes = await client.fetchServerBinary(res.path);
      const name = res.filename || 'exported-rvc.onnx';
      if (onnxEngineRef.current) {
        await onnxEngineRef.current.ensureRvcModel(`server:${name}`, bytes);
        setOnnxVoiceReady(true);
        setOnnxCustomName(name);
      }
      setModeState('onnx');
      setOnnxStatus(`Imported "${name}" directly from your server into Browser Neural (ONNX)!`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setExportingOnnx(false);
    }
  }, [serverInfo]);

  const handleToggleRecord = useCallback(() => {
    const engine = engineRef.current;
    if (!engine || !telemetry.running) return;
    if (!recording) {
      engine.startRecording();
      setRecording(true);
    } else {
      const res = engine.stopRecording();
      setRecording(false);
      if (res) {
        if (recordedUrlRef.current) URL.revokeObjectURL(recordedUrlRef.current);
        const url = URL.createObjectURL(res.blob);
        recordedUrlRef.current = url;
        setRecordedUrl(url);
        setRecordedSeconds(res.durationSec);
      }
    }
  }, [recording, telemetry.running]);

  const handleServerSetting = useCallback(async (key: string, val: string | number | boolean) => {
    if (!serverClientRef.current) return;
    setErrorMsg(null);
    setServerNote(null);
    try {
      const updated = await serverClientRef.current.updateSetting(key, val);
      setServerInfo(updated);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  }, []);

  const handleApplyServerPreset = useCallback(async (presetName: string) => {
    if (!serverClientRef.current) return;
    try {
      const updated = await serverClientRef.current.applyPreset(presetName);
      setServerInfo(updated);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  }, []);

  const handlePlaySound = useCallback(async (file: string) => {
    if (!serverClientRef.current) return;
    try {
      await serverClientRef.current.playSound(file);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  }, []);

  const handleStopSounds = useCallback(async () => {
    if (!serverClientRef.current) return;
    try {
      await serverClientRef.current.stopSounds();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  }, []);

  const handleInstallSample = useCallback(
    async (sample: SampleModelEntry) => {
      const client = serverClientRef.current;
      if (!client || !serverInfo) {
        setErrorMsg('Connect to your local KageVox server first to install neural RVC weights.');
        return;
      }
      setBusySampleId(sample.id);
      setErrorMsg(null);
      setServerNote(`Downloading & extracting ${sample.name} into Slot #${targetSlot}...`);
      try {
        await client.installSampleModel({
          slot: targetSlot,
          sampleId: sample.id,
          voiceChangerType: sample.voiceChangerType || 'RVC',
          useIndex: useIndexOnInstall,
        });
        await client.updateSetting('modelSlotIndex', targetSlot);
        const refreshed = await client.getInfo();
        setServerInfo(refreshed);
        setServerNote(`Installed and activated "${sample.name}" on Slot #${targetSlot}.`);
      } catch (err) {
        setServerNote(null);
        setErrorMsg(err instanceof Error ? err.message : String(err));
      } finally {
        setBusySampleId(null);
      }
    },
    [serverInfo, targetSlot, useIndexOnInstall],
  );

  const handleUploadLocalModel = useCallback(
    async (ev: ChangeEvent<HTMLInputElement>) => {
      const files = ev.target.files ? Array.from(ev.target.files) : [];
      ev.target.value = '';
      if (files.length === 0) return;
      const client = serverClientRef.current;
      // Smart fallback: if the user uploads a standalone .onnx voice model while not connected to AI Server,
      // load it directly into KageVox's in-browser Neural ONNX engine!
      const singleOnnx =
        files.length === 1 && files[0]!.name.toLowerCase().endsWith('.onnx') ? files[0]! : null;
      if ((!client || !serverInfo) && singleOnnx && onnxEngineRef.current) {
        setOnnxBusy(true);
        setErrorMsg(null);
        setOnnxStatus(`Loading uploaded ONNX voice ${singleOnnx.name} into KageVox...`);
        try {
          const bytes = await singleOnnx.arrayBuffer();
          const meta = await onnxEngineRef.current.ensureRvcModel(`local:${singleOnnx.name}`, bytes);
          setOnnxVoiceReady(true);
          setOnnxCustomName(singleOnnx.name);
          setModeState('onnx');
          setOnnxStatus(
            `Uploaded "${singleOnnx.name}" (${meta.sampleRate} Hz, ${meta.embChannels} ch) — ready in KageVox AI Neural!`,
          );
        } catch (err) {
          setErrorMsg(err instanceof Error ? err.message : String(err));
        } finally {
          setOnnxBusy(false);
        }
        return;
      }
      if (!client || !serverInfo) {
        setErrorMsg('Start KageVox Windows Engine (KageVoxSetup.exe) first to upload RVC .zip / .pth models, or upload a .onnx voice model.');
        return;
      }
      setErrorMsg(null);
      setServerNote(null);
      setUploadProgress(`Preparing ${files.map((f) => f.name).join(' + ')}...`);
      try {
        await client.installLocalRvcFiles({
          slot: targetSlot,
          files,
          useIndex: useIndexOnInstall,
          onProgress: setUploadProgress,
        });
        await client.updateSetting('modelSlotIndex', targetSlot);
        const refreshed = await client.getInfo();
        setServerInfo(refreshed);
        setServerNote(`Uploaded & loaded onto Slot #${targetSlot}.`);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      } finally {
        setUploadProgress('');
      }
    },
    [serverInfo, targetSlot, useIndexOnInstall],
  );

  /**
   * Ensure a live VCServerClient exists for the given URL (reusing the current
   * connection when possible) and return it — used by the Model Hub installer.
   */
  const getServerClient = useCallback(async (url?: string): Promise<VCServerClient | null> => {
    const target = (url ?? serverUrl).trim();
    if (!target) return null;
    if (serverClientRef.current && serverClientRef.current.baseUrl === normalizeServerUrl(target)) {
      return serverClientRef.current;
    }
    try {
      const client = new VCServerClient(target, accessToken);
      await client.getHealth();
      serverClientRef.current = client;
      return client;
    } catch {
      return null;
    }
  }, [accessToken, serverUrl]);

  const corsOriginCommand = useMemo(() => {
    const origin =
      typeof window !== 'undefined' && window.location.origin.startsWith('http')
        ? window.location.origin
        : 'https://nimuthuganegoda.github.io';
    return `start_local.bat --allowed-origins ${origin}`;
  }, []);

  const linuxCorsOriginCommand = useMemo(() => {
    const origin =
      typeof window !== 'undefined' && window.location.origin.startsWith('http')
        ? window.location.origin
        : 'https://nimuthuganegoda.github.io';
    return `bash start_local.sh --allowed-origins ${origin}`;
  }, []);

  // Auto-connect to the KageVox Windows Engine / local AI server when running inside KageVox.exe (:18888/studio) or localhost
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const isLocalDesktop =
      isWindowsBundledRuntime ||
      window.location.hostname === '127.0.0.1' ||
      window.location.hostname === 'localhost';
    if (!isLocalDesktop) return;

    let cancelled = false;
    void (async () => {
      try {
        const client = new VCServerClient(serverUrl, '');
        const health = await client.getHealth();
        if (cancelled) return;
        const info = await client.getInfo();
        if (cancelled) return;
        serverClientRef.current = client;
        setServerHealth(health);
        setServerInfo(info);
        if (isWindowsBundledRuntime) {
          setModeState('server');
        }
        if (info.f0Detector && info.f0Detector !== 'rmvpe_onnx' && info.f0Detector !== 'rmvpe') {
          try {
            const updated = await client.updateSetting('f0Detector', 'rmvpe_onnx');
            if (!cancelled) setServerInfo(updated);
          } catch {
            // keep server default if rmvpe_onnx isn't downloaded yet
          }
        }
      } catch {
        // Not running alongside local server yet — stay cleanly in Browser AI Neural mode
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [isWindowsBundledRuntime, serverUrl]);

  const handleActivatePersonaOnServer = useCallback(
    async (sampleIdOverride?: string) => {
      const sampleId = sampleIdOverride ?? activeServerSampleId;
      if (!sampleId) return;
      let client = serverClientRef.current;
      let info = serverInfo;
      if (!client || !info) {
        try {
          client = new VCServerClient(serverUrl, accessToken);
          const health = await client.getHealth();
          info = await client.getInfo();
          serverClientRef.current = client;
          setServerHealth(health);
          setServerInfo(info);
        } catch (err) {
          setErrorMsg(
            `Start KageVox Windows Engine (KageVoxSetup.exe or start_kagevox.bat) first: ${err instanceof Error ? err.message : String(err)}`,
          );
          return;
        }
      }

      const sample =
        CURATED_AI_MODELS.find((m) => m.id === sampleId) ??
        (info.sampleModels ?? []).find((m) => m.id === sampleId);
      if (!sample) return;

      const needle = sample.id.replace(/_RVC$/i, '').toLowerCase();
      const existingSlot = (info.modelSlots ?? []).find((s) => {
        if (!s.modelFile) return false;
        const hay = `${s.name ?? ''} ${s.modelFile ?? ''}`.toLowerCase().replace(/[^a-z0-9]/g, '');
        return hay.includes(needle);
      });

      setErrorMsg(null);
      try {
        if (existingSlot && typeof existingSlot.slotIndex === 'number') {
          setServerNote(`Activating ${sample.name} on Slot #${existingSlot.slotIndex}...`);
          await client.updateSetting('modelSlotIndex', existingSlot.slotIndex);
          await client.updateSetting('f0Detector', 'rmvpe_onnx').catch(() => {});
          const refreshed = await client.getInfo();
          setServerInfo(refreshed);
          setModeState('server');
          setServerNote(`Active: ${sample.name} (PyTorch RVC v2 + RMVPE).`);
          return;
        }

        const rawFreeSlot = (info.modelSlots ?? []).find((s) => !s.modelFile)?.slotIndex;
        const freeSlot =
          typeof rawFreeSlot === 'number'
            ? rawFreeSlot
            : typeof rawFreeSlot === 'string' && rawFreeSlot.trim() !== ''
              ? Number(rawFreeSlot)
              : targetSlot;
        setBusySampleId(sample.id);
        setServerNote(`Downloading exact ${sample.name} RVC v2 + FAISS voice into Slot #${freeSlot}...`);
        await client.installSampleModel({
          slot: freeSlot,
          sampleId: sample.id,
          voiceChangerType: sample.voiceChangerType || 'RVC',
          useIndex: true,
        });
        await client.updateSetting('modelSlotIndex', freeSlot);
        await client.updateSetting('f0Detector', 'rmvpe_onnx').catch(() => {});
        const refreshed = await client.getInfo();
        setServerInfo(refreshed);
        setModeState('server');
        setServerNote(`Installed & activated exact "${sample.name}" RVC v2 voice on Slot #${freeSlot}!`);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      } finally {
        setBusySampleId(null);
      }
    },
    [accessToken, activeServerSampleId, serverInfo, serverUrl, targetSlot],
  );

  // When already in AI Server mode with a connected Windows/local engine, switching character personas
  // automatically switches to that character's installed RVC slot (if already downloaded)!
  useEffect(() => {
    if (mode !== 'server' || !serverInfo || !serverClientRef.current || !activeServerSampleId) return;
    const needle = activeServerSampleId.replace(/_RVC$/i, '').toLowerCase();
    const existingSlot = (serverInfo.modelSlots ?? []).find((s) => {
      if (!s.modelFile) return false;
      const hay = `${s.name ?? ''} ${s.modelFile ?? ''}`.toLowerCase().replace(/[^a-z0-9]/g, '');
      return hay.includes(needle);
    });
    if (
      existingSlot &&
      typeof existingSlot.slotIndex === 'number' &&
      existingSlot.slotIndex !== serverInfo.modelSlotIndex
    ) {
      const client = serverClientRef.current;
      void client
        .updateSetting('modelSlotIndex', existingSlot.slotIndex)
        .then((updated) => setServerInfo(updated))
        .catch(() => {});
    }
  }, [activeServerSampleId, mode, serverInfo]);

  const validServerHref = useMemo(() => {
    try {
      return normalizeServerUrl(serverUrl);
    } catch {
      return null;
    }
  }, [serverUrl]);

  const activeSlots = useMemo(() => {
    return (serverInfo?.modelSlots ?? []).filter((slot) => Boolean(slot.modelFile));
  }, [serverInfo]);

  const filteredPresets = useMemo(() => {
    const q = presetQuery.trim().toLowerCase();
    if (!q) return VOICE_PRESETS;
    return VOICE_PRESETS.filter(
      (preset) =>
        preset.name.toLowerCase().includes(q) || preset.description.toLowerCase().includes(q),
    );
  }, [presetQuery]);

  const aiCatalog = useMemo(() => {
    const byId = new Map<string, SampleModelEntry>();
    for (const item of CURATED_AI_MODELS) {
      byId.set(item.id, item);
    }
    for (const item of serverInfo?.sampleModels ?? []) {
      if (item?.id) {
        byId.set(item.id, item);
      }
    }
    const q = catalogQuery.trim().toLowerCase();
    const list = Array.from(byId.values());
    if (!q) return list;
    return list.filter(
      (item) =>
        item.name.toLowerCase().includes(q) ||
        item.id.toLowerCase().includes(q) ||
        (item.credit ?? '').toLowerCase().includes(q) ||
        (item.tag ?? []).some((t) => t.toLowerCase().includes(q)),
    );
  }, [catalogQuery, serverInfo?.sampleModels]);

  const computedAutoSemitones = useMemo(() => {
    return computeAutoPitchSemitones(
      activeTargetF0Hz,
      inputVoiceProfile,
      telemetry.detectedF0Hz ?? null,
      finePitchOffsetSt,
      mode === 'onnx' ? onnxTune : params.semitones,
    );
  }, [
    activeTargetF0Hz,
    finePitchOffsetSt,
    inputVoiceProfile,
    mode,
    onnxTune,
    params.semitones,
    telemetry.detectedF0Hz,
  ]);

  // Keep connected Windows / Local AI Server RVC `tran` (f0_up_key) synchronized with speaker Auto/Male/Female pitch!
  const lastSyncedServerTranRef = useRef<number | null>(null);
  useEffect(() => {
    if (mode !== 'server' || !serverInfo || !serverClientRef.current || inputVoiceProfile === 'manual') {
      return;
    }
    const targetTran = Math.round(computedAutoSemitones);
    if (lastSyncedServerTranRef.current === targetTran || serverInfo.tran === targetTran) {
      lastSyncedServerTranRef.current = targetTran;
      return;
    }
    const timer = window.setTimeout(() => {
      const client = serverClientRef.current;
      if (!client) return;
      lastSyncedServerTranRef.current = targetTran;
      void client
        .updateSetting('tran', targetTran)
        .then((updated) => setServerInfo(updated))
        .catch(() => {});
    }, 260);
    return () => window.clearTimeout(timer);
  }, [computedAutoSemitones, inputVoiceProfile, mode, serverInfo]);

  const lipSyncActive = telemetry.running || clipPlaying;
  const lipSyncLabel = clipPlaying
    ? 'Converted Voice (Neural ONNX)'
    : telemetry.running
      ? mode === 'onnx'
        ? 'Live AI Voice (Neural ONNX)'
        : mode === 'server'
          ? 'Converted Voice (AI Server)'
          : 'Converted Voice (DSP)'
      : 'Voice Idle';
  const lipSyncActive = telemetry.running || clipPlaying || onnxLiveStreaming;
  const lipSyncLabel = clipPlaying
    ? 'Converted Voice (Neural ONNX)'
    : onnxLiveStreaming
      ? 'Live Neural ONNX (Listening)'
      : telemetry.running
        ? mode === 'server'
          ? 'Converted Voice (AI Server)'
          : 'Converted Voice (DSP)'
        : 'Voice Idle';

  const activeVoiceLabel = useMemo(() => {
    if (mode === 'onnx') {
      if (onnxCustomName) return onnxCustomName;
      const m = BROWSER_ONNX_MODELS.find((x) => x.id === selectedOnnxId);
      return personaVoiceName ? `${personaVoiceName} (${m?.id.replace(/_o$/, '') ?? 'ONNX'})` : (m?.name ?? selectedOnnxId);
    }
    if (mode === 'server') {
      const slot = activeSlots.find((s) => s.slotIndex === serverInfo?.modelSlotIndex);
      return slot?.name || (serverInfo ? `Server Slot #${serverInfo.modelSlotIndex ?? 0}` : 'Server Disconnected');
    }
    return VOICE_PRESETS.find((p) => p.id === activePresetId)?.name ?? 'Custom DSP';
  }, [activePresetId, activeSlots, mode, onnxCustomName, personaVoiceName, selectedOnnxId, serverInfo]);

  return {
    mode,
    setMode,
    lowSpecMode,
    source,
    handleSourceSwitch,
    params,
    updateParams,
    inputVoiceProfile,
    setInputVoiceProfile,
    finePitchOffsetSt,
    setFinePitchOffsetSt,
    activeTargetF0Hz,
    personaVoiceName,
    activeServerSampleId,
    isWindowsBundledRuntime,
    computedAutoSemitones,
    activePresetId,
    applyPreset,
    presetQuery,
    setPresetQuery,
    filteredPresets,
    monitorEnabled,
    monitorVolume,
    setMonitor,
    echoCancellation,
    setEchoCancellation,
    noiseSuppression,
    setNoiseSuppression,
    mics,
    selectedMicId,
    setSelectedMicId,
    uploadedName,
    uploadedDuration,
    telemetry,
    recording,
    clipPlaying,
    analysers,
    outputStream,
    lipSyncActive,
    lipSyncLabel,
    activeVoiceLabel,
    recordedUrl,
    recordedSeconds,
    exportedFileUrl,
    exportBusy,
    errorMsg,
    setErrorMsg,
    // Server Bridge
    serverUrl,
    setServerUrl,
    accessToken,
    setAccessToken,
    serverConnecting,
    serverHealth,
    serverInfo,
    serverPresets,
    soundboardFiles,
    soundboardStatus,
    copiedCmd,
    setCopiedCmd,
    targetSlot,
    setTargetSlot,
    busySampleId,
    catalogQuery,
    setCatalogQuery,
    useIndexOnInstall,
    setUseIndexOnInstall,
    uploadProgress,
    serverNote,
    serverConvertBusy,
    exportingOnnx,
    corsOriginCommand,
    linuxCorsOriginCommand,
    validServerHref,
    activeSlots,
    aiCatalog,
    /** Connect (or reuse) the local AI server and return the live client for model installs. */
    getServerClient,
    // Browser ONNX
    selectedOnnxId,
    selectOnnxModel,
    onnxCustomName,
    contentVecReady,
    onnxVoiceReady,
    crepeReady,
    onnxPitchMethod,
    setOnnxPitchMethod,
    onnxTune,
    setOnnxTune,
    onnxStatus,
    onnxBusy,
    onnxResultUrl,
    onnxMicRecording,
    onnxLiveStreaming,
    hasOnnxClip,
    // Actions
    applyModelVoice,
    applyPersonaVoice,
    handleApplyLowEndVoiceMode,
    handleActivatePersonaOnServer,
    handleQuickTestVoice,
    handleToggleStart,
    handleToggleRecord,
    handleFileUpload,
    handleDropAudioFile,
    handleConvertUploadedFile,
    handleOfflineExport,
    handleLoadLocalOnnxEncoder,
    handleLoadLocalOnnxVoice,
    handleOnnxMicToggle,
    handleOnnxLiveToggle,
    handleRunOnnxConvert,
    playOnnxOutput,
    stopOnnxOutput,
    handleServerConvertFile,
    handleExportSlotToBrowserOnnx,
    handleConnectServer,
    handleServerSetting,
    handleApplyServerPreset,
    handlePlaySound,
    handleStopSounds,
    handleInstallSample,
    handleUploadLocalModel,
  };
}

export type VoiceStudioApi = ReturnType<typeof useVoiceStudio>;
