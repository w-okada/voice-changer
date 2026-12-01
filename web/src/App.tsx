import {
  type DragEvent,
  type PointerEvent,
  type ReactNode,
  type WheelEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import { useVtuber, ExpressionState, PoseData, type InferenceDelegate } from './hooks/useVtuber';
import { useSettings, isMaxFps, MAX_FPS_CHOICES } from './hooks/useSettings';
import {
  PERFORMANCE_TIERS,
  detectHardwareCapabilities,
  resolvePerformanceBudget,
  type PerformanceTier,
} from './utils/hardwareProfile';
import { useAudioLipSync } from './hooks/useAudioLipSync';
import { useStageRecorder } from './hooks/useStageRecorder';
import { usePopoutStage } from './hooks/usePopoutStage';
import { useVoiceStudio } from './hooks/useVoiceStudio';
import {
  DEFAULT_STAGE_CAMERA,
  LIGHTING_PRESETS,
  parseProfileJson,
  useProfiles,
} from './hooks/useProfiles';
import type {
  AvatarAppearance,
  AvatarMode,
  BackgroundType,
  MotionPresetId,
  PngAvatarConfig,
  StageCameraConfig,
  StageLightingConfig,
  StudioProfileData,
  TrackingTuning,
} from './types';
import { VCServerClient, type LocalModelEntry } from './api/vcServerClient';
import type { CompanionEmotion } from './audio/vtuberCompanion';
import { Live2DCubismRenderer } from './character/cubismRenderer';
import { VRMCharacterRenderer, type VrmCharacterStyle } from './utils/vrmRenderer';
import { VtuberPhysicsController } from './utils/vtuberPhysics';
import {
  DEFAULT_TRACKING_TUNING,
  applyTrackingPipeline,
  captureCalibration,
  sampleAutoBlink,
  smoothPoseWithFactor,
  type AutoBlinkState,
  type PoseCalibration,
} from './utils/trackingFilters';
import { AVATAR_PRESETS, writeAppearance } from './character/avatarAppearance';
import {
  DEFAULT_PNG_AVATAR_CONFIG,
  drawPngAvatar,
  type PngAvatarSprites,
  type PngRenderState,
} from './character/pngAvatar';
import { drawStageBackdrop } from './utils/stageComposite';
import {
  MAX_LIVE2D_BYTES,
  MAX_PNG_BYTES,
  MAX_VRM_BYTES,
  clearLive2dAsset,
  clearPngAsset,
  clearVrmAsset,
  loadLive2dAsset,
  loadPngAsset,
  loadVrmAsset,
  saveLive2dAsset,
  savePngAsset,
  saveVrmAsset,
} from './utils/avatarStorage';
import { parseStudioUrlParams } from './utils/urlParams';
import {
  captureDroppedTransfer,
  getBuiltInLive2DById,
  loadLive2DBundleFromUrl,
  loadLive2DBundleFromZipBytes,
  packFileListToLive2DZip,
  type BuiltInLive2DModel,
  type LoadedLive2DExpression,
} from './studio/live2dCatalog';
import { fetchCachedVrmBlobUrl, getBuiltInVrmById, type BuiltInVrmModel } from './studio/vrmCatalog';
import {
  CHARACTER_PERSONAS,
  findPersonaByAvatarPreset,
  findPersonaByDspPreset,
  findPersonaByOnnxModel,
  getPersonaById,
  type CharacterPersona,
} from './studio/characterPersonas';
import { PerformanceMonitor } from './components/PerformanceMonitor';
import { WebcamPreview } from './components/WebcamPreview';
import { AvatarPanel } from './components/AvatarPanel';
import { PersonasPanel } from './components/PersonasPanel';
import { ModelHubPanel } from './components/ModelHubPanel';
import { VoicePanel } from './components/VoicePanel';
import { StreamGuideModal } from './components/StreamGuideModal';
import {
  AlertTriangleIcon,
  CameraIcon,
  CheckIcon,
  CubeIcon,
  DownloadIcon,
  ExternalLinkIcon,
  EyeIcon,
  EyeOffIcon,
  FlipHorizontalIcon,
  HelpCircleIcon,
  ImageIcon,
  MaximizeIcon,
  MicIcon,
  MicOffIcon,
  MinimizeIcon,
  MoonIcon,
  PaletteIcon,
  PauseIcon,
  PlayIcon,
  PowerIcon,
  RecordIcon,
  RefreshIcon,
  RotateCcwIcon,
  SaveIcon,
  SlidersIcon,
  SparklesIcon,
  StopSquareIcon,
  SunIcon,
  TargetIcon,
  TrashIcon,
  UploadIcon,
  UserIcon,
  VideoIcon,
  WaveIcon,
  XIcon,
} from './components/Icons';
import { drawCharacter, drawHUD, drawOverlays } from './character/canvas2d';
import { CANVAS_SIZE } from './character/spec';

const STAGE_RENDER_SIZE = CANVAS_SIZE * 2;
const DEFAULT_PERSONA = CHARACTER_PERSONAS[0]!; // Yae Miko

type LeftTabId = 'cast' | 'models' | 'look' | 'stage' | 'setup';
type ViewMode = 'studio' | 'voice';
type Theme = 'dark' | 'light';

const LEFT_TABS: { id: LeftTabId; label: string; icon: ReactNode }[] = [
  { id: 'cast', label: 'Cast', icon: <UserIcon size={14} /> },
  { id: 'models', label: 'Models', icon: <CubeIcon size={14} /> },
  { id: 'look', label: 'Look', icon: <SparklesIcon size={14} /> },
  { id: 'stage', label: 'Stage', icon: <PaletteIcon size={14} /> },
  { id: 'setup', label: 'Setup', icon: <SlidersIcon size={14} /> },
];

const EXPRESSION_CONTROLS: {
  key: keyof ExpressionState;
  label: string;
  hotkey?: string;
}[] = [
  { key: 'mouthOpen', label: 'Mouth', hotkey: '1' },
  { key: 'eyebrowRaise', label: 'Brows', hotkey: '2' },
  { key: 'eyeSmile', label: 'Smile', hotkey: '3' },
  { key: 'cheekPuff', label: 'Blush', hotkey: '4' },
  { key: 'angry', label: 'Angry' },
  { key: 'sad', label: 'Sad' },
  { key: 'relaxed', label: 'Relaxed' },
];

const EXPRESSION_PRESETS: { name: string; values: ExpressionState }[] = [
  {
    name: 'Neutral',
    values: { mouthOpen: 0, eyebrowRaise: 0, eyeSmile: 0, cheekPuff: 0, angry: 0, sad: 0, relaxed: 0 },
  },
  {
    name: 'Happy',
    values: { mouthOpen: 0.45, eyebrowRaise: 0.25, eyeSmile: 1, cheekPuff: 0.6, angry: 0, sad: 0, relaxed: 0 },
  },
  {
    name: 'Surprised',
    values: { mouthOpen: 0.9, eyebrowRaise: 1, eyeSmile: 0, cheekPuff: 0.2, angry: 0, sad: 0, relaxed: 0 },
  },
  {
    name: 'Shy',
    values: { mouthOpen: 0.1, eyebrowRaise: 0.2, eyeSmile: 0.75, cheekPuff: 1, angry: 0, sad: 0, relaxed: 0.25 },
  },
  {
    name: 'Angry',
    values: { mouthOpen: 0.2, eyebrowRaise: 0, eyeSmile: 0, cheekPuff: 0.15, angry: 1, sad: 0, relaxed: 0 },
  },
  {
    name: 'Sad',
    values: { mouthOpen: 0, eyebrowRaise: 0, eyeSmile: 0, cheekPuff: 0.2, angry: 0, sad: 1, relaxed: 0.3 },
  },
];

interface BackgroundPreset {
  id: BackgroundType;
  label: string;
  preview: string;
  value: string;
  checker?: boolean;
}

const BACKGROUND_PRESETS: BackgroundPreset[] = [
  { id: 'none', label: 'Transparent', preview: 'transparent', value: 'transparent', checker: true },
  { id: 'gradient', label: 'Chroma Green', preview: '#00b140', value: '#00b140' },
  { id: 'gradient', label: 'Chroma Blue', preview: '#0047bb', value: '#0047bb' },
  { id: 'gradient', label: 'Obsidian', preview: 'linear-gradient(155deg, #0b0d14 0%, #151929 55%, #0c0e17 100%)', value: 'linear-gradient(155deg, #0b0d14 0%, #151929 55%, #0c0e17 100%)' },
  { id: 'gradient', label: 'Sakura Shrine', preview: 'linear-gradient(155deg, #1b0c1f 0%, #3a1438 52%, #110d1b 100%)', value: 'linear-gradient(155deg, #1b0c1f 0%, #3a1438 52%, #110d1b 100%)' },
  { id: 'gradient', label: 'Electro Violet', preview: 'linear-gradient(155deg, #130b29 0%, #351b66 55%, #0d0c1c 100%)', value: 'linear-gradient(155deg, #130b29 0%, #351b66 55%, #0d0c1c 100%)' },
  { id: 'gradient', label: 'Crimson Noir', preview: 'linear-gradient(155deg, #210710 0%, #5c1026 52%, #10080d 100%)', value: 'linear-gradient(155deg, #210710 0%, #5c1026 52%, #10080d 100%)' },
  { id: 'gradient', label: 'Six Eyes Cyan', preview: 'linear-gradient(155deg, #071929 0%, #0c3d5e 52%, #09101a 100%)', value: 'linear-gradient(155deg, #071929 0%, #0c3d5e 52%, #09101a 100%)' },
];

const QUICK_EMOJIS = ['🌸', '✨', '⭐', '💖', '🎀', '💫', '🔥', '🎵'];

const STUDIO_SHORTCUTS = [
  { key: '5–8', label: 'Motion Emotes' },
  { key: 'G', label: 'Groove Sway' },
  { key: 'C', label: 'Calibrate Center' },
  { key: 'M', label: 'Mirror Stage' },
  { key: 'V', label: 'Face Mesh PiP' },
  { key: 'X', label: 'Voice Bypass' },
  { key: 'Z', label: 'OBS Clean Mode' },
  { key: '`', label: 'Perf Monitor' },
];

function formatDuration(seconds: number): string {
  const m = Math.floor(seconds / 60);
  const s = seconds % 60;
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

function loadImageElement(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Could not decode image file.'));
    img.src = src;
  });
}

function App() {
  const [urlConfig] = useState(() =>
    parseStudioUrlParams(typeof window !== 'undefined' ? window.location.search : ''),
  );

  const initialPersona = useMemo(() => {
    if (urlConfig.avatarPreset) {
      return findPersonaByAvatarPreset(urlConfig.avatarPreset) ?? DEFAULT_PERSONA;
    }
    return DEFAULT_PERSONA;
  }, [urlConfig.avatarPreset]);

  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement>(null);
  const compositeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const vrmCanvasRef = useRef<HTMLCanvasElement>(null);
  const vrmRendererRef = useRef<VRMCharacterRenderer | null>(null);
  const live2dRendererRef = useRef<Live2DCubismRenderer | null>(null);
  const stageContainerRef = useRef<HTMLDivElement>(null);
  const stageFrameRef = useRef<HTMLDivElement>(null);
  const bgImageElRef = useRef<HTMLImageElement | null>(null);

  // Instant in-memory cache for bundled 9 anime character illustrated portraits
  const portraitCacheRef = useRef<Map<string, HTMLImageElement>>(new Map());
  const activeAccentRef = useRef<string>(initialPersona.accentHex);

  const vrmObjectUrlRef = useRef<string | null>(null);
  const pngBlobsRef = useRef<{
    name: string;
    idle: Blob | null;
    talking: Blob | null;
    blinking: Blob | null;
  }>({ name: '', idle: null, talking: null, blinking: null });
  const pngUrlsRef = useRef<{
    idle: string | null;
    talking: string | null;
    blinking: string | null;
  }>({ idle: null, talking: null, blinking: null });
  const pngSpritesRef = useRef<PngAvatarSprites>({ idle: null, talking: null, blinking: null });
  const pngRenderStateRef = useRef<PngRenderState>({ bounce: 0, talkPhase: 0 });
  const pngTargetSlotRef = useRef<'idle' | 'talking' | 'blinking'>('idle');

  const vrmInputRef = useRef<HTMLInputElement>(null);
  const live2dZipInputRef = useRef<HTMLInputElement>(null);
  const live2dFolderInputRef = useRef<HTMLInputElement>(null);
  const pngInputRef = useRef<HTMLInputElement>(null);
  const bgImageInputRef = useRef<HTMLInputElement>(null);
  const overlayImageInputRef = useRef<HTMLInputElement>(null);
  const profileImportRef = useRef<HTMLInputElement>(null);

  const initStarted = useRef(false);
  const animFrameRef = useRef(0);
  const lastRenderMsRef = useRef<number | null>(null);
  const physicsControllerRef = useRef<VtuberPhysicsController>(new VtuberPhysicsController());
  const smoothedPoseRef = useRef<PoseData | null>(null);
  const calibrationRef = useRef<PoseCalibration | null>(null);
  const blinkStateRef = useRef<AutoBlinkState>({ nextBlinkAtMs: 0, blinkStartMs: null });
  const dragPanRef = useRef<{
    pointerId: number;
    startX: number;
    startY: number;
    origX: number;
    origY: number;
  } | null>(null);

  const [theme, setTheme] = useState<Theme>('dark');
  const [viewMode, setViewMode] = useState<ViewMode>('studio');
  const [leftTab, setLeftTab] = useState<LeftTabId>('cast');
  const [avatarMode, setAvatarMode] = useState<AvatarMode>('png');
  const [appearance, setAppearance] = useState<AvatarAppearance>(
    () => AVATAR_PRESETS[initialPersona.avatarPresetId],
  );
  const [linkAvatarAndVoice, setLinkAvatarAndVoice] = useState<boolean>(true);
  const [activePersonaId, setActivePersonaId] = useState<string | null>(initialPersona.id);
  const [activeVrmId, setActiveVrmId] = useState<string | null>(null);
  const [vrmModelName, setVrmModelName] = useState<string | null>(null);
  const [vrmError, setVrmError] = useState<string | null>(null);
  const [vrmPersisted, setVrmPersisted] = useState(false);
  const [vrmStyleEnabled, setVrmStyleEnabled] = useState<boolean>(false);
  const [vrmLoadingLabel, setVrmLoadingLabel] = useState<string | null>(null);

  const [activeLive2dId, setActiveLive2dId] = useState<string | null>(null);
  const [live2dModelName, setLive2dModelName] = useState<string | null>(null);
  const [live2dError, setLive2dError] = useState<string | null>(null);
  const [live2dPersisted, setLive2dPersisted] = useState(false);
  const [live2dLoadingLabel, setLive2dLoadingLabel] = useState<string | null>(null);
  const [live2dExpressions, setLive2dExpressions] = useState<LoadedLive2DExpression[]>([]);
  const [activeLive2dExpressionId, setActiveLive2dExpressionId] = useState<string | null>(null);
  const [live2dPhysicsCount, setLive2dPhysicsCount] = useState<number>(0);

  const live2dLoadSeqRef = useRef(0);
  const live2dAbortRef = useRef<AbortController | null>(null);

  const vrmLoadSeqRef = useRef(0);
  const vrmAbortRef = useRef<AbortController | null>(null);
  const vrmStyleEnabledRef = useRef(vrmStyleEnabled);
  useEffect(() => {
    vrmStyleEnabledRef.current = vrmStyleEnabled;
  }, [vrmStyleEnabled]);

  const [pngConfig, setPngConfig] = useState<PngAvatarConfig>({
    ...DEFAULT_PNG_AVATAR_CONFIG,
    name: initialPersona.name,
  });
  const [pngHasIdle, setPngHasIdle] = useState(false);
  const [pngHasTalking, setPngHasTalking] = useState(false);
  const [pngHasBlinking, setPngHasBlinking] = useState(false);
  const [pngError, setPngError] = useState<string | null>(null);

  const [newOverlayText, setNewOverlayText] = useState('');
  const [newProfileName, setNewProfileName] = useState('');
  const [profileNotice, setProfileNotice] = useState<string | null>(null);
  const [customColor, setCustomColor] = useState('#141828');
  const [cleanMode, setCleanMode] = useState(urlConfig.cleanMode);
  const [mirrored, setMirrored] = useState(urlConfig.mirrored ?? false);
  const [showChecker, setShowChecker] = useState(true);
  const [showWebcamPip, setShowWebcamPip] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [isDraggingAsset, setIsDraggingAsset] = useState(false);
  const [snapshotSaved, setSnapshotSaved] = useState(false);
  const [calibratedFlash, setCalibratedFlash] = useState(false);
  const [hasCalibration, setHasCalibration] = useState(false);
  const [guideOpen, setGuideOpen] = useState(false);
  const [dismissedError, setDismissedError] = useState<string | null>(null);
  const [rebindingAction, setRebindingAction] = useState<string | null>(null);

  const [cameraConfig, setCameraConfig] = useState<StageCameraConfig>(DEFAULT_STAGE_CAMERA);
  const [lightingConfig, setLightingConfig] = useState<StageLightingConfig>(LIGHTING_PRESETS.studio);
  const [trackingTuning, setTrackingTuning] = useState<TrackingTuning>(DEFAULT_TRACKING_TUNING);

  const linkAvatarAndVoiceRef = useRef(linkAvatarAndVoice);
  useEffect(() => {
    linkAvatarAndVoiceRef.current = linkAvatarAndVoice;
  }, [linkAvatarAndVoice]);

  const activePersonaIdRef = useRef(activePersonaId);
  useEffect(() => {
    activePersonaIdRef.current = activePersonaId;
  }, [activePersonaId]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  const { settings, updateSettings } = useSettings();
  const [hardwareCaps] = useState(() => detectHardwareCapabilities());
  const perfBudget = useMemo(
    () => resolvePerformanceBudget(settings.performanceTier, hardwareCaps, settings.maxFps),
    [hardwareCaps, settings.maxFps, settings.performanceTier],
  );
  const perfBudgetRef = useRef(perfBudget);
  useEffect(() => {
    perfBudgetRef.current = perfBudget;
    vrmRendererRef.current?.setRenderBudget(perfBudget.stageSizePx, perfBudget.springBoneStride);
    live2dRendererRef.current?.setRenderResolution(perfBudget.stageSizePx);
  }, [perfBudget]);

  const stopStandaloneMicRef = useRef<() => void>(() => {});
  const activatePersonaAvatarRef = useRef<(persona: CharacterPersona) => Promise<void>>(
    async () => {},
  );
  const voiceApiRef = useRef<ReturnType<typeof useVoiceStudio> | null>(null);

  const voice = useVoiceStudio({
    initialOnnxModelId: initialPersona.onnxModelId,
    initialOnnxTune: initialPersona.recommendedPitch,
    initialDspPresetId: initialPersona.dspPresetId,
    initialServerSampleId: initialPersona.serverSampleId,
    lowSpecMode: perfBudget.isLowSpec,
    onnxLowMemory: perfBudget.onnxLowMemory,
    onnxLiveHop16k: perfBudget.onnxLiveHop16k,
    onBeforeMicStart: () => stopStandaloneMicRef.current(),
    onOnnxModelSelected: (modelId) => {
      if (!linkAvatarAndVoiceRef.current) return;
      const persona = findPersonaByOnnxModel(modelId, activePersonaIdRef.current);
      if (persona) {
        setActivePersonaId(persona.id);
        setAppearance(AVATAR_PRESETS[persona.avatarPresetId]);
        activeAccentRef.current = persona.accentHex;
        // Keep Live DSP preset aligned with the chosen Neural ONNX voice
        voiceApiRef.current?.applyPreset(persona.dspPresetId, false);
        void activatePersonaAvatarRef.current(persona);
      }
    },
    onDspPresetSelected: (presetId) => {
      if (!linkAvatarAndVoiceRef.current) return;
      const persona = findPersonaByDspPreset(presetId);
      if (persona) {
        setActivePersonaId(persona.id);
        setAppearance(AVATAR_PRESETS[persona.avatarPresetId]);
        activeAccentRef.current = persona.accentHex;
        // Keep Neural ONNX & AI Server voice aligned with the chosen Live DSP character
        voiceApiRef.current?.applyPersonaVoice(persona);
        void activatePersonaAvatarRef.current(persona);
      }
    },
  });
  useEffect(() => {
    voiceApiRef.current = voice;
  }, [voice]);

  const vtuber = useVtuber();
  const {
    loadModels,
    stopCamera,
    setMaxFps,
    setBodyTrackingEnabled,
    poseRef,
    setExpression,
    setBackground,
    setOverlays,
    updateHotkey,
  } = vtuber;

  const externalLipSync = useMemo(
    () => ({
      active: voice.lipSyncActive,
      analyser: voice.analysers.output,
      stream: voice.outputStream,
      label: voice.lipSyncLabel,
    }),
    [voice.lipSyncActive, voice.analysers.output, voice.outputStream, voice.lipSyncLabel],
  );
  const audioLipSync = useAudioLipSync(externalLipSync);
  const ttsMouthRef = useRef(0);
  useEffect(() => {
    stopStandaloneMicRef.current = audioLipSync.stop;
  }, [audioLipSync.stop]);

  // Local Models Library (Open-LLM-VTuber style ~/Models auto-discovery via Local AI Server)
  const [localModels, setLocalModels] = useState<LocalModelEntry[]>([]);
  const [localModelsLoading, setLocalModelsLoading] = useState(false);
  const visibleLocalModels = voice.serverInfo ? localModels : [];

  const refreshLocalModels = useCallback(async () => {
    if (!voice.serverInfo) {
      setLocalModels([]);
      return;
    }
    setLocalModelsLoading(true);
    try {
      const client = new VCServerClient(voice.serverUrl, voice.accessToken);
      const res = await client.listLocalModels();
      setLocalModels(res.models ?? []);
    } catch {
      // Optional endpoint on older servers — fail silently
    } finally {
      setLocalModelsLoading(false);
    }
  }, [voice.serverInfo, voice.serverUrl, voice.accessToken]);

  useEffect(() => {
    if (!voice.serverInfo) return;
    let cancelled = false;
    const client = new VCServerClient(voice.serverUrl, voice.accessToken);
    void client
      .listLocalModels()
      .then((res) => {
        if (!cancelled) setLocalModels(res.models ?? []);
      })
      .catch(() => {
        // Optional endpoint on older servers — fail silently
      });
    return () => {
      cancelled = true;
    };
  }, [voice.serverInfo, voice.serverUrl, voice.accessToken]);

  const handleCompanionEmotion = useCallback(
    (emotion: CompanionEmotion) => {
      if (emotion === 'happy') {
        setExpression({ eyeSmile: 0.85, angry: 0, sad: 0, relaxed: 0, eyebrowRaise: 0.2 });
      } else if (emotion === 'surprised') {
        setExpression({ eyebrowRaise: 0.9, eyeSmile: 0, angry: 0, sad: 0, relaxed: 0 });
      } else if (emotion === 'angry') {
        setExpression({ angry: 0.85, eyeSmile: 0, sad: 0, relaxed: 0, eyebrowRaise: 0 });
      } else if (emotion === 'sad') {
        setExpression({ sad: 0.85, eyeSmile: 0, angry: 0, relaxed: 0, eyebrowRaise: 0 });
      } else if (emotion === 'relaxed') {
        setExpression({ relaxed: 0.8, eyeSmile: 0.3, angry: 0, sad: 0, eyebrowRaise: 0 });
      } else {
        vtuber.resetExpression();
      }
    },
    [setExpression, vtuber],
  );

  const stageRecorder = useStageRecorder();
  const popout = usePopoutStage(STAGE_RENDER_SIZE);
  const { pushFrame: popoutPushFrame } = popout;
  const { profiles, saveProfile, deleteProfile } = useProfiles();

  // Mirror state refs for persistent 60fps RAF render loop
  const showDebugRef = useRef(settings.showDebug);
  useEffect(() => {
    showDebugRef.current = settings.showDebug;
  }, [settings.showDebug]);

  const avatarModeRef = useRef(avatarMode);
  useEffect(() => {
    avatarModeRef.current = avatarMode;
  }, [avatarMode]);

  const appearanceRef = useRef(appearance);
  useEffect(() => {
    appearanceRef.current = appearance;
    writeAppearance(appearance);
  }, [appearance]);

  const pngConfigRef = useRef(pngConfig);
  useEffect(() => {
    pngConfigRef.current = pngConfig;
  }, [pngConfig]);

  const mirroredRef = useRef(mirrored);
  useEffect(() => {
    mirroredRef.current = mirrored;
  }, [mirrored]);

  const cameraConfigRef = useRef(cameraConfig);
  useEffect(() => {
    cameraConfigRef.current = cameraConfig;
    vrmRendererRef.current?.setCameraConfig(cameraConfig);
    live2dRendererRef.current?.setCameraConfig(cameraConfig);
  }, [cameraConfig]);

  useEffect(() => {
    vrmRendererRef.current?.setLighting(lightingConfig);
  }, [lightingConfig]);

  const trackingTuningRef = useRef(trackingTuning);
  useEffect(() => {
    trackingTuningRef.current = trackingTuning;
    setBodyTrackingEnabled(trackingTuning.bodyTracking ?? true);
  }, [trackingTuning, setBodyTrackingEnabled]);

  const backgroundRef = useRef(vtuber.background);
  const backgroundValueRef = useRef(vtuber.backgroundValue);
  useEffect(() => {
    backgroundRef.current = vtuber.background;
    backgroundValueRef.current = vtuber.backgroundValue;
    if (vtuber.background === 'image' && /^data:image\//i.test(vtuber.backgroundValue)) {
      const img = new Image();
      img.onload = () => {
        bgImageElRef.current = img;
      };
      img.src = vtuber.backgroundValue;
    } else {
      bgImageElRef.current = null;
    }
  }, [vtuber.background, vtuber.backgroundValue]);

  const recordingRef = useRef(stageRecorder.isRecording);
  useEffect(() => {
    recordingRef.current = stageRecorder.isRecording;
  }, [stageRecorder.isRecording]);

  const popoutOpenRef = useRef(popout.isOpen);
  useEffect(() => {
    popoutOpenRef.current = popout.isOpen;
  }, [popout.isOpen]);

  const isLoadedRef = useRef(vtuber.isLoaded);
  useEffect(() => {
    isLoadedRef.current = vtuber.isLoaded;
  }, [vtuber.isLoaded]);

  useEffect(() => {
    if (urlConfig.background) {
      setBackground(urlConfig.background.type, urlConfig.background.value);
    }
  }, [urlConfig.background, setBackground]);

  const startTracking = useCallback(() => {
    const video = videoRef.current;
    if (!video) return;
    setDismissedError(null);
    if (perfBudget.isLowSpec) {
      vtuber.setUseWorker(true);
    }
    void loadModels(video, {
      delegate: settings.delegate,
      deviceId: settings.deviceId ?? undefined,
      cameraWidth: perfBudget.cameraWidth,
      cameraHeight: perfBudget.cameraHeight,
      cameraFps: perfBudget.cameraFps,
    });
  }, [
    loadModels,
    perfBudget.cameraFps,
    perfBudget.cameraHeight,
    perfBudget.cameraWidth,
    perfBudget.isLowSpec,
    settings.delegate,
    settings.deviceId,
    vtuber,
  ]);

  useEffect(() => {
    if (!settings.autoStart || urlConfig.disableAutoCam || initStarted.current) return;
    initStarted.current = true;
    startTracking();
  }, [settings.autoStart, urlConfig.disableAutoCam, startTracking]);

  useEffect(() => {
    setMaxFps(Math.min(settings.maxFps, perfBudget.stageMaxFps));
  }, [perfBudget.stageMaxFps, settings.maxFps, setMaxFps]);

  const restartWith = useCallback(
    (next: {
      delegate?: InferenceDelegate;
      deviceId?: string | null;
      performanceTier?: PerformanceTier;
    }) => {
      updateSettings(next);
      if (!vtuber.isLoaded) return;
      const video = videoRef.current;
      if (!video) return;
      const delegate = next.delegate ?? settings.delegate;
      const deviceId = next.deviceId === undefined ? settings.deviceId : next.deviceId;
      const nextBudget = next.performanceTier
        ? resolvePerformanceBudget(next.performanceTier, hardwareCaps, settings.maxFps)
        : perfBudget;
      void loadModels(video, {
        delegate,
        deviceId: deviceId ?? undefined,
        cameraWidth: nextBudget.cameraWidth,
        cameraHeight: nextBudget.cameraHeight,
        cameraFps: nextBudget.cameraFps,
      });
    },
    [
      hardwareCaps,
      loadModels,
      perfBudget,
      settings.delegate,
      settings.deviceId,
      settings.maxFps,
      updateSettings,
      vtuber.isLoaded,
    ],
  );

  const handleToggleLowSpecMode = useCallback(() => {
    const enablingLow = !perfBudget.isLowSpec;
    const nextTier: PerformanceTier = enablingLow ? 'low' : 'balanced';
    restartWith({ performanceTier: nextTier });
    if (enablingLow) {
      vtuber.setUseWorker(true);
      void voice.handleApplyLowEndVoiceMode();
    }
  }, [perfBudget.isLowSpec, restartWith, voice, vtuber]);

  // Instant cached portrait loader for 2.5D mode & graceful loading preview
  const activatePersonaPortrait = useCallback(
    async (persona: CharacterPersona, switchToPng = false) => {
      if (!persona.portraitUrl) return;
      setPngError(null);
      try {
        let img = portraitCacheRef.current.get(persona.portraitUrl);
        if (!img) {
          img = await loadImageElement(persona.portraitUrl);
          portraitCacheRef.current.set(persona.portraitUrl, img);
        }
        pngSpritesRef.current = { idle: img, talking: null, blinking: null };
        pngBlobsRef.current = { name: persona.name, idle: null, talking: null, blinking: null };
        activeAccentRef.current = persona.accentHex;
        setPngHasIdle(true);
        setPngHasTalking(false);
        setPngHasBlinking(false);
        setPngConfig((prev) => ({ ...prev, name: persona.name }));
        if (switchToPng) setAvatarMode('png');
      } catch (err) {
        setPngError(err instanceof Error ? err.message : String(err));
      }
    },
    [],
  );

  // Load any verified built-in 3D VRM model (with browser Cache API + instant style reuse)
  const activateBuiltInVrm = useCallback(
    async (
      vrmModelId: string,
      style: VrmCharacterStyle | null,
      displayName: string,
    ): Promise<'loaded' | 'aborted' | 'failed'> => {
      const renderer = vrmRendererRef.current;
      const entry = getBuiltInVrmById(vrmModelId);
      if (!renderer || !entry) return 'failed';
      if (!renderer.hasWebGL()) {
        setVrmError('WebGL 3D context is unavailable in this browser — using 2.5D mode.');
        setVrmLoadingLabel(null);
        return 'failed';
      }

      // Fast path: base 3D rig is already loaded in WebGL — just swap cosplay styling in <20ms!
      if (renderer.isReady() && renderer.getLoadedModelKey() === vrmModelId) {
        renderer.applyCharacterStyle(style);
        setActiveVrmId(vrmModelId);
        setVrmModelName(displayName);
        setVrmPersisted(false);
        setVrmError(null);
        setVrmLoadingLabel(null);
        setAvatarMode('vrm');
        return 'loaded';
      }

      const seq = ++vrmLoadSeqRef.current;
      vrmAbortRef.current?.abort();
      const abort = new AbortController();
      vrmAbortRef.current = abort;

      setVrmError(null);
      setVrmLoadingLabel(`Loading 3D VRM (${displayName})...`);

      try {
        const blobUrl = await fetchCachedVrmBlobUrl(
          entry.url,
          (loaded, total) => {
            if (seq !== vrmLoadSeqRef.current) return;
            if (total && total > 0) {
              const pct = Math.min(100, Math.round((loaded / total) * 100));
              setVrmLoadingLabel(`Loading 3D VRM (${displayName}) · ${pct}%`);
            } else {
              const mb = (loaded / (1024 * 1024)).toFixed(1);
              setVrmLoadingLabel(`Loading 3D VRM (${displayName}) · ${mb} MB`);
            }
          },
          abort.signal,
          entry.fallbackUrl,
        );

        if (seq !== vrmLoadSeqRef.current) {
          URL.revokeObjectURL(blobUrl);
          return 'aborted';
        }

        setVrmLoadingLabel(`Initializing 3D Rig (${displayName})...`);
        const ok = await renderer.loadModel(blobUrl, vrmModelId);
        if (seq !== vrmLoadSeqRef.current) {
          URL.revokeObjectURL(blobUrl);
          return 'aborted';
        }

        if (ok) {
          if (vrmObjectUrlRef.current) URL.revokeObjectURL(vrmObjectUrlRef.current);
          vrmObjectUrlRef.current = blobUrl;
          renderer.setCameraConfig(cameraConfigRef.current);
          renderer.applyCharacterStyle(style);
          setActiveVrmId(vrmModelId);
          setVrmModelName(displayName);
          setVrmPersisted(false);
          setVrmLoadingLabel(null);
          setAvatarMode('vrm');
          // Greet the browser visitor with a lively 3D wave & hair physics settle
          physicsControllerRef.current.triggerMotion('wave');
          return 'loaded';
        }
        URL.revokeObjectURL(blobUrl);
        const detail = renderer.getLastError();
        setVrmError(`3D VRM failed${detail ? `: ${detail}` : ''}`);
        setVrmLoadingLabel(null);
        return 'failed';
      } catch (err) {
        if (abort.signal.aborted || seq !== vrmLoadSeqRef.current) return 'aborted';
        setVrmError(err instanceof Error ? err.message : String(err));
        setVrmLoadingLabel(null);
        return 'failed';
      }
    },
    [],
  );

  // Load any verified built-in Live2D Cubism (VTube Studio) model with Cache API persistence
  const activateBuiltInLive2d = useCallback(
    async (live2dModelId: string, displayName?: string): Promise<'loaded' | 'aborted' | 'failed'> => {
      const renderer = live2dRendererRef.current;
      const entry = getBuiltInLive2DById(live2dModelId);
      if (!renderer || !entry) return 'failed';

      if (renderer.isReady() && renderer.getLoadedKey() === live2dModelId) {
        setActiveLive2dId(live2dModelId);
        setLive2dModelName(displayName ?? entry.name);
        setLive2dPersisted(false);
        setLive2dError(null);
        setLive2dLoadingLabel(null);
        setAvatarMode('live2d');
        return 'loaded';
      }

      const seq = ++live2dLoadSeqRef.current;
      live2dAbortRef.current?.abort();
      const abort = new AbortController();
      live2dAbortRef.current = abort;

      const labelName = displayName ?? entry.name;
      setLive2dError(null);
      setLive2dLoadingLabel(`Loading Live2D (${labelName})…`);

      try {
        const bundle = await loadLive2DBundleFromUrl(
          entry.url,
          (step, pct) => {
            if (seq !== live2dLoadSeqRef.current) return;
            setLive2dLoadingLabel(`Loading Live2D (${labelName}) · ${step} ${pct}%`);
          },
          abort.signal,
          entry.fallbackUrl,
          labelName,
        );
        if (seq !== live2dLoadSeqRef.current) return 'aborted';

        setLive2dLoadingLabel(`Compiling .moc3 Rig (${labelName})…`);
        const ok = await renderer.loadBundle(bundle, live2dModelId);
        if (seq !== live2dLoadSeqRef.current) return 'aborted';

        if (ok) {
          renderer.setCameraConfig(cameraConfigRef.current);
          setActiveLive2dId(live2dModelId);
          setLive2dModelName(labelName);
          setLive2dPersisted(false);
          setLive2dExpressions(renderer.getExpressions());
          setActiveLive2dExpressionId(null);
          setLive2dPhysicsCount(renderer.getPhysicsRigCount());
          setLive2dLoadingLabel(null);
          setAvatarMode('live2d');
          physicsControllerRef.current.triggerMotion('wave');
          return 'loaded';
        }
        const detail = renderer.getLastError();
        setLive2dError(`Live2D failed${detail ? `: ${detail}` : ''}`);
        setLive2dLoadingLabel(null);
        return 'failed';
      } catch (err) {
        if (abort.signal.aborted || seq !== live2dLoadSeqRef.current) return 'aborted';
        setLive2dError(err instanceof Error ? err.message : String(err));
        setLive2dLoadingLabel(null);
        return 'failed';
      }
    },
    [],
  );

  const activatePersonaAvatar = useCallback(
    async (persona: CharacterPersona, forceMode?: AvatarMode) => {
      const targetMode = forceMode ?? avatarModeRef.current;
      if (persona.portraitUrl) {
        void activatePersonaPortrait(persona, targetMode === 'png');
      }
      if (targetMode === 'live2d') {
        const status = await activateBuiltInLive2d(persona.live2dModelId, persona.name);
        if (status === 'failed' && persona.portraitUrl) {
          setAvatarMode('png');
        }
      } else if (targetMode === 'vrm') {
        const status = await activateBuiltInVrm(
          persona.vrmModelId,
          vrmStyleEnabledRef.current ? persona.vrmStyle : null,
          persona.name,
        );
        if (status === 'failed' && persona.portraitUrl) {
          setAvatarMode('png');
        }
      } else if (targetMode === 'studio') {
        setAvatarMode('studio');
      }
    },
    [activateBuiltInLive2d, activateBuiltInVrm, activatePersonaPortrait],
  );

  useEffect(() => {
    activatePersonaAvatarRef.current = activatePersonaAvatar;
  }, [activatePersonaAvatar]);

  // ---- Model Hub: fetch any built-in VRM rig straight into the live 3D renderer ----
  const handleLoadBuiltInVrm = useCallback(
    (model: BuiltInVrmModel) => {
      setActivePersonaId(null);
      setVrmStyleEnabled(false);
      vrmStyleEnabledRef.current = false;
      void activateBuiltInVrm(model.id, null, model.name);
      if (linkAvatarAndVoiceRef.current) {
        voice.applyModelVoice({
          dspPresetId: model.defaultDspPresetId,
          onnxModelId: model.defaultOnnxModelId,
          pitch: model.defaultPitch,
          displayName: model.name,
        });
      }
    },
    [activateBuiltInVrm, voice],
  );

  const loadPngSpriteBlob = useCallback(
    async (slot: 'idle' | 'talking' | 'blinking', blob: Blob): Promise<boolean> => {
      const nextUrl = URL.createObjectURL(blob);
      try {
        const img = await loadImageElement(nextUrl);
        const prevUrl = pngUrlsRef.current[slot];
        if (prevUrl) URL.revokeObjectURL(prevUrl);
        pngUrlsRef.current[slot] = nextUrl;
        pngSpritesRef.current[slot] = img;
        pngBlobsRef.current[slot] = blob;
        if (slot === 'idle') setPngHasIdle(true);
        if (slot === 'talking') setPngHasTalking(true);
        if (slot === 'blinking') setPngHasBlinking(true);
        return true;
      } catch {
        URL.revokeObjectURL(nextUrl);
        return false;
      }
    },
    [],
  );

  // Clicking ANY Anime Cast character displays their authentic illustrated 2.5D character rig + paired voice!
  const handleSelectPersona = useCallback(
    (persona: CharacterPersona) => {
      setActivePersonaId(persona.id);
      setAppearance(AVATAR_PRESETS[persona.avatarPresetId]);
      activeAccentRef.current = persona.accentHex;
      physicsControllerRef.current.addImpulse(2.1, 2.8);
      if (persona.portraitUrl) {
        void activatePersonaPortrait(persona, true);
      } else {
        void activatePersonaAvatar(persona);
      }
      if (linkAvatarAndVoice) {
        voice.applyPersonaVoice(persona);
      }
    },
    [activatePersonaAvatar, activatePersonaPortrait, linkAvatarAndVoice, voice],
  );

  const handleTriggerMotion = useCallback((preset: MotionPresetId) => {
    physicsControllerRef.current.triggerMotion(preset);
  }, []);

  const handleUpdateTuning = useCallback((patch: Partial<TrackingTuning>) => {
    setTrackingTuning((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleToggleVrmStyle = useCallback(
    (enabled: boolean) => {
      setVrmStyleEnabled(enabled);
      vrmStyleEnabledRef.current = enabled;
      const persona = getPersonaById(activePersonaId ?? '') ?? DEFAULT_PERSONA;
      vrmRendererRef.current?.applyCharacterStyle(enabled ? persona.vrmStyle : null);
    },
    [activePersonaId],
  );

  const handleSelectBuiltInVrm = useCallback(
    (model: BuiltInVrmModel) => {
      setActivePersonaId(null);
      setVrmStyleEnabled(false);
      vrmStyleEnabledRef.current = false;
      void activateBuiltInVrm(model.id, null, model.name);
      if (linkAvatarAndVoiceRef.current) {
        voice.applyModelVoice({
          dspPresetId: model.defaultDspPresetId,
          onnxModelId: model.defaultOnnxModelId,
          pitch: model.defaultPitch,
          displayName: model.name,
        });
      }
    },
    [activateBuiltInVrm, voice],
  );

  const handleSelectBuiltInLive2d = useCallback(
    (model: BuiltInLive2DModel) => {
      setActivePersonaId(null);
      void activateBuiltInLive2d(model.id, model.name);
      if (linkAvatarAndVoiceRef.current) {
        voice.applyModelVoice({
          dspPresetId: model.defaultDspPresetId,
          onnxModelId: model.defaultOnnxModelId,
          pitch: model.defaultPitch,
          displayName: model.name,
        });
      }
    },
    [activateBuiltInLive2d, voice],
  );

  const handleSelectLive2dExpression = useCallback((expressionId: string | null) => {
    const renderer = live2dRendererRef.current;
    if (!renderer) return;
    renderer.setExpression(expressionId);
    setActiveLive2dExpressionId(renderer.getActiveExpressionId());
  }, []);

  const handleSelectAvatarMode = useCallback(
    (nextMode: AvatarMode) => {
      setAvatarMode(nextMode);
      const selectedPersona = activePersonaId ? getPersonaById(activePersonaId) : undefined;
      const persona = selectedPersona ?? DEFAULT_PERSONA;

      if (nextMode === 'live2d') {
        const l2d = live2dRendererRef.current;
        const needsLoad =
          !l2d?.isReady() ||
          (Boolean(selectedPersona) && l2d.getLoadedKey() !== persona.live2dModelId);
        if (needsLoad) {
          void activateBuiltInLive2d(
            persona.live2dModelId,
            selectedPersona ? persona.name : undefined,
          );
        }
      } else if (nextMode === 'vrm') {
        const vrm = vrmRendererRef.current;
        const needsLoad =
          !vrm?.isReady() ||
          (Boolean(selectedPersona) && vrm.getLoadedModelKey() !== persona.vrmModelId);
        if (needsLoad) {
          void activateBuiltInVrm(
            persona.vrmModelId,
            vrmStyleEnabledRef.current ? persona.vrmStyle : null,
            persona.name,
          );
        } else if (selectedPersona && vrm?.isReady()) {
          vrm.applyCharacterStyle(vrmStyleEnabledRef.current ? persona.vrmStyle : null);
          setVrmModelName(persona.name);
        }
      } else if (nextMode === 'png' && persona.portraitUrl) {
        const needsPortrait =
          !pngSpritesRef.current.idle ||
          (Boolean(selectedPersona) && pngBlobsRef.current.name !== persona.name);
        if (needsPortrait) {
          void activatePersonaPortrait(persona, true);
        }
      }
    },
    [activateBuiltInLive2d, activateBuiltInVrm, activatePersonaPortrait, activePersonaId],
  );

  const handleChangeAppearance = useCallback(
    (next: AvatarAppearance) => {
      setAppearance(next);
      const matched = findPersonaByAvatarPreset(next.presetId);
      setActivePersonaId(matched?.id ?? null);
      if (matched) {
        activeAccentRef.current = matched.accentHex;
      }
      if (linkAvatarAndVoice && matched) {
        voice.applyPersonaVoice(matched);
      }
    },
    [linkAvatarAndVoice, voice],
  );

  // Initialize VRM 3D renderer + auto-load real 3D VRM VTuber (or user's saved custom VRM) on mount
  useEffect(() => {
    const pngUrlBucket = pngUrlsRef.current;
    let cancelled = false;

    // Dedicated offscreen WebGL canvas per renderer instance so React StrictMode
    // mount/cleanup/remount never shares or invalidates a live WebGL2 context.
    const renderer = new VRMCharacterRenderer(undefined, STAGE_RENDER_SIZE);
    vrmRendererRef.current = renderer;
    renderer.setLighting(LIGHTING_PRESETS.studio);

    const l2dRenderer = new Live2DCubismRenderer(STAGE_RENDER_SIZE);
    live2dRendererRef.current = l2dRenderer;

    void (async () => {
      // Restore user's explicitly saved custom VTube Studio (.zip), .vrm, or .png model if present
      if (!urlConfig.avatarPreset) {
        const savedLive2d = await loadLive2dAsset();
        if (!cancelled && savedLive2d) {
          try {
            const zipBuf = await savedLive2d.zipBlob.arrayBuffer();
            const bundle = loadLive2DBundleFromZipBytes(new Uint8Array(zipBuf), savedLive2d.name);
            const ok = await l2dRenderer.loadBundle(bundle, `custom-l2d:${savedLive2d.name}`);
            if (!cancelled && ok) {
              l2dRenderer.setCameraConfig(cameraConfigRef.current);
              setActiveLive2dId(null);
              setLive2dModelName(bundle.name);
              setLive2dPersisted(true);
              setLive2dExpressions(l2dRenderer.getExpressions());
              setActiveLive2dExpressionId(null);
              setLive2dPhysicsCount(l2dRenderer.getPhysicsRigCount());
              setAvatarMode('live2d');
              physicsControllerRef.current.triggerMotion('wave');
              return;
            }
          } catch {
            // Saved archive corrupt — continue to VRM / PNG check
          }
        }

        const savedVrm = await loadVrmAsset();
        if (!cancelled && savedVrm) {
          const blobUrl = URL.createObjectURL(savedVrm.blob);
          const ok = await renderer.loadModel(blobUrl, `custom:${savedVrm.name}`);
          if (cancelled) {
            URL.revokeObjectURL(blobUrl);
            return;
          }
          if (ok) {
            vrmObjectUrlRef.current = blobUrl;
            renderer.setCameraConfig(cameraConfigRef.current);
            setActiveVrmId(null);
            setVrmModelName(savedVrm.name);
            setVrmPersisted(true);
            setVrmStyleEnabled(false);
            setAvatarMode('vrm');
            physicsControllerRef.current.triggerMotion('wave');
            return;
          }
          URL.revokeObjectURL(blobUrl);
        }

        const savedPng = await loadPngAsset();
        if (!cancelled && savedPng) {
          const idleOk = await loadPngSpriteBlob('idle', savedPng.idle);
          if (idleOk && !cancelled) {
            pngBlobsRef.current.name = savedPng.name;
            setPngConfig((prev) => ({ ...prev, name: savedPng.name }));
            if (savedPng.talking) await loadPngSpriteBlob('talking', savedPng.talking);
            if (savedPng.blinking) await loadPngSpriteBlob('blinking', savedPng.blinking);
            setAvatarMode('png');
            physicsControllerRef.current.triggerMotion('wave');
            return;
          }
        }
      }

      // Default boot: display authentic 2.5D portrait immediately (fast & Eco-friendly), or load 3D VRM when in VRM mode
      if (!cancelled && avatarModeRef.current === 'vrm') {
        const status = await activateBuiltInVrm(
          initialPersona.vrmModelId,
          vrmStyleEnabledRef.current ? initialPersona.vrmStyle : null,
          initialPersona.name,
        );
        if (!cancelled && status === 'failed') {
          setAvatarMode(pngSpritesRef.current.idle ? 'png' : 'studio');
        }
      } else if (!cancelled && initialPersona.portraitUrl) {
        await activatePersonaPortrait(initialPersona, true);
        if (!cancelled) {
          physicsControllerRef.current.triggerMotion('wave');
        }
      } else if (!cancelled) {
        setAvatarMode('studio');
      }
    })();

    return () => {
      cancelled = true;
      vrmAbortRef.current?.abort();
      live2dAbortRef.current?.abort();
      if (vrmObjectUrlRef.current) {
        URL.revokeObjectURL(vrmObjectUrlRef.current);
        vrmObjectUrlRef.current = null;
      }
      if (pngUrlBucket.idle) URL.revokeObjectURL(pngUrlBucket.idle);
      if (pngUrlBucket.talking) URL.revokeObjectURL(pngUrlBucket.talking);
      if (pngUrlBucket.blinking) URL.revokeObjectURL(pngUrlBucket.blinking);
      if (vrmRendererRef.current === renderer) {
        vrmRendererRef.current = null;
      }
      if (live2dRendererRef.current === l2dRenderer) {
        live2dRendererRef.current = null;
      }
      renderer.destroy();
      l2dRenderer.destroy();
    };
  }, [activateBuiltInVrm, activatePersonaPortrait, initialPersona, loadPngSpriteBlob, urlConfig.avatarPreset]);

  const loadCustomLive2dZipBytes = useCallback(
    async (zipBytes: Uint8Array, sourceName: string): Promise<boolean> => {
      const renderer = live2dRendererRef.current;
      if (!renderer) {
        setLive2dError('Live2D WebGL renderer is unavailable in this browser.');
        return false;
      }
      if (zipBytes.byteLength > MAX_LIVE2D_BYTES) {
        setLive2dError('Live2D archive exceeds 150 MB browser storage limit.');
        return false;
      }
      setLive2dError(null);
      setLive2dLoadingLabel(`Unpacking VTube Studio model (${sourceName})…`);
      try {
        const bundle = loadLive2DBundleFromZipBytes(zipBytes, sourceName);
        setLive2dLoadingLabel(`Compiling .moc3 Rig (${bundle.name})…`);
        const ok = await renderer.loadBundle(bundle, `custom-l2d:${bundle.name}:${Date.now()}`);
        if (!ok) {
          const detail = renderer.getLastError();
          setLive2dError(`Could not load "${bundle.name}"${detail ? `: ${detail}` : '.'}`);
          setLive2dLoadingLabel(null);
          return false;
        }
        renderer.setCameraConfig(cameraConfigRef.current);
        setActiveLive2dId(null);
        setLive2dModelName(bundle.name);
        setLive2dExpressions(renderer.getExpressions());
        setActiveLive2dExpressionId(null);
        setLive2dPhysicsCount(renderer.getPhysicsRigCount());
        setLive2dLoadingLabel(null);
        setAvatarMode('live2d');
        physicsControllerRef.current.triggerMotion('wave');

        const blobCopy = new Uint8Array(zipBytes.byteLength);
        blobCopy.set(zipBytes);
        const persisted = await saveLive2dAsset(
          bundle.name,
          new Blob([blobCopy], { type: 'application/zip' }),
        );
        setLive2dPersisted(persisted);
        return true;
      } catch (err) {
        setLive2dError(err instanceof Error ? err.message : String(err));
        setLive2dLoadingLabel(null);
        return false;
      }
    },
    [],
  );

  const handleLive2dZipUpload = useCallback(
    async (file: File | undefined) => {
      if (!file) return;
      if (!file.name.toLowerCase().endsWith('.zip')) {
        if (file.name.toLowerCase().endsWith('.rar')) {
          setLive2dError(
            'RAR archives cannot be extracted directly in browsers — extract the folder once and drag the extracted folder (or re-zip as .zip) onto the stage.',
          );
        } else {
          setLive2dError('Please select a VTube Studio / Live2D .zip archive (or use Folder).');
        }
        setAvatarMode('live2d');
        return;
      }
      const buf = await file.arrayBuffer();
      await loadCustomLive2dZipBytes(new Uint8Array(buf), file.name);
    },
    [loadCustomLive2dZipBytes],
  );

  const handleLive2dFolderFiles = useCallback(
    async (entries: Array<{ path: string; file: File }>, label = 'VTube Model Folder') => {
      if (entries.length === 0) return;
      setLive2dError(null);
      setLive2dLoadingLabel(`Packing ${entries.length} files…`);
      try {
        const zipBytes = await packFileListToLive2DZip(entries);
        await loadCustomLive2dZipBytes(zipBytes, label);
      } catch (err) {
        setLive2dError(err instanceof Error ? err.message : String(err));
        setLive2dLoadingLabel(null);
      }
    },
    [loadCustomLive2dZipBytes],
  );

  const handleLoadLive2dUrl = useCallback(async (rawUrl: string) => {
    const renderer = live2dRendererRef.current;
    if (!renderer) return;
    if (!/^https?:\/\//i.test(rawUrl)) {
      setLive2dError('Please enter an https:// URL pointing to a .model3.json file.');
      return;
    }
    const seq = ++live2dLoadSeqRef.current;
    live2dAbortRef.current?.abort();
    const abort = new AbortController();
    live2dAbortRef.current = abort;

    setLive2dError(null);
    setLive2dLoadingLabel('Fetching .model3.json URL…');
    try {
      const bundle = await loadLive2DBundleFromUrl(
        rawUrl,
        (step, pct) => {
          if (seq !== live2dLoadSeqRef.current) return;
          setLive2dLoadingLabel(`${step} ${pct}%`);
        },
        abort.signal,
      );
      if (seq !== live2dLoadSeqRef.current) return;
      const ok = await renderer.loadBundle(bundle, `url:${rawUrl}`);
      if (seq !== live2dLoadSeqRef.current) return;
      if (ok) {
        renderer.setCameraConfig(cameraConfigRef.current);
        setActiveLive2dId(null);
        setLive2dModelName(bundle.name);
        setLive2dPersisted(false);
        setLive2dExpressions(renderer.getExpressions());
        setActiveLive2dExpressionId(null);
        setLive2dPhysicsCount(renderer.getPhysicsRigCount());
        setLive2dLoadingLabel(null);
        setAvatarMode('live2d');
        physicsControllerRef.current.triggerMotion('wave');
      } else {
        const detail = renderer.getLastError();
        setLive2dError(`Failed to load Live2D URL${detail ? `: ${detail}` : ''}`);
        setLive2dLoadingLabel(null);
      }
    } catch (err) {
      if (abort.signal.aborted || seq !== live2dLoadSeqRef.current) return;
      setLive2dError(err instanceof Error ? err.message : String(err));
      setLive2dLoadingLabel(null);
    }
  }, []);

  const handleLive2dReset = useCallback(() => {
    live2dRendererRef.current?.unloadModel();
    setActiveLive2dId(null);
    setLive2dModelName(null);
    setLive2dLoadingLabel(null);
    setLive2dError(null);
    setLive2dPersisted(false);
    setLive2dExpressions([]);
    setActiveLive2dExpressionId(null);
    setLive2dPhysicsCount(0);
    void clearLive2dAsset();
    const persona = getPersonaById(activePersonaId ?? '') ?? DEFAULT_PERSONA;
    void activateBuiltInLive2d(persona.live2dModelId);
  }, [activateBuiltInLive2d, activePersonaId]);

  const handleVrmUpload = useCallback(async (file: File | undefined) => {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.vrm')) {
      setVrmError('Please select a .vrm avatar file.');
      return;
    }
    if (file.size > MAX_VRM_BYTES) {
      setVrmError('VRM file exceeds 150 MB browser storage limit.');
      return;
    }
    const renderer = vrmRendererRef.current;
    if (!renderer) {
      setVrmError('VRM WebGL 3D renderer is unavailable in this browser.');
      return;
    }
    setVrmError(null);
    const nextUrl = URL.createObjectURL(file);
    const ok = await renderer.loadModel(nextUrl, `custom:${file.name}`);
    if (ok) {
      if (vrmObjectUrlRef.current) URL.revokeObjectURL(vrmObjectUrlRef.current);
      vrmObjectUrlRef.current = nextUrl;
      renderer.setCameraConfig(cameraConfigRef.current);
      setActiveVrmId(null);
      setVrmModelName(file.name);
      setVrmStyleEnabled(false);
      setAvatarMode('vrm');
      const persisted = await saveVrmAsset(file.name, file);
      setVrmPersisted(persisted);
    } else {
      URL.revokeObjectURL(nextUrl);
      const detail = renderer.getLastError();
      setVrmError(`Could not load "${file.name}"${detail ? `: ${detail}` : '.'}`);
    }
  }, []);

  const handleVrmReset = useCallback(() => {
    if (vrmObjectUrlRef.current) {
      URL.revokeObjectURL(vrmObjectUrlRef.current);
      vrmObjectUrlRef.current = null;
    }
    vrmRendererRef.current?.unloadModel();
    setActiveVrmId(null);
    setVrmModelName(null);
    setActiveVrmId(null);
    setVrmLoadingLabel(null);
    setVrmError(null);
    setVrmPersisted(false);
    void clearVrmAsset();
    const persona = getPersonaById(activePersonaId ?? '') ?? DEFAULT_PERSONA;
    setVrmStyleEnabled(true);
    vrmStyleEnabledRef.current = true;
    void activateBuiltInVrm(persona.vrmModelId, persona.vrmStyle, persona.name);
  }, [activateBuiltInVrm, activePersonaId]);

  const handlePngUpload = useCallback(
    async (slot: 'idle' | 'talking' | 'blinking', file: File | undefined) => {
      if (!file) return;
      if (!file.type.startsWith('image/')) {
        setPngError('Please select a PNG, WebP, or JPG image file.');
        return;
      }
      if (file.size > MAX_PNG_BYTES) {
        setPngError('Image exceeds 15 MB limit.');
        return;
      }
      setPngError(null);
      const ok = await loadPngSpriteBlob(slot, file);
      if (!ok) {
        setPngError(`Could not decode "${file.name}".`);
        return;
      }
      if (slot === 'idle') {
        const cleanName = file.name.replace(/\.[^.]+$/, '');
        pngBlobsRef.current.name = cleanName;
        setPngConfig((prev) => ({ ...prev, name: cleanName }));
        setAvatarMode('png');
      }
      const blobs = pngBlobsRef.current;
      if (blobs.idle) {
        void savePngAsset({
          name: blobs.name || 'Custom PNG',
          idle: blobs.idle,
          talking: blobs.talking,
          blinking: blobs.blinking,
        });
      }
    },
    [loadPngSpriteBlob],
  );

  const handleClearPngSlot = useCallback((slot: 'idle' | 'talking' | 'blinking') => {
    if (slot === 'idle') {
      for (const key of ['idle', 'talking', 'blinking'] as const) {
        const url = pngUrlsRef.current[key];
        if (url) URL.revokeObjectURL(url);
        pngUrlsRef.current[key] = null;
        pngSpritesRef.current[key] = null;
        pngBlobsRef.current[key] = null;
      }
      pngBlobsRef.current.name = '';
      setPngHasIdle(false);
      setPngHasTalking(false);
      setPngHasBlinking(false);
      setPngConfig((prev) => ({ ...prev, name: '' }));
      void clearPngAsset();
      setAvatarMode(vrmRendererRef.current?.isReady() ? 'vrm' : 'studio');
      return;
    }
    const url = pngUrlsRef.current[slot];
    if (url) URL.revokeObjectURL(url);
    pngUrlsRef.current[slot] = null;
    pngSpritesRef.current[slot] = null;
    pngBlobsRef.current[slot] = null;
    if (slot === 'talking') setPngHasTalking(false);
    if (slot === 'blinking') setPngHasBlinking(false);
    const blobs = pngBlobsRef.current;
    if (blobs.idle) {
      void savePngAsset({
        name: blobs.name || 'Custom PNG',
        idle: blobs.idle,
        talking: blobs.talking,
        blinking: blobs.blinking,
      });
    }
  }, []);

  const handleCalibrate = useCallback(() => {
    const raw = poseRef.current;
    if (raw) {
      calibrationRef.current = captureCalibration(raw);
    }
    vrmRendererRef.current?.calibrateHead();
    setHasCalibration(true);
    setCalibratedFlash(true);
    window.setTimeout(() => setCalibratedFlash(false), 1500);
  }, [poseRef]);

  const handleResetCalibration = useCallback(() => {
    calibrationRef.current = null;
    vrmRendererRef.current?.resetCalibration();
    setHasCalibration(false);
  }, []);

  const renderCompositeFrame = useCallback((): HTMLCanvasElement | null => {
    const stage = overlayCanvasRef.current;
    if (!stage) return null;
    let comp = compositeCanvasRef.current;
    if (!comp) {
      comp = document.createElement('canvas');
      comp.width = STAGE_RENDER_SIZE;
      comp.height = STAGE_RENDER_SIZE;
      compositeCanvasRef.current = comp;
    }
    const ctx = comp.getContext('2d');
    if (!ctx) return null;
    drawStageBackdrop(
      ctx,
      STAGE_RENDER_SIZE,
      STAGE_RENDER_SIZE,
      backgroundRef.current,
      backgroundValueRef.current,
      bgImageElRef.current,
    );
    ctx.drawImage(stage, 0, 0, STAGE_RENDER_SIZE, STAGE_RENDER_SIZE);
    return comp;
  }, []);

  const handleSnapshot = useCallback(() => {
    const comp = renderCompositeFrame();
    if (!comp) return;
    const link = document.createElement('a');
    link.download = `kagevox-${Date.now()}.png`;
    link.href = comp.toDataURL('image/png');
    link.click();
    setSnapshotSaved(true);
    window.setTimeout(() => setSnapshotSaved(false), 1800);
  }, [renderCompositeFrame]);

  const handleToggleRecording = useCallback(() => {
    if (stageRecorder.isRecording) {
      stageRecorder.stopRecording();
      return;
    }
    const comp = renderCompositeFrame();
    stageRecorder.startRecording(comp, audioLipSync.recordingStreamRef.current);
  }, [stageRecorder, renderCompositeFrame, audioLipSync.recordingStreamRef]);

  const toggleFullscreen = useCallback(() => {
    const el = stageContainerRef.current;
    if (!el) return;
    if (!document.fullscreenElement) {
      void el.requestFullscreen?.().catch(() => {});
    } else {
      void document.exitFullscreen?.().catch(() => {});
    }
  }, []);

  useEffect(() => {
    const onFsChange = () => setIsFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener('fullscreenchange', onFsChange);
    return () => document.removeEventListener('fullscreenchange', onFsChange);
  }, []);

  useEffect(() => {
    if (!rebindingAction) return;
    const onCapture = (e: KeyboardEvent) => {
      e.preventDefault();
      e.stopPropagation();
      if (e.key === 'Escape') {
        setRebindingAction(null);
        return;
      }
      if (['Shift', 'Control', 'Alt', 'Meta'].includes(e.key)) return;
      updateHotkey(rebindingAction, e.key);
      setRebindingAction(null);
    };
    window.addEventListener('keydown', onCapture, true);
    return () => window.removeEventListener('keydown', onCapture, true);
  }, [rebindingAction, updateHotkey]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (rebindingAction || guideOpen) return;
      const target = e.target as HTMLElement | null;
      if (target && /^(INPUT|SELECT|TEXTAREA)$/.test(target.tagName)) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const key = e.key.toLowerCase();
      if (key === 'c') {
        e.preventDefault();
        handleCalibrate();
      } else if (key === '5') {
        e.preventDefault();
        physicsControllerRef.current.triggerMotion('bounce');
      } else if (key === '6') {
        e.preventDefault();
        physicsControllerRef.current.triggerMotion('nod');
      } else if (key === '7') {
        e.preventDefault();
        physicsControllerRef.current.triggerMotion('wave');
      } else if (key === '8') {
        e.preventDefault();
        physicsControllerRef.current.triggerMotion('tilt');
      } else if (key === 'g') {
        e.preventDefault();
        setTrackingTuning((prev) => ({ ...prev, grooveMode: !prev.grooveMode }));
      } else if (key === 'm') {
        e.preventDefault();
        setMirrored((v) => !v);
      } else if (key === 'v') {
        e.preventDefault();
        setShowWebcamPip((v) => !v);
      } else if (key === 'x') {
        e.preventDefault();
        voice.updateParams({ bypass: !voice.params.bypass }, false);
      } else if (key === 'z') {
        e.preventDefault();
        setCleanMode((v) => !v);
      } else if (e.key === 'Escape') {
        setCleanMode(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleCalibrate, rebindingAction, guideOpen, voice]);

  const handleStageWheel = useCallback((e: WheelEvent<HTMLDivElement>) => {
    e.preventDefault();
    const delta = e.deltaY < 0 ? 0.1 : -0.1;
    setCameraConfig((prev) => ({
      ...prev,
      zoom: Number(Math.max(0.5, Math.min(2.5, prev.zoom + delta)).toFixed(2)),
    }));
  }, []);

  const handleStagePointerDown = useCallback((e: PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    const target = e.target as HTMLElement | null;
    if (target?.closest('button, input, .perf-monitor, .webcam-pip, .kv-stage-toast')) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    dragPanRef.current = {
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      origX: cameraConfigRef.current.offsetX,
      origY: cameraConfigRef.current.offsetY,
    };
  }, []);

  const handleStagePointerMove = useCallback((e: PointerEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width > 1 && rect.height > 1) {
      const screenNx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      const screenNy = ((e.clientY - rect.top) / rect.height) * 2 - 1;
      const canvasNx = mirroredRef.current ? -screenNx : screenNx;
      physicsControllerRef.current.setPointerNormalized(canvasNx, screenNy);
    }

    const pan = dragPanRef.current;
    if (!pan || pan.pointerId !== e.pointerId) return;
    const dx = (e.clientX - pan.startX) / Math.max(rect.width, 1);
    const dy = (e.clientY - pan.startY) / Math.max(rect.height, 1);
    setCameraConfig((prev) => ({
      ...prev,
      offsetX: Number(Math.max(-0.4, Math.min(0.4, pan.origX + dx)).toFixed(3)),
      offsetY: Number(Math.max(-0.4, Math.min(0.4, pan.origY + dy)).toFixed(3)),
    }));
  }, []);

  // Track pointer across the whole browser window relative to the stage so visitors
  // immediately see eye/head/hair cursor physics wherever they move their mouse.
  useEffect(() => {
    const onWinPointerMove = (e: globalThis.PointerEvent) => {
      const frame = stageFrameRef.current;
      if (!frame) return;
      const rect = frame.getBoundingClientRect();
      if (rect.width <= 1 || rect.height <= 1) return;
      const cx = rect.left + rect.width * 0.5;
      const cy = rect.top + rect.height * 0.45;
      const rawNx = Math.max(-1, Math.min(1, (e.clientX - cx) / (rect.width * 0.65)));
      const rawNy = Math.max(-1, Math.min(1, (e.clientY - cy) / (rect.height * 0.65)));
      const canvasNx = mirroredRef.current ? -rawNx : rawNx;
      physicsControllerRef.current.setPointerNormalized(canvasNx, rawNy);
    };
    const onWinLeave = () => {
      physicsControllerRef.current.releasePointer();
    };
    window.addEventListener('pointermove', onWinPointerMove, { passive: true });
    document.addEventListener('mouseleave', onWinLeave);
    return () => {
      window.removeEventListener('pointermove', onWinPointerMove);
      document.removeEventListener('mouseleave', onWinLeave);
    };
  }, []);

  const handleStagePointerLeave = useCallback(() => {
    // Window-level pointer tracker continues smoothly across side rails
  }, []);

  const handleStagePointerUp = useCallback((e: PointerEvent<HTMLDivElement>) => {
    if (dragPanRef.current?.pointerId === e.pointerId) {
      dragPanRef.current = null;
    }
  }, []);

  const handleStageDragOver = useCallback((e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDraggingAsset(true);
  }, []);

  const handleStageDragLeave = useCallback((e: DragEvent<HTMLDivElement>) => {
    if (e.currentTarget.contains(e.relatedTarget as Node | null)) return;
    setIsDraggingAsset(false);
  }, []);

  const handleStageDrop = useCallback(
    (e: DragEvent<HTMLDivElement>) => {
      e.preventDefault();
      setIsDraggingAsset(false);
      const resolveDropped = captureDroppedTransfer(e.dataTransfer);
      void (async () => {
        const entries = await resolveDropped();
        if (entries.length === 0) return;

        // Multi-file or folder drop containing Live2D / VTube Studio files (.model3.json / .moc3 / .vtube.json)
        const hasLive2dSignature = entries.some((it) =>
          /\.(model3\.json|vtube\.json|moc3)$/i.test(it.path),
        );
        if (hasLive2dSignature) {
          const topFolder = entries[0]?.path.split('/')[0] || 'Dropped VTube Model';
          await handleLive2dFolderFiles(entries, topFolder);
          return;
        }

        const first = entries[0]?.file;
        if (!first) return;
        const lower = first.name.toLowerCase();
        if (lower.endsWith('.zip')) {
          await handleLive2dZipUpload(first);
        } else if (lower.endsWith('.rar')) {
          setLive2dError(
            'RAR archives cannot be extracted directly in browsers — extract the folder once and drag the extracted folder (or re-zip as .zip) onto the stage.',
          );
          setAvatarMode('live2d');
        } else if (lower.endsWith('.vrm')) {
          await handleVrmUpload(first);
        } else if (first.type.startsWith('image/')) {
          await handlePngUpload('idle', first);
        } else {
          setLive2dError(
            'Drop a VTube Studio .zip / Live2D model folder (.model3.json + .moc3), a .vrm 3D model, or a .png avatar.',
          );
        }
      })();
    },
    [handleLive2dFolderFiles, handleLive2dZipUpload, handleVrmUpload, handlePngUpload],
  );

  // Adaptive-resolution, FPS-paced stage RAF render loop (scales smoothly down to 512px @ 24fps on Low-End PCs)
  useEffect(() => {
    const canvas = overlayCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    canvas.width = perfBudgetRef.current.stageSizePx;
    canvas.height = perfBudgetRef.current.stageSizePx;

    let running = true;
    let lastPacedFrameMs = 0;
    const render = () => {
      if (!running) return;
      animFrameRef.current = requestAnimationFrame(render);

      // Pause stage rendering when browser tab is hidden (unless recording or OBS Pop-Out is open)
      if (
        typeof document !== 'undefined' &&
        document.hidden &&
        !recordingRef.current &&
        !popoutOpenRef.current
      ) {
        return;
      }

      const nowMs = performance.now();
      const budget = perfBudgetRef.current;
      const minIntervalMs = budget.stageMaxFps > 0 ? 1000 / budget.stageMaxFps : 0;
      if (minIntervalMs > 0 && nowMs - lastPacedFrameMs < minIntervalMs * 0.92) {
        return;
      }
      lastPacedFrameMs = nowMs;

      const targetSize =
        recordingRef.current || popoutOpenRef.current ? STAGE_RENDER_SIZE : budget.stageSizePx;
      if (canvas.width !== targetSize || canvas.height !== targetSize) {
        canvas.width = targetSize;
        canvas.height = targetSize;
      }
      const scaleFactor = targetSize / CANVAS_SIZE;

      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, targetSize, targetSize);
      ctx.setTransform(scaleFactor, 0, 0, scaleFactor, 0, 0);

      const prevMs = lastRenderMsRef.current ?? nowMs - 16.67;
      lastRenderMsRef.current = nowMs;
      const dtSec = Math.min(Math.max((nowMs - prevMs) / 1000, 1 / 240), 0.08);

      const tuning = trackingTuningRef.current;
      const audioMouth = Math.max(audioLipSync.levelRef.current, ttsMouthRef.current);
      const isTracking = vtuber.trackingRef.current;
      const webcamActive = Boolean(isTracking && isLoadedRef.current && vtuber.poseRef.current);

      if (webcamActive) {
        const calibratedPose = applyTrackingPipeline(
          vtuber.poseRef.current,
          calibrationRef.current,
          tuning,
          audioMouth,
          nowMs,
          blinkStateRef.current,
        );
        smoothedPoseRef.current = smoothPoseWithFactor(
          calibratedPose,
          smoothedPoseRef.current,
          tuning.smoothing,
        );
      } else {
        const autoBlinkVal = tuning.autoBlink ? sampleAutoBlink(nowMs, blinkStateRef.current) : 0;
        const standbyTarget = physicsControllerRef.current.synthesizeStandbyPose(
          tuning,
          audioMouth,
          autoBlinkVal,
        );
        smoothedPoseRef.current = smoothPoseWithFactor(
          standbyTarget,
          smoothedPoseRef.current,
          Math.min(0.6, tuning.smoothing * 0.75),
        );
      }

      const currentPose = smoothedPoseRef.current;
      const physicsFrame = physicsControllerRef.current.step(dtSec, {
        pose: currentPose,
        webcamActive,
        audioMouth,
        tuning,
      });

      const currentOverlays = vtuber.overlaysRef.current;
      const expression = vtuber.expressionRef.current;
      const cam = cameraConfigRef.current;

      ctx.save();
      if (mirroredRef.current) {
        ctx.translate(CANVAS_SIZE, 0);
        ctx.scale(-1, 1);
      }

      const mode = avatarModeRef.current;
      const activeBodyFrame =
        isTracking && isLoadedRef.current && (tuning.bodyTracking ?? true)
          ? vtuber.bodyTrackingRef.current
          : null;
      const live2dRenderer = live2dRendererRef.current;
      const live2dDrawn =
        mode === 'live2d' && live2dRenderer?.isReady()
          ? live2dRenderer.render(
              webcamActive ? vtuber.landmarksRef.current : null,
              expression,
              tuning,
              audioMouth,
              currentPose ?? undefined,
              physicsFrame,
              activeBodyFrame,
            )
          : false;

      const vrmRenderer = vrmRendererRef.current;
      const vrmDrawn =
        mode === 'vrm' && vrmRenderer?.isReady()
          ? vrmRenderer.render(
              webcamActive ? vtuber.landmarksRef.current : null,
              expression,
              tuning,
              audioMouth,
              currentPose,
              physicsFrame,
              activeBodyFrame,
            )
          : false;

      if (live2dDrawn && live2dRenderer) {
        ctx.drawImage(live2dRenderer.getCanvas(), 0, 0, CANVAS_SIZE, CANVAS_SIZE);
      } else if (vrmDrawn && vrmRenderer) {
        ctx.drawImage(vrmRenderer.getCanvas(), 0, 0, CANVAS_SIZE, CANVAS_SIZE);
      } else {
        ctx.save();
        ctx.translate(
          CANVAS_SIZE / 2 + cam.offsetX * CANVAS_SIZE,
          CANVAS_SIZE / 2 + cam.offsetY * CANVAS_SIZE,
        );
        ctx.scale(cam.zoom, cam.zoom);
        ctx.translate(-CANVAS_SIZE / 2, -CANVAS_SIZE / 2);

        const pngDrawn =
          mode === 'png' || (mode === 'vrm' && !vrmDrawn) || (mode === 'live2d' && !live2dDrawn)
            ? drawPngAvatar(
                ctx,
                pngSpritesRef.current,
                currentPose,
                expression,
                audioMouth,
                pngConfigRef.current,
                pngRenderStateRef.current,
                nowMs,
                activeAccentRef.current,
                physicsFrame,
              )
            : false;

        if (!pngDrawn && mode === 'studio') {
          drawCharacter(
            ctx,
            currentPose,
            expression,
            appearanceRef.current,
            physicsFrame.hairMid,
            physicsFrame,
          );
        }
        ctx.restore();
      }
      ctx.restore();

      drawOverlays(ctx, currentOverlays);
      if (showDebugRef.current && isLoadedRef.current) {
        drawHUD(ctx, currentPose, isTracking);
      } else if (!isTracking && isLoadedRef.current) {
        drawHUD(ctx, null, false);
      }

      if (recordingRef.current || popoutOpenRef.current) {
        const comp = renderCompositeFrame();
        if (comp && popoutOpenRef.current) {
          const bgCss =
            backgroundRef.current === 'none' || backgroundRef.current === 'image'
              ? '#000000'
              : backgroundValueRef.current;
          popoutPushFrame(comp, bgCss);
        }
      }
    };

    render();
    return () => {
      running = false;
      cancelAnimationFrame(animFrameRef.current);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [renderCompositeFrame, popoutPushFrame]);

  const addTextOverlay = useCallback(() => {
    const text = newOverlayText.trim();
    if (!text) return;
    vtuber.addOverlay({
      id: `overlay-${Date.now()}`,
      type: 'text',
      content: text,
      x: 0.5,
      y: 0.88,
      scale: 1,
      rotation: 0,
      opacity: 0.95,
    });
    setNewOverlayText('');
  }, [newOverlayText, vtuber]);

  const applyStudioProfile = useCallback(
    (data: StudioProfileData) => {
      setExpression(data.expression);
      setBackground(data.background, data.backgroundValue);
      setOverlays(data.overlays);
      setCameraConfig(data.camera);
      setLightingConfig(data.lighting);
      setTrackingTuning(data.tuning);
      setMirrored(data.mirrored);
      if (data.appearance) setAppearance(data.appearance);
      if (data.voice) {
        if (data.voice.mode) voice.setMode(data.voice.mode);
        if (data.voice.dspPresetId) voice.applyPreset(data.voice.dspPresetId);
        if (data.voice.onnxModelId) voice.selectOnnxModel(data.voice.onnxModelId, false);
        if (typeof data.voice.onnxPitch === 'number') voice.setOnnxTune(data.voice.onnxPitch);
        const p = data.voice.personaId ? getPersonaById(data.voice.personaId) : undefined;
        if (p) {
          setActivePersonaId(p.id);
          void activatePersonaAvatar(p);
        }
      }
    },
    [activatePersonaAvatar, setBackground, setExpression, setOverlays, voice],
  );

  const handleSaveProfile = useCallback(() => {
    const name = newProfileName.trim() || `Scene ${profiles.length + 1}`;
    saveProfile(name, {
      expression: vtuber.expression,
      background: vtuber.background,
      backgroundValue: vtuber.backgroundValue,
      overlays: vtuber.overlays,
      camera: cameraConfig,
      lighting: lightingConfig,
      tuning: trackingTuning,
      mirrored,
      appearance,
      voice: {
        mode: voice.mode,
        onnxModelId: voice.selectedOnnxId,
        onnxPitch: voice.onnxTune,
        dspPresetId: voice.activePresetId || undefined,
        personaId: activePersonaId ?? undefined,
      },
    });
    setNewProfileName('');
    setProfileNotice(`Saved "${name}"`);
    window.setTimeout(() => setProfileNotice(null), 2200);
  }, [
    activePersonaId,
    appearance,
    cameraConfig,
    lightingConfig,
    mirrored,
    newProfileName,
    profiles.length,
    saveProfile,
    trackingTuning,
    voice.activePresetId,
    voice.mode,
    voice.onnxTune,
    voice.selectedOnnxId,
    vtuber.background,
    vtuber.backgroundValue,
    vtuber.expression,
    vtuber.overlays,
  ]);

  const handleExportProfile = useCallback((name: string, data: unknown) => {
    const blob = new Blob([JSON.stringify({ name, data }, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${name.toLowerCase().replace(/[^a-z0-9_-]+/g, '-') || 'scene'}.kagevox.json`;
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 4000);
  }, []);

  const activePersona = getPersonaById(activePersonaId ?? '') ?? DEFAULT_PERSONA;
  const isImageBg = vtuber.background === 'image' && /^data:image\//i.test(vtuber.backgroundValue);
  const backgroundStyle =
    vtuber.background === 'none' || isImageBg ? 'transparent' : vtuber.backgroundValue;
  const showTransparentGrid = vtuber.background === 'none' && showChecker && !cleanMode;
  const cameraBooting = !vtuber.isLoaded && vtuber.progress > 0 && vtuber.progress < 100;
  const visibleCameraError = vtuber.error && vtuber.error !== dismissedError ? vtuber.error : null;

  const activeRendererTag =
    avatarMode === 'live2d'
      ? 'Live2D'
      : avatarMode === 'vrm' && vrmModelName
        ? 'VRM 3D'
        : avatarMode === 'png'
          ? 'Anime 2.5D'
          : 'Vector Rig';

  const activeAvatarName =
    avatarMode === 'live2d' && live2dModelName
      ? live2dModelName
      : avatarMode === 'vrm' && vrmModelName
        ? vrmModelName
        : avatarMode === 'png'
          ? pngConfig.name || activePersona.name
          : activePersona.name;

  const activeStageLoadingLabel = live2dLoadingLabel ?? vrmLoadingLabel;

  return (
    <div className={`kv-app ${cleanMode ? 'clean-mode' : ''} mode-${viewMode}`}>
      {/* Hidden File Inputs */}
      <input
        ref={live2dZipInputRef}
        type="file"
        accept=".zip,application/zip"
        className="sr-only-input"
        onChange={(e) => {
          const file = e.target.files?.[0];
          e.target.value = '';
          void handleLive2dZipUpload(file);
        }}
      />
      <input
        ref={live2dFolderInputRef}
        type="file"
        multiple
        // @ts-expect-error webkitdirectory is supported across Chromium, Firefox, and Safari
        webkitdirectory=""
        className="sr-only-input"
        onChange={(e) => {
          const list = Array.from(e.target.files ?? []);
          e.target.value = '';
          if (list.length === 0) return;
          const entries = list.map((f) => ({
            path: (f as File & { webkitRelativePath?: string }).webkitRelativePath || f.name,
            file: f,
          }));
          const folderLabel = entries[0]?.path.split('/')[0] || 'VTube Model Folder';
          void handleLive2dFolderFiles(entries, folderLabel);
        }}
      />
      <input
        ref={vrmInputRef}
        type="file"
        accept=".vrm"
        className="sr-only-input"
        onChange={(e) => {
          const file = e.target.files?.[0];
          e.target.value = '';
          void handleVrmUpload(file);
        }}
      />
      <input
        ref={pngInputRef}
        type="file"
        accept="image/png,image/webp,image/jpeg,image/gif"
        className="sr-only-input"
        onChange={(e) => {
          const file = e.target.files?.[0];
          e.target.value = '';
          void handlePngUpload(pngTargetSlotRef.current, file);
        }}
      />
      <input
        ref={bgImageInputRef}
        type="file"
        accept="image/*"
        className="sr-only-input"
        onChange={(e) => {
          const file = e.target.files?.[0];
          e.target.value = '';
          if (!file) return;
          const reader = new FileReader();
          reader.onload = () => {
            if (typeof reader.result === 'string' && /^data:image\//i.test(reader.result)) {
              vtuber.setBackground('image', reader.result);
            }
          };
          reader.readAsDataURL(file);
        }}
      />
      <input
        ref={profileImportRef}
        type="file"
        accept="application/json,.json"
        className="sr-only-input"
        onChange={(e) => {
          const file = e.target.files?.[0];
          e.target.value = '';
          if (!file) return;
          void file.text().then((text) => {
            try {
              const imported = parseProfileJson(text);
              saveProfile(imported.name, imported.data);
              applyStudioProfile(imported.data);
              setProfileNotice(`Imported "${imported.name}"`);
              window.setTimeout(() => setProfileNotice(null), 2500);
            } catch (err) {
              setProfileNotice(err instanceof Error ? err.message : 'Invalid profile JSON');
            }
          });
        }}
      />

      <StreamGuideModal
        open={guideOpen}
        mirrored={mirrored}
        avatarPreset={appearance.presetId}
        onClose={() => setGuideOpen(false)}
        onOpenPopout={popout.openPopout}
      />

      {/* Sleek Single-Row KageVox Top Bar */}
      {!cleanMode && (
        <header className="kv-header">
          <div className="kv-header-group">
            <div className="kv-brand">
              <span className="kv-mark" aria-hidden="true">
                KV
              </span>
              <span className="kv-title">KageVox</span>
            </div>

            <div className="kv-nav-pills" role="tablist" aria-label="Workspace view">
              <button
                type="button"
                role="tab"
                aria-selected={viewMode === 'studio'}
                className={`kv-nav-pill ${viewMode === 'studio' ? 'active' : ''}`}
                onClick={() => setViewMode('studio')}
              >
                Studio
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={viewMode === 'voice'}
                className={`kv-nav-pill ${viewMode === 'voice' ? 'active' : ''}`}
                onClick={() => setViewMode('voice')}
              >
                Voice Lab
              </button>
            </div>
          </div>

          <div className="kv-header-group center">
            <div className="kv-persona-pill" title="Active VTuber character and voice pairing">
              {activePersonaId && activePersona.portraitUrl && (
                <img src={activePersona.portraitUrl} alt="" className="kv-persona-dot-img" />
              )}
              <span className="kv-persona-pill-name">{activeAvatarName}</span>
              <span className="kv-persona-pill-sub">{activeRendererTag}</span>
            </div>

            {vtuber.isLoaded ? (
              <div className="kv-split-btn">
                <button
                  type="button"
                  className={`kv-top-btn ${vtuber.isTracking ? 'live' : ''}`}
                  onClick={vtuber.toggleTracking}
                >
                  {vtuber.isTracking ? <PauseIcon size={12} /> : <PlayIcon size={12} />}
                  <span>{vtuber.isTracking ? 'Cam Live' : 'Paused'}</span>
                </button>
                <button
                  type="button"
                  className="kv-top-icon danger"
                  onClick={stopCamera}
                  aria-label="Turn off camera"
                  title="Turn off camera"
                >
                  <PowerIcon size={13} />
                </button>
              </div>
            ) : (
              <button
                type="button"
                className="kv-top-btn primary"
                disabled={cameraBooting}
                onClick={startTracking}
              >
                <PlayIcon size={12} />
                <span>{cameraBooting ? 'Starting...' : 'Start Camera'}</span>
              </button>
            )}

            <button
              type="button"
              className={`kv-top-btn ${voice.telemetry.running || voice.clipPlaying || voice.onnxMicRecording || voice.onnxLiveStreaming ? 'live' : ''}`}
              disabled={voice.mode === 'onnx' && voice.onnxBusy}
              onClick={() => void voice.handleToggleStart()}
            >
              <WaveIcon size={13} />
              <span>
                {voice.telemetry.running
                  ? 'Stop Voice'
                  : voice.mode === 'onnx'
                    ? voice.onnxLiveStreaming
                      ? 'Stop Neural'
                      : voice.onnxMicRecording
                        ? 'Stop Rec'
                        : 'Neural Voice'
                    : 'Start Voice'}
              </span>
            </button>

            {stageRecorder.isRecording && (
              <button
                type="button"
                className="kv-rec-badge"
                onClick={stageRecorder.stopRecording}
                title="Stop recording and save WebM"
              >
                <span className="kv-rec-dot" />
                <span className="mono">{formatDuration(stageRecorder.durationSec)}</span>
              </button>
            )}
          </div>

          <div className="kv-header-group">
            <button
              type="button"
              className={`kv-top-btn ${perfBudget.isLowSpec ? 'live' : ''}`}
              onClick={handleToggleLowSpecMode}
              title={`Low-End PC Mode (${perfBudget.stageSizePx}px @ ${perfBudget.stageMaxFps} FPS · ${hardwareCaps.summary})`}
            >
              <span>{perfBudget.isLowSpec ? 'Low-End ON' : 'Low-End PC'}</span>
            </button>
            <span className="kv-fps-chip mono hide-md">
              {vtuber.isLoaded ? `${vtuber.fps} FPS` : `${perfBudget.stageSizePx}p`}
            </span>
            <button
              type="button"
              className="kv-top-icon"
              onClick={() => setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'))}
              aria-label="Toggle theme"
              title={theme === 'dark' ? 'Light UI' : 'Dark UI'}
            >
              {theme === 'dark' ? <SunIcon size={14} /> : <MoonIcon size={14} />}
            </button>
            <button
              type="button"
              className="kv-top-btn"
              onClick={() => setGuideOpen(true)}
              title="OBS Studio, Virtual Mic & Discord Guide"
            >
              <HelpCircleIcon size={13} />
              <span className="hide-sm">OBS</span>
            </button>
            <a
              className="kv-top-btn hide-md"
              href="https://github.com/NimuthuGanegoda/kagevox/releases"
              target="_blank"
              rel="noopener noreferrer"
              title="Download Windows Desktop & Server EXEs"
            >
              <DownloadIcon size={13} />
              <span>EXEs</span>
            </a>
          </div>
        </header>
      )}

      {/* Main 3-Zone Studio Grid */}
      <div className="kv-workspace">
        {/* LEFT RAIL: Anime Cast, Look, Stage, Setup */}
        {!cleanMode && viewMode === 'studio' && (
          <aside className="kv-rail left" aria-label="Character & Stage Controls">
            <nav className="kv-tabs" role="tablist" aria-label="Control tabs">
              {LEFT_TABS.map((t) => (
                <button
                  key={t.id}
                  type="button"
                  role="tab"
                  aria-selected={leftTab === t.id}
                  className={`kv-tab ${leftTab === t.id ? 'active' : ''}`}
                  onClick={() => setLeftTab(t.id)}
                >
                  {t.icon}
                  <span>{t.label}</span>
                </button>
              ))}
            </nav>

            <div className="kv-rail-body">
              {leftTab === 'cast' && (
                <PersonasPanel
                  activePersonaId={activePersonaId}
                  activeLive2dId={activeLive2dId}
                  live2dModelName={live2dModelName}
                  live2dExpressions={live2dExpressions}
                  activeLive2dExpressionId={activeLive2dExpressionId}
                  avatarMode={avatarMode}
                  vrmLoadingLabel={vrmLoadingLabel}
                  live2dLoadingLabel={live2dLoadingLabel}
                  linkAvatarAndVoice={linkAvatarAndVoice}
                  pngConfig={pngConfig}
                  trackingTuning={trackingTuning}
                  onSelectAvatarMode={handleSelectAvatarMode}
                  onToggleLink={setLinkAvatarAndVoice}
                  onSelectPersona={handleSelectPersona}
                  onSelectBuiltInLive2d={handleSelectBuiltInLive2d}
                  onSelectLive2dExpression={handleSelectLive2dExpression}
                  onChangePngConfig={(patch) => setPngConfig((prev) => ({ ...prev, ...patch }))}
                  onChangeTuning={handleUpdateTuning}
                  onTriggerMotion={handleTriggerMotion}
                  onBrowseLive2dZip={() => live2dZipInputRef.current?.click()}
                  onBrowseLive2dFolder={() => live2dFolderInputRef.current?.click()}
                  onBrowseVrm={() => vrmInputRef.current?.click()}
                  onBrowsePng={() => {
                    pngTargetSlotRef.current = 'idle';
                    pngInputRef.current?.click();
                  }}
                />
              )}

              {leftTab === 'models' && (
                <ModelHubPanel
                  voice={voice}
                  onLoadVrm={handleLoadBuiltInVrm}
                  onLoadLive2d={handleSelectBuiltInLive2d}
                  onBrowseLive2dZip={() => live2dZipInputRef.current?.click()}
                  onSelectOnnx={(modelId) => {
                    voice.setMode('onnx');
                    voice.selectOnnxModel(modelId);
                    setViewMode('voice');
                  }}
                />
              )}

              {leftTab === 'look' && (
                <div className="kv-panel">
                  <AvatarPanel
                    avatarMode={avatarMode}
                    onSelectMode={handleSelectAvatarMode}
                    appearance={appearance}
                    onChangeAppearance={handleChangeAppearance}
                    activeLive2dId={activeLive2dId}
                    live2dModelName={live2dModelName}
                    live2dError={live2dError}
                    live2dPersisted={live2dPersisted}
                    live2dLoadingLabel={live2dLoadingLabel}
                    live2dExpressions={live2dExpressions}
                    activeLive2dExpressionId={activeLive2dExpressionId}
                    live2dPhysicsCount={live2dPhysicsCount}
                    onSelectBuiltInLive2d={handleSelectBuiltInLive2d}
                    onBrowseLive2dZip={() => live2dZipInputRef.current?.click()}
                    onBrowseLive2dFolder={() => live2dFolderInputRef.current?.click()}
                    onLoadLive2dUrl={(url) => void handleLoadLive2dUrl(url)}
                    onResetLive2d={handleLive2dReset}
                    onSelectLive2dExpression={handleSelectLive2dExpression}
                    activeVrmId={activeVrmId}
                    vrmModelName={vrmModelName}
                    vrmError={vrmError}
                    vrmPersisted={vrmPersisted}
                    vrmStyleEnabled={vrmStyleEnabled}
                    vrmLoadingLabel={vrmLoadingLabel}
                    onToggleVrmStyle={handleToggleVrmStyle}
                    onSelectBuiltInVrm={handleSelectBuiltInVrm}
                    onBrowseVrm={() => vrmInputRef.current?.click()}
                    onResetVrm={handleVrmReset}
                    pngConfig={pngConfig}
                    pngHasIdle={pngHasIdle}
                    pngHasTalking={pngHasTalking}
                    pngHasBlinking={pngHasBlinking}
                    pngError={pngError}
                    onBrowsePngSlot={(slot) => {
                      pngTargetSlotRef.current = slot;
                      pngInputRef.current?.click();
                    }}
                    onClearPngSlot={handleClearPngSlot}
                    onChangePngConfig={(patch) => setPngConfig((prev) => ({ ...prev, ...patch }))}
                    onLoadBuiltInPortrait={(p) => {
                      setActivePersonaId(p.id);
                      void activatePersonaPortrait(p, true);
                      if (linkAvatarAndVoice) voice.applyPersonaVoice(p);
                    }}
                    trackingTuning={trackingTuning}
                    onChangeTuning={handleUpdateTuning}
                    onTriggerMotion={handleTriggerMotion}
                    localModels={visibleLocalModels}
                    localModelsConnected={Boolean(voice.serverInfo)}
                    localModelsLoading={localModelsLoading}
                    onRefreshLocalModels={() => void refreshLocalModels()}
                    onLoadLocalModel={(entry) => {
                      void (async () => {
                        try {
                          const client = new VCServerClient(voice.serverUrl, voice.accessToken);
                          if (entry.kind === 'vrm') {
                            setVrmLoadingLabel(`Loading local VRM (${entry.name})...`);
                            setAvatarMode('vrm');
                            const ab = await client.downloadLocalModel(entry.id);
                            await handleVrmUpload(new File([ab], entry.filename));
                          } else {
                            setLive2dLoadingLabel(`Loading local Live2D (${entry.name})…`);
                            setAvatarMode('live2d');
                            const ab = await client.downloadLocalModel(entry.id);
                            await loadCustomLive2dZipBytes(new Uint8Array(ab), entry.name);
                          }
                        } catch (err) {
                          const msg = err instanceof Error ? err.message : String(err);
                          if (entry.kind === 'vrm') {
                            setVrmError(msg);
                            setVrmLoadingLabel(null);
                          } else {
                            setLive2dError(msg);
                            setLive2dLoadingLabel(null);
                          }
                        }
                      })();
                    }}
                  />

                  <div className="kv-section">
                    <div className="kv-section-head">
                      <span className="kv-label">Expressions</span>
                      <button type="button" className="kv-link" onClick={vtuber.resetExpression}>
                        <RotateCcwIcon size={11} /> Reset
                      </button>
                    </div>
                    <div className="kv-chip-row">
                      {EXPRESSION_PRESETS.map((preset) => (
                        <button
                          key={preset.name}
                          type="button"
                          className="kv-chip-btn"
                          onClick={() => vtuber.setExpression(preset.values)}
                        >
                          {preset.name}
                        </button>
                      ))}
                    </div>
                    <div className="kv-card kv-stack">
                      {EXPRESSION_CONTROLS.map((expr) => {
                        const val = vtuber.expression[expr.key] ?? 0;
                        return (
                          <label key={expr.key} className="kv-slider">
                            <span className="kv-slider-top">
                              <span>
                                {expr.hotkey ? `[${expr.hotkey}] ` : ''}
                                {expr.label}
                              </span>
                              <span className="mono">{Math.round(val * 100)}%</span>
                            </span>
                            <input
                              type="range"
                              className="kv-range"
                              min="0"
                              max="1"
                              step="0.05"
                              value={val}
                              onChange={(e) =>
                                vtuber.setExpression({ [expr.key]: parseFloat(e.target.value) })
                              }
                            />
                          </label>
                        );
                      })}
                    </div>
                  </div>
                </div>
              )}

              {leftTab === 'stage' && (
                <div className="kv-panel">
                  <div className="kv-section">
                    <span className="kv-label">Stage Backdrops</span>
                    <div className="kv-bg-grid">
                      {BACKGROUND_PRESETS.map((bg) => (
                        <button
                          key={bg.label}
                          type="button"
                          className={`kv-bg-tile ${
                            vtuber.background === bg.id && vtuber.backgroundValue === bg.value
                              ? 'active'
                              : ''
                          }`}
                          onClick={() => vtuber.setBackground(bg.id, bg.value)}
                        >
                          <span
                            className={`kv-bg-swatch ${bg.checker ? 'checker-surface' : ''}`}
                            style={bg.checker ? undefined : { background: bg.preview }}
                          />
                          <span className="kv-bg-name">{bg.label}</span>
                        </button>
                      ))}
                    </div>
                    <div className="kv-btn-row">
                      <label className="kv-color-inline">
                        <input
                          type="color"
                          value={customColor}
                          onChange={(e) => {
                            setCustomColor(e.target.value);
                            vtuber.setBackground('gradient', e.target.value);
                          }}
                        />
                        <span className="mono">{customColor.toUpperCase()}</span>
                      </label>
                      <button
                        type="button"
                        className="kv-btn flex-1"
                        onClick={() => bgImageInputRef.current?.click()}
                      >
                        <ImageIcon size={13} />
                        <span>{isImageBg ? 'Swap BG Image' : 'BG Image'}</span>
                      </button>
                    </div>
                  </div>

                  <div className="kv-section">
                    <div className="kv-section-head">
                      <span className="kv-label">Camera Framing</span>
                      <button
                        type="button"
                        className="kv-link"
                        onClick={() => setCameraConfig(DEFAULT_STAGE_CAMERA)}
                      >
                        Center
                      </button>
                    </div>
                    <div className="kv-card kv-grid-2">
                      <label className="kv-slider">
                        <span className="kv-slider-top">
                          <span>Zoom</span>
                          <span className="mono">{cameraConfig.zoom.toFixed(2)}×</span>
                        </span>
                        <input
                          type="range"
                          className="kv-range"
                          min="0.5"
                          max="2.5"
                          step="0.05"
                          value={cameraConfig.zoom}
                          onChange={(e) =>
                            setCameraConfig((p) => ({ ...p, zoom: parseFloat(e.target.value) }))
                          }
                        />
                      </label>
                      <label className="kv-slider">
                        <span className="kv-slider-top">
                          <span>3D Orbit</span>
                          <span className="mono">{cameraConfig.orbitYaw}°</span>
                        </span>
                        <input
                          type="range"
                          className="kv-range"
                          min="-45"
                          max="45"
                          step="1"
                          value={cameraConfig.orbitYaw}
                          onChange={(e) =>
                            setCameraConfig((p) => ({ ...p, orbitYaw: parseFloat(e.target.value) }))
                          }
                        />
                      </label>
                      <label className="kv-slider">
                        <span className="kv-slider-top">
                          <span>Pan X</span>
                          <span className="mono">{Math.round(cameraConfig.offsetX * 100)}%</span>
                        </span>
                        <input
                          type="range"
                          className="kv-range"
                          min="-0.4"
                          max="0.4"
                          step="0.02"
                          value={cameraConfig.offsetX}
                          onChange={(e) =>
                            setCameraConfig((p) => ({ ...p, offsetX: parseFloat(e.target.value) }))
                          }
                        />
                      </label>
                      <label className="kv-slider">
                        <span className="kv-slider-top">
                          <span>Pan Y</span>
                          <span className="mono">{Math.round(cameraConfig.offsetY * 100)}%</span>
                        </span>
                        <input
                          type="range"
                          className="kv-range"
                          min="-0.4"
                          max="0.4"
                          step="0.02"
                          value={cameraConfig.offsetY}
                          onChange={(e) =>
                            setCameraConfig((p) => ({ ...p, offsetY: parseFloat(e.target.value) }))
                          }
                        />
                      </label>
                    </div>
                  </div>

                  <div className="kv-section">
                    <span className="kv-label">3D Lighting</span>
                    <div className="kv-chip-row">
                      {(['studio', 'neon', 'sunset', 'moonlight'] as const).map((k) => (
                        <button
                          key={k}
                          type="button"
                          className={`kv-chip-btn ${lightingConfig.preset === k ? 'on' : ''}`}
                          onClick={() => setLightingConfig(LIGHTING_PRESETS[k])}
                        >
                          {k[0]!.toUpperCase() + k.slice(1)}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="kv-section">
                    <div className="kv-section-head">
                      <span className="kv-label">Overlays ({vtuber.overlays.length})</span>
                      {vtuber.overlays.length > 0 && (
                        <button
                          type="button"
                          className="kv-link"
                          onClick={() => vtuber.setOverlays([])}
                        >
                          Clear
                        </button>
                      )}
                    </div>
                    <div className="kv-card kv-stack">
                      <div className="kv-btn-row">
                        <input
                          type="text"
                          className="kv-input flex-1"
                          placeholder="Add stream label..."
                          maxLength={40}
                          value={newOverlayText}
                          onChange={(e) => setNewOverlayText(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') addTextOverlay();
                          }}
                        />
                        <button
                          type="button"
                          className="kv-btn"
                          disabled={!newOverlayText.trim()}
                          onClick={addTextOverlay}
                        >
                          Add
                        </button>
                      </div>
                      <div className="kv-emoji-row">
                        {QUICK_EMOJIS.map((emoji) => (
                          <button
                            key={emoji}
                            type="button"
                            className="kv-emoji-btn"
                            onClick={() =>
                              vtuber.addOverlay({
                                id: `overlay-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
                                type: 'emoji',
                                content: emoji,
                                x: 0.2 + Math.random() * 0.6,
                                y: 0.2 + Math.random() * 0.6,
                                scale: 1,
                                rotation: 0,
                                opacity: 0.9,
                              })
                            }
                          >
                            {emoji}
                          </button>
                        ))}
                      </div>
                      <input
                        ref={overlayImageInputRef}
                        type="file"
                        accept="image/*"
                        className="sr-only-input"
                        onChange={(e) => {
                          const file = e.target.files?.[0];
                          e.target.value = '';
                          if (!file) return;
                          const reader = new FileReader();
                          reader.onload = () => {
                            if (typeof reader.result === 'string') {
                              vtuber.addOverlay({
                                id: `overlay-${Date.now()}`,
                                type: 'image',
                                content: reader.result,
                                x: 0.2,
                                y: 0.2,
                                scale: 1,
                                rotation: 0,
                                opacity: 1,
                              });
                            }
                          };
                          reader.readAsDataURL(file);
                        }}
                      />
                      <button
                        type="button"
                        className="kv-btn"
                        onClick={() => overlayImageInputRef.current?.click()}
                      >
                        <ImageIcon size={13} />
                        <span>Add Image Sticker</span>
                      </button>
                      {vtuber.overlays.map((item) => (
                        <div key={item.id} className="kv-slot-row">
                          <span className="kv-slot-name">
                            {item.type === 'image' ? 'Image Layer' : item.content}
                          </span>
                          <button
                            type="button"
                            className="kv-chip-btn danger"
                            onClick={() => vtuber.removeOverlay(item.id)}
                          >
                            <TrashIcon size={11} />
                          </button>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}

              {leftTab === 'setup' && (
                <div className="kv-panel">
                  <div className="kv-section">
                    <div className="kv-section-head">
                      <span className="kv-label">Scene Profiles</span>
                      <button
                        type="button"
                        className="kv-link"
                        onClick={() => profileImportRef.current?.click()}
                      >
                        Import
                      </button>
                    </div>
                    <div className="kv-card kv-stack">
                      <div className="kv-btn-row">
                        <input
                          type="text"
                          className="kv-input flex-1"
                          placeholder="Scene name..."
                          maxLength={48}
                          value={newProfileName}
                          onChange={(e) => setNewProfileName(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') handleSaveProfile();
                          }}
                        />
                        <button type="button" className="kv-btn primary" onClick={handleSaveProfile}>
                          <SaveIcon size={12} />
                          <span>Save</span>
                        </button>
                      </div>
                      {profileNotice && <span className="kv-tag ok">{profileNotice}</span>}
                      {profiles.map((prof) => (
                        <div key={prof.id} className="kv-slot-row">
                          <button
                            type="button"
                            className="kv-link"
                            onClick={() => applyStudioProfile(prof.data)}
                          >
                            {prof.name}
                          </button>
                          <div className="kv-chip-row">
                            <button
                              type="button"
                              className="kv-chip-btn"
                              onClick={() => handleExportProfile(prof.name, prof.data)}
                            >
                              <DownloadIcon size={11} />
                            </button>
                            <button
                              type="button"
                              className="kv-chip-btn danger"
                              onClick={() => deleteProfile(prof.id)}
                            >
                              <TrashIcon size={11} />
                            </button>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="kv-section">
                    <div className="kv-section-head">
                      <span className="kv-label">Camera &amp; Tracking</span>
                      {hasCalibration && (
                        <button type="button" className="kv-link" onClick={handleResetCalibration}>
                          Reset Zero
                        </button>
                      )}
                    </div>
                    <div className="kv-card kv-stack">
                      <button type="button" className="kv-btn" onClick={handleCalibrate}>
                        <TargetIcon size={13} />
                        <span>{calibratedFlash ? 'Centered!' : 'Calibrate Neutral Pose (C)'}</span>
                      </button>

                      <div className="kv-grid-2">
                        <label className="kv-slider">
                          <span className="kv-slider-top">
                            <span>Sensitivity</span>
                            <span className="mono">{trackingTuning.headSensitivity.toFixed(1)}×</span>
                          </span>
                          <input
                            type="range"
                            className="kv-range"
                            min="0.3"
                            max="2.0"
                            step="0.05"
                            value={trackingTuning.headSensitivity}
                            onChange={(e) =>
                              setTrackingTuning((p) => ({
                                ...p,
                                headSensitivity: parseFloat(e.target.value),
                              }))
                            }
                          />
                        </label>
                        <label className="kv-slider">
                          <span className="kv-slider-top">
                            <span>Smoothing</span>
                            <span className="mono">{Math.round(trackingTuning.smoothing * 100)}%</span>
                          </span>
                          <input
                            type="range"
                            className="kv-range"
                            min="0"
                            max="0.9"
                            step="0.05"
                            value={trackingTuning.smoothing}
                            onChange={(e) =>
                              setTrackingTuning((p) => ({
                                ...p,
                                smoothing: parseFloat(e.target.value),
                              }))
                            }
                          />
                        </label>
                      </div>

                      <div className="kv-section-head">
                        <span className="kv-mini-val">Camera Source</span>
                        <button
                          type="button"
                          className="kv-link"
                          onClick={() => void vtuber.refreshCameras()}
                        >
                          <RefreshIcon size={11} /> Refresh
                        </button>
                      </div>
                      <select
                        className="kv-select"
                        value={settings.deviceId ?? ''}
                        onChange={(e) => restartWith({ deviceId: e.target.value || null })}
                      >
                        <option value="">Default Webcam</option>
                        {vtuber.cameras.map((cam, i) => (
                          <option key={cam.deviceId} value={cam.deviceId}>
                            {cam.label || `Camera ${i + 1}`}
                          </option>
                        ))}
                      </select>

                      <div className="kv-slot-row">
                        <span className="kv-slot-name">Delegate</span>
                        <div className="kv-seg compact">
                          {(['GPU', 'CPU'] as const).map((del) => (
                            <button
                              key={del}
                              type="button"
                              className={`kv-seg-btn ${settings.delegate === del ? 'active' : ''}`}
                              onClick={() => restartWith({ delegate: del })}
                            >
                              {del}
                            </button>
                          ))}
                        </div>
                      </div>

                      <div className="kv-slot-row">
                        <span className="kv-slot-name">Hardware Tier</span>
                        <div className="kv-seg compact">
                          {PERFORMANCE_TIERS.map((tier) => (
                            <button
                              key={tier}
                              type="button"
                              className={`kv-seg-btn ${settings.performanceTier === tier ? 'active' : ''}`}
                              onClick={() => restartWith({ performanceTier: tier })}
                              title={
                                tier === 'low'
                                  ? '512px WebGL · 24 FPS · 320x240 cam · Low-RAM ONNX / Live DSP'
                                  : tier === 'auto'
                                    ? `Auto-detected: ${perfBudget.resolvedTier.toUpperCase()} (${hardwareCaps.summary})`
                                    : undefined
                              }
                            >
                              {tier === 'low'
                                ? 'Low-End'
                                : tier.charAt(0).toUpperCase() + tier.slice(1)}
                            </button>
                          ))}
                        </div>
                      </div>
                      <p className="kv-hint" style={{ margin: '2px 0 4px' }}>
                        Detected: {hardwareCaps.summary} · Active:{' '}
                        <strong>{perfBudget.resolvedTier.toUpperCase()}</strong> (
                        {perfBudget.stageSizePx}px @ {perfBudget.stageMaxFps} FPS)
                      </p>

                      <div className="kv-slot-row">
                        <span className="kv-slot-name">Max FPS</span>
                        <div className="kv-seg compact">
                          {MAX_FPS_CHOICES.map((fps) => (
                            <button
                              key={fps}
                              type="button"
                              className={`kv-seg-btn ${settings.maxFps === fps ? 'active' : ''}`}
                              onClick={() => {
                                if (isMaxFps(fps)) updateSettings({ maxFps: fps });
                              }}
                            >
                              {fps}
                            </button>
                          ))}
                        </div>
                      </div>

                      <div className="kv-check-row">
                        <label className="kv-check">
                          <input
                            type="checkbox"
                            checked={trackingTuning.autoBlink}
                            onChange={(e) =>
                              setTrackingTuning((p) => ({ ...p, autoBlink: e.target.checked }))
                            }
                          />
                          <span>Auto-Blink</span>
                        </label>
                        <label className="kv-check">
                          <input
                            type="checkbox"
                            checked={trackingTuning.idleBreathing}
                            onChange={(e) =>
                              setTrackingTuning((p) => ({ ...p, idleBreathing: e.target.checked }))
                            }
                          />
                          <span>Breathing</span>
                        </label>
                        <label className="kv-check">
                          <input
                            type="checkbox"
                            checked={vtuber.useWorker}
                            onChange={(e) => vtuber.setUseWorker(e.target.checked)}
                          />
                          <span>Worker</span>
                        </label>
                        <label className="kv-check">
                          <input
                            type="checkbox"
                            checked={showChecker}
                            onChange={(e) => setShowChecker(e.target.checked)}
                          />
                          <span>Alpha Grid</span>
                        </label>
                      </div>
                    </div>
                  </div>

                  <div className="kv-section">
                    <span className="kv-label">Lip-Sync Envelope Tuning</span>
                    <div className="kv-card kv-grid-2">
                      <label className="kv-slider">
                        <span className="kv-slider-top">
                          <span>Gain</span>
                          <span className="mono">{audioLipSync.sensitivity.toFixed(1)}×</span>
                        </span>
                        <input
                          type="range"
                          className="kv-range"
                          min="0.5"
                          max="6"
                          step="0.1"
                          value={audioLipSync.sensitivity}
                          onChange={(e) => audioLipSync.setSensitivity(parseFloat(e.target.value))}
                        />
                      </label>
                      <label className="kv-slider">
                        <span className="kv-slider-top">
                          <span>Gate</span>
                          <span className="mono">{Math.round(audioLipSync.noiseGate * 100)}%</span>
                        </span>
                        <input
                          type="range"
                          className="kv-range"
                          min="0"
                          max="0.15"
                          step="0.005"
                          value={audioLipSync.noiseGate}
                          onChange={(e) => audioLipSync.setNoiseGate(parseFloat(e.target.value))}
                        />
                      </label>
                    </div>
                  </div>

                  <div className="kv-section">
                    <span className="kv-label">Shortcuts &amp; Local CLI</span>
                    <div className="kv-card kv-stack">
                      <div className="kv-shortcut-grid">
                        {STUDIO_SHORTCUTS.map((s) => (
                          <div key={s.key} className="kv-shortcut-item">
                            <span>{s.label}</span>
                            <kbd>{s.key}</kbd>
                          </div>
                        ))}
                      </div>
                      <div className="kv-cmd mono">$ bash start_kagevox.sh</div>
                      <div className="kv-cmd mono">&gt; start_kagevox.bat</div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </aside>
        )}

        {/* CENTER STAGE (OR FULL-WIDTH VOICE LAB + LIVE MINI AVATAR PIP) */}
        <main
          ref={stageContainerRef}
          className={`kv-stage-area ${viewMode === 'voice' ? 'voice-lab' : ''}`}
          onDragOver={handleStageDragOver}
          onDragLeave={handleStageDragLeave}
          onDrop={handleStageDrop}
        >
          {cleanMode && (
            <button type="button" className="kv-exit-clean" onClick={() => setCleanMode(false)}>
              <EyeIcon size={14} />
              <span>Exit Clean Mode (Esc)</span>
            </button>
          )}

          {viewMode === 'voice' && !cleanMode && (
            <div className="kv-lab-scroll">
              <div className="kv-lab-inner">
                <VoicePanel
                  voice={voice}
                  variant="expanded"
                  activeModelName={activeAvatarName}
                  activePersona={activePersonaId ? activePersona : null}
                  lipSyncLabel={audioLipSync.usingExternal ? 'Synced -> Avatar' : audioLipSync.sourceLabel}
                  lipSyncSynced={audioLipSync.usingExternal}
                  onTtsMouthLevel={(lvl) => {
                    ttsMouthRef.current = lvl;
                  }}
                  onCompanionEmotion={handleCompanionEmotion}
                />
              </div>
            </div>
          )}

          <div className={`kv-stage-stack ${viewMode === 'voice' && !cleanMode ? 'pip-mode' : ''}`}>
            <div
              ref={stageFrameRef}
              className={`kv-canvas-frame ${showTransparentGrid ? 'checker-surface' : ''} ${
                isDraggingAsset ? 'dragging' : ''
              }`}
              style={
                showTransparentGrid
                  ? undefined
                  : {
                      background: backgroundStyle,
                      '--stage-accent': activePersona.accentHex,
                    } as React.CSSProperties
              }
              onWheel={handleStageWheel}
              onPointerDown={handleStagePointerDown}
              onPointerMove={handleStagePointerMove}
              onPointerUp={handleStagePointerUp}
              onPointerCancel={handleStagePointerUp}
              onPointerLeave={handleStagePointerLeave}
              onDoubleClick={() => setCameraConfig(DEFAULT_STAGE_CAMERA)}
            >
              {isImageBg && (
                <img
                  className="stage-bg-image"
                  src={vtuber.backgroundValue}
                  alt="Custom stage backdrop"
                />
              )}

              <video ref={videoRef} className="input-video" playsInline muted />
              <canvas ref={vrmCanvasRef} className="gl-canvas" />
              <canvas ref={overlayCanvasRef} className="overlay-canvas" />

              {isDraggingAsset && (
                <div className="kv-drop-zone">
                  <UploadIcon size={28} />
                  <span>Drop VTube Studio .zip / folder, .vrm 3D model, or .png avatar</span>
                </div>
              )}

              {!cleanMode && viewMode === 'studio' && activeStageLoadingLabel && (
                <div className="kv-stage-toast" role="status">
                  <span>{activeStageLoadingLabel}</span>
                </div>
              )}

              {!cleanMode && viewMode === 'studio' && !activeStageLoadingLabel && cameraBooting && (
                <div className="kv-stage-toast" role="status">
                  <span>{vtuber.status}</span>
                  <button type="button" className="kv-chip-btn" onClick={stopCamera}>
                    Cancel
                  </button>
                </div>
              )}

              {!cleanMode &&
                viewMode === 'studio' &&
                !cameraBooting &&
                (visibleCameraError ||
                  vtuber.trackingError ||
                  stageRecorder.error ||
                  popout.error) && (
                  <div className="kv-stage-toast error" role="status">
                    <AlertTriangleIcon size={14} />
                    <span>
                      {stageRecorder.error ??
                        popout.error ??
                        visibleCameraError ??
                        vtuber.trackingError}
                    </span>
                    {visibleCameraError && (
                      <>
                        <button type="button" className="kv-chip-btn on" onClick={startTracking}>
                          Retry
                        </button>
                        <button
                          type="button"
                          className="kv-chip-btn"
                          onClick={() => setDismissedError(vtuber.error)}
                        >
                          <XIcon size={11} />
                        </button>
                      </>
                    )}
                  </div>
                )}

              {!cleanMode && (
                <div className="kv-stage-hud">
                  <div className="kv-hud-pill">
                    <span
                      className={`kv-dot ${
                        (vtuber.isLoaded && vtuber.isTracking) || audioLipSync.enabled ? 'live' : ''
                      }`}
                    />
                    <span>
                      {vtuber.isLoaded && vtuber.isTracking
                        ? 'LIVE'
                        : audioLipSync.usingExternal
                          ? 'VOICE SYNC'
                          : audioLipSync.enabled
                            ? 'MIC LIVE'
                            : activeAvatarName}
                    </span>
                  </div>
                  {viewMode === 'voice' ? (
                    <button
                      type="button"
                      className="kv-hud-pill clickable"
                      onClick={() => setViewMode('studio')}
                    >
                      Studio
                    </button>
                  ) : (
                    vtuber.pose && (
                      <span className="kv-hud-pill mono">
                        {`${(vtuber.pose.headX * 10).toFixed(0)}° / ${(vtuber.pose.headY * 10).toFixed(0)}°`}
                      </span>
                    )
                  )}
                </div>
              )}

              {!cleanMode && viewMode === 'studio' && showWebcamPip && (
                <WebcamPreview
                  videoRef={videoRef}
                  landmarksRef={vtuber.landmarksRef}
                  bodyTrackingRef={vtuber.bodyTrackingRef}
                  onClose={() => setShowWebcamPip(false)}
                />
              )}

              {!cleanMode && viewMode === 'studio' && (
                <PerformanceMonitor
                  fps={vtuber.fps}
                  inferenceTime={vtuber.inferenceTime}
                  isTracking={vtuber.isTracking}
                />
              )}
            </div>

            {/* Clean Zero-Overflow Floating Stage Action Dock */}
            {!cleanMode && viewMode === 'studio' && (
              <div className="kv-dock" role="toolbar" aria-label="Stage actions">
                <button
                  type="button"
                  className={`kv-dock-btn ${vtuber.isTracking ? 'active' : ''}`}
                  onClick={vtuber.isLoaded ? vtuber.toggleTracking : startTracking}
                  disabled={cameraBooting}
                  title="Start / Pause Webcam Tracking (Space)"
                >
                  {vtuber.isLoaded && vtuber.isTracking ? (
                    <PauseIcon size={14} />
                  ) : (
                    <PlayIcon size={14} />
                  )}
                  <span>{vtuber.isLoaded && vtuber.isTracking ? 'Pause' : 'Cam'}</span>
                </button>

                <button
                  type="button"
                  className={`kv-dock-btn ${audioLipSync.enabled ? 'active' : ''}`}
                  onClick={audioLipSync.toggle}
                  disabled={audioLipSync.usingExternal}
                  title={
                    audioLipSync.usingExternal
                      ? 'Lip-Sync driven automatically by KageVox Voice'
                      : 'Toggle Direct Microphone Lip-Sync'
                  }
                >
                  {audioLipSync.enabled ? <MicIcon size={14} /> : <MicOffIcon size={14} />}
                  <span>Mic</span>
                </button>

                <button
                  type="button"
                  className={`kv-dock-btn ${
                    voice.telemetry.running && voice.source === 'sample' ? 'active' : ''
                  }`}
                  onClick={() => {
                    physicsControllerRef.current.triggerMotion('nod');
                    void voice.handleQuickTestVoice();
                  }}
                  title="Zero-Mic Live Demo: Play character voice + real-time lip-sync & physics"
                >
                  <WaveIcon size={14} />
                  <span>
                    {voice.telemetry.running && voice.source === 'sample' ? 'Stop' : 'Demo'}
                  </span>
                </button>

                <button
                  type="button"
                  className="kv-dock-btn"
                  onClick={() => physicsControllerRef.current.triggerMotion('wave')}
                  title="Trigger Live Greeting Wave & Hair Physics (7)"
                >
                  <SparklesIcon size={13} />
                  <span>Wave</span>
                </button>

                <button
                  type="button"
                  className={`kv-dock-btn ${trackingTuning.grooveMode ? 'active' : ''}`}
                  onClick={() =>
                    setTrackingTuning((prev) => ({ ...prev, grooveMode: !prev.grooveMode }))
                  }
                  title="Toggle Continuous Idol Groove Physics (G)"
                >
                  <span>Groove</span>
                </button>

                <span className="kv-dock-sep" aria-hidden="true" />

                <button
                  type="button"
                  className={`kv-dock-btn ${calibratedFlash ? 'ok' : hasCalibration ? 'active' : ''}`}
                  onClick={handleCalibrate}
                  disabled={!vtuber.isLoaded}
                  title="Calibrate Neutral Center Pose (C)"
                >
                  <TargetIcon size={14} />
                  <span>Center</span>
                </button>

                <span className="kv-dock-sep" aria-hidden="true" />

                <button
                  type="button"
                  className={`kv-dock-icon ${showWebcamPip ? 'active' : ''}`}
                  onClick={() => setShowWebcamPip((v) => !v)}
                  aria-label="Face Mesh PiP"
                  title="Webcam Face Mesh PiP (V)"
                >
                  <VideoIcon size={14} />
                </button>

                <button
                  type="button"
                  className={`kv-dock-icon ${mirrored ? 'active' : ''}`}
                  onClick={() => setMirrored((v) => !v)}
                  aria-label="Mirror Avatar"
                  title="Mirror Avatar (M)"
                >
                  <FlipHorizontalIcon size={14} />
                </button>

                <button
                  type="button"
                  className={`kv-dock-icon ${snapshotSaved ? 'ok' : ''}`}
                  onClick={handleSnapshot}
                  aria-label="Save HD Snapshot"
                  title="Save 1024×1024 PNG Snapshot"
                >
                  {snapshotSaved ? <CheckIcon size={14} /> : <CameraIcon size={14} />}
                </button>

                {stageRecorder.supported && (
                  <button
                    type="button"
                    className={`kv-dock-btn ${stageRecorder.isRecording ? 'danger' : ''}`}
                    onClick={handleToggleRecording}
                    title="Record HD WebM video with converted voice audio"
                  >
                    {stageRecorder.isRecording ? (
                      <StopSquareIcon size={13} />
                    ) : (
                      <RecordIcon size={14} />
                    )}
                    <span>{stageRecorder.isRecording ? 'Stop' : 'Rec'}</span>
                  </button>
                )}

                <span className="kv-dock-sep" aria-hidden="true" />

                <button
                  type="button"
                  className={`kv-dock-btn ${popout.isOpen ? 'active' : ''}`}
                  onClick={popout.togglePopout}
                  title="Open Frameless OBS Pop-Out Stage Window"
                >
                  <ExternalLinkIcon size={13} />
                  <span>OBS</span>
                </button>

                <button
                  type="button"
                  className="kv-dock-icon"
                  onClick={() => setCleanMode(true)}
                  aria-label="OBS Clean Mode"
                  title="OBS Clean Mode (Z)"
                >
                  <EyeOffIcon size={14} />
                </button>

                <button
                  type="button"
                  className="kv-dock-icon"
                  onClick={toggleFullscreen}
                  aria-label="Toggle Fullscreen"
                  title="Toggle Fullscreen"
                >
                  {isFullscreen ? <MinimizeIcon size={14} /> : <MaximizeIcon size={14} />}
                </button>
              </div>
            )}
          </div>
        </main>

        {/* RIGHT RAIL: ALWAYS-LIVE KAGEVOX VOICE RACK & OSCILLOSCOPE */}
        {!cleanMode && viewMode === 'studio' && (
          <aside className="kv-rail right" aria-label="KageVox Voice Rack">
            <div className="kv-rail-body">
              <VoicePanel
                voice={voice}
                variant="compact"
                activeModelName={activeAvatarName}
                activePersona={activePersonaId ? activePersona : null}
                lipSyncLabel={audioLipSync.usingExternal ? 'Synced' : audioLipSync.sourceLabel}
                lipSyncSynced={audioLipSync.usingExternal}
                onOpenExpanded={() => setViewMode('voice')}
                onTtsMouthLevel={(lvl) => {
                  ttsMouthRef.current = lvl;
                }}
                onCompanionEmotion={handleCompanionEmotion}
              />
            </div>
          </aside>
        )}
      </div>
    </div>
  );
}

export default App;
