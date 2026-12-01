/**
 * Hardware capability detection & Low-End PC performance budgeting for KageVox.
 *
 * Automatically detects dual-core / 4 GB RAM / integrated or software-rendered GPUs
 * and scales 3D VRM / Live2D WebGL resolution, frame rate, webcam capture resolution,
 * SpringBone sub-stepping, Oscilloscope redraws, and ONNX WASM / RVC server buffers
 * so KageVox runs smoothly on low-end laptops and older PCs.
 */

export const PERFORMANCE_TIERS = ['auto', 'low', 'balanced', 'ultra'] as const;
export type PerformanceTier = (typeof PERFORMANCE_TIERS)[number];

export interface HardwareCapabilities {
  cpuCores: number;
  deviceMemoryGb: number | null;
  gpuRenderer: string;
  isWeakGpu: boolean;
  isLowEndHardware: boolean;
  summary: string;
}

export interface PerformanceBudget {
  resolvedTier: Exclude<PerformanceTier, 'auto'>;
  isLowSpec: boolean;
  /** Offscreen WebGL resolution for 3D VRM & Live2D Cubism (512 = 4x fewer pixels than 1024). */
  stageSizePx: 512 | 768 | 1024;
  /** Maximum stage render FPS (also pauses automatically when browser tab is hidden). */
  stageMaxFps: number;
  /** Ideal webcam capture dimensions & frame rate for MediaPipe FaceMesh. */
  cameraWidth: number;
  cameraHeight: number;
  cameraFps: number;
  /** Step VRM SpringBone hair/cloth physics every Nth frame (2 = 50% CPU savings). */
  springBoneStride: 1 | 2;
  /** Active oscilloscope redraw FPS (0 FPS static when voice engine is idle). */
  oscilloscopeFps: number;
  /** Disable ONNX WASM pre-allocated CPU memory arena to save ~150-250 MB RAM on 4 GB machines. */
  onnxLowMemory: boolean;
  /** Live Neural ONNX hop size in 16 kHz samples (larger hop prevents queue buildup on slow CPUs). */
  onnxLiveHop16k: number;
}

const WEAK_GPU_PATTERNS = [
  /swiftshader/i,
  /llvmpipe/i,
  /softpipe/i,
  /software/i,
  /basic render driver/i,
  /intel\(r\)\s*hd graphics(\s+[2345]\d{2,3})?\b/i,
  /uhd graphics\s*(600|605|610|615|620)\b/i,
  /hd graphics\s*(400|405|500|505|510|515|520|530)\b/i,
  /mali-[34]/i,
  /adreno\s*\(tm\)\s*[2345]/i,
  /powervr/i,
];

export function isPerformanceTier(value: unknown): value is PerformanceTier {
  return typeof value === 'string' && (PERFORMANCE_TIERS as readonly string[]).includes(value);
}

export function isWeakGpuRenderer(renderer: string): boolean {
  if (!renderer) return false;
  return WEAK_GPU_PATTERNS.some((re) => re.test(renderer));
}

let cachedCapabilities: HardwareCapabilities | null = null;

export function probeWebGlRendererString(): string {
  if (typeof document === 'undefined') return '';
  try {
    const canvas = document.createElement('canvas');
    canvas.width = 1;
    canvas.height = 1;
    const gl =
      (canvas.getContext('webgl', { powerPreference: 'low-power' }) as WebGLRenderingContext | null) ??
      (canvas.getContext('experimental-webgl') as WebGLRenderingContext | null);
    if (!gl) return 'Unavailable';
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    const renderer = dbg
      ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || '')
      : String(gl.getParameter(gl.RENDERER) || '');
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return renderer.trim();
  } catch {
    return '';
  }
}

export function detectHardwareCapabilities(overrides?: {
  cpuCores?: number;
  deviceMemoryGb?: number | null;
  gpuRenderer?: string;
}): HardwareCapabilities {
  if (!overrides && cachedCapabilities) {
    return cachedCapabilities;
  }

  const nav = typeof navigator !== 'undefined' ? navigator : undefined;
  const cpuCores =
    overrides?.cpuCores ??
    (typeof nav?.hardwareConcurrency === 'number' && nav.hardwareConcurrency > 0
      ? nav.hardwareConcurrency
      : 4);
  const rawMem =
    overrides && 'deviceMemoryGb' in overrides
      ? overrides.deviceMemoryGb
      : typeof (nav as unknown as { deviceMemory?: number } | undefined)?.deviceMemory === 'number'
        ? (nav as unknown as { deviceMemory: number }).deviceMemory
        : null;
  const deviceMemoryGb = typeof rawMem === 'number' && rawMem > 0 ? rawMem : null;
  const gpuRenderer = overrides?.gpuRenderer ?? probeWebGlRendererString();
  const isWeakGpu = gpuRenderer === 'Unavailable' || isWeakGpuRenderer(gpuRenderer);

  const isLowEndHardware =
    cpuCores <= 4 || (deviceMemoryGb !== null && deviceMemoryGb <= 4) || isWeakGpu;

  const memPart = deviceMemoryGb !== null ? ` · ${deviceMemoryGb} GB RAM` : '';
  const gpuShort = gpuRenderer
    ? ` · ${gpuRenderer.replace(/\s*\(0x[0-9a-f]+\).*$/i, '').slice(0, 34)}`
    : '';
  const summary = `${cpuCores} threads${memPart}${gpuShort}`;

  const result: HardwareCapabilities = {
    cpuCores,
    deviceMemoryGb,
    gpuRenderer,
    isWeakGpu,
    isLowEndHardware,
    summary,
  };
  if (!overrides) {
    cachedCapabilities = result;
  }
  return result;
}

export function resolvePerformanceBudget(
  tier: PerformanceTier,
  hw: HardwareCapabilities,
  userMaxFps = 30,
): PerformanceBudget {
  const resolvedTier: Exclude<PerformanceTier, 'auto'> =
    tier === 'auto'
      ? hw.isLowEndHardware
        ? 'low'
        : hw.cpuCores >= 8 && (hw.deviceMemoryGb === null || hw.deviceMemoryGb >= 8) && !hw.isWeakGpu
          ? 'ultra'
          : 'balanced'
      : tier;

  if (resolvedTier === 'low') {
    const cappedFps = Math.min(userMaxFps, 24);
    return {
      resolvedTier: 'low',
      isLowSpec: true,
      stageSizePx: 512,
      stageMaxFps: cappedFps,
      cameraWidth: 320,
      cameraHeight: 240,
      cameraFps: 15,
      springBoneStride: 2,
      oscilloscopeFps: 12,
      onnxLowMemory: true,
      onnxLiveHop16k: 14400, // 900 ms hop @ 16 kHz prevents queue lag on 2-4 core CPUs
    };
  }

  if (resolvedTier === 'balanced') {
    return {
      resolvedTier: 'balanced',
      isLowSpec: false,
      stageSizePx: 768,
      stageMaxFps: Math.min(userMaxFps, 30),
      cameraWidth: 640,
      cameraHeight: 480,
      cameraFps: Math.min(userMaxFps, 24),
      springBoneStride: 1,
      oscilloscopeFps: 24,
      onnxLowMemory: hw.deviceMemoryGb !== null && hw.deviceMemoryGb <= 6,
      onnxLiveHop16k: 11520,
    };
  }

  return {
    resolvedTier: 'ultra',
    isLowSpec: false,
    stageSizePx: 1024,
    stageMaxFps: userMaxFps,
    cameraWidth: 640,
    cameraHeight: 480,
    cameraFps: Math.min(userMaxFps, 30),
    springBoneStride: 1,
    oscilloscopeFps: 30,
    onnxLowMemory: false,
    onnxLiveHop16k: 11520,
  };
}
