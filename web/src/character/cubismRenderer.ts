/**
 * VTube Studio / Live2D Cubism 3.0–5.0 WebGL Renderer (`Live2DCubismRenderer`).
 *
 * Powers real VTube Studio models (`.model3.json` + `.moc3` + `.physics3.json` +
 * `.pose3.json` + `.exp3.json` + `.vtube.json`) directly in the browser using:
 *  - Official redistributable `Live2DCubismCore` WASM runtime (`public/live2d/live2dcubismcore.min.js`)
 *  - Hardware 8-bit WebGL Stencil Buffer ArtMesh clipping (pixel-crisp iris & inner-mouth masks)
 *  - Exact Cubism 5 multi-pendulum `.physics3.json` solver + live ambient wind injection
 *  - VTube Studio `.vtube.json` custom parameter router + MediaPipe Webcam & Voice Lip-Sync
 *  - Both `ParamAngleX` (Cubism 3/4/5) and `PARAM_ANGLE_X` (VTS / Cubism 2 naming) compatibility
 */
import { Face } from 'kalidokit';
import type {
  CubismExp3Json,
  CubismPhysics3Json,
  LoadedLive2DBundle,
  LoadedLive2DExpression,
  VTubeParameterMapping,
} from '../studio/live2dCatalog';
import type {
  ExpressionState,
  StageCameraConfig,
  TrackingTuning,
} from '../types';
import {
  solveUpperBody,
  type BodyTrackingFrame,
} from '../utils/bodyTracking';
import type { Landmark, PoseData } from '../utils/poseExtractor';
import type { VtuberPhysicsFrame } from '../utils/vtuberPhysics';

// Minimal TypeScript surface for window.Live2DCubismCore
interface CubismCoreParameters {
  count: number;
  ids: string[];
  minimumValues: Float32Array;
  maximumValues: Float32Array;
  defaultValues: Float32Array;
  values: Float32Array;
}

interface CubismCoreParts {
  count: number;
  ids: string[];
  opacities: Float32Array;
}

interface CubismCoreDrawables {
  count: number;
  ids: string[];
  constantFlags: Uint8Array;
  dynamicFlags: Uint8Array;
  textureIndices: Int32Array;
  renderOrders: Int32Array;
  opacities: Float32Array;
  maskCounts: Int32Array;
  masks: Int32Array[];
  vertexCounts: Int32Array;
  vertexPositions: Float32Array[];
  vertexUvs: Float32Array[];
  indexCounts: Int32Array;
  indices: Uint16Array[];
  multiplyColors: Float32Array;
  screenColors: Float32Array;
  resetDynamicFlags(): void;
}

interface CubismCoreModel {
  parameters: CubismCoreParameters;
  parts: CubismCoreParts;
  drawables: CubismCoreDrawables;
  canvasinfo: {
    CanvasWidth: number;
    CanvasHeight: number;
    CanvasOriginX: number;
    CanvasOriginY: number;
    PixelsPerUnit: number;
  };
  update(): void;
  release(): void;
}

interface CubismCoreMoc {
  _release(): void;
}

interface CubismCoreNamespace {
  Version: { csmGetVersion(): number };
  Moc: { fromArrayBuffer(buffer: ArrayBuffer): CubismCoreMoc | null };
  Model: { fromMoc(moc: CubismCoreMoc): CubismCoreModel | null };
  Utils: {
    hasBlendAdditiveBit(flags: number): boolean;
    hasBlendMultiplicativeBit(flags: number): boolean;
    hasIsDoubleSidedBit(flags: number): boolean;
    hasIsInvertedMaskBit(flags: number): boolean;
    hasIsVisibleBit(flags: number): boolean;
  };
}

declare global {
  interface Window {
    Live2DCubismCore?: CubismCoreNamespace;
  }
}

let cubismCorePromise: Promise<CubismCoreNamespace> | null = null;

function isCoreInitialized(): CubismCoreNamespace | null {
  if (typeof window === 'undefined' || !window.Live2DCubismCore) return null;
  try {
    const v = window.Live2DCubismCore.Version.csmGetVersion();
    return v > 0 ? window.Live2DCubismCore : null;
  } catch {
    return null;
  }
}

export function ensureCubismCoreLoaded(): Promise<CubismCoreNamespace> {
  const ready = isCoreInitialized();
  if (ready) return Promise.resolve(ready);
  if (cubismCorePromise) return cubismCorePromise;

  cubismCorePromise = new Promise<CubismCoreNamespace>((resolve, reject) => {
    if (typeof document === 'undefined') {
      cubismCorePromise = null;
      reject(new Error('Live2D Cubism requires a browser DOM environment'));
      return;
    }

    const baseUrl =
      typeof import.meta !== 'undefined' && import.meta.env?.BASE_URL
        ? import.meta.env.BASE_URL
        : './';
    const normalizedBase = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
    const scriptUrls = [
      `${normalizedBase}live2d/live2dcubismcore.min.js`,
      'https://cubism.live2d.com/sdk-web/cubismcore/live2dcubismcore.min.js',
    ];

    const waitUntilWasmReady = (timeoutMs = 6000) => {
      const start = Date.now();
      const poll = () => {
        const core = isCoreInitialized();
        if (core) {
          resolve(core);
          return;
        }
        if (Date.now() - start > timeoutMs) {
          cubismCorePromise = null;
          reject(new Error('Timed out initializing Live2D Cubism Core WASM'));
          return;
        }
        setTimeout(poll, 16);
      };
      poll();
    };

    const tryScriptIndex = (idx: number) => {
      if (idx >= scriptUrls.length) {
        cubismCorePromise = null;
        reject(new Error('Failed to load Live2D Cubism Core script'));
        return;
      }
      const script = document.createElement('script');
      script.src = scriptUrls[idx]!;
      script.async = true;
      script.onload = () => waitUntilWasmReady();
      script.onerror = () => {
        script.remove();
        tryScriptIndex(idx + 1);
      };
      document.head.appendChild(script);
    };

    tryScriptIndex(0);
  });

  return cubismCorePromise;
}

// ---------------------------------------------------------------------------
// Cubism 5 `.physics3.json` Multi-Pendulum Physics Solver
// ---------------------------------------------------------------------------

interface PhysicsParticle {
  x: number;
  y: number;
  lastX: number;
  lastY: number;
  vx: number;
  vy: number;
  lastGravX: number;
  lastGravY: number;
  mobility: number;
  delay: number;
  acceleration: number;
  radius: number;
}

interface CompiledPhysicsSubRig {
  inputs: Array<{
    paramIndex: number;
    weight: number;
    type: 'X' | 'Y' | 'Angle';
    reflect: boolean;
  }>;
  outputs: Array<{
    paramIndex: number;
    vertexIndex: number;
    scale: number;
    weight: number;
    type: 'X' | 'Y' | 'Angle';
    reflect: boolean;
    prevValue: number;
    currValue: number;
  }>;
  particles: PhysicsParticle[];
  posNorm: { min: number; def: number; max: number };
  angNorm: { min: number; def: number; max: number };
}

const AIR_RESISTANCE = 5.0;
const MOVEMENT_THRESHOLD = 0.001;
const MAX_PHYSICS_DT = 0.25;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function directionToRadian(fromX: number, fromY: number, toX: number, toY: number): number {
  let ret = Math.atan2(toY, toX) - Math.atan2(fromY, fromX);
  while (ret < -Math.PI) ret += Math.PI * 2;
  while (ret > Math.PI) ret -= Math.PI * 2;
  return ret;
}

function normalizePhysicsInput(
  value: number,
  pMin: number,
  pMax: number,
  nMin: number,
  nMax: number,
  nDef: number,
  reflect: boolean,
): number {
  const hi = Math.max(pMin, pMax);
  const lo = Math.min(pMin, pMax);
  const v = clamp(value, lo, hi);
  const minNorm = Math.min(nMin, nMax);
  const maxNorm = Math.max(nMin, nMax);
  const midVal = lo + Math.abs(hi - lo) * 0.5;
  const diff = v - midVal;
  let result = nDef;
  if (diff > 1e-6) {
    const pLen = hi - midVal;
    if (pLen !== 0) result = nDef + diff * ((maxNorm - nDef) / pLen);
  } else if (diff < -1e-6) {
    const pLen = lo - midVal;
    if (pLen !== 0) result = nDef + diff * ((minNorm - nDef) / pLen);
  }
  return reflect ? result : -result;
}

class CubismPhysicsEngine {
  private subRigs: CompiledPhysicsSubRig[] = [];
  private fps = 60;
  private remainTime = 0;
  private paramCache: Float32Array;
  private paramInputCache: Float32Array;

  constructor(json: CubismPhysics3Json, paramIds: string[], defaultValues: Float32Array) {
    const idMap = new Map<string, number>();
    paramIds.forEach((id, idx) => idMap.set(id, idx));

    this.fps = json.Meta?.Fps && json.Meta.Fps > 0 ? json.Meta.Fps : 60;
    this.paramCache = new Float32Array(defaultValues);
    this.paramInputCache = new Float32Array(defaultValues);

    for (const s of json.PhysicsSettings ?? []) {
      const particles: PhysicsParticle[] = [];
      for (let i = 0; i < s.Vertices.length; i++) {
        const v = s.Vertices[i]!;
        const prevY = i === 0 ? 0 : particles[i - 1]!.y + v.Radius;
        particles.push({
          x: 0,
          y: prevY,
          lastX: 0,
          lastY: prevY,
          vx: 0,
          vy: 0,
          lastGravX: 0,
          lastGravY: 1,
          mobility: v.Mobility,
          delay: v.Delay,
          acceleration: v.Acceleration,
          radius: v.Radius,
        });
      }
      if (particles.length < 2) continue;

      const inputs = s.Input.map((inp) => ({
        paramIndex: idMap.get(inp.Source.Id) ?? -1,
        weight: clamp(inp.Weight / 100, 0, 1),
        type: inp.Type,
        reflect: Boolean(inp.Reflect),
      })).filter((inp) => inp.paramIndex >= 0);

      const outputs = s.Output.map((out) => ({
        paramIndex: idMap.get(out.Destination.Id) ?? -1,
        vertexIndex: out.VertexIndex,
        scale: out.Scale,
        weight: clamp(out.Weight / 100, 0, 1),
        type: out.Type,
        reflect: Boolean(out.Reflect),
        prevValue: 0,
        currValue: 0,
      })).filter(
        (out) => out.paramIndex >= 0 && out.vertexIndex >= 1 && out.vertexIndex < particles.length,
      );

      if (outputs.length === 0) continue;
      this.subRigs.push({
        inputs,
        outputs,
        particles,
        posNorm: {
          min: s.Normalization.Position.Minimum,
          def: s.Normalization.Position.Default,
          max: s.Normalization.Position.Maximum,
        },
        angNorm: {
          min: s.Normalization.Angle.Minimum,
          def: s.Normalization.Angle.Default,
          max: s.Normalization.Angle.Maximum,
        },
      });
    }
  }

  getSubRigCount(): number {
    return this.subRigs.length;
  }

  evaluate(params: CubismCoreParameters, dtSec: number, windX: number, windY: number): void {
    if (dtSec <= 0 || this.subRigs.length === 0) return;
    const values = params.values;
    const mins = params.minimumValues;
    const maxs = params.maximumValues;

    this.remainTime += dtSec;
    if (this.remainTime > MAX_PHYSICS_DT) this.remainTime = MAX_PHYSICS_DT;

    const stepDt = 1 / this.fps;
    while (this.remainTime >= stepDt) {
      for (const rig of this.subRigs) {
        for (const out of rig.outputs) {
          out.prevValue = out.currValue;
        }
      }

      const inputWeight = stepDt / this.remainTime;
      for (let j = 0; j < values.length; j++) {
        const blended = this.paramInputCache[j]! * (1 - inputWeight) + values[j]! * inputWeight;
        this.paramCache[j] = blended;
        this.paramInputCache[j] = blended;
      }

      for (const rig of this.subRigs) {
        let tx = 0;
        let ty = 0;
        let totalAngleDeg = 0;

        for (const inp of rig.inputs) {
          const idx = inp.paramIndex;
          const v = this.paramCache[idx]!;
          if (inp.type === 'X') {
            tx +=
              normalizePhysicsInput(
                v,
                mins[idx]!,
                maxs[idx]!,
                rig.posNorm.min,
                rig.posNorm.max,
                rig.posNorm.def,
                inp.reflect,
              ) * inp.weight;
          } else if (inp.type === 'Y') {
            ty +=
              normalizePhysicsInput(
                v,
                mins[idx]!,
                maxs[idx]!,
                rig.posNorm.min,
                rig.posNorm.max,
                rig.posNorm.def,
                inp.reflect,
              ) * inp.weight;
          } else {
            totalAngleDeg +=
              normalizePhysicsInput(
                v,
                mins[idx]!,
                maxs[idx]!,
                rig.angNorm.min,
                rig.angNorm.max,
                rig.angNorm.def,
                inp.reflect,
              ) * inp.weight;
          }
        }

        const radNeg = (-totalAngleDeg * Math.PI) / 180;
        const cNeg = Math.cos(radNeg);
        const sNeg = Math.sin(radNeg);
        const rotTx = tx * cNeg - ty * sNeg;
        const rotTy = tx * sNeg + ty * cNeg;

        const pts = rig.particles;
        pts[0]!.x = rotTx;
        pts[0]!.y = rotTy;

        const totalRad = (totalAngleDeg * Math.PI) / 180;
        const gx = Math.sin(totalRad);
        const gy = Math.cos(totalRad);
        const threshold = MOVEMENT_THRESHOLD * Math.max(1, Math.abs(rig.posNorm.max));

        for (let i = 1; i < pts.length; i++) {
          const p = pts[i]!;
          const prev = pts[i - 1]!;
          const fx = gx * p.acceleration + windX;
          const fy = gy * p.acceleration + windY;
          p.lastX = p.x;
          p.lastY = p.y;

          const delay = p.delay * stepDt * 30;
          let dx = p.x - prev.x;
          let dy = p.y - prev.y;

          const rotRad = directionToRadian(p.lastGravX, p.lastGravY, gx, gy) / AIR_RESISTANCE;
          const cr = Math.cos(rotRad);
          const sr = Math.sin(rotRad);
          const rdx = cr * dx - dy * sr;
          const rdy = sr * dx + cr * dy;
          dx = rdx;
          dy = rdy;

          let nx = prev.x + dx + p.vx * delay + fx * delay * delay;
          let ny = prev.y + dy + p.vy * delay + fy * delay * delay;

          let ndx = nx - prev.x;
          let ndy = ny - prev.y;
          const len = Math.hypot(ndx, ndy);
          if (len > 1e-6) {
            ndx /= len;
            ndy /= len;
            nx = prev.x + ndx * p.radius;
            ny = prev.y + ndy * p.radius;
          } else {
            nx = prev.x;
            ny = prev.y + p.radius;
          }

          if (Math.abs(nx) < threshold) nx = 0;
          p.x = nx;
          p.y = ny;

          if (delay > 1e-6) {
            p.vx = ((p.x - p.lastX) / delay) * p.mobility;
            p.vy = ((p.y - p.lastY) / delay) * p.mobility;
          }
          p.lastGravX = gx;
          p.lastGravY = gy;
        }

        for (const out of rig.outputs) {
          const p = pts[out.vertexIndex]!;
          const prev = pts[out.vertexIndex - 1]!;
          const dx = p.x - prev.x;
          const dy = p.y - prev.y;
          let rawVal: number;
          if (out.type === 'X') {
            rawVal = out.reflect ? -dx : dx;
          } else if (out.type === 'Y') {
            rawVal = out.reflect ? -dy : dy;
          } else {
            let pgx = 0;
            let pgy = 1;
            if (out.vertexIndex >= 2) {
              const pprev = pts[out.vertexIndex - 2]!;
              pgx = prev.x - pprev.x;
              pgy = prev.y - pprev.y;
            }
            rawVal = directionToRadian(pgx, pgy, dx, dy);
            if (out.reflect) rawVal = -rawVal;
          }
          out.currValue = rawVal;

          // Propagate chained physics outputs (e.g. root hair -> tip hair sub-rig)
          const pIdx = out.paramIndex;
          const scaled = clamp(rawVal * out.scale, mins[pIdx]!, maxs[pIdx]!);
          this.paramCache[pIdx] = lerp(this.paramCache[pIdx]!, scaled, out.weight);
        }
      }

      this.remainTime -= stepDt;
    }

    const alpha = clamp(this.remainTime / stepDt, 0, 1);
    for (const rig of this.subRigs) {
      for (const out of rig.outputs) {
        const pIdx = out.paramIndex;
        const interp = lerp(out.prevValue, out.currValue, alpha);
        const scaled = clamp(interp * out.scale, mins[pIdx]!, maxs[pIdx]!);
        values[pIdx] = lerp(values[pIdx]!, scaled, out.weight);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// WebGL Shaders for Cubism 5 ArtMeshes + Stencil Clipping
// ---------------------------------------------------------------------------

const DRAW_VS = `
precision highp float;
attribute vec2 a_pos;
attribute vec2 a_uv;
varying vec2 v_uv;
uniform vec2 u_scale;
uniform vec2 u_translate;

void main() {
  gl_Position = vec4(a_pos * u_scale + u_translate, 0.0, 1.0);
  v_uv = vec2(a_uv.x, 1.0 - a_uv.y);
}
`;

const DRAW_FS = `
precision mediump float;
varying vec2 v_uv;
uniform sampler2D u_tex;
uniform float u_opacity;
uniform vec3 u_multiplyColor;
uniform vec3 u_screenColor;

void main() {
  vec4 texColor = texture2D(u_tex, v_uv);
  if (texColor.a < 0.002) {
    discard;
  }
  texColor.rgb = texColor.rgb * u_multiplyColor;
  texColor.rgb = (texColor.rgb + u_screenColor * texColor.a) - (texColor.rgb * u_screenColor);
  gl_FragColor = texColor * u_opacity;
}
`;

const MASK_FS = `
precision mediump float;
varying vec2 v_uv;
uniform sampler2D u_tex;

void main() {
  vec4 texColor = texture2D(u_tex, v_uv);
  if (texColor.a < 0.05) {
    discard;
  }
  gl_FragColor = vec4(1.0);
}
`;

function compileGlProgram(
  gl: WebGLRenderingContext | WebGL2RenderingContext,
  vsSrc: string,
  fsSrc: string,
): WebGLProgram | null {
  const mkShader = (type: number, src: string) => {
    const sh = gl.createShader(type);
    if (!sh) return null;
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      gl.deleteShader(sh);
      return null;
    }
    return sh;
  };
  const vs = mkShader(gl.VERTEX_SHADER, vsSrc);
  const fs = mkShader(gl.FRAGMENT_SHADER, fsSrc);
  if (!vs || !fs) return null;
  const prog = gl.createProgram();
  if (!prog) return null;
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    gl.deleteProgram(prog);
    return null;
  }
  return prog;
}

function loadImageFromBlob(blob: Blob): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('Failed to decode Live2D PNG texture'));
    };
    img.src = url;
  });
}

function computeSafeAtlasMaxDim(textureCount: number, glMaxTextureSize: number): number {
  const hwCap = Math.max(1024, Math.min(glMaxTextureSize || 4096, 4096));
  // Keep multi-atlas VTube Studio packs (e.g. 17x 4096px or 8192px) safely inside WebGL VRAM
  if (textureCount > 8) return Math.min(hwCap, 2048);
  return hwCap;
}

function resizeAtlasIfNeeded(
  img: HTMLImageElement,
  maxDim: number,
): { source: HTMLImageElement | HTMLCanvasElement; width: number; height: number; tempCanvas: HTMLCanvasElement | null } {
  const w = img.naturalWidth;
  const h = img.naturalHeight;
  if (w <= maxDim && h <= maxDim) {
    return { source: img, width: w, height: h, tempCanvas: null };
  }
  const scale = maxDim / Math.max(w, h);
  const dstW = Math.max(16, Math.round(w * scale));
  const dstH = Math.max(16, Math.round(h * scale));
  const canvas = document.createElement('canvas');
  canvas.width = dstW;
  canvas.height = dstH;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    return { source: img, width: w, height: h, tempCanvas: null };
  }
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, 0, 0, dstW, dstH);
  return { source: canvas, width: dstW, height: dstH, tempCanvas: canvas };
}

export class Live2DCubismRenderer {
  private canvas: HTMLCanvasElement;
  private gl: WebGLRenderingContext | WebGL2RenderingContext | null = null;
  private drawProg: WebGLProgram | null = null;
  private maskProg: WebGLProgram | null = null;
  private posBuf: WebGLBuffer | null = null;
  private uvBuf: WebGLBuffer | null = null;
  private idxBuf: WebGLBuffer | null = null;

  private drawLocs: {
    aPos: number;
    aUv: number;
    uScale: WebGLUniformLocation | null;
    uTranslate: WebGLUniformLocation | null;
    uTex: WebGLUniformLocation | null;
    uOpacity: WebGLUniformLocation | null;
    uMultiply: WebGLUniformLocation | null;
    uScreen: WebGLUniformLocation | null;
  } | null = null;

  private maskLocs: {
    aPos: number;
    aUv: number;
    uScale: WebGLUniformLocation | null;
    uTranslate: WebGLUniformLocation | null;
    uTex: WebGLUniformLocation | null;
  } | null = null;

  private core: CubismCoreNamespace | null = null;
  private moc: CubismCoreMoc | null = null;
  private model: CubismCoreModel | null = null;
  private textures: WebGLTexture[] = [];
  private paramIndexMap = new Map<string, number>();
  private physics: CubismPhysicsEngine | null = null;
  private poseGroups: number[][] = [];
  private expressions: LoadedLive2DExpression[] = [];
  private activeExpressionId: string | null = null;
  private activeExpressionWeight = 0;
  private targetExpression: LoadedLive2DExpression | null = null;
  private lipSyncIndices: number[] = [];
  private eyeBlinkIndices: number[] = [];
  private vtubeMappings: Array<VTubeParameterMapping & { outIdx: number }> = [];

  private baseScale = 1.6;
  private baseCenterX = 0;
  private baseCenterY = 0;
  private cameraConfig: StageCameraConfig = { zoom: 1, offsetX: 0, offsetY: 0, orbitYaw: 0 };

  private ready = false;
  private loading = false;
  private contextLost = false;
  private lastError: string | null = null;
  private loadedKey: string | null = null;
  private lastRenderMs = 0;
  private sortedDrawIndices: number[] = [];

  private smoothed = {
    angleX: 0,
    angleY: 0,
    angleZ: 0,
    bodyX: 0,
    bodyY: 0,
    bodyZ: 0,
    eyeL: 1,
    eyeR: 1,
    eyeSmile: 0,
    ballX: 0,
    ballY: 0,
    browY: 0,
    mouthOpen: 0,
    mouthForm: 0.15,
    cheek: 0,
  };

  constructor(size = 1024) {
    const canvas = document.createElement('canvas');
    canvas.width = size;
    canvas.height = size;
    this.canvas = canvas;
    this.lastRenderMs = typeof performance !== 'undefined' ? performance.now() : 0;

    canvas.addEventListener('webglcontextlost', (e) => {
      e.preventDefault();
      this.contextLost = true;
    });
    canvas.addEventListener('webglcontextrestored', () => {
      this.contextLost = false;
    });

    const attrs: WebGLContextAttributes = {
      alpha: true,
      premultipliedAlpha: true,
      antialias: true,
      stencil: true,
      preserveDrawingBuffer: true,
    };
    const gl =
      (canvas.getContext('webgl2', attrs) as WebGL2RenderingContext | null) ??
      (canvas.getContext('webgl', attrs) as WebGLRenderingContext | null);

    if (!gl) {
      this.lastError = 'WebGL is unavailable for Live2D Cubism rendering.';
      return;
    }

    const drawProg = compileGlProgram(gl, DRAW_VS, DRAW_FS);
    const maskProg = compileGlProgram(gl, DRAW_VS, MASK_FS);
    if (!drawProg || !maskProg) {
      this.lastError = 'Failed to compile Live2D Cubism WebGL shaders.';
      return;
    }

    this.gl = gl;
    this.drawProg = drawProg;
    this.maskProg = maskProg;
    this.posBuf = gl.createBuffer();
    this.uvBuf = gl.createBuffer();
    this.idxBuf = gl.createBuffer();

    this.drawLocs = {
      aPos: gl.getAttribLocation(drawProg, 'a_pos'),
      aUv: gl.getAttribLocation(drawProg, 'a_uv'),
      uScale: gl.getUniformLocation(drawProg, 'u_scale'),
      uTranslate: gl.getUniformLocation(drawProg, 'u_translate'),
      uTex: gl.getUniformLocation(drawProg, 'u_tex'),
      uOpacity: gl.getUniformLocation(drawProg, 'u_opacity'),
      uMultiply: gl.getUniformLocation(drawProg, 'u_multiplyColor'),
      uScreen: gl.getUniformLocation(drawProg, 'u_screenColor'),
    };

    this.maskLocs = {
      aPos: gl.getAttribLocation(maskProg, 'a_pos'),
      aUv: gl.getAttribLocation(maskProg, 'a_uv'),
      uScale: gl.getUniformLocation(maskProg, 'u_scale'),
      uTranslate: gl.getUniformLocation(maskProg, 'u_translate'),
      uTex: gl.getUniformLocation(maskProg, 'u_tex'),
    };
  }

  getCanvas(): HTMLCanvasElement {
    return this.canvas;
  }

  isReady(): boolean {
    return this.ready && !this.contextLost && this.model !== null;
  }

  isLoading(): boolean {
    return this.loading;
  }

  getLastError(): string | null {
    return this.lastError;
  }

  getLoadedKey(): string | null {
    return this.loadedKey;
  }

  getExpressions(): LoadedLive2DExpression[] {
    return this.expressions;
  }

  getActiveExpressionId(): string | null {
    return this.activeExpressionId;
  }

  getPhysicsRigCount(): number {
    return this.physics?.getSubRigCount() ?? 0;
  }

  setCameraConfig(cfg: StageCameraConfig): void {
    this.cameraConfig = { ...cfg };
  }

  setExpression(expressionId: string | null): void {
    if (!expressionId || expressionId === this.activeExpressionId) {
      this.activeExpressionId = null;
      this.targetExpression = null;
      return;
    }
    const found = this.expressions.find((e) => e.id === expressionId) ?? null;
    this.activeExpressionId = found ? found.id : null;
    this.targetExpression = found;
    this.activeExpressionWeight = 0;
  }

  unloadModel(): void {
    this.ready = false;
    this.loadedKey = null;
    this.physics = null;
    this.poseGroups = [];
    this.expressions = [];
    this.activeExpressionId = null;
    this.targetExpression = null;
    this.activeExpressionWeight = 0;
    this.paramIndexMap.clear();
    this.lipSyncIndices = [];
    this.eyeBlinkIndices = [];
    this.vtubeMappings = [];
    this.sortedDrawIndices = [];

    if (this.gl) {
      for (const tex of this.textures) {
        this.gl.deleteTexture(tex);
      }
    }
    this.textures = [];

    if (this.model) {
      try {
        this.model.release();
      } catch {
        // Ignore WASM teardown errors
      }
      this.model = null;
    }
    if (this.moc) {
      try {
        this.moc._release();
      } catch {
        // Ignore WASM teardown errors
      }
      this.moc = null;
    }
  }

  async loadBundle(bundle: LoadedLive2DBundle, modelKey?: string): Promise<boolean> {
    if (!this.gl) {
      this.lastError = 'WebGL context is unavailable for Live2D.';
      return false;
    }
    this.loading = true;
    this.lastError = null;
    try {
      const core = await ensureCubismCoreLoaded();

      const moc = core.Moc.fromArrayBuffer(bundle.mocBytes);
      if (!moc) {
        throw new Error('Live2DCubismCore failed to parse .moc3 binary');
      }
      const model = core.Model.fromMoc(moc);
      if (!model) {
        moc._release();
        throw new Error('Live2DCubismCore failed to instantiate Model from Moc');
      }

      this.unloadModel();
      this.core = core;
      this.moc = moc;
      this.model = model;
      this.loadedKey = modelKey ?? bundle.name;

      // Upload premultiplied-alpha mipmapped WebGL textures sequentially with automatic
      // 8K / multi-atlas VRAM clamping so 8192px and 17-atlas VTube Studio packs never OOM.
      const gl = this.gl;
      const glMaxTex = (gl.getParameter(gl.MAX_TEXTURE_SIZE) as number) || 4096;
      const maxAtlasDim = computeSafeAtlasMaxDim(bundle.textureBlobs.length, glMaxTex);
      for (const blob of bundle.textureBlobs) {
        const img = await loadImageFromBlob(blob);
        const { source, width, height, tempCanvas } = resizeAtlasIfNeeded(img, maxAtlasDim);
        const tex = gl.createTexture();
        if (!tex) {
          if (tempCanvas) {
            tempCanvas.width = 0;
            tempCanvas.height = 0;
          }
          throw new Error('Failed to allocate WebGL texture for Live2D atlas');
        }
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, 1);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
        if (tempCanvas) {
          tempCanvas.width = 0;
          tempCanvas.height = 0;
        }
        const isPot = (width & (width - 1)) === 0 && (height & (height - 1)) === 0;
        if (gl instanceof WebGL2RenderingContext || isPot) {
          gl.generateMipmap(gl.TEXTURE_2D);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        } else {
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        }
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        this.textures.push(tex);
      }
      gl.bindTexture(gl.TEXTURE_2D, null);

      // Build case-exact + case-insensitive parameter lookup map
      model.parameters.ids.forEach((id, idx) => {
        this.paramIndexMap.set(id, idx);
        const lower = id.toLowerCase();
        if (!this.paramIndexMap.has(lower)) {
          this.paramIndexMap.set(lower, idx);
        }
      });

      this.lipSyncIndices = bundle.lipSyncParamIds
        .map((id) => this.findParamIndex(id))
        .filter((i): i is number => i !== null);
      this.eyeBlinkIndices = bundle.eyeBlinkParamIds
        .map((id) => this.findParamIndex(id))
        .filter((i): i is number => i !== null);

      if (bundle.vtubeConfig) {
        this.vtubeMappings = bundle.vtubeConfig.parameterMappings
          .map((m) => {
            const outIdx = this.findParamIndex(m.outputLive2D);
            return outIdx !== null ? { ...m, outIdx } : null;
          })
          .filter((x): x is VTubeParameterMapping & { outIdx: number } => x !== null);
      }

      // Compile `.pose3.json` mutually exclusive part groups
      this.poseGroups = [];
      if (bundle.poseJson?.Groups) {
        const partMap = new Map<string, number>();
        model.parts.ids.forEach((id, idx) => partMap.set(id, idx));
        for (const grp of bundle.poseJson.Groups) {
          const indices = grp
            .map((entry) => partMap.get(entry.Id) ?? -1)
            .filter((idx) => idx >= 0);
          if (indices.length > 1) {
            this.poseGroups.push(indices);
            indices.forEach((pIdx, k) => {
              model.parts.opacities[pIdx] = k === 0 ? 1 : 0;
            });
          }
        }
      }

      if (bundle.physicsJson) {
        this.physics = new CubismPhysicsEngine(
          bundle.physicsJson,
          model.parameters.ids,
          model.parameters.defaultValues,
        );
      }

      this.expressions = bundle.expressions;
      this.sortedDrawIndices = Array.from({ length: model.drawables.count }, (_, i) => i);

      // Compute initial rest geometry & smart bust framing around eyes/mouth + crown
      model.update();
      this.computeAutoBustFraming(model, core);

      this.ready = true;
      return true;
    } catch (err) {
      this.lastError = err instanceof Error ? err.message : String(err);
      console.warn('Live2D Cubism load failed:', err);
      return false;
    } finally {
      this.loading = false;
    }
  }

  private findParamIndex(...candidates: string[]): number | null {
    for (const c of candidates) {
      const exact = this.paramIndexMap.get(c);
      if (exact !== undefined) return exact;
      const lower = this.paramIndexMap.get(c.toLowerCase());
      if (lower !== undefined) return lower;
    }
    return null;
  }

  private setParam(val: number, ...names: string[]): void {
    if (!this.model) return;
    const idx = this.findParamIndex(...names);
    if (idx === null) return;
    const p = this.model.parameters;
    p.values[idx] = clamp(val, p.minimumValues[idx]!, p.maximumValues[idx]!);
  }

  private computeAutoBustFraming(model: CubismCoreModel, core: CubismCoreNamespace): void {
    const d = model.drawables;
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    let faceSumX = 0;
    let faceSumY = 0;
    let faceMinX = Infinity;
    let faceMaxX = -Infinity;
    let faceMinY = Infinity;
    let faceMaxY = -Infinity;
    let faceCount = 0;

    for (let i = 0; i < d.count; i++) {
      if (!core.Utils.hasIsVisibleBit(d.dynamicFlags[i]!) || d.opacities[i]! <= 0.01) continue;
      const vp = d.vertexPositions[i]!;
      const id = (d.ids[i] ?? '').toLowerCase();
      const isFaceFeature =
        d.maskCounts[i]! > 0 || id.includes('eye') || id.includes('iris') || id.includes('mouth');
      // Exclude detached floating props/FX/backgrounds from skewing bust bounds
      const isEffectMesh =
        id.includes('effect') ||
        id.includes('magic') ||
        id.includes('aura') ||
        id.includes('sparkle') ||
        id.includes('bg_') ||
        id.includes('background') ||
        id.includes('shadow_floor');

      for (let j = 0; j < vp.length; j += 2) {
        const vx = vp[j]!;
        const vy = vp[j + 1]!;
        if (!isEffectMesh) {
          if (vx < minX) minX = vx;
          if (vx > maxX) maxX = vx;
          if (vy < minY) minY = vy;
          if (vy > maxY) maxY = vy;
        }
        if (isFaceFeature) {
          faceSumX += vx;
          faceSumY += vy;
          if (vx < faceMinX) faceMinX = vx;
          if (vx > faceMaxX) faceMaxX = vx;
          if (vy < faceMinY) faceMinY = vy;
          if (vy > faceMaxY) faceMaxY = vy;
          faceCount += 1;
        }
      }
    }

    if (!Number.isFinite(minY) || !Number.isFinite(maxY) || maxY - minY < 1e-4) {
      this.baseScale = 1.6;
      this.baseCenterX = 0;
      this.baseCenterY = 0;
      return;
    }

    const totalH = maxY - minY;
    const totalW = Math.max(0.1, maxX - minX);
    const faceX = faceCount > 0 ? faceSumX / faceCount : (minX + maxX) * 0.5;
    const faceY = faceCount > 0 ? faceSumY / faceCount : minY + totalH * 0.78;
    const faceSpan =
      faceCount > 0 && Number.isFinite(faceMaxY - faceMinY)
        ? Math.max(faceMaxY - faceMinY, (faceMaxX - faceMinX) * 0.65)
        : 0;

    // Clamp crown span relative to face size so tall hats/floating props never shrink the character
    const rawCrown = Math.max(maxY - faceY, totalH * 0.18);
    const crownSpan = faceSpan > 0.04 ? Math.min(rawCrown, faceSpan * 2.1) : rawCrown;
    const framedTopY = Math.min(maxY, faceY + crownSpan * 1.08);
    const bustBottomY = Math.max(minY, faceY - crownSpan * 1.48);
    const visibleH = Math.max(0.25, framedTopY - bustBottomY);
    const visibleW = Math.min(totalW, visibleH * 1.12);

    this.baseScale = Math.min(1.86 / visibleH, 1.88 / Math.max(0.2, visibleW));
    this.baseCenterX = faceX;
    this.baseCenterY = (framedTopY + bustBottomY) * 0.5;
  }

  private applyExpressionOverlay(exp: CubismExp3Json, weight: number): void {
    if (!this.model || weight <= 0.001 || !exp.Parameters) return;
    const p = this.model.parameters;
    for (const item of exp.Parameters) {
      const idx = this.findParamIndex(item.Id);
      if (idx === null) continue;
      const cur = p.values[idx]!;
      let next: number;
      if (item.Blend === 'Multiply') {
        next = lerp(cur, cur * item.Value, weight);
      } else if (item.Blend === 'Overwrite') {
        next = lerp(cur, item.Value, weight);
      } else {
        next = cur + item.Value * weight;
      }
      p.values[idx] = clamp(next, p.minimumValues[idx]!, p.maximumValues[idx]!);
    }
  }

  render(
    landmarks: Landmark[] | null,
    expression: ExpressionState | undefined,
    tuning: TrackingTuning,
    audioMouth: number,
    standbyPose?: PoseData,
    physicsFrame?: VtuberPhysicsFrame,
    bodyFrame?: BodyTrackingFrame | null,
  ): boolean {
    if (!this.isReady() || !this.gl || !this.model || !this.core || !this.drawProg || !this.maskProg) {
      return false;
    }

    const nowMs = typeof performance !== 'undefined' ? performance.now() : this.lastRenderMs + 16.67;
    const dt = clamp((nowMs - this.lastRenderMs) / 1000, 1 / 240, 0.1);
    this.lastRenderMs = nowMs;

    const model = this.model;
    const params = model.parameters;

    // 1. Reset parameters to rest defaults each frame so animations never drift
    params.values.set(params.defaultValues);

    // 2. Extract target pose from either MediaPipe Webcam or interactive Standby/Cursor rig
    const sens = clamp(tuning.headSensitivity, 0.25, 2.5);
    const smooth = clamp(tuning.smoothing, 0, 0.92);
    const alpha = clamp(1 - smooth * 0.82, 0.1, 1);

    let targetAngleX = 0;
    let targetAngleY = 0;
    let targetAngleZ = 0;
    let targetEyeL = 1;
    let targetEyeR = 1;
    let targetBallX = 0;
    let targetBallY = 0;
    let targetBrowY = 0;
    let targetMouthOpen = audioMouth;
    let targetMouthForm = 0.18;

    let solvedWebcam = false;
    if (landmarks && landmarks.length >= 468) {
      const cloned = landmarks.map((lm) => ({ x: lm.x, y: lm.y, z: lm.z }));
      const rigged = Face.solve(cloned, {
        runtime: 'mediapipe',
        imageSize: { width: 640, height: 480 },
        smoothBlink: false,
      });
      if (rigged) {
        solvedWebcam = true;
        targetAngleX = clamp((-rigged.head.degrees.y || 0) * sens, -30, 30);
        targetAngleY = clamp((rigged.head.degrees.x || 0) * sens, -30, 30);
        targetAngleZ = clamp((-rigged.head.degrees.z || 0) * sens, -30, 30);
        targetEyeL = clamp(rigged.eye.l, 0, 1);
        targetEyeR = clamp(rigged.eye.r, 0, 1);
        targetBallX = clamp(rigged.pupil.x, -1, 1);
        targetBallY = clamp(rigged.pupil.y, -1, 1);
        targetBrowY = clamp(rigged.brow, -1, 1);
        targetMouthOpen = Math.max(audioMouth, rigged.mouth.shape.A);
        targetMouthForm = clamp((rigged.mouth.shape.I - rigged.mouth.shape.U) * 0.7 + 0.15, -1, 1);
      }
    }

    if (!solvedWebcam && standbyPose) {
      targetAngleX = clamp((standbyPose.yAngle * 180) / Math.PI, -30, 30);
      targetAngleY = clamp((-standbyPose.xAngle * 180) / Math.PI, -30, 30);
      targetAngleZ = clamp((standbyPose.zAngle * 180) / Math.PI, -30, 30);
      targetEyeL = clamp(1 - standbyPose.eyeLHTemp, 0, 1);
      targetEyeR = clamp(1 - standbyPose.eyeRHTemp, 0, 1);
      targetBallX = clamp(standbyPose.eyeXRatio, -1, 1);
      targetBallY = clamp(-standbyPose.eyeYRatio, -1, 1);
      targetMouthOpen = Math.max(audioMouth, standbyPose.mouthRatio);
      targetMouthForm = 0.2;
    }

    // Layer motion presets (Wave, Nod, Bounce, Tilt) & expression overrides
    if (physicsFrame) {
      targetAngleX = clamp(targetAngleX + (physicsFrame.motion.headYaw * 180) / Math.PI, -30, 30);
      targetAngleY = clamp(targetAngleY - (physicsFrame.motion.headPitch * 180) / Math.PI, -30, 30);
      targetAngleZ = clamp(targetAngleZ + (physicsFrame.motion.headRoll * 180) / Math.PI, -30, 30);
      targetBrowY = clamp(targetBrowY + physicsFrame.motion.browBoost, -1, 1);
    }

    const smileInput = Math.max(
      expression?.eyeSmile ?? 0,
      (physicsFrame?.motion.smileBoost ?? 0) * 0.8,
    );
    const angryInput = expression?.angry ?? 0;
    const sadInput = expression?.sad ?? 0;
    const browRaiseInput = expression?.eyebrowRaise ?? 0;
    const blushInput = Math.max(expression?.cheekPuff ?? 0, smileInput * 0.65);

    targetMouthOpen = clamp(Math.max(targetMouthOpen, expression?.mouthOpen ?? 0), 0, 1);
    targetMouthForm = clamp(
      targetMouthForm + smileInput * 0.75 - angryInput * 0.8 - sadInput * 0.7,
      -1,
      1,
    );
    targetBrowY = clamp(targetBrowY + browRaiseInput * 0.9 - angryInput * 0.5, -1, 1);

    const s = this.smoothed;
    s.angleX = lerp(s.angleX, targetAngleX, alpha);
    s.angleY = lerp(s.angleY, targetAngleY, alpha);
    s.angleZ = lerp(s.angleZ, targetAngleZ, alpha);
    s.bodyX = lerp(
      s.bodyX,
      s.angleX * 0.34 + (physicsFrame?.bodySwayX ?? 0) * 10,
      alpha * 0.75,
    );
    s.bodyY = lerp(
      s.bodyY,
      s.angleY * 0.22 + (physicsFrame?.verticalBounce ?? 0) * 8,
      alpha * 0.75,
    );
    s.bodyZ = lerp(
      s.bodyZ,
      s.angleZ * 0.28 + (physicsFrame?.bodyRoll ?? 0) * 12,
      alpha * 0.75,
    );
    s.eyeL = lerp(s.eyeL, targetEyeL, clamp(alpha * 1.4, 0.25, 1));
    s.eyeR = lerp(s.eyeR, targetEyeR, clamp(alpha * 1.4, 0.25, 1));
    s.eyeSmile = lerp(s.eyeSmile, smileInput, 0.22);
    s.ballX = lerp(s.ballX, targetBallX, 0.35);
    s.ballY = lerp(s.ballY, targetBallY, 0.35);
    s.browY = lerp(s.browY, targetBrowY, 0.25);
    s.mouthOpen = lerp(s.mouthOpen, targetMouthOpen, clamp(alpha * 1.5, 0.32, 1));
    s.mouthForm = lerp(s.mouthForm, targetMouthForm, 0.25);
    s.cheek = lerp(s.cheek, blushInput, 0.18);

    const breath01 = physicsFrame ? clamp((physicsFrame.chestBreath + 1) * 0.5, 0, 1) : 0.5;

    // 3. Write standard Live2D Cubism 3/4/5 + legacy Cubism 2 uppercase parameter IDs
    this.setParam(s.angleX, 'ParamAngleX', 'PARAM_ANGLE_X');
    this.setParam(s.angleY, 'ParamAngleY', 'PARAM_ANGLE_Y');
    this.setParam(s.angleZ, 'ParamAngleZ', 'PARAM_ANGLE_Z');
    this.setParam(s.bodyX, 'ParamBodyAngleX', 'PARAM_BODY_ANGLE_X');
    this.setParam(s.bodyY, 'ParamBodyAngleY', 'PARAM_BODY_ANGLE_Y');
    this.setParam(s.bodyZ, 'ParamBodyAngleZ', 'PARAM_BODY_ANGLE_Z');
    this.setParam(s.eyeL, 'ParamEyeLOpen', 'PARAM_EYE_L_OPEN');
    this.setParam(s.eyeR, 'ParamEyeROpen', 'PARAM_EYE_R_OPEN');
    this.setParam(s.eyeSmile, 'ParamEyeLSmile', 'PARAM_EYE_L_SMILE');
    this.setParam(s.eyeSmile, 'ParamEyeRSmile', 'PARAM_EYE_R_SMILE');
    this.setParam(s.ballX, 'ParamEyeBallX', 'PARAM_EYE_BALL_X');
    this.setParam(s.ballY, 'ParamEyeBallY', 'PARAM_EYE_BALL_Y');
    this.setParam(s.browY, 'ParamBrowLY', 'PARAM_BROW_L_Y');
    this.setParam(s.browY, 'ParamBrowRY', 'PARAM_BROW_R_Y');
    this.setParam(-angryInput * 0.8 + sadInput * 0.6, 'ParamBrowLAngle', 'PARAM_BROW_L_ANGLE');
    this.setParam(-angryInput * 0.8 + sadInput * 0.6, 'ParamBrowRAngle', 'PARAM_BROW_R_ANGLE');
    this.setParam(s.mouthOpen, 'ParamMouthOpenY', 'PARAM_MOUTH_OPEN_Y', 'ParamA');
    this.setParam(s.mouthForm, 'ParamMouthForm', 'PARAM_MOUTH_FORM');
    this.setParam(s.cheek, 'ParamCheek', 'PARAM_CHEEK');
    this.setParam(breath01, 'ParamBreath', 'PARAM_BREATH');

    // Wave arm & live MediaPipe Pose/Hand arm raise support on Live2D rigs
    const solvedBody =
      tuning.bodyTracking !== false && bodyFrame && nowMs - bodyFrame.timestampMs < 650
        ? solveUpperBody(bodyFrame)
        : null;
    if (solvedBody) {
      if (solvedBody.leftArmRaise01 > 0.08) {
        this.setParam(solvedBody.leftArmRaise01 * 10, 'ParamArmLA', 'ParamArmL', 'PARAM_ARM_L');
      }
      if (solvedBody.rightArmRaise01 > 0.08) {
        this.setParam(solvedBody.rightArmRaise01 * 10, 'ParamArmRA', 'ParamArmR', 'PARAM_ARM_R');
      }
    }
    if (physicsFrame && physicsFrame.motion.waveAmount > 0.02) {
      const waveVal = physicsFrame.motion.waveAmount * 6 + physicsFrame.motion.waveSwing * 3;
      this.setParam(waveVal, 'ParamArmRA', 'ParamArmR', 'PARAM_ARM_R');
    }

    for (const idx of this.lipSyncIndices) {
      params.values[idx] = clamp(
        Math.max(params.values[idx]!, s.mouthOpen),
        params.minimumValues[idx]!,
        params.maximumValues[idx]!,
      );
    }
    for (const idx of this.eyeBlinkIndices) {
      const id = (params.ids[idx] ?? '').toLowerCase();
      const v = id.includes('r') && !id.includes('l') ? s.eyeR : s.eyeL;
      params.values[idx] = clamp(v, params.minimumValues[idx]!, params.maximumValues[idx]!);
    }

    // 4. Apply VTube Studio `.vtube.json` custom ParameterSettings mappings
    if (this.vtubeMappings.length > 0) {
      const vtsInputs: Record<string, number> = {
        FaceAngleX: s.angleX,
        FaceAngleY: s.angleY,
        FaceAngleZ: s.angleZ,
        FacePositionX: (physicsFrame?.bodySwayX ?? 0) * 5,
        FacePositionY: (physicsFrame?.verticalBounce ?? 0) * 5,
        EyeOpenLeft: s.eyeL,
        EyeOpenRight: s.eyeR,
        EyeRightX: s.ballX,
        EyeRightY: s.ballY,
        EyeLeftX: s.ballX,
        EyeLeftY: s.ballY,
        MouthOpen: s.mouthOpen,
        VoiceVolume: audioMouth,
        VoiceVolumePlusMouthOpen: s.mouthOpen,
        MouthSmile: (s.mouthForm + 1) * 0.5,
        FaceSmile: s.eyeSmile,
        Brows: (s.browY + 1) * 0.5,
        BrowLeftY: (s.browY + 1) * 0.5,
        BrowRightY: (s.browY + 1) * 0.5,
        CheekPuff: s.cheek,
        HandLeftFound: solvedBody && solvedBody.leftArm.confidence > 0.3 ? 1 : 0,
        HandRightFound: solvedBody && solvedBody.rightArm.confidence > 0.3 ? 1 : 0,
        HandLeftPositionY: solvedBody ? solvedBody.leftArmRaise01 * 10 - 5 : -5,
        HandRightPositionY: solvedBody ? solvedBody.rightArmRaise01 * 10 - 5 : -5,
        HandLeftOpen: solvedBody ? solvedBody.leftHandOpen01 : 0,
        HandRightOpen: solvedBody ? solvedBody.rightHandOpen01 : 0,
      };

      for (const m of this.vtubeMappings) {
        const rawIn = vtsInputs[m.input];
        if (rawIn === undefined) continue;
        const span = m.inMax - m.inMin;
        const t = Math.abs(span) > 1e-6 ? clamp((rawIn - m.inMin) / span, 0, 1) : 0.5;
        const mapped = lerp(m.outMin, m.outMax, t);
        params.values[m.outIdx] = clamp(
          mapped,
          params.minimumValues[m.outIdx]!,
          params.maximumValues[m.outIdx]!,
        );
      }
    }

    // 5. Apply active `.exp3.json` expression crossfade
    if (this.targetExpression) {
      const fadeIn = Math.max(0.08, this.targetExpression.data.FadeInTime ?? 0.35);
      this.activeExpressionWeight = clamp(this.activeExpressionWeight + dt / fadeIn, 0, 1);
      this.applyExpressionOverlay(this.targetExpression.data, this.activeExpressionWeight);
    }

    // 6. Step Cubism 5 `.physics3.json` multi-pendulum chains + ambient wind!
    const physMult = clamp(tuning.physicsStrength ?? 1.25, 0, 2);
    if (this.physics && physMult > 0.01) {
      const windX = (physicsFrame?.wind.x ?? 0) * 0.55 * physMult;
      const windY = (physicsFrame?.wind.z ?? 0) * 0.14 * physMult;
      this.physics.evaluate(params, dt, windX, windY);
    }

    // 7. Re-assert `.pose3.json` active arm/part visibility & run WASM deformer update
    for (const grp of this.poseGroups) {
      grp.forEach((pIdx, k) => {
        model.parts.opacities[pIdx] = k === 0 ? 1 : 0;
      });
    }
    model.update();

    // 8. Draw all sorted ArtMeshes with hardware stencil clipping
    this.drawFrame();
    model.drawables.resetDynamicFlags();
    return true;
  }

  private drawFrame(): void {
    const gl = this.gl!;
    const model = this.model!;
    const core = this.core!;
    const d = model.drawables;
    const drawLocs = this.drawLocs!;
    const maskLocs = this.maskLocs!;

    const cam = this.cameraConfig;
    const scale = this.baseScale * cam.zoom;
    const tx = -this.baseCenterX * scale + cam.offsetX * 2.0;
    const ty = -this.baseCenterY * scale - cam.offsetY * 2.0;

    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clearStencil(0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);

    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);

    // Sort drawables ascending by dynamic renderOrders
    const renderOrders = d.renderOrders;
    this.sortedDrawIndices.sort((a, b) => renderOrders[a]! - renderOrders[b]!);

    const drawGeometry = (
      drawableIdx: number,
      posAttr: number,
      uvAttr: number,
      texUniform: WebGLUniformLocation | null,
    ): boolean => {
      const idxCount = d.indexCounts[drawableIdx]!;
      const vCount = d.vertexCounts[drawableIdx]!;
      const texIdx = d.textureIndices[drawableIdx]!;
      const tex = this.textures[texIdx];
      if (idxCount <= 0 || vCount <= 0 || !tex) return false;

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.uniform1i(texUniform, 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf);
      gl.bufferData(gl.ARRAY_BUFFER, d.vertexPositions[drawableIdx]!, gl.DYNAMIC_DRAW);
      if (posAttr >= 0) {
        gl.enableVertexAttribArray(posAttr);
        gl.vertexAttribPointer(posAttr, 2, gl.FLOAT, false, 0, 0);
      }

      gl.bindBuffer(gl.ARRAY_BUFFER, this.uvBuf);
      gl.bufferData(gl.ARRAY_BUFFER, d.vertexUvs[drawableIdx]!, gl.DYNAMIC_DRAW);
      if (uvAttr >= 0) {
        gl.enableVertexAttribArray(uvAttr);
        gl.vertexAttribPointer(uvAttr, 2, gl.FLOAT, false, 0, 0);
      }

      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.idxBuf);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, d.indices[drawableIdx]!, gl.DYNAMIC_DRAW);
      gl.drawElements(gl.TRIANGLES, idxCount, gl.UNSIGNED_SHORT, 0);
      return true;
    };

    for (const i of this.sortedDrawIndices) {
      const dynFlags = d.dynamicFlags[i]!;
      const opacity = d.opacities[i]!;
      if (!core.Utils.hasIsVisibleBit(dynFlags) || opacity <= 0.001) continue;
      if (d.indexCounts[i]! <= 0) continue;

      const constFlags = d.constantFlags[i]!;
      const maskCount = d.maskCounts[i]!;

      // Live2D Cubism 2D ArtMeshes frequently contain mixed CCW/CW triangle winding
      // (and Cubism SDK defaults to FRONT culling when enabled, never BACK). Disabling
      // face culling guarantees single-sided parts never vanish on custom VTube Studio rigs.
      gl.disable(gl.CULL_FACE);

      // Stencil mask pass when this drawable is clipped to one or more ArtMeshes (irises, mouth inside)
      if (maskCount > 0) {
        gl.enable(gl.STENCIL_TEST);
        gl.clearStencil(0);
        gl.clear(gl.STENCIL_BUFFER_BIT);
        gl.colorMask(false, false, false, false);
        gl.stencilFunc(gl.ALWAYS, 1, 0xff);
        gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);

        gl.useProgram(this.maskProg);
        gl.uniform2f(maskLocs.uScale, scale, scale);
        gl.uniform2f(maskLocs.uTranslate, tx, ty);

        const maskList = d.masks[i]!;
        for (let m = 0; m < maskCount; m++) {
          const maskIdx = maskList[m]!;
          if (maskIdx >= 0 && maskIdx < d.count) {
            drawGeometry(maskIdx, maskLocs.aPos, maskLocs.aUv, maskLocs.uTex);
          }
        }

        gl.colorMask(true, true, true, true);
        const inverted = core.Utils.hasIsInvertedMaskBit(constFlags);
        gl.stencilFunc(inverted ? gl.NOTEQUAL : gl.EQUAL, 1, 0xff);
        gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
      } else {
        gl.disable(gl.STENCIL_TEST);
      }

      // Color pass with Cubism 5 Premultiplied Alpha Blend Modes + Multiply/Screen Colors
      gl.useProgram(this.drawProg);
      gl.uniform2f(drawLocs.uScale, scale, scale);
      gl.uniform2f(drawLocs.uTranslate, tx, ty);
      gl.uniform1f(drawLocs.uOpacity, opacity);

      const mcBase = i * 4;
      const mulR = d.multiplyColors ? (d.multiplyColors[mcBase] ?? 1) : 1;
      const mulG = d.multiplyColors ? (d.multiplyColors[mcBase + 1] ?? 1) : 1;
      const mulB = d.multiplyColors ? (d.multiplyColors[mcBase + 2] ?? 1) : 1;
      const scrR = d.screenColors ? (d.screenColors[mcBase] ?? 0) : 0;
      const scrG = d.screenColors ? (d.screenColors[mcBase + 1] ?? 0) : 0;
      const scrB = d.screenColors ? (d.screenColors[mcBase + 2] ?? 0) : 0;

      gl.uniform3f(drawLocs.uMultiply, mulR, mulG, mulB);
      gl.uniform3f(drawLocs.uScreen, scrR, scrG, scrB);

      if (core.Utils.hasBlendAdditiveBit(constFlags)) {
        gl.blendFuncSeparate(gl.ONE, gl.ONE, gl.ZERO, gl.ONE);
      } else if (core.Utils.hasBlendMultiplicativeBit(constFlags)) {
        gl.blendFuncSeparate(gl.DST_COLOR, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE);
      } else {
        gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      }

      drawGeometry(i, drawLocs.aPos, drawLocs.aUv, drawLocs.uTex);
    }

    gl.disable(gl.STENCIL_TEST);
    gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }

  setRenderResolution(sizePx: number): void {
    const clamped = Math.max(256, Math.min(2048, Math.round(sizePx)));
    if (this.canvas.width === clamped && this.canvas.height === clamped) return;
    this.canvas.width = clamped;
    this.canvas.height = clamped;
  }

  destroy(): void {
    this.unloadModel();
    if (this.gl) {
      if (this.posBuf) this.gl.deleteBuffer(this.posBuf);
      if (this.uvBuf) this.gl.deleteBuffer(this.uvBuf);
      if (this.idxBuf) this.gl.deleteBuffer(this.idxBuf);
      if (this.drawProg) this.gl.deleteProgram(this.drawProg);
      if (this.maskProg) this.gl.deleteProgram(this.maskProg);
    }
    this.gl = null;
  }
}
