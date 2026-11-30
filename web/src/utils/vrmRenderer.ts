// Real 3D character rendering via a VRM (rigged anime avatar) model, driven by
// Kalidokit's face solver + natural neck/spine/arm posture, 3-point studio lighting,
// interactive stage camera controls, eye gaze lookAt, microphone lip-sync,
// auto-blink, idle breathing, full VRM emotion expressions, and real-time
// luminance-preserving anime character hair/eye/outfit styling + 3D accessories.

import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MToonMaterial, VRM, VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';
import { Face } from 'kalidokit';
import type {
  ExpressionState,
  StageCameraConfig,
  StageLightingConfig,
  TrackingTuning,
} from '../types';
import type { Landmark } from './poseExtractor';
import { DEFAULT_TRACKING_TUNING, sampleAutoBlink, type AutoBlinkState } from './trackingFilters';

const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const clamp01 = (v: number) => clamp(v, 0, 1);

export type VrmAccessoryKind = 'none' | 'fox-ears' | 'horns' | 'glasses';

export interface VrmCharacterStyle {
  hairColor: string;
  hairShade: string;
  eyeColor: string;
  outfitColor?: string;
  rimColor?: string;
  accessory?: VrmAccessoryKind;
}

interface MaterialSnapshot {
  material: THREE.Material;
  role: 'hair' | 'eye' | 'cloth' | 'other';
  origMap: THREE.Texture | null;
  origShadeMap: THREE.Texture | null;
  origColor: THREE.Color | null;
  origShadeColor: THREE.Color | null;
  origRimColor: THREE.Color | null;
}

interface SmoothedFace {
  blinkL: number;
  blinkR: number;
  aa: number;
  ih: number;
  ou: number;
  ee: number;
  oh: number;
  headX: number;
  headY: number;
  headZ: number;
  pupilX: number;
  pupilY: number;
}

interface VrmHeadCalibration {
  x: number;
  y: number;
  z: number;
}

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '').trim();
  const full =
    clean.length === 3
      ? clean
          .split('')
          .map((c) => c + c)
          .join('')
      : clean.padEnd(6, '0').slice(0, 6);
  const n = parseInt(full, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function classifyMaterial(name: string): 'hair' | 'eye' | 'cloth' | 'other' {
  const lower = name.toLowerCase();
  if (lower.includes('hair')) return 'hair';
  if (
    (lower.includes('eyeiris') || lower === 'eye') &&
    !lower.includes('white') &&
    !lower.includes('highlight') &&
    !lower.includes('line') &&
    !lower.includes('lash') &&
    !lower.includes('extra')
  ) {
    return 'eye';
  }
  if (
    (lower.includes('tops') || lower.includes('coat') || lower.includes('jacket') || lower.includes('huku')) &&
    !lower.includes('skin') &&
    !lower.includes('body') &&
    !lower.includes('face')
  ) {
    return 'cloth';
  }
  return 'other';
}

function getTextureDrawable(
  tex: THREE.Texture | null,
): (CanvasImageSource & { width?: number; height?: number; naturalWidth?: number; naturalHeight?: number }) | null {
  if (!tex || !tex.image) return null;
  const img = tex.image as {
    width?: number;
    height?: number;
    naturalWidth?: number;
    naturalHeight?: number;
  };
  const w = img.naturalWidth ?? img.width ?? 0;
  const h = img.naturalHeight ?? img.height ?? 0;
  if (w <= 0 || h <= 0) return null;
  return img as CanvasImageSource & {
    width?: number;
    height?: number;
    naturalWidth?: number;
    naturalHeight?: number;
  };
}

/**
 * Recolor a VRoid hair/eye/outfit texture onto an offscreen canvas using percentile-normalized
 * luminance so dark hair can smoothly become pastel pink or snow-white while keeping every
 * anime hair strand shadow and specular highlight intact.
 */
function buildRecoloredTexture(
  origTex: THREE.Texture,
  primaryHex: string,
  shadeHex: string,
  role: 'hair' | 'eye' | 'cloth',
): THREE.CanvasTexture | null {
  if (typeof document === 'undefined') return null;
  const img = getTextureDrawable(origTex);
  if (!img) return null;

  const srcW = img.naturalWidth ?? img.width ?? 512;
  const srcH = img.naturalHeight ?? img.height ?? 512;
  const maxDim = 512;
  const scale = Math.min(1, maxDim / Math.max(srcW, srcH));
  const w = Math.max(16, Math.round(srcW * scale));
  const h = Math.max(16, Math.round(srcH * scale));

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;

  ctx.drawImage(img, 0, 0, w, h);
  let imageData: ImageData;
  try {
    imageData = ctx.getImageData(0, 0, w, h);
  } catch {
    return null;
  }

  const data = imageData.data;
  const [pr, pg, pb] = hexToRgb(primaryHex);
  const [sr, sg, sb] = hexToRgb(shadeHex);

  // Measure luminance histogram of opaque pixels so dark & light base VRMs normalize cleanly
  const hist = new Uint32Array(256);
  let opaqueCount = 0;
  for (let i = 0; i < data.length; i += 4) {
    if ((data[i + 3] ?? 0) < 20) continue;
    const lum = Math.round(
      0.299 * (data[i] ?? 0) + 0.587 * (data[i + 1] ?? 0) + 0.114 * (data[i + 2] ?? 0),
    );
    const bin = clamp(lum, 0, 255);
    hist[bin] = (hist[bin] ?? 0) + 1;
    opaqueCount += 1;
  }
  if (opaqueCount === 0) return null;

  let p10 = 15;
  let p92 = 230;
  let acc = 0;
  const t10 = opaqueCount * 0.08;
  const t92 = opaqueCount * 0.94;
  for (let b = 0; b < 256; b++) {
    acc += hist[b] ?? 0;
    if (acc >= t10 && p10 === 15) p10 = b;
    if (acc >= t92) {
      p92 = b;
      break;
    }
  }
  const span = Math.max(28, p92 - p10);

  for (let i = 0; i < data.length; i += 4) {
    const a = data[i + 3] ?? 0;
    if (a < 10) continue;
    const r = data[i] ?? 0;
    const g = data[i + 1] ?? 0;
    const b = data[i + 2] ?? 0;
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    const t = clamp01((lum - p10) / span);

    if (role === 'hair') {
      let nr: number;
      let ng: number;
      let nb: number;
      if (t < 0.68) {
        const k = t / 0.68;
        nr = lerp(sr, pr, k);
        ng = lerp(sg, pg, k);
        nb = lerp(sb, pb, k);
      } else {
        const k = (t - 0.68) / 0.32;
        nr = lerp(pr, Math.min(255, pr * 0.55 + 255 * 0.45), k);
        ng = lerp(pg, Math.min(255, pg * 0.55 + 255 * 0.45), k);
        nb = lerp(pb, Math.min(255, pb * 0.55 + 255 * 0.45), k);
      }
      data[i] = clamp(Math.round(nr), 0, 255);
      data[i + 1] = clamp(Math.round(ng), 0, 255);
      data[i + 2] = clamp(Math.round(nb), 0, 255);
    } else if (role === 'eye') {
      // Preserve dark pupil and crisp white catchlights while vividly tinting iris rings
      if (lum > 228) continue;
      if (lum < 34) {
        data[i] = clamp(Math.round(sr * 0.28), 0, 255);
        data[i + 1] = clamp(Math.round(sg * 0.28), 0, 255);
        data[i + 2] = clamp(Math.round(sb * 0.28), 0, 255);
      } else {
        const k = clamp01((lum - 34) / 185);
        const nr = k < 0.72 ? lerp(sr * 0.6, pr, k / 0.72) : lerp(pr, 255, ((k - 0.72) / 0.28) * 0.65);
        const ng = k < 0.72 ? lerp(sg * 0.6, pg, k / 0.72) : lerp(pg, 255, ((k - 0.72) / 0.28) * 0.65);
        const nb = k < 0.72 ? lerp(sb * 0.6, pb, k / 0.72) : lerp(pb, 255, ((k - 0.72) / 0.28) * 0.65);
        data[i] = clamp(Math.round(nr), 0, 255);
        data[i + 1] = clamp(Math.round(ng), 0, 255);
        data[i + 2] = clamp(Math.round(nb), 0, 255);
      }
    } else if (role === 'cloth') {
      // Keep crisp white shirt collars/accents clean while dyeing fabric regions smoothly
      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const sat = maxC > 0 ? (maxC - minC) / maxC : 0;
      if (lum > 224 && sat < 0.14) continue;
      const tone = 0.22 + t * 0.78;
      data[i] = clamp(Math.round(lerp(r, pr * tone, 0.82)), 0, 255);
      data[i + 1] = clamp(Math.round(lerp(g, pg * tone, 0.82)), 0, 255);
      data[i + 2] = clamp(Math.round(lerp(b, pb * tone, 0.82)), 0, 255);
    }
  }

  ctx.putImageData(imageData, 0, 0);
  const nextTex = new THREE.CanvasTexture(canvas);
  nextTex.flipY = origTex.flipY;
  nextTex.wrapS = origTex.wrapS;
  nextTex.wrapT = origTex.wrapT;
  nextTex.repeat.copy(origTex.repeat);
  nextTex.offset.copy(origTex.offset);
  nextTex.colorSpace = THREE.SRGBColorSpace;
  nextTex.needsUpdate = true;
  return nextTex;
}

function buildAccessoryGroup(
  kind: VrmAccessoryKind,
  style: VrmCharacterStyle,
  forwardSign: 1 | -1,
): THREE.Group | null {
  if (kind === 'none') return null;
  const group = new THREE.Group();
  group.name = `kagevox-accessory-${kind}`;

  if (kind === 'fox-ears') {
    const outerMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(style.hairColor),
      roughness: 0.65,
      metalness: 0.05,
    });
    const innerMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color('#fff1f5'),
      roughness: 0.8,
      metalness: 0,
    });
    const goldMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color('#f59e0b'),
      roughness: 0.25,
      metalness: 0.7,
    });

    for (const side of [-1, 1]) {
      const ear = new THREE.Group();
      const outer = new THREE.Mesh(new THREE.ConeGeometry(0.052, 0.145, 5), outerMat);
      outer.scale.set(0.85, 1, 0.55);
      ear.add(outer);

      const inner = new THREE.Mesh(new THREE.ConeGeometry(0.032, 0.105, 5), innerMat);
      inner.position.set(0, -0.008, 0.016 * forwardSign);
      inner.scale.set(0.8, 1, 0.35);
      ear.add(inner);

      const ring = new THREE.Mesh(new THREE.TorusGeometry(0.014, 0.0035, 8, 16), goldMat);
      ring.position.set(side * 0.022, -0.035, 0.014 * forwardSign);
      ring.rotation.y = side * 0.4;
      ear.add(ring);

      // Drooped elegant kitsune ears tucked at head crown sides
      ear.position.set(side * 0.095, 0.145, -0.005 * forwardSign);
      ear.rotation.set(0.14 * forwardSign, side * -0.18, side * -0.62);
      group.add(ear);
    }
    return group;
  }

  if (kind === 'horns') {
    const hornMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color('#dc2626'),
      emissive: new THREE.Color('#450a0a'),
      emissiveIntensity: 0.35,
      roughness: 0.35,
      metalness: 0.15,
    });
    for (const side of [-1, 1]) {
      const horn = new THREE.Mesh(new THREE.ConeGeometry(0.024, 0.135, 10), hornMat);
      horn.position.set(side * 0.068, 0.19, 0.028 * forwardSign);
      horn.rotation.set(0.26 * forwardSign, 0, side * -0.26);
      group.add(horn);
    }
    return group;
  }

  if (kind === 'glasses') {
    const frameMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color('#1e1b2e'),
      roughness: 0.3,
      metalness: 0.5,
    });
    const lensMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color('#a7f3d0'),
      transparent: true,
      opacity: 0.16,
      roughness: 0.1,
      metalness: 0.2,
    });
    const rimGeo = new THREE.BoxGeometry(0.052, 0.022, 0.004);
    const barGeo = new THREE.BoxGeometry(0.052, 0.0035, 0.005);
    const sideGeo = new THREE.BoxGeometry(0.0035, 0.022, 0.005);
    const zPos = 0.092 * forwardSign;

    for (const side of [-1, 1]) {
      const eye = new THREE.Group();
      const lens = new THREE.Mesh(rimGeo, lensMat);
      eye.add(lens);

      const topBar = new THREE.Mesh(barGeo, frameMat);
      topBar.position.y = 0.011;
      eye.add(topBar);
      const botBar = new THREE.Mesh(barGeo, frameMat);
      botBar.position.y = -0.011;
      eye.add(botBar);
      const leftBar = new THREE.Mesh(sideGeo, frameMat);
      leftBar.position.x = -0.026;
      eye.add(leftBar);
      const rightBar = new THREE.Mesh(sideGeo, frameMat);
      rightBar.position.x = 0.026;
      eye.add(rightBar);

      eye.position.set(side * 0.034, 0.066, zPos);
      group.add(eye);
    }
    const bridge = new THREE.Mesh(new THREE.BoxGeometry(0.018, 0.0035, 0.005), frameMat);
    bridge.position.set(0, 0.069, zPos);
    group.add(bridge);
    return group;
  }

  return null;
}

function disposeObjectTree(root: THREE.Object3D): void {
  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (mesh.geometry) mesh.geometry.dispose();
    if (mesh.material) {
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      for (const m of mats) m.dispose();
    }
  });
}

export class VRMCharacterRenderer {
  private canvas: HTMLCanvasElement;
  private renderer: THREE.WebGLRenderer | null = null;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private vrm: VRM | null = null;
  private isVrm0 = false;
  private loadedModelKey: string | null = null;
  private loading = false;
  private ready = false;
  private contextLost = false;
  private lastError: string | null = null;
  private onContextLostHandler: (e: Event) => void;
  private onContextRestoredHandler: () => void;
  private lastRenderMs = 0;
  private elapsedSec = 0;

  private keyLight: THREE.DirectionalLight;
  private rimLight: THREE.DirectionalLight;
  private ambientLight: THREE.AmbientLight;
  private lookAtTarget = new THREE.Object3D();

  private materialSnapshots: MaterialSnapshot[] = [];
  private generatedTextures: THREE.Texture[] = [];
  private accessoryGroup: THREE.Group | null = null;
  private accessoryParent: THREE.Object3D | null = null;

  // Baseline framed camera parameters computed from model bounding box
  private baseCenter = new THREE.Vector3(0, 1.38, 0);
  private baseDistance = 1.1;
  private baseFrameHeight = 0.55;
  private cameraConfig: StageCameraConfig = { zoom: 1, offsetX: 0, offsetY: 0, orbitYaw: 0 };

  private lastRawHead: VrmHeadCalibration = { x: 0, y: 0, z: 0 };
  private headCalibration: VrmHeadCalibration | null = null;
  private blinkState: AutoBlinkState = { nextBlinkAtMs: 0, blinkStartMs: null };

  private smoothed: SmoothedFace = {
    blinkL: 0,
    blinkR: 0,
    aa: 0,
    ih: 0,
    ou: 0,
    ee: 0,
    oh: 0,
    headX: 0,
    headY: 0,
    headZ: 0,
    pupilX: 0,
    pupilY: 0,
  };

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(22, 1, 0.05, 50);
    this.camera.position.set(0, 1.42, 1.1);
    this.camera.lookAt(0, 1.4, 0);
    this.lastRenderMs = typeof performance !== 'undefined' ? performance.now() : 0;
    this.onContextLostHandler = (e: Event) => {
      e.preventDefault();
      this.contextLost = true;
    };
    this.onContextRestoredHandler = () => {
      this.contextLost = false;
    };
    canvas.addEventListener('webglcontextlost', this.onContextLostHandler);
    canvas.addEventListener('webglcontextrestored', this.onContextRestoredHandler);

    try {
      this.renderer = new THREE.WebGLRenderer({
        canvas,
        alpha: true,
        antialias: true,
        preserveDrawingBuffer: true,
      });
      this.renderer.setSize(canvas.width, canvas.height, false);
      this.renderer.setPixelRatio(1);
      this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    } catch (e) {
      console.warn('VRM: WebGL renderer init failed, falling back', e);
      this.lastError = e instanceof Error ? e.message : String(e);
      this.renderer = null;
    }

    // 3-point studio lighting (Key + Rim + Ambient)
    this.keyLight = new THREE.DirectionalLight(0xfff5ef, 1.35);
    this.keyLight.position.set(0.7, 1.5, 1.6);
    this.scene.add(this.keyLight);

    this.rimLight = new THREE.DirectionalLight(0xf472b6, 0.85);
    this.rimLight.position.set(-1.1, 1.6, -1.2);
    this.scene.add(this.rimLight);

    this.ambientLight = new THREE.AmbientLight(0xffffff, 0.92);
    this.scene.add(this.ambientLight);

    this.lookAtTarget.position.set(0, 1.4, 2);
    this.scene.add(this.lookAtTarget);
  }

  hasWebGL(): boolean {
    return this.renderer !== null && !this.contextLost;
  }

  isReady(): boolean {
    return this.ready && !this.contextLost;
  }

  isLoading(): boolean {
    return this.loading;
  }

  getLoadedModelKey(): string | null {
    return this.loadedModelKey;
  }

  getLastError(): string | null {
    return this.lastError;
  }

  calibrateHead(): void {
    this.headCalibration = { ...this.lastRawHead };
  }

  resetCalibration(): void {
    this.headCalibration = null;
  }

  setCameraConfig(config: StageCameraConfig): void {
    this.cameraConfig = { ...config };
    this.applyCameraTransform();
  }

  setLighting(config: StageLightingConfig): void {
    this.keyLight.intensity = clamp(config.keyIntensity, 0, 3);
    this.keyLight.color.set(config.keyColor);
    this.rimLight.intensity = clamp(config.rimIntensity, 0, 3);
    this.rimLight.color.set(config.rimColor);
    this.ambientLight.intensity = clamp(config.ambientIntensity, 0, 2);
  }

  private clearAccessory(): void {
    if (this.accessoryGroup && this.accessoryParent) {
      this.accessoryParent.remove(this.accessoryGroup);
      disposeObjectTree(this.accessoryGroup);
    }
    this.accessoryGroup = null;
    this.accessoryParent = null;
  }

  private clearGeneratedTextures(): void {
    for (const tex of this.generatedTextures) {
      tex.dispose();
    }
    this.generatedTextures = [];
  }

  private captureMaterialSnapshots(vrm: VRM): void {
    this.materialSnapshots = [];
    const seen = new Set<THREE.Material>();
    vrm.scene.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh || !mesh.material) return;
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      for (const mat of mats) {
        if (seen.has(mat)) continue;
        seen.add(mat);
        const role = classifyMaterial(mat.name || mesh.name || '');
        const isMToon = mat instanceof MToonMaterial || 'shadeMultiplyTexture' in mat;
        const mtoon = mat as unknown as MToonMaterial;
        const std = mat as THREE.MeshStandardMaterial;
        this.materialSnapshots.push({
          material: mat,
          role,
          origMap: isMToon ? (mtoon.map ?? null) : (std.map ?? null),
          origShadeMap: isMToon ? (mtoon.shadeMultiplyTexture ?? null) : null,
          origColor: isMToon && mtoon.color ? mtoon.color.clone() : std.color ? std.color.clone() : null,
          origShadeColor: isMToon && mtoon.shadeColorFactor ? mtoon.shadeColorFactor.clone() : null,
          origRimColor:
            isMToon && mtoon.parametricRimColorFactor ? mtoon.parametricRimColorFactor.clone() : null,
        });
      }
    });
  }

  /**
   * Apply (or reset with `null`) real-time luminance-preserving hair, eye, outfit,
   * rim-light, and 3D head-accessory character styling onto the loaded VRM model.
   */
  applyCharacterStyle(style: VrmCharacterStyle | null): void {
    if (!this.vrm) return;

    // First restore every material back to its original snapshot cleanly
    for (const snap of this.materialSnapshots) {
      const mat = snap.material;
      const isMToon = mat instanceof MToonMaterial || 'shadeMultiplyTexture' in mat;
      const mtoon = mat as unknown as MToonMaterial;
      const std = mat as THREE.MeshStandardMaterial;
      if (isMToon) {
        mtoon.map = snap.origMap;
        mtoon.shadeMultiplyTexture = snap.origShadeMap;
        if (snap.origColor) mtoon.color.copy(snap.origColor);
        if (snap.origShadeColor) mtoon.shadeColorFactor.copy(snap.origShadeColor);
        if (snap.origRimColor) mtoon.parametricRimColorFactor.copy(snap.origRimColor);
      } else {
        std.map = snap.origMap;
        if (snap.origColor && std.color) std.color.copy(snap.origColor);
      }
      mat.needsUpdate = true;
    }
    this.clearGeneratedTextures();
    this.clearAccessory();

    if (!style) return;

    const texCache = new Map<string, THREE.CanvasTexture>();
    const rimHex = style.rimColor ?? style.hairColor;
    this.rimLight.color.set(rimHex);

    for (const snap of this.materialSnapshots) {
      const mat = snap.material;
      const isMToon = mat instanceof MToonMaterial || 'shadeMultiplyTexture' in mat;
      const mtoon = mat as unknown as MToonMaterial;
      const std = mat as THREE.MeshStandardMaterial;

      if (snap.role === 'hair' || snap.role === 'eye' || (snap.role === 'cloth' && style.outfitColor)) {
        const primary =
          snap.role === 'hair'
            ? style.hairColor
            : snap.role === 'eye'
              ? style.eyeColor
              : style.outfitColor!;
        const shade =
          snap.role === 'hair'
            ? style.hairShade
            : snap.role === 'eye'
              ? style.eyeColor
              : style.outfitColor!;

        const recolorOrGet = (origTex: THREE.Texture | null, tag: string): THREE.CanvasTexture | null => {
          if (!origTex) return null;
          const key = `${origTex.uuid}:${tag}:${primary}:${shade}`;
          const existing = texCache.get(key);
          if (existing) return existing;
          const built = buildRecoloredTexture(origTex, primary, shade, snap.role as 'hair' | 'eye' | 'cloth');
          if (built) {
            texCache.set(key, built);
            this.generatedTextures.push(built);
          }
          return built;
        };

        const newMap = recolorOrGet(snap.origMap, 'map');
        if (isMToon) {
          if (newMap) {
            mtoon.map = newMap;
            mtoon.color.set('#ffffff');
          } else {
            mtoon.color.set(primary);
          }
          if (snap.origShadeMap) {
            const newShade = recolorOrGet(snap.origShadeMap, 'shade');
            if (newShade) {
              mtoon.shadeMultiplyTexture = newShade;
              mtoon.shadeColorFactor.set(snap.role === 'hair' ? '#e5d4eb' : '#d8d8e8');
            }
          } else if (snap.role === 'hair') {
            mtoon.shadeColorFactor.set(shade);
          }
          if (snap.role === 'hair' && mtoon.parametricRimColorFactor) {
            mtoon.parametricRimColorFactor.set(rimHex).multiplyScalar(0.35);
          }
        } else {
          if (newMap) {
            std.map = newMap;
            if (std.color) std.color.set('#ffffff');
          } else if (std.color) {
            std.color.set(primary);
          }
        }
        mat.needsUpdate = true;
      }
    }

    if (style.accessory && style.accessory !== 'none') {
      const headNode = this.vrm.humanoid?.getRawBoneNode('head');
      if (headNode) {
        const forwardSign: 1 | -1 = this.isVrm0 ? -1 : 1;
        const acc = buildAccessoryGroup(style.accessory, style, forwardSign);
        if (acc) {
          headNode.add(acc);
          this.accessoryGroup = acc;
          this.accessoryParent = headNode;
        }
      }
    }
  }

  unloadModel(): void {
    this.clearAccessory();
    this.clearGeneratedTextures();
    this.materialSnapshots = [];
    if (this.vrm) {
      this.scene.remove(this.vrm.scene);
      VRMUtils.deepDispose(this.vrm.scene);
      this.vrm = null;
    }
    this.loadedModelKey = null;
    this.ready = false;
    this.headCalibration = null;
    this.smoothed = {
      blinkL: 0,
      blinkR: 0,
      aa: 0,
      ih: 0,
      ou: 0,
      ee: 0,
      oh: 0,
      headX: 0,
      headY: 0,
      headZ: 0,
      pupilX: 0,
      pupilY: 0,
    };
  }

  async loadModel(url: string, modelKey?: string): Promise<boolean> {
    if (!this.renderer) {
      this.lastError = 'WebGL 3D context is unavailable in this browser.';
      return false;
    }
    this.loading = true;
    this.lastError = null;
    try {
      const loader = new GLTFLoader();
      loader.register((parser) => new VRMLoaderPlugin(parser));
      const gltf = await loader.loadAsync(url);
      const vrm = gltf.userData.vrm as VRM | undefined;
      if (!vrm) throw new Error('Loaded file has no VRM extension data');

      this.unloadModel();
      VRMUtils.removeUnnecessaryVertices(gltf.scene);
      VRMUtils.removeUnnecessaryJoints(gltf.scene);
      const isVrm0 = Boolean(vrm.meta && 'metaVersion' in vrm.meta && vrm.meta.metaVersion === '0');
      if (isVrm0) {
        VRMUtils.rotateVRM0(vrm);
      }

      if (vrm.lookAt) {
        vrm.lookAt.target = this.lookAtTarget;
      }

      this.scene.add(vrm.scene);
      this.vrm = vrm;
      this.isVrm0 = isVrm0;
      this.loadedModelKey = modelKey ?? url;
      this.captureMaterialSnapshots(vrm);
      this.applyNaturalPosture(0);
      this.vrm.update(0.016);
      this.frameCamera();
      this.ready = true;
      return true;
    } catch (e) {
      this.lastError = e instanceof Error ? e.message : String(e);
      console.warn('VRM: failed to load model:', e);
      return false;
    } finally {
      this.loading = false;
    }
  }

  private frameCamera(): void {
    const vrm = this.vrm;
    if (!vrm) return;

    vrm.scene.updateMatrixWorld(true);
    const headNode = vrm.humanoid?.getRawBoneNode('head') ?? null;
    const headWorld = new THREE.Vector3();
    if (headNode) headNode.getWorldPosition(headWorld);

    const box = new THREE.Box3().setFromObject(vrm.scene);
    const size = box.getSize(new THREE.Vector3());
    const height = Number.isFinite(size.y) && size.y > 0.1 ? size.y : 1.6;

    const frameHeight = Math.max(0.32, height * 0.39);
    const centerX = headNode ? headWorld.x : 0;
    const centerY = headNode ? headWorld.y : box.min.y + height * 0.85;
    const centerZ = headNode ? headWorld.z : 0;

    const fovRadians = (this.camera.fov * Math.PI) / 180;
    const distance = ((frameHeight * 0.5) / Math.tan(fovRadians / 2)) * 1.06;

    this.baseCenter.set(centerX, centerY - frameHeight * 0.12, centerZ);
    this.baseDistance = distance;
    this.baseFrameHeight = frameHeight;
    this.applyCameraTransform();
  }

  private applyCameraTransform(): void {
    const zoom = clamp(this.cameraConfig.zoom, 0.5, 2.5);
    const dist = this.baseDistance / zoom;
    const yawRad = (clamp(this.cameraConfig.orbitYaw, -45, 45) * Math.PI) / 180;
    const panX = clamp(this.cameraConfig.offsetX, -0.4, 0.4) * this.baseFrameHeight * 1.4;
    const panY = clamp(this.cameraConfig.offsetY, -0.4, 0.4) * this.baseFrameHeight * 1.4;

    const targetX = this.baseCenter.x - panX;
    const targetY = this.baseCenter.y + panY;
    const targetZ = this.baseCenter.z;

    this.camera.position.set(
      targetX + Math.sin(yawRad) * dist,
      targetY + this.baseFrameHeight * 0.04,
      targetZ + Math.cos(yawRad) * dist,
    );
    this.camera.lookAt(targetX, targetY, targetZ);
    this.camera.updateProjectionMatrix();
  }

  /** Relax arms out of stiff T-pose into a natural VTuber broadcast posture (verified for VRM 0.x & 1.0). */
  private applyNaturalPosture(breathWave: number): void {
    const humanoid = this.vrm?.humanoid;
    if (!humanoid) return;

    // VRM 0.x normalized rig lowers left arm with +Z / right arm with -Z; VRM 1.0 uses -Z / +Z
    const armSign = this.isVrm0 ? 1 : -1;

    const leftShoulder = humanoid.getNormalizedBoneNode('leftShoulder');
    const rightShoulder = humanoid.getNormalizedBoneNode('rightShoulder');
    const leftUpperArm = humanoid.getNormalizedBoneNode('leftUpperArm');
    const rightUpperArm = humanoid.getNormalizedBoneNode('rightUpperArm');
    const leftLowerArm = humanoid.getNormalizedBoneNode('leftLowerArm');
    const rightLowerArm = humanoid.getNormalizedBoneNode('rightLowerArm');

    if (leftShoulder) leftShoulder.rotation.z = armSign * (0.05 + breathWave * 0.35);
    if (rightShoulder) rightShoulder.rotation.z = -armSign * (0.05 + breathWave * 0.35);
    if (leftUpperArm) {
      leftUpperArm.rotation.z = armSign * (1.16 + breathWave * 0.55);
      leftUpperArm.rotation.x = 0.06;
    }
    if (rightUpperArm) {
      rightUpperArm.rotation.z = -armSign * (1.16 + breathWave * 0.55);
      rightUpperArm.rotation.x = 0.06;
    }
    if (leftLowerArm) {
      leftLowerArm.rotation.y = -armSign * 0.16;
      leftLowerArm.rotation.z = armSign * 0.06;
    }
    if (rightLowerArm) {
      rightLowerArm.rotation.y = armSign * 0.16;
      rightLowerArm.rotation.z = -armSign * 0.06;
    }
  }

  render(
    landmarks: Landmark[] | null,
    expression?: ExpressionState,
    tuning: TrackingTuning = DEFAULT_TRACKING_TUNING,
    audioMouth = 0,
  ): boolean {
    if (!this.ready || !this.vrm || !this.renderer) return false;
    const nowPerf = typeof performance !== 'undefined' ? performance.now() : this.lastRenderMs + 16.67;
    const rawDelta = (nowPerf - this.lastRenderMs) / 1000;
    this.lastRenderMs = nowPerf;
    const delta = clamp(Number.isFinite(rawDelta) && rawDelta > 0 ? rawDelta : 0.016, 0.001, 0.1);
    this.elapsedSec += delta;
    const nowMs = this.elapsedSec * 1000;
    const autoBlinkVal = tuning.autoBlink ? sampleAutoBlink(nowMs, this.blinkState) : 0;

    if (landmarks && landmarks.length > 0) {
      try {
        const riggedFace = Face.solve(landmarks, { runtime: 'mediapipe', video: null });
        if (riggedFace) {
          this.applyFace(riggedFace, expression, tuning, audioMouth, autoBlinkVal);
        }
      } catch (err) {
        console.warn('VRM: could not solve face pose, holding last pose', err);
      }
    } else {
      this.applyIdleAndManual(expression, tuning, audioMouth, autoBlinkVal);
    }

    const breathWave = tuning.idleBreathing ? Math.sin(this.elapsedSec * 2.1) * 0.024 : 0;
    this.applyBreathing(breathWave);
    this.applyNaturalPosture(breathWave);
    this.vrm.update(delta);
    this.renderer.render(this.scene, this.camera);
    return true;
  }

  private applyBreathing(breath: number): void {
    const vrm = this.vrm;
    if (!vrm) return;
    const chest =
      vrm.humanoid?.getNormalizedBoneNode('upperChest') ??
      vrm.humanoid?.getNormalizedBoneNode('chest') ??
      vrm.humanoid?.getNormalizedBoneNode('spine');
    if (chest) {
      chest.rotation.x = lerp(chest.rotation.x, breath, 0.15);
    }
  }

  private applyIdleAndManual(
    expression: ExpressionState | undefined,
    tuning: TrackingTuning,
    audioMouth: number,
    autoBlinkVal: number,
  ): void {
    const em = this.vrm?.expressionManager;
    if (!em) return;
    const smileActive = (expression?.eyeSmile ?? 0) > 0.5;
    em.setValue('blinkLeft', smileActive ? 0 : clamp01(autoBlinkVal));
    em.setValue('blinkRight', smileActive ? 0 : clamp01(autoBlinkVal));

    // Expressive multi-viseme audio lip-sync even when webcam tracking is standby
    const mouthLevel = clamp01(Math.max(audioMouth, expression?.mouthOpen ?? 0));
    const talkCycle = this.elapsedSec * 14;
    em.setValue('aa', mouthLevel);
    em.setValue('oh', clamp01(audioMouth * (0.28 + 0.22 * Math.sin(talkCycle))));
    em.setValue('ih', clamp01(audioMouth * (0.18 + 0.18 * Math.cos(talkCycle * 1.3))));
    em.setValue('ou', 0);
    em.setValue('ee', 0);

    if (expression) {
      this.applyManualExpressions(expression, audioMouth);
    }

    if (tuning.idleBreathing && this.vrm?.humanoid) {
      const head = this.vrm.humanoid.getNormalizedBoneNode('head');
      const neck = this.vrm.humanoid.getNormalizedBoneNode('neck');
      const talkNod = audioMouth * 0.06 * Math.sin(this.elapsedSec * 7.5);
      const yaw = Math.sin(this.elapsedSec * 0.72) * 0.055;
      const roll = Math.sin(this.elapsedSec * 1.05) * 0.028;
      const pitch = Math.sin(this.elapsedSec * 0.58) * 0.02 - talkNod;
      if (head) {
        head.rotation.x = lerp(head.rotation.x, pitch, 0.09);
        head.rotation.y = lerp(head.rotation.y, yaw, 0.08);
        head.rotation.z = lerp(head.rotation.z, roll, 0.08);
      }
      if (neck) {
        neck.rotation.y = lerp(neck.rotation.y, yaw * 0.35, 0.08);
      }
      // Subtle organic gaze drift toward viewer
      this.lookAtTarget.position.set(
        this.baseCenter.x + Math.sin(this.elapsedSec * 0.45) * 0.22,
        this.baseCenter.y + 0.06 + Math.sin(this.elapsedSec * 0.33) * 0.08,
        this.baseCenter.z + 2.2,
      );
    }
  }

  private applyManualExpressions(expression: ExpressionState, audioMouth = 0): void {
    const em = this.vrm?.expressionManager;
    if (!em) return;
    const smile = Math.max(clamp01(expression.eyeSmile), clamp01(expression.cheekPuff * 0.45));
    em.setValue('happy', smile);
    em.setValue(
      'surprised',
      expression.eyeSmile > 0.5 ? 0 : clamp01(expression.eyebrowRaise * 0.75),
    );
    em.setValue('angry', clamp01(expression.angry ?? 0));
    em.setValue('sad', clamp01(expression.sad ?? 0));
    em.setValue('relaxed', clamp01(expression.relaxed ?? 0));
    em.setValue(
      'aa',
      Math.max(clamp01(this.smoothed.aa), clamp01(expression.mouthOpen), clamp01(audioMouth)),
    );
  }

  private applyFace(
    riggedFace: NonNullable<ReturnType<typeof Face.solve>>,
    expression: ExpressionState | undefined,
    tuning: TrackingTuning,
    audioMouth: number,
    autoBlinkVal: number,
  ): void {
    const vrm = this.vrm;
    if (!vrm) return;
    const s = this.smoothed;
    const sens = clamp(tuning.headSensitivity, 0.25, 2.5);
    const smoothFactor = clamp(tuning.smoothing, 0, 0.92);
    const headAlpha = clamp(1 - smoothFactor * 0.85, 0.08, 1);
    const mouthAlpha = clamp(1 - smoothFactor * 0.62, 0.18, 1);
    const blinkAlpha = clamp(1 - smoothFactor * 0.48, 0.28, 1);

    this.lastRawHead = {
      x: riggedFace.head.x,
      y: riggedFace.head.y,
      z: riggedFace.head.z,
    };

    const calX = this.headCalibration?.x ?? 0;
    const calY = this.headCalibration?.y ?? 0;
    const calZ = this.headCalibration?.z ?? 0;

    const targetX = (riggedFace.head.x - calX) * sens;
    const targetY = (riggedFace.head.y - calY) * sens;
    const targetZ = (riggedFace.head.z - calZ) * sens;

    s.headX = lerp(s.headX, targetX, headAlpha);
    s.headY = lerp(s.headY, targetY, headAlpha);
    s.headZ = lerp(s.headZ, targetZ, headAlpha);

    // Split head rotation organically across head + neck + subtle spine follow
    const headBone = vrm.humanoid?.getNormalizedBoneNode('head');
    const neckBone = vrm.humanoid?.getNormalizedBoneNode('neck');
    const spineBone = vrm.humanoid?.getNormalizedBoneNode('spine');

    if (headBone) {
      const share = neckBone ? 0.68 : 1.0;
      headBone.rotation.set(s.headX * share, s.headY * share, s.headZ * share);
    }
    if (neckBone) {
      neckBone.rotation.set(s.headX * 0.32, s.headY * 0.32, s.headZ * 0.32);
    }
    if (spineBone) {
      spineBone.rotation.y = lerp(spineBone.rotation.y, s.headY * 0.18, 0.15);
      spineBone.rotation.z = lerp(spineBone.rotation.z, s.headZ * 0.14, 0.15);
    }

    // Drive VRM eye lookAt from pupil tracking
    if (riggedFace.pupil) {
      s.pupilX = lerp(s.pupilX, riggedFace.pupil.x, 0.35);
      s.pupilY = lerp(s.pupilY, riggedFace.pupil.y, 0.35);
      this.lookAtTarget.position.set(
        this.baseCenter.x + s.pupilX * 1.2,
        this.baseCenter.y + s.pupilY * 0.8,
        this.baseCenter.z + 2.2,
      );
    }

    const em = vrm.expressionManager;
    if (em) {
      s.blinkL = lerp(s.blinkL, Math.max(1 - riggedFace.eye.l, autoBlinkVal), blinkAlpha);
      s.blinkR = lerp(s.blinkR, Math.max(1 - riggedFace.eye.r, autoBlinkVal), blinkAlpha);
      const smileActive = (expression?.eyeSmile ?? 0) > 0.5;
      em.setValue('blinkLeft', smileActive ? 0 : clamp01(s.blinkL));
      em.setValue('blinkRight', smileActive ? 0 : clamp01(s.blinkR));

      const m = riggedFace.mouth.shape;
      s.aa = lerp(s.aa, Math.max(m.A, audioMouth), mouthAlpha);
      s.ih = lerp(s.ih, m.I, mouthAlpha);
      s.ou = lerp(s.ou, m.U, mouthAlpha);
      s.ee = lerp(s.ee, m.E, mouthAlpha);
      s.oh = lerp(s.oh, Math.max(m.O, audioMouth * 0.35), mouthAlpha);
      em.setValue('aa', Math.max(clamp01(s.aa), clamp01(expression?.mouthOpen ?? 0)));
      em.setValue('ih', clamp01(s.ih));
      em.setValue('ou', clamp01(s.ou));
      em.setValue('ee', clamp01(s.ee));
      em.setValue('oh', clamp01(s.oh));

      if (expression) {
        this.applyManualExpressions(expression, audioMouth);
      }
    }
  }

  resize(w: number, h: number): void {
    if (!this.renderer) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  destroy(): void {
    this.canvas.removeEventListener('webglcontextlost', this.onContextLostHandler);
    this.canvas.removeEventListener('webglcontextrestored', this.onContextRestoredHandler);
    this.unloadModel();
    this.renderer?.dispose();
    this.renderer = null;
  }
}
