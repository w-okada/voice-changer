// Real 3D character rendering via a VRM (rigged anime avatar) model, driven by
// Kalidokit's face solver + natural hip/spine/chest/neck/arm spring kinematics,
// VRMSpringBoneManager hair & cloth physics with dynamic 3D wind turbulence,
// 3D kitsune/horn accessory physics, interactive cursor gaze & head follow,
// 3-point studio lighting, microphone multi-viseme lip-sync, auto-blink,
// full VRM emotion expressions, and luminance-preserving cosplay styling.

import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import {
  MToonMaterial,
  VRM,
  VRMLoaderPlugin,
  VRMSpringBoneCollider,
  VRMSpringBoneColliderShapeSphere,
  VRMSpringBoneJoint,
  VRMUtils,
  type VRMSpringBoneColliderGroup,
} from '@pixiv/three-vrm';
import { Face } from 'kalidokit';
import type {
  ExpressionState,
  StageCameraConfig,
  StageLightingConfig,
  TrackingTuning,
} from '../types';
import {
  FINGER_BONE_SUFFIXES,
  solveUpperBody,
  type BodyTrackingFrame,
  type Euler3,
} from './bodyTracking';
import type { Landmark, PoseData } from './poseExtractor';
import { DEFAULT_TRACKING_TUNING, sampleAutoBlink, type AutoBlinkState } from './trackingFilters';
import type { VtuberPhysicsFrame } from './vtuberPhysics';

const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const clamp01 = (v: number) => clamp(v, 0, 1);

export type VrmAccessoryKind = 'none' | 'fox-ears' | 'horns' | 'glasses' | 'shades' | 'electro-pin';

export interface VrmCharacterStyle {
  hairColor: string;
  hairShade: string;
  eyeColor: string;
  outfitColor?: string;
  /** Optional secondary color for scarves, ribbons, collars, and neck accessories. */
  accentColor?: string;
  rimColor?: string;
  accessory?: VrmAccessoryKind;
}

export type VrmMaterialRole = 'hair' | 'brow' | 'eye' | 'cloth' | 'accent' | 'other';

interface MaterialSnapshot {
  material: THREE.Material;
  role: VrmMaterialRole;
  origMap: THREE.Texture | null;
  origShadeMap: THREE.Texture | null;
  origColor: THREE.Color | null;
  origShadeColor: THREE.Color | null;
  origRimColor: THREE.Color | null;
}

interface SpringBoneSnapshot {
  joint: VRMSpringBoneJoint;
  stiffness: number;
  dragForce: number;
  gravityPower: number;
  gravityDir: THREE.Vector3;
}

interface DynamicAccessoryEar {
  node: THREE.Object3D;
  side: -1 | 1;
  restRotX: number;
  restRotY: number;
  restRotZ: number;
}

interface SmoothedFace {
  blinkL: number;
  blinkR: number;
  aa: number;
  ih: number;
  ou: number;
  ee: number;
  oh: number;
  brow: number;
  headX: number;
  headY: number;
  headZ: number;
  posX: number;
  posY: number;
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

export function classifyVrmMaterialRole(
  name: string,
  isOutline = false,
): VrmMaterialRole {
  if (isOutline) return 'other';
  const lower = name.toLowerCase();
  if (lower.includes('outline')) return 'other';
  if (lower.includes('facebrow')) return 'brow';
  if (
    lower.includes('hair') &&
    !lower.includes('hairpin') &&
    !lower.includes('hairband') &&
    !lower.includes('hairacc') &&
    !lower.includes('ribbon')
  ) {
    return 'hair';
  }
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
    (lower.includes('accessoryneck') ||
      lower.includes('scarf') ||
      lower.includes('ribbon') ||
      lower.includes('necktie') ||
      lower.includes('choker') ||
      lower.includes('tie_') ||
      lower.includes('_tie')) &&
    !lower.includes('skin') &&
    !lower.includes('body') &&
    !lower.includes('face')
  ) {
    return 'accent';
  }
  if (
    (lower.includes('tops') ||
      lower.includes('bottoms') ||
      lower.includes('skirt') ||
      lower.includes('dress') ||
      lower.includes('onepiece') ||
      lower.includes('coat') ||
      lower.includes('jacket') ||
      lower.includes('huku')) &&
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
):
  | (CanvasImageSource & {
      width?: number;
      height?: number;
      naturalWidth?: number;
      naturalHeight?: number;
    })
  | null {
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
  const maxDim = 1024;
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
      if (lum > 228) continue;
      if (lum < 34) {
        data[i] = clamp(Math.round(sr * 0.28), 0, 255);
        data[i + 1] = clamp(Math.round(sg * 0.28), 0, 255);
        data[i + 2] = clamp(Math.round(sb * 0.28), 0, 255);
      } else {
        const k = clamp01((lum - 34) / 185);
        const nr =
          k < 0.72 ? lerp(sr * 0.6, pr, k / 0.72) : lerp(pr, 255, ((k - 0.72) / 0.28) * 0.65);
        const ng =
          k < 0.72 ? lerp(sg * 0.6, pg, k / 0.72) : lerp(pg, 255, ((k - 0.72) / 0.28) * 0.65);
        const nb =
          k < 0.72 ? lerp(sb * 0.6, pb, k / 0.72) : lerp(pb, 255, ((k - 0.72) / 0.28) * 0.65);
        data[i] = clamp(Math.round(nr), 0, 255);
        data[i + 1] = clamp(Math.round(ng), 0, 255);
        data[i + 2] = clamp(Math.round(nb), 0, 255);
      }
    } else if (role === 'cloth') {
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
): { group: THREE.Group; dynamicEars: DynamicAccessoryEar[] } | null {
  if (kind === 'none') return null;
  const group = new THREE.Group();
  group.name = `kagevox-accessory-${kind}`;
  const dynamicEars: DynamicAccessoryEar[] = [];

  if (kind === 'fox-ears') {
    // Sculpted anime kitsune ears (swept-back, soft-curved with shrine gold ear-pendant)
    const outerMat = new THREE.MeshToonMaterial({
      color: new THREE.Color(style.hairColor),
    });
    const tipMat = new THREE.MeshToonMaterial({
      color: new THREE.Color(style.hairShade),
    });
    const innerMat = new THREE.MeshToonMaterial({
      color: new THREE.Color('#fff1f5'),
    });
    const goldMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color('#f59e0b'),
      emissive: new THREE.Color('#78350f'),
      emissiveIntensity: 0.25,
      roughness: 0.22,
      metalness: 0.82,
    });
    const gemMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(style.eyeColor),
      emissive: new THREE.Color(style.eyeColor),
      emissiveIntensity: 0.45,
      roughness: 0.15,
      metalness: 0.3,
    });

    // Tapered organic ear profile via LatheGeometry (smooth 16-segment contour, not a blocky 5-sided cone)
    const earPts: THREE.Vector2[] = [
      new THREE.Vector2(0.002, 0.0),
      new THREE.Vector2(0.046, 0.018),
      new THREE.Vector2(0.052, 0.052),
      new THREE.Vector2(0.039, 0.105),
      new THREE.Vector2(0.019, 0.148),
      new THREE.Vector2(0.002, 0.172),
    ];
    const outerGeo = new THREE.LatheGeometry(earPts, 16);
    const innerGeo = new THREE.LatheGeometry(
      earPts.map((p) => new THREE.Vector2(p.x * 0.64, p.y * 0.78)),
      14,
    );
    const tipGeo = new THREE.ConeGeometry(0.019, 0.048, 12);

    for (const side of [-1, 1] as const) {
      const ear = new THREE.Group();

      const outer = new THREE.Mesh(outerGeo, outerMat);
      outer.scale.set(0.88, 1.0, 0.46);
      ear.add(outer);

      const tip = new THREE.Mesh(tipGeo, tipMat);
      tip.position.set(0, 0.155, -0.004 * forwardSign);
      tip.scale.set(0.82, 1, 0.45);
      ear.add(tip);

      const inner = new THREE.Mesh(innerGeo, innerMat);
      inner.position.set(0, 0.012, 0.015 * forwardSign);
      inner.scale.set(0.76, 0.94, 0.28);
      ear.add(inner);

      // Shrine gold hoop + electro amethyst drop ornament
      const ring = new THREE.Mesh(new THREE.TorusGeometry(0.012, 0.0028, 10, 20), goldMat);
      ring.position.set(side * 0.026, 0.022, 0.016 * forwardSign);
      ring.rotation.y = side * 0.42;
      ear.add(ring);

      const charm = new THREE.Mesh(new THREE.OctahedronGeometry(0.009, 0), gemMat);
      charm.position.set(side * 0.028, 0.004, 0.018 * forwardSign);
      charm.scale.set(0.7, 1.35, 0.7);
      ear.add(charm);

      // Swept-back drooping kitsune silhouette (Yae Miko style)
      const restRotX = -0.18 * forwardSign;
      const restRotY = side * -0.26;
      const restRotZ = side * -1.08;
      ear.position.set(side * 0.092, 0.128, -0.014 * forwardSign);
      ear.rotation.set(restRotX, restRotY, restRotZ);
      group.add(ear);
      dynamicEars.push({ node: ear, side, restRotX, restRotY, restRotZ });
    }
    return { group, dynamicEars };
  }

  if (kind === 'horns') {
    // Swept curved anime devil/fiend horns built from CatmullRom curves
    const hornMat = new THREE.MeshToonMaterial({
      color: new THREE.Color('#dc2626'),
      emissive: new THREE.Color('#450a0a'),
      emissiveIntensity: 0.28,
    });
    const baseRingMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color('#7f1d1d'),
      roughness: 0.45,
      metalness: 0.2,
    });
    for (const side of [-1, 1] as const) {
      const hornGroup = new THREE.Group();
      const curve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(0, 0, 0),
        new THREE.Vector3(side * 0.016, 0.048, 0.018 * forwardSign),
        new THREE.Vector3(side * 0.024, 0.098, 0.012 * forwardSign),
        new THREE.Vector3(side * 0.018, 0.145, -0.008 * forwardSign),
      ]);
      const segments = 18;
      const radialSegs = 12;
      const tubeGeo = new THREE.TubeGeometry(curve, segments, 0.021, radialSegs, false);
      const posAttr = tubeGeo.attributes.position!;
      const frames = curve.computeFrenetFrames(segments, false);
      const center = new THREE.Vector3();
      const vertex = new THREE.Vector3();
      for (let i = 0; i <= segments; i++) {
        const t = i / segments;
        const taper = Math.pow(1 - t, 0.85) * 0.92 + 0.05;
        curve.getPointAt(t, center);
        for (let j = 0; j <= radialSegs; j++) {
          const idx = i * (radialSegs + 1) + j;
          vertex.fromBufferAttribute(posAttr, idx);
          vertex.sub(center).multiplyScalar(taper).add(center);
          posAttr.setXYZ(idx, vertex.x, vertex.y, vertex.z);
        }
      }
      void frames;
      tubeGeo.computeVertexNormals();
      const hornMesh = new THREE.Mesh(tubeGeo, hornMat);
      hornGroup.add(hornMesh);

      const collar = new THREE.Mesh(new THREE.TorusGeometry(0.02, 0.004, 8, 16), baseRingMat);
      collar.rotation.x = Math.PI * 0.5;
      hornGroup.add(collar);

      hornGroup.position.set(side * 0.056, 0.148, 0.022 * forwardSign);
      group.add(hornGroup);
    }
    return { group, dynamicEars };
  }

  if (kind === 'glasses' || kind === 'shades') {
    const isShades = kind === 'shades';
    const frameMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(isShades ? '#11131a' : '#261e36'),
      roughness: 0.24,
      metalness: 0.72,
    });
    const lensMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(isShades ? '#090d16' : '#c7f9e5'),
      transparent: true,
      opacity: isShades ? 0.84 : 0.16,
      roughness: 0.08,
      metalness: isShades ? 0.45 : 0.18,
    });
    const zPos = 0.095 * forwardSign;

    for (const side of [-1, 1] as const) {
      const eye = new THREE.Group();
      if (isShades) {
        // Sleek circular Gojo Satoru sorcerer sunglasses
        const rim = new THREE.Mesh(new THREE.TorusGeometry(0.021, 0.0024, 10, 28), frameMat);
        eye.add(rim);
        const lens = new THREE.Mesh(new THREE.CircleGeometry(0.02, 24), lensMat);
        lens.material.side = THREE.DoubleSide;
        eye.add(lens);
      } else {
        // Sleek oval/rounded anime half-rim glasses (Zenin Maki style)
        const rim = new THREE.Mesh(new THREE.TorusGeometry(0.022, 0.0022, 10, 24), frameMat);
        rim.scale.set(1.18, 0.68, 1);
        eye.add(rim);
        const lens = new THREE.Mesh(new THREE.CircleGeometry(0.021, 24), lensMat);
        lens.scale.set(1.16, 0.66, 1);
        lens.material.side = THREE.DoubleSide;
        eye.add(lens);
      }

      // Temple arm reaching cleanly toward ears
      const arm = new THREE.Mesh(new THREE.CylinderGeometry(0.0018, 0.0015, 0.085, 8), frameMat);
      arm.rotation.x = Math.PI * 0.5;
      arm.position.set(side * (isShades ? 0.022 : 0.026), 0.003, -0.042 * forwardSign);
      eye.add(arm);

      eye.position.set(side * 0.032, 0.065, zPos);
      group.add(eye);
    }

    const bridge = new THREE.Mesh(new THREE.TorusGeometry(0.009, 0.002, 8, 16, Math.PI), frameMat);
    bridge.position.set(0, 0.066, zPos);
    group.add(bridge);
    return { group, dynamicEars };
  }

  if (kind === 'electro-pin') {
    // Raiden Shogun's signature violet-gold Inazuma floral hair ornament
    const petalMat = new THREE.MeshToonMaterial({
      color: new THREE.Color('#c084fc'),
      emissive: new THREE.Color('#4c1d95'),
      emissiveIntensity: 0.25,
    });
    const goldMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color('#fbbf24'),
      emissive: new THREE.Color('#78350f'),
      emissiveIntensity: 0.25,
      roughness: 0.22,
      metalness: 0.85,
    });
    const coreMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color('#e879f9'),
      emissive: new THREE.Color('#a855f7'),
      emissiveIntensity: 0.7,
      roughness: 0.15,
      metalness: 0.3,
    });

    const pin = new THREE.Group();
    const petalGeo = new THREE.SphereGeometry(0.017, 12, 10);
    for (let k = 0; k < 5; k++) {
      const a = (k / 5) * Math.PI * 2;
      const petal = new THREE.Mesh(petalGeo, petalMat);
      petal.scale.set(0.65, 1.35, 0.32);
      petal.position.set(Math.cos(a) * 0.021, Math.sin(a) * 0.021, 0);
      petal.rotation.z = a - Math.PI * 0.5;
      pin.add(petal);
    }
    const core = new THREE.Mesh(new THREE.SphereGeometry(0.011, 12, 10), coreMat);
    core.position.z = 0.005 * forwardSign;
    pin.add(core);

    // Golden folding fan rays behind the blossom
    const fanGeo = new THREE.BoxGeometry(0.005, 0.056, 0.003);
    for (const angle of [-0.42, -0.21, 0, 0.21, 0.42]) {
      const ray = new THREE.Mesh(fanGeo, goldMat);
      ray.position.set(Math.sin(angle) * 0.026, Math.cos(angle) * 0.026, -0.006 * forwardSign);
      ray.rotation.z = -angle;
      pin.add(ray);
    }

    pin.position.set(-0.088, 0.122, 0.024 * forwardSign);
    pin.rotation.set(-0.08 * forwardSign, -0.45 * forwardSign, 0.22);
    group.add(pin);
    return { group, dynamicEars };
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

const _windVec = new THREE.Vector3();
const _gravVec = new THREE.Vector3();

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
  private springBoneSnapshots: SpringBoneSnapshot[] = [];
  private installedColliders: Array<{ parent: THREE.Object3D; collider: VRMSpringBoneCollider }> =
    [];
  private generatedTextures: THREE.Texture[] = [];
  private accessoryGroup: THREE.Group | null = null;
  private accessoryParent: THREE.Object3D | null = null;
  private accessoryEars: DynamicAccessoryEar[] = [];

  // Smooth upper-body arm & finger tracking state (blends seamlessly with idle posture)
  private leftArmWeight = 0;
  private rightArmWeight = 0;
  private leftFingersWeight = 0;
  private rightFingersWeight = 0;
  private smoothedArm = {
    leftShoulder: { x: 0, y: 0, z: 0 },
    leftUpperArm: { x: 0, y: 0, z: 1.16 },
    leftLowerArm: { x: 0, y: 0, z: 0 },
    leftHand: { x: 0, y: 0, z: 0 },
    rightShoulder: { x: 0, y: 0, z: 0 },
    rightUpperArm: { x: 0, y: 0, z: -1.16 },
    rightLowerArm: { x: 0, y: 0, z: 0 },
    rightHand: { x: 0, y: 0, z: 0 },
    spine: { x: 0, y: 0, z: 0 },
  };
  private smoothedFingers = new Map<string, Euler3>();

  private restHipsPos = new THREE.Vector3(0, 1, 0);
  private landmarkScratch: Landmark[] = [];
  private springBoneStride: 1 | 2 = 1;
  private springStepCounter = 0;
  private accumulatedVrmDelta = 0;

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
    brow: 0,
    headX: 0,
    headY: 0,
    headZ: 0,
    posX: 0,
    posY: 0,
    pupilX: 0,
    pupilY: 0,
  };

  constructor(canvas?: HTMLCanvasElement, size = 1024) {
    const targetCanvas =
      canvas ??
      (() => {
        const offscreen = document.createElement('canvas');
        offscreen.width = size;
        offscreen.height = size;
        return offscreen;
      })();
    this.canvas = targetCanvas;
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
    targetCanvas.addEventListener('webglcontextlost', this.onContextLostHandler);
    targetCanvas.addEventListener('webglcontextrestored', this.onContextRestoredHandler);

    try {
      this.renderer = new THREE.WebGLRenderer({
        canvas: targetCanvas,
        alpha: true,
        antialias: true,
        preserveDrawingBuffer: true,
        powerPreference: 'low-power',
      });
      this.renderer.setSize(targetCanvas.width, targetCanvas.height, false);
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

  getCanvas(): HTMLCanvasElement {
    return this.canvas;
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

  getSpringBoneCount(): number {
    return this.springBoneSnapshots.length;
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
    this.accessoryEars = [];
  }

  private clearGeneratedTextures(): void {
    for (const tex of this.generatedTextures) {
      tex.dispose();
    }
    this.generatedTextures = [];
  }

  private clearAntiClipColliders(): void {
    for (const item of this.installedColliders) {
      item.parent.remove(item.collider);
    }
    this.installedColliders = [];
  }

  /**
   * Attach anatomical chest/neck/shoulder sphere colliders to hair SpringBone chains
   * so long bangs and side locks glide naturally over the shoulders instead of clipping
   * through the torso on deep head rolls.
   */
  private installAntiClipColliders(vrm: VRM): void {
    this.clearAntiClipColliders();
    const joints = vrm.springBoneManager?.joints;
    const humanoid = vrm.humanoid;
    if (!joints || !humanoid || joints.size === 0) return;

    vrm.scene.updateMatrixWorld(true);
    const headRaw = humanoid.getRawBoneNode('head');
    const neckRaw = humanoid.getRawBoneNode('neck');
    const chestRaw = humanoid.getRawBoneNode('upperChest') ?? humanoid.getRawBoneNode('chest');
    const leftArmRaw = humanoid.getRawBoneNode('leftUpperArm');
    const rightArmRaw = humanoid.getRawBoneNode('rightUpperArm');

    let shoulderSpan = 0.28;
    if (leftArmRaw && rightArmRaw) {
      const pL = new THREE.Vector3();
      const pR = new THREE.Vector3();
      leftArmRaw.getWorldPosition(pL);
      rightArmRaw.getWorldPosition(pR);
      const dist = pL.distanceTo(pR);
      if (Number.isFinite(dist) && dist > 0.1 && dist < 1.2) {
        shoulderSpan = dist;
      }
    }

    const forwardSign = this.isVrm0 ? -1 : 1;
    const colliders: VRMSpringBoneCollider[] = [];
    const addSphere = (
      parent: THREE.Object3D | null,
      radius: number,
      offset: THREE.Vector3,
    ): void => {
      if (!parent) return;
      const shape = new VRMSpringBoneColliderShapeSphere({ radius, offset });
      const collider = new VRMSpringBoneCollider(shape);
      parent.add(collider);
      colliders.push(collider);
      this.installedColliders.push({ parent, collider });
    };

    addSphere(chestRaw, shoulderSpan * 0.42, new THREE.Vector3(0, shoulderSpan * 0.1, forwardSign * shoulderSpan * 0.08));
    addSphere(neckRaw, shoulderSpan * 0.22, new THREE.Vector3(0, shoulderSpan * 0.05, 0));
    addSphere(leftArmRaw, shoulderSpan * 0.24, new THREE.Vector3(0, 0, 0));
    addSphere(rightArmRaw, shoulderSpan * 0.24, new THREE.Vector3(0, 0, 0));

    if (colliders.length === 0) return;

    const colliderGroup: VRMSpringBoneColliderGroup = {
      name: 'kagevox-body-anti-clip',
      colliders,
    };

    const isDescendantOf = (node: THREE.Object3D | null, ancestor: THREE.Object3D | null): boolean => {
      if (!node || !ancestor) return false;
      let cur: THREE.Object3D | null = node;
      while (cur) {
        if (cur === ancestor) return true;
        cur = cur.parent;
      }
      return false;
    };

    for (const joint of joints) {
      const boneName = joint.bone?.name ?? '';
      const isHairBone =
        /hair|bang|tail|braid|ponytail|side|back|front|ahoge|ribbon/i.test(boneName) ||
        isDescendantOf(joint.bone, headRaw);
      if (!isHairBone) continue;
      if (!joint.colliderGroups.includes(colliderGroup)) {
        joint.colliderGroups.push(colliderGroup);
      }
    }
  }

  private captureSpringBoneSnapshots(vrm: VRM): void {
    this.springBoneSnapshots = [];
    const joints = vrm.springBoneManager?.joints;
    if (!joints) return;
    for (const joint of joints) {
      this.springBoneSnapshots.push({
        joint,
        stiffness: joint.settings.stiffness,
        dragForce: joint.settings.dragForce,
        gravityPower: joint.settings.gravityPower,
        gravityDir: joint.settings.gravityDir.clone(),
      });
    }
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
        const isMToon = mat instanceof MToonMaterial || 'shadeMultiplyTexture' in mat;
        const mtoon = mat as unknown as MToonMaterial & { isOutline?: boolean };
        // Never touch VRoid inverted-hull outline materials so dark cel-outlines stay crisp
        if (Boolean(mtoon.isOutline) || /\boutline\b/i.test(mat.name)) continue;
        const role = classifyVrmMaterialRole(mat.name || mesh.name || '', Boolean(mtoon.isOutline));
        const std = mat as THREE.MeshStandardMaterial;
        this.materialSnapshots.push({
          material: mat,
          role,
          origMap: isMToon ? (mtoon.map ?? null) : (std.map ?? null),
          origShadeMap: isMToon ? (mtoon.shadeMultiplyTexture ?? null) : null,
          origColor:
            isMToon && mtoon.color ? mtoon.color.clone() : std.color ? std.color.clone() : null,
          origShadeColor:
            isMToon && mtoon.shadeColorFactor ? mtoon.shadeColorFactor.clone() : null,
          origRimColor:
            isMToon && mtoon.parametricRimColorFactor
              ? mtoon.parametricRimColorFactor.clone()
              : null,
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

      if (snap.role === 'brow') {
        if (isMToon) {
          mtoon.color.set(style.hairShade);
          mtoon.shadeColorFactor.set(style.hairShade);
        } else if (std.color) {
          std.color.set(style.hairShade);
        }
        mat.needsUpdate = true;
        continue;
      }

      if (
        snap.role === 'hair' ||
        snap.role === 'eye' ||
        (snap.role === 'cloth' && style.outfitColor) ||
        (snap.role === 'accent' && (style.accentColor || style.outfitColor))
      ) {
        const primary =
          snap.role === 'hair'
            ? style.hairColor
            : snap.role === 'eye'
              ? style.eyeColor
              : snap.role === 'accent'
                ? (style.accentColor ?? style.outfitColor!)
                : style.outfitColor!;
        const shade =
          snap.role === 'hair'
            ? style.hairShade
            : snap.role === 'eye'
              ? style.eyeColor
              : primary;
        const texRole: 'hair' | 'eye' | 'cloth' =
          snap.role === 'accent' ? 'cloth' : (snap.role as 'hair' | 'eye' | 'cloth');

        const recolorOrGet = (
          origTex: THREE.Texture | null,
          tag: string,
        ): THREE.CanvasTexture | null => {
          if (!origTex) return null;
          const key = `${origTex.uuid}:${tag}:${primary}:${shade}`;
          const existing = texCache.get(key);
          if (existing) return existing;
          const built = buildRecoloredTexture(origTex, primary, shade, texRole);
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
          } else if (!snap.origMap) {
            mtoon.color.set(primary);
          }
          if (snap.origShadeMap) {
            const newShade = recolorOrGet(snap.origShadeMap, 'shade');
            if (newShade) {
              mtoon.shadeMultiplyTexture = newShade;
              // Harmonize shade factor toward the character's palette instead of hardcoded purple
              const shadeTint = new THREE.Color('#ffffff').lerp(new THREE.Color(shade), 0.24);
              mtoon.shadeColorFactor.copy(shadeTint);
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
          } else if (!snap.origMap && std.color) {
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
        const built = buildAccessoryGroup(style.accessory, style, forwardSign);
        if (built) {
          headNode.add(built.group);
          this.accessoryGroup = built.group;
          this.accessoryParent = headNode;
          this.accessoryEars = built.dynamicEars;
        }
      }
    }
  }

  unloadModel(): void {
    this.clearAccessory();
    this.clearAntiClipColliders();
    this.clearGeneratedTextures();
    this.materialSnapshots = [];
    this.springBoneSnapshots = [];
    this.leftArmWeight = 0;
    this.rightArmWeight = 0;
    this.leftFingersWeight = 0;
    this.rightFingersWeight = 0;
    this.smoothedFingers.clear();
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
      brow: 0,
      headX: 0,
      headY: 0,
      headZ: 0,
      posX: 0,
      posY: 0,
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
      try {
        VRMUtils.removeUnnecessaryVertices(gltf.scene);
      } catch {
        // Non-standard user VRM geometry — keep raw vertices intact
      }
      if (typeof VRMUtils.combineSkeletons === 'function') {
        try {
          VRMUtils.combineSkeletons(gltf.scene);
        } catch {
          try {
            VRMUtils.removeUnnecessaryJoints(gltf.scene);
          } catch {
            // Proceed with original skeleton hierarchy
          }
        }
      } else {
        try {
          VRMUtils.removeUnnecessaryJoints(gltf.scene);
        } catch {
          // Proceed with original skeleton hierarchy
        }
      }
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

      const hipsNode = vrm.humanoid?.getNormalizedBoneNode('hips');
      if (hipsNode) {
        this.restHipsPos.copy(hipsNode.position);
      } else {
        this.restHipsPos.set(0, 1, 0);
      }

      this.captureMaterialSnapshots(vrm);
      this.captureSpringBoneSnapshots(vrm);
      this.installAntiClipColliders(vrm);
      this.applyNaturalPosture(0, undefined);
      vrm.scene.updateMatrixWorld(true);
      vrm.springBoneManager?.reset();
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
    const chestNode =
      vrm.humanoid?.getRawBoneNode('upperChest') ??
      vrm.humanoid?.getRawBoneNode('chest') ??
      vrm.humanoid?.getRawBoneNode('spine') ??
      null;
    const hipsNode = vrm.humanoid?.getRawBoneNode('hips') ?? null;
    const headWorld = new THREE.Vector3();
    const chestWorld = new THREE.Vector3();
    const hipsWorld = new THREE.Vector3();
    if (headNode) headNode.getWorldPosition(headWorld);
    if (chestNode) chestNode.getWorldPosition(chestWorld);
    if (hipsNode) hipsNode.getWorldPosition(hipsWorld);

    const box = new THREE.Box3().setFromObject(vrm.scene);
    const size = box.getSize(new THREE.Vector3());
    const boxHeight = Number.isFinite(size.y) && size.y > 0.1 ? size.y : 1.6;

    // Anchor framing off humanoid torso-to-head proportions when available so oversized
    // backpacks, wings, or long ponytails cannot zoom the camera out too far.
    const torsoHeight =
      headNode && hipsNode && headWorld.y - hipsWorld.y > 0.12
        ? (headWorld.y - hipsWorld.y) * 2.55
        : headNode && chestNode && headWorld.y - chestWorld.y > 0.06
          ? (headWorld.y - chestWorld.y) * 5.2
          : boxHeight;
    const effectiveHeight = clamp(torsoHeight, 0.85, 2.2);

    const frameHeight = Math.max(0.36, effectiveHeight * 0.41);
    const centerX = headNode ? headWorld.x : 0;
    const centerY = headNode ? headWorld.y + frameHeight * 0.04 : box.min.y + boxHeight * 0.85;
    const centerZ = headNode ? headWorld.z : 0;

    const fovRadians = (this.camera.fov * Math.PI) / 180;
    const distance = ((frameHeight * 0.5) / Math.tan(fovRadians / 2)) * 1.08;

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

  /**
   * Tune VRMSpringBone joints dynamically and apply 3D breeze force so even
   * zero-gravity VRoid hair/ribbon/cloth spring bones flutter & bounce naturally.
   */
  private updateSpringBonePhysics(
    tuning: TrackingTuning,
    physicsFrame?: VtuberPhysicsFrame,
  ): void {
    if (this.springBoneSnapshots.length === 0) return;
    const physStrength = clamp(tuning.physicsStrength ?? 1.25, 0, 2.5);

    if (physStrength <= 0.02) {
      for (const snap of this.springBoneSnapshots) {
        snap.joint.settings.dragForce = 0.92;
        snap.joint.settings.stiffness = Math.max(0.8, snap.stiffness * 2.2);
        snap.joint.settings.gravityPower = snap.gravityPower;
        snap.joint.settings.gravityDir.copy(snap.gravityDir);
      }
      return;
    }

    const wind = physicsFrame?.wind;
    // Scale wind in world space + per-strand traveling wave so hair & ribbons visibly billow
    const strengthClamp = Math.min(physStrength, 1.8);
    const wx = (wind?.x ?? 0) * 0.72 * strengthClamp;
    const wy = (wind?.y ?? 0) * 0.16 * strengthClamp;
    const wz = (wind?.z ?? 0) * 0.36 * strengthClamp;
    const gust = (wind?.gust ?? 0) * 0.16 * strengthClamp;

    const dragScale = 1 / (0.52 + physStrength * 0.62);
    const stiffScale = clamp(1.08 - (physStrength - 1) * 0.28, 0.38, 1.45);

    for (let idx = 0; idx < this.springBoneSnapshots.length; idx++) {
      const snap = this.springBoneSnapshots[idx]!;
      const settings = snap.joint.settings;
      settings.dragForce = clamp(snap.dragForce * dragScale, 0.03, 0.85);
      settings.stiffness = Math.max(0.07, snap.stiffness * stiffScale);

      _gravVec.copy(snap.gravityDir).multiplyScalar(snap.gravityPower);
      // Add subtle downward drape when original VRoid bone had 0 gravity so hair settles softly
      if (snap.gravityPower < 0.02) {
        _gravVec.y -= 0.045 * Math.min(physStrength, 1.5);
      }
      const strandWave = Math.sin(this.elapsedSec * 2.85 + idx * 0.43) * gust;
      const depthWave = Math.cos(this.elapsedSec * 2.15 + idx * 0.31) * gust * 0.55;
      _windVec.set(wx + strandWave, wy, wz + depthWave);
      _gravVec.add(_windVec);

      const power = _gravVec.length();
      if (power > 0.0001) {
        settings.gravityPower = clamp(power, 0, 2.8);
        settings.gravityDir.copy(_gravVec).divideScalar(power);
      } else {
        settings.gravityPower = 0;
        settings.gravityDir.set(0, -1, 0);
      }
    }
  }

  /**
   * Animate 3D head accessories (kitsune ears) with spring inertia & organic ear flicks.
   */
  private updateAccessoryPhysics(physicsFrame?: VtuberPhysicsFrame): void {
    if (this.accessoryEars.length === 0) return;
    const forwardSign: 1 | -1 = this.isVrm0 ? -1 : 1;
    const sway = physicsFrame?.hairMid ?? 0;
    const bounce = physicsFrame?.verticalBounce ?? 0;

    for (const ear of this.accessoryEars) {
      const flick = ear.side === -1 ? (physicsFrame?.earLeft ?? 0) : (physicsFrame?.earRight ?? 0);
      ear.node.rotation.x = ear.restRotX + (-bounce * 0.14 + flick * 0.08) * forwardSign;
      ear.node.rotation.y = ear.restRotY + sway * 0.12;
      ear.node.rotation.z =
        ear.restRotZ + ear.side * (flick * 0.22 + bounce * 0.1) + sway * 0.14;
    }
  }

  /**
   * Relax arms out of stiff T-pose into an organic breathing posture with
   * shoulder/elbow secondary lag and live 3D greeting wave support.
   */
  private applyNaturalPosture(breathWave: number, physicsFrame?: VtuberPhysicsFrame): void {
    const humanoid = this.vrm?.humanoid;
    if (!humanoid) return;

    // VRM 0.x normalized rig lowers left arm with +Z / right arm with -Z; VRM 1.0 uses -Z / +Z
    const armSign = this.isVrm0 ? 1 : -1;
    const swayX = physicsFrame?.bodySwayX ?? 0;
    const bounce = physicsFrame?.verticalBounce ?? 0;
    const waveAmt = physicsFrame?.motion.waveAmount ?? 0;
    const waveSwing = physicsFrame?.motion.waveSwing ?? 0;

    const leftShoulder = humanoid.getNormalizedBoneNode('leftShoulder');
    const rightShoulder = humanoid.getNormalizedBoneNode('rightShoulder');
    const leftUpperArm = humanoid.getNormalizedBoneNode('leftUpperArm');
    const rightUpperArm = humanoid.getNormalizedBoneNode('rightUpperArm');
    const leftLowerArm = humanoid.getNormalizedBoneNode('leftLowerArm');
    const rightLowerArm = humanoid.getNormalizedBoneNode('rightLowerArm');
    const leftHand = humanoid.getNormalizedBoneNode('leftHand');
    const rightHand = humanoid.getNormalizedBoneNode('rightHand');

    const idleArmBreath = breathWave * 1.35 - bounce * 0.08;

    if (leftShoulder) {
      leftShoulder.rotation.z = armSign * (0.05 + idleArmBreath * 0.45 - swayX * 0.04);
    }
    if (leftUpperArm) {
      leftUpperArm.rotation.z = armSign * (1.16 + idleArmBreath * 0.75 - swayX * 0.06);
      leftUpperArm.rotation.x = armSign * (0.07 + breathWave * 0.4);
    }
    if (leftLowerArm) {
      // Local +Y is world +Y for both VRM 0.x and VRM 1.0, so bending the left elbow forward is always -Y
      leftLowerArm.rotation.y = -(0.18 + breathWave * 0.35);
      leftLowerArm.rotation.z = armSign * (0.08 - bounce * 0.06);
    }
    if (leftHand) {
      leftHand.rotation.z = armSign * (0.06 + swayX * 0.08);
    }

    // Right arm blends seamlessly between relaxed idle sway and cheerful greeting wave
    const restRightShoulderZ = -armSign * (0.05 + idleArmBreath * 0.45 + swayX * 0.04);
    const waveRightShoulderZ = armSign * 0.14;
    if (rightShoulder) {
      rightShoulder.rotation.z = lerp(restRightShoulderZ, waveRightShoulderZ, waveAmt);
    }

    const restRightUpperZ = -armSign * (1.16 + idleArmBreath * 0.75 + swayX * 0.06);
    const waveRightUpperZ = -armSign * 0.18;
    const restRightUpperY = 0;
    const waveRightUpperY = 0.38;
    if (rightUpperArm) {
      rightUpperArm.rotation.z = lerp(restRightUpperZ, waveRightUpperZ, waveAmt);
      rightUpperArm.rotation.y = lerp(restRightUpperY, waveRightUpperY, waveAmt);
      rightUpperArm.rotation.x = armSign * lerp(0.07 + breathWave * 0.4, 0.12, waveAmt);
    }

    const restRightLowerY = 0.18 + breathWave * 0.35;
    const restRightLowerZ = -armSign * (0.08 - bounce * 0.06);
    const waveRightLowerZ = armSign * (1.82 + waveSwing * 0.28);
    if (rightLowerArm) {
      rightLowerArm.rotation.y = lerp(restRightLowerY, 0.22, waveAmt);
      rightLowerArm.rotation.z = lerp(restRightLowerZ, waveRightLowerZ, waveAmt);
    }

    if (rightHand) {
      rightHand.rotation.z = lerp(
        -armSign * (0.06 - swayX * 0.08),
        armSign * waveSwing * 0.42,
        waveAmt,
      );
    }

    // Relax finger bones into a soft natural curl (opening cheerfully into a flat palm on wave)
    const fingerCurlL = 0.26 + breathWave * 0.5;
    const fingerCurlR = lerp(0.26 + breathWave * 0.5, 0.05, waveAmt);
    const fingers = ['Index', 'Middle', 'Ring', 'Little'] as const;
    for (let i = 0; i < fingers.length; i++) {
      const f = fingers[i]!;
      const spread = i * 0.04;
      const lp = humanoid.getNormalizedBoneNode(
        `left${f}Proximal` as Parameters<typeof humanoid.getNormalizedBoneNode>[0],
      );
      const li = humanoid.getNormalizedBoneNode(
        `left${f}Intermediate` as Parameters<typeof humanoid.getNormalizedBoneNode>[0],
      );
      const rp = humanoid.getNormalizedBoneNode(
        `right${f}Proximal` as Parameters<typeof humanoid.getNormalizedBoneNode>[0],
      );
      const ri = humanoid.getNormalizedBoneNode(
        `right${f}Intermediate` as Parameters<typeof humanoid.getNormalizedBoneNode>[0],
      );
      if (lp) lp.rotation.z = armSign * (fingerCurlL + spread);
      if (li) li.rotation.z = armSign * (fingerCurlL * 0.85 + spread);
      if (rp) rp.rotation.z = -armSign * (fingerCurlR + spread * (1 - waveAmt));
      if (ri) ri.rotation.z = -armSign * (fingerCurlR * 0.85 + spread * (1 - waveAmt));
    }
  }

  /**
   * Apply world-space hip weight-shift & vertical bounce so torso/head movement
   * imparts genuine translational momentum into VRMSpringBone hair & clothes.
   */
  private applyBodyKinematics(
    breathWave: number,
    tuning: TrackingTuning,
    physicsFrame?: VtuberPhysicsFrame,
  ): void {
    const humanoid = this.vrm?.humanoid;
    if (!humanoid) return;

    const hips = humanoid.getNormalizedBoneNode('hips');
    const spine = humanoid.getNormalizedBoneNode('spine');
    const chest = humanoid.getNormalizedBoneNode('chest');
    const upperChest = humanoid.getNormalizedBoneNode('upperChest');

    // Note: VRM0 rotates scene by PI around Y, so local +X is viewer's left (-X in screen).
    const worldSignX = this.isVrm0 ? -1 : 1;
    const physScale = clamp(tuning.physicsStrength ?? 1.25, 0, 2.5);
    const motionScale = 0.65 + 0.45 * Math.min(physScale, 1.6);

    const swayX = (physicsFrame?.bodySwayX ?? 0) * 0.062 * motionScale + this.smoothed.posX * 0.035;
    const bobY =
      ((physicsFrame?.bodyBobY ?? 0) * 0.024 + (physicsFrame?.verticalBounce ?? 0) * 0.032) *
        motionScale +
      breathWave * 0.24;
    const bodyRoll = (physicsFrame?.bodyRoll ?? 0) * 0.11;

    const rollSign = this.isVrm0 ? 1 : -1;
    const pitchSign = this.isVrm0 ? -1 : 1;

    if (hips) {
      hips.position.set(
        this.restHipsPos.x + swayX * worldSignX,
        this.restHipsPos.y + bobY,
        this.restHipsPos.z,
      );
      hips.rotation.z = lerp(hips.rotation.z, bodyRoll * 0.35 * rollSign, 0.22);
      hips.rotation.y = lerp(hips.rotation.y, (physicsFrame?.bodySwayX ?? 0) * 0.06, 0.2);
    }

    const chestNode = upperChest ?? chest ?? spine;
    if (chestNode) {
      const pitchTarget =
        (breathWave - (physicsFrame?.verticalBounce ?? 0) * 0.05) * pitchSign +
        this.smoothed.headX * 0.14;
      chestNode.rotation.x = lerp(chestNode.rotation.x, pitchTarget, 0.22);
    }
    if (chest && upperChest) {
      chest.rotation.z = lerp(chest.rotation.z, bodyRoll * 0.45 * rollSign, 0.2);
    }
  }

  /**
   * Copy MediaPipe landmarks into a reusable aspect-corrected scratch array
   * so Kalidokit solves accurate 4:3 geometry without mutating `landmarksRef`.
   */
  private solveKalidokitFace(landmarks: Landmark[]) {
    const n = landmarks.length;
    while (this.landmarkScratch.length < n) {
      this.landmarkScratch.push({ x: 0, y: 0, z: 0 });
    }
    if (this.landmarkScratch.length > n) {
      this.landmarkScratch.length = n;
    }
    for (let i = 0; i < n; i++) {
      const src = landmarks[i]!;
      const dst = this.landmarkScratch[i]!;
      dst.x = src.x;
      dst.y = src.y;
      dst.z = src.z;
    }
    return Face.solve(this.landmarkScratch, {
      runtime: 'mediapipe',
      imageSize: { width: 640, height: 480 },
      smoothBlink: true,
    });
  }

  /**
   * Blend live MediaPipe Pose + Hand tracking (arms, shoulders, wrists, fingers, and
   * subtle spine lean) cleanly over the idle breathing posture.
   */
  private applyUpperBodyTracking(
    bodyFrame: BodyTrackingFrame | null | undefined,
    tuning: TrackingTuning,
    physicsFrame?: VtuberPhysicsFrame,
    nowPerf = 0,
  ): void {
    const humanoid = this.vrm?.humanoid;
    if (!humanoid) return;

    const enabled = tuning.bodyTracking !== false;
    const fresh = Boolean(
      enabled && bodyFrame && nowPerf - bodyFrame.timestampMs < 650,
    );
    const solved = fresh && bodyFrame ? solveUpperBody(bodyFrame) : null;

    const smoothFactor = clamp(tuning.smoothing, 0, 0.92);
    const armAlpha = clamp(1 - smoothFactor * 0.68, 0.16, 0.55);
    const fingerAlpha = clamp(1 - smoothFactor * 0.5, 0.25, 0.65);

    const targetLeftW = solved && solved.leftArm.confidence > 0.3 ? 1 : 0;
    const targetRightW = solved && solved.rightArm.confidence > 0.3 ? 1 : 0;
    const targetLeftFingerW = solved?.leftFingers ? 1 : 0;
    const targetRightFingerW = solved?.rightFingers ? 1 : 0;

    this.leftArmWeight = lerp(this.leftArmWeight, targetLeftW, targetLeftW > this.leftArmWeight ? 0.28 : 0.12);
    this.rightArmWeight = lerp(this.rightArmWeight, targetRightW, targetRightW > this.rightArmWeight ? 0.28 : 0.12);
    this.leftFingersWeight = lerp(
      this.leftFingersWeight,
      targetLeftFingerW,
      targetLeftFingerW > this.leftFingersWeight ? 0.32 : 0.14,
    );
    this.rightFingersWeight = lerp(
      this.rightFingersWeight,
      targetRightFingerW,
      targetRightFingerW > this.rightFingersWeight ? 0.32 : 0.14,
    );

    if (
      this.leftArmWeight < 0.005 &&
      this.rightArmWeight < 0.005 &&
      this.leftFingersWeight < 0.005 &&
      this.rightFingersWeight < 0.005
    ) {
      return;
    }

    const armSign = this.isVrm0 ? 1 : -1;
    const lerpEuler = (dst: Euler3, src: Euler3, alpha: number) => {
      dst.x = lerp(dst.x, src.x, alpha);
      dst.y = lerp(dst.y, src.y, alpha);
      dst.z = lerp(dst.z, src.z, alpha);
    };

    if (solved) {
      if (solved.leftArm.confidence > 0.3) {
        lerpEuler(this.smoothedArm.leftShoulder, solved.leftArm.shoulder, armAlpha);
        lerpEuler(this.smoothedArm.leftUpperArm, solved.leftArm.upperArm, armAlpha);
        lerpEuler(this.smoothedArm.leftLowerArm, solved.leftArm.lowerArm, armAlpha);
        lerpEuler(this.smoothedArm.leftHand, solved.leftArm.hand, armAlpha);
      }
      if (solved.rightArm.confidence > 0.3) {
        lerpEuler(this.smoothedArm.rightShoulder, solved.rightArm.shoulder, armAlpha);
        lerpEuler(this.smoothedArm.rightUpperArm, solved.rightArm.upperArm, armAlpha);
        lerpEuler(this.smoothedArm.rightLowerArm, solved.rightArm.lowerArm, armAlpha);
        lerpEuler(this.smoothedArm.rightHand, solved.rightArm.hand, armAlpha);
      }
      if (solved.spine) {
        lerpEuler(this.smoothedArm.spine, solved.spine, armAlpha * 0.5);
      }
    }

    const blendBone = (
      boneName: Parameters<typeof humanoid.getNormalizedBoneNode>[0],
      rot: Euler3,
      weight: number,
    ) => {
      if (weight < 0.005) return;
      const bone = humanoid.getNormalizedBoneNode(boneName);
      if (!bone) return;
      // Rotating vrm.scene by PI around Y flips X and Z bone axes between VRM 0.x and VRM 1.0,
      // while Y rotation remains identical in both conventions.
      bone.rotation.x = lerp(bone.rotation.x, rot.x * armSign, weight);
      bone.rotation.y = lerp(bone.rotation.y, rot.y, weight);
      bone.rotation.z = lerp(bone.rotation.z, rot.z * armSign, weight);
    };

    // Avatar Left Arm
    if (this.leftArmWeight >= 0.005) {
      blendBone('leftShoulder', this.smoothedArm.leftShoulder, this.leftArmWeight);
      blendBone('leftUpperArm', this.smoothedArm.leftUpperArm, this.leftArmWeight);
      blendBone('leftLowerArm', this.smoothedArm.leftLowerArm, this.leftArmWeight);
      blendBone('leftHand', this.smoothedArm.leftHand, this.leftArmWeight);
    }

    // Avatar Right Arm (yield smoothly to explicit manual [7] Wave emote if triggered)
    const waveAmt = physicsFrame?.motion.waveAmount ?? 0;
    const effectiveRightW = this.rightArmWeight * (1 - waveAmt);
    if (effectiveRightW >= 0.005) {
      blendBone('rightShoulder', this.smoothedArm.rightShoulder, effectiveRightW);
      blendBone('rightUpperArm', this.smoothedArm.rightUpperArm, effectiveRightW);
      blendBone('rightLowerArm', this.smoothedArm.rightLowerArm, effectiveRightW);
      blendBone('rightHand', this.smoothedArm.rightHand, effectiveRightW);
    }

    // Subtle upper-spine counter-lean when reaching with arms
    const spineW = Math.max(this.leftArmWeight, effectiveRightW) * 0.35;
    if (spineW >= 0.01) {
      const spine = humanoid.getNormalizedBoneNode('spine');
      if (spine) {
        spine.rotation.y = lerp(spine.rotation.y, this.smoothedArm.spine.y, spineW);
        spine.rotation.z = lerp(spine.rotation.z, this.smoothedArm.spine.z * armSign, spineW);
      }
    }

    // Live 5-finger articulation from MediaPipe HandLandmarker + Kalidokit.Hand
    const applySideFingers = (
      sidePrefix: 'left' | 'right',
      fingerRig: NonNullable<ReturnType<typeof solveUpperBody>>['leftFingers'],
      weight: number,
    ) => {
      if (weight < 0.005) return;
      for (const suffix of FINGER_BONE_SUFFIXES) {
        const boneKey = `${sidePrefix}${suffix}` as Parameters<
          typeof humanoid.getNormalizedBoneNode
        >[0];
        const target = fingerRig?.[suffix];
        let prev = this.smoothedFingers.get(boneKey);
        if (!prev) {
          prev = { x: 0, y: 0, z: 0 };
          this.smoothedFingers.set(boneKey, prev);
        }
        if (target) {
          lerpEuler(prev, target, fingerAlpha);
        }
        blendBone(boneKey, prev, weight);
      }
    };

    applySideFingers('left', solved?.leftFingers ?? null, this.leftFingersWeight);
    applySideFingers('right', solved?.rightFingers ?? null, this.rightFingersWeight * (1 - waveAmt));
  }

  render(
    landmarks: Landmark[] | null,
    expression?: ExpressionState,
    tuning: TrackingTuning = DEFAULT_TRACKING_TUNING,
    audioMouth = 0,
    standbyPose?: PoseData | null,
    physicsFrame?: VtuberPhysicsFrame,
    bodyFrame?: BodyTrackingFrame | null,
  ): boolean {
    if (!this.ready || !this.vrm || !this.renderer) return false;
    const nowPerf =
      typeof performance !== 'undefined' ? performance.now() : this.lastRenderMs + 16.67;
    const rawDelta = (nowPerf - this.lastRenderMs) / 1000;
    this.lastRenderMs = nowPerf;
    const delta = clamp(Number.isFinite(rawDelta) && rawDelta > 0 ? rawDelta : 0.016, 0.001, 0.1);
    this.elapsedSec += delta;
    const nowMs = this.elapsedSec * 1000;
    const autoBlinkVal = tuning.autoBlink ? sampleAutoBlink(nowMs, this.blinkState) : 0;

    if (landmarks && landmarks.length > 0) {
      try {
        const riggedFace = this.solveKalidokitFace(landmarks);
        if (riggedFace) {
          this.applyFace(
            riggedFace,
            expression,
            tuning,
            audioMouth,
            autoBlinkVal,
            physicsFrame,
          );
        }
      } catch (err) {
        console.warn('VRM: could not solve face pose, holding last pose', err);
      }
    } else {
      this.applyIdleAndManual(
        expression,
        tuning,
        audioMouth,
        autoBlinkVal,
        standbyPose,
        physicsFrame,
      );
    }

    const breathWave = tuning.idleBreathing
      ? (physicsFrame ? physicsFrame.chestBreath * 0.056 : Math.sin(this.elapsedSec * 2.1) * 0.05)
      : 0;
    this.applyBodyKinematics(breathWave, tuning, physicsFrame);
    this.applyNaturalPosture(breathWave, physicsFrame);
    this.springStepCounter = (this.springStepCounter + 1) % this.springBoneStride;
    this.accumulatedVrmDelta += delta;
    if (this.springStepCounter === 0) {
      this.updateSpringBonePhysics(tuning, physicsFrame);
      this.updateAccessoryPhysics(physicsFrame);
      this.vrm.update(Math.min(this.accumulatedVrmDelta, 0.1));
      this.accumulatedVrmDelta = 0;
    } else {
      this.vrm.expressionManager?.update();
      this.vrm.humanoid?.update();
      this.vrm.lookAt?.update(delta);
    }
    this.applyUpperBodyTracking(bodyFrame, tuning, physicsFrame, nowPerf);
    this.updateSpringBonePhysics(tuning, physicsFrame);
    this.updateAccessoryPhysics(physicsFrame);
    this.vrm.update(delta);
    this.renderer.render(this.scene, this.camera);
    return true;
  }

  private applyIdleAndManual(
    expression: ExpressionState | undefined,
    tuning: TrackingTuning,
    audioMouth: number,
    autoBlinkVal: number,
    standbyPose?: PoseData | null,
    physicsFrame?: VtuberPhysicsFrame,
  ): void {
    const em = this.vrm?.expressionManager;
    if (!em) return;
    const smileBoost = physicsFrame?.motion.smileBoost ?? 0;
    const effectiveSmile = Math.max(expression?.eyeSmile ?? 0, smileBoost * 0.7);
    const smileActive = effectiveSmile > 0.55;
    const blinkVal = standbyPose
      ? Math.max(standbyPose.eyeLHTemp, standbyPose.eyeRHTemp, autoBlinkVal)
      : autoBlinkVal;
    const blinkAmt = smileActive ? 0 : clamp01(blinkVal);
    if (em.getExpression('blinkLeft') || em.getExpression('blinkRight')) {
      em.setValue('blinkLeft', blinkAmt);
      em.setValue('blinkRight', blinkAmt);
    } else if (em.getExpression('blink')) {
      em.setValue('blink', blinkAmt);
    }

    // Expressive multi-viseme audio lip-sync even when webcam tracking is standby
    const mouthLevel = clamp01(Math.max(audioMouth, expression?.mouthOpen ?? 0));
    this.smoothed.aa = mouthLevel;
    const talkCycle = this.elapsedSec * 14;
    em.setValue('aa', mouthLevel);
    em.setValue('oh', clamp01(audioMouth * (0.28 + 0.22 * Math.sin(talkCycle))));
    em.setValue('ih', clamp01(audioMouth * (0.18 + 0.18 * Math.cos(talkCycle * 1.3))));
    em.setValue('ou', clamp01(audioMouth * Math.max(0, Math.sin(talkCycle * 0.7)) * 0.16));
    em.setValue('ee', 0);

    this.applyManualExpressions(expression, audioMouth, physicsFrame);

    if (this.vrm?.humanoid) {
      const head = this.vrm.humanoid.getNormalizedBoneNode('head');
      const neck = this.vrm.humanoid.getNormalizedBoneNode('neck');
      const spine = this.vrm.humanoid.getNormalizedBoneNode('spine');

      let targetPitch = 0;
      let targetYaw = 0;
      let targetRoll = 0;
      let gazeX = 0;
      let gazeY = 0;

      if (standbyPose) {
        const pitchSign = this.isVrm0 ? -1 : 1;
        const rollSign = this.isVrm0 ? 1 : -1;
        targetPitch = standbyPose.xAngle * pitchSign;
        targetYaw = standbyPose.yAngle;
        targetRoll = standbyPose.zAngle * rollSign;
        gazeX = standbyPose.eyeXRatio * 0.65;
        gazeY = -standbyPose.eyeYRatio * 0.55;
        this.smoothed.posX = lerp(this.smoothed.posX, standbyPose.headX * 0.4, 0.14);
        this.smoothed.posY = lerp(this.smoothed.posY, -standbyPose.headY * 0.3, 0.14);
      } else if (tuning.idleBreathing) {
        const talkNod = audioMouth * 0.075 * Math.sin(this.elapsedSec * 7.5);
        targetYaw = Math.sin(this.elapsedSec * 0.72) * 0.11;
        targetRoll = Math.sin(this.elapsedSec * 0.95) * 0.065;
        targetPitch = Math.sin(this.elapsedSec * 0.58) * 0.045 - talkNod;
        gazeX = Math.sin(this.elapsedSec * 0.45) * 0.28;
        gazeY = Math.sin(this.elapsedSec * 0.33) * 0.12;
      }

      this.smoothed.headX = lerp(this.smoothed.headX, targetPitch, 0.16);
      this.smoothed.headY = lerp(this.smoothed.headY, targetYaw, 0.16);
      this.smoothed.headZ = lerp(this.smoothed.headZ, targetRoll, 0.16);

      if (head) {
        const share = neck ? 0.68 : 1.0;
        head.rotation.set(
          this.smoothed.headX * share,
          this.smoothed.headY * share,
          this.smoothed.headZ * share,
        );
      }
      if (neck) {
        neck.rotation.set(
          this.smoothed.headX * 0.32,
          this.smoothed.headY * 0.32,
          this.smoothed.headZ * 0.32,
        );
      }
      if (spine) {
        spine.rotation.y = lerp(spine.rotation.y, this.smoothed.headY * 0.22, 0.16);
        spine.rotation.z = lerp(spine.rotation.z, this.smoothed.headZ * 0.18, 0.16);
      }

      this.smoothed.pupilX = lerp(this.smoothed.pupilX, gazeX, 0.22);
      this.smoothed.pupilY = lerp(this.smoothed.pupilY, gazeY, 0.22);
      this.lookAtTarget.position.set(
        this.baseCenter.x + this.smoothed.pupilX * 1.15,
        this.baseCenter.y + 0.05 + this.smoothed.pupilY * 0.85,
        this.baseCenter.z + 2.2,
      );
    }
  }

  private applyManualExpressions(
    expression: ExpressionState | undefined,
    audioMouth = 0,
    physicsFrame?: VtuberPhysicsFrame,
  ): void {
    const em = this.vrm?.expressionManager;
    if (!em) return;
    const smileBoost = physicsFrame?.motion.smileBoost ?? 0;
    const browBoost = physicsFrame?.motion.browBoost ?? 0;
    const smile = Math.max(
      clamp01(expression?.eyeSmile ?? 0),
      clamp01((expression?.cheekPuff ?? 0) * 0.45),
      clamp01(smileBoost),
    );
    em.setValue('happy', smile);
    em.setValue(
      'surprised',
      smile > 0.55
        ? 0
        : clamp01(
            Math.max(
              (expression?.eyebrowRaise ?? 0) * 0.75,
              this.smoothed.brow * 0.55,
              browBoost * 0.65,
            ),
          ),
    );
    em.setValue('angry', clamp01(expression?.angry ?? 0));
    em.setValue('sad', clamp01(expression?.sad ?? 0));
    em.setValue('relaxed', clamp01(expression?.relaxed ?? 0));
    em.setValue(
      'aa',
      Math.max(clamp01(this.smoothed.aa), clamp01(expression?.mouthOpen ?? 0), clamp01(audioMouth)),
    );
  }

  private applyFace(
    riggedFace: NonNullable<ReturnType<typeof Face.solve>>,
    expression: ExpressionState | undefined,
    tuning: TrackingTuning,
    audioMouth: number,
    autoBlinkVal: number,
    physicsFrame?: VtuberPhysicsFrame,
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

    // Kalidokit Face.solve outputs VRM 0.x bone Eulers; VRM 1.0 flips X and Z relative to VRM 0.x.
    const kalidoXZSign = this.isVrm0 ? 1 : -1;
    const pitchSign = this.isVrm0 ? -1 : 1;
    const rollSign = this.isVrm0 ? 1 : -1;
    const motionPitch = (physicsFrame?.motion.headPitch ?? 0) * pitchSign;
    const motionYaw = physicsFrame?.motion.headYaw ?? 0;
    const motionRoll = (physicsFrame?.motion.headRoll ?? 0) * rollSign;

    const targetX = (riggedFace.head.x - calX) * sens * kalidoXZSign + motionPitch;
    const targetY = (riggedFace.head.y - calY) * sens + motionYaw;
    const targetZ = (riggedFace.head.z - calZ) * sens * kalidoXZSign + motionRoll;

    s.headX = lerp(s.headX, targetX, headAlpha);
    s.headY = lerp(s.headY, targetY, headAlpha);
    s.headZ = lerp(s.headZ, targetZ, headAlpha);

    // Track subtle lateral face translation from normalized video coordinates (640x480)
    if (riggedFace.head.position) {
      const normX = clamp((riggedFace.head.position.x / 640 - 0.5) * -2, -1, 1);
      const normY = clamp((riggedFace.head.position.y / 480 - 0.5) * -2, -1, 1);
      s.posX = lerp(s.posX, normX * sens, 0.16);
      s.posY = lerp(s.posY, normY * sens * 0.5, 0.16);
    }

    const headBone = vrm.humanoid?.getNormalizedBoneNode('head');
    const neckBone = vrm.humanoid?.getNormalizedBoneNode('neck');
    const spineBone = vrm.humanoid?.getNormalizedBoneNode('spine');

    if (headBone) {
      const share = neckBone ? 0.66 : 1.0;
      headBone.rotation.set(s.headX * share, s.headY * share, s.headZ * share);
    }
    if (neckBone) {
      neckBone.rotation.set(s.headX * 0.34, s.headY * 0.34, s.headZ * 0.34);
    }
    if (spineBone) {
      spineBone.rotation.y = lerp(spineBone.rotation.y, s.headY * 0.22, 0.18);
      spineBone.rotation.z = lerp(spineBone.rotation.z, s.headZ * 0.18, 0.18);
    }

    if (riggedFace.pupil) {
      s.pupilX = lerp(s.pupilX, riggedFace.pupil.x, 0.35);
      s.pupilY = lerp(s.pupilY, riggedFace.pupil.y, 0.35);
      this.lookAtTarget.position.set(
        this.baseCenter.x + s.pupilX * 1.25,
        this.baseCenter.y + s.pupilY * 0.85,
        this.baseCenter.z + 2.2,
      );
    }

    if (typeof riggedFace.brow === 'number') {
      s.brow = lerp(s.brow, clamp01(riggedFace.brow), 0.25);
    }

    const em = vrm.expressionManager;
    if (em) {
      s.blinkL = lerp(s.blinkL, Math.max(1 - riggedFace.eye.l, autoBlinkVal), blinkAlpha);
      s.blinkR = lerp(s.blinkR, Math.max(1 - riggedFace.eye.r, autoBlinkVal), blinkAlpha);
      const smileBoost = physicsFrame?.motion.smileBoost ?? 0;
      const smileActive = Math.max(expression?.eyeSmile ?? 0, smileBoost * 0.7) > 0.55;
      const blinkLVal = smileActive ? 0 : clamp01(s.blinkL);
      const blinkRVal = smileActive ? 0 : clamp01(s.blinkR);
      if (em.getExpression('blinkLeft') || em.getExpression('blinkRight')) {
        em.setValue('blinkLeft', blinkLVal);
        em.setValue('blinkRight', blinkRVal);
      } else if (em.getExpression('blink')) {
        em.setValue('blink', (blinkLVal + blinkRVal) * 0.5);
      }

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

      this.applyManualExpressions(expression, audioMouth, physicsFrame);
    }
  }

  resize(w: number, h: number): void {
    if (this.canvas.width === w && this.canvas.height === h) return;
    this.canvas.width = w;
    this.canvas.height = h;
    if (!this.renderer) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  setRenderBudget(sizePx: number, springBoneStride: 1 | 2 = 1): void {
    this.springBoneStride = springBoneStride;
    this.resize(sizePx, sizePx);
  }

  destroy(): void {
    this.canvas.removeEventListener('webglcontextlost', this.onContextLostHandler);
    this.canvas.removeEventListener('webglcontextrestored', this.onContextRestoredHandler);
    this.unloadModel();
    this.renderer?.dispose();
    this.renderer = null;
  }
}
