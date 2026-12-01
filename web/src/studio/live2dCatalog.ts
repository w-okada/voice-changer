/**
 * VTube Studio / Live2D Cubism Catalog, `.vtube.json` Parser & Bundle Loader.
 *
 * VTube Studio runs on Live2D Cubism (`.model3.json` + `.moc3` + `.physics3.json` +
 * `.exp3.json` + `.vtube.json` + PNG texture atlases). This module provides:
 *  1. Verified official Live2D Cubism sample models served via global edge CDN
 *     with automatic GitHub Raw & GitHub Contents API fallbacks + Cache API storage.
 *  2. Zero-friction local bundle ingestion from VTube Studio `.zip` archives,
 *     multi-file / folder drops (`File[]` / `webkitRelativePath`), or any HTTPS
 *     `.model3.json` URL.
 *  3. Native `.vtube.json` parameter-mapping & expression-hotkey extraction so
 *     models configured for VTube Studio work out of the box with zero manual setup.
 */
import { unzipSync, zipSync } from 'fflate';
import { buildGithubApiRawFallback, fetchHeadersForUrl } from './vrmCatalog';

export const LIVE2D_CACHE_NAME = 'kagevox-live2d-models-v1';

export interface BuiltInLive2DModel {
  id: string;
  name: string;
  archetype: string;
  license: string;
  sizeLabel: string;
  gender: 'feminine' | 'masculine' | 'mascot';
  physicsLabel: string;
  expressionCount: number;
  /** Matched Browser ONNX RVC v2 voice model ID when wearing this Live2D rig directly. */
  defaultOnnxModelId: string;
  /** Matched Live DSP preset ID when wearing this Live2D rig directly. */
  defaultDspPresetId: string;
  /** Recommended pitch transposition in semitones for Neural ONNX. */
  defaultPitch: number;
  url: string;
  fallbackUrl: string;
}

const JSDELIVR_L2D =
  'https://cdn.jsdelivr.net/gh/Live2D/CubismWebSamples@develop/Samples/Resources';
const RAW_L2D =
  'https://raw.githubusercontent.com/Live2D/CubismWebSamples/develop/Samples/Resources';

const l2dMirrors = (dir: string) => ({
  url: `${JSDELIVR_L2D}/${dir}/${dir}.model3.json`,
  fallbackUrl: `${RAW_L2D}/${dir}/${dir}.model3.json`,
});

export const BUILTIN_LIVE2D_MODELS: readonly BuiltInLive2DModel[] = [
  {
    id: 'l2d-camellya',
    name: 'Camellya · 椿 (Bundled)',
    archetype: 'Wuthering Waves · 5 Expressions & Full Physics',
    license: 'Bundled Local',
    sizeLabel: '4.7 MB',
    gender: 'feminine',
    physicsLabel: 'Twin-locks, ribbons & dress chains',
    expressionCount: 5,
    defaultOnnxModelId: 'TokinaShigure_o',
    defaultDspPresetId: 'yae-miko-dsp',
    defaultPitch: 10,
    url: './live2d/models/camellya.zip',
    fallbackUrl: './live2d/models/camellya.zip',
  },
  {
    id: 'l2d-ellen-joe',
    name: 'Ellen Joe · 艾莲 (Bundled)',
    archetype: 'Zenless Zone Zero · Shark Maid & 6 Expressions',
    license: 'Bundled Local',
    sizeLabel: '4.8 MB',
    gender: 'feminine',
    physicsLabel: 'Shark tail, hair & maid outfit physics',
    expressionCount: 6,
    defaultOnnxModelId: 'KikotoKurage_o',
    defaultDspPresetId: 'mikasa-dsp',
    defaultPitch: 8,
    url: './live2d/models/ellen-joe.zip',
    fallbackUrl: './live2d/models/ellen-joe.zip',
  },
  {
    id: 'l2d-changli',
    name: 'Changli · 长离 (Bundled)',
    archetype: 'Wuthering Waves · Coat Toggle & 7 Expressions',
    license: 'Bundled Local',
    sizeLabel: '6.3 MB',
    gender: 'feminine',
    physicsLabel: 'Phoenix hair, sleeves & coat physics',
    expressionCount: 7,
    defaultOnnxModelId: 'JVNV_F1_o',
    defaultDspPresetId: 'raiden-dsp',
    defaultPitch: 8,
    url: './live2d/models/changli.zip',
    fallbackUrl: './live2d/models/changli.zip',
  },
  {
    id: 'l2d-retrynow-miku',
    name: 'Retrynow Miku (Bundled)',
    archetype: 'Hatsune Miku · 36 Expressions & Props',
    license: 'Bundled Local',
    sizeLabel: '7.5 MB',
    gender: 'feminine',
    physicsLabel: 'Twin-tails, poses & 36 toggle expressions',
    expressionCount: 36,
    defaultOnnxModelId: 'Amitaro_o',
    defaultDspPresetId: 'misa-dsp',
    defaultPitch: 12,
    url: './live2d/models/retrynow-miku.zip',
    fallbackUrl: './live2d/models/retrynow-miku.zip',
  },
  {
    id: 'l2d-witch',
    name: 'Witch · 魔女 (Bundled)',
    archetype: 'Gothic Witch · Ghost Toggle & 12 Expressions',
    license: 'Bundled Local',
    sizeLabel: '8.1 MB',
    gender: 'feminine',
    physicsLabel: 'Witch hat, ghost pet & layered dress',
    expressionCount: 12,
    defaultOnnxModelId: 'JVNV_F2_o',
    defaultDspPresetId: 'makima-dsp',
    defaultPitch: 8,
    url: './live2d/models/witch.zip',
    fallbackUrl: './live2d/models/witch.zip',
  },
  {
    id: 'l2d-march-7th',
    name: 'March 7th (Bundled)',
    archetype: 'Honkai: Star Rail · Camera Girl & 8 Expressions',
    license: 'Bundled Local',
    sizeLabel: '3.2 MB',
    gender: 'feminine',
    physicsLabel: 'Pink bob, ribbon & skirt physics',
    expressionCount: 8,
    defaultOnnxModelId: 'Tsukuyomi-chan_o',
    defaultDspPresetId: 'hinata-dsp',
    defaultPitch: 12,
    url: './live2d/models/march-7th.zip',
    fallbackUrl: './live2d/models/march-7th.zip',
  },
  {
    id: 'l2d-ice-girl',
    name: 'Ice Girl (Bundled)',
    archetype: 'Frost Streamer · Crown, Wings, Cat Ears & 20 Expressions',
    license: 'Bundled Local',
    sizeLabel: '2.1 MB',
    gender: 'feminine',
    physicsLabel: 'Twin hair toggles, wings & 20 expressions',
    expressionCount: 20,
    defaultOnnxModelId: 'KikotoMahiro_o',
    defaultDspPresetId: 'power-dsp',
    defaultPitch: 10,
    url: './live2d/models/ice-girl.zip',
    fallbackUrl: './live2d/models/ice-girl.zip',
  },
  {
    id: 'l2d-mao',
    name: 'Mao (VTube Live2D)',
    archetype: 'Arcane Witch · Hat, Wand & 8 Expressions',
    license: 'Live2D Sample',
    sizeLabel: '2.4 MB',
    gender: 'feminine',
    physicsLabel: 'Multi-link hat, twin-locks & wand',
    expressionCount: 8,
    defaultOnnxModelId: 'KikotoMahiro_o',
    defaultDspPresetId: 'power-dsp',
    defaultPitch: 10,
    ...l2dMirrors('Mao'),
  },
  {
    id: 'l2d-hiyori',
    name: 'Hiyori Momose',
    archetype: 'Flagship Schoolgirl · 11 Physics Chains',
    license: 'Live2D Sample',
    sizeLabel: '2.1 MB',
    gender: 'feminine',
    physicsLabel: '11-rig bangs, ribbons, bust & skirt',
    expressionCount: 0,
    defaultOnnxModelId: 'Tsukuyomi-chan_o',
    defaultDspPresetId: 'hinata-dsp',
    defaultPitch: 12,
    ...l2dMirrors('Hiyori'),
  },
  {
    id: 'l2d-haru',
    name: 'Haru Greeter',
    archetype: 'Idol Receptionist · 8 Expressions & Pose',
    license: 'Live2D Sample',
    sizeLabel: '2.6 MB',
    gender: 'feminine',
    physicsLabel: 'Long layered hair & collar ribbon',
    expressionCount: 8,
    defaultOnnxModelId: 'JVNV_F2_o',
    defaultDspPresetId: 'makima-dsp',
    defaultPitch: 8,
    ...l2dMirrors('Haru'),
  },
  {
    id: 'l2d-rice',
    name: 'Rice Shrine',
    archetype: 'Shrine Sorceress · Floating Orbs',
    license: 'Live2D Sample',
    sizeLabel: '2.3 MB',
    gender: 'feminine',
    physicsLabel: 'Floating talismans, sleeves & hair',
    expressionCount: 0,
    defaultOnnxModelId: 'TokinaShigure_o',
    defaultDspPresetId: 'yae-miko-dsp',
    defaultPitch: 10,
    ...l2dMirrors('Rice'),
  },
  {
    id: 'l2d-natori',
    name: 'Natori',
    archetype: 'Royal Butler · 11 Expressions',
    license: 'Live2D Sample',
    sizeLabel: '2.5 MB',
    gender: 'masculine',
    physicsLabel: 'Cape, bangs & vest chains',
    expressionCount: 11,
    defaultOnnxModelId: 'JVNV_M1_o',
    defaultDspPresetId: 'gojo-dsp',
    defaultPitch: 0,
    ...l2dMirrors('Natori'),
  },
  {
    id: 'l2d-ren',
    name: 'Ren',
    archetype: 'Modern Streamer · 5 Expressions',
    license: 'Live2D Sample',
    sizeLabel: '1.9 MB',
    gender: 'masculine',
    physicsLabel: 'Layered bangs, jacket & earrings',
    expressionCount: 5,
    defaultOnnxModelId: 'JVNV_M1_o',
    defaultDspPresetId: 'studio-clean',
    defaultPitch: 0,
    ...l2dMirrors('Ren'),
  },
  {
    id: 'l2d-mark',
    name: 'Mark',
    archetype: 'Casual Male VTuber',
    license: 'Live2D Sample',
    sizeLabel: '1.5 MB',
    gender: 'masculine',
    physicsLabel: 'Hair tuft & hoodie physics',
    expressionCount: 0,
    defaultOnnxModelId: 'JVNV_M2_o',
    defaultDspPresetId: 'deep-baritone',
    defaultPitch: -3,
    ...l2dMirrors('Mark'),
  },
  {
    id: 'l2d-wanko',
    name: 'Wanko',
    archetype: 'Shiba Mascot Pet VTuber',
    license: 'Live2D Sample',
    sizeLabel: '0.9 MB',
    gender: 'mascot',
    physicsLabel: 'Floppy dog ears & tail wag',
    expressionCount: 0,
    defaultOnnxModelId: 'Amitaro_o',
    defaultDspPresetId: 'anime-bright',
    defaultPitch: 12,
    ...l2dMirrors('Wanko'),
  },
];

export function getBuiltInLive2DById(id: string): BuiltInLive2DModel | undefined {
  return BUILTIN_LIVE2D_MODELS.find((m) => m.id === id);
}

/** Verify binary `.moc3` magic header (`"MOC3"` = 0x4D 0x4F 0x43 0x33). */
export function isValidMoc3Bytes(buffer: ArrayBuffer): boolean {
  if (buffer.byteLength < 64) return false;
  const b = new Uint8Array(buffer, 0, 4);
  return b[0] === 0x4d && b[1] === 0x4f && b[2] === 0x43 && b[3] === 0x33;
}

// ---------------------------------------------------------------------------
// JSON Schemas for `.model3.json`, `.physics3.json`, `.pose3.json`, `.exp3.json`, `.vtube.json`
// ---------------------------------------------------------------------------

export interface CubismModel3Json {
  Version?: number;
  FileReferences: {
    Moc: string;
    Textures: string[];
    Physics?: string;
    Pose?: string;
    DisplayInfo?: string;
    Expressions?: Array<{ Name: string; File: string }>;
    Motions?: Record<string, Array<{ File: string; FadeInTime?: number; FadeOutTime?: number }>>;
  };
  Groups?: Array<{
    Target: string;
    Name: string;
    Ids: string[];
  }>;
}

export interface CubismPhysics3Json {
  Version?: number;
  Meta?: {
    Fps?: number;
    EffectiveForces?: {
      Gravity?: { X: number; Y: number };
      Wind?: { X: number; Y: number };
    };
  };
  PhysicsSettings?: Array<{
    Id: string;
    Input: Array<{
      Source: { Target?: string; Id: string };
      Weight: number;
      Type: 'X' | 'Y' | 'Angle';
      Reflect: boolean;
    }>;
    Output: Array<{
      Destination: { Target?: string; Id: string };
      VertexIndex: number;
      Scale: number;
      Weight: number;
      Type: 'X' | 'Y' | 'Angle';
      Reflect: boolean;
    }>;
    Vertices: Array<{
      Position: { X: number; Y: number };
      Mobility: number;
      Delay: number;
      Acceleration: number;
      Radius: number;
    }>;
    Normalization: {
      Position: { Minimum: number; Default: number; Maximum: number };
      Angle: { Minimum: number; Default: number; Maximum: number };
    };
  }>;
}

export interface CubismPose3Json {
  FadeInTime?: number;
  Groups?: Array<Array<{ Id: string; Link?: string[] }>>;
}

export interface CubismExp3Json {
  FadeInTime?: number;
  FadeOutTime?: number;
  Parameters?: Array<{
    Id: string;
    Value: number;
    Blend?: 'Add' | 'Multiply' | 'Overwrite';
  }>;
}

export interface VTubeParameterMapping {
  input: string;
  outputLive2D: string;
  inMin: number;
  inMax: number;
  outMin: number;
  outMax: number;
  smoothing: number;
}

export interface ParsedVTubeConfig {
  name?: string;
  modelFile?: string;
  parameterMappings: VTubeParameterMapping[];
  expressionFiles: Array<{ name: string; file: string }>;
}

/**
 * Parse a VTube Studio `*.vtube.json` configuration file so custom VTube Studio
 * models downloaded from Booth.pm, Nizima, or Steam Workshop retain their custom
 * parameter bindings and expression hotkeys automatically.
 */
export function parseVTubeStudioConfig(raw: unknown): ParsedVTubeConfig | null {
  if (!raw || typeof raw !== 'object') return null;
  const obj = raw as Record<string, unknown>;
  const name = typeof obj.Name === 'string' && obj.Name.trim() ? obj.Name.trim() : undefined;
  const fileRefs =
    obj.FileReferences && typeof obj.FileReferences === 'object'
      ? (obj.FileReferences as Record<string, unknown>)
      : null;
  const modelFile =
    fileRefs && typeof fileRefs.Model === 'string' && fileRefs.Model.trim()
      ? fileRefs.Model.trim()
      : undefined;

  const parameterMappings: VTubeParameterMapping[] = [];
  if (Array.isArray(obj.ParameterSettings)) {
    for (const entry of obj.ParameterSettings) {
      if (!entry || typeof entry !== 'object') continue;
      const p = entry as Record<string, unknown>;
      const input = typeof p.Input === 'string' ? p.Input.trim() : '';
      const outputLive2D = typeof p.OutputLive2D === 'string' ? p.OutputLive2D.trim() : '';
      if (!input || !outputLive2D) continue;
      const inMin = typeof p.InputRangeLower === 'number' ? p.InputRangeLower : -30;
      const inMax = typeof p.InputRangeUpper === 'number' ? p.InputRangeUpper : 30;
      const outMin = typeof p.OutputRangeLower === 'number' ? p.OutputRangeLower : -30;
      const outMax = typeof p.OutputRangeUpper === 'number' ? p.OutputRangeUpper : 30;
      const smoothing = typeof p.Smoothing === 'number' ? p.Smoothing : 15;
      parameterMappings.push({ input, outputLive2D, inMin, inMax, outMin, outMax, smoothing });
    }
  }

  const expressionFiles: Array<{ name: string; file: string }> = [];
  if (Array.isArray(obj.Hotkeys)) {
    for (const hk of obj.Hotkeys) {
      if (!hk || typeof hk !== 'object') continue;
      const h = hk as Record<string, unknown>;
      const action = typeof h.Action === 'string' ? h.Action : '';
      const file = typeof h.File === 'string' ? h.File.trim() : '';
      if (file.toLowerCase().endsWith('.exp3.json') || action === 'ToggleExpression') {
        if (!file) continue;
        const label =
          typeof h.Name === 'string' && h.Name.trim()
            ? h.Name.trim()
            : file.replace(/\.exp3\.json$/i, '').split('/').pop() ?? file;
        expressionFiles.push({ name: label, file });
      }
    }
  }

  return { name, modelFile, parameterMappings, expressionFiles };
}

export interface LoadedLive2DExpression {
  id: string;
  name: string;
  data: CubismExp3Json;
}

export interface LoadedLive2DBundle {
  name: string;
  mocBytes: ArrayBuffer;
  textureBlobs: Blob[];
  physicsJson: CubismPhysics3Json | null;
  poseJson: CubismPose3Json | null;
  expressions: LoadedLive2DExpression[];
  lipSyncParamIds: string[];
  eyeBlinkParamIds: string[];
  vtubeConfig: ParsedVTubeConfig | null;
}

function normalizePath(path: string): string {
  const parts = path.replace(/\\/g, '/').split('/');
  const out: string[] = [];
  for (const seg of parts) {
    if (!seg || seg === '.') continue;
    if (seg === '..') out.pop();
    else out.push(seg);
  }
  return out.join('/');
}

function joinDir(dir: string, rel: string): string {
  if (!dir) return normalizePath(rel);
  return normalizePath(`${dir}/${rel}`);
}

export function resolveRelativeUrl(baseUrl: string, relPath: string): string {
  if (/^https?:\/\//i.test(relPath)) return relPath;
  const qIdx = baseUrl.indexOf('?');
  const query = qIdx >= 0 ? baseUrl.slice(qIdx) : '';
  const cleanBase = qIdx >= 0 ? baseUrl.slice(0, qIdx) : baseUrl;
  try {
    const resolved = new URL(relPath.replace(/\\/g, '/'), cleanBase);
    return `${resolved.origin}${resolved.pathname}${resolved.search || query}`;
  } catch {
    const slashIdx = cleanBase.lastIndexOf('/');
    const dir = slashIdx >= 0 ? cleanBase.slice(0, slashIdx) : cleanBase;
    const cleanedRel = relPath.replace(/\\/g, '/').replace(/^\.\//, '');
    return `${dir}/${cleanedRel}${query}`;
  }
}

async function fetchCachedBytes(urlCandidates: string[], signal?: AbortSignal): Promise<ArrayBuffer> {
  const expanded: string[] = [];
  for (const u of urlCandidates) {
    if (!u) continue;
    expanded.push(u);
    const apiMirror = buildGithubApiRawFallback(u);
    if (apiMirror) expanded.push(apiMirror);
  }
  const unique = Array.from(new Set(expanded));

  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(LIVE2D_CACHE_NAME);
      for (const candidate of unique) {
        const hit = await cache.match(candidate);
        if (hit) {
          const buf = await hit.arrayBuffer();
          if (buf.byteLength > 0) return buf;
        }
      }
    } catch {
      // Cache API unavailable — proceed with network fetch
    }
  }

  let lastErr: unknown = null;
  for (const candidate of unique) {
    try {
      const res = await fetch(candidate, {
        signal,
        headers: fetchHeadersForUrl(candidate),
      });
      if (!res.ok) {
        lastErr = new Error(`HTTP ${res.status} fetching ${candidate}`);
        continue;
      }
      const buf = await res.arrayBuffer();
      if (buf.byteLength === 0) {
        lastErr = new Error(`Empty response from ${candidate}`);
        continue;
      }
      if (typeof caches !== 'undefined' && unique[0]) {
        try {
          const cache = await caches.open(LIVE2D_CACHE_NAME);
          await cache.put(
            unique[0],
            new Response(buf.slice(0), { headers: { 'Content-Type': 'application/octet-stream' } }),
          );
        } catch {
          // Ignore quota errors
        }
      }
      return buf;
    } catch (err) {
      if (signal?.aborted) throw err;
      lastErr = err;
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error('Failed to fetch Live2D asset');
}

function extractGroupIds(model3: CubismModel3Json, groupName: string, defaults: string[]): string[] {
  const found = model3.Groups?.find((g) => g.Name.toLowerCase() === groupName.toLowerCase());
  return found && Array.isArray(found.Ids) && found.Ids.length > 0 ? found.Ids : defaults;
}

function prettifyExpressionName(rawName: string): string {
  return rawName
    .replace(/\.exp3\.json$/i, '')
    .replace(/^exp_0?/i, 'Expr ')
    .replace(/^f0?/i, 'Face ')
    .replace(/[_-]+/g, ' ')
    .trim();
}

/**
 * Load a complete Live2D Cubism `.model3.json` bundle from an HTTPS URL (with
 * automatic CDN / GitHub fallback & Cache API persistence).
 */
export async function loadLive2DBundleFromUrl(
  model3Url: string,
  onProgress?: (stepLabel: string, percent: number) => void,
  signal?: AbortSignal,
  fallbackModel3Url?: string,
  displayName?: string,
): Promise<LoadedLive2DBundle> {
  const primaryBases = [model3Url, fallbackModel3Url].filter((u): u is string => Boolean(u));

  // Bundled or remote VTube Studio `.zip` archive fast path (cached in Cache API)
  if (model3Url.toLowerCase().split('?')[0]!.endsWith('.zip')) {
    onProgress?.('Fetching Live2D archive…', 20);
    const zipBuf = await fetchCachedBytes(primaryBases, signal);
    onProgress?.('Unpacking Live2D rig…', 75);
    const bundle = loadLive2DBundleFromZipBytes(new Uint8Array(zipBuf), displayName);
    onProgress?.('Live2D ready', 100);
    return bundle;
  }

  onProgress?.('Fetching model3.json…', 8);

  const model3Buf = await fetchCachedBytes(primaryBases, signal);
  const model3Text = new TextDecoder().decode(model3Buf);
  const model3 = JSON.parse(model3Text) as CubismModel3Json;
  if (!model3?.FileReferences?.Moc || !Array.isArray(model3?.FileReferences?.Textures)) {
    throw new Error('Invalid Live2D .model3.json: missing Moc or Textures');
  }

  const assetCandidates = (relPath: string) =>
    primaryBases.map((base) => resolveRelativeUrl(base, relPath));

  onProgress?.('Loading .moc3 rig…', 25);
  const mocBytes = await fetchCachedBytes(assetCandidates(model3.FileReferences.Moc), signal);
  if (!isValidMoc3Bytes(mocBytes)) {
    throw new Error('Downloaded .moc3 file is not a valid Live2D Cubism 3/4/5 binary');
  }

  const texPaths = model3.FileReferences.Textures;
  const textureBlobs: Blob[] = [];
  for (let i = 0; i < texPaths.length; i++) {
    const texPath = texPaths[i]!;
    const pct = 35 + Math.round(((i + 1) / Math.max(1, texPaths.length)) * 45);
    onProgress?.(`Loading texture ${i + 1}/${texPaths.length}…`, pct);
    const texBuf = await fetchCachedBytes(assetCandidates(texPath), signal);
    const ext = texPath.toLowerCase().endsWith('.webp') ? 'image/webp' : 'image/png';
    textureBlobs.push(new Blob([texBuf], { type: ext }));
  }

  let physicsJson: CubismPhysics3Json | null = null;
  if (model3.FileReferences.Physics) {
    onProgress?.('Loading physics3.json…', 85);
    try {
      const physBuf = await fetchCachedBytes(assetCandidates(model3.FileReferences.Physics), signal);
      physicsJson = JSON.parse(new TextDecoder().decode(physBuf)) as CubismPhysics3Json;
    } catch {
      physicsJson = null;
    }
  }

  let poseJson: CubismPose3Json | null = null;
  if (model3.FileReferences.Pose) {
    try {
      const poseBuf = await fetchCachedBytes(assetCandidates(model3.FileReferences.Pose), signal);
      poseJson = JSON.parse(new TextDecoder().decode(poseBuf)) as CubismPose3Json;
    } catch {
      poseJson = null;
    }
  }

  const expressions: LoadedLive2DExpression[] = [];
  const rawExps = model3.FileReferences.Expressions ?? [];
  if (rawExps.length > 0) {
    onProgress?.('Loading expressions…', 93);
    await Promise.all(
      rawExps.slice(0, 16).map(async (entry) => {
        try {
          const expBuf = await fetchCachedBytes(assetCandidates(entry.File), signal);
          const data = JSON.parse(new TextDecoder().decode(expBuf)) as CubismExp3Json;
          expressions.push({
            id: entry.Name,
            name: prettifyExpressionName(entry.Name),
            data,
          });
        } catch {
          // Non-fatal optional expression
        }
      }),
    );
    expressions.sort((a, b) => a.id.localeCompare(b.id));
  }

  onProgress?.('Ready', 100);
  const inferredName =
    displayName ??
    model3Url
      .split('?')[0]!
      .split('/')
      .pop()
      ?.replace(/\.model3\.json$/i, '') ??
    'Live2D Model';

  return {
    name: inferredName,
    mocBytes,
    textureBlobs,
    physicsJson,
    poseJson,
    expressions,
    lipSyncParamIds: extractGroupIds(model3, 'LipSync', ['ParamMouthOpenY']),
    eyeBlinkParamIds: extractGroupIds(model3, 'EyeBlink', ['ParamEyeLOpen', 'ParamEyeROpen']),
    vtubeConfig: null,
  };
}

function decodeZipEntryVariants(rawKey: string): string[] {
  const variants = new Set<string>([rawKey]);
  let hasHighByte = false;
  let allByte = true;
  for (let i = 0; i < rawKey.length; i++) {
    const code = rawKey.charCodeAt(i);
    if (code > 0xff) {
      allByte = false;
      break;
    }
    if (code >= 0x80) hasHighByte = true;
  }
  if (!hasHighByte || !allByte) return [rawKey];

  const rawBytes = new Uint8Array(rawKey.length);
  for (let i = 0; i < rawKey.length; i++) {
    rawBytes[i] = rawKey.charCodeAt(i);
  }

  // Prefer valid UTF-8 (tools that omit ZIP UTF-8 flag), then GB18030/GBK (Chinese VTS packs), then Shift-JIS (Japanese Booth packs)
  const preferred: string[] = [];
  for (const enc of ['utf-8', 'gb18030', 'shift_jis'] as const) {
    try {
      const dec = new TextDecoder(enc, { fatal: true }).decode(rawBytes);
      if (dec && !dec.includes('\uFFFD') && !variants.has(dec)) {
        preferred.push(dec);
        variants.add(dec);
      }
    } catch {
      // Encoding mismatch or unavailable in runtime — try next
    }
  }
  return [...preferred, rawKey];
}

/**
 * Load a VTube Studio / Live2D Cubism `.zip` archive completely offline in-browser.
 * Automatically locates `*.vtube.json` and `*.model3.json` anywhere in the archive,
 * including non-UTF8 Windows GBK/GB18030 and Shift-JIS ZIP filenames.
 */
export function loadLive2DBundleFromZipBytes(
  zipBytes: Uint8Array,
  fallbackName = 'Custom VTube Model',
): LoadedLive2DBundle {
  const entries = unzipSync(zipBytes);
  const fileMap = new Map<string, Uint8Array>();
  const aliasMap = new Map<string, Uint8Array>();
  const lowerIndex = new Map<string, string>();

  for (const [rawKey, data] of Object.entries(entries)) {
    const decodedList = decodeZipEntryVariants(rawKey);
    const primary = normalizePath(decodedList[0] ?? rawKey);
    if (!primary || primary.endsWith('/') || primary.includes('__MACOSX/') || data.byteLength === 0) {
      continue;
    }
    fileMap.set(primary, data);
    for (const variant of decodedList) {
      const clean = normalizePath(variant);
      if (!clean || clean.endsWith('/')) continue;
      aliasMap.set(clean, data);
      if (!lowerIndex.has(clean.toLowerCase())) {
        lowerIndex.set(clean.toLowerCase(), clean);
      }
    }
  }

  const lookupFile = (baseDir: string, relPath: string): Uint8Array | null => {
    const joined = joinDir(baseDir, relPath);
    const exact = aliasMap.get(joined) ?? aliasMap.get(lowerIndex.get(joined.toLowerCase()) ?? '');
    if (exact) return exact;
    // Fallback 1: match by relative suffix (handles different root folder nesting)
    const suffix = normalizePath(relPath).toLowerCase();
    for (const [k, v] of aliasMap.entries()) {
      if (k.toLowerCase().endsWith(`/${suffix}`) || k.toLowerCase() === suffix) {
        return v;
      }
    }
    // Fallback 2: match by basename within the same model directory (handles exotic legacy ZIP codepages)
    const baseName = suffix.split('/').pop() ?? '';
    if (baseName) {
      const dirPrefix = baseDir ? `${baseDir.toLowerCase()}/` : '';
      for (const [k, v] of fileMap.entries()) {
        const kl = k.toLowerCase();
        if ((!dirPrefix || kl.startsWith(dirPrefix)) && (kl.endsWith(`/${baseName}`) || kl === baseName)) {
          return v;
        }
      }
      if (baseName.endsWith('.moc3')) {
        for (const [k, v] of fileMap.entries()) {
          const kl = k.toLowerCase();
          if ((!dirPrefix || kl.startsWith(dirPrefix)) && kl.endsWith('.moc3')) {
            return v;
          }
        }
      }
    }
    return null;
  };

  const decodeJson = <T>(bytes: Uint8Array | null): T | null => {
    if (!bytes) return null;
    try {
      const text = new TextDecoder().decode(bytes).replace(/^\uFEFF/, '');
      return JSON.parse(text) as T;
    } catch {
      return null;
    }
  };

  // 1. Discover optional *.vtube.json first
  let vtubeConfig: ParsedVTubeConfig | null = null;
  let vtubeDir = '';
  for (const [path, bytes] of fileMap.entries()) {
    if (path.toLowerCase().endsWith('.vtube.json')) {
      vtubeConfig = parseVTubeStudioConfig(decodeJson<unknown>(bytes));
      const idx = path.lastIndexOf('/');
      vtubeDir = idx >= 0 ? path.slice(0, idx) : '';
      break;
    }
  }

  // 2. Discover *.model3.json (preferring FileReferences.Model from .vtube.json when present)
  let model3Path: string | null = null;
  if (vtubeConfig?.modelFile) {
    const candidate = joinDir(vtubeDir, vtubeConfig.modelFile);
    const matched = lowerIndex.get(candidate.toLowerCase());
    if (matched) model3Path = matched;
  }
  if (!model3Path) {
    for (const path of fileMap.keys()) {
      if (path.toLowerCase().endsWith('.model3.json')) {
        model3Path = path;
        break;
      }
    }
  }
  if (!model3Path) {
    const hasLegacyCubism2 = Array.from(fileMap.keys()).some(
      (p) => p.toLowerCase().endsWith('.model.json') || p.toLowerCase().endsWith('.moc'),
    );
    if (hasLegacyCubism2) {
      throw new Error(
        'This archive is an older Cubism 2.1 (.moc / .model.json) model. Please use a VTube Studio Cubism 3/4/5 (.model3.json + .moc3) model.',
      );
    }
    throw new Error('No .model3.json file found inside this VTube Studio archive.');
  }

  const slashIdx = model3Path.lastIndexOf('/');
  const modelDir = slashIdx >= 0 ? model3Path.slice(0, slashIdx) : '';
  const model3 = decodeJson<CubismModel3Json>(
    fileMap.get(model3Path) ?? aliasMap.get(model3Path) ?? null,
  );
  if (!model3?.FileReferences?.Moc || !Array.isArray(model3?.FileReferences?.Textures)) {
    throw new Error(`Invalid ${model3Path}: missing Moc or Textures references.`);
  }

  const mocUint8 = lookupFile(modelDir, model3.FileReferences.Moc);
  if (!mocUint8) {
    throw new Error(`Missing Live2D rig binary "${model3.FileReferences.Moc}" in archive.`);
  }
  const mocBytes = mocUint8.buffer.slice(
    mocUint8.byteOffset,
    mocUint8.byteOffset + mocUint8.byteLength,
  ) as ArrayBuffer;
  if (!isValidMoc3Bytes(mocBytes)) {
    throw new Error(`"${model3.FileReferences.Moc}" is not a valid Live2D .moc3 binary.`);
  }

  const textureBlobs: Blob[] = [];
  for (const texRel of model3.FileReferences.Textures) {
    const texBytes = lookupFile(modelDir, texRel);
    if (!texBytes) {
      throw new Error(`Missing texture "${texRel}" in VTube Studio archive.`);
    }
    const copy = new Uint8Array(texBytes.byteLength);
    copy.set(texBytes);
    const mime = texRel.toLowerCase().endsWith('.webp')
      ? 'image/webp'
      : texRel.toLowerCase().endsWith('.jpg') || texRel.toLowerCase().endsWith('.jpeg')
        ? 'image/jpeg'
        : 'image/png';
    textureBlobs.push(new Blob([copy], { type: mime }));
  }

  const physicsJson = model3.FileReferences.Physics
    ? decodeJson<CubismPhysics3Json>(lookupFile(modelDir, model3.FileReferences.Physics))
    : null;
  const poseJson = model3.FileReferences.Pose
    ? decodeJson<CubismPose3Json>(lookupFile(modelDir, model3.FileReferences.Pose))
    : null;

  // Merge expressions from both model3.json and .vtube.json Hotkeys!
  const expressions: LoadedLive2DExpression[] = [];
  const seenExpFiles = new Set<string>();
  const expEntries: Array<{ id: string; name: string; file: string }> = [];

  for (const e of model3.FileReferences.Expressions ?? []) {
    expEntries.push({ id: e.Name, name: prettifyExpressionName(e.Name), file: e.File });
  }
  for (const hk of vtubeConfig?.expressionFiles ?? []) {
    expEntries.push({ id: hk.name, name: prettifyExpressionName(hk.name), file: hk.file });
  }
  // Also auto-discover any standalone *.exp3.json files in the model folder (common in Booth VTube Studio packs!)
  for (const path of fileMap.keys()) {
    if (path.toLowerCase().endsWith('.exp3.json')) {
      const rel = modelDir && path.startsWith(`${modelDir}/`) ? path.slice(modelDir.length + 1) : path;
      const base = path.split('/').pop()!.replace(/\.exp3\.json$/i, '');
      expEntries.push({ id: base, name: prettifyExpressionName(base), file: rel });
    }
  }

  for (const entry of expEntries) {
    const resolvedKey = joinDir(modelDir, entry.file).toLowerCase();
    const baseKey = (normalizePath(entry.file).split('/').pop() ?? '').toLowerCase();
    if (seenExpFiles.has(resolvedKey) || (baseKey && seenExpFiles.has(baseKey))) continue;
    seenExpFiles.add(resolvedKey);
    if (baseKey) seenExpFiles.add(baseKey);
    const expData = decodeJson<CubismExp3Json>(lookupFile(modelDir, entry.file));
    if (expData?.Parameters) {
      expressions.push({ id: entry.id, name: entry.name, data: expData });
    }
    if (expressions.length >= 48) break;
  }

  const cleanFallback = fallbackName.replace(/\.(zip|vtube\.json|model3\.json)$/i, '').trim();
  const modelBaseName = model3Path.split('/').pop()!.replace(/\.model3\.json$/i, '');
  const finalName = vtubeConfig?.name || cleanFallback || modelBaseName || 'VTube Studio Model';

  return {
    name: finalName,
    mocBytes,
    textureBlobs,
    physicsJson,
    poseJson,
    expressions,
    lipSyncParamIds: extractGroupIds(model3, 'LipSync', ['ParamMouthOpenY']),
    eyeBlinkParamIds: extractGroupIds(model3, 'EyeBlink', ['ParamEyeLOpen', 'ParamEyeROpen']),
    vtubeConfig,
  };
}

/**
 * Pack a dropped folder / multi-file `File[]` list into a single `.zip` Uint8Array
 * so folder uploads share the exact same loader & IndexedDB persistence path as `.zip` files.
 */
export async function packFileListToLive2DZip(
  files: Array<{ path: string; file: File }>,
): Promise<Uint8Array> {
  const entries: Record<string, Uint8Array> = {};
  for (const { path, file } of files) {
    const clean = normalizePath(path || file.name);
    if (!clean) continue;
    const buf = await file.arrayBuffer();
    entries[clean] = new Uint8Array(buf);
  }
  // Level 0 (store) keeps PNG/moc3 packing instantaneous (~15ms) with zero CPU lag
  return zipSync(entries, { level: 0 });
}

interface FsEntryLike {
  isFile: boolean;
  isDirectory: boolean;
  name: string;
  fullPath?: string;
  file?: (success: (f: File) => void, error?: (err: unknown) => void) => void;
  createReader?: () => {
    readEntries: (success: (entries: FsEntryLike[]) => void, error?: (err: unknown) => void) => void;
  };
}

async function readFsEntryRecursive(
  entry: FsEntryLike,
  prefix = '',
): Promise<Array<{ path: string; file: File }>> {
  const currentPath = prefix ? `${prefix}/${entry.name}` : entry.name;
  if (entry.isFile && entry.file) {
    const file = await new Promise<File | null>((resolve) => {
      entry.file!((f) => resolve(f), () => resolve(null));
    });
    return file ? [{ path: currentPath, file }] : [];
  }
  if (entry.isDirectory && entry.createReader) {
    const reader = entry.createReader();
    const children: FsEntryLike[] = [];
    while (true) {
      const batch = await new Promise<FsEntryLike[]>((resolve) => {
        reader.readEntries((list) => resolve(list), () => resolve([]));
      });
      if (batch.length === 0) break;
      children.push(...batch);
    }
    const nested = await Promise.all(children.map((c) => readFsEntryRecursive(c, currentPath)));
    return nested.flat();
  }
  return [];
}

/**
 * Capture dropped files OR entire VTube Studio model directories synchronously from
 * a `DataTransfer` object and resolve all nested files with their relative paths.
 */
export function captureDroppedTransfer(
  dt: DataTransfer,
): () => Promise<Array<{ path: string; file: File }>> {
  const rootEntries: FsEntryLike[] = [];
  if (dt.items && dt.items.length > 0) {
    for (let i = 0; i < dt.items.length; i++) {
      const item = dt.items[i] as DataTransferItem & {
        webkitGetAsEntry?: () => FsEntryLike | null;
      };
      const entry = item?.webkitGetAsEntry?.();
      if (entry) rootEntries.push(entry);
    }
  }
  const fallbackFiles = Array.from(dt.files ?? []);

  return async () => {
    if (rootEntries.some((e) => e.isDirectory)) {
      const nested = await Promise.all(rootEntries.map((e) => readFsEntryRecursive(e, '')));
      return nested.flat();
    }
    return fallbackFiles.map((f) => ({
      path: (f as File & { webkitRelativePath?: string }).webkitRelativePath || f.name,
      file: f,
    }));
  };
}
