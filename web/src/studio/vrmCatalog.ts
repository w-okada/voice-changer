/**
 * Curated catalog of verified HTTP-200 CORS-enabled open-source 3D VRM anime models
 * served via GitHub Raw CDN with automatic GitHub Contents Raw API (`Accept: application/vnd.github.raw`)
 * mirror fallback and permanent browser Cache API persistence so each model downloads once
 * and switches instantaneously.
 */

export interface BuiltInVrmModel {
  id: string;
  name: string;
  license: string;
  sizeLabel: string;
  vrmVersion: '0.x' | '1.0';
  gender: 'feminine' | 'masculine';
  hairSilhouette: string;
  /** Matched Browser ONNX RVC v2 voice model ID when wearing this VRM directly. */
  defaultOnnxModelId: string;
  /** Matched Live DSP preset ID when wearing this VRM directly. */
  defaultDspPresetId: string;
  /** Recommended pitch transposition in semitones for Neural ONNX. */
  defaultPitch: number;
  url: string;
  fallbackUrl?: string;
}

const RAW_GITHUB_BASE = 'https://raw.githubusercontent.com/madjin/vrm-samples/master';
const API_GITHUB_BASE = 'https://api.github.com/repos/madjin/vrm-samples/contents';
export const VRM_CACHE_NAME = 'kagevox-vrm-models-v1';

const vrmMirrors = (relPath: string) => ({
  url: `${RAW_GITHUB_BASE}/${relPath}`,
  fallbackUrl: `${API_GITHUB_BASE}/${relPath}?ref=master`,
});

const GITHUB_RAW_OR_JSDELIVR_RE =
  /^https:\/\/(?:cdn\.jsdelivr\.net\/gh|raw\.githubusercontent\.com)\/([^/@]+)\/([^/@]+)(?:@([^/]+)|\/([^/]+))\/(.+)$/;

/**
 * Derive a `cdn.jsdelivr.net/gh` mirror URL for any `raw.githubusercontent.com` asset
 * so users avoid GitHub Raw blocks and `api.github.com`'s 60 req/hr unauthenticated limit.
 */
export function buildJsDelivrMirror(url: string): string | null {
  const match = GITHUB_RAW_OR_JSDELIVR_RE.exec(url);
  if (!match || url.startsWith('https://cdn.jsdelivr.net/')) return null;
  const [, owner, repo, jsdelivrRef, rawRef, path] = match;
  if (!owner || !repo || !path) return null;
  const ref = jsdelivrRef || rawRef || 'master';
  return `https://cdn.jsdelivr.net/gh/${owner}/${repo}@${encodeURIComponent(ref)}/${path}`;
}

/**
 * Derive an `api.github.com` raw-media fallback URL for any `raw.githubusercontent.com`
 * or `cdn.jsdelivr.net/gh` asset so corporate proxies or ISPs blocking `raw.githubusercontent.com`
 * still resolve the exact binary cleanly over CORS (`Access-Control-Allow-Origin: *`).
 */
export function buildGithubApiRawFallback(url: string): string | null {
  const match = GITHUB_RAW_OR_JSDELIVR_RE.exec(url);
  if (!match) return null;
  const [, owner, repo, jsdelivrRef, rawRef, path] = match;
  if (!owner || !repo || !path) return null;
  const ref = jsdelivrRef || rawRef || 'master';
  return `https://api.github.com/repos/${owner}/${repo}/contents/${encodeURI(path)}?ref=${encodeURIComponent(ref)}`;
}

/** Attach CORS-safelisted raw media Accept header when fetching via `api.github.com`. */
export function fetchHeadersForUrl(url: string): Record<string, string> | undefined {
  if (url.startsWith('https://api.github.com/')) {
    return { Accept: 'application/vnd.github.raw' };
  }
  return undefined;
}

/** Verify binary GLB/VRM magic header (`"glTF"` = 0x67 0x6C 0x54 0x46) so HTML/JSON error bodies are never cached. */
export function isValidGlbBytes(buffer: ArrayBuffer): boolean {
  if (buffer.byteLength < 4) return false;
  const bytes = new Uint8Array(buffer, 0, 4);
  return bytes[0] === 0x67 && bytes[1] === 0x6c && bytes[2] === 0x54 && bytes[3] === 0x46;
}

export const BUILTIN_VRM_MODELS: readonly BuiltInVrmModel[] = [
  {
    id: 'sendagaya-shino',
    name: 'Sendagaya Shino',
    license: 'CC0',
    sizeLabel: '15 MB',
    vrmVersion: '0.x',
    gender: 'feminine',
    hairSilhouette: 'Long hime-cut hair',
    defaultOnnxModelId: 'TokinaShigure_o',
    defaultDspPresetId: 'yae-miko-dsp',
    defaultPitch: 10,
    ...vrmMirrors('vroid/beta/Sendagaya_Shino.vrm'),
  },
  {
    id: 'sendagaya-shibu',
    name: 'Sendagaya Shibu',
    license: 'CC0',
    sizeLabel: '17 MB',
    vrmVersion: '0.x',
    gender: 'feminine',
    hairSilhouette: 'Sleek chin-length bob',
    defaultOnnxModelId: 'KikotoKurage_o',
    defaultDspPresetId: 'mikasa-dsp',
    defaultPitch: 8,
    ...vrmMirrors('vroid/beta/Sendagaya_Shibu.vrm'),
  },
  {
    id: 'victoria-rubin',
    name: 'Victoria Rubin',
    license: 'CC0',
    sizeLabel: '15 MB',
    vrmVersion: '0.x',
    gender: 'feminine',
    hairSilhouette: 'Side ponytail idol',
    defaultOnnxModelId: 'KikotoMahiro_o',
    defaultDspPresetId: 'maki-dsp',
    defaultPitch: 8,
    ...vrmMirrors('vroid/beta/Victoria_Rubin.vrm'),
  },
  {
    id: 'vivi',
    name: 'Vivi',
    license: 'CC0',
    sizeLabel: '18 MB',
    vrmVersion: '0.x',
    gender: 'feminine',
    hairSilhouette: 'Twin-bun playful anime',
    defaultOnnxModelId: 'Amitaro_o',
    defaultDspPresetId: 'anime-bright',
    defaultPitch: 12,
    ...vrmMirrors('vroid/beta/Vivi.vrm'),
  },
  {
    id: 'vita',
    name: 'Vita',
    license: 'CC0',
    sizeLabel: '14 MB',
    vrmVersion: '0.x',
    gender: 'feminine',
    hairSilhouette: 'Silver cyber heterochromia',
    defaultOnnxModelId: 'KikotoKurage_o',
    defaultDspPresetId: 'cyber-radio',
    defaultPitch: 10,
    ...vrmMirrors('vroid/beta/Vita.vrm'),
  },
  {
    id: 'darkness-shibu',
    name: 'Darkness Shibu',
    license: 'CC0',
    sizeLabel: '20 MB',
    vrmVersion: '0.x',
    gender: 'feminine',
    hairSilhouette: 'Crimson gothic anime',
    defaultOnnxModelId: 'JVNV_F1_o',
    defaultDspPresetId: 'raiden-dsp',
    defaultPitch: 8,
    ...vrmMirrors('vroid/beta/Darkness_Shibu.vrm'),
  },
  {
    id: 'sakurada-fumiriya',
    name: 'Sakurada Fumiriya',
    license: 'CC0',
    sizeLabel: '19 MB',
    vrmVersion: '0.x',
    gender: 'masculine',
    hairSilhouette: 'Spiky anime male',
    defaultOnnxModelId: 'JVNV_M1_o',
    defaultDspPresetId: 'gojo-dsp',
    defaultPitch: 0,
    ...vrmMirrors('vroid/beta/Sakurada_Fumiriya.vrm'),
  },
  {
    id: 'avatar-sample-a',
    name: 'VRoid Sample A',
    license: 'VRoid',
    sizeLabel: '15 MB',
    vrmVersion: '0.x',
    gender: 'feminine',
    hairSilhouette: 'Classic brunette anime',
    defaultOnnxModelId: 'Tsukuyomi-chan_o',
    defaultDspPresetId: 'natural-fem',
    defaultPitch: 10,
    ...vrmMirrors('vroid/stable/AvatarSample_A.vrm'),
  },
  {
    id: 'avatar-sample-b',
    name: 'VRoid Sample B',
    license: 'VRoid',
    sizeLabel: '15 MB',
    vrmVersion: '0.x',
    gender: 'feminine',
    hairSilhouette: 'Twintail cyber idol',
    defaultOnnxModelId: 'Amitaro_o',
    defaultDspPresetId: 'hololive-idol-bright',
    defaultPitch: 12,
    ...vrmMirrors('vroid/stable/AvatarSample_B.vrm'),
  },
  {
    id: 'avatar-sample-c',
    name: 'VRoid Sample C',
    license: 'VRoid',
    sizeLabel: '13 MB',
    vrmVersion: '0.x',
    gender: 'masculine',
    hairSilhouette: 'Dark high-collar male',
    defaultOnnxModelId: 'JVNV_M1_o',
    defaultDspPresetId: 'gojo-dsp',
    defaultPitch: 0,
    ...vrmMirrors('vroid/stable/AvatarSample_C.vrm'),
  },
  {
    id: 'seed-san',
    name: 'Seed-san (VRM 1.0)',
    license: 'VRM 1.0',
    sizeLabel: '11 MB',
    vrmVersion: '1.0',
    gender: 'feminine',
    hairSilhouette: 'Official VRM 1.0 mascot',
    defaultOnnxModelId: 'JVNV_F1_o',
    defaultDspPresetId: 'hololive-genki-host',
    defaultPitch: 10,
    ...vrmMirrors('Seed-san/vrm/Seed-san.vrm'),
  },
];

export function getBuiltInVrmById(id: string): BuiltInVrmModel | undefined {
  return BUILTIN_VRM_MODELS.find((m) => m.id === id);
}

/**
 * Fetch a remote HTTPS `.vrm` binary with Cache API persistence, automatic multi-mirror
 * fallback (`raw.githubusercontent.com` → `api.github.com` raw media → `fallbackUrl`),
 * GLB magic-byte validation, and streaming progress.
 * Caller owns `URL.revokeObjectURL()` on the returned blob URL.
 */
export async function fetchCachedVrmBlobUrl(
  url: string,
  onProgress?: (loadedBytes: number, totalBytes: number | null) => void,
  signal?: AbortSignal,
  fallbackUrl?: string,
): Promise<string> {
  const derivedJsDelivr = buildJsDelivrMirror(url);
  const derivedApiFallback = buildGithubApiRawFallback(url);
  const candidates = Array.from(
    new Set([url, derivedJsDelivr, fallbackUrl, derivedApiFallback].filter((u): u is string => Boolean(u))),
  );

  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(VRM_CACHE_NAME);
      for (const candidate of candidates) {
        const cached = await cache.match(candidate);
        if (!cached) continue;
        const blob = await cached.blob();
        if (blob.size >= 4) {
          const head = await blob.slice(0, 4).arrayBuffer();
          if (isValidGlbBytes(head)) {
            onProgress?.(blob.size, blob.size);
            return URL.createObjectURL(blob);
          }
        }
        await cache.delete(candidate);
      }
    } catch {
      // Cache API unavailable (e.g. private browsing) — continue with network fetch
    }
  }

  let res: Response | null = null;
  let lastErr: unknown = null;
  for (const candidate of candidates) {
    try {
      const attempt = await fetch(candidate, {
        signal,
        headers: fetchHeadersForUrl(candidate),
      });
      if (attempt.ok) {
        res = attempt;
        break;
      }
      lastErr = new Error(`Could not download 3D VRM model (HTTP ${attempt.status})`);
    } catch (err) {
      if (signal?.aborted) throw err;
      lastErr = err;
    }
  }

  if (!res) {
    throw lastErr instanceof Error ? lastErr : new Error('Could not download 3D VRM model');
  }

  const lenHdr = res.headers.get('Content-Length');
  const totalBytes = lenHdr && /^\d+$/.test(lenHdr) ? Number(lenHdr) : null;

  let buffer: ArrayBuffer;
  if (res.body) {
    const reader = res.body.getReader();
    const chunks: Uint8Array[] = [];
    let loaded = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        chunks.push(value);
        loaded += value.byteLength;
        onProgress?.(loaded, totalBytes);
      }
    }
    const merged = new Uint8Array(loaded);
    let offset = 0;
    for (const chunk of chunks) {
      merged.set(chunk, offset);
      offset += chunk.byteLength;
    }
    buffer = merged.buffer;
  } else {
    buffer = await res.arrayBuffer();
    onProgress?.(buffer.byteLength, totalBytes ?? buffer.byteLength);
  }

  if (!isValidGlbBytes(buffer)) {
    throw new Error('Downloaded VRM payload is not a valid glTF/VRM binary');
  }

  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(VRM_CACHE_NAME);
      await cache.put(
        url,
        new Response(buffer.slice(0), {
          headers: { 'Content-Type': 'model/gltf-binary' },
        }),
      );
    } catch {
      // Quota exceeded — in-memory blob below still succeeds for this session
    }
  }

  return URL.createObjectURL(new Blob([buffer], { type: 'model/gltf-binary' }));
}
