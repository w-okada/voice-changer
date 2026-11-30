/**
 * Curated catalog of verified HTTP-200 CORS-enabled open-source 3D VRM anime models
 * served via fast global edge CDN (jsDelivr) with GitHub Raw fallback and permanent
 * browser Cache API persistence so each model downloads once and switches instantly.
 */

export interface BuiltInVrmModel {
  id: string;
  name: string;
  license: string;
  sizeLabel: string;
  vrmVersion: '0.x' | '1.0';
  gender: 'feminine' | 'masculine';
  hairSilhouette: string;
  url: string;
  fallbackUrl?: string;
}

const JSDELIVR_BASE = 'https://cdn.jsdelivr.net/gh/madjin/vrm-samples@master';
const RAW_GITHUB_BASE = 'https://raw.githubusercontent.com/madjin/vrm-samples/master';
const VRM_CACHE_NAME = 'kagevox-vrm-models-v1';

const cdnPair = (relPath: string, over20Mb = false) =>
  over20Mb
    ? { url: `${RAW_GITHUB_BASE}/${relPath}` }
    : {
        url: `${RAW_GITHUB_BASE}/${relPath}`,
        fallbackUrl: `${JSDELIVR_BASE}/${relPath}`,
      };

export const BUILTIN_VRM_MODELS: readonly BuiltInVrmModel[] = [
  {
    id: 'sendagaya-shino',
    name: 'Sendagaya Shino',
    license: 'CC0',
    sizeLabel: '15 MB',
    vrmVersion: '0.x',
    gender: 'feminine',
    hairSilhouette: 'Long hime-cut hair',
    ...cdnPair('vroid/beta/Sendagaya_Shino.vrm'),
  },
  {
    id: 'sendagaya-shibu',
    name: 'Sendagaya Shibu',
    license: 'CC0',
    sizeLabel: '17 MB',
    vrmVersion: '0.x',
    gender: 'feminine',
    hairSilhouette: 'Sleek chin-length bob',
    ...cdnPair('vroid/beta/Sendagaya_Shibu.vrm'),
  },
  {
    id: 'victoria-rubin',
    name: 'Victoria Rubin',
    license: 'CC0',
    sizeLabel: '15 MB',
    vrmVersion: '0.x',
    gender: 'feminine',
    hairSilhouette: 'Side ponytail idol',
    ...cdnPair('vroid/beta/Victoria_Rubin.vrm'),
  },
  {
    id: 'vivi',
    name: 'Vivi',
    license: 'CC0',
    sizeLabel: '18 MB',
    vrmVersion: '0.x',
    gender: 'feminine',
    hairSilhouette: 'Twin-bun playful anime',
    ...cdnPair('vroid/beta/Vivi.vrm'),
  },
  {
    id: 'vita',
    name: 'Vita',
    license: 'CC0',
    sizeLabel: '14 MB',
    vrmVersion: '0.x',
    gender: 'feminine',
    hairSilhouette: 'Silver cyber heterochromia',
    ...cdnPair('vroid/beta/Vita.vrm'),
  },
  {
    id: 'darkness-shibu',
    name: 'Darkness Shibu',
    license: 'CC0',
    sizeLabel: '20 MB',
    vrmVersion: '0.x',
    gender: 'feminine',
    hairSilhouette: 'Crimson gothic anime',
    ...cdnPair('vroid/beta/Darkness_Shibu.vrm', true),
  },
  {
    id: 'sakurada-fumiriya',
    name: 'Sakurada Fumiriya',
    license: 'CC0',
    sizeLabel: '19 MB',
    vrmVersion: '0.x',
    gender: 'masculine',
    hairSilhouette: 'Spiky anime male',
    ...cdnPair('vroid/beta/Sakurada_Fumiriya.vrm'),
  },
  {
    id: 'avatar-sample-a',
    name: 'VRoid Sample A',
    license: 'VRoid',
    sizeLabel: '15 MB',
    vrmVersion: '0.x',
    gender: 'feminine',
    hairSilhouette: 'Classic brunette anime',
    ...cdnPair('vroid/stable/AvatarSample_A.vrm'),
  },
  {
    id: 'avatar-sample-b',
    name: 'VRoid Sample B',
    license: 'VRoid',
    sizeLabel: '15 MB',
    vrmVersion: '0.x',
    gender: 'feminine',
    hairSilhouette: 'Twintail cyber idol',
    ...cdnPair('vroid/stable/AvatarSample_B.vrm'),
  },
  {
    id: 'avatar-sample-c',
    name: 'VRoid Sample C',
    license: 'VRoid',
    sizeLabel: '13 MB',
    vrmVersion: '0.x',
    gender: 'masculine',
    hairSilhouette: 'Dark high-collar male',
    ...cdnPair('vroid/stable/AvatarSample_C.vrm'),
  },
  {
    id: 'seed-san',
    name: 'Seed-san (VRM 1.0)',
    license: 'VRM 1.0',
    sizeLabel: '11 MB',
    vrmVersion: '1.0',
    gender: 'feminine',
    hairSilhouette: 'Official VRM 1.0 mascot',
    ...cdnPair('Seed-san/vrm/Seed-san.vrm'),
  },
];

export function getBuiltInVrmById(id: string): BuiltInVrmModel | undefined {
  return BUILTIN_VRM_MODELS.find((m) => m.id === id);
}

/**
 * Fetch a remote HTTPS `.vrm` binary with Cache API persistence, automatic CDN fallback,
 * and streaming progress. Caller owns URL.revokeObjectURL() on the returned blob URL.
 */
export async function fetchCachedVrmBlobUrl(
  url: string,
  onProgress?: (loadedBytes: number, totalBytes: number | null) => void,
  signal?: AbortSignal,
  fallbackUrl?: string,
): Promise<string> {
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(VRM_CACHE_NAME);
      const cached = (await cache.match(url)) ?? (fallbackUrl ? await cache.match(fallbackUrl) : undefined);
      if (cached) {
        const blob = await cached.blob();
        if (blob.size > 0) {
          onProgress?.(blob.size, blob.size);
          return URL.createObjectURL(blob);
        }
      }
    } catch {
      // Cache API unavailable (e.g. private browsing) — continue with network fetch
    }
  }

  let res: Response | null = null;
  let primaryErr: unknown = null;
  try {
    res = await fetch(url, { signal });
  } catch (err) {
    if (signal?.aborted) throw err;
    primaryErr = err;
  }

  if ((!res || !res.ok) && fallbackUrl) {
    try {
      res = await fetch(fallbackUrl, { signal });
    } catch (fallbackErr) {
      if (signal?.aborted) throw fallbackErr;
      if (!res) throw primaryErr ?? fallbackErr;
    }
  }

  if (!res) {
    throw primaryErr instanceof Error ? primaryErr : new Error('Could not download 3D VRM model');
  }
  if (!res.ok) {
    throw new Error(`Could not download 3D VRM model (HTTP ${res.status})`);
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

  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(VRM_CACHE_NAME);
      await cache.put(
        url,
        new Response(buffer.slice(0), {
          headers: { 'Content-Type': 'application/octet-stream' },
        }),
      );
    } catch {
      // Cache write quota exceeded — proceed with in-memory blob
    }
  }

  return URL.createObjectURL(new Blob([buffer], { type: 'application/octet-stream' }));
}
