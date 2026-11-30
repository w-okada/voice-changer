/**
 * Built-in 3D VRM avatar catalog.
 *
 * The actual URL/license/description data lives in the central fetch catalog
 * (`web/src/studio/modelCatalog.ts`), which also powers the Model Hub. This
 * module keeps the renderer-facing shape (VRM version, gender, hair
 * silhouette) plus the fetch-with-Cache-API helper the stage uses.
 */

import { queryFetchJobs } from './modelCatalog';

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
  credit: string;
  description: string;
}

const VRM_CACHE_NAME = 'kagevox-vrm-models-v1';

/** Renderer-facing metadata (version/gender/silhouette) keyed by fetch-catalog ID. */
const VRM_RENDER_META: Record<
  string,
  Pick<BuiltInVrmModel, 'vrmVersion' | 'gender' | 'hairSilhouette'>
> = {
  'sendagaya-shino': { vrmVersion: '0.x', gender: 'feminine', hairSilhouette: 'Long hime-cut hair' },
  'sendagaya-shibu': { vrmVersion: '0.x', gender: 'feminine', hairSilhouette: 'Sleek chin-length bob' },
  'victoria-rubin': { vrmVersion: '0.x', gender: 'feminine', hairSilhouette: 'Side ponytail idol' },
  vivi: { vrmVersion: '0.x', gender: 'feminine', hairSilhouette: 'Twin-bun playful anime' },
  vita: { vrmVersion: '0.x', gender: 'feminine', hairSilhouette: 'Silver cyber heterochromia' },
  'darkness-shibu': { vrmVersion: '0.x', gender: 'feminine', hairSilhouette: 'Crimson gothic anime' },
  'sakurada-fumiriya': { vrmVersion: '0.x', gender: 'masculine', hairSilhouette: 'Spiky anime male' },
  'avatar-sample-a': { vrmVersion: '0.x', gender: 'feminine', hairSilhouette: 'Classic brunette anime' },
  'avatar-sample-b': { vrmVersion: '0.x', gender: 'feminine', hairSilhouette: 'Twintail cyber idol' },
  'avatar-sample-c': { vrmVersion: '0.x', gender: 'masculine', hairSilhouette: 'Dark high-collar male' },
  'seed-san': { vrmVersion: '1.0', gender: 'feminine', hairSilhouette: 'Official VRM 1.0 mascot' },
};

export const BUILTIN_VRM_MODELS: readonly BuiltInVrmModel[] = queryFetchJobs({
  kind: 'avatar',
  target: 'browser',
}).map((job) => {
  const meta = VRM_RENDER_META[job.id] ?? {
    vrmVersion: '0.x' as const,
    gender: 'feminine' as const,
    hairSilhouette: 'Anime VRM rig',
  };
  return {
    id: job.id,
    name: job.name,
    license: job.license,
    sizeLabel: job.sizeLabel,
    url: job.url,
    fallbackUrl: job.fallbackUrl,
    credit: job.credit,
    description: job.description,
    ...meta,
  };
});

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
      const cached = await cache.match(url);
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

  let res = await fetch(url, { signal });
  if (!res.ok && fallbackUrl) {
    res = await fetch(fallbackUrl, { signal });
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
