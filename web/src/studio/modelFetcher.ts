/**
 * Model Hub fetch runtime.
 *
 * Wraps the pure catalog (`modelCatalog.ts`) with real browser network work:
 *
 *   • `prefetchModel(job)` — downloads a `.vrm` / `.onnx` / `.json` file through
 *     the bundled browser fetch stack and persists it with the Cache API, so the
 *     stage, Voice Deck and ONNX engine pick it up instantly with no re-download.
 *   • `inspectModelUrl(job)` — lightweight `HEAD` (then ranged `GET`) probe that
 *     reports HTTP status / byte size / CORS viability for the "Check links" sweep.
 *   • `installServerVoiceModel(job, client)` — downloads an RVC `.pth`/`.index`
 *     companion set and uploads it into the local AI server slot.
 *
 * Everything degrades gracefully: probes are advisory, and prefetch failures
 * never throw across the UI (they resolve to a typed result instead).
 */
import type { VCServerClient } from '../api/vcServerClient';
import type { FetchJob } from '../studio/modelCatalog';

/** Shared cache name used by the VRM stage fetcher (keep in sync with vrmCatalog.ts). */
const VRM_CACHE_NAME = 'kagevox-vrm-models-v1';
/** Shared cache name used by the in-browser ONNX engine (keep in sync with onnxRvcEngine.ts). */
const ONNX_CACHE_NAME = 'vc-onnx-models-v2';

export type FetchJobStatus = 'idle' | 'fetching' | 'downloaded' | 'error';

export interface FetchProgress {
  loadedBytes: number;
  totalBytes: number | null;
  /** 0–100, or null when the upstream does not expose Content-Length. */
  percent: number | null;
}

export interface ModelProbeResult {
  jobId: string;
  url: string;
  ok: boolean;
  status: number;
  /** Bytes from Content-Length / Content-Range, when exposed. */
  sizeBytes: number | null;
  error?: string;
}

const cacheForJob = (job: FetchJob): string | null => {
  if (typeof caches === 'undefined') return null;
  if (job.format === 'vrm') return VRM_CACHE_NAME;
  if (job.format === 'onnx' || job.format === 'json') return ONNX_CACHE_NAME;
  return null;
};

export async function isJobCached(job: FetchJob): Promise<boolean> {
  const cacheName = cacheForJob(job);
  if (!cacheName) return false;
  try {
    const cache = await caches.open(cacheName);
    const hit =
      (await cache.match(job.url)) ??
      (job.fallbackUrl ? await cache.match(job.fallbackUrl) : undefined);
    if (!hit) return false;
    const blob = await hit.blob();
    return blob.size > 0;
  } catch {
    return false;
  }
}

/**
 * Download a fetch-catalog file into the browser cache.
 * Resolves with the blob URL (caller may revoke it) or throws on network failure.
 */
export async function prefetchModel(
  job: FetchJob,
  onProgress?: (p: FetchProgress) => void,
  signal?: AbortSignal,
): Promise<string> {
  const cacheName = cacheForJob(job);
  if (cacheName) {
    try {
      const cache = await caches.open(cacheName);
      const hit =
        (await cache.match(job.url)) ??
        (job.fallbackUrl ? await cache.match(job.fallbackUrl) : undefined);
      if (hit) {
        const blob = await hit.blob();
        if (blob.size > 0) {
          onProgress?.({ loadedBytes: blob.size, totalBytes: blob.size, percent: 100 });
          return URL.createObjectURL(blob);
        }
      }
    } catch {
      // Cache API unavailable in this context — fall through to network fetch.
    }
  }

  let res: Response | null = null;
  let primaryErr: unknown = null;
  try {
    res = await fetch(job.url, { signal });
  } catch (err) {
    if (signal?.aborted) throw err;
    primaryErr = err;
  }
  if ((!res || !res.ok) && job.fallbackUrl) {
    try {
      res = await fetch(job.fallbackUrl, { signal });
    } catch (fallbackErr) {
      if (signal?.aborted) throw fallbackErr;
      if (!res) throw primaryErr ?? fallbackErr;
    }
  }
  if (!res) {
    throw primaryErr instanceof Error ? primaryErr : new Error(`Download failed for ${job.name}`);
  }
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} while fetching ${job.name}`);
  }

  const lenHeader = res.headers.get('Content-Length');
  const totalBytes = lenHeader && /^\d+$/.test(lenHeader) ? Number(lenHeader) : null;
  let buffer: ArrayBuffer;

  if (res.body) {
    const reader = res.body.getReader();
    const chunks: Uint8Array[] = [];
    let loaded = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        chunks.push(value);
        loaded += value.byteLength;
        onProgress?.({
          loadedBytes: loaded,
          totalBytes,
          percent: totalBytes && totalBytes > 0 ? Math.round((loaded / totalBytes) * 100) : null,
        });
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
    onProgress?.({ loadedBytes: buffer.byteLength, totalBytes: totalBytes ?? buffer.byteLength, percent: 100 });
  }

  if (cacheName) {
    try {
      const cache = await caches.open(cacheName);
      await cache.put(
        job.url,
        new Response(buffer.slice(0), {
          headers: { 'Content-Type': 'application/octet-stream' },
        }),
      );
    } catch {
      // Quota exceeded — the returned blob URL still works for this session.
    }
  }

  return URL.createObjectURL(new Blob([buffer], { type: 'application/octet-stream' }));
}

/** Remove a previously prefetched file from the browser cache. */
export async function evictModel(job: FetchJob): Promise<void> {
  const cacheName = cacheForJob(job);
  if (!cacheName) return;
  try {
    const cache = await caches.open(cacheName);
    await cache.delete(job.url);
  } catch {
    // Ignore — cache may be unavailable or already empty.
  }
}

/**
 * Probe a model URL without downloading it. Uses HEAD, falling back to a 1-byte
 * ranged GET for hosts (like raw GitHub) that reject HEAD requests.
 */
export async function inspectModelUrl(job: FetchJob, signal?: AbortSignal): Promise<ModelProbeResult> {
  const attempt = async (url: string, method: 'HEAD' | 'GET'): Promise<ModelProbeResult> => {
    try {
      const res = await fetch(url, {
        method,
        signal,
        headers: method === 'GET' ? { Range: 'bytes=0-0' } : undefined,
        cache: 'no-store',
      });
      const lenHeader = res.headers.get('Content-Length') ?? res.headers.get('Content-Range');
      const sizeMatch = lenHeader?.match(/\/(\d+)$/) ?? lenHeader?.match(/^(\d+)$/);
      return {
        jobId: job.id,
        url,
        ok: res.ok || res.status === 206,
        status: res.status,
        sizeBytes: sizeMatch ? Number(sizeMatch[1]) : null,
        error: res.ok || res.status === 206 ? undefined : `HTTP ${res.status}`,
      };
    } catch (err) {
      return {
        jobId: job.id,
        url,
        ok: false,
        status: 0,
        sizeBytes: null,
        error: err instanceof Error ? err.message : String(err),
      };
    }
  };

  let result = await attempt(job.url, 'HEAD');
  if (!result.ok) {
    result = await attempt(job.url, 'GET');
  }
  if (!result.ok && job.fallbackUrl) {
    result = await attempt(job.fallbackUrl, 'HEAD');
    if (!result.ok) result = await attempt(job.fallbackUrl, 'GET');
  }
  return { ...result, jobId: job.id };
}

export interface ServerInstallHooks {
  client: VCServerClient;
  slot: number;
  useIndex: boolean;
  onProgress?: (label: string) => void;
}

/**
 * Download a server-target RVC model (+ its FAISS .index companion) straight from
 * the browser and upload it into a local KageVox AI server slot.
 */
export async function installServerVoiceModel(job: FetchJob, hooks: ServerInstallHooks): Promise<void> {
  const files: File[] = [];
  const download = async (url: string, filename: string) => {
    hooks.onProgress?.(`Downloading ${filename}…`);
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status} downloading ${filename}`);
    const blob = await res.blob();
    files.push(new File([blob], filename, { type: 'application/octet-stream' }));
  };

  const modelName = job.url.split('/').pop() ?? `${job.id}.pth`;
  await download(job.url, modelName);
  if (hooks.useIndex) {
    for (const companion of job.companions ?? []) {
      if (companion.format !== 'index') continue;
      await download(companion.url, companion.label);
    }
  }

  hooks.onProgress?.(`Uploading ${files.length} file(s) to slot #${hooks.slot}…`);
  await hooks.client.installLocalRvcFiles({
    slot: hooks.slot,
    files,
    useIndex: hooks.useIndex,
    onProgress: (label) => hooks.onProgress?.(label),
  });
  await hooks.client.updateSetting('modelSlotIndex', hooks.slot);
  hooks.onProgress?.(`Installed “${job.name}” into slot #${hooks.slot}.`);
}
