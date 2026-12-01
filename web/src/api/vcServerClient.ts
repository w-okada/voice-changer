import { queryFetchJobs } from "../studio/modelCatalog";

export type SampleModelEntry = {
  id: string;
  voiceChangerType: string;
  lang?: string;
  tag?: string[];
  name: string;
  modelUrl?: string;
  termsOfUseUrl?: string;
  credit?: string;
  description?: string;
  sampleRate?: number;
  modelType?: string;
  f0?: boolean;
};

/** Local-server RVC catalog — derived from the central Model Hub fetch catalog. */
export const CURATED_AI_MODELS: SampleModelEntry[] = queryFetchJobs({
  kind: "voice",
  target: "server",
}).map((job) => ({
  id: job.id,
  voiceChangerType: "RVC",
  lang: job.franchise?.includes("Hololive") ? "en-US" : "ja-JP",
  tag: ["v2", "anime", ...(job.hololiveClass ? ["hololive-class"] : [])],
  name: job.name,
  modelUrl: job.url,
  termsOfUseUrl: job.termsUrl,
  credit: job.credit,
  description: `${job.description}${job.companions?.length ? " + FAISS .index" : ""}`,
  sampleRate: job.sampleRate,
  modelType: job.format === "pth" ? "rvc_v1" : "rvc_v2",
  f0: true,
}));

export type ServerModelSlot = {
  slotIndex: number | string;
  voiceChangerType?: string | null;
  sampleId?: string;
  name?: string;
  modelFile?: string;
  f0?: boolean;
  defaultTune?: number;
};

export type ServerHealth = {
  status?: string;
  modelLoaded?: boolean;
  serverAudioStarted?: boolean;
  uptimeSeconds?: number;
};

export type ServerInfo = {
  status?: string;
  modelSlotIndex?: number | string;
  modelSlots?: ServerModelSlot[];
  sampleModels?: SampleModelEntry[];
  gpus?: Array<{ id: number; name?: string; memory?: number }>;
  extraConvertSize?: number;
  tran?: number;
  indexRatio?: number;
  protect?: number;
  f0Detector?: string;
  silentThreshold?: number;
  silenceFront?: number;
  inputSampleRate?: number;
  outputSampleRate?: number;
};

export type SoundboardStatus = {
  active?: boolean;
  queuedCount?: number;
  remainingSeconds?: number;
  volume?: number;
  bypass?: boolean;
};

export type LocalModelKind = "live2d-zip" | "live2d-folder" | "vrm" | "rar-needs-extract";

export type LocalModelEntry = {
  id: string;
  name: string;
  filename: string;
  kind: LocalModelKind;
  sizeBytes: number;
  sourceDir: string;
};

export type LocalModelsResponse = {
  status?: string;
  models: LocalModelEntry[];
  scannedDirs: string[];
};

export type VoicePresetMap = Record<string, Record<string, unknown>>;

export const normalizeServerUrl = (raw: string): string => {
  const trimmed = raw.trim();
  if (!trimmed) {
    throw new Error("Server URL cannot be empty.");
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error("Invalid Server URL. Example: http://127.0.0.1:18888");
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error("Server URL must start with http:// or https://");
  }
  return parsed.origin + parsed.pathname.replace(/\/+$/, "");
};

export const encodeBase64 = (buffer: ArrayBuffer): string => {
  const bytes = new Uint8Array(buffer);
  let binary = "";
  for (let offset = 0; offset < bytes.length; offset += 8192) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + 8192));
  }
  return btoa(binary);
};

export const decodeBase64 = (value: string): ArrayBuffer => Uint8Array.from(atob(value), (c) => c.charCodeAt(0)).buffer;

export class VCServerClient {
  public readonly baseUrl: string;
  private reqCounter = 1;

  constructor(rawUrl: string, private readonly accessToken = "") {
    this.baseUrl = normalizeServerUrl(rawUrl);
  }

  private async request<T>(path: string, init: RequestInit = {}, timeoutMs = 15000): Promise<T> {
    const headers = new Headers(init.headers);
    if (this.accessToken) {
      headers.set("Authorization", `Bearer ${this.accessToken}`);
    }
    const res = await fetch(`${this.baseUrl}${path}`, {
      ...init,
      headers,
      signal: init.signal ?? AbortSignal.timeout(timeoutMs),
    });
    let payload: unknown;
    try {
      payload = await res.json();
    } catch {
      payload = null;
    }
    if (!res.ok || (payload && typeof payload === "object" && "status" in payload && payload.status === "ERROR")) {
      const msg =
        payload && typeof payload === "object" && ("msg" in payload || "message" in payload)
          ? String((payload as { msg?: string; message?: string }).msg ?? (payload as { message?: string }).message)
          : `HTTP ${res.status}`;
      throw new Error(`${path}: ${msg}`);
    }
    if (payload === null) {
      throw new Error(`${path}: invalid JSON response`);
    }
    return payload as T;
  }

  getHealth(): Promise<ServerHealth> {
    return this.request<ServerHealth>("/api/health");
  }

  getInfo(): Promise<ServerInfo> {
    return this.request<ServerInfo>("/info");
  }

  updateSetting(key: string, val: string | number | boolean): Promise<ServerInfo> {
    const body = new FormData();
    body.append("key", key);
    body.append("val", String(val));
    return this.request<ServerInfo>("/update_settings", { method: "POST", body });
  }

  installSampleModel(opts: {
    slot: number;
    sampleId: string;
    voiceChangerType?: string;
    useIndex?: boolean;
    isHalf?: boolean;
  }): Promise<unknown> {
    const voiceChangerType = opts.voiceChangerType || "RVC";
    const body = new FormData();
    body.append("slot", String(opts.slot));
    body.append("isHalf", String(opts.isHalf ?? false));
    body.append(
      "params",
      JSON.stringify({
        voiceChangerType,
        slot: opts.slot,
        isSampleMode: true,
        sampleId: opts.sampleId,
        files: [],
        params: voiceChangerType === "RVC" ? { useIndex: opts.useIndex ?? true } : {},
      }),
    );
    return this.request<unknown>("/load_model", { method: "POST", body }, 300000);
  }

  getPresets(): Promise<{ presets?: VoicePresetMap }> {
    return this.request<{ presets?: VoicePresetMap }>("/presets");
  }

  applyPreset(name: string): Promise<ServerInfo> {
    return this.request<ServerInfo>("/presets/apply", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    });
  }

  getSoundboardList(): Promise<{ files?: string[] }> {
    return this.request<{ files?: string[] }>("/soundboard/list");
  }

  getSoundboardStatus(): Promise<SoundboardStatus> {
    return this.request<SoundboardStatus>("/soundboard/status");
  }

  playSound(filename: string): Promise<{ status: string }> {
    return this.request<{ status: string }>("/play_sound", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename }),
    });
  }

  stopSounds(): Promise<{ status: string }> {
    return this.request<{ status: string }>("/soundboard/stop", { method: "POST" });
  }

  exportSlotOnnx(): Promise<{ status?: string; path?: string; filename?: string; msg?: string }> {
    return this.request<{ status?: string; path?: string; filename?: string; msg?: string }>(
      "/onnx",
      { method: "GET" },
      300000,
    );
  }

  async fetchServerBinary(relativePath: string): Promise<ArrayBuffer> {
    if (!relativePath.startsWith("/") || relativePath.startsWith("//")) {
      throw new Error("Invalid server binary path.");
    }
    const headers = new Headers();
    if (this.accessToken) {
      headers.set("Authorization", `Bearer ${this.accessToken}`);
    }
    const res = await fetch(`${this.baseUrl}${relativePath}`, {
      headers,
      signal: AbortSignal.timeout(180000),
    });
    if (!res.ok) {
      throw new Error(`${relativePath}: HTTP ${res.status}`);
    }
    return res.arrayBuffer();
  }

  async uploadChunkedFile(
    file: File,
    onProgress?: (uploadedChunks: number, totalChunks: number) => void,
  ): Promise<string> {
    const chunkSize = 1024 * 1024;
    const totalChunks = Math.max(1, Math.ceil(file.size / chunkSize));
    const randomPart =
      typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
        ? crypto.randomUUID().replace(/-/g, "")
        : `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 10)}`;
    const uploadId = `web_${randomPart}`.slice(0, 48);

    for (let i = 0; i < totalChunks; i++) {
      const start = i * chunkSize;
      const chunk = file.slice(start, Math.min(file.size, start + chunkSize));
      const body = new FormData();
      body.append("file", chunk, file.name);
      body.append("filename", `${uploadId}_${i}`);
      body.append("upload_id", `${uploadId}_${i}`);
      await this.request<{ status?: string }>("/upload_file", { method: "POST", body }, 60000);
      onProgress?.(i + 1, totalChunks);
    }

    const concatBody = new FormData();
    concatBody.append("filename", uploadId);
    concatBody.append("filenameChunkNum", String(totalChunks));
    concatBody.append("original_filename", file.name);
    concatBody.append("upload_id", uploadId);
    const concatRes = await this.request<{ status?: string; name?: string }>(
      "/concat_uploaded_file",
      { method: "POST", body: concatBody },
      60000,
    );
    if (typeof concatRes.name === "string" && concatRes.name.length > 0) {
      return concatRes.name;
    }
    const extMatch = file.name.match(/(\.[a-zA-Z0-9]{1,15})$/);
    return `${uploadId}${extMatch ? extMatch[1] : ""}`;
  }

  async installLocalRvcFiles(opts: {
    slot: number;
    files: File[];
    useIndex?: boolean;
    isHalf?: boolean;
    onProgress?: (label: string) => void;
  }): Promise<unknown> {
    if (opts.files.length === 0) {
      throw new Error("Select an RVC .zip bundle or .pth/.onnx (+ optional .index) files.");
    }
    const entries: Array<{ name: string; kind: "rvcModel" | "rvcIndex"; dir: string; uploadName: string }> = [];
    for (const file of opts.files) {
      const lower = file.name.toLowerCase();
      let kind: "rvcModel" | "rvcIndex";
      if (lower.endsWith(".index") || lower.endsWith(".index.bin")) {
        kind = "rvcIndex";
      } else if (lower.endsWith(".zip") || lower.endsWith(".pth") || lower.endsWith(".onnx")) {
        kind = "rvcModel";
      } else {
        throw new Error(`Unsupported model file type: ${file.name} (expected .zip, .pth, .onnx, or .index)`);
      }
      const uploadName = await this.uploadChunkedFile(file, (done, total) => {
        opts.onProgress?.(`Uploading ${file.name} (${done}/${total} MiB)...`);
      });
      entries.push({ name: file.name, kind, dir: "", uploadName });
    }

    const body = new FormData();
    body.append("slot", String(opts.slot));
    body.append("isHalf", String(opts.isHalf ?? false));
    body.append(
      "params",
      JSON.stringify({
        voiceChangerType: "RVC",
        slot: opts.slot,
        isSampleMode: false,
        files: entries,
        params: { useIndex: opts.useIndex ?? true },
      }),
    );
    opts.onProgress?.(`Loading slot #${opts.slot}...`);
    return this.request<unknown>("/load_model", { method: "POST", body }, 300000);
  }

  listLocalModels(): Promise<LocalModelsResponse> {
    return this.request<LocalModelsResponse>("/api/local-models");
  }

  async downloadLocalModel(modelId: string): Promise<ArrayBuffer> {
    const headers = new Headers();
    if (this.accessToken) {
      headers.set("Authorization", `Bearer ${this.accessToken}`);
    }
    const res = await fetch(`${this.baseUrl}/api/local-models/${encodeURIComponent(modelId)}/download`, {
      headers,
      signal: AbortSignal.timeout(120000),
    });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const json = (await res.json()) as { detail?: string };
        if (json?.detail) detail = json.detail;
      } catch {
        // Use HTTP status fallback
      }
      throw new Error(detail);
    }
    return res.arrayBuffer();
  }

  async convertVoicePcm16(pcm16Buffer: ArrayBuffer): Promise<{ output: ArrayBuffer; rttMs: number }> {
    const start = performance.now();
    const res = await this.request<{ changedVoiceBase64?: string }>("/test", {
      method: "POST",
      headers: { Accept: "application/json", "Content-Type": "application/json" },
      body: JSON.stringify({
        timestamp: this.reqCounter++,
        buffer: encodeBase64(pcm16Buffer),
      }),
    });
    if (typeof res.changedVoiceBase64 !== "string") {
      throw new Error("/test: server returned no converted audio");
    }
    return {
      output: decodeBase64(res.changedVoiceBase64),
      rttMs: Math.max(0, Math.round(performance.now() - start)),
    };
  }
}
