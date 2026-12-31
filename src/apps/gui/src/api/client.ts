// vcclient-server の REST / WebSocket クライアント。画面 (React) には依存しない。
import type {
  ApiErrorBody,
  AudioDevice,
  CacheInfo,
  GpuRuntimeInfo,
  LogLevel,
  LogsResult,
  Sample,
  ResetReport,
  ResetTarget,
  StorageInfo,
  Info,
  Model,
  Route,
  Settings,
  SettingsPatch,
  SettingsPatchResult,
  SharedModelFiles,
  Settled,
  Status,
} from "./types";

/** API が返したエラー (`error.code` / `error.message`)。通信そのものの失敗は code が "network"。 */
export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export interface UploadOptions {
  /** 送信中に呼ばれる (送ったバイト数, 全体)。 */
  onProgress?: (sent: number, total: number) => void;
  signal?: AbortSignal;
}

export interface ClientOptions {
  /** サーバの場所 (例: "http://127.0.0.1:18888")。空文字列ならページと同じ場所。 */
  baseUrl?: string;
  /** サーバを `--token` 付きで起動したときのトークン。 */
  token?: string | null;
}

export class VcClient {
  readonly baseUrl: string;
  readonly token: string | null;

  constructor(options: ClientOptions = {}) {
    this.baseUrl = (options.baseUrl ?? "").replace(/\/+$/, "");
    this.token = options.token ?? null;
  }

  private async request<T>(method: string, path: string, body?: unknown, raw?: BodyInit): Promise<T> {
    const headers: Record<string, string> = {};
    if (this.token) headers["Authorization"] = `Bearer ${this.token}`;
    let payload: BodyInit | undefined;
    if (raw !== undefined) {
      headers["Content-Type"] = "application/octet-stream";
      payload = raw;
    } else if (body !== undefined) {
      headers["Content-Type"] = "application/json";
      payload = JSON.stringify(body);
    }
    let response: Response;
    try {
      response = await fetch(`${this.baseUrl}/api/v1/${path}`, { method, headers, body: payload });
    } catch (e) {
      throw new ApiError(0, "network", e instanceof Error ? e.message : String(e));
    }
    const text = await response.text();
    let json: unknown = null;
    try {
      json = text ? JSON.parse(text) : null;
    } catch {
      // 本文が JSON でない (本文上限の 413 など)
    }
    if (!response.ok) {
      const err = (json as ApiErrorBody | null)?.error;
      throw new ApiError(response.status, err?.code ?? `http_${response.status}`, err?.message ?? text);
    }
    return json as T;
  }

  /**
   * ファイルを送る (進み具合つき)。fetch では送信量が分からないので XMLHttpRequest を使う。
   * `onProgress(sent, total)` は送信中に呼ばれる。送り終えてから応答が返るまで (サーバ側の検査と保存) は呼ばれない。
   * `signal` を中断すると送信をやめ、code が "aborted" の ApiError になる。
   */
  private upload<T>(method: string, path: string, file: Blob, options: UploadOptions = {}): Promise<T> {
    return new Promise<T>((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open(method, `${this.baseUrl}/api/v1/${path}`);
      if (this.token) xhr.setRequestHeader("Authorization", `Bearer ${this.token}`);
      xhr.setRequestHeader("Content-Type", "application/octet-stream");
      xhr.upload.onprogress = (e) => options.onProgress?.(e.loaded, e.lengthComputable ? e.total : file.size);
      xhr.upload.onload = () => options.onProgress?.(file.size, file.size);
      xhr.onerror = () => reject(new ApiError(0, "network", "upload failed"));
      xhr.onabort = () => reject(new ApiError(0, "aborted", "upload cancelled"));
      xhr.onload = () => {
        let json: unknown = null;
        try {
          json = xhr.responseText ? JSON.parse(xhr.responseText) : null;
        } catch {
          // 本文が JSON でない (本文上限の 413 など)
        }
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(json as T);
        } else {
          const err = (json as ApiErrorBody | null)?.error;
          reject(
            new ApiError(xhr.status, err?.code ?? `http_${xhr.status}`, err?.message ?? xhr.responseText),
          );
        }
      };
      options.signal?.addEventListener("abort", () => xhr.abort());
      if (options.signal?.aborted) {
        reject(new ApiError(0, "aborted", "upload cancelled"));
        return;
      }
      xhr.send(file);
    });
  }

  private static wait(waitMs?: number): string {
    return waitMs ? `?wait_ms=${waitMs}` : "";
  }

  // ---- 情報と状態
  info(): Promise<Info> {
    return this.request("GET", "info");
  }
  status(): Promise<Status> {
    return this.request("GET", "status");
  }

  // ---- モデル
  models(): Promise<{ models: Model[]; selected: string | null }> {
    return this.request("GET", "models");
  }
  /**
   * `embedder`: 特徴抽出モデルの種類を利用者が指定する (null ならファイルの記載に従う)。
   * `vocoder`: 利用者が選んだデコーダの種類 (重みと合わなければサーバが断る)。
   */
  async uploadModel(
    file: Blob,
    name: string,
    options?: UploadOptions,
    embedder?: string | null,
    vocoder?: string | null,
  ): Promise<Model> {
    const query = [
      `name=${encodeURIComponent(name)}`,
      embedder ? `embedder=${encodeURIComponent(embedder)}` : "",
      vocoder ? `vocoder=${encodeURIComponent(vocoder)}` : "",
    ]
      .filter(Boolean)
      .join("&");
    const r = await this.upload<{ model: Model }>("POST", `models/upload?${query}`, file, options);
    return r.model;
  }
  async patchModel(
    id: string,
    patch: {
      name?: string;
      description?: string;
      settings?: Partial<Model["settings"]>;
      /** 特徴抽出モデルの種類を変える。 */
      embedder?: string;
      /** デコーダの種類。重みと合う種類だけが通る (合わなければ 400)。 */
      vocoder?: string;
    },
  ): Promise<Model> {
    return (await this.request<{ model: Model }>("PATCH", `models/${id}`, patch)).model;
  }
  deleteModel(id: string): Promise<{ deleted: boolean; status: Status }> {
    return this.request("DELETE", `models/${id}`);
  }
  /** 並べ替え: モデルを `before` の直前へ動かす (null: 末尾へ)。動かしたあとの一覧を返す。 */
  async moveModel(id: string, before: string | null): Promise<Model[]> {
    return (await this.request<{ models: Model[] }>("POST", `models/${id}/move`, { before })).models;
  }
  selectModel(id: string, waitMs?: number): Promise<{ selected: string; settings: Settings } & Settled> {
    return this.request("POST", `models/${id}/select${VcClient.wait(waitMs)}`);
  }
  async putIndex(id: string, file: Blob, options?: UploadOptions): Promise<Model> {
    return (await this.upload<{ model: Model }>("PUT", `models/${id}/index`, file, options)).model;
  }
  async deleteIndex(id: string): Promise<Model> {
    return (await this.request<{ model: Model }>("DELETE", `models/${id}/index`)).model;
  }
  async putIcon(id: string, file: Blob, options?: UploadOptions): Promise<Model> {
    return (await this.upload<{ model: Model }>("PUT", `models/${id}/icon`, file, options)).model;
  }
  async deleteIcon(id: string): Promise<Model> {
    return (await this.request<{ model: Model }>("DELETE", `models/${id}/icon`)).model;
  }
  /** `<img src>` に使うアイコンの URL (`icon_rev` と、同じ ID の別のモデルを見分ける `created_unix` でキャッシュを避ける)。 */
  iconUrl(model: Pick<Model, "id" | "created_unix" | "icon_rev">): string {
    const token = this.token ? `&token=${encodeURIComponent(this.token)}` : "";
    return `${this.baseUrl}/api/v1/models/${model.id}/icon?rev=${model.created_unix}-${model.icon_rev}${token}`;
  }

  // ---- 設定
  async settings(): Promise<Settings> {
    return (await this.request<{ settings: Settings }>("GET", "settings")).settings;
  }
  patchSettings(patch: SettingsPatch, waitMs?: number): Promise<SettingsPatchResult> {
    return this.request("PATCH", `settings${VcClient.wait(waitMs)}`, patch);
  }

  // ---- 経路と音声デバイス
  async route(): Promise<Route> {
    return (await this.request<{ route: Route }>("GET", "route")).route;
  }
  putRoute(route: Partial<Route>, waitMs?: number): Promise<{ route: Route } & Settled> {
    return this.request("PUT", `route${VcClient.wait(waitMs)}`, route);
  }
  devices(): Promise<{ sample_rate: number; devices: AudioDevice[] }> {
    return this.request("GET", "audio/devices");
  }

  // ---- 変換
  start(waitMs?: number): Promise<Settled> {
    return this.request("POST", `start${VcClient.wait(waitMs)}`);
  }
  stop(waitMs?: number): Promise<Settled> {
    return this.request("POST", `stop${VcClient.wait(waitMs)}`);
  }

  // ---- GPU キャッシュ
  async cache(): Promise<CacheInfo> {
    return (await this.request<{ cache: CacheInfo }>("GET", "cache")).cache;
  }
  async clearCache(): Promise<CacheInfo> {
    return (await this.request<{ cache: CacheInfo }>("DELETE", "cache")).cache;
  }

  // ---- 共用モデル (HuBERT / AstraF0 / RMVPE)
  async sharedModels(): Promise<SharedModelFiles> {
    return (await this.request<{ shared_models: SharedModelFiles }>("GET", "shared-models")).shared_models;
  }
  /** 不足している共用モデルの取得を (もう一度) 試す。進み具合は status.shared_models に出る。 */
  async downloadSharedModels(): Promise<SharedModelFiles> {
    return (await this.request<{ shared_models: SharedModelFiles }>("POST", "shared-models/download"))
      .shared_models;
  }

  // ---- GPU 用ライブラリ (NVIDIA の TensorRT / CUDA)
  gpuRuntime(): Promise<GpuRuntimeInfo> {
    return this.request("GET", "gpu-runtime");
  }
  /** 取得を始める / 続きから再開する (すぐ返る。進み具合は status.gpu_runtime)。 */
  gpuRuntimeDownload(): Promise<GpuRuntimeInfo> {
    return this.request("POST", "gpu-runtime/download");
  }
  /** 取得を中止する / 失敗の表示を消す。 */
  gpuRuntimeCancel(): Promise<GpuRuntimeInfo> {
    return this.request("POST", "gpu-runtime/cancel");
  }

  // ---- サンプルモデル
  samples(): Promise<{ samples: Sample[]; repository: string }> {
    return this.request("GET", "samples");
  }
  /** 取得を始める (すぐ返る。進み具合は status.samples)。 */
  downloadSample(id: string): Promise<{ samples: Sample[] }> {
    return this.request("POST", `samples/${id}/download`);
  }
  /** 取得を中止する / 失敗の表示を消す。 */
  cancelSample(id: string): Promise<{ samples: Sample[] }> {
    return this.request("POST", `samples/${id}/cancel`);
  }

  // ---- データの初期化と使用量
  async storage(): Promise<StorageInfo> {
    return (await this.request<{ storage: StorageInfo }>("GET", "storage")).storage;
  }
  /** 選んだ区分を初期化する (変換は止まる。元に戻せない)。 */
  reset(
    targets: ResetTarget[],
  ): Promise<{ reset: ResetReport; storage: StorageInfo; settings: Settings; status: Status }> {
    return this.request("POST", "reset", { targets, confirm: "reset" });
  }

  // ---- ログ
  logs(options: { lines?: number; level?: LogLevel; after?: number } = {}): Promise<LogsResult> {
    const q = new URLSearchParams();
    if (options.lines) q.set("lines", String(options.lines));
    if (options.level) q.set("level", options.level);
    if (options.after) q.set("after", String(options.after));
    return this.request("GET", `logs?${q.toString()}`);
  }
  /** ログのファイル (古い世代 + 現行) を、環境の要約つきの 1 つのテキストで取る。 */
  async downloadLogs(): Promise<Blob> {
    const headers: Record<string, string> = {};
    if (this.token) headers["Authorization"] = `Bearer ${this.token}`;
    const response = await fetch(`${this.baseUrl}/api/v1/logs/download`, { headers });
    if (!response.ok) throw new ApiError(response.status, `http_${response.status}`, await response.text());
    return response.blob();
  }

  // ---- 状態通知 (/ws/events)
  /**
   * 状態通知に接続する。切れたら自動でつなぎ直す (1 秒 → 最大 5 秒間隔)。
   * 戻り値の関数を呼ぶと止める。
   */
  subscribe(onStatus: (status: Status) => void, onConnection: (connected: boolean) => void): () => void {
    let socket: WebSocket | null = null;
    let closed = false;
    let retry = 1000;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const origin = this.baseUrl || window.location.origin;
    const url =
      origin.replace(/^http/, "ws") +
      "/ws/events" +
      (this.token ? `?token=${encodeURIComponent(this.token)}` : "");
    const open = () => {
      if (closed) return;
      socket = new WebSocket(url);
      socket.onopen = () => {
        retry = 1000;
        onConnection(true);
      };
      socket.onmessage = (event) => {
        try {
          const message = JSON.parse(String(event.data)) as { type: string } & Status;
          if (message.type === "status") onStatus(message);
        } catch {
          // 壊れた通知は無視する
        }
      };
      socket.onclose = () => {
        if (closed) return;
        onConnection(false);
        timer = setTimeout(open, retry);
        retry = Math.min(retry * 2, 5000);
      };
      socket.onerror = () => socket?.close();
    };
    open();
    return () => {
      closed = true;
      clearTimeout(timer);
      socket?.close();
    };
  }
}
