// 画面全体の状態。依存ライブラリなしの小さなストア (useSyncExternalStore) で持つ。
// サーバとのやりとりは REST (操作) と /ws/events (状態通知) だけ。
import { useSyncExternalStore } from "react";
import { ApiError, VcClient } from "./api/client";
import type {
  AudioDevice,
  CacheInfo,
  Effect,
  Info,
  Model,
  Route,
  Settings,
  SettingsPatch,
  Status,
} from "./api/types";
import {
  BrowserAudio,
  browserAudioSupport,
  listBrowserDevices,
  requestMicrophone,
  type BrowserAudioStats,
  type BrowserAudioSupport,
  type BrowserDevice,
} from "./audio/browserAudio";
import { defaultLang, isLang, isRtl, translate, type Key, type Lang } from "./i18n";

/** このブラウザを音声クライアントにするときの状態 (「ネットワーク」のとき)。選択はブラウザごとに localStorage に保存する。 */
export interface NetAudio {
  support: BrowserAudioSupport;
  inputs: BrowserDevice[];
  outputs: BrowserDevice[];
  /** デバイス名が取れているか (マイクの許可が出ているか)。 */
  named: boolean;
  /** 開始したときに、このブラウザを音声クライアントにするか (オフ: 別の音声クライアントが /ws/audio につなぐ)。 */
  enabled: boolean;
  inputId: string | null;
  outputId: string | null;
  monitorId: string | null;
  echoCancellation: boolean;
  noiseSuppression: boolean;
  autoGainControl: boolean;
  running: boolean;
  stats: BrowserAudioStats | null;
  error: string | null;
}

export interface Toast {
  id: number;
  text: string;
  count: number;
}

export interface AppState {
  lang: Lang;
  theme: "light" | "dark";
  /** サーバの場所とトークンが決まったか (Tauri では起動直後に問い合わせる)。 */
  ready: boolean;
  connected: boolean;
  info: Info | null;
  status: Status | null;
  models: Model[];
  settings: Settings | null;
  devices: AudioDevice[];
  cache: CacheInfo | null;
  toasts: Toast[];
  /** 実行中の操作の数 (ボタンを「処理中」にする)。 */
  busy: number;
  /** 最後の設定変更がどう反映されたか (項目名 → immediate / rebuild)。 */
  applied: Record<string, Effect>;
  /** 「おすすめのバックエンド」の案内を閉じたか。 */
  hintDismissed: boolean;
  net: NetAudio;
}

const saved = (key: string) => {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
};
const save = (key: string, value: string) => {
  try {
    localStorage.setItem(key, value);
  } catch {
    // 保存できなくても動作には影響しない
  }
};

/** テーマを選んでいなければ OS に合わせる。 */
const systemTheme = () => (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");

let state: AppState = {
  lang: ((v) => (isLang(v) ? v : defaultLang()))(saved("vcclient.lang")),
  theme: ((v) => (v === "dark" || v === "light" ? v : systemTheme()))(saved("vcclient.theme")),
  ready: false,
  connected: false,
  info: null,
  status: null,
  models: [],
  settings: null,
  devices: [],
  cache: null,
  toasts: [],
  busy: 0,
  applied: {},
  hintDismissed: saved("vcclient.backendHint") === "dismissed",
  net: {
    support: browserAudioSupport(),
    inputs: [],
    outputs: [],
    named: false,
    enabled: saved("vcclient.net.enabled") !== "0",
    inputId: saved("vcclient.net.input") || null,
    outputId: saved("vcclient.net.output") || null,
    monitorId: saved("vcclient.net.monitor") || null,
    echoCancellation: saved("vcclient.net.ec") === "1",
    noiseSuppression: saved("vcclient.net.ns") === "1",
    autoGainControl: saved("vcclient.net.agc") === "1",
    running: false,
    stats: null,
    error: null,
  },
};
const listeners = new Set<() => void>();

function set(patch: Partial<AppState>) {
  state = { ...state, ...patch };
  for (const l of listeners) l();
}

// 自動確認用: このブラウザの音声クライアントの状態を読めるようにする (読み取りだけ)
(window as unknown as { __vcclient?: unknown }).__vcclient = { net: () => state.net };

export function useStore<T>(selector: (s: AppState) => T): T {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => selector(state),
  );
}

/** React の外 (canvas) から状態を読む・変化を受け取る。 */
export const peek = () => state;
export function watch(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** 中身が同じ部分は前の参照を使い回す: 状態通知は毎秒 10 回まで届くので、route だけを見る部品などまで描き直さない。 */
function share(before: Status | null, next: Status): Status {
  const old = before as Record<string, unknown> | null;
  const same = (v: unknown, o: unknown) => typeof v === "object" && JSON.stringify(v) === JSON.stringify(o);
  return Object.fromEntries(
    Object.entries(next).map(([k, v]) => [k, same(v, old?.[k]) ? old![k] : v]),
  ) as unknown as Status;
}

/** 現在の言語で文言を引く関数を返す。 */
export function useT(): (key: Key, vars?: Record<string, string | number>) => string {
  const lang = useStore((s) => s.lang);
  return (key, vars) => translate(lang, key, vars);
}

/** アップロードの進み具合 (モデル・index・アイコンを合わせたバイト数)。 */
export interface UploadProgress {
  what: "model" | "index" | "icon";
  sent: number;
  total: number;
  /** いまのファイルは送り終えて、サーバの検査と保存を待っている。 */
  processing: boolean;
}

export let client = new VcClient();
let unsubscribe: (() => void) | null = null;
let nextToast = 1;

export function toast(text: string) {
  const same = state.toasts.find((t) => t.text === text);
  if (same) {
    set({ toasts: state.toasts.map((t) => (t === same ? { ...t, count: t.count + 1 } : t)) });
  } else {
    set({ toasts: [...state.toasts, { id: nextToast++, text, count: 1 }].slice(-4) });
  }
}
export function dismissToast(id: number) {
  set({ toasts: state.toasts.filter((t) => t.id !== id) });
}

function report(e: unknown) {
  if (e instanceof ApiError) {
    // 通信できないときは、上部の「未接続」の表示に任せる
    if (e.code !== "network") toast(`${e.code}: ${e.message}`);
  } else {
    toast(String(e));
  }
}

/** 操作を実行する。失敗は通知に出す。実行中は busy を増やす。 */
export async function run<T>(action: () => Promise<T>): Promise<T | undefined> {
  set({ busy: state.busy + 1 });
  try {
    return await action();
  } catch (e) {
    report(e);
    return undefined;
  } finally {
    set({ busy: state.busy - 1 });
  }
}

export async function refreshModels() {
  const r = await client.models();
  set({ models: r.models });
}
export async function refreshSettings() {
  set({ settings: await client.settings() });
}
export async function refreshDevices() {
  set({ devices: (await client.devices()).devices });
}
export async function refreshCache() {
  set({ cache: await client.cache() });
}

async function loadAll() {
  try {
    const [info] = await Promise.all([client.info(), refreshModels(), refreshSettings()]);
    set({ info });
    // デバイスの列挙は遅いことがあるので、待たずに後から入れる
    refreshDevices().catch(() => undefined);
    refreshCache().catch(() => undefined);
    void refreshBrowserDevices();
  } catch (e) {
    report(e);
  }
}

interface TauriInternals {
  invoke: (command: string) => Promise<unknown>;
}

/** サーバの場所を決めて、状態通知につなぐ。 */
export async function connect() {
  let baseUrl = new URLSearchParams(window.location.search).get("server") ?? "";
  let token: string | null = new URLSearchParams(window.location.search).get("token");
  const tauri = (window as unknown as { __TAURI_INTERNALS__?: TauriInternals }).__TAURI_INTERNALS__;
  if (tauri && !baseUrl) {
    // Tauri: 同じプロセスの中で動いているサーバの場所とトークンだけを受け取る (操作はすべて REST / WebSocket)
    try {
      const endpoint = (await tauri.invoke("server_endpoint")) as { url: string; token: string | null };
      baseUrl = endpoint.url;
      token = endpoint.token;
    } catch (e) {
      toast(String(e));
    }
  }
  client = new VcClient({ baseUrl, token });
  set({ ready: true });
  unsubscribe?.();
  unsubscribe = client.subscribe(
    (status) => {
      const before = state.status;
      set({ status: share(before, status) });
      // 変換が (ほかの操作で) 止まった / 経路がネットワークでなくなったら、このブラウザの音声も止める
      if (
        (browserAudio || (startingAudio && before?.state === "running")) &&
        (status.state === "stopped" || status.state === "error" || status.route.input !== "ws")
      ) {
        stopBrowserAudio();
      }
      // GPU 用ライブラリの取得や削除で tensorrt が使えるかどうかが変わったら、バックエンドの一覧を読み直す
      if (
        before &&
        (before.gpu_runtime?.backend_available ?? null) !== (status.gpu_runtime?.backend_available ?? null)
      ) {
        client
          .info()
          .then((info) => set({ info }))
          .catch(() => undefined);
      }
      // モデルの選択や経路が (ほかのクライアントの操作で) 変わったら、設定と一覧を取り直す
      if (before && (before.data_epoch ?? 0) !== (status.data_epoch ?? 0)) {
        // データが初期化された (この画面からでも、ほかのクライアントからでも): 一覧と設定を読み直す
        refreshSettings().catch(() => undefined);
        refreshModels().catch(() => undefined);
        refreshCache().catch(() => undefined);
      } else if (before && (before.models_rev ?? 0) !== (status.models_rev ?? 0)) {
        // モデルの一覧が変わった (ほかのクライアントの追加・編集・削除・並べ替えを含む)
        refreshModels().catch(() => undefined);
        if (before.model !== status.model) refreshSettings().catch(() => undefined);
      } else if (before && before.model !== status.model) {
        refreshSettings().catch(() => undefined);
        refreshModels().catch(() => undefined);
      }
    },
    (connected) => {
      set({ connected });
      if (connected) void loadAll();
    },
  );
}

/** 保存してある言語とテーマを <html> に反映する (最初の描画の前に呼ぶ)。 */
export function initDocument() {
  document.documentElement.lang = state.lang;
  document.documentElement.dir = isRtl(state.lang) ? "rtl" : "ltr";
  document.documentElement.dataset.theme = state.theme;
}

export function setLang(lang: Lang) {
  save("vcclient.lang", lang);
  document.documentElement.lang = lang;
  document.documentElement.dir = isRtl(lang) ? "rtl" : "ltr";
  set({ lang });
}
export function setTheme(theme: "light" | "dark") {
  save("vcclient.theme", theme);
  document.documentElement.dataset.theme = theme;
  set({ theme });
}
export function dismissHint() {
  save("vcclient.backendHint", "dismissed");
  set({ hintDismissed: true });
}

// ---- 操作

let browserAudio: BrowserAudio | null = null;
/** 開始の途中 (マイクの許可待ちなど) の印。止めたら null にして、あとから開いたものを捨てさせる。 */
let startingAudio: symbol | null = null;

function setNet(patch: Partial<NetAudio>) {
  set({ net: { ...state.net, ...patch } });
}

/** このブラウザのデバイスの一覧を読み直す。 */
export async function refreshBrowserDevices() {
  if (!state.net.support.audio) return;
  try {
    setNet(await listBrowserDevices());
  } catch {
    // 一覧が取れなくても、既定のデバイスでは使える
  }
}

function stopBrowserAudio() {
  startingAudio = null;
  browserAudio?.stop();
  browserAudio = null;
  if (state.net.running) setNet({ running: false, stats: null });
}

/** `retry`: デバイスが開けなかったとき、少し待って 1 回だけ開き直す (直前まで使っていた側が放し終えるのを待つ)。 */
async function startBrowserAudio(retry = false) {
  const n = state.net;
  if (!n.support.audio || !n.enabled || browserAudio || startingAudio) return;
  const origin = client.baseUrl || window.location.origin;
  const mine = Symbol("start");
  startingAudio = mine;
  try {
    setNet({ error: null });
    const audio = await BrowserAudio.start({
      wsBase: origin.replace(/^http/, "ws"),
      token: client.token,
      inputId: n.inputId,
      outputId: n.outputId,
      monitorId: n.support.sinkId ? n.monitorId : null,
      monitorGain: 10 ** ((state.settings?.global.monitor_gain_db ?? 0) / 20),
      echoCancellation: n.echoCancellation,
      noiseSuppression: n.noiseSuppression,
      autoGainControl: n.autoGainControl,
      onStats: (stats) => setNet({ stats }),
      onEnd: (error) => {
        // つながった直後に切れたときは、まだ開始の途中のことがある
        if (startingAudio === mine) startingAudio = null;
        browserAudio = null;
        setNet({ running: false, stats: null, error });
      },
    });
    if (startingAudio !== mine) {
      // 開いている間に停止された: マイクを開いたままにしない
      audio.stop();
      return;
    }
    startingAudio = null;
    browserAudio = audio;
    setNet({ running: true });
    // 許可が出たので、デバイス名が取れるようになる
    void refreshBrowserDevices();
  } catch (e) {
    // 開いている間に停止されたなら、失敗は知らせない
    if (startingAudio !== mine) return;
    if (retry) {
      await new Promise((resolve) => setTimeout(resolve, 500));
      if (startingAudio !== mine) return;
      startingAudio = null;
      if (isNetwork()) return startBrowserAudio(false);
    }
    startingAudio = null;
    setNet({ running: false, error: e instanceof Error ? e.message : String(e) });
  }
}

export const netActions = {
  /** マイクの許可を求めて、デバイス名を取れるようにする。 */
  permit: async () => {
    try {
      await requestMicrophone();
      setNet({ error: null });
    } catch (e) {
      setNet({ error: e instanceof Error ? e.message : String(e) });
    }
    await refreshBrowserDevices();
  },
  select: (key: "inputId" | "outputId" | "monitorId", id: string | null) => {
    save(`vcclient.net.${key.replace("Id", "")}`, id ?? "");
    setNet({ [key]: id });
  },
  enable: (on: boolean) => {
    save("vcclient.net.enabled", on ? "1" : "0");
    setNet({ enabled: on });
  },
  toggle: (key: "echoCancellation" | "noiseSuppression" | "autoGainControl", on: boolean) => {
    const short = { echoCancellation: "ec", noiseSuppression: "ns", autoGainControl: "agc" }[key];
    save(`vcclient.net.${short}`, on ? "1" : "0");
    setNet({ [key]: on });
  },
};

const isNetwork = () => state.status?.route.input === "ws" && state.status.route.output === "ws";

const appliedTimers = new Map<string, ReturnType<typeof setTimeout>>();

export const actions = {
  /** 開始。「ネットワーク」のときは、このブラウザのマイクとスピーカーもつなぐ (使える場合)。 */
  start: () =>
    run(async () => {
      const r = await client.start();
      set({ status: r.status });
      // 待たない (マイクの許可待ちなどで、開始の操作そのものを止めないため)
      if (isNetwork()) void startBrowserAudio();
    }),
  stop: () =>
    run(async () => {
      stopBrowserAudio();
      const r = await client.stop();
      set({ status: r.status });
    }),
  select: (id: string) =>
    run(async () => {
      const r = await client.selectModel(id);
      set({ settings: r.settings, status: r.status, applied: {} });
    }),
  /** 設定の変更。応答の `applied` で、即時反映か作り直しかが分かる。 */
  patch: async (patch: SettingsPatch) => {
    try {
      const r = await client.patchSettings(patch);
      set({ settings: r.settings, status: r.status, applied: { ...state.applied, ...r.applied } });
      // 反映の結果の表示 (行の印の色とツールチップ) は、最後の変更から 3 秒で元に戻す
      for (const key of Object.keys(r.applied ?? {})) {
        clearTimeout(appliedTimers.get(key));
        appliedTimers.set(
          key,
          setTimeout(() => {
            appliedTimers.delete(key);
            const rest = { ...state.applied };
            delete rest[key];
            set({ applied: rest });
          }, 3000),
        );
      }
      if ("gpu_cache_max_gb" in patch) refreshCache().catch(() => undefined);
      if (patch.monitor_gain_db !== undefined)
        browserAudio?.setMonitorGain(10 ** (patch.monitor_gain_db / 20));
    } catch (e) {
      report(e);
      // 表示を保存されている値に戻す
      refreshSettings().catch(() => undefined);
    }
  },
  route: (route: Partial<Route>) =>
    run(async () => {
      // サーバが切り替えを終える (前の経路のデバイスを放す) まで待ってから返してもらう。待たずにブラウザの音声を始めると、
      // サーバがまだ同じデバイスを排他で握っていて、ブラウザ側が「使用中」で開けないことがある
      const r = await client.putRoute(route, 3000);
      set({ status: r.status });
      // 変換中に切り替えたとき: 「ネットワーク」にしたらこのブラウザの音声をつなぎ、「直接」に戻したら外す
      // (開始の操作を経ずに経路だけが変わるので、ここでつながないと音が流れない)。
      // 判断は応答の route (これからの経路) で行う。応答の status.route は、サーバが切り替えを終えるまで前の経路のまま
      const network = r.route.input === "ws" && r.route.output === "ws";
      const active = r.status.state === "running" || r.status.state === "loading";
      if (active && network) void startBrowserAudio(true);
      else if (!network) stopBrowserAudio();
    }),
  /**
   * モデル (.pth) → index → アイコンの順に送る。`onProgress` には、3 つを合わせた進み具合が届く
   * (`processing`: 送り終えて、サーバの検査と保存を待っている)。`signal` で中断できる。
   */
  upload: (
    file: File,
    name: string,
    index: File | null,
    icon: File | null,
    onProgress?: (p: UploadProgress) => void,
    signal?: AbortSignal,
    embedder?: string | null,
    vocoder?: string | null,
  ) =>
    run(async () => {
      const total = file.size + (index?.size ?? 0) + (icon?.size ?? 0);
      let done = 0;
      const step = (what: UploadProgress["what"], size: number) => ({
        signal,
        onProgress: (sent: number) =>
          onProgress?.({ what, sent: done + sent, total, processing: sent >= size }),
      });
      let model: Model | null = null;
      try {
        model = await client.uploadModel(file, name, step("model", file.size), embedder, vocoder);
        done += file.size;
        // index とアイコンは、どちらかが失敗しても本体は残す (失敗は通知に出る)
        const optional = async (send: () => Promise<unknown>) => {
          try {
            await send();
          } catch (e) {
            if (e instanceof ApiError && e.code === "aborted") throw e;
            report(e);
          }
        };
        if (index) {
          const id = model.id;
          await optional(() => client.putIndex(id, index, step("index", index.size)));
          done += index.size;
        }
        if (icon) {
          const id = model.id;
          await optional(() => client.putIcon(id, icon, step("icon", icon.size)));
        }
      } catch (e) {
        if (!(e instanceof ApiError && e.code === "aborted")) throw e;
        // 中断: モデル本体を送り終えたあとなら、モデルは登録されている
        toast(translate(state.lang, model ? "uploadCancelledPartial" : "uploadCancelled"));
        await refreshModels();
        return null;
      }
      await refreshModels();
      return model;
    }),
  /** 並べ替え: `id` を `before` の直前へ (null: 末尾へ)。先に手元の並びを変えてから、サーバの結果に合わせる。 */
  moveModel: (id: string, before: string | null) =>
    run(async () => {
      if (id === before) return;
      const moved = state.models.find((m) => m.id === id);
      if (!moved) return;
      const rest = state.models.filter((m) => m.id !== id);
      const at = before === null ? rest.length : rest.findIndex((m) => m.id === before);
      if (at < 0) return;
      const local = [...rest.slice(0, at), moved, ...rest.slice(at)];
      if (local.every((m, i) => m.id === state.models[i]?.id)) return;
      set({ models: local });
      try {
        set({ models: await client.moveModel(id, before) });
      } catch (e) {
        await refreshModels().catch(() => undefined);
        throw e;
      }
    }),
  /** 並べ替え: 先頭へ / 1 つ上へ / 1 つ下へ / 末尾へ。 */
  moveModelBy: (id: string, where: "top" | "up" | "down" | "bottom") => {
    const list = state.models;
    const i = list.findIndex((m) => m.id === id);
    if (i < 0) return Promise.resolve(undefined);
    const before =
      where === "top"
        ? (list[0]?.id ?? null)
        : where === "up"
          ? (list[Math.max(0, i - 1)]?.id ?? null)
          : where === "down"
            ? (list[i + 2]?.id ?? null)
            : null;
    return actions.moveModel(id, before);
  },
  editModel: (
    id: string,
    patch: { name?: string; description?: string; embedder?: string; vocoder?: string },
  ) =>
    run(async () => {
      await client.patchModel(id, patch);
      await refreshModels();
      return true;
    }),
  deleteModel: (id: string) =>
    run(async () => {
      const r = await client.deleteModel(id);
      set({ status: r.status });
      await Promise.all([refreshModels(), refreshSettings(), refreshCache()]);
    }),
  setIndex: (id: string, file: File | null) =>
    run(async () => {
      if (file) await client.putIndex(id, file);
      else await client.deleteIndex(id);
      await refreshModels();
    }),
  setIcon: (id: string, file: File | null) =>
    run(async () => {
      if (file) await client.putIcon(id, file);
      else await client.deleteIcon(id);
      await refreshModels();
    }),
  clearCache: () =>
    run(async () => {
      set({ cache: await client.clearCache() });
    }),
  reloadDevices: () => run(refreshDevices),
  downloadSharedModels: () => run(() => client.downloadSharedModels()),
};
