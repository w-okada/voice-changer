import { useEffect, useRef, useState } from "react";
import type { AudioDevice, DeviceError, ExclusiveInfo } from "../api/types";
import { FieldRow, Rows, Slider } from "../components/Slider";
import { Tip } from "../components/Tip";
import { actions, useStore, useT } from "../store";

/**
 * エンジンを作っている間の表示。サーバは進み具合そのものを測れないので、「見込みの時間に対する経過」をバーにする。
 * 見込みなので 95 % で止めて、完了 (状態が変わる) を待つ。古いサーバ (`status.build` が無い) では、動きだけのバー。
 */
function BuildProgress() {
  const t = useT();
  const build = useStore((s) => s.status?.build ?? null);
  const [now, setNow] = useState(() => Date.now());
  // サーバとこの画面の時計がずれていても動くように、最初に見た時点を基準にする
  const seen = useRef<{ started: number; at: number } | null>(null);
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 100);
    return () => clearInterval(id);
  }, []);
  if (!build) {
    return (
      <div className="stack tight" data-testid="loading">
        <span className="muted">{t("rebuilding")}</span>
        <progress />
      </div>
    );
  }
  if (seen.current?.started !== build.started_unix_ms) {
    // 見始めた時点で、サーバの時計で測った経過 (ずれが大きければ 0 から)
    const lag = Date.now() - build.started_unix_ms;
    seen.current = { started: build.started_unix_ms, at: Date.now() - (lag >= 0 && lag < 5000 ? lag : 0) };
  }
  const elapsed = Math.max(0, now - seen.current.at);
  const ratio = Math.min(0.95, elapsed / Math.max(1, build.expected_ms));
  const left = Math.ceil((build.expected_ms - elapsed) / 1000);
  return (
    <div className="stack tight" data-testid="loading">
      <span className="muted">
        {build.stage === "opening_devices" ? t("buildDevices") : t("buildLoading")}{" "}
        <span data-testid="build-estimate">
          {left > 0 ? t("buildEstimate", { sec: left }) : t("buildOver")}
        </span>
      </span>
      <progress max={1} value={ratio} title={t("buildEstimateNote")} data-testid="build-bar" />
      {build.reason === "compile" ? <span className="muted small">{t("buildCompile")}</span> : null}
    </div>
  );
}

/** デバイスを開けなかったときの案内: 種別ごとの説明と、「共有に切り替える」「排他モードを無効にする」「もう一度試す」。 */
export function DeviceErrorNotice(props: { error: DeviceError }) {
  const t = useT();
  const e = props.error;
  const direction = t(
    e.direction === "input" ? "dirInput" : e.direction === "monitor" ? "dirMonitor" : "dirOutput",
  );
  // 排他モードでの失敗は、理由ごとに専用の説明にする (共有モードの説明は当てはまらない)
  const exclusive = !!e.exclusive && e.direction !== "monitor";
  const key = exclusive
    ? e.kind === "device_busy"
      ? "errExclusiveBusy"
      : e.kind === "exclusive_not_allowed"
        ? "errExclusiveNotAllowed"
        : e.kind === "device_unsupported_config"
          ? "errExclusiveUnsupported"
          : "errExclusiveOther"
    : e.kind === "device_busy"
      ? "errBusy"
      : e.kind === "device_unsupported_config"
        ? "errUnsupported"
        : e.kind === "device_not_found"
          ? "errNotFound"
          : "errOther";
  const field =
    e.direction === "input" ? "input_device" : e.direction === "monitor" ? "monitor_device" : "output_device";
  // 主の経路の失敗は止まっているので「開始」し直す。モニタは経路を入れ直すだけで開き直る
  const retry = async (device: string | null) => {
    if (e.direction === "monitor") {
      await actions.route({ monitor_device: null });
      await actions.route({ monitor_device: device ?? e.device });
    } else {
      if (device) await actions.route({ [field]: device });
      await actions.start();
    }
  };
  // その向きの排他モードをやめて (共有モードで) 始め直す
  const disableExclusive = async () => {
    await actions.route(e.direction === "input" ? { input_exclusive: false } : { output_exclusive: false });
    await actions.start();
  };
  return (
    <div className="notice error stack tight" role="alert" data-testid={`device-error-${e.direction}`}>
      <span>{t(key, { direction })}</span>
      <span className="muted small">{e.message}</span>
      <div className="row">
        {e.suggest ? (
          <button onClick={() => void retry(e.suggest)} data-testid="switch-shared">
            {t("switchToShared")}
          </button>
        ) : null}
        {exclusive ? (
          <button onClick={() => void disableExclusive()} data-testid="disable-exclusive">
            {t("disableExclusive")}
          </button>
        ) : null}
        <button onClick={() => void retry(null)} data-testid="try-again">
          {t("tryAgain")}
        </button>
      </div>
    </div>
  );
}

/** 開始 / 停止 (いまの状態に当たるほうを押された見た目にする)、パススルー。 */
export function MainControls() {
  const t = useT();
  const status = useStore((s) => s.status);
  const settings = useStore((s) => s.settings);
  const busy = useStore((s) => s.busy > 0);
  const models = useStore((s) => s.models);
  if (!status || !settings) return null;
  // 共用モデル: HuBERT は必ず、F0 ありのモデルには AstraF0 か RMVPE のどちらかも要る (選ばれたほうを用意できるまでは、
  // もう一方で動く)。そろうまでは開始できない (サーバも 409 で断る)
  // (古いサーバには shared_models が無い。そのときは制限しない)
  const sm = status.shared_models as typeof status.shared_models | undefined;
  const model = models.find((m) => m.id === settings.model_id);
  const hubertBusy = sm?.hubert.state === "downloading" || sm?.hubert.state === "verifying";
  const f0Ready = sm?.rmvpe.state === "ready" || sm?.astraf0?.state === "ready";
  // ContentVec 以外の特徴抽出モデルで学習されたモデルは、hubert_base.pt の代わりにそれを使う
  const embedder = model?.embedder && model.embedder !== "contentvec" ? model.embedder : null;
  const features = embedder ? sm?.embedders?.find((e) => e.name === embedder) : sm?.hubert;
  const sharedReady =
    sm === undefined || (!hubertBusy && features?.state === "ready" && (model?.has_f0 === false || f0Ready));
  const state = status.state;
  const active = state === "running" || state === "loading";
  return (
    <section className="card">
      <div className="row between">
        <h2>{t("mainControls")}</h2>
        <div className="row">
          <span className="pill">{settings.global.backend}</span>
          {status.engine ? <span className="pill">{status.engine.sample_rate / 1000}k</span> : null}
          {embedder ? <span className="pill">{embedder}</span> : null}
          {model?.vocoder && model.vocoder !== "HiFi-GAN" ? (
            <span className="pill">{model.vocoder}</span>
          ) : null}
        </div>
      </div>
      <div className="row">
        <button
          className="primary"
          data-testid="start"
          data-active={active}
          aria-pressed={active}
          disabled={busy || active || settings.model_id === null || !sharedReady}
          onClick={() => void actions.start()}
        >
          {state === "loading" ? t("starting") : t("start")}
        </button>
        <button
          className="primary"
          data-testid="stop"
          data-active={!active}
          aria-pressed={!active}
          disabled={busy || !active}
          onClick={() => void actions.stop()}
        >
          {t("stop")}
        </button>
        <button
          aria-pressed={settings.global.passthrough}
          data-active={settings.global.passthrough}
          onClick={() => void actions.patch({ passthrough: !settings.global.passthrough })}
        >
          {t("passthrough")}
        </button>
        {/* 丸印の色。緑: 変換中、黄: 準備中、グレー: 停止中、赤: エラー */}
        <span className="row tight" data-testid="engine-state">
          <span
            className="dot"
            data-state={{ stopped: "idle", loading: "wait", running: "ok", error: "error" }[state]}
          />
          {t(
            (
              {
                stopped: "stateStopped",
                loading: "stateLoading",
                running: "stateRunning",
                error: "stateError",
              } as const
            )[state],
          )}
        </span>
      </div>
      {state === "loading" ? <BuildProgress /> : null}
      {settings.model_id === null ? <p className="muted">{t("selectModelFirst")}</p> : null}
      {!sharedReady ? (
        <p className="muted" data-testid="shared-waiting">
          {t("sharedWaiting")}
        </p>
      ) : null}
      {status.device_error ? (
        <DeviceErrorNotice error={status.device_error} />
      ) : status.last_error ? (
        <div className="notice error" role="alert" data-testid="last-error">
          {status.last_error}
        </div>
      ) : null}
    </section>
  );
}

/** デバイスの選択肢の表示名: 機器名 + 方式。 */
export function deviceLabel(d: AudioDevice, input: boolean, t: ReturnType<typeof useT>): string {
  if (d.mode === "default") {
    const now = input ? d.current_input : d.current_output;
    return now ? t("modeDefaultNow", { name: now }) : t("modeDefault");
  }
  if (d.mode === "shared") return `${d.name} (${t("modeShared")})`;
  if (d.mode === "direct") return `${d.name} (${t("modeDirect")})`;
  // 古いサーバ、Windows / macOS、ALSA の PCM 名そのまま
  return d.mode === "raw" ? `${d.id} — ${d.name}` : d.name;
}

export function DeviceSelect(props: {
  label: string;
  testId: string;
  input: boolean;
  value: string | null;
  /** 「なし」を選べる (モニタ)。 */
  none?: string;
  disabled?: boolean;
  /** 選べない機器 (主の出力と同じ機器) の判定。 */
  blocked?: (d: AudioDevice) => boolean;
  note?: string | null;
  onChange: (id: string | null) => void;
}) {
  const t = useT();
  const devices = useStore((s) => s.devices);
  const list = devices.filter((d) => (props.input ? d.input : d.output));
  // 既定 (null) は、一覧に default の項目があればそれ、無ければ先頭に「既定」を足す
  const hasDefault = list.some((d) => d.id === "default");
  const value = props.value ?? (props.none !== undefined ? "" : hasDefault ? "default" : "");
  const known = value === "" || list.some((d) => d.id === value);
  return (
    <label className="field" data-disabled={props.disabled ? "true" : undefined}>
      <span>{props.label}</span>
      <select
        value={value}
        disabled={props.disabled}
        data-testid={props.testId}
        onChange={(e) =>
          props.onChange(
            e.target.value === "" || (e.target.value === "default" && props.none === undefined)
              ? null
              : e.target.value,
          )
        }
      >
        {props.none !== undefined ? <option value="">{props.none}</option> : null}
        {props.none === undefined && !hasDefault ? <option value="">{t("defaultDevice")}</option> : null}
        {!known ? <option value={value}>{t("savedDevice", { id: value })}</option> : null}
        {list.map((d) => {
          const blocked = props.blocked?.(d) ?? false;
          return (
            <option key={d.id} value={d.id} disabled={blocked}>
              {deviceLabel(d, props.input, t)}
              {blocked ? ` — ${t("sameAsOutput")}` : ""}
            </option>
          );
        })}
      </select>
      {props.note ? <span className="muted small">{props.note}</span> : null}
    </label>
  );
}

/** モニタに選べない機器の判定: 主の出力 (直接のとき) と同じ機器で、どちらかが「直接」のもの (共有どうしは選べる)。 */
export function useMonitorBlocked(): (d: AudioDevice) => boolean {
  const route = useStore((s) => s.status?.route ?? null);
  const devices = useStore((s) => s.devices);
  const output = devices.find((d) => d.id === (route?.output_device ?? "default"));
  // 排他モードの主の出力が既定のデバイスのとき: 一覧の中の既定の出力も選べない (同じデバイスを 2 つ目として開けない)
  const exclusiveDefault =
    route?.output === "speaker" && route.output_exclusive === true && route.output_device === null;
  return (d) =>
    (exclusiveDefault && d.default_output) ||
    (route?.output === "speaker" &&
      output !== undefined &&
      (d.id === output.id ||
        (!!d.device && d.device === output.device && (d.mode === "direct" || output.mode === "direct"))));
}

/** 排他モードの切り替え (音声設定のデバイスの下に置く)。説明は「i」印のツールチップ。 */
export function ExclusiveCheck(props: {
  testId: string;
  checked: boolean;
  disabled?: boolean;
  onChange: (on: boolean) => void;
}) {
  const t = useT();
  return (
    <div className="row" data-disabled={props.disabled ? "true" : undefined}>
      <label className="check">
        <input
          type="checkbox"
          checked={props.checked}
          disabled={props.disabled}
          data-testid={props.testId}
          onChange={(e) => props.onChange(e.target.checked)}
        />
        <span>{t("exclusiveMode")}</span>
      </label>
      <Tip tip={t("exclusiveModeHelp")} className="row-mark" testId={`${props.testId}-help`}>
        <span aria-hidden="true">i</span>
      </Tip>
    </div>
  );
}

/** 排他モードで開いていることを示す小さな印。構成 (レート、形式、周期) は title で読める。 */
function ExclusiveBadge(props: { info: ExclusiveInfo; testId: string }) {
  const t = useT();
  const i = props.info;
  return (
    <span
      className="pill"
      data-testid={props.testId}
      title={t("exclusiveOpened", {
        rate: i.sample_rate,
        channels: i.channels,
        format: i.format,
        period: i.period_ms.toFixed(2),
        frames: i.buffer_frames,
      })}
    >
      {t("exclusiveBadge")}
    </span>
  );
}

/** 表示だけの 1 行: 「入力  機器名 (方式)」。長い名前は省略し、全体はツールチップ (title) で読める。 */
function DeviceLine(props: {
  label: string;
  value: string;
  testId: string;
  error?: boolean;
  exclusive?: ExclusiveInfo | null;
}) {
  const t = useT();
  return (
    <div className="device-line" data-testid={props.testId} data-error={props.error ? "true" : undefined}>
      <span className="muted">{props.label}</span>
      <span className="device-name" title={props.value}>
        {props.value}
      </span>
      {props.error ? (
        <span className="danger small">{t("deviceError")}</span>
      ) : props.exclusive ? (
        <ExclusiveBadge info={props.exclusive} testId={`${props.testId}-exclusive`} />
      ) : null}
    </div>
  );
}

/**
 * 入力 / 出力。1 段目で「直接」(サーバの PC のデバイス) か「ネットワーク」かを選ぶ。2 段目以降は、いま選ばれている
 * 入力・出力・モニタのデバイスの表示だけ (選ぶのは「音声設定」のダイアログ)。入力と出力を別々に切り替える操作は、この画面では
 * 出さない (API は入力と出力を独立に持つ。混在した状態のときは、どちらのボタンも押されていない見た目になる)。
 */
export function RouteCard(props: { onAudio: () => void }) {
  const t = useT();
  const status = useStore((s) => s.status);
  const devices = useStore((s) => s.devices);
  const net = useStore((s) => s.net);
  if (!status) return null;
  const route = status.route;
  const direct = route.input === "mic" && route.output === "speaker";
  const network = route.input === "ws" && route.output === "ws";
  const hasMonitor = "monitor_device" in route;
  const browserClient = network && net.support.audio && net.enabled;
  // サーバの PC のデバイスの表示名 (null = 既定)
  const serverName = (id: string | null | undefined, input: boolean) => {
    const d = devices.find((x) => x.id === (id ?? "default") && (input ? x.input : x.output));
    return d ? deviceLabel(d, input, t) : (id ?? t("defaultDevice"));
  };
  const browserName = (id: string | null, list: { id: string; label: string }[], none: string) =>
    id === null ? none : list.find((d) => d.id === id)?.label || t("savedDevice", { id: id.slice(0, 12) });
  const failed = status.device_error?.direction;
  return (
    <section className="card">
      <div className="row between">
        <h2>{t("io")}</h2>
        <button onClick={props.onAudio} data-testid="open-audio">
          {t("audioSettings")}
        </button>
      </div>
      <div className="stack tight">
        <div className="mode-row">
          <span className="mode-label">{t("ioMode")}</span>
          <div className="segmented">
            <button
              data-active={direct}
              aria-pressed={direct}
              data-testid="io-direct"
              onClick={() => void actions.route({ input: "mic", output: "speaker" })}
            >
              {t("ioDirect")}
            </button>
            <button
              data-active={network}
              aria-pressed={network}
              data-testid="io-network"
              onClick={() => void actions.route({ input: "ws", output: "ws" })}
            >
              {t("ioNetwork")}
            </button>
          </div>
        </div>
        <p className="muted small">{network ? t("ioNetworkHelp") : direct ? t("ioDirectHelp") : ""}</p>
      </div>
      <div className="device-lines">
        <h3 data-testid="devices-of">{browserClient ? t("browserDevices") : t("serverDevices")}</h3>
        {browserClient ? (
          <>
            <DeviceLine
              label={t("deviceInput")}
              testId="line-input"
              value={browserName(net.inputId, net.inputs, t("netDefault"))}
            />
            <DeviceLine
              label={t("deviceOutput")}
              testId="line-output"
              value={browserName(net.outputId, net.outputs, t("netDefault"))}
            />
            <DeviceLine
              label={t("deviceMonitor")}
              testId="line-monitor"
              value={browserName(net.monitorId, net.outputs, t("monitorNone"))}
            />
          </>
        ) : (
          <>
            <DeviceLine
              label={t("deviceInput")}
              testId="line-input"
              error={failed === "input"}
              exclusive={route.input === "mic" ? status.input_exclusive : null}
              value={route.input === "mic" ? serverName(route.input_device, true) : t("externalClient")}
            />
            <DeviceLine
              label={t("deviceOutput")}
              testId="line-output"
              error={failed === "output"}
              exclusive={route.output === "speaker" ? status.output_exclusive : null}
              value={
                route.output === "speaker" ? serverName(route.output_device, false) : t("externalClient")
              }
            />
            {hasMonitor ? (
              <DeviceLine
                label={t("deviceMonitor")}
                testId="line-monitor"
                error={!!status.monitor_error}
                value={route.monitor_device ? serverName(route.monitor_device, false) : t("monitorNone")}
              />
            ) : null}
          </>
        )}
      </div>
      {!browserClient && status.monitor_error ? (
        <DeviceErrorNotice error={status.monitor_error} />
      ) : !browserClient && status.monitor_warning ? (
        <p className="notice small" role="alert">
          {status.monitor_warning}
        </p>
      ) : null}
      {network && !net.support.audio ? (
        <p className="notice small" data-testid="net-insecure">
          {net.support.reason === "insecure" ? t("netInsecure") : t("netUnsupported")}
        </p>
      ) : null}
      {net.running && net.stats ? (
        <p className="muted small" data-testid="net-running">
          {t("netRunning", { inRate: net.stats.inRate, outRate: net.stats.outRate })}
        </p>
      ) : network ? (
        <p className="muted small" data-testid="ws-client">
          {status.ws
            ? t("wsConnected", { inRate: status.ws.in_sample_rate, outRate: status.ws.out_sample_rate })
            : t("wsWaiting")}
        </p>
      ) : null}
      {net.error ? (
        <p className="notice error small" role="alert" data-testid="net-error">
          {t("netError", { message: net.error })}
        </p>
      ) : null}
    </section>
  );
}

export function GainsCard() {
  const t = useT();
  const g = useStore((s) => s.settings?.global);
  const monitorOn = useStore(
    (s) =>
      (s.status?.route.input === "ws" && s.status.route.output === "ws" ? !!s.net.monitorId : false) ||
      !!s.status?.route.monitor_device,
  );
  if (!g) return null;
  return (
    <details className="card" open>
      <summary>{t("gains")}</summary>
      <Rows>
        <Slider
          label={t("inputGain")}
          value={g.input_gain_db}
          min={-60}
          max={24}
          step={1}
          onChange={(v) => void actions.patch({ input_gain_db: v })}
        />
        <Slider
          label={t("outputGain")}
          value={g.output_gain_db}
          min={-60}
          max={24}
          step={1}
          onChange={(v) => void actions.patch({ output_gain_db: v })}
        />
        {g.monitor_gain_db !== undefined ? (
          <Slider
            label={t("monitorGain")}
            disabled={!monitorOn}
            value={g.monitor_gain_db}
            min={-60}
            max={24}
            step={1}
            onChange={(v) => void actions.patch({ monitor_gain_db: v })}
          />
        ) : null}
      </Rows>
    </details>
  );
}

/**
 * 品質のまとめ設定。文脈を長くするほど特徴と音高の推定が安定し、つなぎ目の探索幅を 1 周期より広くすると低い声 (100 Hz 以下) でも
 * 波形がそろう。計算量は (文脈 + チャンク + つなぎ) ÷ チャンク に比例するので、文脈と一緒にチャンクも長くして、負荷ではなく遅延で払う。
 */
const QUALITY = {
  qualityFast: { chunk_sec: 0.08, context_sec: 0.4, sola_sec: 0.01 },
  qualityBalanced: { chunk_sec: 0.16, context_sec: 1, sola_sec: 0.02 },
  qualityHigh: { chunk_sec: 0.3, context_sec: 2, sola_sec: 0.02 },
} as const;
type Quality = keyof typeof QUALITY;
const QUALITIES = Object.keys(QUALITY) as Quality[];

/** 選択中のモデルごとの設定。 */
export function TuningCard() {
  const t = useT();
  const settings = useStore((s) => s.settings);
  const models = useStore((s) => s.models);
  const applied = useStore((s) => s.applied);
  const model = models.find((m) => m.id === settings?.model_id) ?? null;
  const ms = settings?.model ?? null;
  const off = ms === null;
  const v = ms ?? {
    pitch_shift: 0,
    index_ratio: 0,
    chunk_sec: 0.08,
    context_sec: 0.4,
    speaker_id: 0,
    protect: 0.5,
  };
  // 補足は行の下に書かず、ラベルの横の印のツールチップに出す。変更の直後は、反映の結果を出して印を目立たせる
  const effect = (key: string) =>
    applied[key] === "rebuild"
      ? t("appliedRebuild")
      : applied[key] === "immediate"
        ? t("appliedImmediate")
        : undefined;
  const flash = (key: string) => applied[key] !== undefined;
  const quality = QUALITIES.find((q) => {
    const p = QUALITY[q];
    return (
      p.chunk_sec === v.chunk_sec &&
      p.context_sec === v.context_sec &&
      p.sola_sec === settings?.global.sola_sec
    );
  });
  return (
    <details className="card" open>
      <summary>{t("tuning")}</summary>
      <div className="stack">
        <h3>{t("modelParameters")}</h3>
        {off ? <p className="muted">{t("selectModelFirst")}</p> : null}
        <Rows>
          <Slider
            label={t("pitchShift")}
            value={v.pitch_shift}
            min={-24}
            max={24}
            step={1}
            disabled={off || model?.has_f0 === false}
            testId="pitch"
            note={effect("pitch_shift")}
            flash={flash("pitch_shift")}
            onChange={(x) => void actions.patch({ pitch_shift: x })}
          />
          <Slider
            label={t("indexRatio")}
            value={v.index_ratio}
            min={0}
            max={1}
            step={0.05}
            digits={2}
            disabled={off || !model?.has_index}
            testId="index-ratio"
            note={model && !model.has_index ? t("indexMissing") : effect("index_ratio")}
            flash={flash("index_ratio")}
            onChange={(x) => void actions.patch({ index_ratio: x })}
          />
          <Slider
            label={t("protect")}
            value={v.protect}
            min={0}
            max={0.5}
            step={0.01}
            digits={2}
            disabled={off || !model?.has_index || model?.has_f0 === false}
            note={effect("protect")}
            flash={flash("protect")}
            onChange={(x) => void actions.patch({ protect: x })}
          />
          <FieldRow wide label={t("quality")} note={`${t("qualityHelp")} ${t("rebuildNote")}`}>
            {(labelId) => (
              <select
                value={quality ?? ""}
                disabled={off}
                aria-labelledby={labelId}
                onChange={(e) => {
                  const q = QUALITIES.find((x) => x === e.target.value);
                  if (q) void actions.patch({ ...QUALITY[q] });
                }}
                data-testid="quality"
              >
                {quality ? null : <option value="">{t("qualityCustom")}</option>}
                {QUALITIES.map((q) => (
                  <option key={q} value={q}>
                    {t(q)}
                  </option>
                ))}
              </select>
            )}
          </FieldRow>
          <Slider
            label={t("chunkLength")}
            value={v.chunk_sec}
            min={0.02}
            max={0.5}
            step={0.01}
            digits={2}
            disabled={off}
            testId="chunk"
            note={effect("chunk_sec") ?? t("rebuildNote")}
            flash={flash("chunk_sec")}
            onChange={(x) => void actions.patch({ chunk_sec: Math.round(x * 100) / 100 })}
          />
          <Slider
            label={t("contextLength")}
            value={v.context_sec}
            min={0}
            max={2}
            step={0.05}
            digits={2}
            disabled={off}
            note={effect("context_sec") ?? t("rebuildNote")}
            flash={flash("context_sec")}
            onChange={(x) => void actions.patch({ context_sec: Math.round(x * 100) / 100 })}
          />
          {model && model.n_speakers > 1 ? (
            <FieldRow label={t("speakerId")}>
              {(labelId) => (
                <select
                  value={v.speaker_id}
                  aria-labelledby={labelId}
                  onChange={(e) => void actions.patch({ speaker_id: Number(e.target.value) })}
                  data-testid="speaker"
                >
                  {Array.from({ length: model.n_speakers }, (_, i) => (
                    <option key={i} value={i}>
                      {i}
                    </option>
                  ))}
                </select>
              )}
            </FieldRow>
          ) : null}
        </Rows>
      </div>
    </details>
  );
}
