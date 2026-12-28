import { useEffect, useState } from "react";
import type { BackendName, F0Estimator, GpuRuntimeInfo, LiteMode, Precision } from "../api/types";
import { Dialog } from "../components/Dialog";
import { RangeSlider, Rows, Slider } from "../components/Slider";
import { DeviceErrorNotice, DeviceSelect, ExclusiveCheck, useMonitorBlocked } from "./Controls";
import { actions, client, dismissHint, netActions, refreshCache, run, useStore, useT } from "../store";

/**
 * ノイズ対策 (音声設定の末尾。入力がサーバのデバイスでもブラウザでも効く)。見出しを押すと、3 つの処理
 * (フィルタ / ノイズゲート / 音量調整) の切り替えが開く。どれかが有効なら、はじめから開いておく。
 * それぞれの数値は、その処理が有効のときだけ出す。
 */
function NoiseSection() {
  const t = useT();
  const g = useStore((s) => s.settings?.global);
  const noise = useStore((s) => (s.status?.state === "running" ? s.status.noise : undefined));
  // サーバ側の全体の切り替え (noise_control) は画面に出さない: 個別の切り替えを入れるときに、一緒に有効にする
  const on = (key: "noise_filter" | "noise_gate" | "level_match") =>
    g?.noise_control === true && g[key] === true;
  const [open, setOpen] = useState(() => on("noise_filter") || on("noise_gate") || on("level_match"));
  if (!g || g.noise_control === undefined) return null;
  const check = (key: "noise_filter" | "noise_gate" | "level_match", label: string, help: string) => (
    <>
      <label className="check">
        <input
          type="checkbox"
          checked={on(key)}
          data-testid={key.replace(/_/g, "-")}
          onChange={(e) =>
            void actions.patch(
              g.noise_control
                ? { [key]: e.target.checked }
                : // 全体が無効だった: ほかの 2 つが勝手に有効にならないよう、まとめて設定する
                  {
                    noise_control: true,
                    noise_filter: false,
                    noise_gate: false,
                    level_match: false,
                    [key]: e.target.checked,
                  },
            )
          }
        />
        <span>{label}</span>
        {key === "noise_gate" && on(key) && noise?.gate_closed ? (
          <span className="pill" data-testid="gate-closed">
            {t("noiseGateClosed")}
          </span>
        ) : null}
      </label>
      <span className="muted small">{help}</span>
    </>
  );
  return (
    <details
      className="section"
      open={open}
      data-testid="noise-section"
      onToggle={(e) => setOpen(e.currentTarget.open)}
    >
      <summary>{t("noiseControl")}</summary>
      <div className="stack tight">
        <span className="muted small">{t("noiseControlHelp")}</span>
        {check("noise_filter", t("noiseFilter"), t("noiseFilterHelp"))}
        {on("noise_filter") ? (
          <Rows>
            <RangeSlider
              label={t("passbandHz")}
              note={t("passbandHelp")}
              low={g.highpass_hz ?? 100}
              high={g.lowpass_hz ?? 8000}
              min={20}
              split={1000}
              max={8000}
              round={(v) => {
                const step = v < 100 ? 5 : v < 1000 ? 10 : 100;
                return Math.round(v / step) * step;
              }}
              lowLabel={t("highpassHz")}
              highLabel={t("lowpassHz")}
              testId="passband"
              onLow={(v) => void actions.patch({ highpass_hz: v })}
              onHigh={(v) => void actions.patch({ lowpass_hz: v })}
            />
          </Rows>
        ) : null}
        {check("noise_gate", t("noiseGate"), t("noiseGateHelp"))}
        {on("noise_gate") ? (
          <>
            <Rows>
              <Slider
                label={t("noiseGateDb")}
                value={g.noise_gate_db ?? -60}
                min={-100}
                max={0}
                step={1}
                testId="noise-gate-db"
                onChange={(v) => void actions.patch({ noise_gate_db: v })}
              />
            </Rows>
            {noise ? (
              <span className="muted small" data-testid="noise-level">
                {t("noiseGateLevel", { db: Math.max(-120, noise.level_db).toFixed(0) })}
              </span>
            ) : null}
          </>
        ) : null}
        {check("level_match", t("levelMatch"), t("levelMatchHelp"))}
        {on("level_match") ? (
          <Rows>
            <Slider
              label={t("levelMatchRate")}
              note={t("levelMatchRateHelp")}
              // 画面では「合わせる強さ」で見せる (サーバの level_match_rate は、その逆: モデルの音量を残す割合)
              value={Math.round((1 - (g.level_match_rate ?? 0)) * 100)}
              min={0}
              max={100}
              step={5}
              testId="level-match-strength"
              onChange={(v) => void actions.patch({ level_match_rate: 1 - v / 100 })}
            />
          </Rows>
        ) : null}
      </div>
    </details>
  );
}

export function bytes(n: number): string {
  if (n >= 1 << 30) return `${(n / (1 << 30)).toFixed(2)} GB`;
  return `${(n / (1 << 20)).toFixed(0)} MB`;
}

function BrowserSelect(props: {
  label: string;
  testId: string;
  list: { id: string; label: string }[];
  value: string | null;
  none?: string;
  disabled?: boolean;
  note?: string | null;
  onChange: (id: string | null) => void;
}) {
  const t = useT();
  const known = props.value === null || props.list.some((d) => d.id === props.value);
  return (
    <label className="field" data-disabled={props.disabled ? "true" : undefined}>
      <span>{props.label}</span>
      <select
        value={props.value ?? ""}
        disabled={props.disabled}
        data-testid={props.testId}
        onChange={(e) => props.onChange(e.target.value || null)}
      >
        <option value="">{props.none ?? t("netDefault")}</option>
        {!known && props.value ? (
          <option value={props.value}>{t("savedDevice", { id: props.value.slice(0, 12) })}</option>
        ) : null}
        {props.list.map((d, i) => (
          <option key={d.id} value={d.id}>
            {d.label || `#${i + 1}`}
          </option>
        ))}
      </select>
      {props.note ? <span className="muted small">{props.note}</span> : null}
    </label>
  );
}

/**
 * 音声設定: デバイスの選択はここでだけ行う (メイン画面は表示だけ)。入力・出力・モニタの順。
 * 「直接」のときはサーバの PC のデバイス、「ネットワーク」のときはこのブラウザのデバイス。ゲインはメイン画面の「ゲイン」にある。
 */
export function AudioDialog(props: { onClose: () => void }) {
  const t = useT();
  const status = useStore((s) => s.status);
  const net = useStore((s) => s.net);
  // 排他モードの切り替えは、使えるサーバ (Windows) のときだけ出す
  const canExclusive = useStore((s) => s.info?.capabilities.exclusive_mode === true);
  const blocked = useMonitorBlocked();
  if (!status) return null;
  const route = status.route;
  const network = route.input === "ws" && route.output === "ws";
  const hasMonitor = "monitor_device" in route;
  const origin = (client.baseUrl || window.location.origin).replace(/^http/, "ws");
  const browserClient = network && net.support.audio && net.enabled;
  const serverMonitor = hasMonitor ? (
    <>
      <DeviceSelect
        label={t("deviceMonitor")}
        testId="monitor-device"
        input={false}
        value={route.monitor_device ?? null}
        none={t("monitorNone")}
        blocked={blocked}
        note={status.monitor_device ? t("openDevice", { name: status.monitor_device }) : t("monitorHelp")}
        onChange={(id) => void actions.route({ monitor_device: id })}
      />
      {status.monitor_error ? (
        <DeviceErrorNotice error={status.monitor_error} />
      ) : status.monitor_warning ? (
        <p className="notice small" role="alert">
          {status.monitor_warning}
        </p>
      ) : null}
    </>
  ) : null;
  return (
    <Dialog title={t("audioSettings")} onClose={props.onClose}>
      {network ? (
        <>
          {net.support.audio ? (
            <>
              <h3>{t("browserDevices")}</h3>
              <label className="check">
                <input
                  type="checkbox"
                  checked={net.enabled}
                  disabled={net.running}
                  data-testid="net-enabled"
                  onChange={(e) => netActions.enable(e.target.checked)}
                />
                <span>{t("netEnabled")}</span>
              </label>
              <p className="muted small">{t("netEnabledHelp")}</p>
              {net.enabled && !net.named ? (
                <div className="row">
                  <span className="muted small">{t("netNoPermission")}</span>
                  <button onClick={() => void netActions.permit()} data-testid="net-permit">
                    {t("netPermit")}
                  </button>
                </div>
              ) : null}
              <BrowserSelect
                label={t("deviceInput")}
                testId="net-input"
                list={net.inputs}
                value={net.inputId}
                disabled={net.running || !net.enabled}
                onChange={(id) => netActions.select("inputId", id)}
              />
              <BrowserSelect
                label={t("deviceOutput")}
                testId="net-output"
                list={net.outputs}
                value={net.outputId}
                disabled={net.running || !net.enabled || !net.support.sinkId}
                note={net.support.sinkId ? null : t("netNoSink")}
                onChange={(id) => netActions.select("outputId", id)}
              />
              <BrowserSelect
                label={t("netMonitor")}
                testId="net-monitor"
                list={net.outputs}
                value={net.monitorId}
                none={t("monitorNone")}
                disabled={net.running || !net.enabled || !net.support.sinkId}
                onChange={(id) => netActions.select("monitorId", id)}
              />
              <div className="stack tight">
                <h3>{t("netProcessing")}</h3>
                {(["echoCancellation", "noiseSuppression", "autoGainControl"] as const).map((key) => (
                  <label className="check" key={key}>
                    <input
                      type="checkbox"
                      checked={net[key]}
                      disabled={net.running || !net.enabled}
                      onChange={(e) => netActions.toggle(key, e.target.checked)}
                    />
                    <span>{t(key)}</span>
                  </label>
                ))}
              </div>
            </>
          ) : (
            <div className="notice stack tight" data-testid="net-unavailable">
              <span>{net.support.reason === "insecure" ? t("netInsecure") : t("netUnsupported")}</span>
              {net.support.reason === "insecure" ? (
                <span className="muted small">{t("netInsecureFix")}</span>
              ) : null}
            </div>
          )}
          {browserClient ? null : (
            <>
              <h3>{t("serverDevices")}</h3>
              {serverMonitor}
            </>
          )}
          <dl className="info" data-testid="audio-info">
            <dt>{t("wsEndpoint")}</dt>
            <dd>
              {origin}/ws/audio
              <div className="muted small">{t("wsEndpointHelp")}</div>
              <div className="muted small">
                {status.ws
                  ? t("wsConnected", { inRate: status.ws.in_sample_rate, outRate: status.ws.out_sample_rate })
                  : t("notConnected")}
              </div>
            </dd>
          </dl>
        </>
      ) : (
        <>
          <h3 data-testid="audio-info">{t("serverDevices")}</h3>
          <DeviceSelect
            label={t("deviceInput")}
            testId="input-device"
            input
            value={route.input_device}
            disabled={route.input !== "mic"}
            note={
              route.input === "mic" && status.input_device
                ? t("openDevice", { name: status.input_device })
                : null
            }
            onChange={(id) => void actions.route({ input_device: id })}
          />
          {canExclusive ? (
            <ExclusiveCheck
              testId="input-exclusive"
              checked={route.input_exclusive === true}
              disabled={route.input !== "mic"}
              onChange={(on) => void actions.route({ input_exclusive: on })}
            />
          ) : null}
          <DeviceSelect
            label={t("deviceOutput")}
            testId="output-device"
            input={false}
            value={route.output_device}
            disabled={route.output !== "speaker"}
            note={
              route.output === "speaker" && status.output_device
                ? t("openDevice", { name: status.output_device })
                : null
            }
            onChange={(id) => void actions.route({ output_device: id })}
          />
          {canExclusive ? (
            <ExclusiveCheck
              testId="output-exclusive"
              checked={route.output_exclusive === true}
              disabled={route.output !== "speaker"}
              onChange={(on) => void actions.route({ output_exclusive: on })}
            />
          ) : null}
          {serverMonitor}
          {status.device_error ? <DeviceErrorNotice error={status.device_error} /> : null}
          <p className="muted small">{t("modeHelp")}</p>
          <div className="row">
            <button onClick={() => void actions.reloadDevices()}>{t("reloadDevices")}</button>
          </div>
        </>
      )}
      <NoiseSection />
    </Dialog>
  );
}

/** バックエンド、精度、スレッド数、スリープの抑止、GPU キャッシュ。 */
export function AdvancedDialog(props: { onClose: () => void }) {
  const t = useT();
  const info = useStore((s) => s.info);
  const g = useStore((s) => s.settings?.global);
  const cache = useStore((s) => s.cache);
  const status = useStore((s) => s.status);
  const hintDismissed = useStore((s) => s.hintDismissed);
  useEffect(() => {
    refreshCache().catch(() => undefined);
  }, []);
  if (!info || !g) return null;
  const hint = !hintDismissed && g.backend !== info.recommended_backend;
  // この配布物に入っていないバックエンドは出さない (いま選ばれているものだけは、あれば出す)
  const shownBackends = info.backends.filter((b) => b.packaged !== false || b.name === g.backend);
  // 軽量化モード 2: 因果的 HuBERT は選んだときにサーバが取得する。選べないのは、サーバの起動時に場所を明示した
  // ファイルが無いときだけ。古いサーバ (info.lite2 が無い) では選択肢を出さない
  const lite2 = info.lite2;
  const lite2Selected = g.lite_mode === "lite2";
  // 選んでいても、GPU バックエンド、因果的 HuBERT を用意できるまでの間、ContentVec 以外のモデルでは、軽量化モード 1 と
  // 同じ動作になる
  const lite2File = status?.shared_models?.causal_huberts?.find((f) => f.name === "lite2");
  const lite2Note = !lite2Selected
    ? null
    : g.backend !== "cpu"
      ? t("liteMode2Gpu", { backend: g.backend })
      : status?.state === "running" && status.engine?.causal_hubert === false
        ? t(lite2File && lite2File.state !== "ready" ? "liteMode2Pending" : "liteMode2Model")
        : lite2File && lite2File.state !== "ready"
          ? t("liteMode2Pending")
          : null;
  // 選んだ推定方法のファイルを用意できるまでは、もう一方が使えればそれで動く
  const f0Selected = g.f0_estimator;
  const f0Names = { astraf0: "AstraF0", rmvpe: "RMVPE" };
  const f0Other: F0Estimator = f0Selected === "rmvpe" ? "astraf0" : "rmvpe";
  const f0Pending =
    f0Selected !== undefined &&
    status?.shared_models?.[f0Selected]?.state !== "ready" &&
    status?.shared_models?.[f0Other]?.state === "ready";
  return (
    <Dialog title={t("advancedSettings")} onClose={props.onClose}>
      {hint ? (
        <div className="notice row between" data-testid="backend-hint">
          <span>{t("recommendedBackend", { backend: info.recommended_backend })}</span>
          <span className="row">
            <button onClick={() => void actions.patch({ backend: info.recommended_backend })}>
              {t("useRecommended", { backend: info.recommended_backend })}
            </button>
            <button onClick={dismissHint}>{t("dismiss")}</button>
          </span>
        </div>
      ) : null}
      <label className="field">
        <span>{t("backend")}</span>
        <select
          value={g.backend}
          data-testid="backend"
          onChange={(e) => void actions.patch({ backend: e.target.value as BackendName })}
        >
          {shownBackends.map((b) => (
            <option key={b.name} value={b.name} disabled={!b.available}>
              {b.name}
              {b.available ? "" : ` (${t("backendUnavailable")})`}
            </option>
          ))}
        </select>
        <span className="muted small">{t("rebuildNote")}</span>
        {shownBackends
          .filter((b) => !b.available && b.reason)
          .map((b) => (
            <span className="muted small" key={b.name} data-testid={`backend-reason-${b.name}`}>
              {t("backendReason", { name: b.name, reason: b.reason ?? "" })}
            </span>
          ))}
      </label>
      <GpuRuntimeSection />
      <label className="field">
        <span>{t("precision")}</span>
        <select
          value={g.precision}
          onChange={(e) => void actions.patch({ precision: e.target.value as Precision })}
        >
          {["default", "fp32", "fp16"].map((p) => (
            <option key={p} value={p}>
              {p}
            </option>
          ))}
        </select>
      </label>
      {f0Selected !== undefined ? (
        <label className="field">
          <span>{t("f0Estimator")}</span>
          <select
            value={f0Selected}
            data-testid="f0-estimator"
            onChange={(e) => void actions.patch({ f0_estimator: e.target.value as F0Estimator })}
          >
            <option value="astraf0">{f0Names.astraf0}</option>
            <option value="rmvpe">{f0Names.rmvpe}</option>
          </select>
          <span className="muted small">{t("f0EstimatorHelp")}</span>
          {f0Pending ? (
            <span className="notice small" data-testid="f0-note">
              {t("f0EstimatorPending", { name: f0Names[f0Selected], other: f0Names[f0Other] })}
            </span>
          ) : null}
        </label>
      ) : null}
      {g.lite_mode !== undefined ? (
        <label className="field">
          <span>{t("liteMode")}</span>
          <select
            value={g.lite_mode}
            data-testid="lite-mode"
            onChange={(e) => void actions.patch({ lite_mode: e.target.value as LiteMode })}
          >
            <option value="original">{t("liteModeOriginal")}</option>
            <option value="lite1">{t("liteMode1")}</option>
            {lite2 || lite2Selected ? (
              <option value="lite2" disabled={!lite2?.available}>
                {t("liteMode2")}
              </option>
            ) : null}
          </select>
          <span className="muted small">{t("liteModeHelp")}</span>
          {lite2 || lite2Selected ? <span className="muted small">{t("liteMode2Help")}</span> : null}
          {lite2 && !lite2.available ? (
            <span className="muted small" data-testid="lite2-reason">
              {t("liteMode2FileMissing")}
            </span>
          ) : null}
          {lite2Note ? (
            <span className="notice small" data-testid="lite2-note">
              {lite2Note}
            </span>
          ) : null}
        </label>
      ) : null}
      <Rows>
        <Slider
          label={t("threads")}
          value={g.threads}
          min={1}
          max={Math.max(16, g.threads)}
          step={1}
          onChange={(v) => void actions.patch({ threads: v })}
        />
        <Slider
          label={t("crossfadeLength")}
          note={
            g.lite_mode !== "original"
              ? `${t("crossfadeHelp")} ${t("crossfadeHelpLite1")}`
              : t("crossfadeHelp")
          }
          value={Math.round(g.crossfade_sec * 1000)}
          min={10}
          max={Math.max(200, Math.round(g.crossfade_sec * 1000))}
          step={10}
          testId="crossfade"
          onChange={(v) => void actions.patch({ crossfade_sec: v / 1000 })}
        />
        <Slider
          label={t("solaRange")}
          note={t("solaHelp")}
          value={Math.round(g.sola_sec * 1000)}
          min={0}
          max={100}
          step={10}
          testId="sola"
          onChange={(v) => void actions.patch({ sola_sec: v / 1000 })}
        />
      </Rows>
      <label className="check">
        <input
          type="checkbox"
          checked={g.prevent_sleep}
          onChange={(e) => void actions.patch({ prevent_sleep: e.target.checked })}
        />
        <span>{t("preventSleep")}</span>
        {status?.sleep_inhibited ? <span className="pill">{t("sleepInhibited")}</span> : null}
      </label>
      {status?.sleep_inhibit_warning ? <p className="notice small">{status.sleep_inhibit_warning}</p> : null}
      <div className="stack tight">
        <h3>{t("gpuCache")}</h3>
        {cache ? (
          <p className="muted" data-testid="cache-usage">
            {t("gpuCacheUsage", {
              used: bytes(cache.total_bytes),
              max: bytes(cache.max_bytes),
              entries: cache.entries.length,
            })}
          </p>
        ) : null}
        <Rows>
          <Slider
            label={t("gpuCacheMax")}
            value={g.gpu_cache_max_gb}
            min={0}
            max={32}
            step={1}
            onChange={(v) => void actions.patch({ gpu_cache_max_gb: v })}
          />
        </Rows>
        <div className="row">
          <button onClick={() => void actions.clearCache()} data-testid="clear-cache">
            {t("clearCache")}
          </button>
        </div>
      </div>
    </Dialog>
  );
}

/**
 * GPU 用ライブラリ (NVIDIA の TensorRT / CUDA) の取得。対象外の OS のサーバ (gpu_runtime が無い) では何も出さない。
 * 取得は、利用者がボタンを押したときだけ始まる。進み具合はサーバの状態通知 (status.gpu_runtime) から。
 */
function GpuRuntimeSection() {
  const t = useT();
  const gr = useStore((s) => s.status?.gpu_runtime ?? null);
  const packaged = useStore((s) => {
    const b = s.info?.backends.find((x) => x.name === "tensorrt");
    return !!b && b.packaged !== false;
  });
  const [detail, setDetail] = useState<GpuRuntimeInfo | null>(null);
  const present = gr !== null;
  // 取得するものの一覧 (ライセンス、配布元) と取り出し先は、区画を出すときに 1 回だけ読む
  useEffect(() => {
    if (!present) return;
    client
      .gpuRuntime()
      .then(setDetail)
      .catch(() => undefined);
  }, [present]);
  if (!gr) return null;
  // OS に入っているライブラリで使えている: 取得は要らない。配布物に tensorrt が無い: 取得を勧めない
  if (gr.state === "missing" && (gr.backend_available || !packaged)) return null;
  const packages = detail?.packages ?? [];
  const total = gr.total || packages.reduce((sum, p) => sum + p.bytes, 0);
  const mb = (n: number) => (n / 1048576).toFixed(0);
  const download = () => void run(() => client.gpuRuntimeDownload());
  const cancel = () => void run(() => client.gpuRuntimeCancel());
  const path = detail?.path ? (
    <span className="muted small" style={{ overflowWrap: "anywhere" }}>
      {detail.path}
    </span>
  ) : null;
  return (
    <div className="stack tight" data-testid="gpu-runtime" data-state={gr.state}>
      <h3>{t("gpuRuntime")}</h3>
      {!gr.driver && !gr.backend_available ? (
        <p className="notice error" role="alert" data-testid="gpu-runtime-no-driver">
          {t("gpuRuntimeNoDriver")}
        </p>
      ) : null}
      {gr.state === "missing" ? (
        <>
          <p className="muted small">{t("gpuRuntimeIntro", { size: bytes(total) })}</p>
          {packages.length > 0 ? (
            <>
              <p className="small">
                {t("gpuRuntimeLicense")}{" "}
                {packages.map((p, i) => (
                  <span key={p.id}>
                    {i > 0 ? ", " : ""}
                    <a
                      href={p.license_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      data-testid={`gpu-runtime-license-${p.id}`}
                    >
                      {p.license}
                    </a>
                  </span>
                ))}
              </p>
              <p className="muted small">
                {t("gpuRuntimeSource")}{" "}
                {packages.map((p, i) => (
                  <span key={p.id}>
                    {i > 0 ? ", " : ""}
                    <a href={p.page} target="_blank" rel="noopener noreferrer">
                      {p.name} {p.version}
                    </a>
                  </span>
                ))}
              </p>
            </>
          ) : null}
          {path}
          <div className="row">
            {/* ライセンスの一覧を出せるまでは押せない (同意の対象を見せてから取得する) */}
            <button onClick={download} disabled={packages.length === 0} data-testid="gpu-runtime-download">
              {t("gpuRuntimeGet", { size: bytes(total) })}
            </button>
          </div>
        </>
      ) : gr.state === "downloading" || gr.state === "installing" ? (
        <>
          {gr.state === "downloading" ? <progress max={gr.total || 1} value={gr.bytes} /> : <progress />}
          <span className="muted small" data-testid="gpu-runtime-progress">
            {gr.state === "installing"
              ? t("gpuRuntimeInstalling")
              : `${mb(gr.bytes)} / ${mb(gr.total)} MB (${Math.floor(
                  (gr.bytes / Math.max(1, gr.total)) * 100,
                )} %)`}
          </span>
          {gr.state === "downloading" ? (
            <div className="row">
              <button onClick={cancel} data-testid="gpu-runtime-cancel">
                {t("cancel")}
              </button>
            </div>
          ) : null}
        </>
      ) : gr.state === "error" ? (
        <>
          <div className="notice error small" role="alert" data-testid="gpu-runtime-error">
            {gr.error}
          </div>
          <div className="row">
            <button onClick={download} data-testid="gpu-runtime-retry">
              {t("tryAgain")}
            </button>
            <button onClick={cancel} data-testid="gpu-runtime-dismiss">
              {t("close")}
            </button>
          </div>
        </>
      ) : (
        <>
          <p className="muted small" data-testid="gpu-runtime-installed">
            {t("gpuRuntimeInstalled", { size: bytes(gr.installed_bytes) })}
            {gr.version ? ` — ${gr.version}` : ""}
          </p>
          {!gr.backend_available && gr.driver && packaged ? (
            <p className="notice small" data-testid="gpu-runtime-not-loaded">
              {t("gpuRuntimeNotLoaded")}
            </p>
          ) : null}
          {path}
          <p className="muted small">{t("gpuRuntimeRemove")}</p>
        </>
      )}
    </div>
  );
}

export function ServerInfoDialog(props: { onClose: () => void }) {
  const t = useT();
  const info = useStore((s) => s.info);
  const status = useStore((s) => s.status);
  if (!info) return null;
  // 古いサーバには無い項目
  const files = (info.shared_model_files as typeof info.shared_model_files | undefined) ?? null;
  return (
    <Dialog title={t("serverInfo")} onClose={props.onClose}>
      <dl className="info">
        <dt>{t("version")}</dt>
        <dd>
          {info.name} {info.version}
        </dd>
        <dt>{t("apiVersion")}</dt>
        <dd>{info.api}</dd>
        <dt>{t("os")}</dt>
        <dd>
          {info.os} / {info.arch}
        </dd>
        <dt>{t("serverAddress")}</dt>
        <dd>{client.baseUrl || window.location.origin}</dd>
        <dt>{t("backends")}</dt>
        <dd>
          {info.backends
            .filter((b) => b.packaged !== false)
            .map((b) => (
              <div key={b.name}>
                {b.name}: {b.available ? t("available") : `${t("backendUnavailable")} — ${b.reason ?? ""}`}
              </div>
            ))}
        </dd>
        <dt>{t("engine")}</dt>
        <dd>{status?.engine?.description ?? "—"}</dd>
        <dt>{t("audioClient")}</dt>
        <dd data-testid="info-ws">
          {status?.ws
            ? t("wsConnected", { inRate: status.ws.in_sample_rate, outRate: status.ws.out_sample_rate })
            : t("notConnected")}
        </dd>
        <dt>{t("processPriority")}</dt>
        <dd>
          {status?.process_priority ?? info.priority.process} ({info.priority.process_mode})
        </dd>
        <dt>{t("threadPriority")}</dt>
        <dd>{info.priority.conversion_thread}</dd>
        {files ? (
          <>
            <dt>{t("sharedModels")}</dt>
            <dd>
              {files.sources.map((s, i) => {
                // hubert / rmvpe / astraf0 のほかに、ContentVec 以外の特徴抽出モデル (状態は embedders の中) と、因果的 HuBERT
                // (causal_huberts の中) が並ぶ
                const sm = status?.shared_models;
                const state =
                  s.name === "hubert" || s.name === "rmvpe" || s.name === "astraf0"
                    ? sm?.[s.name]?.state
                    : (
                        sm?.embedders?.find((e) => e.name === s.name) ??
                        sm?.causal_huberts?.find((e) => e.name === s.name)
                      )?.state;
                return (
                  <div key={s.name}>
                    {s.file}: {state ?? "—"} — {files.paths[i]}
                  </div>
                );
              })}
              <div className="muted small">
                {t("sharedSource")}: {files.repository} (revision {files.revision.slice(0, 12)},{" "}
                {files.license})
              </div>
              <div className="muted small">{t("externalAccess")}</div>
            </dd>
          </>
        ) : null}
      </dl>
    </Dialog>
  );
}
