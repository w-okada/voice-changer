import { useState } from "react";
import { Label, Notice, Segmented, Select, Switch } from "../components/Field";
import { Icon } from "../components/Icon";
import { RangeSlider, Slider } from "../components/Slider";
import { useIo, useVoice } from "../selectors";
import { actions, client, netActions, useStore, useT } from "../store";
import { BrowserDevice, DeviceErrorNotice, Exclusive, ServerDevice, useMonitorBlocked } from "./devices";

/** ノイズ対策の 3 つの処理。どれかが有効なら、はじめから開いておく。数値は、その処理が有効のときだけ出す。 */
function Noise() {
  const t = useT();
  const g = useStore((s) => s.settings!.global);
  const noise = useStore((s) => (s.status?.state === "running" ? s.status.noise : undefined));
  type Step = "noise_filter" | "noise_gate" | "level_match";
  const on = (key: Step) => g.noise_control === true && g[key] === true;
  const [open, setOpen] = useState(() => on("noise_filter") || on("noise_gate") || on("level_match"));
  if (g.noise_control === undefined) return null;
  const toggle = (key: Step) => ({
    checked: on(key),
    testId: key.replace(/_/g, "-"),
    onChange: (v: boolean) =>
      void actions.patch(
        // 全体の切り替え (noise_control) も一緒に有効にする。ほかの 2 つは、つられて有効にならないように切っておく
        g.noise_control
          ? { [key]: v }
          : { noise_control: true, noise_filter: false, noise_gate: false, level_match: false, [key]: v },
      ),
  });
  return (
    <details className="fold" open={open} data-testid="noise" onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary title={t("noiseControlHelp")}>{t("noiseControl")}</summary>
      <Switch label={t("noiseFilter")} tip={t("noiseFilterHelp")} {...toggle("noise_filter")} />
      {on("noise_filter") ? (
        <RangeSlider
          label={t("passbandHz")}
          tip={t("passbandHelp")}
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
      ) : null}
      <Switch label={t("noiseGate")} tip={t("noiseGateHelp")} {...toggle("noise_gate")}>
        {on("noise_gate") && noise?.gate_closed ? (
          <span className="soft small" data-testid="gate-closed">
            {t("noiseGateClosed")}
          </span>
        ) : null}
      </Switch>
      {on("noise_gate") ? (
        <Slider
          label={t("noiseGateDb")}
          tip={noise ? t("noiseGateLevel", { db: Math.max(-120, noise.level_db).toFixed(0) }) : undefined}
          value={g.noise_gate_db ?? -60}
          min={-100}
          max={0}
          step={1}
          testId="noise-gate-db"
          onChange={(v) => void actions.patch({ noise_gate_db: v })}
        />
      ) : null}
      <Switch label={t("levelMatch")} tip={t("levelMatchHelp")} {...toggle("level_match")} />
      {on("level_match") ? (
        <Slider
          label={t("levelMatchRate")}
          tip={t("levelMatchRateHelp")}
          // 画面では「合わせる強さ」で見せる (サーバの level_match_rate は、その逆: モデルの音量を残す割合)
          value={Math.round((1 - (g.level_match_rate ?? 0)) * 100)}
          min={0}
          max={100}
          step={5}
          testId="level-match-strength"
          onChange={(v) => void actions.patch({ level_match_rate: 1 - v / 100 })}
        />
      ) : null}
    </details>
  );
}

/** 外部の音声クライアントの接続先と、つながっているかどうか。 */
function Endpoint() {
  const t = useT();
  const ws = useStore((s) => s.status!.ws);
  return (
    <div className="stack tight small" data-testid="ws-client">
      <Label tip={t("wsEndpointHelp")}>{t("wsEndpoint")}</Label>
      <code className="break">
        {(client.baseUrl || window.location.origin).replace(/^http/, "ws")}/ws/audio
      </code>
      <span className="soft">
        {ws ? t("wsConnected", { inRate: ws.in_sample_rate, outRate: ws.out_sample_rate }) : t("wsWaiting")}
      </span>
    </div>
  );
}

/** 「ネットワーク」の入力: このブラウザのマイクを使うか、外部の音声クライアントがつながるのを待つ。 */
function NetworkInput() {
  const t = useT();
  const net = useStore((s) => s.net);
  const locked = net.running || !net.enabled;
  if (!net.support.audio)
    return (
      <>
        <Notice testId="net-insecure">
          <span>{t(net.support.reason === "insecure" ? "netInsecure" : "netUnsupported")}</span>
          {net.support.reason === "insecure" ? (
            <span className="soft small">{t("netInsecureFix")}</span>
          ) : null}
        </Notice>
        <Endpoint />
      </>
    );
  return (
    <>
      <BrowserDevice
        label={t("browserDevices")}
        testId="net-input"
        list={net.inputs}
        value={net.inputId}
        disabled={locked}
        onChange={(id) => netActions.select("inputId", id)}
      />
      {net.enabled && !net.named ? (
        <div className="stack tight">
          <span className="soft small">{t("netNoPermission")}</span>
          <button onClick={() => void netActions.permit()} data-testid="net-permit">
            {t("netPermit")}
          </button>
        </div>
      ) : null}
      {net.error ? (
        <Notice tone="bad" testId="net-error">
          {t("netError", { message: net.error })}
        </Notice>
      ) : null}
      <Switch
        label={t("netEnabled")}
        tip={
          <>
            {t("netEnabledHelp")}
            {net.stats ? (
              <p data-testid="net-running">
                {t("netRunning", { inRate: net.stats.inRate, outRate: net.stats.outRate })}
              </p>
            ) : null}
          </>
        }
        checked={net.enabled}
        disabled={net.running}
        testId="net-enabled"
        onChange={netActions.enable}
      />
      {net.enabled ? null : <Endpoint />}
    </>
  );
}

/** ブラウザに備わっているマイクの処理。 */
function BrowserProcessing() {
  const t = useT();
  const net = useStore((s) => s.net);
  return (
    <details className="fold">
      <summary>{t("netProcessing")}</summary>
      {(["echoCancellation", "noiseSuppression", "autoGainControl"] as const).map((key) => (
        <Switch
          key={key}
          label={t(key)}
          checked={net[key]}
          disabled={net.running}
          onChange={(on) => netActions.toggle(key, on)}
        />
      ))}
    </details>
  );
}

function ReloadDevices() {
  const t = useT();
  return (
    <button
      className="ghost push"
      aria-label={t("reloadDevices")}
      title={t("reloadDevices")}
      onClick={() => void actions.reloadDevices()}
    >
      <Icon name="reload" size={16} />
    </button>
  );
}

/** 入力: 自分の声を、どこから受け取るか。 */
export function InputStrip() {
  const t = useT();
  const { route, network, browser } = useIo();
  const opened = useStore((s) => s.status!.input_device);
  const exclusive = useStore((s) => s.status!.input_exclusive);
  const gain = useStore((s) => s.settings!.global.input_gain_db);
  return (
    <section className="strip" aria-label={t("deviceInput")}>
      <header>
        <h2>
          <Label tip={network ? undefined : t("modeHelp")}>{t("deviceInput")}</Label>
        </h2>
        {network ? null : <ReloadDevices />}
      </header>
      {network ? (
        <NetworkInput />
      ) : route.input === "ws" ? (
        <p className="soft">{t("externalClient")}</p>
      ) : (
        <>
          <ServerDevice
            input
            label={t("serverDevices")}
            testId="input-device"
            value={route.input_device}
            opened={opened}
            onChange={(id) => void actions.route({ input_device: id })}
          />
          <Exclusive side="input" info={exclusive} />
        </>
      )}
      <Slider
        label={t("inputGain")}
        value={gain}
        min={-60}
        max={24}
        step={1}
        origin={0}
        signed
        onChange={(v) => void actions.patch({ input_gain_db: v })}
      />
      <Noise />
      {browser ? <BrowserProcessing /> : null}
    </section>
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

/** チューニング: 選択中のモデルごとの設定。 */
export function VoiceStrip() {
  const t = useT();
  const voice = useVoice();
  const saved = useStore((s) => s.settings!.model);
  const sola = useStore((s) => s.settings!.global.sola_sec);
  const defaults = useStore((s) => s.info!.defaults.model);
  const applied = useStore((s) => s.applied);
  const off = saved === null;
  const v = saved ?? defaults;
  const quality = QUALITIES.find((q) => {
    const p = QUALITY[q];
    return p.chunk_sec === v.chunk_sec && p.context_sec === v.context_sec && p.sola_sec === sola;
  });
  const noIndex = off || !voice?.has_index;
  const missing = voice && !voice.has_index ? t("indexMissing") : undefined;
  const hundredths = (x: number) => Math.round(x * 100) / 100;
  return (
    <section className="strip" aria-label={t("tuning")}>
      <header>
        <h2>{t("tuning")}</h2>
        {voice && voice.n_speakers > 1 ? (
          <Select
            label={t("speakerId")}
            value={String(v.speaker_id)}
            options={Array.from({ length: voice.n_speakers }, (_, i) => ({
              value: String(i),
              label: String(i),
            }))}
            testId="speaker"
            onChange={(x) => void actions.patch({ speaker_id: Number(x) })}
          />
        ) : null}
      </header>
      <Slider
        big
        label={t("pitchShift")}
        value={v.pitch_shift}
        min={-24}
        max={24}
        step={1}
        origin={0}
        signed
        ticks={[-24, -12, 0, 12, 24]}
        disabled={off || voice?.has_f0 === false}
        effect={applied.pitch_shift}
        testId="pitch"
        onChange={(x) => void actions.patch({ pitch_shift: x })}
      />
      <div className="pair">
        <Slider
          label={t("indexRatio")}
          tip={missing}
          value={v.index_ratio}
          min={0}
          max={1}
          step={0.05}
          digits={2}
          disabled={noIndex}
          effect={applied.index_ratio}
          testId="index-ratio"
          onChange={(x) => void actions.patch({ index_ratio: x })}
        />
        <Slider
          label={t("protect")}
          tip={missing}
          value={v.protect}
          min={0}
          max={0.5}
          step={0.01}
          digits={2}
          disabled={noIndex || voice?.has_f0 === false}
          effect={applied.protect}
          testId="protect"
          onChange={(x) => void actions.patch({ protect: x })}
        />
      </div>
      <div className="field">
        <div className="row">
          <Label tip={`${t("qualityHelp")} ${t("rebuildNote")}`}>{t("quality")}</Label>
          {quality ? null : <span className="soft small push">{t("qualityCustom")}</span>}
        </div>
        <Segmented
          label={t("quality")}
          value={quality ?? null}
          disabled={off}
          options={QUALITIES.map((q) => ({ value: q, label: t(q), testId: q }))}
          onChange={(q) => void actions.patch({ ...QUALITY[q] })}
        />
      </div>
      <div className="pair">
        <Slider
          label={t("chunkLength")}
          tip={t("rebuildNote")}
          value={v.chunk_sec}
          min={0.02}
          max={0.5}
          step={0.01}
          digits={2}
          disabled={off}
          effect={applied.chunk_sec}
          testId="chunk"
          onChange={(x) => void actions.patch({ chunk_sec: hundredths(x) })}
        />
        <Slider
          label={t("contextLength")}
          tip={t("rebuildNote")}
          value={v.context_sec}
          min={0}
          max={2}
          step={0.05}
          digits={2}
          disabled={off}
          effect={applied.context_sec}
          testId="context"
          onChange={(x) => void actions.patch({ context_sec: hundredths(x) })}
        />
      </div>
    </section>
  );
}

/** 出力: 変換した声の行き先と、自分でも聞くかどうか (モニタ)。 */
export function OutputStrip() {
  const t = useT();
  const { route, browser } = useIo();
  const net = useStore((s) => s.net);
  const opened = useStore((s) => s.status!.output_device);
  const exclusive = useStore((s) => s.status!.output_exclusive);
  const monitor = useStore((s) => s.status!.monitor_device);
  const failed = useStore((s) => s.status!.monitor_error);
  const warning = useStore((s) => s.status!.monitor_warning);
  const g = useStore((s) => s.settings!.global);
  const blocked = useMonitorBlocked();
  const locked = net.running || !net.support.sinkId;
  const hears = browser ? net.monitorId !== null : !!route.monitor_device;
  return (
    <section className="strip" aria-label={t("deviceOutput")}>
      <header>
        <h2>{t("deviceOutput")}</h2>
      </header>
      {browser ? (
        <BrowserDevice
          label={t("browserDevices")}
          testId="net-output"
          list={net.outputs}
          value={net.outputId}
          disabled={locked}
          note={net.support.sinkId ? null : t("netNoSink")}
          onChange={(id) => netActions.select("outputId", id)}
        />
      ) : route.output === "ws" ? (
        <p className="soft">{t("externalClient")}</p>
      ) : (
        <>
          <ServerDevice
            label={t("serverDevices")}
            testId="output-device"
            value={route.output_device}
            opened={opened}
            onChange={(id) => void actions.route({ output_device: id })}
          />
          <Exclusive side="output" info={exclusive} />
        </>
      )}
      <Slider
        label={t("outputGain")}
        value={g.output_gain_db}
        min={-60}
        max={24}
        step={1}
        origin={0}
        signed
        onChange={(v) => void actions.patch({ output_gain_db: v })}
      />
      {browser ? (
        <BrowserDevice
          label={t("netMonitor")}
          testId="net-monitor"
          list={net.outputs}
          value={net.monitorId}
          none={t("monitorNone")}
          disabled={locked}
          onChange={(id) => netActions.select("monitorId", id)}
        />
      ) : "monitor_device" in route ? (
        <ServerDevice
          label={t("deviceMonitor")}
          tip={t("monitorHelp")}
          testId="monitor-device"
          value={route.monitor_device ?? null}
          none={t("monitorNone")}
          blocked={blocked}
          opened={monitor}
          onChange={(id) => void actions.route({ monitor_device: id })}
        />
      ) : null}
      {!browser && failed ? (
        <DeviceErrorNotice error={failed} />
      ) : !browser && warning ? (
        <Notice>{warning}</Notice>
      ) : null}
      {hears && g.monitor_gain_db !== undefined ? (
        <Slider
          label={t("monitorGain")}
          value={g.monitor_gain_db}
          min={-60}
          max={24}
          step={1}
          origin={0}
          signed
          testId="monitor-gain"
          onChange={(v) => void actions.patch({ monitor_gain_db: v })}
        />
      ) : null}
    </section>
  );
}
