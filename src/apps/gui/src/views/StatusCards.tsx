import { useState } from "react";
import { Badges, Portrait } from "../components/Portrait";
import { Tip } from "../components/Tip";
import { useStore, useT } from "../store";

/** 選択中のモデル: 大きな画像、名前、説明。 */
export function PortraitCard() {
  const t = useT();
  const models = useStore((s) => s.models);
  const selected = useStore((s) => s.settings?.model_id ?? null);
  const model = models.find((m) => m.id === selected) ?? null;
  return (
    <section className="card portrait-card">
      <Portrait model={model} square />
      {model ? (
        <div className="stack tight">
          <h2 style={{ fontSize: 20 }} data-testid="selected-name">
            {model.name}
          </h2>
          <Badges model={model} />
          {model.description ? <p className="muted">{model.description}</p> : null}
        </div>
      ) : (
        <p className="muted">{t("selectModelFirst")}</p>
      )}
    </section>
  );
}

/** dBFS (−60〜0) を 0〜1 に。 */
function levelOf(db: number): number {
  return Math.min(1, Math.max(0, (db + 60) / 60));
}

function Level(props: { label: string; db: number }) {
  return (
    <div className="level">
      <span>{props.label}</span>
      <span className="num">{props.db <= -119 ? "−∞" : props.db.toFixed(1)} dB</span>
      <meter min={0} max={1} high={0.9} optimum={0.5} value={levelOf(props.db)} />
    </div>
  );
}

/** レベルメーター、処理時間、合計遅延 (内訳はツールチップ)、チャンク長。値は動いているエンジンのもの (設定値ではない)。 */
export function PerformanceCard() {
  const t = useT();
  const status = useStore((s) => s.status);
  const net = useStore((s) => s.net);
  const [base, setBase] = useState({ misses: 0, underruns: 0, dropped: 0 });
  if (!status) return null;
  const p = status.perf;
  const e = status.engine;
  // 数値を出すのは、動いていて 1 ブロック以上変換した後だけ (停止中・準備中は「—」)
  const live = status.state === "running" && p.blocks > 0 && e !== null;
  const ms = (v: number) => `${v.toFixed(1)} ms`;
  const usesDevice = status.route.input === "mic" || status.route.output === "speaker";
  const usesNetwork = status.route.input === "ws" || status.route.output === "ws";
  const parts: [string, number][] = [];
  if (live) {
    const crossfade = Math.max(0, e.latency_sec - e.resample_delay_sec) * 1000;
    parts.push(
      [t("latChunk"), e.chunk_sec * 1000],
      [t("latProc"), p.proc_ms_p50],
      [t("latCrossfade"), crossfade],
    );
    if (e.resample_delay_sec > 0) parts.push([t("latResample"), e.resample_delay_sec * 1000]);
    // 音声デバイス側: サーバが実際に把握している分だけ (古いサーバには項目が無い)
    if (status.route.input === "mic") {
      if (p.device_in_delay_ms) parts.push([t("latDeviceIn"), p.device_in_delay_ms]);
      if (p.input_queue_ms !== undefined) parts.push([t("latInputQueue"), p.input_queue_ms]);
    }
    if (status.route.output === "speaker") {
      if (p.output_queue_ms !== undefined) parts.push([t("latOutputQueue"), p.output_queue_ms]);
      if (p.device_out_delay_ms) parts.push([t("latDeviceOut"), p.device_out_delay_ms]);
    }
  }
  // このブラウザが音声クライアントのとき: 往復 (送信 → 変換 → 受信。処理時間を含む) を実測値で置き換え、ブラウザ側のバッファを足す
  const browser = net.running && net.stats && net.stats.frames > 0 ? net.stats : null;
  if (live && browser) {
    const crossfade = Math.max(0, e.latency_sec - e.resample_delay_sec) * 1000;
    parts.length = 0;
    parts.push(
      [t("latChunk"), e.chunk_sec * 1000],
      [t("latCaptureBatch"), browser.captureBatchMs],
      [t("latRoundTrip"), browser.rttMs],
      [t("latCrossfade"), crossfade],
    );
    if (e.resample_delay_sec > 0) parts.push([t("latResample"), e.resample_delay_sec * 1000]);
    parts.push([t("latPlayQueue"), browser.playQueueMs]);
    if (browser.outputLatencyMs > 0) parts.push([t("latOutput"), browser.outputLatencyMs]);
  }
  const total = parts.reduce((sum, [, v]) => sum + v, 0);
  // 「クリア」を押した時点の値を引いて表示する (サーバやブラウザの累計そのものは消さない。数え直しで累計が戻ったら、そのまま出す)
  const since = (now: number, from: number) => (now >= from ? now - from : now);
  const misses = since(p.deadline_misses, base.misses);
  const underruns = since(browser?.underruns ?? 0, base.underruns);
  const dropped = since(p.input_dropped_ms, base.dropped);
  return (
    <section className="card">
      <h2>{t("performance")}</h2>
      <Level label={t("inputLevel")} db={status.state === "running" ? status.input_level_db : -120} />
      <Level label={t("outputLevel")} db={status.state === "running" ? status.output_level_db : -120} />
      <div className="metrics">
        <Tip className="metric" tip={t("procTimeHelp")} testId="proc-time">
          <div className="label">{t("procTime")}</div>
          <div className="value">
            {live ? `${p.proc_ms_p50.toFixed(1)} / ${p.proc_ms_max.toFixed(1)}` : "—"}
          </div>
        </Tip>
        <Tip
          className="metric"
          testId="latency"
          tip={
            live ? (
              <>
                <dl className="info">
                  {parts.map(([label, value]) => (
                    <div key={label} style={{ display: "contents" }}>
                      <dt>{label}</dt>
                      <dd className="num">{ms(value)}</dd>
                    </div>
                  ))}
                </dl>
                {usesDevice ? <p>{t("latNoteDevice")}</p> : null}
                {browser ? <p>{t("latNoteBrowser")}</p> : usesNetwork ? <p>{t("latNoteNetwork")}</p> : null}
              </>
            ) : (
              "—"
            )
          }
        >
          <div className="label">{t("totalDelay")}</div>
          <div className="value">{live ? total.toFixed(1) : "—"}</div>
        </Tip>
        <Tip className="metric" tip={t("chunkHelp")} testId="chunk-length">
          <div className="label">{t("chunkLengthMs")}</div>
          <div className="value">{e ? (e.chunk_sec * 1000).toFixed(0) : "—"}</div>
        </Tip>
      </div>
      {live ? (
        <div className="row between" style={{ alignItems: "flex-start", flexWrap: "nowrap" }}>
          <div className="stack tight">
            <p className={misses > 0 ? "danger small" : "muted small"} data-testid="overruns">
              {t("overrunsLine", { n: misses })}
              {misses > 0 ? ` — ${t("overrunsHelp")}` : ""}
            </p>
            {browser ? (
              <p className={underruns > 0 ? "danger small" : "muted small"} data-testid="net-underruns">
                {t("netUnderruns", { n: underruns })}
              </p>
            ) : null}
            {dropped > 0 ? (
              <Tip className="danger small" tip={t("droppedHelp")} testId="dropped">
                {t("droppedTitle", { ms: dropped.toFixed(0) })}
              </Tip>
            ) : null}
          </div>
          <button
            className="mini"
            data-testid="clear-counters"
            onClick={() =>
              setBase({
                misses: p.deadline_misses,
                underruns: browser?.underruns ?? 0,
                dropped: p.input_dropped_ms,
              })
            }
          >
            {t("clearCounters")}
          </button>
        </div>
      ) : null}
    </section>
  );
}
