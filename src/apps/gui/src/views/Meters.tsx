import { useState, type CSSProperties } from "react";
import type { Sheet } from "../App";
import type { EngineStatus, Status } from "../api/types";
import type { BrowserAudioStats } from "../audio/browserAudio";
import { Tip } from "../components/Tip";
import type { Key } from "../i18n";
import { useVoice } from "../selectors";
import { useStore, useT } from "../store";

/** 話してから聞こえるまでに、音声が順に通る区間 (ms)。デバイス側は、サーバが実際に把握している分だけ出す。 */
function delays(status: Status, engine: EngineStatus, browser: BrowserAudioStats | null): [Key, number][] {
  const p = status.perf;
  const mic = status.route.input === "mic";
  const speaker = status.route.output === "speaker";
  const resample = engine.resample_delay_sec * 1000 || undefined;
  const crossfade = Math.max(0, engine.latency_sec - engine.resample_delay_sec) * 1000;
  const parts: [Key, number | undefined][] = browser
    ? [
        ["latChunk", engine.chunk_sec * 1000],
        ["latCaptureBatch", browser.captureBatchMs],
        ["latRoundTrip", browser.rttMs], // 実測値 (処理時間を含む)
        ["latCrossfade", crossfade],
        ["latResample", resample],
        ["latPlayQueue", browser.playQueueMs],
        ["latOutput", browser.outputLatencyMs || undefined],
      ]
    : [
        ["latDeviceIn", (mic && p.device_in_delay_ms) || undefined],
        ["latInputQueue", mic ? p.input_queue_ms : undefined],
        ["latChunk", engine.chunk_sec * 1000],
        ["latProc", p.proc_ms_p50],
        ["latCrossfade", crossfade],
        ["latResample", resample],
        ["latOutputQueue", speaker ? p.output_queue_ms : undefined],
        ["latDeviceOut", (speaker && p.device_out_delay_ms) || undefined],
      ];
  return parts.filter((part): part is [Key, number] => part[1] !== undefined);
}

/** 合計遅延と、その内訳。区間の色は、入力側の無彩色からモデルの色へ少しずつ変わる。 */
function Delay(props: { status: Status; engine: EngineStatus | null; browser: BrowserAudioStats | null }) {
  const t = useT();
  const { status, engine, browser } = props;
  const { input, output } = status.route;
  const parts = engine ? delays(status, engine, browser) : [];
  const step = (i: number) => ({ "--at": i / Math.max(1, parts.length - 1) }) as CSSProperties;
  return (
    <Tip
      className="metric wide"
      testId="latency"
      tip={
        engine ? (
          <>
            <dl className="parts">
              {parts.map(([label, ms], i) => (
                <div key={label}>
                  <dt>
                    <i style={step(i)} />
                    {t(label)}
                  </dt>
                  <dd className="num">{ms.toFixed(1)} ms</dd>
                </div>
              ))}
            </dl>
            {input === "mic" || output === "speaker" ? <p>{t("latNoteDevice")}</p> : null}
            {browser ? (
              <p>{t("latNoteBrowser")}</p>
            ) : input === "ws" || output === "ws" ? (
              <p>{t("latNoteNetwork")}</p>
            ) : null}
          </>
        ) : (
          "—"
        )
      }
    >
      <span className="soft small">{t("totalDelay")}</span>
      <b className="num">{engine ? parts.reduce((sum, [, ms]) => sum + ms, 0).toFixed(0) : "—"}</b>
      <span className="bar parts-bar">
        {parts.map(([label, ms], i) => (
          <i key={label} style={{ ...step(i), flexGrow: ms }} />
        ))}
      </span>
    </Tip>
  );
}

/** 処理時間。バーの全長がチャンク長にあたる: 端に届かないうちは間に合っている。 */
function Load(props: { status: Status; live: boolean }) {
  const t = useT();
  const { engine, perf } = props.status;
  const chunk = engine ? engine.chunk_sec * 1000 : null;
  const part = (ms: number) => (props.live && chunk ? Math.min(1, ms / chunk) : 0);
  const late = props.live && chunk !== null && perf.proc_ms_max > chunk;
  return (
    <>
      <Tip className="metric" tip={t("procTimeHelp")} testId="proc-time">
        <span className="soft small">{t("procTime")}</span>
        <b className="num">
          {props.live ? `${perf.proc_ms_p50.toFixed(1)} / ${perf.proc_ms_max.toFixed(1)}` : "—"}
        </b>
        <span
          className="bar load-bar"
          data-live={props.live || undefined}
          data-late={late || undefined}
          style={{ "--p50": part(perf.proc_ms_p50), "--max": part(perf.proc_ms_max) } as CSSProperties}
        />
      </Tip>
      <Tip className="metric" tip={t("chunkHelp")} testId="chunk-length">
        <span className="soft small">{t("chunkLengthMs")}</span>
        <b className="num">{chunk?.toFixed(0) ?? "—"}</b>
      </Tip>
    </>
  );
}

const NONE = { misses: 0, underruns: 0, dropped: 0 };
type Counts = typeof NONE;

/** 音が途切れた回数。「クリア」を押した時点の値を引いて表示する (サーバやブラウザの累計そのものは消さない)。 */
function Trouble(props: { status: Status; browser: BrowserAudioStats | null }) {
  const t = useT();
  const [base, setBase] = useState(NONE);
  const { perf } = props.status;
  const now: Counts = {
    misses: perf.deadline_misses,
    underruns: props.browser?.underruns ?? 0,
    dropped: perf.input_dropped_ms,
  };
  // 数え直しで累計が戻ったら、そのまま出す
  const since = (key: keyof Counts) => (now[key] >= base[key] ? now[key] - base[key] : now[key]);
  const [misses, underruns, dropped] = [since("misses"), since("underruns"), since("dropped")];
  return (
    <div className="trouble small">
      <Tip className={misses > 0 ? "hint bad" : "hint soft"} tip={t("overrunsHelp")} testId="overruns">
        {t("overrunsLine", { n: misses })}
      </Tip>
      {props.browser ? (
        <span className={underruns > 0 ? "bad" : "soft"} data-testid="net-underruns">
          {t("netUnderruns", { n: underruns })}
        </span>
      ) : null}
      {dropped > 0 ? (
        <Tip className="hint bad" tip={t("droppedHelp")} testId="dropped">
          {t("droppedTitle", { ms: dropped.toFixed(0) })}
        </Tip>
      ) : null}
      {misses + underruns + dropped > 0 ? (
        <button className="link" data-testid="clear-counters" onClick={() => setBase(now)}>
          {t("clearCounters")}
        </button>
      ) : null}
    </div>
  );
}

/** 画面の下端: 合計遅延、処理時間、途切れの回数、エンジン。数値は動いているエンジンのもの (設定値ではない)。 */
export function Meters(props: { open: (sheet: Sheet) => void }) {
  const t = useT();
  const status = useStore((s) => s.status!);
  const backend = useStore((s) => s.settings!.global.backend);
  const browser = useStore((s) => (s.net.running && s.net.stats?.frames ? s.net.stats : null));
  const voice = useVoice();
  // 数値を出すのは、動いていて 1 ブロック以上変換した後だけ (停止中・準備中は「—」)
  const engine = status.state === "running" && status.perf.blocks > 0 ? status.engine : null;
  return (
    <section className="meters" aria-label={t("performance")}>
      <Delay status={status} engine={engine} browser={engine ? browser : null} />
      <Load status={status} live={engine !== null} />
      {engine ? <Trouble status={status} browser={browser} /> : null}
      <button
        className="ghost engine push"
        title={t("backend")}
        onClick={() => props.open({ kind: "more", tab: "advanced" })}
      >
        <span>{backend}</span>
        {status.engine ? <span className="num">{status.engine.sample_rate / 1000}k</span> : null}
        {voice?.embedder && voice.embedder !== "contentvec" ? <span>{voice.embedder}</span> : null}
        {voice?.vocoder && voice.vocoder !== "HiFi-GAN" ? <span>{voice.vocoder}</span> : null}
      </button>
    </section>
  );
}
