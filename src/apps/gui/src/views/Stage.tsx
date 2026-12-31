import { useEffect, useRef, useState, type CSSProperties } from "react";
import type { Sheet } from "../App";
import { Segmented } from "../components/Field";
import { Icon } from "../components/Icon";
import { Portrait } from "../components/Portrait";
import { useBlocker, useIo, useVoice } from "../selectors";
import { actions, useStore, useT } from "../store";
import { Flow } from "./Flow";

/**
 * エンジンの準備の進み具合。サーバは進み具合そのものを測れないので、「見込みの時間に対する経過」で代える。
 * 見込みなので 95 % で止めて、完了を待つ。準備中でないときと、古いサーバ (`status.build` が無い) では null。
 */
function useBuild(): { ratio: number; left: number } | null {
  const build = useStore((s) => (s.status?.state === "loading" ? (s.status.build ?? null) : null));
  const [now, setNow] = useState(() => Date.now());
  // サーバとこの画面の時計がずれていても動くように、最初に見た時点を基準にする
  const seen = useRef<{ started: number; at: number } | null>(null);
  useEffect(() => {
    if (!build) return;
    const id = setInterval(() => setNow(Date.now()), 100);
    return () => clearInterval(id);
  }, [build]);
  if (!build) return null;
  if (seen.current?.started !== build.started_unix_ms) {
    const lag = Date.now() - build.started_unix_ms;
    seen.current = { started: build.started_unix_ms, at: Date.now() - (lag >= 0 && lag < 5000 ? lag : 0) };
  }
  const elapsed = Math.max(0, now - seen.current.at);
  return {
    ratio: Math.min(0.95, elapsed / Math.max(1, build.expected_ms)),
    left: Math.ceil((build.expected_ms - elapsed) / 1000),
  };
}

function Level(props: { side: "input" | "output" }) {
  const t = useT();
  const db = useStore((s) =>
    s.status?.state === "running" ? Math.round(s.status[`${props.side}_level_db`]) : null,
  );
  return (
    <p
      className="level"
      data-testid={`level-${props.side}`}
      data-hot={(db !== null && db >= -1) || undefined}
    >
      <span className="small">{t(props.side === "input" ? "inputLevel" : "outputLevel")}</span>
      <span className="num">
        {db === null ? "—" : db <= -119 ? "−∞" : String(db).replace("-", "−")} <small>dB</small>
      </span>
    </p>
  );
}

function Transport(props: { left: number | null }) {
  const t = useT();
  const state = useStore((s) => s.status!.state);
  const build = useStore((s) => s.status?.build ?? null);
  const busy = useStore((s) => s.busy > 0);
  const passthrough = useStore((s) => s.settings!.global.passthrough);
  const blocker = useBlocker();
  const active = state === "running" || state === "loading";
  const label = {
    stopped: t("stateStopped"),
    running: t("stateRunning"),
    error: t("stateError"),
    loading: !build
      ? t("rebuilding")
      : t(build.stage === "opening_devices" ? "buildDevices" : "buildLoading") +
        " " +
        (props.left !== null && props.left > 0 ? t("buildEstimate", { sec: props.left }) : t("buildOver")),
  }[state];
  return (
    <div className="transport">
      <button
        className="go"
        data-testid={active ? "stop" : "start"}
        disabled={busy || (!active && blocker !== null)}
        // ダブルクリックは 1 回と数える (2 回目で、すぐに止まってしまわないように)
        onClick={(e) => e.detail < 2 && void (active ? actions.stop() : actions.start())}
      >
        <Icon name={active ? "stop" : "play"} size={20} />
        {t(active ? "stop" : "start")}
      </button>
      <button
        className="through"
        aria-pressed={passthrough}
        data-testid="passthrough"
        onClick={() => void actions.patch({ passthrough: !passthrough })}
      >
        {t("passthrough")}
      </button>
      <p
        className="small"
        role="status"
        title={state === "loading" && build ? t("buildEstimateNote") : undefined}
        data-testid="engine-state"
      >
        {!active && blocker === "sharedWaiting" ? t("sharedWaiting") : label}
        {state === "loading" && build?.reason === "compile" ? ` ${t("buildCompile")}` : ""}
      </p>
    </div>
  );
}

/**
 * ステージ: 左が自分の声、右がモデルの声。右側の色が状態を表す
 * (淡い: 停止中、左から満ちていく: 準備中、濃い: 変換中、無彩色: パススルー)。
 */
export function Stage(props: { open: (sheet: Sheet) => void }) {
  const t = useT();
  const voice = useVoice();
  const none = useStore((s) => s.models.length === 0);
  const state = useStore((s) => s.status!.state);
  const { direct, network } = useIo();
  const build = useBuild();
  return (
    <section
      className="stage"
      data-state={state}
      style={{ "--progress": build?.ratio ?? 0 } as CSSProperties}
    >
      <div className="bed" />
      <Flow />
      <div className="you">
        <Level side="input" />
        <Segmented
          label={t("ioMode")}
          value={direct ? "direct" : network ? "network" : null}
          options={[
            { value: "direct", label: t("ioDirect"), title: t("ioDirectHelp"), testId: "io-direct" },
            { value: "network", label: t("ioNetwork"), title: t("ioNetworkHelp"), testId: "io-network" },
          ]}
          onChange={(v) =>
            void actions.route(
              v === "direct" ? { input: "mic", output: "speaker" } : { input: "ws", output: "ws" },
            )
          }
        />
      </div>
      <Portrait model={voice} />
      <div className="them">
        {voice ? (
          <div className="who">
            <h1
              dir="auto"
              title={voice.name}
              data-long={voice.name.length > 16 || undefined}
              data-testid="selected-name"
            >
              {voice.name}
            </h1>
            {voice.description ? (
              <p dir="auto" title={voice.description}>
                {voice.description}
              </p>
            ) : null}
          </div>
        ) : (
          <div className="who">
            <h1 data-long>{t(none ? "noModels" : "selectModelFirst")}</h1>
          </div>
        )}
        <Level side="output" />
        {none ? (
          <div className="transport">
            <button className="go" onClick={() => props.open({ kind: "samples" })}>
              <Icon name="download" size={20} />
              {t("getSamples")}
            </button>
            <button className="through" onClick={() => props.open({ kind: "upload" })}>
              {t("uploadModel")}
            </button>
          </div>
        ) : (
          <Transport left={build?.left ?? null} />
        )}
      </div>
    </section>
  );
}
