import type { ReactNode } from "react";
import type { AudioDevice, DeviceError, ExclusiveInfo } from "../api/types";
import { Notice, Select, Switch } from "../components/Field";
import { actions, useStore, useT } from "../store";

/** デバイスの選択肢の表示名: 機器名 + 方式。 */
function deviceLabel(d: AudioDevice, input: boolean, t: ReturnType<typeof useT>): string {
  if (d.mode === "default") {
    const now = input ? d.current_input : d.current_output;
    return now ? t("modeDefaultNow", { name: now }) : t("modeDefault");
  }
  if (d.mode === "shared") return `${d.name} (${t("modeShared")})`;
  if (d.mode === "direct") return `${d.name} (${t("modeDirect")})`;
  // 古いサーバ、Windows / macOS、ALSA の PCM 名そのまま
  return d.mode === "raw" ? `${d.id} — ${d.name}` : d.name;
}

/** サーバの PC のデバイス。 */
export function ServerDevice(props: {
  label: string;
  tip?: ReactNode;
  testId: string;
  input?: boolean;
  value: string | null;
  /** 「なし」を選べるとき (モニタ) の、その項目の文字。 */
  none?: string;
  blocked?: (d: AudioDevice) => boolean;
  /** 実際に開いているデバイス。 */
  opened?: string | null;
  onChange: (id: string | null) => void;
}) {
  const t = useT();
  const input = props.input === true;
  const list = useStore((s) => s.devices).filter((d) => (input ? d.input : d.output));
  // 既定 (null) は、一覧に default の項目があればそれ、無ければ先頭に「既定」を足す
  const hasDefault = props.none === undefined && list.some((d) => d.id === "default");
  const value = props.value ?? (hasDefault ? "default" : "");
  const lost = value !== "" && !list.some((d) => d.id === value);
  return (
    <Select
      label={props.label}
      tip={props.tip}
      testId={props.testId}
      value={value}
      note={props.opened ? t("openDevice", { name: props.opened }) : null}
      options={[
        ...(hasDefault ? [] : [{ value: "", label: props.none ?? t("defaultDevice") }]),
        ...(lost ? [{ value, label: t("savedDevice", { id: value }) }] : []),
        ...list.map((d) => {
          const blocked = props.blocked?.(d) ?? false;
          const name = deviceLabel(d, input, t);
          return {
            value: d.id,
            label: blocked ? `${name} — ${t("sameAsOutput")}` : name,
            disabled: blocked,
          };
        }),
      ]}
      onChange={(id) => props.onChange(id === "" || (id === "default" && hasDefault) ? null : id)}
    />
  );
}

/** このブラウザのデバイス。 */
export function BrowserDevice(props: {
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
  const { list, value } = props;
  const lost = value !== null && !list.some((d) => d.id === value);
  return (
    <Select
      label={props.label}
      testId={props.testId}
      value={value ?? ""}
      disabled={props.disabled}
      note={props.note}
      options={[
        { value: "", label: props.none ?? t("netDefault") },
        ...(lost ? [{ value, label: t("savedDevice", { id: value.slice(0, 12) }) }] : []),
        ...list.map((d, i) => ({ value: d.id, label: d.label || `#${i + 1}` })),
      ]}
      onChange={(id) => props.onChange(id || null)}
    />
  );
}

/** 排他モードの切り替え (使えるサーバ = Windows だけ)。排他モードで開いている間は、ツールチップに実際の形式も出す。 */
export function Exclusive(props: { side: "input" | "output"; info: ExclusiveInfo | null | undefined }) {
  const t = useT();
  const key = `${props.side}_exclusive` as const;
  const able = useStore((s) => s.info?.capabilities.exclusive_mode === true);
  const on = useStore((s) => s.status?.route[key] === true);
  const i = props.info;
  if (!able) return null;
  return (
    <Switch
      label={t("exclusiveMode")}
      tip={
        <>
          {t("exclusiveModeHelp")}
          {i ? (
            <p>
              {t("exclusiveOpened", {
                rate: i.sample_rate,
                channels: i.channels,
                format: i.format,
                period: i.period_ms.toFixed(2),
                frames: i.buffer_frames,
              })}
            </p>
          ) : null}
        </>
      }
      checked={on}
      testId={`${props.side}-exclusive`}
      onChange={(v) => void actions.route({ [key]: v })}
    />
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

const REASONS = {
  device_busy: ["errBusy", "errExclusiveBusy"],
  exclusive_not_allowed: ["errOther", "errExclusiveNotAllowed"],
  device_unsupported_config: ["errUnsupported", "errExclusiveUnsupported"],
  device_not_found: ["errNotFound", "errExclusiveOther"],
  device_error: ["errOther", "errExclusiveOther"],
} as const;

/** デバイスを開けなかったときの案内: 種別ごとの説明と、「共有に切り替える」「排他モードを無効にする」「もう一度試す」。 */
export function DeviceErrorNotice(props: { error: DeviceError }) {
  const t = useT();
  const e = props.error;
  const direction = t(
    ({ input: "dirInput", output: "dirOutput", monitor: "dirMonitor" } as const)[e.direction],
  );
  const exclusive = !!e.exclusive && e.direction !== "monitor";
  // 主の経路の失敗は止まっているので「開始」し直す。モニタは経路を入れ直すだけで開き直る
  const retry = async (device: string | null) => {
    if (e.direction === "monitor") {
      await actions.route({ monitor_device: null });
      await actions.route({ monitor_device: device ?? e.device });
    } else {
      if (device) await actions.route({ [`${e.direction}_device`]: device });
      await actions.start();
    }
  };
  const share = async () => {
    await actions.route(e.direction === "input" ? { input_exclusive: false } : { output_exclusive: false });
    await actions.start();
  };
  return (
    <Notice
      tone="bad"
      testId={`device-error-${e.direction}`}
      actions={
        <>
          {e.suggest ? (
            <button onClick={() => void retry(e.suggest)} data-testid="switch-shared">
              {t("switchToShared")}
            </button>
          ) : null}
          {exclusive ? (
            <button onClick={() => void share()} data-testid="disable-exclusive">
              {t("disableExclusive")}
            </button>
          ) : null}
          <button onClick={() => void retry(null)} data-testid="try-again">
            {t("tryAgain")}
          </button>
        </>
      }
    >
      <span>{t((REASONS[e.kind] ?? REASONS.device_error)[exclusive ? 1 : 0], { direction })}</span>
      <span className="soft small break">{e.message}</span>
    </Notice>
  );
}
