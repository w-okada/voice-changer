import { useId, type ReactNode } from "react";
import type { Effect } from "../api/types";
import { useT } from "../store";
import { Icon } from "./Icon";
import { Tip } from "./Tip";

/** 操作の名前。補足があれば点線を引き、内容はツールチップで出す。 */
export function Label(props: { id?: string; tip?: ReactNode; children: ReactNode }) {
  return (
    <span className="label" id={props.id}>
      {props.tip ? <Tip tip={props.tip}>{props.children}</Tip> : props.children}
    </span>
  );
}

/** 変更の直後に少しの間だけ出る印: すぐに反映した / エンジンを作り直した。 */
export function Applied(props: { effect: Effect | undefined }) {
  const t = useT();
  if (!props.effect) return null;
  const rebuilt = props.effect === "rebuild";
  const text = t(rebuilt ? "appliedRebuild" : "appliedImmediate");
  return (
    <span className="applied" title={text} role="status">
      <Icon name={rebuilt ? "reload" : "check"} size={14} />
      <span className="sr">{text}</span>
    </span>
  );
}

export interface Option<T extends string> {
  value: T;
  label: string;
  disabled?: boolean;
}

export function Select<T extends string>(props: {
  label: string;
  tip?: ReactNode;
  value: T;
  options: Option<T>[];
  disabled?: boolean;
  note?: ReactNode;
  testId?: string;
  onChange: (value: T) => void;
}) {
  const id = useId();
  return (
    <div className="field">
      <Label id={id} tip={props.tip}>
        {props.label}
      </Label>
      <select
        aria-labelledby={id}
        value={props.value}
        disabled={props.disabled}
        data-testid={props.testId}
        onChange={(e) => props.onChange(e.target.value as T)}
      >
        {props.options.map((o) => (
          <option key={o.value} value={o.value} disabled={o.disabled}>
            {o.label}
          </option>
        ))}
      </select>
      {props.note ? <span className="soft small break">{props.note}</span> : null}
    </div>
  );
}

/** 押すとすぐに反映されるスイッチ。 */
export function Switch(props: {
  label: string;
  tip?: ReactNode;
  checked: boolean;
  disabled?: boolean;
  testId?: string;
  children?: ReactNode;
  onChange: (on: boolean) => void;
}) {
  const id = useId();
  return (
    <div className="switch" data-disabled={props.disabled || undefined}>
      <Label id={id} tip={props.tip}>
        {props.label}
      </Label>
      {props.children}
      <input
        type="checkbox"
        role="switch"
        aria-labelledby={id}
        checked={props.checked}
        disabled={props.disabled}
        data-testid={props.testId}
        onChange={(e) => props.onChange(e.target.checked)}
      />
    </div>
  );
}

/** 横に並べた択一のボタン。`value` が選択肢に無ければ、どれも押されていない見た目になる。 */
export function Segmented<T extends string>(props: {
  label: string;
  value: T | null;
  options: (Option<T> & { title?: string; testId?: string })[];
  disabled?: boolean;
  onChange: (value: T) => void;
}) {
  return (
    <div className="segmented" role="group" aria-label={props.label}>
      {props.options.map((o) => (
        <button
          key={o.value}
          type="button"
          title={o.title}
          aria-pressed={o.value === props.value}
          disabled={props.disabled || o.disabled}
          data-testid={o.testId}
          onClick={() => props.onChange(o.value)}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

/** 利用者の対応が要ることの案内: 説明 + できる操作。 */
export function Notice(props: {
  tone?: "bad" | "warn";
  children: ReactNode;
  actions?: ReactNode;
  testId?: string;
}) {
  return (
    <div className="notice" data-tone={props.tone ?? "warn"} role="alert" data-testid={props.testId}>
      <Icon name="alert" />
      <div className="stack tight">{props.children}</div>
      {props.actions ? <div className="row">{props.actions}</div> : null}
    </div>
  );
}
