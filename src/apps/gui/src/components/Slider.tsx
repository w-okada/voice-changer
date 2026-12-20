import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { Tip } from "./Tip";

/**
 * 整列する行の入れ物。中の行 (Slider / FieldRow) は「ラベル | 操作 | 数値」の 3 列で、列の位置がグループ内でそろう
 * (ラベル列はいちばん長いラベルの幅)。幅が狭いときは「ラベル + 数値 / 操作」の 2 段になる (styles.css の .rows)。
 */
export function Rows(props: { children: ReactNode }) {
  return (
    <div className="rows-box">
      <div className="rows">{props.children}</div>
    </div>
  );
}

/** 行のラベル。補足があれば小さな印を付け、内容はツールチップで出す (行の高さをそろえるため、行の下には書かない)。 */
function RowLabel(props: { id: string; label: string; note?: string; flash?: boolean }) {
  return (
    <span className="row-label">
      <span id={props.id}>{props.label}</span>
      {props.note ? (
        <Tip tip={props.note} className="row-mark">
          <span aria-hidden="true" data-flash={props.flash ? "true" : undefined}>
            i
          </span>
        </Tip>
      ) : null}
    </span>
  );
}

/** スライダー以外の操作 (プルダウンなど) を、同じ列に載せる行。数値の列は空。 */
export function FieldRow(props: { label: string; note?: string; children: (labelId: string) => ReactNode }) {
  const id = useId();
  return (
    <div className="row3">
      <RowLabel id={id} label={props.label} note={props.note} />
      <span className="row-control">{props.children(id)}</span>
    </div>
  );
}

/**
 * 1 行 = ラベル | スライダー | 現在値 (Rows の中に置く)。動かしている間は手元の値を表示し、サーバへの送信は間引く
 * (最後の値は必ず送る)。サーバ側の値が変わったら (ほかの操作やモデルの切り替え) 表示を合わせる。
 */
export function Slider(props: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  digits?: number;
  disabled?: boolean;
  note?: string;
  /** 補足が「いま起きたこと」(反映の結果) のとき、印を目立たせる。 */
  flash?: boolean;
  testId?: string;
  onChange: (value: number) => void;
}) {
  const id = useId();
  const [local, setLocal] = useState(props.value);
  const dragging = useRef(false);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const pending = useRef<number | null>(null);
  const { onChange } = props;
  const lastEdit = useRef(0);
  useEffect(() => {
    if (dragging.current || pending.current !== null) return;
    // 操作の直後に届くサーバの値は、少し前の操作の結果かもしれない (キーを続けて押している間に手元の値を巻き戻さない)。
    // 操作が落ち着いてから合わせる
    const wait = 400 - (Date.now() - lastEdit.current);
    if (wait <= 0) {
      setLocal(props.value);
      return;
    }
    const id = setTimeout(() => {
      if (!dragging.current && pending.current === null) setLocal(props.value);
    }, wait);
    return () => clearTimeout(id);
  }, [props.value]);
  const flush = () => {
    timer.current = undefined;
    if (pending.current !== null) {
      const v = pending.current;
      pending.current = null;
      onChange(v);
    }
  };
  const change = (v: number) => {
    setLocal(v);
    lastEdit.current = Date.now();
    pending.current = v;
    // 150 ms に 1 回まで
    if (timer.current === undefined) timer.current = setTimeout(flush, 150);
  };
  const end = () => {
    dragging.current = false;
    clearTimeout(timer.current);
    flush();
  };
  return (
    <div className="row3" data-disabled={props.disabled ? "true" : undefined}>
      <RowLabel id={id} label={props.label} note={props.note} flash={props.flash} />
      <input
        className="row-control"
        type="range"
        min={props.min}
        max={props.max}
        step={props.step}
        value={local}
        disabled={props.disabled}
        aria-labelledby={id}
        data-testid={props.testId}
        onPointerDown={() => (dragging.current = true)}
        onPointerUp={end}
        onKeyUp={end}
        onBlur={end}
        onChange={(e) => change(Number(e.target.value))}
      />
      <span className="num row-value">{local.toFixed(props.digits ?? 0)}</span>
    </div>
  );
}
