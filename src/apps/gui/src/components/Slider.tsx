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

/**
 * スライダー以外の操作 (プルダウンなど) を、同じ列に載せる行。数値の列は空。
 * wide: 選択肢の文字が長い行。ほかの行より広い幅のうちから 2 段にして、文字が切れないようにする。
 */
export function FieldRow(props: {
  label: string;
  note?: string;
  wide?: boolean;
  children: (labelId: string) => ReactNode;
}) {
  const id = useId();
  return (
    <div className="row3" data-wide={props.wide ? "true" : undefined}>
      <RowLabel id={id} label={props.label} note={props.note} />
      <span className="row-control">{props.children(id)}</span>
    </div>
  );
}

/**
 * スライダー 1 本の値の持ち方。動かしている間は手元の値を表示し、サーバへの送信は間引く (最後の値は必ず送る)。
 * サーバ側の値が変わったら (ほかの操作やモデルの切り替え) 表示を合わせる。
 */
function useSliderValue(value: number, onChange: (value: number) => void) {
  const [local, setLocal] = useState(value);
  const dragging = useRef(false);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const pending = useRef<number | null>(null);
  const lastEdit = useRef(0);
  useEffect(() => {
    if (dragging.current || pending.current !== null) return;
    // 操作の直後に届くサーバの値は、少し前の操作の結果かもしれない (キーを続けて押している間に手元の値を巻き戻さない)。
    // 操作が落ち着いてから合わせる
    const wait = 400 - (Date.now() - lastEdit.current);
    if (wait <= 0) {
      setLocal(value);
      return;
    }
    const id = setTimeout(() => {
      if (!dragging.current && pending.current === null) setLocal(value);
    }, wait);
    return () => clearTimeout(id);
  }, [value]);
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
  const handlers = {
    onPointerDown: () => {
      dragging.current = true;
    },
    onPointerUp: end,
    onKeyUp: end,
    onBlur: end,
  };
  return { local, change, handlers };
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
  const { local, change, handlers } = useSliderValue(props.value, props.onChange);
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
        {...handlers}
        onChange={(e) => change(Number(e.target.value))}
      />
      <span className="num row-value">{local.toFixed(props.digits ?? 0)}</span>
    </div>
  );
}

/**
 * 1 行 = ラベル | 範囲 (つまみ 2 つ) | 「下限–上限」。1 本の数直線 (対数目盛り) の上に、下限と上限のつまみを置き、
 * その間を塗る。下限は min〜split、上限は split〜max の範囲を動く (2 つのつまみは交差しない)。
 * つまみは指 / マウスの位置にそのまま付いていき、値は切りのよい数に丸める (`round`)。矢印キーでも動かせる。
 */
export function RangeSlider(props: {
  label: string;
  note?: string;
  low: number;
  high: number;
  min: number;
  split: number;
  max: number;
  /** 値を切りのよい数に丸める。 */
  round: (value: number) => number;
  lowLabel: string;
  highLabel: string;
  testId?: string;
  onLow: (value: number) => void;
  onHigh: (value: number) => void;
}) {
  const id = useId();
  const low = useSliderValue(props.low, props.onLow);
  const high = useSliderValue(props.high, props.onHigh);
  const rail = useRef<HTMLSpanElement>(null);
  // 動かしている間のつまみの位置 (0〜1)。値は丸めるが、つまみは丸めない
  const [drag, setDrag] = useState<{ which: "low" | "high"; at: number } | null>(null);
  // つかんでいるつまみ。2 つが重なっているとき (どちらも split) は null にしておき、動かした向きで決める
  const active = useRef<"low" | "high" | null>(null);
  const { min, split, max, round } = props;
  const span = Math.log(max / min);
  const position = (v: number) => Math.log(Math.min(max, Math.max(min, v)) / min) / span;
  const mid = position(split);
  const limit = (which: "low" | "high", at: number) =>
    which === "low" ? Math.min(mid, Math.max(0, at)) : Math.min(1, Math.max(mid, at));
  const valueAt = (which: "low" | "high", at: number) => {
    const [from, to] = which === "low" ? [min, split] : [split, max];
    return Math.min(to, Math.max(from, round(min * Math.exp(at * span))));
  };
  const pointerAt = (e: { clientX: number }) => {
    const r = rail.current?.getBoundingClientRect();
    return r && r.width > 0 ? (e.clientX - r.left) / r.width : 0;
  };
  const move = (which: "low" | "high", raw: number) => {
    const at = limit(which, raw);
    setDrag({ which, at });
    (which === "low" ? low : high).change(valueAt(which, at));
  };
  const release = () => {
    setDrag(null);
    low.handlers.onPointerUp();
    high.handlers.onPointerUp();
  };
  const thumb = (which: "low" | "high") => {
    const state = which === "low" ? low : high;
    const at = drag?.which === which ? drag.at : position(state.local);
    const [from, to] = which === "low" ? [min, split] : [split, max];
    return (
      <span
        className="range2-thumb"
        role="slider"
        tabIndex={0}
        style={{ left: `${at * 100}%` }}
        aria-label={which === "low" ? props.lowLabel : props.highLabel}
        aria-valuemin={from}
        aria-valuemax={to}
        aria-valuenow={state.local}
        data-testid={props.testId ? `${props.testId}-${which}` : undefined}
        onPointerDown={(e) => {
          e.preventDefault();
          e.stopPropagation();
          e.currentTarget.setPointerCapture(e.pointerId);
          e.currentTarget.focus();
          low.handlers.onPointerDown();
          high.handlers.onPointerDown();
          active.current = position(low.local) === position(high.local) ? null : which;
          setDrag({ which, at });
        }}
        onPointerMove={(e) => {
          if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
          const to = pointerAt(e);
          active.current ??= to < mid ? "low" : "high";
          move(active.current, to);
        }}
        onPointerUp={release}
        onPointerCancel={release}
        onKeyDown={(e) => {
          // 1 回で数直線の 1 % (PageUp / PageDown は 10 %)
          const by =
            e.key === "ArrowRight" || e.key === "ArrowUp"
              ? 0.01
              : e.key === "ArrowLeft" || e.key === "ArrowDown"
                ? -0.01
                : e.key === "PageUp"
                  ? 0.1
                  : e.key === "PageDown"
                    ? -0.1
                    : 0;
          const to01 =
            e.key === "Home"
              ? which === "low"
                ? 0
                : mid
              : e.key === "End"
                ? which === "low"
                  ? mid
                  : 1
                : null;
          if (by === 0 && to01 === null) return;
          e.preventDefault();
          let next = to01 ?? limit(which, position(state.local) + by);
          // 丸めた結果が同じ値なら、値が変わるところまで進める
          for (let i = 0; i < 20 && to01 === null && valueAt(which, next) === state.local; i++) {
            const further = limit(which, next + by);
            if (further === next) break;
            next = further;
          }
          state.change(valueAt(which, next));
        }}
        onKeyUp={state.handlers.onKeyUp}
        onBlur={state.handlers.onBlur}
      />
    );
  };
  const a = drag?.which === "low" ? drag.at : position(low.local);
  const b = drag?.which === "high" ? drag.at : position(high.local);
  return (
    <div className="row3">
      <RowLabel id={id} label={props.label} note={props.note} />
      <span className="row-control range2" role="group" aria-labelledby={id}>
        <span
          className="range2-rail"
          ref={rail}
          onPointerDown={(e) => {
            // 線の上を押したら、近いほうのつまみをそこへ動かす
            const at = pointerAt(e);
            const which = Math.abs(at - a) <= Math.abs(at - b) ? "low" : "high";
            move(which, at);
            setDrag(null);
            (which === "low" ? low : high).handlers.onPointerUp();
          }}
        >
          <span className="range2-fill" style={{ left: `${a * 100}%`, right: `${(1 - b) * 100}%` }} />
          {thumb("low")}
          {thumb("high")}
        </span>
      </span>
      <span className="num row-value range2-value">
        {low.local.toFixed(0)}–{high.local.toFixed(0)}
      </span>
    </div>
  );
}
