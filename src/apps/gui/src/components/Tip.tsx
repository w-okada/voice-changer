import { useEffect, useId, useRef, useState, type ReactNode } from "react";

/**
 * 小さなツールチップ。マウスを載せたとき、キーボードでフォーカスしたとき、押したとき (タッチ) に出る。
 * 画面の右端で切れないよう、出したときに位置を確かめて、はみ出すなら右寄せにする。
 */
export function Tip(props: { tip: ReactNode; children: ReactNode; className?: string; testId?: string }) {
  const [pinned, setPinned] = useState(false);
  const [alignEnd, setAlignEnd] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const bubble = useRef<HTMLDivElement>(null);
  const id = useId();
  const place = () => {
    const b = bubble.current;
    const host = box.current;
    if (!b || !host) return;
    // 左寄せで置いたときの右端が画面を超えるなら右寄せ
    setAlignEnd(host.getBoundingClientRect().left + b.offsetWidth > document.documentElement.clientWidth - 8);
  };
  useEffect(() => {
    if (!pinned) return;
    const close = (e: Event) => {
      if (!box.current?.contains(e.target as Node)) setPinned(false);
    };
    document.addEventListener("pointerdown", close);
    return () => document.removeEventListener("pointerdown", close);
  }, [pinned]);
  return (
    <div
      ref={box}
      className={`tip-host ${props.className ?? ""}`}
      tabIndex={0}
      aria-describedby={id}
      data-pinned={pinned}
      data-testid={props.testId}
      onMouseEnter={place}
      onFocus={place}
      onClick={() => {
        place();
        setPinned(!pinned);
      }}
      onKeyDown={(e) => {
        if (e.key === "Escape") setPinned(false);
      }}
    >
      {props.children}
      <div ref={bubble} id={id} role="tooltip" className="tip" data-align={alignEnd ? "end" : "start"}>
        {props.tip}
      </div>
    </div>
  );
}
