import { useEffect, useId, useRef, useState, type ReactNode } from "react";

/**
 * 小さなツールチップ。マウスを載せたとき、キーボードでフォーカスしたとき、押したとき (タッチ) に出る。
 * 画面の端で切れないよう、出すときに位置を決める: 左寄せ。右にはみ出すなら右寄せ。それで左にはみ出すなら画面の左端から。
 */
export function Tip(props: { tip: ReactNode; children: ReactNode; className?: string; testId?: string }) {
  const [pinned, setPinned] = useState(false);
  const [left, setLeft] = useState(0);
  const box = useRef<HTMLDivElement>(null);
  const bubble = useRef<HTMLDivElement>(null);
  const id = useId();
  const place = () => {
    const b = bubble.current;
    const host = box.current;
    if (!b || !host) return;
    // まだ表示されていないと幅が 0 になるので、測る間だけ表示する
    b.style.display = "block";
    const width = b.offsetWidth;
    b.style.display = "";
    const margin = 8;
    const h = host.getBoundingClientRect();
    const overflows = h.left + width > document.documentElement.clientWidth - margin;
    setLeft(Math.max(margin, overflows ? h.right - width : h.left) - h.left);
  };
  useEffect(() => {
    if (!pinned) return;
    const close = (e: Event) => {
      if (!box.current?.contains(e.target as Node)) setPinned(false);
    };
    document.addEventListener("pointerdown", close);
    window.addEventListener("resize", place); // 開いたまま画面を回転したときなど
    return () => {
      document.removeEventListener("pointerdown", close);
      window.removeEventListener("resize", place);
    };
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
      <div ref={bubble} id={id} role="tooltip" className="tip" style={{ left }}>
        {props.tip}
      </div>
    </div>
  );
}
