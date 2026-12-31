import { useEffect, useId, useRef, useState, type ReactNode } from "react";

/**
 * ツールチップ。マウスを載せたとき、キーボードでフォーカスしたとき、押したとき (タッチ) に出る。
 * popover で top layer に置くので、スクロールする枠に切られず、ダイアログの後ろにも隠れない。
 */
export function Tip(props: { tip: ReactNode; children: ReactNode; className?: string; testId?: string }) {
  const [hover, setHover] = useState(false);
  const [pinned, setPinned] = useState(false);
  const host = useRef<HTMLSpanElement>(null);
  const bubble = useRef<HTMLDivElement>(null);
  const id = useId();
  const open = hover || pinned;
  useEffect(() => {
    const b = bubble.current;
    if (!open || !b || !host.current) return;
    b.showPopover?.();
    const place = () => {
      const at = host.current!.getBoundingClientRect();
      const { offsetWidth: w, offsetHeight: h } = b;
      const { clientWidth, clientHeight } = document.documentElement;
      const rtl = document.documentElement.dir === "rtl";
      const left = rtl ? at.right - w : at.left;
      b.style.left = `${Math.max(8, Math.min(left, clientWidth - w - 8))}px`;
      b.style.top = `${at.bottom + 8 + h > clientHeight ? Math.max(8, at.top - h - 8) : at.bottom + 8}px`;
    };
    place();
    const away = (e: Event) => {
      if (!host.current?.contains(e.target as Node)) setPinned(false);
    };
    document.addEventListener("pointerdown", away);
    window.addEventListener("resize", place);
    window.addEventListener("scroll", place, true);
    return () => {
      document.removeEventListener("pointerdown", away);
      window.removeEventListener("resize", place);
      window.removeEventListener("scroll", place, true);
      b.hidePopover?.();
    };
  }, [open]);
  return (
    <>
      <span
        ref={host}
        className={props.className ?? "hint"}
        tabIndex={0}
        aria-describedby={id}
        data-testid={props.testId}
        onPointerEnter={(e) => e.pointerType === "mouse" && setHover(true)}
        onPointerLeave={() => setHover(false)}
        onFocus={(e) => e.target.matches(":focus-visible") && setHover(true)}
        onBlur={() => {
          setHover(false);
          setPinned(false);
        }}
        onClick={() => setPinned(!pinned)}
      >
        {props.children}
      </span>
      <div ref={bubble} id={id} role="tooltip" popover="manual" className="tip" data-open={open}>
        {props.tip}
      </div>
    </>
  );
}
