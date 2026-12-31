import { useEffect, useRef, type ReactNode } from "react";
import { useT } from "../store";
import { Icon } from "./Icon";

/** 画面中央のダイアログ。Esc と「閉じる」で閉じる。後ろの画面は App が inert にするので、フォーカスは外へ出ない。 */
export function Dialog(props: {
  title: string;
  onClose: () => void;
  size?: "m" | "l";
  /** 左 (狭いときは上) に置くタブ。 */
  nav?: ReactNode;
  footer?: ReactNode;
  children: ReactNode;
}) {
  const t = useT();
  const panel = useRef<HTMLDivElement>(null);
  const onClose = useRef(props.onClose);
  onClose.current = props.onClose;
  useEffect(() => {
    panel.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      // プルダウンを開いている間の Esc は、そちらだけを閉じる
      if (CSS.supports("selector(:open)") && document.querySelector("select:open")) return;
      onClose.current();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  return (
    <div className="overlay" onPointerDown={(e) => e.target === e.currentTarget && props.onClose()}>
      <div
        className="dialog"
        data-size={props.size ?? "m"}
        role="dialog"
        aria-modal="true"
        aria-label={props.title}
        tabIndex={-1}
        ref={panel}
      >
        <header>
          <h2>{props.title}</h2>
          <button
            className="ghost"
            aria-label={t("close")}
            onClick={props.onClose}
            data-testid="dialog-close"
          >
            <Icon name="close" />
          </button>
        </header>
        {props.nav}
        <div className="dialog-body stack">{props.children}</div>
        {props.footer ? <footer className="row">{props.footer}</footer> : null}
      </div>
    </div>
  );
}
