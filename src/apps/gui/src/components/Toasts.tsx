import { dismissToast, useStore, useT } from "../store";

/** 右上に積む通知。閉じるまで残る。 */
export function Toasts() {
  const toasts = useStore((s) => s.toasts);
  const t = useT();
  return (
    <div className="toasts" role="alert">
      {toasts.map((toast) => (
        <div className="toast" key={toast.id}>
          <span style={{ flex: 1 }}>
            {toast.text}
            {toast.count > 1 ? ` ×${toast.count}` : ""}
          </span>
          <button onClick={() => dismissToast(toast.id)}>{t("dismiss")}</button>
        </div>
      ))}
    </div>
  );
}
