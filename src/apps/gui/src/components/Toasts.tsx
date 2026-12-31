import { dismissToast, useStore, useT } from "../store";
import { Icon } from "./Icon";

/** 右下に積む通知。閉じるまで残る。 */
export function Toasts() {
  const toasts = useStore((s) => s.toasts);
  const t = useT();
  return (
    <div className="toasts" role="alert">
      {toasts.map((toast) => (
        <div className="toast" key={toast.id}>
          <span className="break">
            {toast.text}
            {toast.count > 1 ? ` ×${toast.count}` : ""}
          </span>
          <button className="ghost" aria-label={t("dismiss")} onClick={() => dismissToast(toast.id)}>
            <Icon name="close" size={16} />
          </button>
        </div>
      ))}
    </div>
  );
}
