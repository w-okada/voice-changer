// デスクトップアプリ (Tauri のウィンドウ) では、外部リンクを OS の既定のブラウザで開く。
// ウィンドウの中では別タブが開けず、そのまま進むと画面が置き換わってしまうため、http(s) の外部リンクのクリックを
// 横取りして、ウィンドウのプログラム (src-tauri の open_external) に渡す。ブラウザで開いているときは何もしない。
interface TauriInternals {
  invoke: (command: string, args?: Record<string, unknown>) => Promise<unknown>;
}

export function initExternalLinks(): void {
  const tauri = (window as unknown as { __TAURI_INTERNALS__?: TauriInternals }).__TAURI_INTERNALS__;
  if (!tauri) return;
  const open = (event: MouseEvent) => {
    const target = event.target instanceof Element ? event.target.closest("a[href]") : null;
    if (!(target instanceof HTMLAnchorElement)) return;
    if (!/^https?:$/.test(target.protocol) || target.origin === location.origin) return;
    event.preventDefault();
    void tauri.invoke("open_external", { url: target.href }).catch(() => undefined);
  };
  document.addEventListener("click", open, true);
  document.addEventListener("auxclick", open, true);
}
