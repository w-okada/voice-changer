import { useCallback, useEffect, useRef, useState } from "react";
import { Notice } from "./components/Field";
import { Toasts } from "./components/Toasts";
import { useVoice } from "./selectors";
import { connect, useStore, useT } from "./store";
import { DeviceErrorNotice } from "./views/devices";
import { Meters } from "./views/Meters";
import { EditDialog, UploadDialog } from "./views/ModelDialogs";
import { MoreDialog, type Tab } from "./views/more/MoreDialog";
import { Rail } from "./views/Rail";
import { SamplesDialog } from "./views/SamplesDialog";
import { SharedModels } from "./views/SharedModels";
import { Stage } from "./views/Stage";
import { InputStrip, OutputStrip, VoiceStrip } from "./views/Strips";
import { WelcomeDialog } from "./views/WelcomeDialog";
import { useVoiceTint } from "./voice";

/** メイン画面の上に開くダイアログ。同時に開くのは 1 つだけ。 */
export type Sheet =
  | { kind: "welcome" }
  | { kind: "upload" }
  | { kind: "samples" }
  | { kind: "edit"; id: string }
  | { kind: "more"; tab?: Tab };

function Opened(props: { sheet: Sheet; onClose: () => void }) {
  const { sheet, onClose } = props;
  switch (sheet.kind) {
    case "welcome":
      return <WelcomeDialog onClose={onClose} />;
    case "upload":
      return <UploadDialog onClose={onClose} />;
    case "samples":
      return <SamplesDialog onClose={onClose} />;
    case "edit":
      return <EditDialog id={sheet.id} onClose={onClose} />;
    case "more":
      return <MoreDialog tab={sheet.tab} onClose={onClose} />;
  }
}

/** 利用者の対応が要ること: 切断、デバイスを開けない、エンジンのエラー、共用モデルがそろっていない。 */
function Alerts() {
  const t = useT();
  const connected = useStore((s) => s.connected);
  const device = useStore((s) => s.status?.device_error ?? null);
  const error = useStore((s) => s.status?.last_error ?? null);
  return (
    <div className="alerts">
      {connected ? null : (
        <Notice
          tone="bad"
          testId="offline"
          actions={<button onClick={() => void connect()}>{t("retryNow")}</button>}
        >
          {t("disconnectedDetail")}
        </Notice>
      )}
      {device ? (
        <DeviceErrorNotice error={device} />
      ) : error ? (
        <Notice tone="bad" testId="last-error">
          <span className="break">{error}</span>
        </Notice>
      ) : null}
      <SharedModels />
    </div>
  );
}

export function App() {
  const ready = useStore((s) => s.ready);
  const loaded = useStore((s) => s.info !== null && s.settings !== null && s.status !== null);
  const connected = useStore((s) => s.connected);
  const state = useStore((s) => s.status?.state ?? "stopped");
  const passthrough = useStore((s) => s.settings?.global.passthrough === true);
  // 起動のたびに 1 回、案内を出す
  const [sheet, setSheet] = useState<Sheet | null>({ kind: "welcome" });
  const opener = useRef<Element | null>(null);
  const open = (next: Sheet) => {
    opener.current = document.activeElement;
    setSheet(next);
  };
  const close = useCallback(() => setSheet(null), []);
  useEffect(() => {
    if (!sheet && opener.current instanceof HTMLElement) opener.current.focus();
  }, [sheet]);
  useVoiceTint(useVoice(), passthrough || !connected);
  if (!ready) return null;
  return (
    <>
      <div className="app" data-state={state} inert={sheet !== null}>
        <Rail open={open} />
        <main className="desk">
          <Alerts />
          {loaded ? (
            <>
              <Stage open={open} />
              <div className="strips">
                <InputStrip />
                <VoiceStrip />
                <OutputStrip />
              </div>
              <Meters open={open} />
            </>
          ) : null}
        </main>
      </div>
      {sheet ? <Opened sheet={sheet} onClose={close} /> : null}
      <Toasts />
    </>
  );
}
