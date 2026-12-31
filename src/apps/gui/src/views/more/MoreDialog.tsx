import { useState } from "react";
import { Dialog } from "../../components/Dialog";
import { useT } from "../../store";
import { Advanced } from "./Advanced";
import { Data } from "./Data";
import { Licenses } from "./Licenses";
import { Logs } from "./Logs";
import { ServerInfo } from "./ServerInfo";

const TABS = {
  advanced: { label: "advancedSettings", Body: Advanced },
  server: { label: "serverInfo", Body: ServerInfo },
  logs: { label: "logs", Body: Logs },
  data: { label: "data", Body: Data },
  licenses: { label: "licenses", Body: Licenses },
} as const;
export type Tab = keyof typeof TABS;

/** 詳細メニュー: ふだん使わない設定と情報を、タブに分けて置く。 */
export function MoreDialog(props: { tab?: Tab; onClose: () => void }) {
  const t = useT();
  const [tab, setTab] = useState<Tab>(props.tab ?? "advanced");
  const { Body } = TABS[tab];
  return (
    <Dialog
      title={t("moreOptions")}
      size="l"
      onClose={props.onClose}
      nav={
        <nav className="tabs">
          {(Object.keys(TABS) as Tab[]).map((id) => (
            <button
              key={id}
              aria-current={id === tab ? "page" : undefined}
              data-testid={`open-${id}`}
              onClick={() => setTab(id)}
            >
              {t(TABS[id].label)}
            </button>
          ))}
        </nav>
      }
    >
      <Body key={tab} />
    </Dialog>
  );
}
