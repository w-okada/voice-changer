import { useState } from "react";
import { languages, type Lang } from "./i18n";
import { connect, setLang, setTheme, useStore, useT } from "./store";
import { Toasts } from "./components/Toasts";
import { links } from "./links";
import { LicensesDialog } from "./views/LicensesDialog";
import { WelcomeDialog } from "./views/WelcomeDialog";
import { ModelsCard } from "./views/ModelsCard";
import { SharedModelsCard } from "./views/SharedModelsCard";
import { PortraitCard, PerformanceCard } from "./views/StatusCards";
import { MainControls, RouteCard, GainsCard, TuningCard } from "./views/Controls";
import { AdvancedDialog, AudioDialog, ServerInfoDialog } from "./views/SettingsDialogs";
import { DataDialog, LogsDialog } from "./views/DataDialogs";

export type DialogName = "audio" | "advanced" | "server" | "data" | "logs" | "licenses" | null;

function Header() {
  const t = useT();
  const connected = useStore((s) => s.connected);
  const everConnected = useStore((s) => s.info !== null);
  const lang = useStore((s) => s.lang);
  const theme = useStore((s) => s.theme);
  // 版: つながっていればサーバのもの、まだなら画面のビルド時のもの
  const version = useStore((s) => s.info?.version) ?? __APP_VERSION__;
  const label = connected ? t("connected") : everConnected ? t("disconnected") : t("connecting");
  return (
    <header className="header">
      <div className="header-inner">
        <div className="row">
          <h1>{t("appName")}</h1>
          <span className="version" data-testid="version">
            v{version}
          </span>
          <span className="dot" data-state={connected ? "ok" : everConnected ? "bad" : "wait"} />
          <span className="muted" data-testid="connection">
            {label}
          </span>
        </div>
        <div className="row">
          {links.some((l) => l.url) ? (
            <nav className="header-links" data-testid="header-links">
              {links
                .filter((l) => l.url)
                .map((l) => (
                  <a
                    key={l.name}
                    href={l.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    title={t("linkNewTab", { name: l.name })}
                  >
                    {l.label ? t(l.label) : l.name}
                  </a>
                ))}
            </nav>
          ) : null}
          <button onClick={() => setTheme(theme === "dark" ? "light" : "dark")} data-testid="theme">
            {t("theme")}: {theme === "dark" ? t("themeDark") : t("themeLight")}
          </button>
          <select
            aria-label={t("language")}
            value={lang}
            onChange={(e) => setLang(e.target.value as Lang)}
            data-testid="language"
          >
            {languages.map((l) => (
              <option key={l.id} value={l.id}>
                {l.name}
              </option>
            ))}
          </select>
        </div>
      </div>
    </header>
  );
}

export function App() {
  const t = useT();
  const ready = useStore((s) => s.ready);
  const connected = useStore((s) => s.connected);
  const loaded = useStore((s) => s.info !== null && s.settings !== null);
  const [dialog, setDialog] = useState<DialogName>(null);
  // 起動のたびに 1 回、案内を出す
  const [welcome, setWelcome] = useState(true);
  if (!ready) return null;
  return (
    <>
      <Header />
      <main className="main">
        {!connected ? (
          <div className="notice error row between" data-testid="offline">
            <span>{t("disconnectedDetail")}</span>
            <button onClick={() => void connect()}>{t("retryNow")}</button>
          </div>
        ) : null}
        {loaded ? (
          <>
            <SharedModelsCard />
            <ModelsCard />
            <div className="columns">
              <div className="stack">
                <PortraitCard />
                <PerformanceCard />
              </div>
              <div className="stack">
                <MainControls />
                <RouteCard onAudio={() => setDialog("audio")} />
                <GainsCard />
                <TuningCard />
              </div>
            </div>
            <section className="card">
              <h2>{t("moreOptions")}</h2>
              <div className="row">
                <button onClick={() => setDialog("advanced")} data-testid="open-advanced">
                  {t("advancedSettings")}
                </button>
                <button onClick={() => setDialog("server")} data-testid="open-server">
                  {t("serverInfo")}
                </button>
                <button onClick={() => setDialog("logs")} data-testid="open-logs">
                  {t("logs")}
                </button>
                <button onClick={() => setDialog("data")} data-testid="open-data">
                  {t("data")}
                </button>
                <button onClick={() => setDialog("licenses")} data-testid="open-licenses">
                  {t("licenses")}
                </button>
              </div>
            </section>
          </>
        ) : null}
      </main>
      {welcome ? <WelcomeDialog onClose={() => setWelcome(false)} /> : null}
      {dialog === "licenses" ? <LicensesDialog onClose={() => setDialog(null)} /> : null}
      {dialog === "audio" ? <AudioDialog onClose={() => setDialog(null)} /> : null}
      {dialog === "advanced" ? <AdvancedDialog onClose={() => setDialog(null)} /> : null}
      {dialog === "server" ? <ServerInfoDialog onClose={() => setDialog(null)} /> : null}
      {dialog === "data" ? <DataDialog onClose={() => setDialog(null)} /> : null}
      {dialog === "logs" ? <LogsDialog onClose={() => setDialog(null)} /> : null}
      <Toasts />
    </>
  );
}
