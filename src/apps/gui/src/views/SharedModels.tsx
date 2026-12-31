import type { SharedFile } from "../api/types";
import { Icon } from "../components/Icon";
import { embedderOf, useVoice } from "../selectors";
import { actions, useStore, useT } from "../store";

const mb = (n: number) => (n / 1048576).toFixed(1);

const STATES = {
  missing: "sharedMissing",
  downloading: "sharedDownloading",
  verifying: "sharedVerifying",
  ready: "sharedReady",
  error: "sharedError",
} as const;

function FileRow(props: { name: string; file: SharedFile; path?: string; url?: string }) {
  const t = useT();
  const f = props.file;
  const idle = f.state === "missing" || f.state === "error";
  return (
    <div className="stack tight" data-testid={`shared-${props.name}`}>
      <div className="row">
        <strong className="num">{props.name}</strong>
        <span className="soft num push" data-testid={`shared-${props.name}-state`}>
          {t(STATES[f.state])}
          {f.state === "downloading"
            ? ` ${Math.floor((f.bytes / Math.max(1, f.total)) * 100)}% (${mb(f.bytes)} / ${mb(f.total)} MB)`
            : ""}
        </span>
      </div>
      {f.state === "downloading" ? <progress max={f.total || 1} value={f.bytes} /> : null}
      {f.state === "verifying" ? <progress /> : null}
      {f.error ? (
        <span className="bad small break" role="alert">
          {f.error}
        </span>
      ) : null}
      {idle ? (
        <span className="soft small break">
          {props.path}
          <br />
          {t("sharedSource")}: {props.url}
        </span>
      ) : null}
    </div>
  );
}

/** 共用モデルがそろっていない間だけ出す: 進み具合、失敗の理由、やり直し、手で置く場合の案内。 */
export function SharedModels() {
  const t = useT();
  const shared = useStore((s) => s.status?.shared_models ?? null);
  const files = useStore((s) => s.info?.shared_model_files ?? null);
  const estimator = useStore((s) => s.settings?.global.f0_estimator ?? "rmvpe");
  const lite2 = useStore((s) => {
    const g = s.settings?.global;
    return g?.backend === "cpu" && g.lite_mode === "lite2";
  });
  const embedder = embedderOf(useVoice());
  if (!shared || !files) return null;

  const source = (name: string) => {
    const i = files.sources.findIndex((s) => s.name === name);
    const s = files.sources[i];
    return {
      name: s?.file.split("/").pop() ?? name,
      path: files.paths[i],
      url: s?.url,
      license: s?.license ?? "",
    };
  };
  const f0 = estimator === "astraf0" && shared.astraf0 ? "astraf0" : "rmvpe";
  const feature = embedder ? shared.embedders?.find((e) => e.name === embedder) : undefined;
  const causal = lite2 && !embedder ? shared.causal_huberts?.find((e) => e.name === "lite2") : undefined;
  const rows = [
    { ...source("hubert"), file: shared.hubert },
    { ...source(f0), file: shared[f0]! },
    ...(feature ? [{ ...source(feature.name), file: feature }] : []),
    ...(causal ? [{ ...source("lite2"), file: causal }] : []),
  ];
  const has = (...states: SharedFile["state"][]) => rows.some((r) => states.includes(r.file.state));
  if (!has("missing", "downloading", "verifying", "error")) return null;
  const idle = !has("downloading", "verifying");
  return (
    <section className="shared" data-testid="shared-card">
      <div className="stack">
        <h2>{t("sharedModels")}</h2>
        <p className="soft">{t("sharedIntro", { license: files.license })}</p>
        {feature ? (
          <p className="soft">
            {t("sharedEmbedder", { name: feature.name, license: source(feature.name).license })}
          </p>
        ) : null}
        {causal ? (
          <p className="soft">
            {t("sharedCausal", { license: source("lite2").license })} {t("liteMode2Pending")}
          </p>
        ) : null}
        <p className="soft small">{t("externalAccess")}</p>
      </div>
      <div className="stack">
        {idle ? (
          <>
            {files.auto_download ? null : <p>{t("sharedAutoOff")}</p>}
            <button
              className="primary"
              data-testid="shared-retry"
              onClick={() => void actions.downloadSharedModels()}
            >
              <Icon name="download" />
              {t(has("error") ? "sharedRetry" : "sharedDownload")}
            </button>
            <p className="soft small">{t("sharedManual")}</p>
          </>
        ) : null}
        {rows.map((r) => (
          <FileRow key={r.name} {...r} />
        ))}
        {idle ? (
          <p className="soft small break">
            {t("sharedSource")}: {files.repository} (revision {files.revision.slice(0, 12)})
          </p>
        ) : null}
      </div>
    </section>
  );
}
