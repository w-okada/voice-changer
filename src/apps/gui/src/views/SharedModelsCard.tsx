import type { SharedFile } from "../api/types";
import { actions, useStore, useT } from "../store";

function mb(n: number): string {
  return (n / 1048576).toFixed(1);
}

function FileRow(props: { name: string; file: SharedFile; path: string | undefined; url?: string }) {
  const t = useT();
  const f = props.file;
  const label = {
    missing: t("sharedMissing"),
    downloading: t("sharedDownloading"),
    verifying: t("sharedVerifying"),
    ready: t("sharedReady"),
    error: t("sharedError"),
  }[f.state];
  const percent = f.total > 0 ? Math.floor((f.bytes / f.total) * 100) : 0;
  return (
    <div className="stack tight" data-testid={`shared-${props.name}`}>
      <div className="row between">
        <strong>{props.name}</strong>
        <span className="num muted" data-testid={`shared-${props.name}-state`}>
          {label}
          {f.state === "downloading" ? ` ${percent}% (${mb(f.bytes)} / ${mb(f.total)} MB)` : ""}
        </span>
      </div>
      {f.state === "downloading" ? <progress max={f.total} value={f.bytes} /> : null}
      {f.state === "verifying" ? <progress /> : null}
      {f.error ? (
        <div className="notice error small" role="alert">
          {f.error}
        </div>
      ) : null}
      {f.state === "missing" || f.state === "error" ? (
        <span className="muted small" style={{ overflowWrap: "anywhere" }}>
          {props.path}
          {props.url ? (
            <>
              <br />
              {t("sharedSource")}: {props.url}
            </>
          ) : null}
        </span>
      ) : null}
    </div>
  );
}

/** 共用モデルがそろっていない間だけ出すカード: 進み具合、失敗の理由、やり直し、手で置く場合の案内。 */
export function SharedModelsCard() {
  const t = useT();
  const shared = useStore((s) => s.status?.shared_models ?? null);
  const files = useStore((s) => s.info?.shared_model_files ?? null);
  // 選択中のモデルが ContentVec 以外の特徴抽出モデルで学習されていれば、それも対象にする
  const embedder = useStore((s) => {
    const name = s.models.find((m) => m.id === s.settings?.model_id)?.embedder;
    return name && name !== "contentvec" ? name : null;
  });
  // 軽量化モード 2 (CPU バックエンド、ContentVec のモデル) が選ばれていれば、因果的 HuBERT も対象にする
  const liteMode = useStore((s) => {
    const g = s.settings?.global;
    return g && g.backend === "cpu" && g.lite_mode === "lite2" ? g.lite_mode : null;
  });
  const estimator = useStore((s) => s.settings?.global.f0_estimator ?? "rmvpe");
  if (!shared || !files) return null;
  // 音高の推定: 選ばれているほうだけ (古いサーバでは RMVPE)
  const f0File = estimator === "astraf0" && shared.astraf0 ? shared.astraf0 : shared.rmvpe;
  const f0Index = files.sources.findIndex((s) => s.name === (f0File === shared.rmvpe ? "rmvpe" : "astraf0"));
  const extra = embedder ? (shared.embedders?.find((e) => e.name === embedder) ?? null) : null;
  const extraIndex = files.sources.findIndex((s) => s.name === embedder);
  const causal =
    liteMode && !embedder ? (shared.causal_huberts?.find((e) => e.name === liteMode) ?? null) : null;
  const causalSource = files.sources.find((s) => s.name === liteMode);
  const causalIndex = files.sources.findIndex((s) => s.name === liteMode);
  const all = [shared.hubert, f0File, ...(extra ? [extra] : []), ...(causal ? [causal] : [])];
  if (all.every((f) => f.state === "ready")) return null;
  const busy = all.some((f) => f.state === "downloading" || f.state === "verifying");
  const failed = all.some((f) => f.state === "error");
  const idle = !busy && all.some((f) => f.state === "missing" || f.state === "error");
  return (
    <section className="card" data-testid="shared-card">
      <h2>{t("sharedModels")}</h2>
      <p className="muted">{t("sharedIntro", { license: files.license })}</p>
      <FileRow name="hubert_base.pt" file={shared.hubert} path={files.paths[0]} />
      <FileRow
        name={files.sources[f0Index]?.file ?? "rmvpe.pt"}
        file={f0File}
        path={files.paths[f0Index]}
        url={files.sources[f0Index]?.url}
      />
      {extra && embedder ? (
        <>
          <p className="muted">
            {t("sharedEmbedder", { name: embedder, license: files.sources[extraIndex]?.license ?? "" })}
          </p>
          <FileRow name={`${embedder}.bin`} file={extra} path={files.paths[extraIndex]} />
          {extra.state === "missing" || extra.state === "error" ? (
            <p className="muted small" style={{ overflowWrap: "anywhere" }}>
              {t("sharedSource")}: {files.sources[extraIndex]?.url}
            </p>
          ) : null}
        </>
      ) : null}
      {causal && liteMode && causalSource ? (
        <>
          <p className="muted">
            {t("sharedCausal", { license: causalSource.license })} {t("liteMode2Pending")}
          </p>
          <FileRow
            name={causalSource.file.split("/").pop() ?? causalSource.file}
            file={causal}
            path={files.paths[causalIndex]}
          />
          {causal.state === "missing" || causal.state === "error" ? (
            <p className="muted small" style={{ overflowWrap: "anywhere" }}>
              {t("sharedSource")}: {causalSource.url}
            </p>
          ) : null}
        </>
      ) : null}
      {idle ? (
        <div className="stack tight">
          {!files.auto_download ? <p className="muted">{t("sharedAutoOff")}</p> : null}
          <div className="row">
            <button
              className="primary"
              onClick={() => void actions.downloadSharedModels()}
              data-testid="shared-retry"
            >
              {failed ? t("sharedRetry") : t("sharedDownload")}
            </button>
          </div>
          <p className="muted small">{t("sharedManual")}</p>
          <p className="muted small" style={{ overflowWrap: "anywhere" }}>
            {t("sharedSource")}: {files.repository} (revision {files.revision.slice(0, 12)})
          </p>
        </div>
      ) : null}
      <p className="muted small">{t("externalAccess")}</p>
    </section>
  );
}
