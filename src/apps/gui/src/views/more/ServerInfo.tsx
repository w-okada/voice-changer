import type { SharedModelsStatus } from "../../api/types";
import { client, useStore, useT } from "../../store";

/** hubert / rmvpe / astraf0 のほかの、特徴抽出モデルは embedders の中、因果的 HuBERT は causal_huberts の中にある。 */
const stateOf = (s: SharedModelsStatus | undefined, name: string) =>
  [
    { name: "hubert", ...s?.hubert },
    { name: "rmvpe", ...s?.rmvpe },
    { name: "astraf0", ...s?.astraf0 },
    ...(s?.embedders ?? []),
    ...(s?.causal_huberts ?? []),
  ].find((f) => f.name === name)?.state ?? "—";

export function ServerInfo() {
  const t = useT();
  const info = useStore((s) => s.info!);
  const status = useStore((s) => s.status);
  const files = info.shared_model_files;
  return (
    // 操作できるものが無いページなので、キーボードでスクロールできるように、フォーカスできるようにする
    <dl className="facts" tabIndex={0}>
      <dt>{t("version")}</dt>
      <dd>
        {info.name} {info.version}
      </dd>
      <dt>{t("apiVersion")}</dt>
      <dd>{info.api}</dd>
      <dt>{t("os")}</dt>
      <dd>
        {info.os} / {info.arch}
      </dd>
      <dt>{t("serverAddress")}</dt>
      <dd>{client.baseUrl || window.location.origin}</dd>
      <dt>{t("backends")}</dt>
      <dd>
        {info.backends
          .filter((b) => b.packaged !== false)
          .map((b) => (
            <div key={b.name}>
              {b.name}: {b.available ? t("available") : `${t("backendUnavailable")} — ${b.reason ?? ""}`}
            </div>
          ))}
      </dd>
      <dt>{t("engine")}</dt>
      <dd>{status?.engine?.description ?? "—"}</dd>
      <dt>{t("audioClient")}</dt>
      <dd data-testid="info-ws">
        {status?.ws
          ? t("wsConnected", { inRate: status.ws.in_sample_rate, outRate: status.ws.out_sample_rate })
          : t("notConnected")}
      </dd>
      <dt>{t("processPriority")}</dt>
      <dd>
        {status?.process_priority ?? info.priority.process} ({info.priority.process_mode})
      </dd>
      <dt>{t("threadPriority")}</dt>
      <dd>{info.priority.conversion_thread}</dd>
      {/* 古いサーバには shared_model_files が無い */}
      {files ? (
        <>
          <dt>{t("sharedModels")}</dt>
          <dd className="stack tight">
            {files.sources.map((s, i) => (
              <div key={s.name}>
                {s.file}: {stateOf(status?.shared_models, s.name)}
                <div className="soft small">{files.paths[i]}</div>
              </div>
            ))}
            <div className="soft small">
              {t("sharedSource")}: {files.repository} (revision {files.revision.slice(0, 12)}, {files.license}
              )
            </div>
            <div className="soft small">{t("externalAccess")}</div>
          </dd>
        </>
      ) : null}
    </dl>
  );
}
