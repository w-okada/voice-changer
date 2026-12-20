import { useEffect, useState } from "react";
import type { Sample } from "../api/types";
import { Dialog } from "../components/Dialog";
import { client, useStore, useT } from "../store";

/** public/licenses.json (tools/gen-licenses.mjs が作る)。text は texts の番号で、文面が無いものは -1。 */
interface Licenses {
  /** このアプリ自身のライセンスの全文 (無ければ空)。 */
  app: string;
  packages: { name: string; version: string; license: string; url: string; text: number }[];
  texts: string[];
}

/** ライセンス情報: このアプリ、取得するモデル、配布物に入っているソフトウェア。 */
export function LicensesDialog(props: { onClose: () => void }) {
  const t = useT();
  const info = useStore((s) => s.info);
  const shared = useStore((s) => s.info?.shared_model_files ?? null);
  const [licenses, setLicenses] = useState<Licenses | null>(null);
  const [failed, setFailed] = useState(false);
  const [samples, setSamples] = useState<Sample[]>([]);
  useEffect(() => {
    // 一覧は大きいので、開いたときにだけ読む
    fetch("./licenses.json")
      .then((r) => (r.ok ? (r.json() as Promise<Licenses>) : Promise.reject(new Error(String(r.status)))))
      .then(setLicenses)
      .catch(() => setFailed(true));
    client
      .samples()
      .then((r) => setSamples(r.samples))
      .catch(() => setSamples([]));
  }, []);

  return (
    <Dialog title={t("licenses")} onClose={props.onClose} wide>
      {licenses?.app ? (
        <section className="stack">
          <h3>{t("licensesApp")}</h3>
          <div className="licenses" data-testid="license-app">
            <details>
              <summary>
                <span>
                  {info?.name} {info?.version}
                </span>
                <span className="muted">MIT</span>
              </summary>
              <pre>{licenses.app}</pre>
            </details>
          </div>
        </section>
      ) : null}
      <section className="stack">
        <h3>{t("licensesModels")}</h3>
        <div className="licenses" data-testid="license-models">
          {(shared?.sources ?? []).map((s) => (
            <div className="license-line" key={s.file}>
              <span>
                {s.name}{" "}
                <a href={shared?.repository} target="_blank" rel="noopener noreferrer">
                  {shared?.repository}
                </a>
              </span>
              <span className="muted">{s.license}</span>
            </div>
          ))}
          {samples.map((s) => (
            <div className="license-line" key={s.id}>
              <span>
                {t("licensesSample", { name: s.name })} ({t("sampleCredit", { credit: s.credit })})
              </span>
              <a href={s.terms_url} target="_blank" rel="noopener noreferrer">
                {t("sampleTerms")}
              </a>
            </div>
          ))}
        </div>
        <p className="muted small">{t("licensesModelsNote")}</p>
      </section>
      <section className="stack">
        <h3>{t("licensesSoftware")}</h3>
        <span className="muted">{t("licensesSoftwareNote")}</span>
        {failed ? <div className="notice error">{t("licensesFailed")}</div> : null}
        {licenses ? (
          <div className="licenses" data-testid="license-list">
            {licenses.packages.map((p) => (
              <details key={`${p.name}@${p.version}`}>
                <summary>
                  <span>
                    {p.name} {p.version}
                  </span>
                  <span className="muted">{p.license}</span>
                </summary>
                {p.url ? (
                  <a href={p.url} target="_blank" rel="noopener noreferrer">
                    {p.url}
                  </a>
                ) : null}
                {p.text >= 0 ? <pre>{licenses.texts[p.text]}</pre> : null}
              </details>
            ))}
          </div>
        ) : null}
      </section>
    </Dialog>
  );
}
