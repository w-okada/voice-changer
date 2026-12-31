import { useEffect, useState, type ReactNode } from "react";
import type { Sample } from "../../api/types";
import { Notice } from "../../components/Field";
import { client, useStore, useT } from "../../store";

/** public/licenses.json (tools/gen-licenses.mjs が作る)。text は texts の番号で、文面が無いものは -1。 */
interface Files {
  /** このアプリ自身のライセンスの全文 (無ければ空)。 */
  app: string;
  packages: { name: string; version: string; license: string; url: string; text: number }[];
  texts: string[];
}

function External(props: { href: string | undefined; children: ReactNode }) {
  return (
    <a href={props.href} target="_blank" rel="noopener noreferrer">
      {props.children}
    </a>
  );
}

/** ライセンス情報: このアプリ、取得するモデル、配布物に入っているソフトウェア。 */
export function Licenses() {
  const t = useT();
  const info = useStore((s) => s.info!);
  const shared = useStore((s) => s.info?.shared_model_files ?? null);
  const [files, setFiles] = useState<Files | "failed" | null>(null);
  const [samples, setSamples] = useState<Sample[]>([]);
  useEffect(() => {
    // 一覧は大きいので、開いたときにだけ読む
    fetch("./licenses.json")
      .then((r) => (r.ok ? (r.json() as Promise<Files>) : Promise.reject(new Error(String(r.status)))))
      .then(setFiles, () => setFiles("failed"));
    client.samples().then(
      (r) => setSamples(r.samples),
      () => setSamples([]),
    );
  }, []);
  const list = files === "failed" ? null : files;
  return (
    <>
      {list?.app ? (
        <section className="stack tight">
          <h3>{t("licensesApp")}</h3>
          <div className="licenses" data-testid="license-app">
            <details>
              <summary>
                {info.name} {info.version}
                <span className="soft">MIT</span>
              </summary>
              <pre>{list.app}</pre>
            </details>
          </div>
        </section>
      ) : null}
      <section className="stack tight">
        <h3>{t("licensesModels")}</h3>
        <ul className="licenses" data-testid="license-models">
          {(shared?.sources ?? []).map((s) => (
            <li key={s.file}>
              <span>
                {s.name} <External href={shared?.repository}>{shared?.repository}</External>
              </span>
              <span className="soft">{s.license}</span>
            </li>
          ))}
          {samples.map((s) => (
            <li key={s.id}>
              <span>
                {t("licensesSample", { name: s.name })} ({t("sampleCredit", { credit: s.credit })})
              </span>
              <External href={s.terms_url}>{t("sampleTerms")}</External>
            </li>
          ))}
        </ul>
        <p className="soft small">{t("licensesModelsNote")}</p>
      </section>
      <section className="stack tight">
        <h3>{t("licensesSoftware")}</h3>
        <p className="soft small">{t("licensesSoftwareNote")}</p>
        {files === "failed" ? <Notice tone="bad">{t("licensesFailed")}</Notice> : null}
        {list ? (
          <div className="licenses" data-testid="license-list">
            {list.packages.map((p) => (
              <details key={`${p.name}@${p.version}`}>
                <summary>
                  {p.name} {p.version}
                  <span className="soft">{p.license}</span>
                </summary>
                {p.url ? <External href={p.url}>{p.url}</External> : null}
                {p.text >= 0 ? <pre>{list.texts[p.text]}</pre> : null}
              </details>
            ))}
          </div>
        ) : null}
      </section>
    </>
  );
}
