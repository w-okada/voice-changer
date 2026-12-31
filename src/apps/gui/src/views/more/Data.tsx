import { useEffect, useState } from "react";
import type { ResetReport, ResetTarget, StorageInfo } from "../../api/types";
import { Tip } from "../../components/Tip";
import type { Key } from "../../i18n";
import { client, toast, useStore, useT } from "../../store";
import { bytes } from "./bytes";

const TARGETS: { id: ResetTarget; label: Key; help: Key; count: Key }[] = [
  { id: "settings", label: "tSettings", help: "tSettingsHelp", count: "countFiles" },
  { id: "model_settings", label: "tModelSettings", help: "tModelSettingsHelp", count: "countModels" },
  { id: "models", label: "tModels", help: "tModelsHelp", count: "countModels" },
  { id: "cache", label: "tCache", help: "tCacheHelp", count: "countItems" },
  { id: "shared_models", label: "tSharedModels", help: "tSharedModelsHelp", count: "countFiles" },
  { id: "gpu_runtime", label: "gpuRuntime", help: "tGpuRuntimeHelp", count: "countFiles" },
  { id: "tls", label: "tTls", help: "tTlsHelp", count: "countFiles" },
  { id: "logs", label: "tLogs", help: "tLogsHelp", count: "countFiles" },
];
type Target = (typeof TARGETS)[number];
/** 消すと取り返しにくいもの (確認を 2 段にする)。 */
const STRONG: ResetTarget[] = ["models", "shared_models"];

function Report(props: { report: ResetReport }) {
  const t = useT();
  const { freed_bytes, kept, failed } = props.report;
  return (
    <div className="report stack tight" data-testid="reset-result" role="status">
      <strong>{t("resetDone", { size: bytes(freed_bytes) })}</strong>
      {kept.length > 0 ? <span className="soft small">{t("resetKept", { n: kept.length })}</span> : null}
      {failed.length > 0 ? (
        <div className="bad small" data-testid="reset-failed">
          {t("resetFailed")}
          {failed.map((f) => (
            <div key={f.path} className="break">
              {f.path} — {f.reason}
            </div>
          ))}
        </div>
      ) : null}
    </div>
  );
}

/** データ管理: 置き場と区分ごとの使用量を出し、選んだ区分を初期化する。 */
export function Data() {
  const t = useT();
  const active = useStore((s) => s.status?.state === "running" || s.status?.state === "loading");
  const [storage, setStorage] = useState<StorageInfo | null>(null);
  const [picked, setPicked] = useState<ResetTarget[]>([]);
  const [step, setStep] = useState<"pick" | "confirm" | "strong">("pick");
  const [busy, setBusy] = useState(false);
  const [report, setReport] = useState<ResetReport | null>(null);
  useEffect(() => {
    client
      .storage()
      .then(setStorage)
      .catch((e: unknown) => toast(String(e)));
  }, []);
  if (!storage) return null;

  const of = (id: ResetTarget) => storage.targets.find((x) => x.target === id);
  const usable = (id: ResetTarget) => {
    const x = of(id);
    return !!x && (x.files > 0 || x.items > 0);
  };
  const usage = ({ id, count }: Target) => {
    const x = of(id);
    if (!x || !usable(id)) return x?.note ? t("dataExcluded") : "—";
    const n = t(count, { n: x.items });
    return id === "model_settings" ? n : `${n}, ${bytes(x.bytes)}`;
  };
  const all = TARGETS.map((x) => x.id).filter(usable);
  const again = step === "confirm" && picked.some((x) => STRONG.includes(x));
  const reset = async () => {
    setBusy(true);
    try {
      const r = await client.reset(picked);
      setReport(r.reset);
      setStorage(r.storage);
      setPicked([]);
    } catch (e) {
      toast(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
      setStep("pick");
    }
  };
  return (
    <>
      <dl className="facts">
        <dt>{t("dataDir")}</dt>
        <dd data-testid="data-dir">{storage.data_dir}</dd>
      </dl>
      {report ? <Report report={report} /> : null}
      {step === "pick" ? (
        <>
          <p className="soft small">{t("dataHelp")}</p>
          <ul className="targets" data-testid="data-targets">
            {TARGETS.map((x) => (
              <li key={x.id} data-disabled={!usable(x.id) || undefined}>
                <label>
                  <input
                    type="checkbox"
                    checked={picked.includes(x.id)}
                    disabled={!usable(x.id)}
                    data-testid={`pick-${x.id}`}
                    onChange={(e) =>
                      setPicked(e.target.checked ? [...picked, x.id] : picked.filter((id) => id !== x.id))
                    }
                  />
                  {t(x.label)}
                </label>
                <Tip
                  tip={
                    <>
                      {t(x.help)}
                      {of(x.id)?.note ? <p>{of(x.id)?.note}</p> : null}
                      <p className="break">{of(x.id)?.path}</p>
                    </>
                  }
                >
                  <span className="num" data-testid={`usage-${x.id}`}>
                    {usage(x)}
                  </span>
                </Tip>
              </li>
            ))}
          </ul>
          {storage.other.length > 0 ? (
            <p className="soft small break" data-testid="data-other">
              {t("dataOther", { names: storage.other.join(", ") })}
            </p>
          ) : null}
          <div className="row">
            <button
              disabled={all.length === 0}
              onClick={() => setPicked(picked.length === all.length ? [] : all)}
              data-testid="pick-all"
            >
              {t("dataSelectAll")}
            </button>
            <button
              className="danger"
              disabled={picked.length === 0}
              onClick={() => {
                setReport(null);
                setStep("confirm");
              }}
              data-testid="reset-open"
            >
              {t("dataReset")}
            </button>
            {all.length === 0 ? <span className="soft small">{t("dataNothing")}</span> : null}
          </div>
        </>
      ) : (
        <div
          className="stack"
          data-testid="reset-confirm"
          role="alertdialog"
          aria-label={t("resetConfirmTitle")}
        >
          <strong className="bad">{t("resetConfirmTitle")}</strong>
          <ul className="targets">
            {TARGETS.filter((x) => picked.includes(x.id)).map((x) => (
              <li key={x.id}>
                <span>{t(x.label)}</span>
                <span className="num">{usage(x)}</span>
              </li>
            ))}
          </ul>
          {active ? <p>{t("resetStops")}</p> : null}
          {step === "strong" ? <strong data-testid="reset-strong">{t("resetStrong")}</strong> : null}
          <div className="row">
            <button onClick={() => setStep("pick")} disabled={busy} data-testid="reset-cancel">
              {t("cancel")}
            </button>
            {again ? (
              <button onClick={() => setStep("strong")} data-testid="reset-continue">
                {t("resetContinue")}
              </button>
            ) : (
              <button className="danger" onClick={() => void reset()} disabled={busy} data-testid="reset-do">
                {t(step === "strong" ? "resetDoStrong" : "resetDo")}
              </button>
            )}
          </div>
        </div>
      )}
    </>
  );
}
