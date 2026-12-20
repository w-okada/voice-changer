import { useEffect, useState } from "react";
import { ApiError } from "../api/client";
import type { Sample } from "../api/types";
import { client, toast, useStore, useT } from "../store";

const mb = (n: number) => (n / 1048576).toFixed(0);

/**
 * サンプルを取得するダイアログの中身: サンプルのモデル (名前、大きさ、利用規約、クレジット) と、取得のボタン。
 * 取得は、利用者がボタンを押したときだけ始まる。進み具合はサーバの状態通知 (status.samples) から。
 */
export function SamplesCard() {
  const t = useT();
  const progress = useStore((s) => s.status?.samples);
  const [samples, setSamples] = useState<Sample[] | null>(null);
  const [host, setHost] = useState("");
  // 一覧 (定義と、登録済みかどうか) は、開いたときと、取得中のものの顔ぶれが変わったときに読み直す
  const active = (progress ?? []).map((p) => `${p.id}:${p.state}`).join(",");
  useEffect(() => {
    client
      .samples()
      .then((r) => {
        setSamples(r.samples);
        try {
          setHost(new URL(r.repository).host);
        } catch {
          setHost(r.repository);
        }
      })
      .catch(() => setSamples([])); // 古いサーバ (サンプルの API が無い): 何も出さない
  }, [active]);
  if (!samples || samples.length === 0) return null;
  const call = async (f: () => Promise<{ samples: Sample[] }>) => {
    try {
      setSamples((await f()).samples);
    } catch (e) {
      toast(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    }
  };
  const view = samples.map((s) => ({ ...s, progress: progress?.find((p) => p.id === s.id) ?? s.progress }));
  const busy = (s: (typeof view)[number]) =>
    ["queued", "downloading", "installing"].includes(s.progress.state);
  const idle = view.filter((s) => !busy(s) && s.progress.state !== "installed");
  return (
    <div className="stack" data-testid="samples">
      <div className="stack tight">
        <p className="muted small">{t("sampleHelp")}</p>
      </div>
      <div className="sample-list">
        {view.map((s) => (
          <div className="sample" key={s.id} data-testid={`sample-${s.id}`} data-state={s.progress.state}>
            {s.icon_url ? (
              <img
                className="sample-icon"
                src={s.icon_url}
                alt=""
                loading="lazy"
                referrerPolicy="no-referrer"
              />
            ) : (
              <div className="sample-icon" />
            )}
            <div className="stack tight">
              <strong>{s.name}</strong>
              <span className="muted small">
                {mb(s.bytes)} MB · {t("sampleCredit", { credit: s.credit })} ·{" "}
                <a href={s.terms_url} target="_blank" rel="noopener noreferrer" data-testid={`terms-${s.id}`}>
                  {t("sampleTerms")}
                </a>
              </span>
            </div>
            {busy(s) ? (
              <div className="stack tight">
                <progress max={s.progress.total || 1} value={s.progress.bytes} />
                <span className="muted small" data-testid={`sample-progress-${s.id}`}>
                  {s.progress.state === "queued"
                    ? t("sampleWaiting")
                    : s.progress.state === "installing"
                      ? t("sampleInstalling")
                      : `${mb(s.progress.bytes)} / ${mb(s.progress.total)} MB (${Math.floor(
                          (s.progress.bytes / Math.max(1, s.progress.total)) * 100,
                        )} %)`}
                </span>
              </div>
            ) : s.progress.state === "error" ? (
              <span className="danger small" role="alert">
                {s.progress.error}
              </span>
            ) : null}
            <div className="row">
              {busy(s) ? (
                <button
                  onClick={() => void call(() => client.cancelSample(s.id))}
                  data-testid={`sample-cancel-${s.id}`}
                >
                  {t("cancel")}
                </button>
              ) : s.progress.state !== "installed" ? (
                <button
                  onClick={() => void call(() => client.downloadSample(s.id))}
                  data-testid={`sample-get-${s.id}`}
                >
                  {s.progress.state === "error" ? t("tryAgain") : t("sampleGet")}
                </button>
              ) : null}
            </div>
          </div>
        ))}
      </div>
      <div className="row">
        {idle.length > 1 ? (
          <button
            onClick={() =>
              void (async () => {
                for (const s of idle) await call(() => client.downloadSample(s.id));
              })()
            }
            data-testid="sample-get-all"
          >
            {t("sampleGetAll")}
          </button>
        ) : null}
        <span className="muted small">{t("sampleFrom", { host })}</span>
      </div>
    </div>
  );
}
