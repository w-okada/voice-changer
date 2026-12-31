import { useEffect, useState } from "react";
import { ApiError } from "../api/client";
import type { Sample } from "../api/types";
import { Dialog } from "../components/Dialog";
import { client, toast, useStore, useT } from "../store";

const mb = (n: number) => (n / 1048576).toFixed(0);
const hostOf = (url: string) => (URL.canParse(url) ? new URL(url).host : url);

/**
 * サンプルのモデル (名前、大きさ、利用規約、クレジット) と、取得のボタン。
 * 取得は、利用者がボタンを押したときだけ始まる。進み具合はサーバの状態通知 (status.samples) から。
 */
export function SamplesDialog(props: { onClose: () => void }) {
  const t = useT();
  const progress = useStore((s) => s.status?.samples);
  const [samples, setSamples] = useState<Sample[]>([]);
  const [host, setHost] = useState("");
  // 一覧 (定義と、登録済みかどうか) は、開いたときと、取得中のものの顔ぶれが変わったときに読み直す
  const active = (progress ?? []).map((p) => `${p.id}:${p.state}`).join(",");
  useEffect(() => {
    client
      .samples()
      .then((r) => {
        setSamples(r.samples);
        setHost(hostOf(r.repository));
      })
      .catch(() => setSamples([])); // 古いサーバにはサンプルの API が無い
  }, [active]);
  const call = async (f: () => Promise<{ samples: Sample[] }>) => {
    try {
      setSamples((await f()).samples);
    } catch (e) {
      toast(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    }
  };
  const view = samples.map((s) => ({ ...s, progress: progress?.find((p) => p.id === s.id) ?? s.progress }));
  const busy = (s: Sample) => ["queued", "downloading", "installing"].includes(s.progress.state);
  const idle = view.filter((s) => !busy(s) && s.progress.state !== "installed");
  const getAll = async () => {
    for (const s of idle) await call(() => client.downloadSample(s.id));
  };
  return (
    <Dialog
      title={t("sampleTitle")}
      size="l"
      onClose={props.onClose}
      footer={
        <>
          <span className="soft small">{host ? t("sampleFrom", { host }) : null}</span>
          {idle.length > 1 ? (
            <button className="push" onClick={() => void getAll()} data-testid="sample-get-all">
              {t("sampleGetAll")}
            </button>
          ) : null}
        </>
      }
    >
      <p className="soft">{t("sampleHelp")}</p>
      <ul className="samples" data-testid="samples">
        {view.map((s) => (
          <li key={s.id} data-testid={`sample-${s.id}`} data-state={s.progress.state}>
            {s.icon_url ? (
              <img className="portrait" src={s.icon_url} alt="" loading="lazy" referrerPolicy="no-referrer" />
            ) : (
              <span className="portrait print" />
            )}
            <div>
              <strong>{s.name}</strong>
              <p className="soft small">{t("sampleCredit", { credit: s.credit })}</p>
              <a
                className="small"
                href={s.terms_url}
                target="_blank"
                rel="noopener noreferrer"
                data-testid={`terms-${s.id}`}
              >
                {t("sampleTerms")}
              </a>
            </div>
            {busy(s) ? (
              <div className="get">
                <progress max={s.progress.total || 1} value={s.progress.bytes} />
                <span className="soft small num" data-testid={`sample-progress-${s.id}`}>
                  {s.progress.state === "queued"
                    ? t("sampleWaiting")
                    : s.progress.state === "installing"
                      ? t("sampleInstalling")
                      : `${mb(s.progress.bytes)} / ${mb(s.progress.total)} MB`}
                </span>
                <button
                  onClick={() => void call(() => client.cancelSample(s.id))}
                  data-testid={`sample-cancel-${s.id}`}
                >
                  {t("cancel")}
                </button>
              </div>
            ) : s.progress.state === "installed" ? (
              <span className="get soft small">{t("sharedReady")}</span>
            ) : (
              <div className="get">
                {s.progress.error ? (
                  <span className="bad small break" role="alert">
                    {s.progress.error}
                  </span>
                ) : null}
                <span className="soft small num">{mb(s.bytes)} MB</span>
                <button
                  onClick={() => void call(() => client.downloadSample(s.id))}
                  data-testid={`sample-get-${s.id}`}
                >
                  {t(s.progress.state === "error" ? "tryAgain" : "sampleGet")}
                </button>
              </div>
            )}
          </li>
        ))}
      </ul>
    </Dialog>
  );
}
