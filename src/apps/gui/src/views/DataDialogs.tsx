import { useCallback, useEffect, useRef, useState } from "react";
import type { LogLevel, LogLine, ResetReport, ResetTarget, StorageInfo, StorageTarget } from "../api/types";
import { Dialog } from "../components/Dialog";
import { Tip } from "../components/Tip";
import { client, toast, useStore, useT } from "../store";
import type { Key as MessageKey } from "../i18n";

function size(n: number): string {
  if (n >= 1 << 30) return `${(n / (1 << 30)).toFixed(2)} GB`;
  if (n >= 1 << 20) return `${(n / (1 << 20)).toFixed(1)} MB`;
  if (n >= 1 << 10) return `${(n / (1 << 10)).toFixed(0)} KB`;
  return `${n} B`;
}

const TARGETS: { id: ResetTarget; label: MessageKey; help: MessageKey; count: MessageKey }[] = [
  { id: "settings", label: "tSettings", help: "tSettingsHelp", count: "countFiles" },
  { id: "model_settings", label: "tModelSettings", help: "tModelSettingsHelp", count: "countModels" },
  { id: "models", label: "tModels", help: "tModelsHelp", count: "countModels" },
  { id: "cache", label: "tCache", help: "tCacheHelp", count: "countItems" },
  { id: "shared_models", label: "tSharedModels", help: "tSharedModelsHelp", count: "countFiles" },
  { id: "gpu_runtime", label: "gpuRuntime", help: "tGpuRuntimeHelp", count: "countFiles" },
  { id: "tls", label: "tTls", help: "tTlsHelp", count: "countFiles" },
  { id: "logs", label: "tLogs", help: "tLogsHelp", count: "countFiles" },
];
/** 消すと取り返しにくいもの (確認を 2 段にする)。 */
const STRONG: ResetTarget[] = ["models", "shared_models"];

/**
 * データ: 置き場と区分ごとの使用量を出し、選んだ区分を初期化する。
 * 確認は 1 段 (何が消えるか、元に戻せないこと)。モデルか共用モデルを含むときは 2 段。
 */
export function DataDialog(props: { onClose: () => void }) {
  const t = useT();
  const running = useStore((s) => s.status?.state === "running" || s.status?.state === "loading");
  const [storage, setStorage] = useState<StorageInfo | null>(null);
  const [picked, setPicked] = useState<ResetTarget[]>([]);
  /** 0: 選ぶ、1: 確認、2: 強い確認 */
  const [step, setStep] = useState(0);
  const [busy, setBusy] = useState(false);
  const [report, setReport] = useState<ResetReport | null>(null);
  useEffect(() => {
    client
      .storage()
      .then(setStorage)
      .catch((e: unknown) => toast(String(e)));
  }, []);
  const of = (id: ResetTarget): StorageTarget | undefined => storage?.targets.find((x) => x.target === id);
  // 選べるもの: 消すものがある区分 (対象外や空のものは選べない)
  const usable = (id: ResetTarget) => {
    const x = of(id);
    return !!x && (x.files > 0 || x.items > 0);
  };
  const usage = (id: ResetTarget, count: MessageKey) => {
    const x = of(id);
    if (!x) return "";
    if (x.files === 0 && x.items === 0) return x.note ? t("dataExcluded") : "—";
    const n = t(count, { n: x.items });
    return id === "model_settings" ? n : `${n} · ${size(x.bytes)}`;
  };
  const toggle = (id: ResetTarget, on: boolean) =>
    setPicked(on ? [...picked.filter((x) => x !== id), id] : picked.filter((x) => x !== id));
  const all = TARGETS.map((x) => x.id).filter(usable);
  const strong = picked.some((x) => STRONG.includes(x));
  const run = async () => {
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
      setStep(0);
    }
  };
  return (
    <Dialog title={t("data")} onClose={props.onClose}>
      {storage ? (
        <>
          <dl className="info">
            <dt>{t("dataDir")}</dt>
            <dd data-testid="data-dir">{storage.data_dir}</dd>
          </dl>
          {report ? (
            <div className="notice stack tight" data-testid="reset-result" role="status">
              <span>{t("resetDone", { size: size(report.freed_bytes) })}</span>
              {report.kept.length > 0 ? (
                <span className="muted small">{t("resetKept", { n: report.kept.length })}</span>
              ) : null}
              {report.failed.length > 0 ? (
                <div className="danger small" data-testid="reset-failed">
                  {t("resetFailed")}
                  {report.failed.map((f) => (
                    <div key={f.path}>
                      {f.path} — {f.reason}
                    </div>
                  ))}
                </div>
              ) : null}
            </div>
          ) : null}
          {step === 0 ? (
            <>
              <p className="muted small">{t("dataHelp")}</p>
              <div className="pick-rows" data-testid="data-targets">
                {TARGETS.map((x) => (
                  <label className="pick-row" key={x.id} data-disabled={usable(x.id) ? undefined : "true"}>
                    <input
                      type="checkbox"
                      checked={picked.includes(x.id)}
                      disabled={!usable(x.id)}
                      data-testid={`pick-${x.id}`}
                      onChange={(e) => toggle(x.id, e.target.checked)}
                    />
                    <span className="row-label">
                      <span>{t(x.label)}</span>
                      <Tip
                        tip={
                          <>
                            {t(x.help)}
                            {of(x.id)?.note ? <p>{of(x.id)?.note}</p> : null}
                            <p>{of(x.id)?.path}</p>
                          </>
                        }
                        className="row-mark"
                      >
                        <span aria-hidden="true">i</span>
                      </Tip>
                    </span>
                    <span className="num muted" data-testid={`usage-${x.id}`}>
                      {usage(x.id, x.count)}
                    </span>
                  </label>
                ))}
              </div>
              {storage.other.length > 0 ? (
                <p className="muted small" data-testid="data-other">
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
                    setStep(1);
                  }}
                  data-testid="reset-open"
                >
                  {t("dataReset")}
                </button>
                {all.length === 0 ? <span className="muted small">{t("dataNothing")}</span> : null}
              </div>
            </>
          ) : (
            <div className="notice error stack" data-testid="reset-confirm" role="alertdialog">
              <strong>{t("resetConfirmTitle")}</strong>
              <div className="pick-rows">
                {TARGETS.filter((x) => picked.includes(x.id)).map((x) => (
                  <div className="pick-row" key={x.id}>
                    <span />
                    <span>{t(x.label)}</span>
                    <span className="num">{usage(x.id, x.count)}</span>
                  </div>
                ))}
              </div>
              {running ? <span>{t("resetStops")}</span> : null}
              {step === 2 ? <strong data-testid="reset-strong">{t("resetStrong")}</strong> : null}
              <div className="row">
                <button onClick={() => setStep(0)} disabled={busy} data-testid="reset-cancel">
                  {t("cancel")}
                </button>
                {strong && step === 1 ? (
                  <button onClick={() => setStep(2)} data-testid="reset-continue">
                    {t("resetContinue")}
                  </button>
                ) : (
                  <button
                    className="danger"
                    onClick={() => void run()}
                    disabled={busy}
                    data-testid="reset-do"
                  >
                    {strong ? t("resetDoStrong") : t("resetDo")}
                  </button>
                )}
              </div>
            </div>
          )}
        </>
      ) : null}
    </Dialog>
  );
}

const LEVELS: { id: LogLevel; label: MessageKey }[] = [
  { id: "error", label: "levelError" },
  { id: "warn", label: "levelWarn" },
  { id: "info", label: "levelInfo" },
  { id: "debug", label: "levelDebug" },
];
/** 画面に持つ行数の上限。 */
const MAX_LINES = 1000;

/** ログ: 直近の行 (レベルで絞る、自動で更新)、コピー、保存。本文は英語 (サーバが書いたまま)。 */
export function LogsDialog(props: { onClose: () => void }) {
  const t = useT();
  const [level, setLevel] = useState<LogLevel>("info");
  const [auto, setAuto] = useState(true);
  const [lines, setLines] = useState<LogLine[]>([]);
  const [dir, setDir] = useState<string | null | undefined>(undefined);
  const [file, setFile] = useState("");
  const last = useRef(0);
  const box = useRef<HTMLPreElement>(null);
  const load = useCallback(
    async (fresh: boolean) => {
      try {
        const r = await client.logs({ lines: 500, level, after: fresh ? 0 : last.current });
        last.current = r.last_seq;
        setDir(r.dir);
        setFile(r.file);
        // いちばん下を見ているときだけ、新しい行に合わせて下へ送る
        const el = box.current;
        const atEnd = !el || el.scrollHeight - el.scrollTop - el.clientHeight < 24;
        setLines((old) => (fresh ? r.lines : [...old, ...r.lines]).slice(-MAX_LINES));
        if (atEnd) requestAnimationFrame(() => el?.scrollTo(0, el.scrollHeight));
      } catch {
        // 切断中は、次の更新で取り直す
      }
    },
    [level],
  );
  useEffect(() => {
    void load(true);
  }, [load]);
  useEffect(() => {
    if (!auto) return;
    const id = setInterval(() => void load(false), 2000);
    return () => clearInterval(id);
  }, [auto, load]);
  const text = lines.map((l) => l.text).join("\n");
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      // クリップボードの API が無い (HTTP で開いた別の PC など): 選択してコピーする
      const area = document.createElement("textarea");
      area.value = text;
      document.body.appendChild(area);
      area.select();
      document.execCommand("copy");
      area.remove();
    }
    toast(t("logsCopied"));
  };
  const save = async () => {
    try {
      const url = URL.createObjectURL(await client.downloadLogs());
      const a = document.createElement("a");
      a.href = url;
      a.download = "vcclient-server-log.txt";
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
    } catch (e) {
      toast(e instanceof Error ? e.message : String(e));
    }
  };
  return (
    <Dialog title={t("logs")} onClose={props.onClose} wide>
      <dl className="info">
        <dt>{t("logsDir")}</dt>
        <dd data-testid="logs-dir">
          {dir === undefined ? "" : dir === null ? t("logsNoFile") : `${dir} (${file})`}
        </dd>
      </dl>
      <div className="row">
        <label className="row">
          <span>{t("logsLevel")}</span>
          <select
            value={level}
            onChange={(e) => setLevel(e.target.value as LogLevel)}
            data-testid="logs-level"
          >
            {LEVELS.map((l) => (
              <option key={l.id} value={l.id}>
                {t(l.label)}
              </option>
            ))}
          </select>
        </label>
        <label className="check">
          <input
            type="checkbox"
            checked={auto}
            onChange={(e) => setAuto(e.target.checked)}
            data-testid="logs-auto"
          />
          <span>{t("logsAuto")}</span>
        </label>
        <button onClick={() => void copy()} disabled={lines.length === 0} data-testid="logs-copy">
          {t("logsCopy")}
        </button>
        <button onClick={() => void save()} data-testid="logs-save">
          {t("logsSave")}
        </button>
      </div>
      <pre className="log-box" ref={box} tabIndex={0} data-testid="logs-box">
        {lines.length === 0 ? (
          <span className="muted">{t("logsEmpty")}</span>
        ) : (
          lines.map((l) => (
            <span key={l.seq} data-level={l.level}>
              {l.text}
              {"\n"}
            </span>
          ))
        )}
      </pre>
      <p className="muted small">{t("logsSaveHelp")}</p>
    </Dialog>
  );
}
