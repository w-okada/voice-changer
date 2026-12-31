import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import type { LogLevel, LogLine } from "../../api/types";
import { Select, Switch } from "../../components/Field";
import { client, toast, useT } from "../../store";

const LEVELS = [
  ["error", "levelError"],
  ["warn", "levelWarn"],
  ["info", "levelInfo"],
  ["debug", "levelDebug"],
] as const;
/** 画面に持つ行数の上限。 */
const MAX_LINES = 1000;

async function copyText(text: string) {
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
}

/** ログ: 直近の行 (レベルで絞る、自動で更新)、コピー、保存。本文は英語 (サーバが書いたまま)。 */
export function Logs() {
  const t = useT();
  const [level, setLevel] = useState<LogLevel>("info");
  const [auto, setAuto] = useState(true);
  const [lines, setLines] = useState<LogLine[]>([]);
  const [place, setPlace] = useState<string | null>(null);
  const last = useRef(0);
  const box = useRef<HTMLPreElement>(null);
  const follow = useRef(true);
  const load = useCallback(
    async (fresh: boolean) => {
      try {
        const r = await client.logs({ lines: 500, level, after: fresh ? 0 : last.current });
        last.current = r.last_seq;
        setPlace(r.dir === null ? "" : `${r.dir} (${r.file})`);
        // いちばん下を見ているときだけ、新しい行に合わせて下へ送る
        const el = box.current;
        follow.current = !el || el.scrollHeight - el.scrollTop - el.clientHeight < 24;
        setLines((old) => (fresh ? r.lines : [...old, ...r.lines]).slice(-MAX_LINES));
      } catch {
        // 切断中は、次の更新で取り直す
      }
    },
    [level],
  );
  useLayoutEffect(() => {
    if (follow.current) box.current?.scrollTo(0, box.current.scrollHeight);
  }, [lines]);
  useEffect(() => {
    void load(true);
  }, [load]);
  useEffect(() => {
    if (!auto) return;
    const id = setInterval(() => void load(false), 2000);
    return () => clearInterval(id);
  }, [auto, load]);
  const copy = async () => {
    await copyText(lines.map((l) => l.text).join("\n"));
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
    <>
      <dl className="facts">
        <dt>{t("logsDir")}</dt>
        <dd data-testid="logs-dir">{place === "" ? t("logsNoFile") : place}</dd>
      </dl>
      <div className="row logs-tools">
        <Select
          label={t("logsLevel")}
          value={level}
          options={LEVELS.map(([value, label]) => ({ value, label: t(label) }))}
          testId="logs-level"
          onChange={setLevel}
        />
        <Switch label={t("logsAuto")} checked={auto} testId="logs-auto" onChange={setAuto} />
        <button
          className="push"
          onClick={() => void copy()}
          disabled={lines.length === 0}
          data-testid="logs-copy"
        >
          {t("logsCopy")}
        </button>
        <button onClick={() => void save()} data-testid="logs-save">
          {t("logsSave")}
        </button>
      </div>
      <pre className="log" dir="ltr" ref={box} tabIndex={0} data-testid="logs-box">
        {lines.length === 0
          ? t("logsEmpty")
          : lines.map((l) => (
              <span key={l.seq} data-level={l.level}>
                {l.text}
                {"\n"}
              </span>
            ))}
      </pre>
      <p className="soft small">{t("logsSaveHelp")}</p>
    </>
  );
}
