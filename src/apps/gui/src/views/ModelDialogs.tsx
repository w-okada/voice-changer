import { useEffect, useRef, useState } from "react";
import { inspectPth, KNOWN_EMBEDDERS, KNOWN_VOCODERS, pthProblem, type PthInfo } from "../api/pth";
import type { Model } from "../api/types";
import { Dialog } from "../components/Dialog";
import { Notice, Select } from "../components/Field";
import { Icon, type IconName } from "../components/Icon";
import { Portrait, Traits } from "../components/Portrait";
import { actions, useStore, useT, type UploadProgress } from "../store";

const IMAGES = "image/png,image/jpeg,image/webp";
const mb = (n: number) => (n / 1048576).toFixed(1);

/** ファイルを選ぶ枠。標準の input を透明にして重ねてあるので、クリックのほか、ブラウザではファイルを落としても選べる。 */
function FilePick(props: {
  label: string;
  hint?: string;
  icon: IconName;
  accept: string;
  file: File | null;
  disabled?: boolean;
  testId: string;
  onFile: (file: File | null) => void;
}) {
  const { file } = props;
  return (
    <div className="pick" data-filled={file !== null || undefined}>
      <Icon name={file ? "check" : props.icon} size={22} />
      <span>
        <span className="break">{file?.name ?? props.label}</span>
        <span className="soft small">{file ? `${mb(file.size)} MB` : props.hint}</span>
      </span>
      <input
        type="file"
        aria-label={props.label}
        accept={props.accept}
        disabled={props.disabled}
        data-testid={props.testId}
        onChange={(e) => props.onFile(e.target.files?.[0] ?? null)}
      />
    </div>
  );
}

/** 特徴抽出モデル (HuBERT) とボコーダの種類。`written`: ファイルに書かれていた値 (null: 記載なし。undefined なら出さない)。 */
function Properties(props: {
  embedder: string;
  vocoder: string;
  written?: { embedder?: string | null; vocoder?: string | null };
  disabled?: boolean;
  onEmbedder: (name: string) => void;
  onVocoder: (name: string) => void;
}) {
  const t = useT();
  // 一覧に無い値 (古いモデルの "unknown" など) も、いまの値として出せるようにする
  const list = (known: string[], value: string) =>
    (known.includes(value) ? known : [...known, value]).map((name) => ({ value: name, label: name }));
  const note = (value: string | null | undefined) =>
    value === undefined ? null : t("pthFromFile", { value: value ?? t("pthNotWritten") });
  return (
    <>
      <div className="pair">
        <Select
          label={t("pthEmbedderLabel")}
          value={props.embedder}
          options={list(KNOWN_EMBEDDERS, props.embedder)}
          note={note(props.written?.embedder)}
          disabled={props.disabled}
          testId="props-embedder"
          onChange={props.onEmbedder}
        />
        <Select
          label={t("pthVocoderLabel")}
          value={props.vocoder}
          options={list(KNOWN_VOCODERS, props.vocoder)}
          note={note(props.written?.vocoder)}
          disabled={props.disabled}
          testId="props-vocoder"
          onChange={props.onVocoder}
        />
      </div>
      <p className="soft small">{t("pthChangeNote")}</p>
    </>
  );
}

const WHAT = { model: "uploadWhatModel", index: "uploadWhatIndex", icon: "uploadWhatIcon" } as const;

function Sending(props: { progress: UploadProgress | null }) {
  const t = useT();
  const p = props.progress;
  const what = p ? t(WHAT[p.what]) : "";
  return (
    <div className="stack tight" data-testid="upload-progress">
      <progress max={p?.total ?? 1} value={p?.sent ?? 0} />
      <span className="soft small num" data-testid="upload-progress-text">
        {!p
          ? t("uploading")
          : p.processing
            ? t("uploadProcessing", { what })
            : t("uploadSending", {
                what,
                sent: mb(p.sent),
                total: mb(p.total),
                percent: Math.floor((p.sent / Math.max(1, p.total)) * 100),
              })}
      </span>
    </div>
  );
}

export function UploadDialog(props: { onClose: () => void }) {
  const t = useT();
  const limit = useStore((s) => s.info?.max_upload_bytes ?? 0);
  const [file, setFile] = useState<File | null>(null);
  const [index, setIndex] = useState<File | null>(null);
  const [icon, setIcon] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [sending, setSending] = useState(false);
  const [progress, setProgress] = useState<UploadProgress | null>(null);
  const abort = useRef<AbortController | null>(null);
  // 選んだファイルの種類 (ブラウザの中で読む)。登録できるかの最終的な検査はサーバが行う
  const [detected, setDetected] = useState<PthInfo | "unreadable" | null>(null);
  const picked = useRef<File | null>(null);
  // 利用者が変えた種類 (null: ファイルの記載に従う)。ファイルを選び直すと戻る
  const [embedder, setEmbedder] = useState<string | null>(null);
  const [vocoder, setVocoder] = useState<string | null>(null);

  const pick = (f: File | null) => {
    setFile(f);
    setDetected(null);
    setEmbedder(null);
    setVocoder(null);
    picked.current = f;
    if (!f) return;
    if (!name) setName(f.name.replace(/\.pth$/i, ""));
    void inspectPth(f).then((info) => {
      // 読んでいる間に別のファイルが選ばれていたら捨てる
      if (picked.current === f) setDetected(info ?? "unreadable");
    });
  };
  const info = detected === "unreadable" ? null : detected;
  const written = info?.embedder ?? null;
  const effective = embedder ?? written ?? "contentvec";
  const problem = info ? pthProblem({ ...info, embedder: effective }) : null;
  const submit = async () => {
    if (!file) return;
    setSending(true);
    setProgress(null);
    abort.current = new AbortController();
    const model = await actions.upload(
      file,
      name.trim() || file.name.replace(/\.pth$/i, ""),
      index,
      icon,
      setProgress,
      abort.current.signal,
      embedder,
      vocoder,
    );
    setSending(false);
    setProgress(null);
    if (model) props.onClose();
  };
  return (
    <Dialog
      title={t("uploadTitle")}
      onClose={props.onClose}
      footer={
        <>
          {sending ? (
            <button className="push" onClick={() => abort.current?.abort()} data-testid="upload-cancel">
              {t("uploadCancel")}
            </button>
          ) : (
            <button className="push" onClick={props.onClose}>
              {t("cancel")}
            </button>
          )}
          <button
            className="primary"
            disabled={!file || sending || problem !== null}
            onClick={() => void submit()}
            data-testid="upload-submit"
          >
            {t(sending ? "uploading" : "upload")}
          </button>
        </>
      }
    >
      <FilePick
        label={t("modelFile")}
        hint={t("uploadLimit", { mb: Math.round(limit / 1048576) })}
        icon="file"
        accept=".pth"
        file={file}
        disabled={sending}
        testId="upload-pth"
        onFile={pick}
      />
      {detected ? (
        <div className="stack tight" data-testid="upload-detected">
          {info ? (
            <span className="traits">
              <span>RVC {info.version ?? "?"}</span>
              {info.sampleRate ? <span>{info.sampleRate / 1000}k</span> : null}
              <span>{t(info.hasF0 ? "f0" : "noF0")}</span>
              {info.nSpeakers !== null && info.nSpeakers > 1 ? (
                <span>
                  {t("speakerId")} {info.nSpeakers}
                </span>
              ) : null}
              <span>{vocoder ?? info.vocoder ?? "HiFi-GAN"}</span>
              <span data-testid="upload-embedder">{effective}</span>
            </span>
          ) : (
            <p className="soft small">{t("pthUnreadable")}</p>
          )}
          {problem ? (
            <Notice tone="bad" testId="upload-problem">
              {t("pthUnsupported", { reason: problem })}
            </Notice>
          ) : effective !== "contentvec" ? (
            <p className="soft small">{t("pthEmbedder", { name: effective })}</p>
          ) : null}
          <details className="fold">
            <summary data-testid="upload-change">{t("pthChangeTitle")}</summary>
            <Properties
              embedder={effective}
              vocoder={vocoder ?? info?.vocoder ?? "HiFi-GAN"}
              written={{ embedder: written, vocoder: info ? info.vocoder : undefined }}
              disabled={sending}
              onEmbedder={(v) => setEmbedder(v === written ? null : v)}
              onVocoder={(v) => setVocoder(v === (info?.vocoder ?? "HiFi-GAN") ? null : v)}
            />
          </details>
        </div>
      ) : null}
      <label className="field">
        <span className="label">{t("displayName")}</span>
        <input type="text" value={name} onChange={(e) => setName(e.target.value)} data-testid="upload-name" />
      </label>
      <div className="pair">
        <FilePick
          label={t("indexFile")}
          icon="file"
          accept=".index"
          file={index}
          disabled={sending}
          testId="upload-index"
          onFile={setIndex}
        />
        <FilePick
          label={t("iconFile")}
          icon="image"
          accept={IMAGES}
          file={icon}
          disabled={sending}
          testId="upload-icon"
          onFile={setIcon}
        />
      </div>
      {sending ? <Sending progress={progress} /> : null}
    </Dialog>
  );
}

/** ボタンの見た目のファイル選択。 */
function FileButton(props: { accept: string; label: string; testId?: string; onFile: (file: File) => void }) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <>
      <button onClick={() => input.current?.click()} data-testid={props.testId}>
        {props.label}
      </button>
      <input
        ref={input}
        type="file"
        accept={props.accept}
        hidden
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) props.onFile(f);
          e.target.value = "";
        }}
      />
    </>
  );
}

/** 並べ替えのボタン (一覧のドラッグと同じことを、押すだけでできる)。 */
function Order(props: { id: string }) {
  const t = useT();
  const at = useStore((s) => s.models.findIndex((m) => m.id === props.id));
  const last = useStore((s) => s.models.length - 1);
  if (last < 1) return null;
  const moves = [
    ["top", "moveTop", at === 0],
    ["up", "moveUp", at === 0],
    ["down", "moveDown", at === last],
    ["bottom", "moveBottom", at === last],
  ] as const;
  return (
    <div className="stack tight">
      <div className="row" data-testid={`reorder-${props.id}`}>
        {moves.map(([where, label, disabled]) => (
          <button
            key={where}
            disabled={disabled}
            data-testid={`${where}-${props.id}`}
            onClick={() => void actions.moveModelBy(props.id, where)}
          >
            {t(label)}
          </button>
        ))}
        <span className="soft num push">
          {at + 1} / {last + 1}
        </span>
      </div>
      <span className="soft small">{t("reorderHelp")}</span>
    </div>
  );
}

function Editor(props: { model: Model; onClose: () => void }) {
  const t = useT();
  const m = props.model;
  // null: 変えていない (サーバの値を出す)
  const [name, setName] = useState<string | null>(null);
  const [description, setDescription] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);
  const draft = { name: name ?? m.name, description: description ?? m.description };
  const changed = draft.name !== m.name || draft.description !== m.description;
  const save = async () => {
    if (await actions.editModel(m.id, draft)) props.onClose();
  };
  return (
    <Dialog
      title={t("editTitle")}
      size="l"
      onClose={props.onClose}
      footer={
        deleting ? (
          <>
            <span className="bad break" role="alert">
              {t("confirmDelete", { name: m.name })}
            </span>
            <button className="push" onClick={() => setDeleting(false)}>
              {t("cancel")}
            </button>
            <button
              className="danger"
              data-testid="delete-confirm"
              onClick={() => void actions.deleteModel(m.id)}
            >
              {t("deleteModel")}
            </button>
          </>
        ) : (
          <>
            <button className="ghost bad" data-testid="delete" onClick={() => setDeleting(true)}>
              {t("deleteModel")}
            </button>
            <button
              className="primary push"
              disabled={!changed}
              data-testid="save"
              onClick={() => void save()}
            >
              {t("save")}
            </button>
          </>
        )
      }
    >
      <div className="editor">
        <div className="stack tight">
          <Portrait model={m} />
          <FileButton label={t("changeIcon")} accept={IMAGES} onFile={(f) => void actions.setIcon(m.id, f)} />
          {m.has_icon ? (
            <button className="ghost" onClick={() => void actions.setIcon(m.id, null)}>
              {t("removeIcon")}
            </button>
          ) : null}
        </div>
        <div className="stack">
          <label className="field">
            <span className="label">{t("displayName")}</span>
            <input
              type="text"
              value={draft.name}
              data-testid="edit-name"
              onChange={(e) => setName(e.target.value)}
            />
          </label>
          <label className="field">
            <span className="label">{t("description")}</span>
            <textarea
              value={draft.description}
              rows={3}
              data-testid="edit-description"
              onChange={(e) => setDescription(e.target.value)}
            />
          </label>
          {m.terms_url ? (
            <p className="soft small">
              {m.credit ? `${t("sampleCredit", { credit: m.credit })} ` : ""}
              <a href={m.terms_url} target="_blank" rel="noopener noreferrer">
                {t("sampleTerms")}
              </a>
            </p>
          ) : null}
        </div>
      </div>
      <section className="stack">
        <div className="row">
          <h3>{t("pthProperties")}</h3>
          <Traits model={m} />
        </div>
        <Properties
          embedder={m.embedder ?? "contentvec"}
          vocoder={m.vocoder ?? "HiFi-GAN"}
          onEmbedder={(v) => void actions.editModel(m.id, { embedder: v })}
          onVocoder={(v) => void actions.editModel(m.id, { vocoder: v })}
        />
      </section>
      <section className="stack">
        <div className="row">
          <h3>{t("index")}</h3>
          <span className="soft small">
            {m.has_index
              ? t("indexInfo", { vectors: m.index_vectors, mb: mb(m.index_bytes) })
              : t("indexMissing")}
          </span>
          <span className="row push">
            <FileButton
              label={t(m.has_index ? "replaceIndex" : "addIndex")}
              accept=".index"
              onFile={(f) => void actions.setIndex(m.id, f)}
            />
            {m.has_index ? (
              <button onClick={() => void actions.setIndex(m.id, null)}>{t("removeIndex")}</button>
            ) : null}
          </span>
        </div>
      </section>
      <Order id={m.id} />
    </Dialog>
  );
}

/** モデル 1 つの編集。そのモデルが (この画面や、ほかのクライアントで) 削除されたら閉じる。 */
export function EditDialog(props: { id: string; onClose: () => void }) {
  const model = useStore((s) => s.models.find((m) => m.id === props.id));
  const { onClose } = props;
  const gone = !model;
  useEffect(() => {
    if (gone) onClose();
  }, [gone, onClose]);
  return model ? <Editor model={model} onClose={onClose} /> : null;
}
