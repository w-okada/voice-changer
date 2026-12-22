import { memo, useRef, useState } from "react";
import { inspectPth, KNOWN_EMBEDDERS, KNOWN_VOCODERS, pthProblem, type PthInfo } from "../api/pth";
import type { Model } from "../api/types";
import { Dialog } from "../components/Dialog";
import { Badges, Portrait } from "../components/Portrait";
import { actions, useStore, useT } from "../store";
import { SamplesCard } from "./SamplesCard";
import type { UploadProgress } from "../store";

const PER_PAGE = 6;

/** モデルのスロット一覧 (6 個ずつ)。タイルを押すと選択。 */
export function ModelsCard() {
  const t = useT();
  const models = useStore((s) => s.models);
  const selected = useStore((s) => s.settings?.model_id ?? null);
  const [page, setPage] = useState(0);
  const [dialog, setDialog] = useState<"upload" | "edit" | "samples" | null>(null);
  const pages = Math.max(1, Math.ceil(models.length / PER_PAGE));
  const current = Math.min(page, pages - 1);
  const shown = models.slice(current * PER_PAGE, current * PER_PAGE + PER_PAGE);
  return (
    <section className="card">
      <div className="row between">
        <h2>{t("voiceModels")}</h2>
        <div className="row">
          <button onClick={() => setDialog("upload")} data-testid="open-upload">
            {t("uploadModel")}
          </button>
          <button onClick={() => setDialog("samples")} data-testid="open-samples">
            {t("getSamples")}
          </button>
          <button onClick={() => setDialog("edit")} data-testid="open-edit" disabled={models.length === 0}>
            {t("editModels")}
          </button>
        </div>
      </div>
      {models.length === 0 ? (
        <p className="muted">{t("noModels")}</p>
      ) : (
        <div className="slots">
          {shown.map((m) => (
            <button
              key={m.id}
              className="slot"
              data-active={m.id === selected}
              aria-pressed={m.id === selected}
              data-testid={`slot-${m.id}`}
              onClick={() => void actions.select(m.id)}
            >
              <Portrait model={m} />
              <span className="slot-name">{m.name}</span>
              <Badges model={m} />
            </button>
          ))}
        </div>
      )}
      {pages > 1 ? (
        <div className="row" style={{ justifyContent: "center" }}>
          <button disabled={current === 0} onClick={() => setPage(current - 1)}>
            {t("previous")}
          </button>
          <span className="muted">{t("pageOf", { page: current + 1, pages })}</span>
          <button disabled={current >= pages - 1} onClick={() => setPage(current + 1)}>
            {t("next")}
          </button>
        </div>
      ) : null}
      {dialog === "upload" ? <UploadDialog onClose={() => setDialog(null)} /> : null}
      {dialog === "samples" ? (
        <Dialog title={t("sampleTitle")} onClose={() => setDialog(null)} wide>
          <SamplesCard />
        </Dialog>
      ) : null}
      {dialog === "edit" ? <EditDialog onClose={() => setDialog(null)} /> : null}
    </section>
  );
}

function FileField(props: {
  label: string;
  accept: string;
  testId?: string;
  onFile: (file: File | null) => void;
}) {
  return (
    <label className="field">
      <span>{props.label}</span>
      <input
        type="file"
        accept={props.accept}
        data-testid={props.testId}
        onChange={(e) => props.onFile(e.target.files?.[0] ?? null)}
      />
    </label>
  );
}

/**
 * プロパティの変更: 特徴抽出モデル (HuBERT) とボコーダの種類。選ぶとすぐ `onEmbedder` / `onVocoder` に渡す。
 * `written` はファイルに書かれていた値 (null: 記載なし。項目自体が undefined なら行を出さない)。
 */
function PropertiesDialog(props: {
  embedder: string;
  vocoder: string;
  written?: { embedder?: string | null; vocoder?: string | null };
  onEmbedder: (name: string) => void;
  onVocoder: (name: string) => void;
  onClose: () => void;
}) {
  const t = useT();
  const w = props.written;
  // 一覧に無い値 (古いモデルの "unknown" など) も、いまの値として出せるようにする
  const list = (known: string[], value: string) => (known.includes(value) ? known : [...known, value]);
  return (
    <Dialog title={t("pthChangeTitle")} onClose={props.onClose}>
      <label className="field">
        <span>{t("pthEmbedderLabel")}</span>
        <select
          value={props.embedder}
          onChange={(e) => props.onEmbedder(e.target.value)}
          data-testid="props-embedder"
        >
          {list(KNOWN_EMBEDDERS, props.embedder).map((name) => (
            <option key={name} value={name}>
              {name}
            </option>
          ))}
        </select>
        {w && w.embedder !== undefined ? (
          <span className="muted small">{t("pthFromFile", { value: w.embedder ?? t("pthNotWritten") })}</span>
        ) : null}
      </label>
      <label className="field">
        <span>{t("pthVocoderLabel")}</span>
        <select
          value={props.vocoder}
          onChange={(e) => props.onVocoder(e.target.value)}
          data-testid="props-vocoder"
        >
          {list(KNOWN_VOCODERS, props.vocoder).map((name) => (
            <option key={name} value={name}>
              {name}
            </option>
          ))}
        </select>
        {w && w.vocoder !== undefined ? (
          <span className="muted small">{t("pthFromFile", { value: w.vocoder ?? t("pthNotWritten") })}</span>
        ) : null}
      </label>
      <p className="muted small caution">{t("pthChangeNote")}</p>
    </Dialog>
  );
}

function UploadDialog(props: { onClose: () => void }) {
  const t = useT();
  const limit = useStore((s) => s.info?.max_upload_bytes ?? 0);
  const [file, setFile] = useState<File | null>(null);
  const [index, setIndex] = useState<File | null>(null);
  const [icon, setIcon] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [sending, setSending] = useState(false);
  const [progress, setProgress] = useState<UploadProgress | null>(null);
  const abort = useRef<AbortController | null>(null);
  // 選んだファイルの種類 (ブラウザの中で読む。"unreadable": 読めなかった)。登録できるかの最終的な検査はサーバが行う
  const [detected, setDetected] = useState<PthInfo | "unreadable" | null>(null);
  const picked = useRef<File | null>(null);
  // 利用者が変えた特徴抽出モデルの種類 (null: ファイルの記載に従う)。ファイルを選び直すと戻る
  const [embedder, setEmbedder] = useState<string | null>(null);
  // 利用者が選んだボコーダ (null: ファイルのまま)。ボコーダは重みで決まるので、合わない種類はサーバが断る
  const [vocoder, setVocoder] = useState<string | null>(null);
  const [changing, setChanging] = useState(false);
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
  const info = detected && detected !== "unreadable" ? detected : null;
  // ファイルの記載 (無ければ ContentVec) と、実際に使う種類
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
  const what = progress
    ? t(
        ({ model: "uploadWhatModel", index: "uploadWhatIndex", icon: "uploadWhatIcon" } as const)[
          progress.what
        ],
      )
    : "";
  const mb = (n: number) => (n / 1048576).toFixed(1);
  return (
    <Dialog
      title={t("uploadTitle")}
      onClose={() => {
        // プロパティの変更を開いている間の Esc は、そちらだけを閉じる
        if (!changing) props.onClose();
      }}
    >
      <FileField
        label={`${t("modelFile")} — ${t("uploadLimit", { mb: Math.round(limit / 1048576) })}`}
        accept=".pth"
        testId="upload-pth"
        onFile={pick}
      />
      {detected ? (
        <div className="stack tight" data-testid="upload-detected">
          <div className="row between">
            <span>{t("pthProperties")}</span>
            <button onClick={() => setChanging(true)} disabled={sending} data-testid="upload-change">
              {t("pthChange")}
            </button>
          </div>
          {info ? (
            <div className="row" style={{ flexWrap: "wrap" }}>
              <span className="pill">RVC {info.version ?? "?"}</span>
              {info.sampleRate ? <span className="pill">{info.sampleRate / 1000}k</span> : null}
              <span className="pill">{info.hasF0 ? t("f0") : t("noF0")}</span>
              <span className="pill">{vocoder ?? info.vocoder ?? "HiFi-GAN"}</span>
              <span className="pill" data-testid="upload-embedder">
                {effective}
              </span>
              {info.nSpeakers !== null && info.nSpeakers > 1 ? (
                <span className="pill">
                  {t("speakerId")} {info.nSpeakers}
                </span>
              ) : null}
            </div>
          ) : (
            <>
              <p className="muted small">{t("pthUnreadable")}</p>
              {embedder ? (
                <div className="row">
                  <span className="pill" data-testid="upload-embedder">
                    {embedder}
                  </span>
                </div>
              ) : null}
            </>
          )}
          {problem ? (
            <div className="notice error small" role="alert" data-testid="upload-problem">
              {t("pthUnsupported", { reason: problem })}
            </div>
          ) : (
            <>
              {(info || embedder) && effective !== "contentvec" ? (
                <p className="muted small">{t("pthEmbedder", { name: effective })}</p>
              ) : null}
            </>
          )}
        </div>
      ) : null}
      {changing ? (
        <PropertiesDialog
          embedder={effective}
          vocoder={vocoder ?? info?.vocoder ?? "HiFi-GAN"}
          written={{ embedder: written, vocoder: info ? info.vocoder : undefined }}
          onEmbedder={(name) => setEmbedder(name === written ? null : name)}
          onVocoder={(name) => setVocoder(name === (info?.vocoder ?? "HiFi-GAN") ? null : name)}
          onClose={() => setChanging(false)}
        />
      ) : null}
      <label className="field">
        <span>{t("displayName")}</span>
        <input type="text" value={name} onChange={(e) => setName(e.target.value)} data-testid="upload-name" />
      </label>
      <FileField label={t("indexFile")} accept=".index" testId="upload-index" onFile={setIndex} />
      <FileField
        label={t("iconFile")}
        accept="image/png,image/jpeg,image/webp"
        testId="upload-icon"
        onFile={setIcon}
      />
      {sending ? (
        <div className="stack tight" data-testid="upload-progress">
          {/* 全体 (モデル + index + アイコン) のバイト数に対する、実際に送った量 */}
          <progress max={progress?.total ?? 1} value={progress?.sent ?? 0} />
          <span className="muted small" data-testid="upload-progress-text">
            {!progress
              ? t("uploading")
              : progress.processing
                ? t("uploadProcessing", { what })
                : t("uploadSending", {
                    what,
                    sent: mb(progress.sent),
                    total: mb(progress.total),
                    percent: Math.floor((progress.sent / Math.max(1, progress.total)) * 100),
                  })}
          </span>
        </div>
      ) : null}
      <div className="row" style={{ justifyContent: "flex-end" }}>
        {sending ? (
          <button onClick={() => abort.current?.abort()} data-testid="upload-cancel">
            {t("uploadCancel")}
          </button>
        ) : (
          <button onClick={props.onClose}>{t("cancel")}</button>
        )}
        <button
          className="primary"
          disabled={!file || sending || problem !== null}
          onClick={() => void submit()}
          data-testid="upload-submit"
        >
          {sending ? t("uploading") : t("upload")}
        </button>
      </div>
    </Dialog>
  );
}

/** ドラッグ中のモデル (行の間で共有する。React の状態にすると、動かすたびに全行を描き直すことになる)。 */
let dragging: string | null = null;

/**
 * ドラッグ中、ポインタがダイアログの上下の端に近い間は、中身を送り続ける (行が 100 個以上あっても端から端へ運べるように)。
 * dragover は間隔がまばらなので、位置だけ覚えて、送るのは描画のたびに行う。戻り値を呼ぶと止まる。
 */
function startAutoScroll(body: Element): () => void {
  let y: number | null = null;
  let frame = 0;
  const onOver = (e: globalThis.DragEvent) => {
    y = e.clientY;
  };
  const tick = () => {
    if (y !== null) {
      const r = body.getBoundingClientRect();
      const edge = 80;
      // 端に近いほど速く (1 回に最大 28 px ≒ 毎秒 1700 px)
      if (y < r.top + edge) body.scrollTop -= Math.ceil(Math.min(edge, r.top + edge - y) * 0.35);
      else if (y > r.bottom - edge) body.scrollTop += Math.ceil(Math.min(edge, y - (r.bottom - edge)) * 0.35);
    }
    frame = requestAnimationFrame(tick);
  };
  document.addEventListener("dragover", onOver);
  frame = requestAnimationFrame(tick);
  return () => {
    document.removeEventListener("dragover", onOver);
    cancelAnimationFrame(frame);
  };
}
let stopAutoScroll: (() => void) | null = null;

/** 並べ替えのボタンを押したあと、動いた行が見える位置に来るようにする。 */
function moveBy(id: string, where: "top" | "up" | "down" | "bottom") {
  void actions.moveModelBy(id, where);
  requestAnimationFrame(() =>
    document.querySelector(`[data-model-row="${id}"]`)?.scrollIntoView({ block: "nearest" }),
  );
}

/** 1 行。並べ替えで全行を描き直さないよう memo にしてある (props は、動いた行と端の行でしか変わらない)。 */
const EditRow = memo(function EditRow(props: {
  model: Model;
  selected: boolean;
  first: boolean;
  last: boolean;
}) {
  const t = useT();
  const m = props.model;
  const [name, setName] = useState(m.name);
  const [description, setDescription] = useState(m.description);
  const icon = useRef<HTMLInputElement>(null);
  const index = useRef<HTMLInputElement>(null);
  const changed = name !== m.name || description !== m.description;
  const row = useRef<HTMLDivElement>(null);
  const [changing, setChanging] = useState(false);
  return (
    <div
      className="edit-row"
      ref={row}
      data-testid={`edit-${m.id}`}
      data-model-row={m.id}
      onDragOver={(e) => {
        if (dragging === null) return;
        e.preventDefault();
        // 上半分に入れば「この行の前」、下半分なら「この行の後ろ」
        const r = e.currentTarget.getBoundingClientRect();
        e.currentTarget.dataset.drop = e.clientY < r.top + r.height / 2 ? "before" : "after";
      }}
      onDragLeave={(e) => delete e.currentTarget.dataset.drop}
      onDrop={(e) => {
        e.preventDefault();
        const where = e.currentTarget.dataset.drop;
        delete e.currentTarget.dataset.drop;
        const id = dragging;
        dragging = null;
        if (id === null || id === m.id) return;
        const next = e.currentTarget.nextElementSibling as HTMLElement | null;
        const after = next?.dataset.modelRow ?? null;
        // 「後ろ」= 次の行の前 (次の行が、動かしている行そのものなら、もう 1 つ先)
        const skip =
          after === id ? ((next?.nextElementSibling as HTMLElement | null)?.dataset.modelRow ?? null) : after;
        void actions.moveModel(id, where === "before" ? m.id : skip);
      }}
    >
      <div className="reorder" data-testid={`reorder-${m.id}`}>
        <span
          className="drag-handle"
          draggable
          role="img"
          aria-label={t("dragHandle")}
          title={t("dragHandle")}
          data-testid={`drag-${m.id}`}
          onDragStart={(e) => {
            dragging = m.id;
            const body = row.current?.closest(".dialog-body");
            stopAutoScroll?.();
            stopAutoScroll = body ? startAutoScroll(body) : null;
            e.dataTransfer.effectAllowed = "move";
            e.dataTransfer.setData("text/plain", m.id);
            if (row.current) e.dataTransfer.setDragImage(row.current, 24, 24);
            // 見た目の変更は、ドラッグが始まってから (dragstart の中で祖先の見た目を変えると、Chromium はドラッグを取り消すことがある)
            setTimeout(() => row.current?.setAttribute("data-dragging", "true"), 0);
          }}
          onDragEnd={() => {
            dragging = null;
            stopAutoScroll?.();
            stopAutoScroll = null;
            row.current?.removeAttribute("data-dragging");
          }}
        >
          ⠿
        </span>
        <button disabled={props.first} onClick={() => moveBy(m.id, "top")} data-testid={`top-${m.id}`}>
          {t("moveTop")}
        </button>
        <button disabled={props.first} onClick={() => moveBy(m.id, "up")} data-testid={`up-${m.id}`}>
          {t("moveUp")}
        </button>
        <button disabled={props.last} onClick={() => moveBy(m.id, "down")} data-testid={`down-${m.id}`}>
          {t("moveDown")}
        </button>
        <button disabled={props.last} onClick={() => moveBy(m.id, "bottom")} data-testid={`bottom-${m.id}`}>
          {t("moveBottom")}
        </button>
      </div>
      <div className="stack tight">
        <Portrait model={m} square />
        <button onClick={() => icon.current?.click()}>{t("changeIcon")}</button>
        {m.has_icon ? (
          <button onClick={() => void actions.setIcon(m.id, null)}>{t("removeIcon")}</button>
        ) : null}
        <input
          ref={icon}
          type="file"
          accept="image/png,image/jpeg,image/webp"
          hidden
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) void actions.setIcon(m.id, f);
            e.target.value = "";
          }}
        />
      </div>
      <div className="stack tight">
        <div className="row" style={{ flexWrap: "wrap" }} data-testid={`props-${m.id}`}>
          <Badges model={m} />
          {/* プロパティ (特徴抽出モデルとボコーダ) も同じ並びに出し、ここから変えられるようにする */}
          <span className="pill">{m.embedder ?? "contentvec"}</span>
          <span className="pill">{m.vocoder ?? "HiFi-GAN"}</span>
          <button onClick={() => setChanging(true)} data-testid={`props-change-${m.id}`}>
            {t("pthChange")}
          </button>
          {props.selected ? <span className="pill">{t("selected")}</span> : null}
        </div>
        <label className="field">
          <span>{t("displayName")}</span>
          <input type="text" value={name} onChange={(e) => setName(e.target.value)} />
        </label>
        <label className="field">
          <span>{t("description")}</span>
          <textarea value={description} onChange={(e) => setDescription(e.target.value)} />
        </label>
        {m.terms_url ? (
          <p className="muted small">
            {m.credit ? `${t("sampleCredit", { credit: m.credit })} · ` : ""}
            <a href={m.terms_url} target="_blank" rel="noopener noreferrer">
              {t("sampleTerms")}
            </a>
          </p>
        ) : null}
        <p className="muted small">
          {m.has_index
            ? `${t("index")}: ${t("indexInfo", { vectors: m.index_vectors, mb: (m.index_bytes / 1048576).toFixed(1) })}`
            : t("indexMissing")}
        </p>
        {changing ? (
          <PropertiesDialog
            embedder={m.embedder ?? "contentvec"}
            vocoder={m.vocoder ?? "HiFi-GAN"}
            onEmbedder={(name) => void actions.editModel(m.id, { embedder: name })}
            onVocoder={(name) => void actions.editModel(m.id, { vocoder: name })}
            onClose={() => setChanging(false)}
          />
        ) : null}
        <div className="row">
          <button disabled={!changed} onClick={() => void actions.editModel(m.id, { name, description })}>
            {t("save")}
          </button>
          <button onClick={() => index.current?.click()}>
            {m.has_index ? t("replaceIndex") : t("addIndex")}
          </button>
          {m.has_index ? (
            <button onClick={() => void actions.setIndex(m.id, null)}>{t("removeIndex")}</button>
          ) : null}
          <button
            className="danger"
            onClick={() => {
              if (window.confirm(t("confirmDelete", { name: m.name }))) void actions.deleteModel(m.id);
            }}
          >
            {t("deleteModel")}
          </button>
        </div>
        <input
          ref={index}
          type="file"
          accept=".index"
          hidden
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) void actions.setIndex(m.id, f);
            e.target.value = "";
          }}
        />
      </div>
    </div>
  );
});

function EditDialog(props: { onClose: () => void }) {
  const t = useT();
  const models = useStore((s) => s.models);
  const selected = useStore((s) => s.settings?.model_id ?? null);
  return (
    <Dialog title={t("editTitle")} onClose={props.onClose} wide>
      {models.length > 1 ? <p className="muted small">{t("reorderHelp")}</p> : null}
      {models.map((m, i) => (
        <EditRow
          key={`${m.id}-${m.name}-${m.description}`}
          model={m}
          selected={m.id === selected}
          first={i === 0}
          last={i === models.length - 1}
        />
      ))}
    </Dialog>
  );
}
