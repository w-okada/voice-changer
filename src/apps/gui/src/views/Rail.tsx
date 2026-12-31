import { useEffect, useRef, useState, type RefObject } from "react";
import type { Sheet } from "../App";
import { Icon, Bars } from "../components/Icon";
import { Portrait, Traits } from "../components/Portrait";
import { languages, type Lang } from "../i18n";
import { links } from "../links";
import { actions, setLang, setTheme, useStore, useT } from "../store";

/**
 * つまみのドラッグで並べ替える (マウスでも指でも)。HTML5 のドラッグ & ドロップではなく、ポインタのイベントを使う: 前者は、
 * Windows のデスクトップ版では、Tauri の dragDropEnabled (既定で有効) を切らないと動かない。
 * `before`: 離したときに、どのモデルの前に入るか (null: 末尾)。
 */
function useReorder(list: RefObject<HTMLElement | null>) {
  const [drag, setDrag] = useState<{ id: string; before: string | null } | null>(null);
  const y = useRef(0);
  const active = drag !== null;
  useEffect(() => {
    if (!active) return;
    // ポインタが一覧の上下の端に近い間は、中身を送り続ける
    const id = setInterval(() => {
      const box = list.current!.getBoundingClientRect();
      const over = Math.min(0, y.current - box.top - 40) + Math.max(0, y.current - box.bottom + 40);
      list.current!.scrollTop += over * 0.3;
    }, 16);
    return () => clearInterval(id);
  }, [active, list]);
  const grip = (id: string) => ({
    onPointerDown: (e: React.PointerEvent) => {
      e.preventDefault();
      e.currentTarget.setPointerCapture(e.pointerId);
      y.current = e.clientY;
      setDrag({ id, before: id });
    },
    onPointerMove: (e: React.PointerEvent) => {
      if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
      y.current = e.clientY;
      const rows = [...list.current!.querySelectorAll<HTMLElement>("[data-model]")];
      const below = rows.find((r) => {
        const { top, height } = r.getBoundingClientRect();
        return e.clientY < top + height / 2;
      });
      setDrag({ id, before: below?.dataset.model ?? null });
    },
    onPointerUp: () => {
      if (drag) void actions.moveModel(drag.id, drag.before);
      setDrag(null);
    },
    onPointerCancel: () => setDrag(null),
  });
  return { drag, grip };
}

function Voices(props: { open: (sheet: Sheet) => void }) {
  const t = useT();
  const models = useStore((s) => s.models);
  const selected = useStore((s) => s.settings?.model_id ?? null);
  const list = useRef<HTMLUListElement>(null);
  const { drag, grip } = useReorder(list);
  // 選択中のモデル (起動時に復元したものも) が見える位置に来るようにする
  useEffect(() => {
    list.current?.querySelector('[aria-pressed="true"]')?.scrollIntoView({ block: "nearest" });
  }, [selected]);
  return (
    <ul className="voices" ref={list} data-dragging={drag !== null || undefined}>
      {models.map((m) => (
        <li
          key={m.id}
          data-model={m.id}
          data-drop={drag?.before === m.id && drag.id !== m.id ? "before" : undefined}
          data-moving={drag?.id === m.id || undefined}
        >
          <button
            className="voice"
            aria-pressed={m.id === selected}
            data-testid={`slot-${m.id}`}
            title={m.name}
            onClick={() => void actions.select(m.id)}
          >
            <Portrait model={m} />
            <span className="voice-name" dir="auto">
              {m.name}
            </span>
            <Traits model={m} />
          </button>
          {models.length > 1 ? (
            <span className="grip" title={t("dragHandle")} data-testid={`drag-${m.id}`} {...grip(m.id)}>
              <Icon name="grip" size={16} />
            </span>
          ) : null}
          <button
            className="ghost edit"
            aria-label={`${t("editTitle")}: ${m.name}`}
            title={t("editTitle")}
            data-testid={`edit-${m.id}`}
            onClick={() => props.open({ kind: "edit", id: m.id })}
          >
            <Icon name="more" />
          </button>
        </li>
      ))}
      {drag && drag.before === null ? <li className="drop-end" /> : null}
    </ul>
  );
}

/** 左の列: モデルの一覧と、アプリ自体の設定 (詳細メニュー、テーマ、言語)。 */
export function Rail(props: { open: (sheet: Sheet) => void }) {
  const t = useT();
  const connected = useStore((s) => s.connected);
  const known = useStore((s) => s.info !== null);
  const version = useStore((s) => s.info?.version) ?? __APP_VERSION__;
  const lang = useStore((s) => s.lang);
  const theme = useStore((s) => s.theme);
  const link = t(connected ? "connected" : known ? "disconnected" : "connecting");
  return (
    <aside className="rail">
      <header className="brand" title={t("appName")}>
        <Bars />
        <strong>VCClient</strong>
        <span className="soft small num" data-testid="version">
          {version}
        </span>
        <span className="lamp push" data-on={connected} title={link}>
          <span className="sr" data-testid="connection">
            {link}
          </span>
        </span>
      </header>
      <h2 className="soft">{t("voiceModels")}</h2>
      <Voices open={props.open} />
      <div className="add">
        <button data-testid="open-upload" disabled={!known} onClick={() => props.open({ kind: "upload" })}>
          <Icon name="upload" />
          {t("uploadModel")}
        </button>
        <button data-testid="open-samples" disabled={!known} onClick={() => props.open({ kind: "samples" })}>
          <Icon name="download" />
          {t("getSamples")}
        </button>
      </div>
      <footer>
        <button
          className="ghost more"
          aria-label={t("moreOptions")}
          data-testid="open-more"
          disabled={!known}
          onClick={() => props.open({ kind: "more" })}
        >
          <Icon name="faders" />
          <span>{t("moreOptions")}</span>
        </button>
        <button
          className="ghost"
          data-testid="theme"
          aria-label={`${t("theme")}: ${t(theme === "dark" ? "themeDark" : "themeLight")}`}
          title={`${t("theme")}: ${t(theme === "dark" ? "themeDark" : "themeLight")}`}
          onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
        >
          <Icon name={theme === "dark" ? "moon" : "sun"} />
        </button>
        {links
          .filter((l) => l.url)
          .map((l) => (
            <a
              key={l.name}
              className="ghost"
              href={l.url}
              target="_blank"
              rel="noopener noreferrer"
              aria-label={l.label ? t(l.label) : l.name}
              title={t("linkNewTab", { name: l.name })}
            >
              <Icon name={l.label === "support" ? "cup" : "github"} />
            </a>
          ))}
        <select
          className="quiet"
          aria-label={t("language")}
          value={lang}
          data-testid="language"
          onChange={(e) => setLang(e.target.value as Lang)}
        >
          {languages.map((l) => (
            <option key={l.id} value={l.id}>
              {l.name}
            </option>
          ))}
        </select>
      </footer>
    </aside>
  );
}
