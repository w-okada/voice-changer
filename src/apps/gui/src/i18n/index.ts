import { ar } from "./ar";
import { de } from "./de";
import { el } from "./el";
import { en, type Dict } from "./en";
import { es } from "./es";
import { fr } from "./fr";
import { it } from "./it";
import { ja } from "./ja";
import { ko } from "./ko";
import { la } from "./la";
import { ms } from "./ms";
import { ru } from "./ru";
import { tr } from "./tr";
import { zh } from "./zh";

// 言語の一覧 (コードと、その言語での自称)。
// どの辞書も en.ts と同じキー一式を持つ (型 `Dict` で、欠けと余りがコンパイル時に分かる)。
const dictionaries = { ar, de, el, en, es, fr, it, ja, ko, la, ms, ru, tr, zh } satisfies Record<
  string,
  Dict
>;
export type Lang = keyof typeof dictionaries;
export const languages: { id: Lang; name: string }[] = [
  { id: "ar", name: "العربية" },
  { id: "de", name: "Deutsch" },
  { id: "el", name: "Ελληνικά" },
  { id: "en", name: "English" },
  { id: "es", name: "Español" },
  { id: "fr", name: "Français" },
  { id: "it", name: "Italiano" },
  { id: "ja", name: "日本語" },
  { id: "ko", name: "한국어" },
  { id: "la", name: "Latina" },
  { id: "ms", name: "Bahasa Melayu" },
  { id: "ru", name: "Русский" },
  { id: "tr", name: "Türkçe" },
  { id: "zh", name: "中文" },
];

export function isLang(value: unknown): value is Lang {
  return typeof value === "string" && value in dictionaries;
}

/** 右から左へ書く言語か。 */
export function isRtl(lang: Lang): boolean {
  return lang === "ar";
}

/** 既定の言語: ブラウザ / OS の言語 (先頭の 2 文字) が一覧にあればそれ、無ければ en。選んだ言語は保存する (store.ts)。 */
export function defaultLang(): Lang {
  for (const tag of navigator.languages?.length ? navigator.languages : [navigator.language]) {
    const code = tag.toLowerCase().split("-")[0];
    if (isLang(code)) return code;
  }
  return "en";
}

export type Key = keyof Dict;

/** `{name}` の形の差し込みを置き換える。 */
export function translate(lang: Lang, key: Key, vars?: Record<string, string | number>): string {
  let text: string = dictionaries[lang][key];
  if (vars) for (const [k, v] of Object.entries(vars)) text = text.replaceAll(`{${k}}`, String(v));
  return text;
}
