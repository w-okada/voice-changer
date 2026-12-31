// モデルの色: アイコンから主な色を取り出して <html> の --h / --k に書く。画面全体の色がこれに合わせて変わる。
// 色の意味は 1 つだけ: 自分の声が、選択中のモデルの声に変わること。モデルが未選択、パススルー、切断中は無彩色 (--k = 0)。
import { useEffect, useState } from "react";
import type { Model } from "./api/types";
import { client } from "./store";

export interface VoiceColor {
  hue: number;
  /** 明るい色の上に濃い文字。false なら、濃い色の上に白い文字。 */
  bright: boolean;
}

/** ID から決まる固定の値 (アイコンの無いモデルの、色と声紋に使う)。 */
export function seedOf(id: string): number {
  let h = 2166136261;
  for (const c of id) h = Math.imul(h ^ c.codePointAt(0)!, 16777619);
  return (h ^ (h >>> 13)) >>> 0;
}
export const hueOf = (id: string) => seedOf(id) % 360;

/** 黄・緑・水色は、暗くすると濁って見えるので明るい色で使う。 */
const mustBeBright = (hue: number) => hue >= 48 && hue <= 232;

function oklch(r: number, g: number, b: number): [l: number, c: number, h: number] {
  const lin = (v: number) => (v <= 10 ? v / 3294.6 : ((v / 255 + 0.055) / 1.055) ** 2.4);
  const [x, y, z] = [lin(r), lin(g), lin(b)];
  const l = Math.cbrt(0.4122214708 * x + 0.5363325363 * y + 0.0514459929 * z);
  const m = Math.cbrt(0.2119034982 * x + 0.6806995451 * y + 0.1073969566 * z);
  const s = Math.cbrt(0.0883024619 * x + 0.2817188376 * y + 0.6299787005 * z);
  const a = 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s;
  const q = 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s;
  const hue = (Math.atan2(q, a) * 180) / Math.PI;
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, Math.hypot(a, q), (hue + 360) % 360];
}

const SIZE = 48;
const BINS = 36;

/** アイコンの主な色。彩度で重みを付けて色相を数える (端 = 背景と、肌の色は軽く見る)。色がほとんど無ければ null。 */
async function fromPortrait(url: string): Promise<VoiceColor | null> {
  const bitmap = await createImageBitmap(await (await fetch(url)).blob());
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = SIZE;
  const context = canvas.getContext("2d", { willReadFrequently: true })!;
  context.drawImage(bitmap, 0, 0, SIZE, SIZE);
  const { data } = context.getImageData(0, 0, SIZE, SIZE);
  const weight = new Float64Array(BINS);
  const light = new Float64Array(BINS);
  for (let i = 0; i < SIZE * SIZE; i++) {
    const [r, g, b, alpha] = data.subarray(i * 4, i * 4 + 4) as unknown as [number, number, number, number];
    const [l, c, h] = oklch(r, g, b);
    if (alpha < 128 || c < 0.035 || l < 0.15) continue;
    const off = Math.hypot((i % SIZE) / SIZE - 0.5, Math.floor(i / SIZE) / SIZE - 0.4);
    const skin = h > 35 && h < 80 && c < 0.12 && l > 0.6;
    const w = c * Math.max(0.15, 1 - off * 1.4) * (skin ? 0.15 : 1);
    const bin = Math.floor(h / (360 / BINS)) % BINS;
    weight[bin]! += w;
    light[bin]! += w * l;
  }
  const at = (bins: Float64Array, i: number) => bins[(i + BINS) % BINS]!;
  let peak = 0;
  let best = 0;
  for (let i = 0; i < BINS; i++) {
    const w = at(weight, i - 1) + 2 * at(weight, i) + at(weight, i + 1);
    if (w > best) [best, peak] = [w, i];
  }
  if (best < 1) return null;
  let [x, y, l, total] = [0, 0, 0, 0];
  for (let i = peak - 2; i <= peak + 2; i++) {
    const angle = ((i + 0.5) * 2 * Math.PI) / BINS;
    x += at(weight, i) * Math.cos(angle);
    y += at(weight, i) * Math.sin(angle);
    l += at(light, i);
    total += at(weight, i);
  }
  const hue = ((Math.atan2(y, x) * 180) / Math.PI + 360) % 360;
  return { hue, bright: mustBeBright(hue) || l / total > 0.7 };
}

const cache = new Map<string, Promise<VoiceColor>>();

function colorOf(model: Model): Promise<VoiceColor> {
  const url = client.iconUrl(model);
  let color = cache.get(url);
  if (!color) {
    const fallback = { hue: hueOf(model.id), bright: mustBeBright(hueOf(model.id)) };
    color = model.has_icon
      ? fromPortrait(url).then(
          (c) => c ?? fallback,
          () => fallback,
        )
      : Promise.resolve(fallback);
    cache.set(url, color);
  }
  return color;
}

let hue = 260;

/** 画面全体に色を付ける (null: 無彩色にする)。 */
function paint(color: VoiceColor | null) {
  const root = document.documentElement;
  if (color) {
    // 色相環を近いほうへ回る (モデルを変えたときに一周しないように)
    hue += ((((color.hue - hue) % 360) + 540) % 360) - 180;
    root.style.setProperty("--h", hue.toFixed(1));
    root.dataset.tone = color.bright ? "bright" : "deep";
  }
  // 水色は sRGB ではすぐに蛍光色になるので、彩度を少し抑える
  const cyan = Math.max(0, Math.cos(((hue - 200) * Math.PI) / 180));
  root.style.setProperty("--k", color ? (1 - 0.35 * cyan ** 2).toFixed(2) : "0");
}

/** 画面の色を `model` に合わせる。`off` (パススルー、切断中) の間は無彩色にする。 */
export function useVoiceTint(model: Model | null, off: boolean) {
  const [color, setColor] = useState<VoiceColor | null>(null);
  const key = model ? client.iconUrl(model) : null;
  useEffect(() => {
    if (!model) return setColor(null);
    let live = true;
    void colorOf(model).then((c) => live && setColor(c));
    return () => {
      live = false;
    };
    // model のうち、色に関わるものは key だけ
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  useEffect(() => paint(off ? null : color), [off, color]);
}
