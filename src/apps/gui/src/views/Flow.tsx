import { useEffect, useRef } from "react";
import { peek, watch } from "../store";

const PITCH = 7;
const BAR = 4;
const MEMORY = 600;

/** dBFS (−60〜0) を 0〜1 に。小さい音は少し低めにして、話し声の起伏を見やすくする。 */
const height = (db: number) => Math.min(1, Math.max(0, (db + 60) / 60)) ** 1.4;

interface Beat {
  input: number;
  output: number;
  closed: boolean;
}
const SILENCE: Beat = { input: 0, output: 0, closed: false };

/**
 * 波形: 自分の声が左から来てアイコンの裏に入り、反対側から、モデルの色の付いた声になって出ていく。
 * 描くのはサーバが知らせる実際のレベルで、届くたび (0.1 秒ごと) に 1 つ進め、そのときだけ描き直す。フレームごとに滑らかに動かさない
 * こと: 負荷を決めるのは描く内容ではなく 1 秒あたりのフレーム数で、60 fps にすると 1 コアの 3 割ほどを使い、変換と取り合いになる。
 */
function flow(canvas: HTMLCanvasElement): () => void {
  const stage = canvas.parentElement!;
  const [bed, you, them] = [".bed", ".you", ".them"].map((c) => stage.querySelector<HTMLElement>(c)!) as [
    HTMLElement,
    HTMLElement,
    HTMLElement,
  ];
  const context = canvas.getContext("2d")!;
  const beats: Beat[] = [];
  let seen = peek();
  let until = 0;
  let frame = 0;

  const draw = () => {
    frame = 0;
    const width = canvas.clientWidth;
    const tall = canvas.clientHeight;
    const scale = window.devicePixelRatio;
    if (canvas.width !== Math.round(width * scale) || canvas.height !== Math.round(tall * scale)) {
      canvas.width = Math.round(width * scale);
      canvas.height = Math.round(tall * scale);
    }
    context.setTransform(scale, 0, 0, scale, 0, 0);
    context.clearRect(0, 0, width, tall);

    const split = width - bed.offsetWidth;
    const bar = (x: number, value: number, alpha: number) => {
      const h = Math.max(BAR, value * tall);
      context.globalAlpha = value > 0 ? alpha : alpha * 0.35;
      context.beginPath();
      context.roundRect(x, (tall - h) / 2, BAR, h, BAR / 2);
      context.fill();
    };
    const each = (from: number, to: number, paint: (x: number, b: Beat) => void) => {
      for (let i = 0; from + i * PITCH < to; i++) paint(from + i * PITCH, beats[i] ?? SILENCE);
    };
    context.fillStyle = getComputedStyle(you).color;
    each(0, split, (x, b) => bar(x, b.input, b.closed ? 0.3 : 1));

    // ノイズゲートが有効なら、入力の波形にしきい値の線を引く: 2 本の線からはみ出さない音は変換されない
    const g = peek().settings?.global;
    const h = g?.noise_control && g.noise_gate ? height(g.noise_gate_db ?? -60) * tall : 0;
    if (h > BAR) {
      context.globalAlpha = 0.6;
      for (const y of [(tall - h) / 2, (tall + h) / 2]) context.fillRect(0, y, split, 1);
    }
    context.fillStyle = getComputedStyle(them).color;
    each(split, width, (x, b) => bar(x, b.output, 1));

    if (performance.now() < until) request();
  };
  const request = () => {
    frame ||= requestAnimationFrame(draw);
  };
  const recolor = () => {
    until = performance.now() + 1000; // 色が移り変わる間は描き続ける
    request();
  };

  const unwatch = watch(() => {
    const before = seen;
    seen = peek();
    const { status, settings } = seen;
    if (status?.state !== "running" && beats.length > 0) beats.length = 0;
    else if (status?.state === "running" && status !== before.status) {
      beats.unshift({
        input: height(status.input_level_db),
        output: height(status.output_level_db),
        closed: status.noise?.gate_closed === true,
      });
      beats.length = Math.min(beats.length, MEMORY);
    } else if (settings === before.settings) return;
    request();
  });
  const sizes = new ResizeObserver(request);
  sizes.observe(canvas);
  sizes.observe(bed);
  const colors = new MutationObserver(recolor);
  colors.observe(document.documentElement, { attributes: true });
  colors.observe(stage, { attributeFilter: ["data-state"] });
  recolor();
  return () => {
    cancelAnimationFrame(frame);
    unwatch();
    sizes.disconnect();
    colors.disconnect();
  };
}

export function Flow() {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => flow(canvas.current!), []);
  return <canvas className="flow" ref={canvas} aria-hidden="true" />;
}
