// サーバの状態から導く、複数の画面で使う判定。
import type { Model } from "./api/types";
import { useStore } from "./store";

/** 選択中のモデル。 */
export const useVoice = (): Model | null =>
  useStore((s) => s.models.find((m) => m.id === s.settings?.model_id) ?? null);

/** 音声の出入り口。network: 入力も出力もネットワーク / browser: さらに、このブラウザのマイクとスピーカーを使う。 */
export function useIo() {
  const route = useStore((s) => s.status!.route);
  const audio = useStore((s) => s.net.support.audio);
  const enabled = useStore((s) => s.net.enabled);
  const network = route.input === "ws" && route.output === "ws";
  const direct = route.input === "mic" && route.output === "speaker";
  return { route, direct, network, browser: network && audio && enabled };
}

/** ContentVec 以外の特徴抽出モデルで学習されたモデルなら、その名前。 */
export const embedderOf = (m: Model | null) =>
  m?.embedder && m.embedder !== "contentvec" ? m.embedder : null;

/**
 * いま開始できない理由 (null: 開始できる)。
 * HuBERT は必ず、F0 ありのモデルには AstraF0 か RMVPE のどちらかも要る (選ばれたほうを用意できるまでは、もう一方で動く)。
 * そろうまではサーバも 409 で断る。
 */
export function useBlocker(): "selectModelFirst" | "sharedWaiting" | null {
  const voice = useVoice();
  // 古いサーバには shared_models が無い。そのときは制限しない
  const shared = useStore((s) => s.status?.shared_models);
  if (!voice) return "selectModelFirst";
  if (!shared) return null;
  const busy = shared.hubert.state === "downloading" || shared.hubert.state === "verifying";
  const embedder = embedderOf(voice);
  const features = embedder ? shared.embedders?.find((e) => e.name === embedder) : shared.hubert;
  const pitch = !voice.has_f0 || shared.rmvpe.state === "ready" || shared.astraf0?.state === "ready";
  return !busy && features?.state === "ready" && pitch ? null : "sharedWaiting";
}
