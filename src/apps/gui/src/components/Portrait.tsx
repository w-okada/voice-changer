import type { Model } from "../api/types";
import { client, useT } from "../store";

/** モデルのアイコン (無ければ「画像なし」の枠)。 */
export function Portrait(props: { model: Model | null; square?: boolean }) {
  const t = useT();
  const shape = props.square ? "portrait square" : "portrait";
  if (props.model?.has_icon) {
    return <img className={shape} src={client.iconUrl(props.model)} alt="" />;
  }
  return <div className={`${shape} empty`}>{t("noPortrait")}</div>;
}

/** sr、F0 の有無、index の有無。 */
export function Badges(props: { model: Model }) {
  const t = useT();
  const m = props.model;
  return (
    <span className="badges">
      <span className="pill">{m.sample_rate / 1000}k</span>
      <span className="pill">{m.has_f0 ? t("f0") : t("noF0")}</span>
      {m.has_index ? <span className="pill">{t("index")}</span> : null}
    </span>
  );
}
