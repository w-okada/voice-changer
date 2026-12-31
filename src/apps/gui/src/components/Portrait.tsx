import type { CSSProperties } from "react";
import type { Model } from "../api/types";
import { client, useT } from "../store";
import { hueOf, seedOf } from "../voice";
import { Bars } from "./Icon";

/** モデルのアイコン (無ければ、ID から作る「声紋」。形と色がモデルごとに違う)。 */
export function Portrait(props: { model: Model | null }) {
  const m = props.model;
  if (m?.has_icon) return <img className="portrait" src={client.iconUrl(m)} alt="" draggable={false} />;
  if (!m) return <span className="portrait print" />;
  const seed = seedOf(m.id);
  return (
    <span className="portrait print" style={{ "--h": hueOf(m.id) } as CSSProperties}>
      <Bars heights={[0, 5, 10, 15, 20].map((shift) => 24 + (((seed >>> shift) & 31) / 31) * 68)} />
    </span>
  );
}

/** sr、F0 の有無、index の有無。 */
export function Traits(props: { model: Model }) {
  const t = useT();
  const m = props.model;
  return (
    <span className="traits">
      <span>{m.sample_rate / 1000}k</span>
      <span>{m.has_f0 ? t("f0") : t("noF0")}</span>
      {m.has_index ? <span>{t("index")}</span> : null}
    </span>
  );
}
