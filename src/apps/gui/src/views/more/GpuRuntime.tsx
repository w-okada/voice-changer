import { useEffect, useState } from "react";
import type { GpuRuntimeInfo, GpuRuntimePackage } from "../../api/types";
import { Notice } from "../../components/Field";
import { client, run, useStore, useT } from "../../store";
import { bytes } from "./bytes";

const mb = (n: number) => (n / 1048576).toFixed(0);

/** コンマで区切ったリンクの並び。 */
function Links(props: {
  list: GpuRuntimePackage[];
  show: (p: GpuRuntimePackage) => [url: string, text: string];
}) {
  return props.list.map((p, i) => {
    const [url, text] = props.show(p);
    return (
      <span key={p.id}>
        {i > 0 ? ", " : ""}
        <a href={url} target="_blank" rel="noopener noreferrer">
          {text}
        </a>
      </span>
    );
  });
}

/**
 * GPU 用ライブラリ (NVIDIA の TensorRT / CUDA) の取得。対象外の OS のサーバ (gpu_runtime が無い) では何も出さない。
 * 取得は、利用者がボタンを押したときだけ始まる。進み具合はサーバの状態通知 (status.gpu_runtime) から。
 */
export function GpuRuntime() {
  const t = useT();
  const gr = useStore((s) => s.status?.gpu_runtime ?? null);
  const packaged = useStore((s) => {
    const b = s.info?.backends.find((x) => x.name === "tensorrt");
    return !!b && b.packaged !== false;
  });
  const [detail, setDetail] = useState<GpuRuntimeInfo | null>(null);
  const present = gr !== null;
  useEffect(() => {
    if (!present) return;
    client
      .gpuRuntime()
      .then(setDetail)
      .catch(() => undefined);
  }, [present]);
  // OS に入っているライブラリで使えている: 取得は要らない。配布物に tensorrt が無い: 取得を勧めない
  if (!gr || (gr.state === "missing" && (gr.backend_available || !packaged))) return null;

  const packages = detail?.packages ?? [];
  const total = gr.total || packages.reduce((sum, p) => sum + p.bytes, 0);
  const download = () => void run(() => client.gpuRuntimeDownload());
  const cancel = () => void run(() => client.gpuRuntimeCancel());
  const path = detail?.path ? <span className="soft small break">{detail.path}</span> : null;
  return (
    <section className="stack tight" data-testid="gpu-runtime" data-state={gr.state}>
      <h3>{t("gpuRuntime")}</h3>
      {!gr.driver && !gr.backend_available ? (
        <Notice tone="bad" testId="gpu-runtime-no-driver">
          {t("gpuRuntimeNoDriver")}
        </Notice>
      ) : null}
      {gr.state === "missing" ? (
        <>
          <p className="soft small">{t("gpuRuntimeIntro", { size: bytes(total) })}</p>
          {packages.length > 0 ? (
            <>
              <p className="small">
                {t("gpuRuntimeLicense")} <Links list={packages} show={(p) => [p.license_url, p.license]} />
              </p>
              <p className="soft small">
                {t("gpuRuntimeSource")}{" "}
                <Links list={packages} show={(p) => [p.page, `${p.name} ${p.version}`]} />
              </p>
            </>
          ) : null}
          {path}
          <div className="row">
            {/* ライセンスの一覧を出せるまでは押せない (同意の対象を見せてから取得する) */}
            <button onClick={download} disabled={packages.length === 0} data-testid="gpu-runtime-download">
              {t("gpuRuntimeGet", { size: bytes(total) })}
            </button>
          </div>
        </>
      ) : gr.state === "downloading" ? (
        <>
          <progress max={gr.total || 1} value={gr.bytes} />
          <div className="row">
            <span className="soft small num" data-testid="gpu-runtime-progress">
              {mb(gr.bytes)} / {mb(gr.total)} MB
            </span>
            <button className="push" onClick={cancel} data-testid="gpu-runtime-cancel">
              {t("cancel")}
            </button>
          </div>
        </>
      ) : gr.state === "installing" ? (
        <>
          <progress />
          <span className="soft small" data-testid="gpu-runtime-progress">
            {t("gpuRuntimeInstalling")}
          </span>
        </>
      ) : gr.state === "error" ? (
        <Notice
          tone="bad"
          testId="gpu-runtime-error"
          actions={
            <>
              <button onClick={download} data-testid="gpu-runtime-retry">
                {t("tryAgain")}
              </button>
              <button className="ghost" onClick={cancel} data-testid="gpu-runtime-dismiss">
                {t("close")}
              </button>
            </>
          }
        >
          {gr.error}
        </Notice>
      ) : (
        <>
          <p className="soft small" data-testid="gpu-runtime-installed">
            {t("gpuRuntimeInstalled", { size: bytes(gr.installed_bytes) })} {gr.version}
          </p>
          {!gr.backend_available && gr.driver && packaged ? (
            <Notice testId="gpu-runtime-not-loaded">{t("gpuRuntimeNotLoaded")}</Notice>
          ) : null}
          {path}
          <p className="soft small">{t("gpuRuntimeRemove")}</p>
        </>
      )}
    </section>
  );
}
