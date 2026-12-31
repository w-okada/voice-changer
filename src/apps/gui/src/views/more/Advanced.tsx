import { useEffect } from "react";
import type { BackendName, F0Estimator, LiteMode, Precision } from "../../api/types";
import { Notice, Select, Switch } from "../../components/Field";
import { Slider } from "../../components/Slider";
import { actions, dismissHint, refreshCache, useStore, useT } from "../../store";
import { bytes } from "./bytes";
import { GpuRuntime } from "./GpuRuntime";

const ESTIMATORS = { astraf0: "AstraF0", rmvpe: "RMVPE" };

/** バックエンド。この配布物に入っていないものは出さない (いま選ばれているものだけは、あれば出す)。 */
function Backend() {
  const t = useT();
  const info = useStore((s) => s.info!);
  const backend = useStore((s) => s.settings!.global.backend);
  const dismissed = useStore((s) => s.hintDismissed);
  const shown = info.backends.filter((b) => b.packaged !== false || b.name === backend);
  const best = info.recommended_backend;
  const why = shown.filter((b) => !b.available && b.reason);
  return (
    <>
      {!dismissed && backend !== best ? (
        <Notice
          testId="backend-hint"
          actions={
            <>
              <button onClick={() => void actions.patch({ backend: best })}>
                {t("useRecommended", { backend: best })}
              </button>
              <button className="ghost" onClick={dismissHint}>
                {t("dismiss")}
              </button>
            </>
          }
        >
          {t("recommendedBackend", { backend: best })}
        </Notice>
      ) : null}
      <Select
        label={t("backend")}
        tip={t("rebuildNote")}
        value={backend}
        testId="backend"
        options={shown.map((b) => ({
          value: b.name,
          label: b.available ? b.name : `${b.name} (${t("backendUnavailable")})`,
          disabled: !b.available,
        }))}
        note={
          why.length > 0
            ? why.map((b) => (
                <span key={b.name} data-testid={`backend-reason-${b.name}`}>
                  {t("backendReason", { name: b.name, reason: b.reason ?? "" })}
                </span>
              ))
            : null
        }
        onChange={(v: BackendName) => void actions.patch({ backend: v })}
      />
      <GpuRuntime />
    </>
  );
}

/** 音高の推定。選んだ方法のファイルを用意できるまでは、もう一方が使えればそれで動く。 */
function Estimator() {
  const t = useT();
  const selected = useStore((s) => s.settings!.global.f0_estimator);
  const shared = useStore((s) => s.status?.shared_models);
  if (selected === undefined) return null;
  const other: F0Estimator = selected === "rmvpe" ? "astraf0" : "rmvpe";
  const pending = shared?.[selected]?.state !== "ready" && shared?.[other]?.state === "ready";
  return (
    <>
      <Select
        label={t("f0Estimator")}
        tip={t("f0EstimatorHelp")}
        value={selected}
        testId="f0-estimator"
        options={(["astraf0", "rmvpe"] as const).map((v) => ({ value: v, label: ESTIMATORS[v] }))}
        onChange={(v) => void actions.patch({ f0_estimator: v })}
      />
      {pending ? (
        <Notice testId="f0-note">
          {t("f0EstimatorPending", { name: ESTIMATORS[selected], other: ESTIMATORS[other] })}
        </Notice>
      ) : null}
    </>
  );
}

/** 軽量化モード 2 を選んでいても 1 と同じ動作になる理由: GPU バックエンド / ファイルを用意できていない / 対象外のモデル。 */
function useLite2Note(): string | null {
  const t = useT();
  const g = useStore((s) => s.settings!.global);
  const status = useStore((s) => s.status);
  if (g.lite_mode !== "lite2") return null;
  if (g.backend !== "cpu") return t("liteMode2Gpu", { backend: g.backend });
  const file = status?.shared_models?.causal_huberts?.find((f) => f.name === "lite2");
  if (file && file.state !== "ready") return t("liteMode2Pending");
  const unused = status?.state === "running" && status.engine?.causal_hubert === false;
  return unused ? t("liteMode2Model") : null;
}

function Lite() {
  const t = useT();
  const mode = useStore((s) => s.settings!.global.lite_mode);
  // 古いサーバ (info.lite2 が無い) では、モード 2 の選択肢を出さない
  const lite2 = useStore((s) => s.info!.lite2);
  const note = useLite2Note();
  if (mode === undefined) return null;
  const two = lite2 !== undefined || mode === "lite2";
  return (
    <>
      <Select
        label={t("liteMode")}
        tip={
          <>
            {t("liteModeHelp")}
            {two ? <p>{t("liteMode2Help")}</p> : null}
          </>
        }
        value={mode}
        testId="lite-mode"
        options={[
          { value: "original", label: t("liteModeOriginal") },
          { value: "lite1", label: t("liteMode1") },
          ...(two ? [{ value: "lite2" as const, label: t("liteMode2"), disabled: !lite2?.available }] : []),
        ]}
        note={lite2 && !lite2.available ? t("liteMode2FileMissing") : null}
        onChange={(v: LiteMode) => void actions.patch({ lite_mode: v })}
      />
      {note ? <Notice testId="lite2-note">{note}</Notice> : null}
    </>
  );
}

function Cache() {
  const t = useT();
  const cache = useStore((s) => s.cache);
  const max = useStore((s) => s.settings!.global.gpu_cache_max_gb);
  useEffect(() => {
    refreshCache().catch(() => undefined);
  }, []);
  return (
    <section className="stack">
      <div className="row">
        <h3>{t("gpuCache")}</h3>
        {cache ? (
          <span className="soft small" data-testid="cache-usage">
            {t("gpuCacheUsage", {
              used: bytes(cache.total_bytes),
              max: bytes(cache.max_bytes),
              entries: cache.entries.length,
            })}
          </span>
        ) : null}
        <button className="push" onClick={() => void actions.clearCache()} data-testid="clear-cache">
          {t("clearCache")}
        </button>
      </div>
      <Slider
        label={t("gpuCacheMax")}
        value={max}
        min={0}
        max={32}
        step={1}
        onChange={(v) => void actions.patch({ gpu_cache_max_gb: v })}
      />
    </section>
  );
}

/** 詳細設定: バックエンド、精度、スレッド数、音高の推定、軽量化モード、つなぎ目、スリープの抑止、GPU キャッシュ。 */
export function Advanced() {
  const t = useT();
  const g = useStore((s) => s.settings!.global);
  const inhibited = useStore((s) => s.status?.sleep_inhibited);
  const warning = useStore((s) => s.status?.sleep_inhibit_warning);
  const crossfade = Math.round(g.crossfade_sec * 1000);
  return (
    <>
      <Backend />
      <div className="pair">
        <Select
          label={t("precision")}
          value={g.precision}
          options={(["default", "fp32", "fp16"] as const).map((v) => ({ value: v, label: v }))}
          onChange={(v: Precision) => void actions.patch({ precision: v })}
        />
        <Slider
          label={t("threads")}
          value={g.threads}
          min={1}
          max={Math.max(16, g.threads)}
          step={1}
          onChange={(v) => void actions.patch({ threads: v })}
        />
      </div>
      <Estimator />
      <Lite />
      <div className="pair">
        <Slider
          label={t("crossfadeLength")}
          tip={
            g.lite_mode === "original"
              ? t("crossfadeHelp")
              : `${t("crossfadeHelp")} ${t("crossfadeHelpLite1")}`
          }
          value={crossfade}
          min={10}
          max={Math.max(200, crossfade)}
          step={10}
          testId="crossfade"
          onChange={(v) => void actions.patch({ crossfade_sec: v / 1000 })}
        />
        <Slider
          label={t("solaRange")}
          tip={t("solaHelp")}
          value={Math.round(g.sola_sec * 1000)}
          min={0}
          max={100}
          step={10}
          testId="sola"
          onChange={(v) => void actions.patch({ sola_sec: v / 1000 })}
        />
      </div>
      <Switch
        label={t("preventSleep")}
        checked={g.prevent_sleep}
        onChange={(v) => void actions.patch({ prevent_sleep: v })}
      >
        {inhibited ? <span className="soft small">{t("sleepInhibited")}</span> : null}
      </Switch>
      {warning ? <Notice>{warning}</Notice> : null}
      <Cache />
    </>
  );
}
