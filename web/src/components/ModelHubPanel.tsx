/**
 * KageVox Model Hub — "Models" + "Voice Models" catalog browser.
 *
 * One panel that fetches both halves of a stream-ready stack:
 *   - Models:       rigged 3D VRM avatars (Hololive-class stream rigs)
 *   - Voice Models: RVC neural voices (in-browser ONNX / local server), Piper
 *                   neural TTS voices, and the shared ContentVec + CREPE graphs
 *
 * Each row can be downloaded into the browser cache (Cache API) or installed
 * into the local Python AI server, with per-row progress and link health.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { BROWSER_ONNX_MODELS } from '../audio/onnxRvcEngine';
import {
  FETCH_JOBS,
  MODEL_FAMILIES,
  MODEL_UPSTREAM_SOURCES,
  VOICE_MODEL_CATEGORIES,
  categorizeVoiceJob,
  queryFetchJobs,
  summarizeCatalog,
  type FetchJob,
  type VoiceModelCategory,
} from '../studio/modelCatalog';
import {
  evictModel,
  inspectModelUrl,
  installServerVoiceModel,
  isJobCached,
  prefetchModel,
  type FetchProgress,
  type ModelProbeResult,
} from '../studio/modelFetcher';
import {
  BUILTIN_LIVE2D_MODELS,
  type BuiltInLive2DModel,
} from '../studio/live2dCatalog';
import type { BuiltInVrmModel } from '../studio/vrmCatalog';
import { getBuiltInVrmById } from '../studio/vrmCatalog';
import type { VoiceStudioApi } from '../hooks/useVoiceStudio';
import {
  AlertTriangleIcon,
  CheckIcon,
  CubeIcon,
  DownloadIcon,
  ExternalLinkIcon,
  RefreshIcon,
  ServerIcon,
  SparklesIcon,
  TrashIcon,
  WaveIcon,
} from './Icons';

type HubTab = 'models' | 'voices';

interface ModelHubPanelProps {
  voice: VoiceStudioApi;
  onLoadVrm: (model: BuiltInVrmModel) => void;
  onLoadLive2d?: (model: BuiltInLive2DModel) => void;
  onBrowseLive2dZip?: () => void;
  onSelectOnnx: (modelId: string) => void;
}

interface RowState {
  status: 'idle' | 'fetching' | 'downloaded' | 'error';
  percent: number | null;
  message: string | null;
  probe: ModelProbeResult | null;
}

const EMPTY_ROW: RowState = { status: 'idle', percent: null, message: null, probe: null };

const formatBytes = (bytes: number | null): string => {
  if (bytes === null || !Number.isFinite(bytes)) return '—';
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${bytes} B`;
};

export function ModelHubPanel({
  voice,
  onLoadVrm,
  onLoadLive2d,
  onBrowseLive2dZip,
  onSelectOnnx,
}: ModelHubPanelProps) {
  const [tab, setTab] = useState<HubTab>('models');
  const [category, setCategory] = useState<VoiceModelCategory | 'all'>('all');
  const [search, setSearch] = useState('');
  const [hololiveOnly, setHololiveOnly] = useState(false);
  const [rows, setRows] = useState<Record<string, RowState>>({});
  const [probing, setProbing] = useState(false);
  const [hubNote, setHubNote] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const summary = useMemo(() => summarizeCatalog(), []);


  const patchRow = useCallback((id: string, patch: Partial<RowState>) => {
    setRows((prev) => ({ ...prev, [id]: { ...(prev[id] ?? EMPTY_ROW), ...patch } }));
  }, []);

  const jobs: FetchJob[] = useMemo(() => {
    if (tab === 'models') {
      return queryFetchJobs({ family: 'vrm', hololiveClass: hololiveOnly || undefined, search });
    }
    return queryFetchJobs({
      kind: category === 'tts' || category === 'support' ? undefined : 'voice',
      category: category === 'all' ? undefined : category,
      hololiveClass: hololiveOnly || undefined,
      search,
    }).filter((job) => {
      if (category === 'all') return true;
      if (category === 'tts') return job.id.startsWith('piper-');
      if (category === 'support') return job.kind === 'support';
      return categorizeVoiceJob(job) === category;
    });
  }, [tab, category, hololiveOnly, search]);

  // Reflect what is already in the browser cache so a previously fetched model
  // shows "Re-fetch" (and its evict button) without needing another download.
  useEffect(() => {
    let cancelled = false;
    void (async () => {
      const cachedIds = await Promise.all(
        jobs.map(async (job) => ((await isJobCached(job)) ? job.id : null)),
      );
      if (cancelled) return;
      setRows((prev) => {
        const next = { ...prev };
        for (const id of cachedIds) {
          if (!id) continue;
          const current = next[id];
          if (current && current.status !== 'idle') continue;
          next[id] = {
            status: 'downloaded',
            percent: 100,
            message: 'Already cached in this browser',
            probe: current?.probe ?? null,
          };
        }
        return next;
      });
    })();
    return () => {
      cancelled = true;
    };
  }, [jobs]);

  const onFetch = useCallback(
    async (job: FetchJob) => {
      if (job.target === 'server') {
        if (!voice.serverInfo) {
          patchRow(job.id, {
            status: 'error',
            message: 'Connect the Local AI Server (Voice → AI Server) to install server RVC models.',
          });
          return;
        }
        patchRow(job.id, { status: 'fetching', percent: null, message: 'Connecting to AI server…', probe: null });
        const client = await voice.getServerClient();
        if (!client) {
          patchRow(job.id, {
            status: 'error',
            message: 'Could not reach the local AI server — start it and connect in Voice → AI Server.',
          });
          return;
        }
        patchRow(job.id, { status: 'fetching', percent: null, message: 'Installing on AI server…', probe: null });
        try {
          const sampleEntry = voice.aiCatalog?.find((s) => s.id === job.id);
          if (sampleEntry && typeof voice.handleInstallSample === 'function') {
            await voice.handleInstallSample(sampleEntry);
          } else {
            await installServerVoiceModel(job, {
              client,
              slot: voice.targetSlot,
              useIndex: voice.useIndexOnInstall,
              onProgress: (label) => patchRow(job.id, { message: label }),
            });
          }
          patchRow(job.id, {
            status: 'downloaded',
            percent: 100,
            message: `Installed into slot #${voice.targetSlot}`,
          });
          setHubNote(`Installed “${job.name}” on the local AI server (slot #${voice.targetSlot}).`);
        } catch (err) {
          patchRow(job.id, {
            status: 'error',
            message: err instanceof Error ? err.message : String(err),
          });
        }
        return;
      }

      abortRef.current?.abort();
      const abort = new AbortController();
      abortRef.current = abort;
      patchRow(job.id, { status: 'fetching', percent: null, message: 'Downloading…', probe: null });
      try {
        const blobUrl = await prefetchModel(
          job,
          (p: FetchProgress) =>
            patchRow(job.id, {
              percent: p.percent,
              message:
                p.totalBytes !== null
                  ? `${formatBytes(p.loadedBytes)} / ${formatBytes(p.totalBytes)}`
                  : formatBytes(p.loadedBytes),
            }),
          abort.signal,
        );
        URL.revokeObjectURL(blobUrl);
        patchRow(job.id, {
          status: 'downloaded',
          percent: 100,
          message: `${job.sizeLabel} cached in this browser`,
        });
      } catch (err) {
        if (abort.signal.aborted) return;
        patchRow(job.id, {
          status: 'error',
          message: err instanceof Error ? err.message : String(err),
        });
      }
    },
    [patchRow, voice],
  );

  const onEvict = useCallback(
    async (job: FetchJob) => {
      await evictModel(job);
      patchRow(job.id, EMPTY_ROW);
      setHubNote(`Removed “${job.name}” from the browser cache.`);
    },
    [patchRow],
  );

  const onProbeAll = useCallback(async () => {
    setProbing(true);
    setHubNote(`Checking ${jobs.length} upstream links…`);
    let ok = 0;
    for (const job of jobs) {
      const probe = await inspectModelUrl(job);
      if (probe.ok) ok += 1;
      patchRow(job.id, { probe });
    }
    setProbing(false);
    setHubNote(`Link check: ${ok}/${jobs.length} reachable (HTTP 200/206 with CORS).`);
  }, [jobs, patchRow]);

  const onRefreshCached = useCallback(async () => {
    const next: Record<string, RowState> = { ...rows };
    for (const job of FETCH_JOBS) {
      if ((await isJobCached(job)) && !next[job.id]?.status) {
        next[job.id] = { ...EMPTY_ROW, status: 'downloaded', percent: 100, message: 'Cached' };
      }
    }
    setRows(next);
    setHubNote('Refreshed downloaded-model status from the browser Cache API.');
  }, [rows]);

  const voiceGroups = useMemo(() => {
    if (tab !== 'voices' || category !== 'all') return null;
    return VOICE_MODEL_CATEGORIES.map((meta) => ({
      meta,
      jobs: jobs.filter((job) => categorizeVoiceJob(job) === meta.id),
    })).filter((group) => group.jobs.length > 0);
  }, [tab, category, jobs]);

  return (
    <div className="kv-panel kv-hub">
      <div className="kv-section">
        <div className="kv-section-head">
          <span className="kv-label">
            <SparklesIcon size={12} /> Model Hub
          </span>
          <span className="kv-tag ok">{summary.total} assets</span>
        </div>
        <p className="kv-hint">
          Fetch anime rigs, neural RVC voices and Hololive-class stream models straight from Hugging
          Face / jsDelivr into this browser or your local AI server.
        </p>
        <div className="kv-seg" role="tablist" aria-label="Model hub sections">
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'models'}
            className={`kv-seg-btn ${tab === 'models' ? 'active' : ''}`}
            onClick={() => setTab('models')}
          >
            <CubeIcon size={12} /> Models ({summary.avatars})
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'voices'}
            className={`kv-seg-btn ${tab === 'voices' ? 'active' : ''}`}
            onClick={() => setTab('voices')}
          >
            <WaveIcon size={12} /> Voice Models ({summary.voiceModels})
          </button>
        </div>
        <div className="kv-inline-tags">
          <span className="kv-tag accent">{summary.hololiveClass} Hololive-class</span>
          <span className="kv-tag">{summary.browserVoiceModels} in-browser</span>
          <span className="kv-tag">{summary.serverVoiceModels} server RVC</span>
          <span className="kv-tag">{summary.ttsVoices} TTS</span>
        </div>
        <input
          type="search"
          aria-label="Search models and voice models"
          className="kv-input"
          placeholder="Search name, franchise, credit…"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
        <div className="kv-check-row">
          <label className="kv-check">
            <input
              type="checkbox"
              checked={hololiveOnly}
              onChange={(e) => setHololiveOnly(e.target.checked)}
            />
            <span>Hololive-class only</span>
          </label>
          <button type="button" className="kv-chip-btn" onClick={() => void onRefreshCached()}>
            <RefreshIcon size={11} /> <span>Sync cache</span>
          </button>
          <button
            type="button"
            className="kv-chip-btn"
            disabled={probing}
            onClick={() => void onProbeAll()}
          >
            <ExternalLinkIcon size={11} /> <span>{probing ? 'Checking…' : 'Check links'}</span>
          </button>
        </div>
        {hubNote && <div className="kv-tag ok">{hubNote}</div>}
      </div>

      {tab === 'voices' && (
        <div className="kv-section">
          <span className="kv-label">Voice Model Category</span>
          <div className="kv-chip-row">
            <button
              type="button"
              className={`kv-chip-btn ${category === 'all' ? 'on' : ''}`}
              onClick={() => setCategory('all')}
            >
              All
            </button>
            {VOICE_MODEL_CATEGORIES.map((meta) => (
              <button
                key={meta.id}
                type="button"
                className={`kv-chip-btn ${category === meta.id ? 'on' : ''}`}
                onClick={() => setCategory(meta.id)}
                title={meta.blurb}
              >
                {meta.label}
              </button>
            ))}
          </div>
        </div>
      )}

      {tab === 'models' && (
        <div className="kv-section">
          <span className="kv-label">Model Families</span>
          <div className="kv-model-grid cols-2">
            <div className="kv-model-card active">
              <div className="kv-model-top">
                <span className="kv-model-name">VTube Studio · Live2D</span>
                <span className="kv-tag mono">{BUILTIN_LIVE2D_MODELS.length}</span>
              </div>
              <span className="kv-model-desc">
                Cubism .model3.json + .moc3 + .physics3.json + .vtube.json rigs
              </span>
            </div>
            {MODEL_FAMILIES.filter((f) => f.kind === 'avatar' || f.id === 'support').map((f) => (
              <div key={f.id} className={`kv-model-card ${f.id === 'vrm' ? 'active' : ''}`}>
                <div className="kv-model-top">
                  <span className="kv-model-name">{f.label}</span>
                  <span className="kv-tag mono">{f.count()}</span>
                </div>
                <span className="kv-model-desc">{f.description}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {tab === 'models' && onLoadLive2d && (
        <div className="kv-section">
          <div className="kv-section-head">
            <span className="kv-label">
              VTube Studio · Live2D Cubism ({BUILTIN_LIVE2D_MODELS.length})
            </span>
            {onBrowseLive2dZip && (
              <button type="button" className="kv-chip-btn on" onClick={onBrowseLive2dZip}>
                <DownloadIcon size={11} /> <span>Import .zip</span>
              </button>
            )}
          </div>
          <div className="kv-hub-list">
            {BUILTIN_LIVE2D_MODELS.filter((m) => {
              const q = search.trim().toLowerCase();
              if (!q) return true;
              return (
                m.name.toLowerCase().includes(q) ||
                m.archetype.toLowerCase().includes(q) ||
                m.physicsLabel.toLowerCase().includes(q)
              );
            }).map((m) => (
              <div className="kv-hub-row" key={m.id} data-kind="live2d">
                <div className="kv-hub-main">
                  <div className="kv-hub-title">
                    <span className="kv-model-name">{m.name}</span>
                    <span className="kv-tag mono">Live2D</span>
                    <span className="kv-tag accent">VTube Studio</span>
                  </div>
                  <span className="kv-model-desc">
                    {m.archetype} · {m.physicsLabel} · {m.license}
                  </span>
                  <div className="kv-hub-meta">
                    <span className="mono">{m.sizeLabel}</span>
                    {m.expressionCount > 0 && (
                      <span className="mono">{m.expressionCount} .exp3</span>
                    )}
                  </div>
                </div>
                <div className="kv-hub-actions">
                  <button
                    type="button"
                    className="kv-chip-btn on"
                    onClick={() => onLoadLive2d(m)}
                  >
                    <SparklesIcon size={11} /> <span>Wear</span>
                  </button>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {(voiceGroups ?? [{ meta: null, jobs }]).map((group) => (
        <div className="kv-section" key={group.meta?.id ?? 'flat'}>
          <span className="kv-label">
            {group.meta ? `${group.meta.label} (${group.jobs.length})` : `Results (${group.jobs.length})`}
          </span>
          {group.meta && <p className="kv-hint">{group.meta.blurb}</p>}
          <div className="kv-hub-list">
            {group.jobs.map((job) => {
              const row = rows[job.id] ?? EMPTY_ROW;
              const builtIn = job.kind === 'avatar' ? getBuiltInVrmById(job.id) : undefined;
              const onnxEntry = BROWSER_ONNX_MODELS.find((m) => m.id === job.id);
              const busy = row.status === 'fetching';
              return (
                <div className="kv-hub-row" key={job.id} data-kind={job.kind}>
                  <div className="kv-hub-main">
                    <div className="kv-hub-title">
                      <span className="kv-model-name">{job.name}</span>
                      {job.kind === 'avatar' && <span className="kv-tag mono">VRM</span>}
                      {job.kind === 'voice' && (
                        <span className="kv-tag mono">
                          {job.target === 'server' ? 'RVC · server' : job.id.startsWith('piper-') ? 'TTS' : 'RVC · browser'}
                        </span>
                      )}
                      {job.kind === 'support' && <span className="kv-tag mono">helper</span>}
                      {job.hololiveClass && <span className="kv-tag accent">Hololive-class</span>}
                    </div>
                    <span className="kv-model-desc">
                      {job.description} · {job.credit} · {job.license}
                    </span>
                    <div className="kv-hub-meta">
                      <span className="mono">{job.sizeLabel}</span>
                      {job.sampleRate && <span className="mono">{Math.round(job.sampleRate / 1000)} kHz</span>}
                      {typeof job.recommendedTune === 'number' && (
                        <span className="mono">
                          {job.recommendedTune >= 0 ? `+${job.recommendedTune}` : job.recommendedTune} st
                        </span>
                      )}
                      {row.probe && (
                        <span className={`mono ${row.probe.ok ? 'ok' : 'warn'}`}>
                          {row.probe.ok ? 'HTTP OK' : `HTTP ${row.probe.status || 'ERR'}`}
                          {row.probe.sizeBytes ? ` · ${formatBytes(row.probe.sizeBytes)}` : ''}
                        </span>
                      )}
                    </div>
                    {row.status === 'fetching' && (
                      <div className="kv-vu-track">
                        <div className="kv-vu-fill" style={{ width: `${row.percent ?? 35}%` }} />
                      </div>
                    )}
                    {row.message && (
                      <span className={`kv-hub-msg ${row.status === 'error' ? 'warn' : ''}`}>
                        {row.status === 'error' ? <AlertTriangleIcon size={11} /> : <CheckIcon size={11} />}
                        {row.message}
                      </span>
                    )}
                  </div>
                  <div className="kv-hub-actions">
                    {job.kind === 'avatar' && builtIn && (
                      <button type="button" className="kv-chip-btn on" onClick={() => onLoadVrm(builtIn)}>
                        <CubeIcon size={11} /> <span>Wear</span>
                      </button>
                    )}
                    {job.kind === 'voice' && onnxEntry && (
                      <button
                        type="button"
                        className="kv-chip-btn on"
                        onClick={() => {
                          onSelectOnnx(onnxEntry.id);
                          setHubNote(`Activated “${onnxEntry.name}” in Neural ONNX mode.`);
                        }}
                      >
                        <WaveIcon size={11} /> <span>Use voice</span>
                      </button>
                    )}
                    {job.kind === 'voice' && job.id.startsWith('piper-') && (
                      <button
                        type="button"
                        className="kv-chip-btn on"
                        onClick={() => {
                          if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
                            window.speechSynthesis.cancel();
                            const utter = new SpeechSynthesisUtterance(
                              `Hello from KageVox Studio using ${job.name}.`,
                            );
                            utter.lang = job.id.includes('en-gb') ? 'en-GB' : 'en-US';
                            window.speechSynthesis.speak(utter);
                            setHubNote(`Speaking preview for “${job.name}” (cached .onnx is for Piper TTS).`);
                          } else {
                            setHubNote(`Browser speech synthesis unavailable; fetch caches ${job.name} .onnx for Piper.`);
                          }
                        }}
                      >
                        <WaveIcon size={11} /> <span>Preview</span>
                      </button>
                    )}
                    {job.termsUrl && (
                      <a
                        className="kv-chip-btn"
                        href={job.termsUrl}
                        target="_blank"
                        rel="noopener noreferrer"
                      >
                        Terms
                      </a>
                    )}
                    {job.target === 'server' ? (
                      <button
                        type="button"
                        className="kv-chip-btn"
                        disabled={busy || !voice.serverInfo}
                        onClick={() => void onFetch(job)}
                        title={
                          voice.serverInfo
                            ? `Install into local AI server slot #${voice.targetSlot}`
                            : 'Connect the local AI server first'
                        }
                      >
                        <ServerIcon size={11} /> <span>{busy ? 'Installing…' : 'Install'}</span>
                      </button>
                    ) : (
                      <button
                        type="button"
                        className="kv-chip-btn"
                        disabled={busy}
                        onClick={() => void onFetch(job)}
                      >
                        <DownloadIcon size={11} />
                        <span>
                          {busy
                            ? `${row.percent !== null ? `${row.percent}%` : '…'}`
                            : row.status === 'downloaded'
                              ? 'Re-fetch'
                              : 'Fetch'}
                        </span>
                      </button>
                    )}
                    {row.status === 'downloaded' && job.target === 'browser' && (
                      <button
                        type="button"
                        className="kv-chip-btn"
                        onClick={() => void onEvict(job)}
                        title="Remove from browser cache"
                      >
                        <TrashIcon size={11} />
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
            {group.jobs.length === 0 && <p className="kv-hint">No models match this filter.</p>}
          </div>
        </div>
      ))}

      <div className="kv-section">
        <span className="kv-label">Upstream Sources ({MODEL_UPSTREAM_SOURCES.length})</span>
        <div className="kv-hub-list">
          {MODEL_UPSTREAM_SOURCES.map((source) => (
            <div key={source.id} className="kv-hub-row">
              <div className="kv-hub-main">
                <div className="kv-hub-title">
                  <span className="kv-model-name">{source.label}</span>
                  <span className="kv-tag mono">{source.kind}</span>
                  {source.cors && <span className="kv-tag ok">CORS</span>}
                </div>
                <span className="kv-model-desc">{source.provides}</span>
                <span className="kv-hub-msg">{source.licenseNote}</span>
              </div>
              <a
                className="kv-chip-btn"
                href={source.baseUrl}
                target="_blank"
                rel="noopener noreferrer"
              >
                <ExternalLinkIcon size={11} />
              </a>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
