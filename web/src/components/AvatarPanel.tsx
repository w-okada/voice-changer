import { useState } from 'react';
import type {
  AvatarAccessory,
  AvatarAppearance,
  AvatarEyeStyle,
  AvatarHairStyle,
  AvatarMode,
  AvatarOutfitStyle,
  AvatarPresetId,
  MotionPresetId,
  PngAvatarConfig,
  TrackingTuning,
} from '../types';
import { AVATAR_PRESETS, shadeHex } from '../character/avatarAppearance';
import { ILLUSTRATED_PORTRAITS, type CharacterPersona } from '../studio/characterPersonas';
import {
  BUILTIN_LIVE2D_MODELS,
  type BuiltInLive2DModel,
  type LoadedLive2DExpression,
} from '../studio/live2dCatalog';
import { BUILTIN_VRM_MODELS, type BuiltInVrmModel } from '../studio/vrmCatalog';
import type { LocalModelEntry } from '../api/vcServerClient';
import { CubeIcon, SparklesIcon, TrashIcon, UploadIcon, UserIcon } from './Icons';

interface AvatarPanelProps {
  avatarMode: AvatarMode;
  onSelectMode: (mode: AvatarMode) => void;
  appearance: AvatarAppearance;
  onChangeAppearance: (next: AvatarAppearance) => void;
  activeLive2dId: string | null;
  live2dModelName: string | null;
  live2dError: string | null;
  live2dPersisted: boolean;
  live2dLoadingLabel: string | null;
  live2dExpressions: LoadedLive2DExpression[];
  activeLive2dExpressionId: string | null;
  live2dPhysicsCount: number;
  onSelectBuiltInLive2d: (model: BuiltInLive2DModel) => void;
  onBrowseLive2dZip: () => void;
  onBrowseLive2dFolder: () => void;
  onLoadLive2dUrl: (url: string) => void;
  onResetLive2d: () => void;
  onSelectLive2dExpression: (id: string | null) => void;
  activeVrmId: string | null;
  vrmModelName: string | null;
  vrmError: string | null;
  vrmPersisted: boolean;
  vrmStyleEnabled: boolean;
  vrmLoadingLabel: string | null;
  onToggleVrmStyle: (enabled: boolean) => void;
  onSelectBuiltInVrm: (model: BuiltInVrmModel) => void;
  onBrowseVrm: () => void;
  onResetVrm: () => void;
  pngConfig: PngAvatarConfig;
  pngHasIdle: boolean;
  pngHasTalking: boolean;
  pngHasBlinking: boolean;
  pngError: string | null;
  onBrowsePngSlot: (slot: 'idle' | 'talking' | 'blinking') => void;
  onClearPngSlot: (slot: 'idle' | 'talking' | 'blinking') => void;
  onChangePngConfig: (patch: Partial<PngAvatarConfig>) => void;
  onLoadBuiltInPortrait?: (persona: CharacterPersona) => void;
  trackingTuning: TrackingTuning;
  onChangeTuning: (patch: Partial<TrackingTuning>) => void;
  onTriggerMotion: (preset: MotionPresetId) => void;
  localModels?: LocalModelEntry[];
  localModelsConnected?: boolean;
  localModelsLoading?: boolean;
  onRefreshLocalModels?: () => void;
  onLoadLocalModel?: (model: LocalModelEntry) => void;
}

const MOTION_BUTTONS: { id: MotionPresetId; label: string; hotkey: string }[] = [
  { id: 'bounce', label: 'Bounce', hotkey: '5' },
  { id: 'nod', label: 'Nod', hotkey: '6' },
  { id: 'wave', label: 'Wave', hotkey: '7' },
  { id: 'tilt', label: 'Head Tilt', hotkey: '8' },
];

const STUDIO_PRESETS: { id: Exclude<AvatarPresetId, 'custom'>; label: string }[] = [
  { id: 'yae-miko', label: 'Yae Miko' },
  { id: 'makima', label: 'Makima' },
  { id: 'power', label: 'Power' },
  { id: 'hinata', label: 'Hinata' },
  { id: 'mikasa', label: 'Mikasa' },
  { id: 'misa', label: 'Misa' },
  { id: 'raiden', label: 'Raiden' },
  { id: 'maki', label: 'Maki' },
  { id: 'gojo', label: 'Gojo' },
  { id: 'sakura', label: 'Sakura' },
  { id: 'kitsune', label: 'Kitsune' },
  { id: 'neko', label: 'Neko' },
  { id: 'cyber', label: 'Cyber' },
  { id: 'midnight', label: 'Midnight' },
];

const HAIR_STYLES: { id: AvatarHairStyle; label: string }[] = [
  { id: 'long', label: 'Long' },
  { id: 'braid', label: 'Braid' },
  { id: 'hime', label: 'Hime' },
  { id: 'bob', label: 'Bob' },
  { id: 'twintails', label: 'Twintails' },
];

const EYE_STYLES: { id: AvatarEyeStyle; label: string }[] = [
  { id: 'standard', label: 'Classic' },
  { id: 'ringed', label: 'Ringed' },
  { id: 'cross', label: 'Cross' },
  { id: 'pearl', label: 'Pearl' },
];

const OUTFIT_STYLES: { id: AvatarOutfitStyle; label: string }[] = [
  { id: 'suit', label: 'Suit' },
  { id: 'scarf', label: 'Scarf' },
  { id: 'choker', label: 'Choker' },
  { id: 'shinobi', label: 'Shinobi' },
  { id: 'sailor', label: 'Sailor' },
];

const ACCESSORIES: { id: AvatarAccessory; label: string }[] = [
  { id: 'none', label: 'None' },
  { id: 'horns', label: 'Horns' },
  { id: 'fox-ears', label: 'Fox' },
  { id: 'cat-ears', label: 'Cat' },
  { id: 'halo', label: 'Halo' },
  { id: 'glasses', label: 'Glasses' },
];

export function AvatarPanel({
  avatarMode,
  onSelectMode,
  appearance,
  onChangeAppearance,
  activeLive2dId,
  live2dModelName,
  live2dError,
  live2dPersisted,
  live2dLoadingLabel,
  live2dExpressions,
  activeLive2dExpressionId,
  live2dPhysicsCount,
  onSelectBuiltInLive2d,
  onBrowseLive2dZip,
  onBrowseLive2dFolder,
  onLoadLive2dUrl,
  onResetLive2d,
  onSelectLive2dExpression,
  activeVrmId,
  vrmModelName,
  vrmError,
  vrmPersisted,
  vrmStyleEnabled,
  vrmLoadingLabel,
  onToggleVrmStyle,
  onSelectBuiltInVrm,
  onBrowseVrm,
  onResetVrm,
  pngConfig,
  pngHasIdle,
  pngHasTalking,
  pngHasBlinking,
  pngError,
  onBrowsePngSlot,
  onClearPngSlot,
  onChangePngConfig,
  onLoadBuiltInPortrait,
  trackingTuning,
  onChangeTuning,
  onTriggerMotion,
  localModels = [],
  localModelsConnected = false,
  localModelsLoading = false,
  onRefreshLocalModels,
  onLoadLocalModel,
}: AvatarPanelProps) {
  const [customModel3Url, setCustomModel3Url] = useState('');
  const physicsStrength = trackingTuning.physicsStrength ?? 1.25;
  const windStrength = trackingTuning.windStrength ?? 0.35;
  const idleMotion = trackingTuning.idleMotion ?? 1.0;
  const cursorFollow = trackingTuning.cursorFollow ?? true;
  const grooveMode = trackingTuning.grooveMode ?? false;

  return (
    <div className="kv-stack">
      <div className="kv-section">
        <span className="kv-label">Render Engine</span>
        <div className="kv-seg" role="group" aria-label="Avatar mode">
          <button
            type="button"
            className={`kv-seg-btn ${avatarMode === 'live2d' ? 'active' : ''}`}
            onClick={() => onSelectMode('live2d')}
            title="VTube Studio / Live2D Cubism (.model3.json + .moc3)"
          >
            <SparklesIcon size={12} />
            <span>Live2D</span>
          </button>
          <button
            type="button"
            className={`kv-seg-btn ${avatarMode === 'vrm' ? 'active' : ''}`}
            onClick={() => onSelectMode('vrm')}
          >
            <CubeIcon size={12} />
            <span>VRM 3D</span>
          </button>
          <button
            type="button"
            className={`kv-seg-btn ${avatarMode === 'png' ? 'active' : ''}`}
            onClick={() => onSelectMode('png')}
          >
            <UserIcon size={12} />
            <span>2.5D Art</span>
          </button>
          <button
            type="button"
            className={`kv-seg-btn ${avatarMode === 'studio' ? 'active' : ''}`}
            onClick={() => onSelectMode('studio')}
          >
            <SparklesIcon size={12} />
            <span>Vector</span>
          </button>
        </div>
      </div>

      {/* Live Physics & Motion Controls (applies across VRM 3D, 2.5D Art, and Vector) */}
      <div className="kv-section">
        <div className="kv-section-head">
          <span className="kv-label">Motion &amp; Physics</span>
          <button
            type="button"
            className={`kv-pill-toggle ${grooveMode ? 'on' : ''}`}
            onClick={() => onChangeTuning({ grooveMode: !grooveMode })}
            title="Toggle continuous rhythmic idol sway (G)"
          >
            <SparklesIcon size={11} />
            <span>{grooveMode ? 'Groove On' : 'Groove (G)'}</span>
          </button>
        </div>
        <div className="kv-chip-row">
          {MOTION_BUTTONS.map((m) => (
            <button
              key={m.id}
              type="button"
              className="kv-chip-btn"
              onClick={() => onTriggerMotion(m.id)}
              title={`Trigger ${m.label} physics gesture (${m.hotkey})`}
            >
              <span>
                [{m.hotkey}] {m.label}
              </span>
            </button>
          ))}
        </div>
        <div className="kv-card kv-stack">
          <div className="kv-grid-2">
            <label className="kv-slider">
              <span className="kv-slider-top">
                <span>Hair &amp; Spring</span>
                <span className="mono">{Math.round(physicsStrength * 100)}%</span>
              </span>
              <input
                type="range"
                className="kv-range"
                min="0"
                max="2"
                step="0.05"
                value={physicsStrength}
                onChange={(e) => onChangeTuning({ physicsStrength: parseFloat(e.target.value) })}
              />
            </label>
            <label className="kv-slider">
              <span className="kv-slider-top">
                <span>Hair Breeze</span>
                <span className="mono">{Math.round(windStrength * 100)}%</span>
              </span>
              <input
                type="range"
                className="kv-range"
                min="0"
                max="1"
                step="0.05"
                value={windStrength}
                onChange={(e) => onChangeTuning({ windStrength: parseFloat(e.target.value) })}
              />
            </label>
          </div>
          <label className="kv-slider">
            <span className="kv-slider-top">
              <span>Idle Liveliness</span>
              <span className="mono">{Math.round(idleMotion * 100)}%</span>
            </span>
            <input
              type="range"
              className="kv-range"
              min="0"
              max="2"
              step="0.05"
              value={idleMotion}
              onChange={(e) => onChangeTuning({ idleMotion: parseFloat(e.target.value) })}
            />
          </label>
          <div className="kv-check-row">
            <label className="kv-check">
              <input
                type="checkbox"
                checked={trackingTuning.bodyTracking ?? true}
                onChange={(e) => onChangeTuning({ bodyTracking: e.target.checked })}
              />
              <span>Arms &amp; Hands</span>
            </label>
            <label className="kv-check">
              <input
                type="checkbox"
                checked={cursorFollow}
                onChange={(e) => onChangeTuning({ cursorFollow: e.target.checked })}
              />
              <span>Follow Cursor</span>
            </label>
            <label className="kv-check">
              <input
                type="checkbox"
                checked={trackingTuning.idleBreathing}
                onChange={(e) => onChangeTuning({ idleBreathing: e.target.checked })}
              />
              <span>Breathing</span>
            </label>
            <label className="kv-check">
              <input
                type="checkbox"
                checked={trackingTuning.autoBlink}
                onChange={(e) => onChangeTuning({ autoBlink: e.target.checked })}
              />
              <span>Auto-Blink</span>
            </label>
          </div>
        </div>
      </div>

      {/* VTUBE STUDIO / LIVE2D CUBISM (.model3.json + .moc3 + .vtube.json) */}
      {avatarMode === 'live2d' && (
        <>
          <div className="kv-card kv-stack">
            <div className="kv-section-head">
              <span className="kv-label">VTube Studio · Live2D Cubism</span>
              <span className={`kv-tag ${live2dError ? 'warn' : live2dModelName ? 'ok' : ''}`}>
                {live2dLoadingLabel
                  ? 'Loading'
                  : live2dError
                    ? 'Error'
                    : live2dModelName
                      ? live2dPersisted
                        ? 'Saved'
                        : 'Live2D Active'
                      : 'Idle'}
              </span>
            </div>
            <p className="kv-hint">
              {live2dLoadingLabel ??
                (live2dModelName
                  ? `${live2dModelName}${live2dPhysicsCount > 0 ? ` · ${live2dPhysicsCount} physics chains` : ''}`
                  : 'Drop any VTube Studio .zip or model folder (.model3.json + .moc3) onto the stage.')}
            </p>
            <div className="kv-btn-row">
              <button
                type="button"
                className="kv-btn primary flex-1"
                onClick={onBrowseLive2dZip}
                title="Import any VTube Studio / Booth / Nizima .zip archive"
              >
                <UploadIcon size={13} />
                <span>{live2dPersisted ? 'Swap .zip' : 'Load VTube .zip'}</span>
              </button>
              <button
                type="button"
                className="kv-btn"
                onClick={onBrowseLive2dFolder}
                title="Select an unzipped VTube Studio character folder"
              >
                <span>Folder</span>
              </button>
              {live2dPersisted && (
                <button type="button" className="kv-btn" onClick={onResetLive2d}>
                  Reset
                </button>
              )}
            </div>
            <div className="kv-btn-row">
              <input
                type="url"
                className="kv-input flex-1"
                placeholder="https://…/Model.model3.json"
                aria-label="Live2D model3.json URL"
                value={customModel3Url}
                onChange={(e) => setCustomModel3Url(e.target.value)}
              />
              <button
                type="button"
                className="kv-btn"
                disabled={!customModel3Url.trim()}
                onClick={() => {
                  const trimmed = customModel3Url.trim();
                  if (!trimmed) return;
                  onLoadLive2dUrl(trimmed);
                }}
              >
                Load URL
              </button>
            </div>
            {live2dError && <p className="kv-error-text">{live2dError}</p>}
          </div>

          {(localModelsConnected || localModels.length > 0) && (
            <div className="kv-card kv-stack">
              <div className="kv-section-head">
                <span className="kv-label">
                  Local Models Folder ({localModels.length})
                </span>
                {onRefreshLocalModels && (
                  <button
                    type="button"
                    className="kv-chip-btn"
                    disabled={localModelsLoading}
                    onClick={onRefreshLocalModels}
                  >
                    {localModelsLoading ? 'Scanning…' : 'Refresh'}
                  </button>
                )}
              </div>
              {localModels.length === 0 ? (
                <p className="kv-hint">
                  Drop Live2D .zip / folders or .vrm files into <code>~/Models</code> (or <code>KAGEVOX_MODELS_DIR</code>) for 1-click loading.
                </p>
              ) : (
                <div className="kv-stack">
                  {localModels.map((entry) => {
                    const sizeMb = (entry.sizeBytes / (1024 * 1024)).toFixed(1);
                    const isRar = entry.kind === 'rar-needs-extract';
                    return (
                      <div key={entry.id} className="kv-catalog-item">
                        <div className="kv-catalog-meta">
                          <span className="kv-model-name">{entry.name}</span>
                          <span className="kv-model-desc">
                            {entry.kind === 'vrm'
                              ? `3D VRM · ${sizeMb} MB`
                              : isRar
                                ? `RAR · Extract folder to load · ${sizeMb} MB`
                                : `Live2D · ${sizeMb} MB`}
                          </span>
                        </div>
                        <button
                          type="button"
                          className={`kv-chip-btn ${isRar ? '' : 'on'}`}
                          disabled={isRar || !onLoadLocalModel}
                          onClick={() => onLoadLocalModel?.(entry)}
                        >
                          {isRar ? 'Extract' : 'Load'}
                        </button>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}

          {live2dExpressions.length > 0 && (
            <div className="kv-section">
              <div className="kv-section-head">
                <span className="kv-label">
                  Model Expressions ({live2dExpressions.length})
                </span>
                {activeLive2dExpressionId && (
                  <button
                    type="button"
                    className="kv-chip-btn"
                    onClick={() => onSelectLive2dExpression(null)}
                  >
                    Neutral
                  </button>
                )}
              </div>
              <div className="kv-chip-row">
                {live2dExpressions.map((exp) => (
                  <button
                    key={exp.id}
                    type="button"
                    className={`kv-chip-btn ${activeLive2dExpressionId === exp.id ? 'on' : ''}`}
                    onClick={() => onSelectLive2dExpression(exp.id)}
                  >
                    {exp.name}
                  </button>
                ))}
              </div>
            </div>
          )}

          <div className="kv-section">
            <span className="kv-label">
              Built-In Live2D Cubism Rigs ({BUILTIN_LIVE2D_MODELS.length})
            </span>
            <div className="kv-model-grid cols-2">
              {BUILTIN_LIVE2D_MODELS.map((model) => (
                <button
                  key={model.id}
                  type="button"
                  className={`kv-model-card ${activeLive2dId === model.id ? 'active' : ''}`}
                  onClick={() => onSelectBuiltInLive2d(model)}
                  title={`${model.name} (${model.license} · ${model.sizeLabel})`}
                >
                  <div className="kv-model-top">
                    <span className="kv-model-name">{model.name}</span>
                    <span className="kv-tag mono">Live2D</span>
                  </div>
                  <span className="kv-model-desc">
                    {model.archetype} · {model.sizeLabel}
                  </span>
                </button>
              ))}
            </div>
          </div>
        </>
      )}

      {/* REAL 3D VRM AVATAR LIBRARY & UPLOAD */}
      {avatarMode === 'vrm' && (
        <>
          <div className="kv-card">
            <div className="kv-section-head">
              <span className="kv-label">3D VRM Model (0.x &amp; 1.0)</span>
              <span className={`kv-tag ${vrmError ? 'warn' : vrmModelName ? 'ok' : ''}`}>
                {vrmLoadingLabel
                  ? 'Loading'
                  : vrmError
                    ? 'Fallback'
                    : vrmModelName
                      ? vrmPersisted
                        ? 'Saved'
                        : '3D Active'
                      : 'Idle'}
              </span>
            </div>
            <p className="kv-hint">
              {vrmLoadingLabel ??
                vrmModelName ??
                'Drop any .vrm model onto the stage or choose a built-in CC0 3D avatar below.'}
            </p>
            <div className="kv-btn-row">
              <button type="button" className="kv-btn primary flex-1" onClick={onBrowseVrm}>
                <UploadIcon size={13} />
                <span>{vrmPersisted ? 'Replace .vrm' : 'Load Custom .vrm'}</span>
              </button>
              <button
                type="button"
                className={`kv-btn ${vrmStyleEnabled ? 'active' : ''}`}
                onClick={() => onToggleVrmStyle(!vrmStyleEnabled)}
                title="Toggle character cosplay colors on built-in 3D VRM"
              >
                {vrmStyleEnabled ? 'Cosplay' : 'Original'}
              </button>
              {vrmPersisted && (
                <button type="button" className="kv-btn" onClick={onResetVrm}>
                  Reset
                </button>
              )}
            </div>
            {vrmError && <p className="kv-error-text">{vrmError}</p>}
          </div>

          <div className="kv-section">
            <span className="kv-label">Built-In 3D VRM Rigs ({BUILTIN_VRM_MODELS.length})</span>
            <div className="kv-model-grid cols-2">
              {BUILTIN_VRM_MODELS.map((model) => (
                <button
                  key={model.id}
                  type="button"
                  className={`kv-model-card ${activeVrmId === model.id ? 'active' : ''}`}
                  onClick={() => onSelectBuiltInVrm(model)}
                  title={`${model.name} (${model.license} · ${model.sizeLabel})`}
                >
                  <div className="kv-model-top">
                    <span className="kv-model-name">{model.name}</span>
                    <span className="kv-tag mono">{model.license}</span>
                  </div>
                  <span className="kv-model-desc">
                    {model.hairSilhouette} · {model.sizeLabel}
                  </span>
                </button>
              ))}
            </div>
          </div>
        </>
      )}

      {/* Illustrated Anime 2.5D / PNGTuber */}
      {avatarMode === 'png' && (
        <>
          {onLoadBuiltInPortrait && (
            <div className="kv-section">
              <span className="kv-label">
                Illustrated Portraits ({ILLUSTRATED_PORTRAITS.length})
              </span>
              <div className="kv-portrait-mini-grid">
                {ILLUSTRATED_PORTRAITS.map((persona) => (
                  <button
                    key={persona.id}
                    type="button"
                    className={`kv-portrait-mini ${pngConfig.name === persona.name ? 'active' : ''}`}
                    onClick={() => onLoadBuiltInPortrait(persona)}
                    title={persona.name}
                  >
                    <img src={persona.portraitUrl} alt={persona.shortName} loading="lazy" />
                  </button>
                ))}
              </div>
            </div>
          )}

          <div className="kv-card">
            <div className="kv-section-head">
              <span className="kv-label">Sprite Slots</span>
              <span className="kv-tag">{pngHasIdle ? pngConfig.name || 'Custom' : 'Empty'}</span>
            </div>
            {(
              [
                ['idle', 'Idle Base', pngHasIdle],
                ['talking', 'Talking', pngHasTalking],
                ['blinking', 'Blink', pngHasBlinking],
              ] as const
            ).map(([slot, label, has]) => (
              <div key={slot} className="kv-slot-row">
                <span className="kv-slot-name">
                  {label}{' '}
                  <small>{has ? '· Ready' : slot === 'idle' ? '· Base' : '· Optional'}</small>
                </span>
                <div className="kv-chip-row">
                  <button
                    type="button"
                    className="kv-chip-btn"
                    disabled={slot !== 'idle' && !pngHasIdle}
                    onClick={() => onBrowsePngSlot(slot)}
                  >
                    {has ? 'Swap' : 'Upload'}
                  </button>
                  {has && (
                    <button
                      type="button"
                      className="kv-chip-btn danger"
                      aria-label={`Clear ${label}`}
                      onClick={() => onClearPngSlot(slot)}
                    >
                      <TrashIcon size={11} />
                    </button>
                  )}
                </div>
              </div>
            ))}
            {pngError && <p className="kv-error-text">{pngError}</p>}

            <div className="kv-grid-2">
              <label className="kv-slider">
                <span className="kv-slider-top">
                  <span>Bounce</span>
                  <span className="mono">{Math.round(pngConfig.bounceStrength * 100)}%</span>
                </span>
                <input
                  type="range"
                  className="kv-range"
                  min="0"
                  max="1.5"
                  step="0.05"
                  value={pngConfig.bounceStrength}
                  onChange={(e) =>
                    onChangePngConfig({ bounceStrength: parseFloat(e.target.value) })
                  }
                />
              </label>
              <label className="kv-slider">
                <span className="kv-slider-top">
                  <span>Parallax</span>
                  <span className="mono">{Math.round(pngConfig.parallaxStrength * 100)}%</span>
                </span>
                <input
                  type="range"
                  className="kv-range"
                  min="0"
                  max="1.5"
                  step="0.05"
                  value={pngConfig.parallaxStrength}
                  onChange={(e) =>
                    onChangePngConfig({ parallaxStrength: parseFloat(e.target.value) })
                  }
                />
              </label>
            </div>
            <label className="kv-slider">
              <span className="kv-slider-top">
                <span>Talk Threshold</span>
                <span className="mono">{Math.round(pngConfig.talkThreshold * 100)}%</span>
              </span>
              <input
                type="range"
                className="kv-range"
                min="0.04"
                max="0.6"
                step="0.02"
                value={pngConfig.talkThreshold}
                onChange={(e) => onChangePngConfig({ talkThreshold: parseFloat(e.target.value) })}
              />
            </label>
          </div>
        </>
      )}

      {/* Procedural Vector Rig Customizer */}
      {avatarMode === 'studio' && (
        <div className="kv-card">
          <span className="kv-label">Procedural Rig Presets</span>
          <div className="kv-chip-row">
            {STUDIO_PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                className={`kv-chip-btn ${appearance.presetId === p.id ? 'on' : ''}`}
                onClick={() => onChangeAppearance(AVATAR_PRESETS[p.id])}
              >
                {p.label}
              </button>
            ))}
          </div>

          <span className="kv-label">Style</span>
          <div className="kv-chip-row">
            {HAIR_STYLES.map((h) => (
              <button
                key={h.id}
                type="button"
                className={`kv-chip-btn ${appearance.hairStyle === h.id ? 'on' : ''}`}
                onClick={() =>
                  onChangeAppearance({ ...appearance, presetId: 'custom', hairStyle: h.id })
                }
              >
                {h.label}
              </button>
            ))}
          </div>
          <div className="kv-chip-row">
            {EYE_STYLES.map((eye) => (
              <button
                key={eye.id}
                type="button"
                className={`kv-chip-btn ${appearance.eyeStyle === eye.id ? 'on' : ''}`}
                onClick={() =>
                  onChangeAppearance({ ...appearance, presetId: 'custom', eyeStyle: eye.id })
                }
              >
                {eye.label}
              </button>
            ))}
            {OUTFIT_STYLES.map((o) => (
              <button
                key={o.id}
                type="button"
                className={`kv-chip-btn ${appearance.outfitStyle === o.id ? 'on' : ''}`}
                onClick={() =>
                  onChangeAppearance({ ...appearance, presetId: 'custom', outfitStyle: o.id })
                }
              >
                {o.label}
              </button>
            ))}
          </div>
          <div className="kv-chip-row">
            {ACCESSORIES.map((acc) => (
              <button
                key={acc.id}
                type="button"
                className={`kv-chip-btn ${appearance.accessory === acc.id ? 'on' : ''}`}
                onClick={() =>
                  onChangeAppearance({ ...appearance, presetId: 'custom', accessory: acc.id })
                }
              >
                {acc.label}
              </button>
            ))}
          </div>

          <div className="kv-color-grid">
            <label className="kv-color-cell">
              <input
                type="color"
                value={appearance.hairColor}
                onChange={(e) => {
                  const hex = e.target.value;
                  onChangeAppearance({
                    ...appearance,
                    presetId: 'custom',
                    hairColor: hex,
                    hairDark: shadeHex(hex, -0.26),
                    hairLight: shadeHex(hex, 0.34),
                  });
                }}
              />
              <span>Hair</span>
            </label>
            <label className="kv-color-cell">
              <input
                type="color"
                value={appearance.eyeColor}
                onChange={(e) => {
                  const hex = e.target.value;
                  onChangeAppearance({
                    ...appearance,
                    presetId: 'custom',
                    eyeColor: hex,
                    eyeDark: shadeHex(hex, -0.35),
                  });
                }}
              />
              <span>Eyes</span>
            </label>
            <label className="kv-color-cell">
              <input
                type="color"
                value={appearance.skinColor}
                onChange={(e) => {
                  const hex = e.target.value;
                  onChangeAppearance({
                    ...appearance,
                    presetId: 'custom',
                    skinColor: hex,
                    skinShade: shadeHex(hex, -0.1),
                  });
                }}
              />
              <span>Skin</span>
            </label>
            <label className="kv-color-cell">
              <input
                type="color"
                value={appearance.outfitColor}
                onChange={(e) =>
                  onChangeAppearance({
                    ...appearance,
                    presetId: 'custom',
                    outfitColor: e.target.value,
                  })
                }
              />
              <span>Outfit</span>
            </label>
          </div>
        </div>
      )}
    </div>
  );
}
