import { VOICE_PRESETS } from '../audio/dspCore';
import { CHARACTER_PERSONAS, type CharacterPersona } from '../studio/characterPersonas';
import {
  BUILTIN_LIVE2D_MODELS,
  type BuiltInLive2DModel,
  type LoadedLive2DExpression,
} from '../studio/live2dCatalog';
import type { AvatarMode, MotionPresetId, PngAvatarConfig, TrackingTuning } from '../types';
import { CubeIcon, LinkIcon, SparklesIcon, UnlinkIcon, UploadIcon, UserIcon } from './Icons';

interface PersonasPanelProps {
  activePersonaId: string | null;
  activeLive2dId: string | null;
  live2dModelName: string | null;
  live2dExpressions: LoadedLive2DExpression[];
  activeLive2dExpressionId: string | null;
  avatarMode: AvatarMode;
  vrmLoadingLabel: string | null;
  live2dLoadingLabel?: string | null;
  linkAvatarAndVoice: boolean;
  pngConfig: PngAvatarConfig;
  trackingTuning: TrackingTuning;
  onSelectAvatarMode: (mode: AvatarMode) => void;
  onToggleLink: (linked: boolean) => void;
  onSelectPersona: (persona: CharacterPersona) => void;
  onSelectBuiltInLive2d: (model: BuiltInLive2DModel) => void;
  onSelectLive2dExpression: (id: string | null) => void;
  onChangePngConfig: (patch: Partial<PngAvatarConfig>) => void;
  onChangeTuning: (patch: Partial<TrackingTuning>) => void;
  onTriggerMotion: (preset: MotionPresetId) => void;
  onBrowseLive2dZip: () => void;
  onBrowseLive2dFolder: () => void;
  onBrowseVrm: () => void;
  onBrowsePng: () => void;
}

const QUICK_MOTIONS: { id: MotionPresetId; label: string }[] = [
  { id: 'wave', label: 'Wave' },
  { id: 'nod', label: 'Nod' },
  { id: 'bounce', label: 'Bounce' },
  { id: 'tilt', label: 'Tilt' },
];

export function PersonasPanel({
  activePersonaId,
  activeLive2dId,
  live2dModelName,
  live2dExpressions,
  activeLive2dExpressionId,
  avatarMode,
  vrmLoadingLabel,
  live2dLoadingLabel,
  linkAvatarAndVoice,
  pngConfig,
  trackingTuning,
  onSelectAvatarMode,
  onToggleLink,
  onSelectPersona,
  onSelectBuiltInLive2d,
  onSelectLive2dExpression,
  onChangePngConfig,
  onChangeTuning,
  onTriggerMotion,
  onBrowseLive2dZip,
  onBrowseLive2dFolder,
  onBrowseVrm,
  onBrowsePng,
}: PersonasPanelProps) {
  const animePersonas = CHARACTER_PERSONAS.filter((p) => p.group === 'anime');
  const activePersona =
    CHARACTER_PERSONAS.find((p) => p.id === activePersonaId) ?? animePersonas[0]!;
  const activeLive2d = BUILTIN_LIVE2D_MODELS.find((m) => m.id === activeLive2dId);
  const activeDsp = VOICE_PRESETS.find((p) => p.id === activePersona.dspPresetId);
  const physicsStrength = trackingTuning.physicsStrength ?? 1.25;
  const windStrength = trackingTuning.windStrength ?? 0.35;
  const grooveMode = trackingTuning.grooveMode ?? false;

  return (
    <div className="kv-panel">
      {/* Quick Render Engine Switch */}
      <div className="kv-section">
        <span className="kv-label">Avatar Rig</span>
        <div className="kv-seg subtle" role="group" aria-label="Stage render mode">
          <button
            type="button"
            className={`kv-seg-btn ${avatarMode === 'png' ? 'active' : ''}`}
            onClick={() => onSelectAvatarMode('png')}
            title="Illustrated 2.5D Anime Character Rig"
          >
            <UserIcon size={11} />
            <span>2.5D Art</span>
          </button>
          <button
            type="button"
            className={`kv-seg-btn ${avatarMode === 'live2d' ? 'active' : ''}`}
            onClick={() => onSelectAvatarMode('live2d')}
            title="VTube Studio / Live2D Cubism (.model3.json + .moc3)"
          >
            <SparklesIcon size={11} />
            <span>Live2D</span>
          </button>
          <button
            type="button"
            className={`kv-seg-btn ${avatarMode === 'vrm' ? 'active' : ''}`}
            onClick={() => onSelectAvatarMode('vrm')}
            title="3D VRM Avatar (.vrm)"
          >
            <CubeIcon size={11} />
            <span>3D VRM</span>
          </button>
          <button
            type="button"
            className={`kv-seg-btn ${avatarMode === 'studio' ? 'active' : ''}`}
            onClick={() => onSelectAvatarMode('studio')}
            title="Procedural 60fps Vector Rig"
          >
            <SparklesIcon size={11} />
            <span>Vector</span>
          </button>
        </div>
      </div>

      {/* ANIME CAST: Real Illustrated Character Art + Paired Voice */}
      <div className="kv-section">
        <div className="kv-section-head">
          <span className="kv-label">Anime Cast ({animePersonas.length})</span>
          <button
            type="button"
            className={`kv-pill-toggle ${linkAvatarAndVoice ? 'on' : ''}`}
            onClick={() => onToggleLink(!linkAvatarAndVoice)}
            title="Auto-sync paired Voice Changer model when switching characters"
          >
            {linkAvatarAndVoice ? <LinkIcon size={11} /> : <UnlinkIcon size={11} />}
            <span>{linkAvatarAndVoice ? 'Voice Linked' : 'Unlinked'}</span>
          </button>
        </div>

        <div className="kv-cast-grid" role="listbox" aria-label="Anime VTuber characters">
          {animePersonas.map((persona) => {
            const isActive = avatarMode === 'png' && activePersonaId === persona.id;
            return (
              <button
                key={persona.id}
                type="button"
                role="option"
                aria-selected={isActive}
                className={`kv-cast-tile ${isActive ? 'active' : ''}`}
                style={{ '--char-accent': persona.accentHex } as React.CSSProperties}
                onClick={() => onSelectPersona(persona)}
                title={`${persona.name} (${persona.series}) — Illustrated 2.5D Rig + paired voice`}
              >
                <div className="kv-cast-portrait">
                  {persona.portraitUrl && (
                    <img src={persona.portraitUrl} alt={persona.name} loading="lazy" />
                  )}
                  <span className="kv-cast-pitch mono">2.5D</span>
                </div>
                <div className="kv-cast-caption">
                  <span className="kv-cast-name">{persona.shortName}</span>
                  <span className="kv-cast-series">{persona.series}</span>
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* VTUBE STUDIO / LIVE2D CUBISM RIGS */}
      <div className="kv-section">
        <div className="kv-section-head">
          <span className="kv-label">
            VTube Studio · Live2D ({BUILTIN_LIVE2D_MODELS.length})
          </span>
          <span className="kv-tag mono">.moc3</span>
        </div>
        <div className="kv-model-grid cols-2">
          {BUILTIN_LIVE2D_MODELS.map((model) => {
            const isLive2dSelected = avatarMode === 'live2d' && activeLive2dId === model.id;
            return (
              <button
                key={model.id}
                type="button"
                className={`kv-model-card ${isLive2dSelected ? 'active' : ''}`}
                onClick={() => onSelectBuiltInLive2d(model)}
                title={`${model.name} — ${model.archetype} (${model.sizeLabel})`}
              >
                <div className="kv-model-top">
                  <span className="kv-model-name">{model.name}</span>
                  {model.expressionCount > 0 && (
                    <span className="kv-tag mono">{model.expressionCount} exp</span>
                  )}
                </div>
                <span className="kv-model-desc">{model.archetype}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Active Live2D Expressions (shown automatically when a Live2D model has .exp3.json expressions) */}
      {avatarMode === 'live2d' && live2dExpressions.length > 0 && (
        <div className="kv-section">
          <div className="kv-section-head">
            <span className="kv-label">Live2D Expressions ({live2dExpressions.length})</span>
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

      {/* Selected Character / Model Summary */}
      <div
        className="kv-active-card"
        style={{ '--char-accent': activePersona.accentHex } as React.CSSProperties}
      >
        <div className="kv-active-row">
          <div className="kv-active-info">
            <span className="kv-active-name">
              {avatarMode === 'live2d'
                ? live2dModelName ?? activeLive2d?.name ?? 'Live2D Model'
                : activePersona.name}
            </span>
            <span className="kv-active-sub">
              {avatarMode === 'live2d'
                ? `${activeLive2d?.physicsLabel ?? 'Custom VTube Studio Rig'} · Live2D Cubism`
                : `${activePersona.series} · ${
                    avatarMode === 'png'
                      ? '2.5D Anime Rig'
                      : avatarMode === 'vrm'
                        ? '3D VRM Rig'
                        : 'Vector Rig'
                  }`}
            </span>
          </div>
          <span className="kv-tag mono">
            {activeDsp?.badge ?? `${activePersona.recommendedPitch} st`}
          </span>
        </div>
        <p className="kv-active-tagline">
          {live2dLoadingLabel ??
            vrmLoadingLabel ??
            (avatarMode === 'live2d' && activeLive2d
              ? `${activeLive2d.archetype} · synced to Voice Changer lip-sync & gaze`
              : activePersona.tagline)}
        </p>
      </div>

      {/* Quick Bring-Your-Own Model Actions */}
      <div className="kv-section">
        <span className="kv-label">Import Custom Model (or Drop on Stage)</span>
        <div className="kv-grid-2">
          <button
            type="button"
            className="kv-btn primary"
            onClick={onBrowseLive2dZip}
            title="Import any VTube Studio / Live2D Cubism .zip archive"
          >
            <SparklesIcon size={13} />
            <span>VTube .zip</span>
          </button>
          <button
            type="button"
            className="kv-btn"
            onClick={onBrowseLive2dFolder}
            title="Select an unzipped VTube Studio character folder"
          >
            <UploadIcon size={13} />
            <span>VTube Folder</span>
          </button>
          <button type="button" className="kv-btn" onClick={onBrowseVrm}>
            <CubeIcon size={13} />
            <span>3D .VRM</span>
          </button>
          <button type="button" className="kv-btn" onClick={onBrowsePng}>
            <UserIcon size={13} />
            <span>2D PNG / WebP</span>
          </button>
        </div>
      </div>

      {/* Quick Motion Emotes & Spring Physics */}
      <div className="kv-section">
        <div className="kv-section-head">
          <span className="kv-label">Live Motion &amp; Physics</span>
          <button
            type="button"
            className={`kv-pill-toggle ${grooveMode ? 'on' : ''}`}
            onClick={() => onChangeTuning({ grooveMode: !grooveMode })}
            title="Continuous rhythmic idol sway (G)"
          >
            <SparklesIcon size={11} />
            <span>{grooveMode ? 'Grooving' : 'Groove'}</span>
          </button>
        </div>
        <div className="kv-chip-row">
          {QUICK_MOTIONS.map((m) => (
            <button
              key={m.id}
              type="button"
              className="kv-chip-btn"
              onClick={() => onTriggerMotion(m.id)}
            >
              {m.label}
            </button>
          ))}
        </div>
        <div className="kv-card kv-grid-2">
          <label className="kv-slider">
            <span className="kv-slider-top">
              <span>Physics</span>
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
              <span>Breeze</span>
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
      </div>

      {/* 2.5D Live Motion Tuning */}
      {avatarMode === 'png' && (
        <div className="kv-section">
          <span className="kv-label">2.5D Deformer</span>
          <div className="kv-card kv-grid-2">
            <label className="kv-slider">
              <span className="kv-slider-top">
                <span>Talk Bounce</span>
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
                <span>Head Parallax</span>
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
        </div>
      )}
    </div>
  );
}
