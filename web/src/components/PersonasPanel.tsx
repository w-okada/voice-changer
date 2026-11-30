import { VOICE_PRESETS } from '../audio/dspCore';
import { CHARACTER_PERSONAS, type CharacterPersona } from '../studio/characterPersonas';
import type { AvatarMode, MotionPresetId, PngAvatarConfig, TrackingTuning } from '../types';
import { CubeIcon, LinkIcon, SparklesIcon, UnlinkIcon, UploadIcon, UserIcon } from './Icons';

interface PersonasPanelProps {
  activePersonaId: string | null;
  avatarMode: AvatarMode;
  vrmStyleEnabled: boolean;
  vrmLoadingLabel: string | null;
  linkAvatarAndVoice: boolean;
  pngConfig: PngAvatarConfig;
  trackingTuning: TrackingTuning;
  onSelectAvatarMode: (mode: AvatarMode) => void;
  onToggleVrmStyle: (enabled: boolean) => void;
  onToggleLink: (linked: boolean) => void;
  onSelectPersona: (persona: CharacterPersona) => void;
  onChangePngConfig: (patch: Partial<PngAvatarConfig>) => void;
  onChangeTuning: (patch: Partial<TrackingTuning>) => void;
  onTriggerMotion: (preset: MotionPresetId) => void;
  onBrowseVrm: () => void;
  onBrowsePng: () => void;
  onBrowseLive2dZip?: () => void;
  live2dLoadingLabel?: string | null;
}

const QUICK_MOTIONS: { id: MotionPresetId; label: string }[] = [
  { id: 'wave', label: 'Wave' },
  { id: 'nod', label: 'Nod' },
  { id: 'bounce', label: 'Bounce' },
  { id: 'tilt', label: 'Tilt' },
];

export function PersonasPanel({
  activePersonaId,
  avatarMode,
  vrmStyleEnabled,
  vrmLoadingLabel,
  linkAvatarAndVoice,
  pngConfig,
  trackingTuning,
  onSelectAvatarMode,
  onToggleVrmStyle,
  onToggleLink,
  onSelectPersona,
  onChangePngConfig,
  onChangeTuning,
  onTriggerMotion,
  onBrowseVrm,
  onBrowsePng,
  onBrowseLive2dZip,
  live2dLoadingLabel,
}: PersonasPanelProps) {
  const animePersonas = CHARACTER_PERSONAS.filter((p) => p.group === 'anime');
  const activePersona =
    CHARACTER_PERSONAS.find((p) => p.id === activePersonaId) ?? animePersonas[0]!;
  const activeDsp = VOICE_PRESETS.find((p) => p.id === activePersona.dspPresetId);
  const physicsStrength = trackingTuning.physicsStrength ?? 1.25;
  const windStrength = trackingTuning.windStrength ?? 0.35;
  const grooveMode = trackingTuning.grooveMode ?? false;

  return (
    <div className="kv-panel">
      {/* Quick 3D VRM vs 2.5D vs Vector Engine Switch */}
      <div className="kv-section">
        <div className="kv-section-head">
          <span className="kv-label">Avatar Rig</span>
          {avatarMode === 'vrm' && (
            <button
              type="button"
              className={`kv-pill-toggle ${vrmStyleEnabled ? 'on' : ''}`}
              onClick={() => onToggleVrmStyle(!vrmStyleEnabled)}
              title="Toggle character hair/eye/outfit cosplay styling on 3D VRM"
            >
              <SparklesIcon size={11} />
              <span>{vrmStyleEnabled ? 'Cosplay Tint' : 'Raw VRM'}</span>
            </button>
          )}
        </div>
        <div className="kv-seg subtle" role="group" aria-label="Stage render mode">
          <button
            type="button"
            className={`kv-seg-btn ${avatarMode === 'live2d' ? 'active' : ''}`}
            onClick={() => onSelectAvatarMode('live2d')}
            title="VTube Studio / Live2D Cubism (.model3.json + .moc3)"
          >
            <SparklesIcon size={12} />
            <span>Live2D</span>
          </button>
          <button
            type="button"
            className={`kv-seg-btn ${avatarMode === 'vrm' ? 'active' : ''}`}
            onClick={() => onSelectAvatarMode('vrm')}
          >
            <CubeIcon size={12} />
            <span>3D VRM</span>
          </button>
          <button
            type="button"
            className={`kv-seg-btn ${avatarMode === 'png' ? 'active' : ''}`}
            onClick={() => onSelectAvatarMode('png')}
          >
            <UserIcon size={12} />
            <span>2.5D Art</span>
          </button>
          <button
            type="button"
            className={`kv-seg-btn ${avatarMode === 'studio' ? 'active' : ''}`}
            onClick={() => onSelectAvatarMode('studio')}
          >
            <SparklesIcon size={12} />
            <span>Vector</span>
          </button>
        </div>
      </div>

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
            const isActive = activePersonaId === persona.id;
            return (
              <button
                key={persona.id}
                type="button"
                role="option"
                aria-selected={isActive}
                className={`kv-cast-tile ${isActive ? 'active' : ''}`}
                style={{ '--char-accent': persona.accentHex } as React.CSSProperties}
                onClick={() => onSelectPersona(persona)}
                title={`${persona.name} (${persona.series}) — 3D VRM Rig + paired voice`}
              >
                <div className="kv-cast-portrait">
                  {persona.portraitUrl && (
                    <img src={persona.portraitUrl} alt={persona.name} loading="lazy" />
                  )}
                  <span className="kv-cast-pitch mono">
                    {avatarMode === 'live2d'
                      ? 'L2D'
                      : avatarMode === 'vrm'
                        ? '3D'
                        : avatarMode === 'png'
                          ? '2.5D'
                          : '2D'}
                  </span>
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

      {/* Selected Character Summary */}
      <div
        className="kv-active-card"
        style={{ '--char-accent': activePersona.accentHex } as React.CSSProperties}
      >
        <div className="kv-active-row">
          <div className="kv-active-info">
            <span className="kv-active-name">{activePersona.name}</span>
            <span className="kv-active-sub">
              {activePersona.series} ·{' '}
              {avatarMode === 'live2d'
                ? 'VTube Live2D Rig'
                : avatarMode === 'vrm'
                  ? '3D VRM Rig'
                  : avatarMode === 'png'
                    ? '2.5D Physics Rig'
                    : 'Vector Physics Rig'}
            </span>
          </div>
          <span className="kv-tag mono">
            {activeDsp?.badge ?? `${activePersona.recommendedPitch} st`}
          </span>
        </div>
        <p className="kv-active-tagline">
          {live2dLoadingLabel ?? vrmLoadingLabel ?? activePersona.tagline}
        </p>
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

      {/* 2.5D Live Motion Tuning (only when user switches to 2.5D Art mode) */}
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

      {/* Quick Bring-Your-Own Model Actions */}
      <div className="kv-section">
        <span className="kv-label">Bring Your Own Model</span>
        <div className="kv-btn-row">
          {onBrowseLive2dZip && (
            <button
              type="button"
              className="kv-btn flex-1"
              onClick={onBrowseLive2dZip}
              title="Import any VTube Studio / Live2D Cubism .zip archive"
            >
              <SparklesIcon size={13} />
              <span>VTube .zip</span>
            </button>
          )}
          <button type="button" className="kv-btn flex-1" onClick={onBrowseVrm}>
            <CubeIcon size={13} />
            <span>.VRM 3D</span>
          </button>
          <button type="button" className="kv-btn" onClick={onBrowsePng}>
            <UploadIcon size={13} />
            <span>PNG</span>
          </button>
        </div>
      </div>
    </div>
  );
}
