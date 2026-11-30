import { VOICE_PRESETS } from '../audio/dspCore';
import { CHARACTER_PERSONAS, type CharacterPersona } from '../studio/characterPersonas';
import type { AvatarMode, PngAvatarConfig } from '../types';
import { CubeIcon, LinkIcon, SparklesIcon, UnlinkIcon, UploadIcon, UserIcon } from './Icons';

interface PersonasPanelProps {
  activePersonaId: string | null;
  avatarMode: AvatarMode;
  vrmStyleEnabled: boolean;
  vrmLoadingLabel: string | null;
  linkAvatarAndVoice: boolean;
  pngConfig: PngAvatarConfig;
  onSelectAvatarMode: (mode: AvatarMode) => void;
  onToggleVrmStyle: (enabled: boolean) => void;
  onToggleLink: (linked: boolean) => void;
  onSelectPersona: (persona: CharacterPersona) => void;
  onChangePngConfig: (patch: Partial<PngAvatarConfig>) => void;
  onBrowseVrm: () => void;
  onBrowsePng: () => void;
}

export function PersonasPanel({
  activePersonaId,
  avatarMode,
  vrmStyleEnabled,
  vrmLoadingLabel,
  linkAvatarAndVoice,
  pngConfig,
  onSelectAvatarMode,
  onToggleVrmStyle,
  onToggleLink,
  onSelectPersona,
  onChangePngConfig,
  onBrowseVrm,
  onBrowsePng,
}: PersonasPanelProps) {
  const animePersonas = CHARACTER_PERSONAS.filter((p) => p.group === 'anime');
  const activePersona = CHARACTER_PERSONAS.find((p) => p.id === activePersonaId) ?? animePersonas[0]!;
  const activeDsp = VOICE_PRESETS.find((p) => p.id === activePersona.dspPresetId);

  return (
    <div className="kv-panel">
      {/* Quick 3D VRM vs 2.5D Engine Switch */}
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
                    {avatarMode === 'vrm' ? '3D' : '2D'}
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
              {activePersona.series} · {avatarMode === 'vrm' ? '3D VRM Rig' : '2.5D Rig'}
            </span>
          </div>
          <span className="kv-tag mono">{activeDsp?.badge ?? `${activePersona.recommendedPitch} st`}</span>
        </div>
        <p className="kv-active-tagline">
          {vrmLoadingLabel ?? activePersona.tagline}
        </p>
      </div>

      {/* 2.5D Live Motion Tuning (only when user switches to 2.5D Art mode) */}
      {avatarMode === 'png' && (
        <div className="kv-section">
          <span className="kv-label">2.5D Motion</span>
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
                onChange={(e) => onChangePngConfig({ bounceStrength: parseFloat(e.target.value) })}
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
          <button type="button" className="kv-btn flex-1" onClick={onBrowseVrm}>
            <CubeIcon size={13} />
            <span>Load .VRM 3D</span>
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
