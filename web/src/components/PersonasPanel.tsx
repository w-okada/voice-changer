import { BROWSER_ONNX_MODELS } from '../audio/onnxRvcEngine';
import { getBuiltInVrmById } from '../studio/vrmCatalog';
import { CHARACTER_PERSONAS, type CharacterPersona } from '../studio/characterPersonas';
import type { AvatarMode, PngAvatarConfig } from '../types';
import { CubeIcon, LinkIcon, UnlinkIcon, UploadIcon } from './Icons';

interface PersonasPanelProps {
  activePersonaId: string | null;
  avatarMode: AvatarMode;
  linkAvatarAndVoice: boolean;
  pngConfig: PngAvatarConfig;
  vrmLoadingLabel?: string | null;
  onToggleLink: (linked: boolean) => void;
  onSelectPersona: (persona: CharacterPersona) => void;
  onChangePngConfig: (patch: Partial<PngAvatarConfig>) => void;
  onBrowseVrm: () => void;
  onBrowsePng: () => void;
}

export function PersonasPanel({
  activePersonaId,
  avatarMode,
  linkAvatarAndVoice,
  pngConfig,
  vrmLoadingLabel,
  onToggleLink,
  onSelectPersona,
  onChangePngConfig,
  onBrowseVrm,
  onBrowsePng,
}: PersonasPanelProps) {
  const animePersonas = CHARACTER_PERSONAS.filter((p) => p.group === 'anime');
  const activePersona = CHARACTER_PERSONAS.find((p) => p.id === activePersonaId) ?? animePersonas[0]!;
  const activeOnnx = BROWSER_ONNX_MODELS.find((m) => m.id === activePersona.onnxModelId);
  const activeVrm = getBuiltInVrmById(activePersona.vrmModelId);

  return (
    <div className="kv-panel">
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
                title={`${persona.name} (${persona.series}) — ${persona.recommendedPitch >= 0 ? `+${persona.recommendedPitch}` : persona.recommendedPitch} st`}
              >
                <div className="kv-cast-portrait">
                  {persona.portraitUrl && (
                    <img src={persona.portraitUrl} alt={persona.name} loading="lazy" />
                  )}
                  <span className="kv-cast-pitch mono">
                    {persona.recommendedPitch >= 0
                      ? `+${persona.recommendedPitch}`
                      : persona.recommendedPitch}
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
      <div className="kv-active-card" style={{ '--char-accent': activePersona.accentHex } as React.CSSProperties}>
        <div className="kv-active-row">
          <div className="kv-active-info">
            <span className="kv-active-name">{activePersona.name}</span>
            <span className="kv-active-sub">
              {activePersona.series} · {activeOnnx ? `${Math.round(activeOnnx.sampleRate / 1000)}k ONNX` : 'Neural Voice'}
            </span>
          </div>
          <span className="kv-tag mono">
            {activePersona.recommendedPitch >= 0
              ? `+${activePersona.recommendedPitch}`
              : activePersona.recommendedPitch}{' '}
            st
          </span>
        </div>
        <p className="kv-active-tagline">{vrmLoadingLabel ?? activePersona.tagline}</p>
        {activeVrm && (
          <div className="kv-active-row">
            <span className="kv-active-sub">
              <CubeIcon size={11} /> 3D rig: {activeVrm.name} · {activeVrm.license}
            </span>
            <span className="kv-tag mono">{activeVrm.sizeLabel}</span>
          </div>
        )}
      </div>

      {/* 2.5D Live Motion Tuning (when viewing illustrated portrait) */}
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
        <span className="kv-label">Custom Model</span>
        <div className="kv-btn-row">
          <button type="button" className="kv-btn" onClick={onBrowseVrm}>
            <CubeIcon size={13} />
            <span>Load .VRM 3D</span>
          </button>
          <button type="button" className="kv-btn" onClick={onBrowsePng}>
            <UploadIcon size={13} />
            <span>Upload PNG</span>
          </button>
        </div>
      </div>
    </div>
  );
}
