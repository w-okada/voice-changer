import { BROWSER_ONNX_MODELS } from '../audio/onnxRvcEngine';
import { CHARACTER_PERSONAS, type CharacterPersona } from '../studio/characterPersonas';
import { ImageIcon, LinkIcon, SparklesIcon, UnlinkIcon, WaveIcon } from './Icons';

interface PersonasPanelProps {
  activePersonaId: string | null;
  linkAvatarAndVoice: boolean;
  onToggleLink: (linked: boolean) => void;
  onSelectPersona: (persona: CharacterPersona) => void;
  onLoadPortraitPng: (persona: CharacterPersona) => void;
  onOpenVoiceDeck: () => void;
}

export function PersonasPanel({
  activePersonaId,
  linkAvatarAndVoice,
  onToggleLink,
  onSelectPersona,
  onLoadPortraitPng,
  onOpenVoiceDeck,
}: PersonasPanelProps) {
  const animePersonas = CHARACTER_PERSONAS.filter((p) => p.group === 'anime');
  const studioPersonas = CHARACTER_PERSONAS.filter((p) => p.group === 'studio');
  const activePersona = CHARACTER_PERSONAS.find((p) => p.id === activePersonaId) ?? null;

  return (
    <div className="panel">
      <div className="panel-section">
        <div className="section-header">
          <h3 className="panel-title">Unified Persona Sync</h3>
          <button
            type="button"
            className={`mini-toggle ${linkAvatarAndVoice ? 'on' : ''}`}
            onClick={() => onToggleLink(!linkAvatarAndVoice)}
            title="When enabled, switching an Avatar or Anime Voice automatically syncs its paired counterpart"
          >
            {linkAvatarAndVoice ? (
              <>
                <LinkIcon size={11} /> Linked
              </>
            ) : (
              <>
                <UnlinkIcon size={11} /> Unlinked
              </>
            )}
          </button>
        </div>
        <div className="persona-hero-card">
          <div className="persona-hero-top">
            <span className="persona-hero-title">
              {activePersona ? activePersona.name : 'Custom Mix'}
            </span>
            <span className="persona-hero-series">
              {activePersona ? activePersona.series : 'Independent Avatar + Voice'}
            </span>
          </div>
          <p className="persona-hero-sub">
            {activePersona
              ? activePersona.tagline
              : 'Pick any paired character below to switch both your VTuber avatar and neural voice preset in one click.'}
          </p>
          <div className="persona-hero-actions">
            <button type="button" className="btn-secondary compact-btn icon-label-btn" onClick={onOpenVoiceDeck}>
              <WaveIcon size={13} />
              <span>Open Voice Deck</span>
            </button>
          </div>
        </div>
      </div>

      <div className="panel-section">
        <div className="section-header">
          <h3 className="panel-title">Anime Cast ({animePersonas.length})</h3>
          <span className="section-hint">Avatar + ONNX Voice</span>
        </div>
        <div className="persona-list">
          {animePersonas.map((persona) => {
            const onnx = BROWSER_ONNX_MODELS.find((m) => m.id === persona.onnxModelId);
            const isActive = activePersonaId === persona.id;
            return (
              <div key={persona.id} className={`persona-card ${isActive ? 'active' : ''}`}>
                <button
                  type="button"
                  className="persona-card-main"
                  onClick={() => onSelectPersona(persona)}
                >
                  {persona.portraitUrl ? (
                    <img
                      src={persona.portraitUrl}
                      alt={persona.name}
                      className="persona-thumb"
                      loading="lazy"
                    />
                  ) : (
                    <span
                      className="persona-swatch"
                      style={{
                        background: `linear-gradient(135deg, ${persona.accentHex} 50%, ${persona.secondaryHex} 50%)`,
                      }}
                    >
                      <SparklesIcon size={15} />
                    </span>
                  )}
                  <span className="persona-meta">
                    <span className="persona-name-row">
                      <span className="persona-name">{persona.shortName}</span>
                      <span className="persona-series">{persona.series}</span>
                    </span>
                    <span className="persona-voice-meta">
                      {onnx ? `${Math.round(onnx.sampleRate / 1000)}k ONNX` : 'ONNX'} ·{' '}
                      {persona.recommendedPitch >= 0
                        ? `+${persona.recommendedPitch}`
                        : persona.recommendedPitch}{' '}
                      st
                    </span>
                  </span>
                </button>
                {persona.portraitUrl && (
                  <button
                    type="button"
                    className="persona-png-btn"
                    title={`Load ${persona.shortName}'s illustrated portrait into PNGTuber HD mode`}
                    onClick={() => onLoadPortraitPng(persona)}
                  >
                    <ImageIcon size={12} />
                    <span>PNG</span>
                  </button>
                )}
              </div>
            );
          })}
        </div>
      </div>

      <div className="panel-section">
        <div className="section-header">
          <h3 className="panel-title">Studio Originals ({studioPersonas.length})</h3>
          <span className="section-hint">Official ONNX + DSP</span>
        </div>
        <div className="preset-grid">
          {studioPersonas.map((persona) => {
            const isActive = activePersonaId === persona.id;
            return (
              <button
                key={persona.id}
                type="button"
                className={`anime-preset-card ${isActive ? 'active' : ''}`}
                onClick={() => onSelectPersona(persona)}
              >
                <span
                  className="anime-swatch"
                  style={{
                    background: `linear-gradient(135deg, ${persona.accentHex} 50%, ${persona.secondaryHex} 50%)`,
                  }}
                />
                <span className="anime-preset-meta">
                  <span className="anime-preset-name">{persona.shortName}</span>
                  <span className="anime-preset-series">
                    {persona.recommendedPitch >= 0
                      ? `+${persona.recommendedPitch}`
                      : persona.recommendedPitch}{' '}
                    st · {persona.dspPresetId}
                  </span>
                </span>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
