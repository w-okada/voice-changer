import { VOICE_PRESETS } from '../audio/dspCore';
import { BROWSER_ONNX_MODELS, type PitchMethod } from '../audio/onnxRvcEngine';
import { formatDb, meterPercent, type VoiceStudioApi } from '../hooks/useVoiceStudio';
import { PlayIcon, ServerIcon, StopSquareIcon, VolumeIcon, WaveIcon } from './Icons';
import { Oscilloscope } from './Oscilloscope';

interface VoicePanelProps {
  voice: VoiceStudioApi;
  variant?: 'compact' | 'expanded';
  onOpenExpanded?: () => void;
}

export function VoicePanel({ voice, variant = 'compact', onOpenExpanded }: VoicePanelProps) {
  const isExpanded = variant === 'expanded';

  return (
    <div className={`voice-panel ${isExpanded ? 'expanded' : 'compact'}`}>
      {voice.errorMsg && (
        <div className="vc-error-banner" role="alert">
          <span>{voice.errorMsg}</span>
          <button
            type="button"
            className="mini-toggle"
            onClick={() => voice.setErrorMsg(null)}
            aria-label="Dismiss voice error"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Mode Switcher */}
      <div className="vc-card">
        <div className="section-header">
          <h3 className="panel-title">
            <WaveIcon size={12} style={{ verticalAlign: -1, marginRight: 4 }} />
            Voice Engine
          </h3>
          <div className="vc-badge-row">
            <span className={`vc-badge ${voice.telemetry.running || voice.clipPlaying ? 'ok' : ''}`}>
              {voice.clipPlaying ? 'ONNX Playing' : voice.telemetry.engineKind}
            </span>
            {voice.telemetry.running && (
              <span className="vc-badge mono">~{voice.telemetry.latencyMs}ms</span>
            )}
            {voice.telemetry.serverRttMs !== null && (
              <span className="vc-badge warn mono">RTT {voice.telemetry.serverRttMs}ms</span>
            )}
            {!isExpanded && onOpenExpanded && (
              <button type="button" className="link-action" onClick={onOpenExpanded}>
                Expand
              </button>
            )}
          </div>
        </div>

        <div className="segmented-control" role="tablist" aria-label="Voice processing engine mode">
          <button
            type="button"
            role="tab"
            aria-selected={voice.mode === 'browser'}
            className={`seg-btn ${voice.mode === 'browser' ? 'active' : ''}`}
            onClick={() => voice.setMode('browser')}
          >
            Live DSP
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={voice.mode === 'onnx'}
            className={`seg-btn ${voice.mode === 'onnx' ? 'active' : ''}`}
            onClick={() => voice.setMode('onnx')}
          >
            Neural ONNX
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={voice.mode === 'server'}
            className={`seg-btn ${voice.mode === 'server' ? 'active' : ''}`}
            onClick={() => voice.setMode('server')}
          >
            AI Server
          </button>
        </div>

        {/* Source Pills */}
        <div className="vc-source-row">
          <button
            type="button"
            className={`preset-chip ${voice.source === 'mic' ? 'active' : ''}`}
            onClick={() => voice.handleSourceSwitch('mic')}
          >
            Live Mic
          </button>
          <button
            type="button"
            className={`preset-chip ${voice.source === 'sample' ? 'active' : ''}`}
            onClick={() => voice.handleSourceSwitch('sample')}
          >
            Vocal Sample
          </button>
          <button
            type="button"
            className={`preset-chip ${voice.source === 'file' ? 'active' : ''}`}
            onClick={() => voice.handleSourceSwitch('file')}
          >
            Audio File {voice.uploadedName ? `(${voice.uploadedDuration.toFixed(1)}s)` : ''}
          </button>
        </div>

        {/* Primary Transport Actions */}
        <div className="vc-transport-actions">
          <button
            type="button"
            className={`vc-btn ${voice.telemetry.running || voice.onnxMicRecording ? 'danger' : 'primary'}`}
            disabled={voice.mode === 'onnx' && voice.onnxBusy}
            onClick={() => void voice.handleToggleStart()}
          >
            {voice.telemetry.running
              ? 'Stop Voice Engine'
              : voice.mode === 'onnx'
                ? voice.onnxMicRecording
                  ? 'Stop Mic Capture'
                  : voice.onnxBusy
                    ? 'Synthesizing ONNX...'
                    : voice.source === 'mic'
                      ? 'Record Mic (ONNX)'
                      : 'Convert Voice (ONNX)'
                : 'Start Voice Changer'}
          </button>

          <button
            type="button"
            className={`vc-btn ${voice.params.bypass ? 'active' : ''}`}
            disabled={!voice.telemetry.running && !voice.params.bypass}
            onClick={() => voice.updateParams({ bypass: !voice.params.bypass }, false)}
          >
            {voice.params.bypass ? 'Bypass: ON' : 'Bypass'}
          </button>

          <button
            type="button"
            className={`vc-btn ${voice.recording ? 'danger' : ''}`}
            disabled={!voice.telemetry.running}
            onClick={voice.handleToggleRecord}
          >
            {voice.recording ? 'Stop WAV' : 'Rec WAV'}
          </button>
        </div>

        {/* Source-Specific Drawers */}
        {voice.source === 'mic' && (
          <div className="vc-subdrawer">
            <label className="vc-field">
              <span className="slider-head">
                <span>Microphone Input</span>
              </span>
              <select
                className="setting-select full"
                value={voice.selectedMicId}
                onChange={(e) => voice.setSelectedMicId(e.target.value)}
              >
                {voice.mics.length === 0 ? (
                  <option value="">Default System Microphone</option>
                ) : (
                  voice.mics.map((mic, i) => (
                    <option key={mic.deviceId || `mic-${i}`} value={mic.deviceId}>
                      {mic.label || `Microphone ${i + 1}`}
                    </option>
                  ))
                )}
              </select>
            </label>
            <div className="vc-check-row">
              <label className="vc-check">
                <input
                  type="checkbox"
                  checked={voice.echoCancellation}
                  onChange={(e) => voice.setEchoCancellation(e.target.checked)}
                />
                <span>Echo Cancel</span>
              </label>
              <label className="vc-check">
                <input
                  type="checkbox"
                  checked={voice.noiseSuppression}
                  onChange={(e) => voice.setNoiseSuppression(e.target.checked)}
                />
                <span>Denoise</span>
              </label>
              <label className="vc-check" title="Use headphones to prevent feedback">
                <input
                  type="checkbox"
                  checked={voice.monitorEnabled}
                  onChange={(e) => voice.setMonitor(e.target.checked, voice.monitorVolume)}
                />
                <span>Monitor Audio</span>
              </label>
            </div>
          </div>
        )}

        {voice.source === 'file' && (
          <div className="vc-subdrawer">
            <label className="vc-field">
              <span className="slider-head">
                <span>Upload Speech (.wav, .mp3, .ogg, .flac, .m4a)</span>
              </span>
              <input
                type="file"
                accept="audio/*"
                className="vc-file-input"
                onChange={(e) => void voice.handleFileUpload(e)}
              />
            </label>
            {voice.mode === 'browser' && voice.uploadedName && (
              <button
                type="button"
                className="vc-btn primary"
                disabled={voice.exportBusy}
                onClick={() => void voice.handleOfflineExport()}
              >
                {voice.exportBusy ? 'Rendering...' : 'Render & Export DSP WAV'}
              </button>
            )}
            {voice.mode === 'server' && voice.uploadedName && (
              <button
                type="button"
                className="vc-btn primary"
                disabled={!voice.serverInfo || voice.serverConvertBusy}
                onClick={() => void voice.handleServerConvertFile()}
              >
                {voice.serverConvertBusy ? 'Converting...' : 'Convert File via Server (Clean RVC)'}
              </button>
            )}
            {voice.exportedFileUrl && (
              <div className="vc-audio-row">
                <audio controls src={voice.exportedFileUrl} className="vc-audio-player" />
                <a
                  className="vc-btn"
                  href={voice.exportedFileUrl}
                  download={`kagevox_${voice.uploadedName.replace(/\.[^.]+$/, '')}.wav`}
                >
                  Save WAV
                </a>
              </div>
            )}
          </div>
        )}

        {voice.recordedUrl && (
          <div className="vc-audio-row">
            <span className="mono vc-mini-label">Rec {voice.recordedSeconds.toFixed(1)}s</span>
            <audio controls src={voice.recordedUrl} className="vc-audio-player" />
            <a className="vc-btn primary" href={voice.recordedUrl} download="kagevox-voice.wav">
              WAV
            </a>
          </div>
        )}

        {/* Monitor Volume + Compact Scope in Expanded Mode */}
        <div className="vc-monitor-row">
          <VolumeIcon size={13} />
          <span className="vc-mini-label">Monitor</span>
          <input
            type="range"
            className="studio-range"
            min={0}
            max={1.5}
            step={0.05}
            value={voice.monitorVolume}
            style={{ '--range-pct': `${(voice.monitorVolume / 1.5) * 100}%` } as React.CSSProperties}
            onChange={(e) => voice.setMonitor(voice.monitorEnabled, Number(e.target.value))}
          />
          <span className="mono vc-mini-label">
            {voice.monitorEnabled ? `${Math.round(voice.monitorVolume * 100)}%` : 'Muted'}
          </span>
        </div>

        {isExpanded && (
          <div className="vc-scope-block">
            <Oscilloscope
              inputAnalyser={voice.analysers.input}
              outputAnalyser={voice.analysers.output}
              running={voice.telemetry.running || voice.clipPlaying}
              bypass={voice.params.bypass}
            />
            <div className="vc-meter-pair">
              <div className="vc-meter">
                <div className="slider-head">
                  <span>Dry Input</span>
                  <span className="mono">{formatDb(voice.telemetry.inPeak)}</span>
                </div>
                <div className="vu-track">
                  <div
                    className="vu-fill dry"
                    style={{ width: `${meterPercent(voice.telemetry.inPeak)}%` }}
                  />
                </div>
              </div>
              <div className="vc-meter">
                <div className="slider-head">
                  <span>Converted Output</span>
                  <span className="mono">{formatDb(voice.telemetry.outPeak)}</span>
                </div>
                <div className="vu-track">
                  <div
                    className="vu-fill"
                    style={{ width: `${meterPercent(voice.telemetry.outPeak)}%` }}
                  />
                </div>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* MODE 1: BROWSER NEURAL ONNX */}
      {voice.mode === 'onnx' && (
        <div className="vc-card">
          <div className="section-header">
            <h3 className="panel-title">In-Browser Neural RVC (ONNX)</h3>
            <div className="vc-badge-row">
              <span className={`vc-badge ${voice.contentVecReady ? 'ok' : ''}`}>
                {voice.contentVecReady ? 'ContentVec OK' : 'ContentVec Auto'}
              </span>
              <span className={`vc-badge ${voice.onnxVoiceReady ? 'ok' : ''}`}>
                {voice.onnxCustomName || voice.selectedOnnxId}
              </span>
            </div>
          </div>
          <p className="panel-hint">
            Runs RVC v2 neural voices directly inside your browser via WebAssembly — zero Python
            needed. Converted playback automatically lip-syncs your VTuber avatar.
          </p>

          <div className={`vc-model-grid ${isExpanded ? 'cols-3' : 'cols-2'}`}>
            {BROWSER_ONNX_MODELS.map((model) => {
              const isSelected = !voice.onnxCustomName && voice.selectedOnnxId === model.id;
              return (
                <button
                  key={model.id}
                  type="button"
                  className={`vc-preset-card ${isSelected ? 'active' : ''}`}
                  onClick={() => voice.selectOnnxModel(model.id)}
                >
                  <div className="vc-preset-top">
                    <span className="vc-preset-name">{model.name}</span>
                    <span className="vc-badge mono">{Math.round(model.sampleRate / 1000)}k</span>
                  </div>
                  {isExpanded && <div className="vc-preset-desc">{model.description}</div>}
                </button>
              );
            })}
          </div>

          <div className={`vc-sliders-grid ${isExpanded ? 'cols-3' : 'cols-1'}`}>
            <div className="slider-field">
              <div className="slider-head">
                <span>Pitch Tune</span>
                <strong className="mono">
                  {voice.onnxTune >= 0 ? `+${voice.onnxTune}` : voice.onnxTune} st
                </strong>
              </div>
              <input
                type="range"
                className="studio-range"
                min={-16}
                max={16}
                step={1}
                value={voice.onnxTune}
                style={{ '--range-pct': `${((voice.onnxTune + 16) / 32) * 100}%` } as React.CSSProperties}
                onChange={(e) => voice.setOnnxTune(Number(e.target.value))}
              />
              <div className="vc-quick-row">
                <button type="button" className="mini-toggle" onClick={() => voice.setOnnxTune(12)}>
                  +12 Fem
                </button>
                <button type="button" className="mini-toggle" onClick={() => voice.setOnnxTune(0)}>
                  0 Same
                </button>
                <button type="button" className="mini-toggle" onClick={() => voice.setOnnxTune(-12)}>
                  -12 Deep
                </button>
              </div>
            </div>

            <div className="slider-field">
              <div className="slider-head">
                <span>Pitch Extractor</span>
                <span className="mono">{voice.onnxPitchMethod === 'crepe' ? 'CREPE' : 'YIN'}</span>
              </div>
              <select
                className="setting-select full"
                value={voice.onnxPitchMethod}
                onChange={(e) => voice.setOnnxPitchMethod(e.target.value as PitchMethod)}
              >
                <option value="yin">YIN Pitch Tracker (0 MB)</option>
                <option value="crepe">CREPE-tiny ONNX (~2 MB)</option>
              </select>
            </div>

            <div className="slider-field">
              <div className="slider-head">
                <span>Local .onnx Weights</span>
                <span className="mono">{voice.onnxCustomName ? 'Custom' : 'CDN'}</span>
              </div>
              <div className="vc-quick-row">
                <label className="mini-toggle" style={{ cursor: 'pointer' }}>
                  Voice .onnx
                  <input
                    type="file"
                    accept=".onnx"
                    className="sr-only-input"
                    onChange={(e) => void voice.handleLoadLocalOnnxVoice(e)}
                  />
                </label>
                <label className="mini-toggle" style={{ cursor: 'pointer' }}>
                  ContentVec .onnx
                  <input
                    type="file"
                    accept=".onnx"
                    className="sr-only-input"
                    onChange={(e) => void voice.handleLoadLocalOnnxEncoder(e)}
                  />
                </label>
              </div>
            </div>
          </div>

          <div className="vc-transport-actions">
            <button
              type="button"
              className={`vc-btn ${voice.onnxMicRecording ? 'danger' : ''}`}
              disabled={voice.onnxBusy}
              onClick={() => void voice.handleOnnxMicToggle()}
            >
              {voice.onnxMicRecording ? 'Stop Mic Rec' : '1. Record Phrase'}
            </button>
            <label className="vc-btn" style={{ cursor: 'pointer' }}>
              1. Upload Audio
              <input
                type="file"
                accept="audio/*"
                className="sr-only-input"
                onChange={(e) => void voice.handleFileUpload(e)}
              />
            </label>
            <button
              type="button"
              className="vc-btn primary"
              disabled={voice.onnxBusy}
              onClick={() => void voice.handleRunOnnxConvert()}
            >
              {voice.onnxBusy ? 'Synthesizing...' : '2. Convert & Lip-Sync'}
            </button>
          </div>

          <div className="vc-status-line mono">{voice.onnxStatus}</div>

          {voice.onnxResultUrl && (
            <div className="vc-onnx-result">
              <div className="vc-onnx-result-head">
                <span className="mono vc-mini-label">
                  Neural Output ({voice.onnxCustomName || voice.selectedOnnxId})
                </span>
                <div className="vc-quick-row">
                  {voice.hasOnnxClip && (
                    <button
                      type="button"
                      className={`vc-btn ${voice.clipPlaying ? 'danger' : 'primary'}`}
                      onClick={() => void voice.playOnnxOutput()}
                    >
                      {voice.clipPlaying ? <StopSquareIcon size={12} /> : <PlayIcon size={12} />}
                      <span>{voice.clipPlaying ? 'Stop Avatar Sync' : 'Play on Avatar'}</span>
                    </button>
                  )}
                  <a
                    className="vc-btn"
                    href={voice.onnxResultUrl}
                    download={`kagevox_neural_${(voice.onnxCustomName || voice.selectedOnnxId).replace(/[^a-zA-Z0-9_-]/g, '_')}.wav`}
                  >
                    Download WAV
                  </a>
                </div>
              </div>
              <audio controls src={voice.onnxResultUrl} className="vc-audio-player full" />
            </div>
          )}
        </div>
      )}

      {/* MODE 2: BROWSER DSP */}
      {voice.mode === 'browser' && (
        <div className="vc-card">
          <div className="section-header">
            <h3 className="panel-title">Live AudioWorklet DSP ({VOICE_PRESETS.length} Presets)</h3>
            <span className="vc-badge">Zero Latency · Live Lip-Sync</span>
          </div>
          <input
            type="search"
            aria-label="Filter browser DSP presets"
            className="overlay-text-input"
            placeholder="Filter DSP presets..."
            value={voice.presetQuery}
            onChange={(e) => voice.setPresetQuery(e.target.value)}
          />
          <div className={`vc-model-grid ${isExpanded ? 'cols-4' : 'cols-2'}`}>
            {voice.filteredPresets.map((preset) => (
              <button
                key={preset.id}
                type="button"
                className={`vc-preset-card ${voice.activePresetId === preset.id ? 'active' : ''}`}
                onClick={() => voice.applyPreset(preset.id)}
              >
                <div className="vc-preset-top">
                  <span className="vc-preset-name">{preset.name}</span>
                  <span className="vc-badge mono">{preset.badge}</span>
                </div>
                {isExpanded && <div className="vc-preset-desc">{preset.description}</div>}
              </button>
            ))}
          </div>

          <div className={`vc-sliders-grid ${isExpanded ? 'cols-4' : 'cols-2'}`}>
            <label className="slider-field">
              <span className="slider-head">
                <span>Pitch Shift</span>
                <span className="mono">
                  {voice.params.semitones >= 0 ? '+' : ''}
                  {voice.params.semitones.toFixed(1)} st
                </span>
              </span>
              <input
                type="range"
                className="studio-range"
                min={-12}
                max={12}
                step={0.5}
                value={voice.params.semitones}
                style={{ '--range-pct': `${((voice.params.semitones + 12) / 24) * 100}%` } as React.CSSProperties}
                onChange={(e) => voice.updateParams({ semitones: Number(e.target.value), bypass: false })}
              />
            </label>

            <label className="slider-field">
              <span className="slider-head">
                <span>Formant Shift</span>
                <span className="mono">
                  {voice.params.formantShift >= 0 ? '+' : ''}
                  {voice.params.formantShift.toFixed(1)}
                </span>
              </span>
              <input
                type="range"
                className="studio-range"
                min={-6}
                max={6}
                step={0.5}
                value={voice.params.formantShift}
                style={{ '--range-pct': `${((voice.params.formantShift + 6) / 12) * 100}%` } as React.CSSProperties}
                onChange={(e) => voice.updateParams({ formantShift: Number(e.target.value), bypass: false })}
              />
            </label>

            <label className="slider-field">
              <span className="slider-head">
                <span>Noise Gate</span>
                <span className="mono">
                  {voice.params.gateThresholdDb <= -79 ? 'Off' : `${voice.params.gateThresholdDb} dB`}
                </span>
              </span>
              <input
                type="range"
                className="studio-range"
                min={-80}
                max={-20}
                step={1}
                value={voice.params.gateThresholdDb}
                style={{ '--range-pct': `${((voice.params.gateThresholdDb + 80) / 60) * 100}%` } as React.CSSProperties}
                onChange={(e) => voice.updateParams({ gateThresholdDb: Number(e.target.value) })}
              />
            </label>

            <label className="slider-field">
              <span className="slider-head">
                <span>High-Pass</span>
                <span className="mono">{voice.params.highpassHz} Hz</span>
              </span>
              <input
                type="range"
                className="studio-range"
                min={30}
                max={320}
                step={5}
                value={voice.params.highpassHz}
                style={{ '--range-pct': `${((voice.params.highpassHz - 30) / 290) * 100}%` } as React.CSSProperties}
                onChange={(e) => voice.updateParams({ highpassHz: Number(e.target.value), bypass: false })}
              />
            </label>

            <label className="slider-field">
              <span className="slider-head">
                <span>Presence EQ</span>
                <span className="mono">
                  {voice.params.presenceDb >= 0 ? '+' : ''}
                  {voice.params.presenceDb.toFixed(1)} dB
                </span>
              </span>
              <input
                type="range"
                className="studio-range"
                min={-6}
                max={10}
                step={0.5}
                value={voice.params.presenceDb}
                style={{ '--range-pct': `${((voice.params.presenceDb + 6) / 16) * 100}%` } as React.CSSProperties}
                onChange={(e) => voice.updateParams({ presenceDb: Number(e.target.value), bypass: false })}
              />
            </label>

            <label className="slider-field">
              <span className="slider-head">
                <span>Wet / Dry</span>
                <span className="mono">{Math.round(voice.params.wetMix * 100)}%</span>
              </span>
              <input
                type="range"
                className="studio-range"
                min={0}
                max={1}
                step={0.05}
                value={voice.params.wetMix}
                style={{ '--range-pct': `${voice.params.wetMix * 100}%` } as React.CSSProperties}
                onChange={(e) => voice.updateParams({ wetMix: Number(e.target.value), bypass: false })}
              />
            </label>

            <label className="slider-field">
              <span className="slider-head">
                <span>Holo Robot</span>
                <span className="mono">{Math.round(voice.params.robotMix * 100)}%</span>
              </span>
              <input
                type="range"
                className="studio-range"
                min={0}
                max={1}
                step={0.05}
                value={voice.params.robotMix}
                style={{ '--range-pct': `${voice.params.robotMix * 100}%` } as React.CSSProperties}
                onChange={(e) => voice.updateParams({ robotMix: Number(e.target.value), bypass: false })}
              />
            </label>

            <label className="slider-field">
              <span className="slider-head">
                <span>Echo Space</span>
                <span className="mono">{Math.round(voice.params.echoMix * 100)}%</span>
              </span>
              <input
                type="range"
                className="studio-range"
                min={0}
                max={0.6}
                step={0.02}
                value={voice.params.echoMix}
                style={{ '--range-pct': `${(voice.params.echoMix / 0.6) * 100}%` } as React.CSSProperties}
                onChange={(e) => voice.updateParams({ echoMix: Number(e.target.value), bypass: false })}
              />
            </label>
          </div>
        </div>
      )}

      {/* MODE 3: LOCAL AI SERVER BRIDGE */}
      {voice.mode === 'server' && (
        <div className="vc-card">
          <div className="section-header">
            <h3 className="panel-title">
              <ServerIcon size={12} style={{ verticalAlign: -1, marginRight: 4 }} />
              Local AI Server Bridge (RVC · MMVC · SVC)
            </h3>
            <span className={`vc-badge ${voice.serverInfo ? 'ok' : 'warn'}`}>
              {voice.serverInfo ? `Slot #${voice.serverInfo.modelSlotIndex ?? '?'}` : 'Disconnected'}
            </span>
          </div>

          <div className="vc-server-inputs">
            <label className="vc-field">
              <span className="slider-head">
                <span>Server URL</span>
              </span>
              <input
                type="url"
                className="overlay-text-input mono"
                value={voice.serverUrl}
                onChange={(e) => voice.setServerUrl(e.target.value)}
                placeholder="http://127.0.0.1:18888"
              />
            </label>
            <label className="vc-field">
              <span className="slider-head">
                <span>Bearer Token (optional)</span>
              </span>
              <input
                type="password"
                className="overlay-text-input mono"
                value={voice.accessToken}
                onChange={(e) => voice.setAccessToken(e.target.value)}
                placeholder="--access-token"
              />
            </label>
          </div>

          <div className="vc-transport-actions">
            <button
              type="button"
              className="vc-btn primary"
              disabled={voice.serverConnecting}
              onClick={() => void voice.handleConnectServer()}
            >
              {voice.serverConnecting ? 'Connecting...' : 'Connect & Sync'}
            </button>
            {voice.validServerHref && (
              <a
                className="vc-btn"
                href={voice.validServerHref}
                target="_blank"
                rel="noopener noreferrer"
              >
                Server UI
              </a>
            )}
            <a
              className="vc-btn"
              href="http://127.0.0.1:8000/"
              target="_blank"
              rel="noopener noreferrer"
              title="Open EasyVtuber Desktop MJPEG Stream (when running desktop --output_web)"
            >
              Desktop VTuber Feed
            </a>
          </div>

          <div className="vc-cmd-box mono">
            <span>{voice.corsOriginCommand}</span>
            <button
              type="button"
              className="mini-toggle"
              onClick={() => {
                void navigator.clipboard?.writeText(voice.corsOriginCommand);
                voice.setCopiedCmd(true);
                window.setTimeout(() => voice.setCopiedCmd(false), 1800);
              }}
            >
              {voice.copiedCmd ? 'Copied' : 'Copy'}
            </button>
          </div>
          <div className="vc-cmd-box mono">
            <span>$ {voice.linuxCorsOriginCommand}</span>
          </div>

          {voice.serverHealth && (
            <div className="vc-status-line mono">
              modelLoaded={String(voice.serverHealth.modelLoaded)} · uptime=
              {Math.round(voice.serverHealth.uptimeSeconds ?? 0)}s
            </div>
          )}

          {voice.serverInfo && (
            <>
              <div className={`vc-sliders-grid ${isExpanded ? 'cols-4' : 'cols-2'}`}>
                <label className="slider-field">
                  <span className="slider-head">
                    <span>AI Pitch (tran)</span>
                    <span className="mono">{voice.serverInfo.tran ?? 0} st</span>
                  </span>
                  <input
                    type="range"
                    className="studio-range"
                    min={-24}
                    max={24}
                    step={1}
                    value={voice.serverInfo.tran ?? 0}
                    style={{ '--range-pct': `${(((voice.serverInfo.tran ?? 0) + 24) / 48) * 100}%` } as React.CSSProperties}
                    onChange={(e) => void voice.handleServerSetting('tran', Number(e.target.value))}
                  />
                </label>

                <label className="slider-field">
                  <span className="slider-head">
                    <span>Index Ratio</span>
                    <span className="mono">{(voice.serverInfo.indexRatio ?? 0).toFixed(2)}</span>
                  </span>
                  <input
                    type="range"
                    className="studio-range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={voice.serverInfo.indexRatio ?? 0}
                    style={{ '--range-pct': `${(voice.serverInfo.indexRatio ?? 0) * 100}%` } as React.CSSProperties}
                    onChange={(e) =>
                      void voice.handleServerSetting('indexRatio', Number(e.target.value))
                    }
                  />
                </label>

                <label className="slider-field">
                  <span className="slider-head">
                    <span>Protect</span>
                    <span className="mono">{(voice.serverInfo.protect ?? 0.5).toFixed(2)}</span>
                  </span>
                  <input
                    type="range"
                    className="studio-range"
                    min={0}
                    max={0.5}
                    step={0.05}
                    value={voice.serverInfo.protect ?? 0.5}
                    style={{ '--range-pct': `${((voice.serverInfo.protect ?? 0.5) / 0.5) * 100}%` } as React.CSSProperties}
                    onChange={(e) =>
                      void voice.handleServerSetting('protect', Number(e.target.value))
                    }
                  />
                </label>

                <label className="slider-field">
                  <span className="slider-head">
                    <span>F0 Detector</span>
                  </span>
                  <select
                    className="setting-select full"
                    value={voice.serverInfo.f0Detector ?? 'rmvpe'}
                    onChange={(e) => void voice.handleServerSetting('f0Detector', e.target.value)}
                  >
                    <option value="rmvpe_onnx">rmvpe_onnx</option>
                    <option value="rmvpe">rmvpe</option>
                    <option value="fcpe">fcpe</option>
                    <option value="crepe_tiny">crepe_tiny</option>
                    <option value="crepe_full">crepe_full</option>
                    <option value="pm">pm</option>
                    <option value="harvest">harvest</option>
                  </select>
                </label>
              </div>

              {voice.activeSlots.length > 0 && (
                <div className="vc-subdrawer">
                  <div className="section-header">
                    <span className="panel-title">Loaded Slots</span>
                    <button
                      type="button"
                      className="mini-toggle on"
                      disabled={voice.exportingOnnx}
                      onClick={() => void voice.handleExportSlotToBrowserOnnx()}
                    >
                      {voice.exportingOnnx ? 'Exporting...' : 'Export -> Browser .onnx'}
                    </button>
                  </div>
                  <div className={`vc-model-grid ${isExpanded ? 'cols-3' : 'cols-2'}`}>
                    {voice.activeSlots.map((slot) => (
                      <button
                        key={String(slot.slotIndex)}
                        type="button"
                        className={`vc-preset-card ${voice.serverInfo?.modelSlotIndex === slot.slotIndex ? 'active' : ''}`}
                        onClick={() =>
                          void voice.handleServerSetting('modelSlotIndex', slot.slotIndex)
                        }
                      >
                        <div className="vc-preset-top">
                          <span className="vc-preset-name">
                            {slot.name || `Slot ${slot.slotIndex}`}
                          </span>
                          <span className="vc-badge mono">#{slot.slotIndex}</span>
                        </div>
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {Object.keys(voice.serverPresets).length > 0 && (
                <div className="vc-subdrawer">
                  <span className="panel-title">Server Presets</span>
                  <div className="vc-quick-row">
                    {Object.keys(voice.serverPresets).map((presetName) => (
                      <button
                        key={presetName}
                        type="button"
                        className="vc-btn"
                        onClick={() => void voice.handleApplyServerPreset(presetName)}
                      >
                        {presetName}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {voice.soundboardFiles.length > 0 && (
                <div className="vc-subdrawer">
                  <div className="section-header">
                    <span className="panel-title">
                      Soundboard {voice.soundboardStatus?.active ? '· Playing' : ''}
                    </span>
                    <button
                      type="button"
                      className="mini-toggle"
                      onClick={() => void voice.handleStopSounds()}
                    >
                      Stop All
                    </button>
                  </div>
                  <div className="vc-quick-row">
                    {voice.soundboardFiles.map((file) => (
                      <button
                        key={file}
                        type="button"
                        className="vc-btn"
                        onClick={() => void voice.handlePlaySound(file)}
                      >
                        {file}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </>
          )}

          {/* RVC Catalog & Slot Installer */}
          <div className="vc-subdrawer">
            <div className="section-header">
              <span className="panel-title">RVC .zip Slot Installer</span>
              <select
                aria-label="Target model slot"
                className="setting-select"
                value={voice.targetSlot}
                onChange={(e) => voice.setTargetSlot(Number(e.target.value))}
              >
                {Array.from({ length: 10 }, (_, idx) => (
                  <option key={idx} value={idx}>
                    Slot #{idx}
                  </option>
                ))}
              </select>
            </div>
            <div className="vc-check-row">
              <label className="vc-check">
                <input
                  type="checkbox"
                  checked={voice.useIndexOnInstall}
                  onChange={(e) => voice.setUseIndexOnInstall(e.target.checked)}
                />
                <span>Use .index</span>
              </label>
              <label
                className="mini-toggle"
                style={{
                  cursor: voice.serverInfo ? 'pointer' : 'not-allowed',
                  opacity: voice.serverInfo ? 1 : 0.55,
                }}
              >
                {voice.uploadProgress || 'Upload .zip / .pth'}
                <input
                  type="file"
                  accept=".zip,.pth,.onnx,.index"
                  multiple
                  disabled={!voice.serverInfo || Boolean(voice.uploadProgress)}
                  className="sr-only-input"
                  onChange={(e) => void voice.handleUploadLocalModel(e)}
                />
              </label>
            </div>
            <input
              type="search"
              aria-label="Search RVC catalog"
              className="overlay-text-input"
              placeholder="Search anime RVC models..."
              value={voice.catalogQuery}
              onChange={(e) => voice.setCatalogQuery(e.target.value)}
            />
            {voice.serverNote && <div className="vc-badge ok">{voice.serverNote}</div>}
            <div className={`vc-model-grid ${isExpanded ? 'cols-3' : 'cols-1'}`}>
              {voice.aiCatalog.map((sample) => {
                const isBusy = voice.busySampleId === sample.id;
                const safeDownloadHref =
                  sample.modelUrl && /^https?:\/\//i.test(sample.modelUrl) ? sample.modelUrl : null;
                return (
                  <div key={sample.id} className="vc-catalog-row">
                    <div className="vc-catalog-info">
                      <span className="vc-preset-name">{sample.name}</span>
                      <span className="vc-preset-desc">
                        {sample.credit ? `by ${sample.credit}` : sample.voiceChangerType || 'RVC'}
                      </span>
                    </div>
                    <div className="vc-quick-row">
                      <button
                        type="button"
                        className="vc-btn primary"
                        disabled={!voice.serverInfo || Boolean(voice.busySampleId)}
                        onClick={() => void voice.handleInstallSample(sample)}
                      >
                        {isBusy ? 'Installing...' : voice.serverInfo ? `-> #${voice.targetSlot}` : 'Connect'}
                      </button>
                      {safeDownloadHref && (
                        <a
                          className="mini-toggle"
                          href={safeDownloadHref}
                          target="_blank"
                          rel="noopener noreferrer"
                        >
                          .zip
                        </a>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
