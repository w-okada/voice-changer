import { VOICE_PRESETS, type InputVoiceProfile } from '../audio/dspCore';
import { BROWSER_ONNX_MODELS, type PitchMethod } from '../audio/onnxRvcEngine';
import { formatDb, meterPercent, type VoiceStudioApi } from '../hooks/useVoiceStudio';
import type { CharacterPersona } from '../studio/characterPersonas';
import { PlayIcon, ServerIcon, StopSquareIcon, VolumeIcon, WaveIcon } from './Icons';
import { Oscilloscope } from './Oscilloscope';

interface VoicePanelProps {
  voice: VoiceStudioApi;
  variant?: 'compact' | 'expanded';
  activeModelName?: string;
  activePersona?: CharacterPersona | null;
  lipSyncLabel?: string;
  lipSyncSynced?: boolean;
  onOpenExpanded?: () => void;
}

export function VoicePanel({
  voice,
  variant = 'compact',
  activeModelName,
  activePersona,
  lipSyncLabel,
  lipSyncSynced,
  onOpenExpanded,
}: VoicePanelProps) {
  const isExpanded = variant === 'expanded';
  const activeOnnxModel = BROWSER_ONNX_MODELS.find((m) => m.id === voice.selectedOnnxId);
  const exactServerSample = activePersona?.serverSampleId
    ? voice.aiCatalog.find((s) => s.id === activePersona.serverSampleId)
    : undefined;
  const installedExactSlot = activePersona?.serverSampleId
    ? voice.activeSlots.find(
        (s) =>
          s.sampleId?.toLowerCase() === activePersona.serverSampleId?.toLowerCase() ||
          s.name?.toLowerCase().includes(activePersona.shortName.toLowerCase()),
      )
    : undefined;

  return (
    <div className={`kv-voice-rack ${isExpanded ? 'expanded' : 'compact'}`}>
      {voice.errorMsg && (
        <div className="kv-alert" role="alert">
          <span>{voice.errorMsg}</span>
          <button
            type="button"
            className="kv-chip-btn"
            onClick={() => voice.setErrorMsg(null)}
            aria-label="Dismiss voice error"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Header + Engine Mode + Scope */}
      <div className="kv-card">
        <div className="kv-section-head">
          <span className="kv-label">
            <WaveIcon size={12} />
            <span>KageVox Voice</span>
          </span>
          <div className="kv-inline-tags">
            <span
              className={`kv-tag ${voice.telemetry.running || voice.clipPlaying || voice.onnxLiveStreaming ? 'ok' : ''}`}
            >
              {voice.clipPlaying || voice.onnxLiveStreaming
                ? 'ONNX Live'
                : voice.telemetry.running
                  ? `${voice.telemetry.latencyMs}ms`
                  : 'Idle'}
            </span>
            {lipSyncLabel && (
              <span className={`kv-tag ${lipSyncSynced ? 'accent' : ''}`}>{lipSyncLabel}</span>
            )}
            {!isExpanded && onOpenExpanded && (
              <button type="button" className="kv-link" onClick={onOpenExpanded}>
                Lab
              </button>
            )}
          </div>
        </div>

        <div className="kv-seg" role="tablist" aria-label="Voice processing engine mode">
          <button
            type="button"
            role="tab"
            aria-selected={voice.mode === 'onnx'}
            className={`kv-seg-btn ${voice.mode === 'onnx' ? 'active' : ''}`}
            onClick={() => voice.setMode('onnx')}
            title="True AI Neural Character Voice (RVC v2 ONNX in browser — Live Mic & Clip)"
          >
            AI Neural
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={voice.mode === 'browser'}
            className={`kv-seg-btn ${voice.mode === 'browser' ? 'active' : ''}`}
            onClick={() => voice.setMode('browser')}
            title="Zero-Latency WSOLA Pitch & Anti-Chipmunk Formant Shaper"
          >
            Live DSP
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={voice.mode === 'server'}
            className={`kv-seg-btn ${voice.mode === 'server' ? 'active' : ''}`}
            onClick={() => voice.setMode('server')}
            title="Local Python GPU PyTorch RVC Server"
          >
            AI Server
          </button>
        </div>

        {/* Live Oscilloscope + Dry/Wet Meters */}
        <div className="kv-scope-box">
          <Oscilloscope
            inputAnalyser={voice.analysers.input}
            outputAnalyser={voice.analysers.output}
            running={voice.telemetry.running || voice.clipPlaying}
            bypass={voice.params.bypass}
            lowSpec={voice.lowSpecMode}
          />
          <div className="kv-meters">
            <div className="kv-meter">
              <div className="kv-slider-top">
                <span>In</span>
                <span className="mono">{formatDb(voice.telemetry.inPeak)}</span>
              </div>
              <div className="kv-vu-track">
                <div
                  className="kv-vu-fill muted"
                  style={{ width: `${meterPercent(voice.telemetry.inPeak)}%` }}
                />
              </div>
            </div>
            <div className="kv-meter">
              <div className="kv-slider-top">
                <span>Out</span>
                <span className="mono">{formatDb(voice.telemetry.outPeak)}</span>
              </div>
              <div className="kv-vu-track">
                <div
                  className="kv-vu-fill"
                  style={{ width: `${meterPercent(voice.telemetry.outPeak)}%` }}
                />
              </div>
            </div>
          </div>
        </div>

        {/* Source Pills */}
        <div className="kv-seg subtle">
          <button
            type="button"
            className={`kv-seg-btn ${voice.source === 'mic' ? 'active' : ''}`}
            onClick={() => voice.handleSourceSwitch('mic')}
          >
            Mic
          </button>
          <button
            type="button"
            className={`kv-seg-btn ${voice.source === 'sample' ? 'active' : ''}`}
            onClick={() => voice.handleSourceSwitch('sample')}
          >
            Test Phrase
          </button>
          <button
            type="button"
            className={`kv-seg-btn ${voice.source === 'file' ? 'active' : ''}`}
            onClick={() => voice.handleSourceSwitch('file')}
          >
            File {voice.uploadedName ? `(${voice.uploadedDuration.toFixed(1)}s)` : ''}
          </button>
        </div>

        {/* Input Speaker Calibration (Auto / Male / Female / Manual) */}
        <div className="kv-subbox">
          <div className="kv-slider-top">
            <span>Your Mic Pitch → Character</span>
            <span className="mono">
              {voice.telemetry.detectedF0Hz
                ? `${Math.round(voice.telemetry.detectedF0Hz)} Hz → `
                : ''}
              {voice.activeTargetF0Hz ? `${voice.activeTargetF0Hz} Hz · ` : ''}
              {voice.computedAutoSemitones >= 0 ? '+' : ''}
              {voice.computedAutoSemitones.toFixed(1)} st
            </span>
          </div>
          <div className="kv-seg subtle" role="group" aria-label="Input speaker voice calibration">
            {(
              [
                ['auto', 'Auto Pitch'],
                ['male', 'Male Mic'],
                ['female', 'Female Mic'],
                ['manual', 'Manual'],
              ] as const satisfies readonly [InputVoiceProfile, string][]
            ).map(([prof, label]) => (
              <button
                key={prof}
                type="button"
                className={`kv-seg-btn ${voice.inputVoiceProfile === prof ? 'active' : ''}`}
                onClick={() => voice.setInputVoiceProfile(prof)}
              >
                {label}
              </button>
            ))}
          </div>
          {voice.inputVoiceProfile !== 'manual' && (
            <label className="kv-slider">
              <span className="kv-slider-top">
                <span>Character Pitch Trim</span>
                <span className="mono">
                  {voice.finePitchOffsetSt >= 0 ? '+' : ''}
                  {voice.finePitchOffsetSt.toFixed(1)} st
                </span>
              </span>
              <input
                type="range"
                className="kv-range"
                min={-6}
                max={6}
                step={0.5}
                value={voice.finePitchOffsetSt}
                onChange={(e) => voice.setFinePitchOffsetSt(Number(e.target.value))}
              />
            </label>
          )}
        </div>

        {/* Transport Actions */}
        <div className="kv-transport-row">
          <button
            type="button"
            className={`kv-btn flex-1 ${voice.telemetry.running || voice.onnxMicRecording ? 'danger' : 'primary'}`}
            disabled={voice.mode === 'onnx' && voice.onnxBusy && !voice.telemetry.running}
            className={`kv-btn flex-1 ${voice.telemetry.running || voice.onnxMicRecording || voice.onnxLiveStreaming ? 'danger' : 'primary'}`}
            disabled={voice.mode === 'onnx' && voice.onnxBusy}
            onClick={() => void voice.handleToggleStart()}
          >
            {voice.telemetry.running
              ? voice.mode === 'onnx'
                ? 'Stop Live AI Mic'
                : 'Stop Voice'
              : voice.mode === 'onnx'
                ? voice.onnxMicRecording
                  ? 'Stop & Convert'
                  : voice.onnxBusy
                    ? 'Loading AI Voice...'
                    : voice.source === 'file'
                      ? 'Convert & Sync'
                      : 'Start Live AI Mic'
                : voice.mode === 'server'
                  ? 'Start Live RVC Voice'
                  : 'Start Live DSP'}
                : 'Start Live DSP'}
                ? voice.onnxLiveStreaming
                  ? 'Stop Live Neural'
                  : voice.onnxMicRecording
                    ? 'Stop & Convert'
                    : voice.onnxBusy
                      ? 'Loading Neural...'
                      : voice.source === 'mic'
                        ? 'Start Live Neural'
                        : 'Convert & Sync'
                : 'Start Live Voice'}
          </button>
          <button
            type="button"
            className={`kv-btn ${voice.telemetry.running && voice.source === 'sample' ? 'active' : ''}`}
            onClick={() => void voice.handleQuickTestVoice()}
            title="Play instant transformed vocal test phrase & animate avatar lip-sync"
          >
            {voice.telemetry.running && voice.source === 'sample' ? 'Stop' : 'Test'}
          </button>
          <button
            type="button"
            className={`kv-btn ${voice.params.bypass ? 'active' : ''}`}
            disabled={!voice.telemetry.running && !voice.params.bypass}
            onClick={() => voice.updateParams({ bypass: !voice.params.bypass }, false)}
            title="Bypass voice conversion (X)"
          >
            {voice.params.bypass ? 'Dry' : 'Bypass'}
          </button>
          <button
            type="button"
            className={`kv-btn ${voice.recording ? 'danger' : ''}`}
            disabled={!voice.telemetry.running}
            onClick={voice.handleToggleRecord}
            title="Record converted voice WAV"
          >
            {voice.recording ? 'Stop' : 'WAV'}
          </button>
        </div>

        {/* Monitor Volume Row */}
        <div className="kv-monitor-bar">
          <button
            type="button"
            className={`kv-chip-btn ${voice.monitorEnabled ? 'on' : ''}`}
            onClick={() => voice.setMonitor(!voice.monitorEnabled, voice.monitorVolume)}
            title="Toggle speaker monitoring (use headphones)"
          >
            <VolumeIcon size={12} />
            <span>{voice.monitorEnabled ? 'Hear' : 'Muted'}</span>
          </button>
          <input
            type="range"
            className="kv-range flex-1"
            min={0}
            max={1.5}
            step={0.05}
            value={voice.monitorVolume}
            onChange={(e) => voice.setMonitor(voice.monitorEnabled, Number(e.target.value))}
          />
          <span className="mono kv-mini-val">{Math.round(voice.monitorVolume * 100)}%</span>
        </div>

        {/* Mic Options */}
        {voice.source === 'mic' && (
          <div className="kv-subbox">
            <select
              aria-label="Microphone Input"
              className="kv-select"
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
            <div className="kv-check-row">
              <label className="kv-check">
                <input
                  type="checkbox"
                  checked={voice.echoCancellation}
                  onChange={(e) => voice.setEchoCancellation(e.target.checked)}
                />
                <span>Echo Cancel</span>
              </label>
              <label className="kv-check">
                <input
                  type="checkbox"
                  checked={voice.noiseSuppression}
                  onChange={(e) => voice.setNoiseSuppression(e.target.checked)}
                />
                <span>Denoise</span>
              </label>
            </div>
          </div>
        )}

        {/* File Options (Audio Upload + Auto-Pitch + All-Engine Conversion) */}
        {voice.source === 'file' && (
          <div
            className="kv-subbox"
            onDragOver={(e) => {
              e.preventDefault();
              e.stopPropagation();
            }}
            onDrop={(e) => {
              e.preventDefault();
              e.stopPropagation();
              const dropped = e.dataTransfer?.files?.[0];
              if (dropped) void voice.handleDropAudioFile(dropped);
            }}
          >
            <input
              type="file"
              accept="audio/*,.wav,.mp3,.m4a,.ogg,.flac,.webm"
              className="kv-file-input"
              onChange={(e) => void voice.handleFileUpload(e)}
            />
            {voice.uploadedName ? (
              <div className="kv-section-head" style={{ marginTop: 4 }}>
                <span className="kv-hint" style={{ margin: 0 }}>
                  <strong>{voice.uploadedName}</strong> ({voice.uploadedDuration.toFixed(1)}s)
                </span>
                <span className="kv-tag accent">
                  {voice.telemetry.detectedF0Hz
                    ? `${Math.round(voice.telemetry.detectedF0Hz)} Hz -> ${
                        (voice.telemetry.effectiveSemitones ?? 0) >= 0
                          ? `+${(voice.telemetry.effectiveSemitones ?? 0).toFixed(1)}`
                          : (voice.telemetry.effectiveSemitones ?? 0).toFixed(1)
                      } st`
                    : `${voice.personaVoiceName}`}
                </span>
              </div>
            ) : (
              <p className="kv-hint" style={{ marginTop: 4 }}>
                Upload or drop any voice recording (.wav, .mp3, .m4a, .ogg, .flac) to auto-detect
                speaker pitch &amp; convert into {voice.personaVoiceName}.
              </p>
            )}
            {voice.uploadedName && (
              <button
                type="button"
                className="kv-btn primary"
                disabled={
                  voice.onnxBusy ||
                  voice.exportBusy ||
                  voice.serverConvertBusy ||
                  (voice.mode === 'server' && !voice.serverInfo)
                }
                onClick={() => void voice.handleConvertUploadedFile()}
              >
                {voice.onnxBusy || voice.exportBusy || voice.serverConvertBusy
                  ? 'Converting Uploaded Audio...'
                  : voice.mode === 'onnx'
                    ? `Convert Upload -> ${voice.personaVoiceName} (AI Neural)`
                    : voice.mode === 'server'
                      ? `Convert Upload -> ${voice.personaVoiceName} (RVC v2)`
                      : `Convert Upload -> ${voice.personaVoiceName} (DSP WAV)`}
              </button>
            )}
            {(voice.exportedFileUrl || (voice.mode === 'onnx' && voice.onnxResultUrl)) && (
              <div className="kv-audio-wrap">
                <audio
                  controls
                  src={voice.exportedFileUrl ?? voice.onnxResultUrl ?? undefined}
                  className="kv-audio"
                />
                <a
                  className="kv-chip-btn on"
                  href={voice.exportedFileUrl ?? voice.onnxResultUrl ?? undefined}
                  download={`kagevox_${(voice.uploadedName || 'converted').replace(/\.[^.]+$/, '')}.wav`}
                >
                  Save WAV
                </a>
              </div>
            )}
          </div>
        )}

        {voice.recordedUrl && (
          <div className="kv-audio-wrap">
            <audio controls src={voice.recordedUrl} className="kv-audio" />
            <a className="kv-chip-btn on" href={voice.recordedUrl} download="kagevox-voice.wav">
              WAV ({voice.recordedSeconds.toFixed(1)}s)
            </a>
          </div>
        )}
      </div>

      {/* WINDOWS DESKTOP PORT + EXACT CHARACTER PYTORCH RVC CARD */}
      <div className="kv-card">
        <div className="kv-section-head">
          <span className="kv-label">
            <ServerIcon size={12} />
            <span>Windows Desktop Port (Exact RVC v2)</span>
          </span>
          <span className={`kv-tag ${voice.serverInfo ? 'ok' : 'accent'}`}>
            {voice.serverInfo ? 'Engine Connected' : 'Nullsoft NSIS .exe'}
          </span>
        </div>
        <p className="kv-hint">
          {voice.serverInfo
            ? `Windows / Local PyTorch RVC v2 engine online — runs exact 500-epoch character checkpoints (${voice.personaVoiceName}, RMVPE + FAISS index) with GPU acceleration.`
            : `For exact character-trained PyTorch RVC v2 + FAISS voices (Yae Miko, Makima, Power, Hinata, Mikasa, Misa, Raiden, Maki, Gojo) with GPU DirectML/CUDA & VB-Cable Virtual Mic, install KageVox for Windows.`}
        </p>
        <div className="kv-btn-row">
          {voice.activeServerSampleId && voice.serverInfo && (
            <button
              type="button"
              className="kv-btn primary flex-1"
              disabled={voice.busySampleId !== null}
              onClick={() => void voice.handleActivatePersonaOnServer()}
            >
              {voice.busySampleId
                ? `Installing ${voice.personaVoiceName}...`
                : `Use Exact ${voice.personaVoiceName} RVC v2`}
            </button>
          )}
          {!voice.isWindowsBundledRuntime && (
            <a
              className="kv-btn primary flex-1"
              href="https://github.com/NimuthuGanegoda/kagevox/releases/latest"
              target="_blank"
              rel="noreferrer"
              style={{ textAlign: 'center', textDecoration: 'none' }}
            >
              Download KageVoxSetup.exe
            </a>
          )}
          <a
            className="kv-chip-btn"
            href="./LICENSE-NULLSOFT.txt"
            target="_blank"
            rel="noreferrer"
            title="View Nullsoft Scriptable Install System (NSIS) & Open-Source Licenses"
          >
            NSIS License
          </a>
          <button
            type="button"
            className={`kv-chip-btn ${voice.lowSpecMode ? 'on' : ''}`}
            onClick={() => void voice.handleApplyLowEndVoiceMode()}
            title="Tune KageVox voice engine for low-end CPUs / 4 GB RAM laptops (Live DSP or fast DIO + zero-FAISS server RVC)"
          >
            Low-End PC Tune
          </button>
        </div>
      </div>

      {/* MODE: BROWSER NEURAL ONNX */}
      {voice.mode === 'onnx' && (
        <div className="kv-card">
          <div className="kv-section-head">
            <span className="kv-label">
              {activeModelName ? `Neural Voice · ${activeModelName}` : 'Neural RVC Voice (ONNX)'}
            </span>
            <span className={`kv-tag ${voice.contentVecReady ? 'ok' : ''}`}>
              {voice.contentVecReady ? 'Cached' : 'Zero-Python'}
            </span>
          </div>

          {activePersona?.serverSampleId && (
            <div className="kv-slot-row" style={{ gap: '8px' }}>
              <span className="kv-hint" style={{ margin: 0 }}>
                Browser ONNX timbre matched to {activePersona.name} · Exact {activePersona.name}{' '}
                RVC checkpoint available in AI Server:
              </span>
              <button
                type="button"
                className="kv-chip-btn on"
                onClick={() => voice.setMode('server')}
                title={`Switch to Local AI Server to load ${activePersona.name} exact RVC weights`}
              >
                AI Server
              </button>
            </div>
          )}

          {!isExpanded ? (
            <select
              aria-label="Select Neural ONNX Voice Model"
              className="kv-select"
              value={voice.selectedOnnxId}
              onChange={(e) => voice.selectOnnxModel(e.target.value)}
            >
              {BROWSER_ONNX_MODELS.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({Math.round(m.sampleRate / 1000)}k · {m.recommendedTune >= 0 ? `+${m.recommendedTune}` : m.recommendedTune} st)
                </option>
              ))}
            </select>
          ) : (
            <div className="kv-model-grid cols-3">
              {BROWSER_ONNX_MODELS.map((model) => {
                const isSelected = !voice.onnxCustomName && voice.selectedOnnxId === model.id;
                return (
                  <button
                    key={model.id}
                    type="button"
                    className={`kv-model-card ${isSelected ? 'active' : ''}`}
                    onClick={() => voice.selectOnnxModel(model.id)}
                  >
                    <div className="kv-model-top">
                      <span className="kv-model-name">{model.name}</span>
                      <span className="kv-tag mono">{Math.round(model.sampleRate / 1000)}k</span>
                    </div>
                    <span className="kv-model-desc">{model.description}</span>
                  </button>
                );
              })}
            </div>
          )}

          {!isExpanded && activeOnnxModel && (
            <p className="kv-hint">
              {voice.onnxCustomName ? `Custom: ${voice.onnxCustomName}` : activeOnnxModel.description}
            </p>
          )}

          <div className={isExpanded ? 'kv-grid-3' : 'kv-stack'}>
            <label className="kv-slider">
              <span className="kv-slider-top">
                <span>
                  {voice.inputVoiceProfile === 'manual' ? 'Manual Pitch Tune' : 'Auto-Locked Pitch'}
                </span>
                <span className="mono">
                  {voice.computedAutoSemitones >= 0 ? '+' : ''}
                  {voice.computedAutoSemitones.toFixed(1)} st
                </span>
              </span>
              <input
                type="range"
                className="kv-range"
                min={-16}
                max={16}
                step={1}
                value={
                  voice.inputVoiceProfile === 'manual'
                    ? voice.onnxTune
                    : Math.round(voice.computedAutoSemitones)
                }
                onChange={(e) => {
                  voice.setInputVoiceProfile('manual');
                  voice.setOnnxTune(Number(e.target.value));
                }}
              />
              <div className="kv-chip-row">
                <button
                  type="button"
                  className={`kv-chip-btn ${voice.inputVoiceProfile === 'auto' ? 'on' : ''}`}
                  onClick={() => voice.setInputVoiceProfile('auto')}
                >
                  Auto ({voice.activeTargetF0Hz ?? 215}Hz)
                </button>
                <button
                  type="button"
                  className="kv-chip-btn"
                  onClick={() => {
                    voice.setInputVoiceProfile('manual');
                    voice.setOnnxTune(10);
                  }}
                >
                  +10 Male→Fem
                </button>
                <button
                  type="button"
                  className="kv-chip-btn"
                  onClick={() => {
                    voice.setInputVoiceProfile('manual');
                    voice.setOnnxTune(0);
                  }}
                >
                  0 Same
                </button>
              </div>
            </label>

            <label className="kv-slider">
              <span className="kv-slider-top">
                <span>Pitch Tracker</span>
                <span className="mono">{voice.onnxPitchMethod.toUpperCase()}</span>
              </span>
              <select
                className="kv-select"
                value={voice.onnxPitchMethod}
                onChange={(e) => voice.setOnnxPitchMethod(e.target.value as PitchMethod)}
              >
                <option value="yin">YIN Instant (0 MB)</option>
                <option value="crepe">CREPE-tiny ONNX (~2 MB)</option>
              </select>
            </label>

            <div className="kv-slider">
              <span className="kv-slider-top">
                <span>Local Weights</span>
                <span className="mono">{voice.onnxCustomName ? 'Local' : 'CDN'}</span>
              </span>
              <div className="kv-chip-row">
                <label className="kv-chip-btn" style={{ cursor: 'pointer' }}>
                  Voice .onnx
                  <input
                    type="file"
                    accept=".onnx"
                    className="sr-only-input"
                    onChange={(e) => void voice.handleLoadLocalOnnxVoice(e)}
                  />
                </label>
                <label className="kv-chip-btn" style={{ cursor: 'pointer' }}>
                  ContentVec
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

          <div className="kv-btn-row">
            <button
              type="button"
              className={`kv-btn ${voice.onnxLiveStreaming ? 'danger' : 'primary'}`}
              disabled={voice.onnxBusy || voice.onnxMicRecording}
              onClick={() => void voice.handleOnnxLiveToggle()}
              title="Hands-free live neural voice conversion: speak naturally and each phrase synthesizes automatically"
            >
              {voice.onnxLiveStreaming ? 'Stop Live' : 'Live Mic'}
            </button>
            <button
              type="button"
              className={`kv-btn ${voice.onnxMicRecording ? 'danger' : ''}`}
              disabled={voice.onnxBusy || voice.telemetry.running}
              disabled={voice.onnxBusy || voice.onnxLiveStreaming}
              onClick={() => void voice.handleOnnxMicToggle()}
              title="Record a full phrase offline for maximum studio precision"
            >
              {voice.onnxMicRecording ? 'Stop Clip' : 'Record Clip'}
            </button>
            <label className="kv-btn" style={{ cursor: 'pointer' }}>
              Upload
              <input
                type="file"
                accept="audio/*"
                className="sr-only-input"
                onChange={(e) => void voice.handleFileUpload(e)}
              />
            </label>
            <button
              type="button"
              className="kv-btn flex-1"
              disabled={voice.onnxBusy || voice.telemetry.running}
              onClick={() => void voice.handleRunOnnxConvert()}
            >
              {voice.onnxBusy ? 'Running...' : 'Convert Clip'}
              disabled={voice.onnxBusy || voice.onnxLiveStreaming}
              onClick={() => void voice.handleRunOnnxConvert()}
            >
              {voice.onnxBusy ? 'Running...' : 'Convert'}
            </button>
          </div>

          <div className="kv-status mono">{voice.onnxStatus}</div>

          {voice.onnxResultUrl && (
            <div className="kv-result-card">
              <div className="kv-section-head">
                <span className="mono kv-mini-val">
                  {voice.onnxCustomName || voice.selectedOnnxId}
                </span>
                <div className="kv-chip-row">
                  {voice.hasOnnxClip && (
                    <button
                      type="button"
                      className={`kv-chip-btn ${voice.clipPlaying ? 'danger' : 'on'}`}
                      onClick={() => void voice.playOnnxOutput()}
                    >
                      {voice.clipPlaying ? <StopSquareIcon size={11} /> : <PlayIcon size={11} />}
                      <span>{voice.clipPlaying ? 'Stop Sync' : 'Play on Avatar'}</span>
                    </button>
                  )}
                  <a
                    className="kv-chip-btn"
                    href={voice.onnxResultUrl}
                    download={`kagevox_${(voice.onnxCustomName || voice.selectedOnnxId).replace(/[^a-zA-Z0-9_-]/g, '_')}.wav`}
                  >
                    WAV
                  </a>
                </div>
              </div>
              <audio controls src={voice.onnxResultUrl} className="kv-audio" />
            </div>
          )}
        </div>
      )}

      {/* MODE: LIVE AUDIO WORKLET DSP */}
      {voice.mode === 'browser' && (
        <div className="kv-card">
          <div className="kv-section-head">
            <span className="kv-label">Live DSP Shaper ({VOICE_PRESETS.length})</span>
            <span className="kv-tag">WSOLA Zero-Lag</span>
          </div>

          {activeOnnxModel && (
            <div className="kv-slot-row" style={{ gap: '8px' }}>
              <span className="kv-hint" style={{ margin: 0 }}>
                {activeModelName ? `${activeModelName} · ` : ''}Pitch + 3-formant shaper · For true neural voice ({activeOnnxModel.name.split(' (')[0]}):
              </span>
              <button
                type="button"
                className="kv-chip-btn on"
                onClick={() => voice.setMode('onnx')}
                title="Switch to Browser Neural ONNX RVC v2 for authentic anime vocal timbre"
              >
                Neural ONNX
              </button>
            </div>
          )}

          {isExpanded && (
            <input
              type="search"
              aria-label="Filter browser DSP presets"
              className="kv-input"
              placeholder="Filter DSP presets..."
              value={voice.presetQuery}
              onChange={(e) => voice.setPresetQuery(e.target.value)}
            />
          )}

          <div className={`kv-model-grid ${isExpanded ? 'cols-4' : 'cols-2'}`}>
            {voice.filteredPresets.map((preset) => (
              <button
                key={preset.id}
                type="button"
                className={`kv-model-card ${voice.activePresetId === preset.id ? 'active' : ''}`}
                onClick={() => voice.applyPreset(preset.id)}
              >
                <div className="kv-model-top">
                  <span className="kv-model-name">{preset.name}</span>
                  <span className="kv-tag mono">{preset.badge}</span>
                </div>
                {isExpanded && <span className="kv-model-desc">{preset.description}</span>}
              </button>
            ))}
          </div>

          <div className={isExpanded ? 'kv-grid-4' : 'kv-grid-2'}>
            <label className="kv-slider">
              <span className="kv-slider-top">
                <span>{voice.inputVoiceProfile === 'manual' ? 'Pitch' : 'Auto Pitch'}</span>
                <span className="mono">
                  {(voice.inputVoiceProfile === 'manual'
                    ? voice.params.semitones
                    : voice.computedAutoSemitones) >= 0
                    ? '+'
                    : ''}
                  {(voice.inputVoiceProfile === 'manual'
                    ? voice.params.semitones
                    : voice.computedAutoSemitones
                  ).toFixed(1)}{' '}
                  st
                </span>
              </span>
              <input
                type="range"
                className="kv-range"
                min={-16}
                max={16}
                step={0.5}
                value={
                  voice.inputVoiceProfile === 'manual'
                    ? voice.params.semitones
                    : voice.computedAutoSemitones
                }
                onChange={(e) => {
                  voice.setInputVoiceProfile('manual');
                  voice.updateParams({ semitones: Number(e.target.value), bypass: false });
                }}
              />
            </label>

            <label className="kv-slider">
              <span className="kv-slider-top">
                <span>Formant</span>
                <span className="mono">
                  {voice.params.formantShift >= 0 ? '+' : ''}
                  {voice.params.formantShift.toFixed(1)}
                </span>
              </span>
              <input
                type="range"
                className="kv-range"
                min={-6}
                max={6}
                step={0.5}
                value={voice.params.formantShift}
                onChange={(e) =>
                  voice.updateParams({ formantShift: Number(e.target.value), bypass: false })
                }
              />
            </label>

            <label className="kv-slider">
              <span className="kv-slider-top">
                <span>Noise Gate</span>
                <span className="mono">
                  {voice.params.gateThresholdDb <= -79 ? 'Off' : `${voice.params.gateThresholdDb}dB`}
                </span>
              </span>
              <input
                type="range"
                className="kv-range"
                min={-80}
                max={-20}
                step={1}
                value={voice.params.gateThresholdDb}
                onChange={(e) => voice.updateParams({ gateThresholdDb: Number(e.target.value) })}
              />
            </label>

            <label className="kv-slider">
              <span className="kv-slider-top">
                <span>Presence</span>
                <span className="mono">
                  {voice.params.presenceDb >= 0 ? '+' : ''}
                  {voice.params.presenceDb.toFixed(1)}dB
                </span>
              </span>
              <input
                type="range"
                className="kv-range"
                min={-6}
                max={10}
                step={0.5}
                value={voice.params.presenceDb}
                onChange={(e) =>
                  voice.updateParams({ presenceDb: Number(e.target.value), bypass: false })
                }
              />
            </label>

            <label className="kv-slider">
              <span className="kv-slider-top">
                <span>High-Pass</span>
                <span className="mono">{voice.params.highpassHz}Hz</span>
              </span>
              <input
                type="range"
                className="kv-range"
                min={30}
                max={320}
                step={5}
                value={voice.params.highpassHz}
                onChange={(e) =>
                  voice.updateParams({ highpassHz: Number(e.target.value), bypass: false })
                }
              />
            </label>

            <label className="kv-slider">
              <span className="kv-slider-top">
                <span>Wet / Dry</span>
                <span className="mono">{Math.round(voice.params.wetMix * 100)}%</span>
              </span>
              <input
                type="range"
                className="kv-range"
                min={0}
                max={1}
                step={0.05}
                value={voice.params.wetMix}
                onChange={(e) =>
                  voice.updateParams({ wetMix: Number(e.target.value), bypass: false })
                }
              />
            </label>

            <label className="kv-slider">
              <span className="kv-slider-top">
                <span>Robot</span>
                <span className="mono">{Math.round(voice.params.robotMix * 100)}%</span>
              </span>
              <input
                type="range"
                className="kv-range"
                min={0}
                max={1}
                step={0.05}
                value={voice.params.robotMix}
                onChange={(e) =>
                  voice.updateParams({ robotMix: Number(e.target.value), bypass: false })
                }
              />
            </label>

            <label className="kv-slider">
              <span className="kv-slider-top">
                <span>Echo</span>
                <span className="mono">{Math.round(voice.params.echoMix * 100)}%</span>
              </span>
              <input
                type="range"
                className="kv-range"
                min={0}
                max={0.6}
                step={0.02}
                value={voice.params.echoMix}
                onChange={(e) =>
                  voice.updateParams({ echoMix: Number(e.target.value), bypass: false })
                }
              />
            </label>
          </div>
        </div>
      )}

      {/* MODE: LOCAL AI SERVER BRIDGE */}
      {voice.mode === 'server' && (
        <div className="kv-card">
          <div className="kv-section-head">
            <span className="kv-label">
              <ServerIcon size={12} />
              <span>Local AI Server</span>
            </span>
            <span className={`kv-tag ${voice.serverInfo ? 'ok' : 'warn'}`}>
              {voice.serverInfo ? `Slot #${voice.serverInfo.modelSlotIndex ?? 0}` : 'Offline'}
            </span>
          </div>

          <div className="kv-stack">
            <input
              type="url"
              aria-label="Server URL"
              className="kv-input mono"
              value={voice.serverUrl}
              onChange={(e) => voice.setServerUrl(e.target.value)}
              placeholder="http://127.0.0.1:18888"
            />
            <input
              type="password"
              aria-label="Bearer Access Token"
              className="kv-input mono"
              value={voice.accessToken}
              onChange={(e) => voice.setAccessToken(e.target.value)}
              placeholder="Optional --access-token"
            />
          </div>

          <div className="kv-btn-row">
            <button
              type="button"
              className="kv-btn primary flex-1"
              disabled={voice.serverConnecting}
              onClick={() => void voice.handleConnectServer()}
            >
              {voice.serverConnecting ? 'Connecting...' : 'Connect'}
            </button>
            {voice.validServerHref && (
              <a
                className="kv-btn"
                href={voice.validServerHref}
                target="_blank"
                rel="noopener noreferrer"
              >
                UI
              </a>
            )}
            <a
              className="kv-btn"
              href="http://127.0.0.1:8000/"
              target="_blank"
              rel="noopener noreferrer"
              title="EasyVtuber Desktop MJPEG Stream (:8000)"
            >
              Feed
            </a>
          </div>

          <div className="kv-cmd mono">
            <span>{voice.corsOriginCommand}</span>
            <button
              type="button"
              className="kv-chip-btn"
              onClick={() => {
                void navigator.clipboard?.writeText(voice.corsOriginCommand);
                voice.setCopiedCmd(true);
                window.setTimeout(() => voice.setCopiedCmd(false), 1800);
              }}
            >
              {voice.copiedCmd ? 'Copied' : 'Copy'}
            </button>
          </div>

          {voice.serverInfo && (
            <>
              {activePersona && (installedExactSlot || exactServerSample) && (
                <div className="kv-slot-row" style={{ gap: '8px' }}>
                  <span className="kv-hint" style={{ margin: 0 }}>
                    {installedExactSlot
                      ? `Matched ${activePersona.name} voice ready on Slot #${installedExactSlot.slotIndex}`
                      : `Exact ${activePersona.name} RVC voice ready to install on Slot #${voice.targetSlot}`}
                  </span>
                  {installedExactSlot ? (
                    <button
                      type="button"
                      className={`kv-chip-btn ${voice.serverInfo.modelSlotIndex === installedExactSlot.slotIndex ? 'ok' : 'on'}`}
                      onClick={() =>
                        void voice.handleServerSetting('modelSlotIndex', installedExactSlot.slotIndex)
                      }
                    >
                      {voice.serverInfo.modelSlotIndex === installedExactSlot.slotIndex
                        ? 'Active'
                        : `Use #${installedExactSlot.slotIndex}`}
                    </button>
                  ) : (
                    exactServerSample && (
                      <button
                        type="button"
                        className="kv-chip-btn on"
                        disabled={Boolean(voice.busySampleId)}
                        onClick={() => void voice.handleInstallSample(exactServerSample)}
                      >
                        {voice.busySampleId === exactServerSample.id
                          ? 'Installing...'
                          : `Install ${activePersona.shortName}`}
                      </button>
                    )
                  )}
                </div>
              )}

              <div className="kv-grid-2">
                <label className="kv-slider">
                  <span className="kv-slider-top">
                    <span>AI Pitch</span>
                    <span className="mono">{voice.serverInfo.tran ?? 0} st</span>
                  </span>
                  <input
                    type="range"
                    className="kv-range"
                    min={-24}
                    max={24}
                    step={1}
                    value={voice.serverInfo.tran ?? 0}
                    onChange={(e) => void voice.handleServerSetting('tran', Number(e.target.value))}
                  />
                </label>

                <label className="kv-slider">
                  <span className="kv-slider-top">
                    <span>Index</span>
                    <span className="mono">{(voice.serverInfo.indexRatio ?? 0).toFixed(2)}</span>
                  </span>
                  <input
                    type="range"
                    className="kv-range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={voice.serverInfo.indexRatio ?? 0}
                    onChange={(e) =>
                      void voice.handleServerSetting('indexRatio', Number(e.target.value))
                    }
                  />
                </label>

                <label className="kv-slider">
                  <span className="kv-slider-top">
                    <span>Protect</span>
                    <span className="mono">{(voice.serverInfo.protect ?? 0.5).toFixed(2)}</span>
                  </span>
                  <input
                    type="range"
                    className="kv-range"
                    min={0}
                    max={0.5}
                    step={0.05}
                    value={voice.serverInfo.protect ?? 0.5}
                    onChange={(e) =>
                      void voice.handleServerSetting('protect', Number(e.target.value))
                    }
                  />
                </label>

                <label className="kv-slider">
                  <span className="kv-slider-top">
                    <span>F0</span>
                  </span>
                  <select
                    className="kv-select"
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
                <div className="kv-subbox">
                  <div className="kv-section-head">
                    <span className="kv-label">Slots</span>
                    <button
                      type="button"
                      className="kv-chip-btn on"
                      disabled={voice.exportingOnnx}
                      onClick={() => void voice.handleExportSlotToBrowserOnnx()}
                    >
                      {voice.exportingOnnx ? 'Exporting...' : 'Export .onnx'}
                    </button>
                  </div>
                  <div className="kv-chip-row">
                    {voice.activeSlots.map((slot) => (
                      <button
                        key={String(slot.slotIndex)}
                        type="button"
                        className={`kv-chip-btn ${voice.serverInfo?.modelSlotIndex === slot.slotIndex ? 'on' : ''}`}
                        onClick={() =>
                          void voice.handleServerSetting('modelSlotIndex', slot.slotIndex)
                        }
                      >
                        #{slot.slotIndex} {slot.name || 'Model'}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {Object.keys(voice.serverPresets).length > 0 && (
                <div className="kv-subbox">
                  <span className="kv-label">Presets</span>
                  <div className="kv-chip-row">
                    {Object.keys(voice.serverPresets).map((presetName) => (
                      <button
                        key={presetName}
                        type="button"
                        className="kv-chip-btn"
                        onClick={() => void voice.handleApplyServerPreset(presetName)}
                      >
                        {presetName}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {voice.soundboardFiles.length > 0 && (
                <div className="kv-subbox">
                  <div className="kv-section-head">
                    <span className="kv-label">Soundboard</span>
                    <button
                      type="button"
                      className="kv-chip-btn"
                      onClick={() => void voice.handleStopSounds()}
                    >
                      Stop
                    </button>
                  </div>
                  <div className="kv-chip-row">
                    {voice.soundboardFiles.map((file) => (
                      <button
                        key={file}
                        type="button"
                        className="kv-chip-btn"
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

          {/* RVC Slot Installer */}
          <div className="kv-subbox">
            <div className="kv-section-head">
              <span className="kv-label">RVC Catalog Installer</span>
              <select
                aria-label="Target model slot"
                className="kv-select compact"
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
            <div className="kv-check-row">
              <label className="kv-check">
                <input
                  type="checkbox"
                  checked={voice.useIndexOnInstall}
                  onChange={(e) => voice.setUseIndexOnInstall(e.target.checked)}
                />
                <span>Use .index</span>
              </label>
              <label
                className="kv-chip-btn"
                style={{
                  cursor: voice.serverInfo ? 'pointer' : 'not-allowed',
                  opacity: voice.serverInfo ? 1 : 0.5,
                }}
              >
                {voice.uploadProgress || 'Upload .zip/.pth'}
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
              className="kv-input"
              placeholder="Search RVC models..."
              value={voice.catalogQuery}
              onChange={(e) => voice.setCatalogQuery(e.target.value)}
            />
            {voice.serverNote && <div className="kv-tag ok">{voice.serverNote}</div>}
            <div className={isExpanded ? 'kv-model-grid cols-3' : 'kv-stack'}>
              {voice.aiCatalog.map((sample) => {
                const isBusy = voice.busySampleId === sample.id;
                return (
                  <div key={sample.id} className="kv-catalog-item">
                    <div className="kv-catalog-meta">
                      <span className="kv-model-name">{sample.name}</span>
                      <span className="kv-model-desc">{sample.credit || 'RVC v2'}</span>
                    </div>
                    <button
                      type="button"
                      className="kv-chip-btn on"
                      disabled={!voice.serverInfo || Boolean(voice.busySampleId)}
                      onClick={() => void voice.handleInstallSample(sample)}
                    >
                      {isBusy ? '...' : voice.serverInfo ? `#${voice.targetSlot}` : 'Connect'}
                    </button>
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
