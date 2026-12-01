import { useCallback, useEffect, useRef, useState } from 'react';
import {
  BUNDLED_VOICE_REFERENCES,
  DEFAULT_LOCAL_FISH_SPEECH_URL,
  inferReferenceHintFromFilename,
  listLocalFishReferences,
  synthesizeLocalFishSpeech,
  type LocalVoiceReference,
} from '../audio/fishSpeechClient';
import {
  DEFAULT_HOLOLIVE_SPACE_URL,
  HOLOLIVE_TTS_VOICES,
  playAudioWithLipSync,
  synthesizeHololiveTts,
  type HololiveTtsLanguage,
} from '../audio/hololiveTtsClient';
import { requestCompanionReply, type CompanionEmotion } from '../audio/vtuberCompanion';
import { PlayIcon, StopSquareIcon } from './Icons';

interface HololiveTtsSectionProps {
  activeModelName?: string;
  serverUrl?: string;
  accessToken?: string;
  serverConnected?: boolean;
  onMouthLevel?: (level01: number) => void;
  onEmotion?: (emotion: CompanionEmotion) => void;
}

type TtsEngineTab = 'fish-local' | 'hololive-sbv2';

export function HololiveTtsSection({
  activeModelName,
  serverUrl = '',
  accessToken = '',
  serverConnected = false,
  onMouthLevel,
  onEmotion,
}: HololiveTtsSectionProps) {
  const [open, setOpen] = useState(false);
  const [engineTab, setEngineTab] = useState<TtsEngineTab>('fish-local');

  // Free Self-Hosted Fish Speech (Zero-Shot Voice Cloning — $0 / 0 credits)
  const [fishUrl, setFishUrl] = useState(DEFAULT_LOCAL_FISH_SPEECH_URL);
  const [fishOnline, setFishOnline] = useState<boolean | null>(null);
  const [fishRefs, setFishRefs] = useState<LocalVoiceReference[]>([...BUNDLED_VOICE_REFERENCES]);
  const [selectedRefId, setSelectedRefId] = useState<string>(BUNDLED_VOICE_REFERENCES[0]!.id);
  const [uploadedRefFile, setUploadedRefFile] = useState<File | null>(null);
  const [referenceText, setReferenceText] = useState(BUNDLED_VOICE_REFERENCES[0]!.suggestedText);

  // Hololive Style-Bert-VITS2 (Free Cloud Space)
  const [voiceId, setVoiceId] = useState(HOLOLIVE_TTS_VOICES[0]!.id);
  const [language, setLanguage] = useState<HololiveTtsLanguage>('EN');
  const [spaceUrl, setSpaceUrl] = useState(DEFAULT_HOLOLIVE_SPACE_URL);

  // Shared dialogue + playback
  const [text, setText] = useState('Hello from KageVox! Testing zero-shot anime voice cloning with live lip sync.');
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [lastAudioUrl, setLastAudioUrl] = useState<string | null>(null);

  // Open-LLM-VTuber style optional Ollama / OpenAI-compatible AI Companion
  const [companionOpen, setCompanionOpen] = useState(false);
  const [llmEndpoint, setLlmEndpoint] = useState('http://127.0.0.1:11434/v1');
  const [llmModel, setLlmModel] = useState('llama3.2');
  const [llmApiKey, setLlmApiKey] = useState('');
  const [companionPrompt, setCompanionPrompt] = useState('');
  const [lastReply, setLastReply] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
      if (lastAudioUrl) URL.revokeObjectURL(lastAudioUrl);
    };
  }, [lastAudioUrl]);

  const refreshFishRefs = useCallback(async () => {
    if (!serverConnected || !serverUrl) return;
    try {
      const res = await listLocalFishReferences(serverUrl, accessToken, fishUrl);
      setFishOnline(res.fishSpeechOnline);
      setFishRefs([...BUNDLED_VOICE_REFERENCES, ...res.references]);
      if (res.references.length > 0 && !selectedRefId) {
        const first = res.references[0]!;
        setSelectedRefId(first.id);
        if (first.suggestedText) setReferenceText(first.suggestedText);
      }
    } catch {
      // Optional endpoint on older servers
    }
  }, [serverConnected, serverUrl, accessToken, fishUrl, selectedRefId]);

  useEffect(() => {
    if (!open || !serverConnected || !serverUrl) return;
    let cancelled = false;
    void listLocalFishReferences(serverUrl, accessToken, fishUrl)
      .then((res) => {
        if (cancelled) return;
        setFishOnline(res.fishSpeechOnline);
        setFishRefs([...BUNDLED_VOICE_REFERENCES, ...res.references]);
        if (res.references.length > 0 && !selectedRefId) {
          const first = res.references[0]!;
          setSelectedRefId(first.id);
          if (first.suggestedText) setReferenceText(first.suggestedText);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [open, serverConnected, serverUrl, accessToken, fishUrl, selectedRefId]);

  const selectedVoice =
    HOLOLIVE_TTS_VOICES.find((v) => v.id === voiceId) ?? HOLOLIVE_TTS_VOICES[0]!;
  const selectedFishRef = fishRefs.find((r) => r.id === selectedRefId) ?? null;

  const stopPlayback = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setBusy(false);
    setStatus(null);
    onMouthLevel?.(0);
  };

  const speakText = async (spokenText: string, langOverride?: HololiveTtsLanguage) => {
    const trimmed = spokenText.trim();
    if (trimmed.length < 2) {
      setError('Enter at least 2 characters to speak.');
      return;
    }
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setBusy(true);
    setError(null);

    try {
      let audioBlob: Blob;
      let speakerTag: string;

      if (engineTab === 'fish-local') {
        speakerTag = uploadedRefFile?.name || selectedFishRef?.name || 'Fish Speech Local';
        setStatus(`Cloning locally (${speakerTag} · $0 credits)…`);
        const res = await synthesizeLocalFishSpeech({
          text: trimmed,
          fishSpeechUrl: fishUrl,
          kagevoxServerUrl: serverConnected ? serverUrl : undefined,
          kagevoxAccessToken: accessToken,
          referenceId:
            uploadedRefFile || selectedFishRef?.bundledUrl ? undefined : selectedRefId || undefined,
          referenceUrl: uploadedRefFile ? undefined : selectedFishRef?.bundledUrl,
          referenceFile: uploadedRefFile,
          referenceText,
          signal: ctrl.signal,
        });
        audioBlob = res.audioBlob;
      } else {
        speakerTag = selectedVoice.label;
        setStatus(`Synthesizing (${speakerTag})…`);
        const res = await synthesizeHololiveTts({
          text: trimmed,
          voice: selectedVoice,
          language: langOverride ?? language,
          spaceUrl,
          signal: ctrl.signal,
        });
        audioBlob = res.audioBlob;
      }

      if (ctrl.signal.aborted) return;

      const blobUrl = URL.createObjectURL(audioBlob);
      setLastAudioUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return blobUrl;
      });

      setStatus(`Speaking (${speakerTag}) · Lip-Sync Active`);
      await playAudioWithLipSync(audioBlob, (lvl) => onMouthLevel?.(lvl), ctrl.signal);
      if (!ctrl.signal.aborted) {
        setStatus(`Done · ${speakerTag}`);
      }
    } catch (err) {
      if (!ctrl.signal.aborted) {
        setError(err instanceof Error ? err.message : String(err));
        setStatus(null);
      }
    } finally {
      if (abortRef.current === ctrl) {
        abortRef.current = null;
      }
      onMouthLevel?.(0);
      setBusy(false);
    }
  };

  const askCompanionAndSpeak = async () => {
    const prompt = companionPrompt.trim();
    if (!prompt) {
      setError('Enter a message for your AI VTuber companion.');
      return;
    }
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setBusy(true);
    setError(null);
    setStatus(`Thinking (${llmModel || 'LLM'})…`);

    try {
      const { spokenText, emotion } = await requestCompanionReply({
        endpointUrl: llmEndpoint,
        model: llmModel,
        apiKey: llmApiKey,
        characterName: activeModelName || selectedFishRef?.name || selectedVoice.label,
        userMessage: prompt,
        signal: ctrl.signal,
      });
      if (ctrl.signal.aborted) return;
      setLastReply(`[${emotion}] ${spokenText}`);
      setText(spokenText);
      onEmotion?.(emotion);
      await speakText(spokenText);
    } catch (err) {
      if (!ctrl.signal.aborted) {
        setError(err instanceof Error ? err.message : String(err));
        setStatus(null);
        setBusy(false);
      }
    }
  };

  return (
    <div className="kv-card kv-stack">
      <div className="kv-section-head">
        <span className="kv-label">Neural Anime TTS · Fish Speech &amp; SBV2</span>
        <button
          type="button"
          className={`kv-chip-btn ${open ? 'on' : ''}`}
          onClick={() => setOpen((v) => !v)}
        >
          {open ? 'Hide' : 'Open'}
        </button>
      </div>
      {!open ? (
        <p className="kv-hint">
          Free self-hosted Fish Speech zero-shot cloning (use ~/Music clips, $0 credits) + 20 Hololive SBV2 voices &amp; AI VTuber lip-sync.
        </p>
      ) : (
        <div className="kv-stack">
          <div className="kv-seg subtle">
            <button
              type="button"
              className={`kv-seg-btn ${engineTab === 'fish-local' ? 'active' : ''}`}
              onClick={() => setEngineTab('fish-local')}
            >
              Fish Speech (Free Local)
            </button>
            <button
              type="button"
              className={`kv-seg-btn ${engineTab === 'hololive-sbv2' ? 'active' : ''}`}
              onClick={() => setEngineTab('hololive-sbv2')}
            >
              Hololive SBV2
            </button>
          </div>

          {engineTab === 'fish-local' ? (
            <div className="kv-stack">
              <div className="kv-btn-row">
                <input
                  type="url"
                  className="kv-input flex-1"
                  aria-label="Local Fish Speech server URL"
                  placeholder={DEFAULT_LOCAL_FISH_SPEECH_URL}
                  value={fishUrl}
                  onChange={(e) => setFishUrl(e.target.value)}
                />
                {serverConnected && (
                  <button
                    type="button"
                    className="kv-chip-btn"
                    onClick={() => void refreshFishRefs()}
                  >
                    Scan
                  </button>
                )}
              </div>

              {fishRefs.length > 0 && (
                <select
                  aria-label="Local voice reference clip"
                  className="kv-select"
                  value={uploadedRefFile ? '__uploaded__' : selectedRefId}
                  onChange={(e) => {
                    const val = e.target.value;
                    if (val === '__uploaded__') return;
                    setUploadedRefFile(null);
                    setSelectedRefId(val);
                    const found = fishRefs.find((r) => r.id === val);
                    if (found?.suggestedText) setReferenceText(found.suggestedText);
                  }}
                >
                  {uploadedRefFile && (
                    <option value="__uploaded__">Uploaded: {uploadedRefFile.name}</option>
                  )}
                  {fishRefs.map((ref) => (
                    <option key={ref.id} value={ref.id}>
                      {ref.name} · {ref.sourceDir}/{ref.filename.slice(0, 32)}
                    </option>
                  ))}
                </select>
              )}

              <div className="kv-btn-row">
                <label className="kv-chip-btn" style={{ cursor: 'pointer' }}>
                  {uploadedRefFile ? `Clip: ${uploadedRefFile.name.slice(0, 18)}` : 'Load .mp3/.wav Ref'}
                  <input
                    type="file"
                    accept="audio/*,.mp3,.wav,.flac,.ogg,.m4a"
                    className="sr-only-input"
                    onChange={(e) => {
                      const f = e.target.files?.[0] ?? null;
                      if (!f) return;
                      setUploadedRefFile(f);
                      const hint = inferReferenceHintFromFilename(f.name);
                      if (hint.suggestedText) setReferenceText(hint.suggestedText);
                    }}
                  />
                </label>
                {fishOnline !== null && (
                  <span className={`kv-tag ${fishOnline ? 'ok' : 'warn'}`}>
                    {fishOnline ? 'Fish Local Ready' : 'Run start_fish_speech.sh'}
                  </span>
                )}
              </div>

              <input
                type="text"
                className="kv-input"
                aria-label="Reference audio transcript"
                placeholder="Reference clip transcript (improves zero-shot cloning accuracy)..."
                value={referenceText}
                onChange={(e) => setReferenceText(e.target.value)}
              />
            </div>
          ) : (
            <div className="kv-stack">
              <div className="kv-btn-row">
                <select
                  aria-label="Hololive Style-Bert-VITS2 voice"
                  className="kv-select flex-1"
                  value={voiceId}
                  onChange={(e) => {
                    const nextId = e.target.value;
                    setVoiceId(nextId);
                    const found = HOLOLIVE_TTS_VOICES.find((v) => v.id === nextId);
                    if (found) setLanguage(found.primaryLang);
                  }}
                >
                  {HOLOLIVE_TTS_VOICES.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.label}
                    </option>
                  ))}
                </select>
                <select
                  aria-label="TTS language"
                  className="kv-select compact"
                  value={language}
                  onChange={(e) => setLanguage(e.target.value as HololiveTtsLanguage)}
                >
                  <option value="EN">EN</option>
                  <option value="JP">JP</option>
                  <option value="ZH">ZH</option>
                </select>
              </div>
              <input
                type="url"
                className="kv-input"
                aria-label="Style-Bert-VITS2 Space or local server URL"
                placeholder={DEFAULT_HOLOLIVE_SPACE_URL}
                value={spaceUrl}
                onChange={(e) => setSpaceUrl(e.target.value)}
              />
            </div>
          )}

          <textarea
            rows={2}
            className="kv-input"
            aria-label="Text to speak"
            placeholder="Type dialogue for your avatar to speak..."
            value={text}
            onChange={(e) => setText(e.target.value)}
          />

          <div className="kv-btn-row">
            <button
              type="button"
              className="kv-btn primary flex-1"
              disabled={busy}
              onClick={() => void speakText(text)}
            >
              <PlayIcon size={12} />
              <span>{busy ? 'Working…' : 'Speak (Lip-Sync)'}</span>
            </button>
            {busy && (
              <button type="button" className="kv-btn danger" onClick={stopPlayback}>
                <StopSquareIcon size={12} />
                <span>Stop</span>
              </button>
            )}
            {lastAudioUrl && !busy && (
              <a
                className="kv-btn"
                href={lastAudioUrl}
                download={`kagevox-${engineTab === 'fish-local' ? (selectedFishRef?.name || 'fish-clone') : selectedVoice.speaker}.wav`}
              >
                WAV
              </a>
            )}
          </div>

          <div className="kv-section-head">
            <span className="kv-label">AI Companion (Open-LLM-VTuber)</span>
            <button
              type="button"
              className={`kv-chip-btn ${companionOpen ? 'on' : ''}`}
              onClick={() => setCompanionOpen((v) => !v)}
            >
              {companionOpen ? 'Hide' : 'Chat'}
            </button>
          </div>

          {companionOpen && (
            <div className="kv-stack">
              <div className="kv-btn-row">
                <input
                  type="url"
                  className="kv-input flex-1"
                  aria-label="LLM OpenAI-compatible endpoint"
                  placeholder="http://127.0.0.1:11434/v1"
                  value={llmEndpoint}
                  onChange={(e) => setLlmEndpoint(e.target.value)}
                />
                <input
                  type="text"
                  className="kv-input"
                  style={{ width: 96 }}
                  aria-label="LLM model name"
                  placeholder="llama3.2"
                  value={llmModel}
                  onChange={(e) => setLlmModel(e.target.value)}
                />
              </div>
              <input
                type="password"
                className="kv-input"
                aria-label="Optional LLM API key"
                placeholder="API key (leave blank for local Ollama)"
                value={llmApiKey}
                onChange={(e) => setLlmApiKey(e.target.value)}
              />
              <div className="kv-btn-row">
                <input
                  type="text"
                  className="kv-input flex-1"
                  aria-label="Message to AI VTuber companion"
                  placeholder="Say something to your VTuber..."
                  value={companionPrompt}
                  onChange={(e) => setCompanionPrompt(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && !busy) void askCompanionAndSpeak();
                  }}
                />
                <button
                  type="button"
                  className="kv-btn primary"
                  disabled={busy}
                  onClick={() => void askCompanionAndSpeak()}
                >
                  Ask
                </button>
              </div>
              {lastReply && <p className="kv-hint">{lastReply}</p>}
            </div>
          )}

          {status && <div className="kv-tag ok">{status}</div>}
          {error && <p className="kv-error-text">{error}</p>}
        </div>
      )}
    </div>
  );
}
