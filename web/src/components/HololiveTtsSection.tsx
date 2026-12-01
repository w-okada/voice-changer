import { useEffect, useRef, useState } from 'react';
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
  onMouthLevel?: (level01: number) => void;
  onEmotion?: (emotion: CompanionEmotion) => void;
}

export function HololiveTtsSection({
  activeModelName,
  onMouthLevel,
  onEmotion,
}: HololiveTtsSectionProps) {
  const [open, setOpen] = useState(false);
  const [voiceId, setVoiceId] = useState(HOLOLIVE_TTS_VOICES[0]!.id);
  const [language, setLanguage] = useState<HololiveTtsLanguage>('EN');
  const [text, setText] = useState('Hello from KageVox! Testing Hololive Style-Bert-VITS2 lip sync.');
  const [spaceUrl, setSpaceUrl] = useState(DEFAULT_HOLOLIVE_SPACE_URL);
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

  const selectedVoice =
    HOLOLIVE_TTS_VOICES.find((v) => v.id === voiceId) ?? HOLOLIVE_TTS_VOICES[0]!;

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
    setStatus(`Synthesizing (${selectedVoice.label})…`);

    try {
      const { audioBlob } = await synthesizeHololiveTts({
        text: trimmed,
        voice: selectedVoice,
        language: langOverride ?? language,
        spaceUrl,
        signal: ctrl.signal,
      });
      if (ctrl.signal.aborted) return;

      const blobUrl = URL.createObjectURL(audioBlob);
      setLastAudioUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return blobUrl;
      });

      setStatus(`Speaking (${selectedVoice.label}) · Lip-Sync Active`);
      await playAudioWithLipSync(audioBlob, (lvl) => onMouthLevel?.(lvl), ctrl.signal);
      if (!ctrl.signal.aborted) {
        setStatus(`Done · ${selectedVoice.label}`);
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
        characterName: activeModelName || selectedVoice.label,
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
        <span className="kv-label">Hololive Neural TTS · Style-Bert-VITS2</span>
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
          Speak as 20 Hololive EN/JP Style-Bert-VITS2 voices with synced Live2D/VRM lip-sync &amp; optional AI VTuber chat.
        </p>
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

          <textarea
            rows={2}
            className="kv-input"
            aria-label="Text to speak"
            placeholder="Type dialogue for your avatar to speak (<=150 chars on HF Space)..."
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
                download={`kagevox-${selectedVoice.speaker}.wav`}
              >
                WAV
              </a>
            )}
          </div>

          <input
            type="url"
            className="kv-input"
            aria-label="Style-Bert-VITS2 Space or local server URL"
            placeholder={DEFAULT_HOLOLIVE_SPACE_URL}
            value={spaceUrl}
            onChange={(e) => setSpaceUrl(e.target.value)}
          />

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
