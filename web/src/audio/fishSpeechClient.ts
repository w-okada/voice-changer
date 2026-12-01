/**
 * Free Self-Hosted Fish Speech (https://github.com/fishaudio/fish-speech) client.
 *
 * Uses open-source local Fish Speech `/v1/tts` (zero Fish Audio cloud credits!)
 * with zero-shot voice cloning from any local 5-15s character audio clip (e.g. ~/Music/*.mp3).
 * Routes through KageVox's local server proxy when connected (auto-discovering ~/Music clips
 * and avoiding CORS), or posts directly to a local Fish Speech API server (`http://127.0.0.1:8080`).
 */

import { encodeBase64 } from "../api/vcServerClient";

export const DEFAULT_LOCAL_FISH_SPEECH_URL = "http://127.0.0.1:8080";

export interface LocalVoiceReference {
  id: string;
  name: string;
  filename: string;
  suggestedText: string;
  sizeBytes: number;
  sourceDir: string;
  /** Optional relative public URL for bundled browser-ready voice reference clips. */
  bundledUrl?: string;
}

/** Bundled Fish Audio voice reference clips shipped in `web/public/voices/` (zero cloud credits). */
export const BUNDLED_VOICE_REFERENCES: readonly LocalVoiceReference[] = [
  {
    id: "bundled-hinata",
    name: "Hinata Hyuga (Bundled)",
    filename: "hinata-ref.mp3",
    suggestedText: "Hi Neo Red, I am Hinata Hyuga.",
    sizeBytes: 93272,
    sourceDir: "Bundled",
    bundledUrl: "./voices/hinata-ref.mp3",
  },
  {
    id: "bundled-makima",
    name: "Makima (Bundled)",
    filename: "makima-ref.mp3",
    suggestedText: "Hi Neo Red, I am Makima.",
    sizeBytes: 91601,
    sourceDir: "Bundled",
    bundledUrl: "./voices/makima-ref.mp3",
  },
];

export interface LocalVoiceReferencesResponse {
  status?: string;
  fishSpeechUrl: string;
  fishSpeechOnline: boolean;
  references: LocalVoiceReference[];
  scannedDirs: string[];
}

export function normalizeFishSpeechUrl(raw: string): string {
  const trimmed = raw.trim().replace(/\/+$/, "");
  if (!trimmed) return DEFAULT_LOCAL_FISH_SPEECH_URL;
  const parsed = new URL(trimmed);
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error("Local Fish Speech URL must start with http:// or https://");
  }
  return parsed.origin + parsed.pathname.replace(/\/+$/, "");
}

/** Infer character name and transcript hint from a Fish Audio exported clip filename. */
export function inferReferenceHintFromFilename(filename: string): {
  name: string;
  suggestedText: string;
} {
  const stem = filename.replace(/\.[^.]+$/, "");
  const m = /^([^-_]+)[-_]\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-(.+)$/.exec(stem);
  if (m) {
    const name = (m[1] ?? stem).trim();
    const suggestedText = (m[2] ?? "")
      .replace(/-/g, " ")
      .replace(/\s+([,.!?])/g, "$1")
      .trim();
    return { name, suggestedText };
  }
  return { name: stem, suggestedText: "" };
}

export async function listLocalFishReferences(
  kagevoxServerUrl: string,
  accessToken = "",
  fishSpeechUrl = DEFAULT_LOCAL_FISH_SPEECH_URL,
): Promise<LocalVoiceReferencesResponse> {
  const base = kagevoxServerUrl.trim().replace(/\/+$/, "");
  const headers = new Headers();
  if (accessToken) headers.set("Authorization", `Bearer ${accessToken}`);
  const query = `?fishSpeechUrl=${encodeURIComponent(normalizeFishSpeechUrl(fishSpeechUrl))}`;
  const res = await fetch(`${base}/api/fish-speech/references${query}`, {
    headers,
    signal: AbortSignal.timeout(8000),
  });
  if (!res.ok) {
    throw new Error(`Failed to scan local voice references (HTTP ${res.status}).`);
  }
  return (await res.json()) as LocalVoiceReferencesResponse;
}

export interface FishSpeechSynthOptions {
  text: string;
  fishSpeechUrl?: string;
  /** Optional KageVox local server URL for CORS-free proxy & ~/Music reference ID lookup. */
  kagevoxServerUrl?: string;
  kagevoxAccessToken?: string;
  /** Reference ID discovered from ~/Music via KageVox server. */
  referenceId?: string;
  /** Optional bundled public URL (e.g. `./voices/hinata-ref.mp3`) fetched in-browser. */
  referenceUrl?: string;
  /** Uploaded browser File reference audio (zero-shot voice clone). */
  referenceFile?: File | null;
  referenceText?: string;
  signal?: AbortSignal;
}

export async function synthesizeLocalFishSpeech(
  opts: FishSpeechSynthOptions,
): Promise<{ audioBlob: Blob }> {
  const text = opts.text.trim();
  if (text.length < 2) {
    throw new Error("Enter at least 2 characters to synthesize.");
  }
  const fishUrl = normalizeFishSpeechUrl(opts.fishSpeechUrl ?? DEFAULT_LOCAL_FISH_SPEECH_URL);

  let referenceAudioBase64: string | undefined;
  if (opts.referenceFile) {
    const ab = await opts.referenceFile.arrayBuffer();
    referenceAudioBase64 = encodeBase64(ab);
  } else if (opts.referenceUrl) {
    const refRes = await fetch(opts.referenceUrl, { signal: opts.signal });
    if (!refRes.ok) {
      throw new Error(`Failed loading bundled voice reference (${refRes.status}).`);
    }
    referenceAudioBase64 = encodeBase64(await refRes.arrayBuffer());
  }

  // Prefer KageVox server proxy when connected (resolves ~/Music reference IDs & avoids CORS)
  if (opts.kagevoxServerUrl?.trim()) {
    const serverBase = opts.kagevoxServerUrl.trim().replace(/\/+$/, "");
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    if (opts.kagevoxAccessToken) {
      headers["Authorization"] = `Bearer ${opts.kagevoxAccessToken}`;
    }
    const res = await fetch(`${serverBase}/api/fish-speech/tts`, {
      method: "POST",
      headers,
      signal: opts.signal,
      body: JSON.stringify({
        text,
        referenceId: referenceAudioBase64 ? undefined : opts.referenceId,
        referenceAudioBase64,
        referenceText: opts.referenceText ?? "",
        fishSpeechUrl: fishUrl,
        format: "wav",
      }),
    });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const json = (await res.json()) as { detail?: string };
        if (json.detail) detail = json.detail;
      } catch {
        // Fallback to HTTP status
      }
      throw new Error(detail);
    }
    return { audioBlob: await res.blob() };
  }

  // Direct local Fish Speech API call (`fish_speech/utils/schema.py` ServeTTSRequest JSON schema)
  const references = referenceAudioBase64
    ? [{ audio: referenceAudioBase64, text: opts.referenceText ?? "" }]
    : [];

  const res = await fetch(`${fishUrl}/v1/tts`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal: opts.signal,
    body: JSON.stringify({
      text,
      chunk_length: 200,
      format: "wav",
      references,
      normalize: true,
    }),
  });
  if (!res.ok) {
    throw new Error(
      `Local Fish Speech server at ${fishUrl} returned HTTP ${res.status}. Start it free with ./start_fish_speech.sh`,
    );
  }
  return { audioBlob: await res.blob() };
}
