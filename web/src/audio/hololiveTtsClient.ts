/**
 * Hololive Style-Bert-VITS2 neural TTS client (Gradio 4 HTTP + SSE API).
 *
 * Connects directly over CORS to the official Kit-Lemonfoot/Hololive-Style-Bert-VITS2
 * Hugging Face Space (or any self-hosted Style-Bert-VITS2 Gradio server) and streams
 * synthesized WAV audio with real-time RMS amplitude tracking for Live2D/VRM lip-sync.
 */

export type HololiveTtsLanguage = "EN" | "JP" | "ZH";

export interface HololiveTtsVoice {
  id: string;
  label: string;
  modelName: string;
  modelPath: string;
  speaker: string;
  primaryLang: HololiveTtsLanguage;
  styles: readonly string[];
}

export const DEFAULT_HOLOLIVE_SPACE_URL = "https://kit-lemonfoot-hololive-style-bert-vits2.hf.space";

/** Curated verified Hololive EN & JP voices from Kit-Lemonfoot/Hololive-Style-Bert-VITS2. */
export const HOLOLIVE_TTS_VOICES: readonly HololiveTtsVoice[] = [
  {
    id: "gura",
    label: "Gawr Gura (EN)",
    modelName: "SBV2_HoloHi",
    modelPath: "model_assets/SBV2_HoloHi/SBV2_HoloHi.safetensors",
    speaker: "GawrGura",
    primaryLang: "EN",
    styles: ["Neutral"],
  },
  {
    id: "fauna",
    label: "Ceres Fauna (EN)",
    modelName: "SBV2_HoloHi",
    modelPath: "model_assets/SBV2_HoloHi/SBV2_HoloHi.safetensors",
    speaker: "CeresFauna",
    primaryLang: "EN",
    styles: ["Neutral"],
  },
  {
    id: "calli",
    label: "Mori Calliope (EN)",
    modelName: "SBV2_HoloLow",
    modelPath: "model_assets/SBV2_HoloLow/SBV2_HoloLow.safetensors",
    speaker: "MoriCalliope",
    primaryLang: "EN",
    styles: ["Neutral"],
  },
  {
    id: "kronii",
    label: "Ouro Kronii (EN)",
    modelName: "SBV2_HoloLow",
    modelPath: "model_assets/SBV2_HoloLow/SBV2_HoloLow.safetensors",
    speaker: "OuroKronii",
    primaryLang: "EN",
    styles: ["Neutral"],
  },
  {
    id: "nerissa",
    label: "Nerissa Ravencroft (EN)",
    modelName: "SBV2_HoloLow",
    modelPath: "model_assets/SBV2_HoloLow/SBV2_HoloLow.safetensors",
    speaker: "NerissaRavencroft",
    primaryLang: "EN",
    styles: ["Neutral"],
  },
  {
    id: "ina",
    label: "Ninomae Ina'nis (EN)",
    modelName: "SBV2_HoloHi",
    modelPath: "model_assets/SBV2_HoloHi/SBV2_HoloHi.safetensors",
    speaker: "NinomaeInanis",
    primaryLang: "EN",
    styles: ["Neutral"],
  },
  {
    id: "amelia",
    label: "Amelia Watson (EN)",
    modelName: "SBV2_HoloHi",
    modelPath: "model_assets/SBV2_HoloHi/SBV2_HoloHi.safetensors",
    speaker: "AmeliaWatson",
    primaryLang: "EN",
    styles: ["Neutral"],
  },
  {
    id: "kiara",
    label: "Takanashi Kiara (EN)",
    modelName: "SBV2_TakanashiKiara",
    modelPath: "model_assets/SBV2_TakanashiKiara/SBV2_TakanashiKiara.safetensors",
    speaker: "TakanashiKiara",
    primaryLang: "EN",
    styles: ["Neutral"],
  },
  {
    id: "irys",
    label: "IRyS (EN)",
    modelName: "SBV2_HoloHi",
    modelPath: "model_assets/SBV2_HoloHi/SBV2_HoloHi.safetensors",
    speaker: "IRyS",
    primaryLang: "EN",
    styles: ["Neutral"],
  },
  {
    id: "mumei",
    label: "Nanashi Mumei (EN)",
    modelName: "SBV2_HoloHi",
    modelPath: "model_assets/SBV2_HoloHi/SBV2_HoloHi.safetensors",
    speaker: "NanashiMumei",
    primaryLang: "EN",
    styles: ["Neutral"],
  },
  {
    id: "baelz",
    label: "Hakos Baelz (EN)",
    modelName: "SBV2_HoloAus",
    modelPath: "model_assets/SBV2_HoloAus/SBV2_HoloAus.safetensors",
    speaker: "HakosBaelz",
    primaryLang: "EN",
    styles: ["Neutral"],
  },
  {
    id: "shiori",
    label: "Shiori Novella (EN)",
    modelName: "SBV2_HoloHi",
    modelPath: "model_assets/SBV2_HoloHi/SBV2_HoloHi.safetensors",
    speaker: "ShioriNovella",
    primaryLang: "EN",
    styles: ["Neutral"],
  },
  {
    id: "bijou",
    label: "Koseki Bijou (EN)",
    modelName: "SBV2_KosekiBijou",
    modelPath: "model_assets/SBV2_KosekiBijou/SBV2_KosekiBijou.safetensors",
    speaker: "KosekiBijou",
    primaryLang: "EN",
    styles: ["Neutral"],
  },
  {
    id: "suisei",
    label: "Hoshimachi Suisei (JP)",
    modelName: "SBV2_HoloJPTest2",
    modelPath: "model_assets/SBV2_HoloJPTest2/SBV2_HoloJPTest2.safetensors",
    speaker: "HoshimachiSuisei",
    primaryLang: "JP",
    styles: ["Neutral"],
  },
  {
    id: "pekora",
    label: "Usada Pekora (JP)",
    modelName: "SBV2_UsadaPekora",
    modelPath: "model_assets/SBV2_UsadaPekora/SBV2_UsadaPekora.safetensors",
    speaker: "UsadaPekora",
    primaryLang: "JP",
    styles: ["Neutral"],
  },
  {
    id: "fubuki",
    label: "Shirakami Fubuki (JP)",
    modelName: "SBV2_HoloJPTest3",
    modelPath: "model_assets/SBV2_HoloJPTest3/SBV2_HoloJPTest3.safetensors",
    speaker: "ShirakamiFubuki",
    primaryLang: "JP",
    styles: ["Neutral"],
  },
  {
    id: "miko",
    label: "Sakura Miko (JP)",
    modelName: "SBV2_HoloJPBaby",
    modelPath: "model_assets/SBV2_HoloJPBaby/SBV2_HoloJPBaby.safetensors",
    speaker: "SakuraMiko",
    primaryLang: "JP",
    styles: ["Neutral"],
  },
  {
    id: "aqua",
    label: "Minato Aqua (JP)",
    modelName: "SBV2_HoloJPTest2",
    modelPath: "model_assets/SBV2_HoloJPTest2/SBV2_HoloJPTest2.safetensors",
    speaker: "MinatoAqua",
    primaryLang: "JP",
    styles: ["Neutral"],
  },
  {
    id: "okayu",
    label: "Nekomata Okayu (JP)",
    modelName: "SBV2_HoloJPTest",
    modelPath: "model_assets/SBV2_HoloJPTest/SBV2_HoloJPTest.safetensors",
    speaker: "NekomataOkayu",
    primaryLang: "JP",
    styles: ["Neutral"],
  },
  {
    id: "ayame",
    label: "Nakiri Ayame (JP)",
    modelName: "SBV2_HoloJPTest2",
    modelPath: "model_assets/SBV2_HoloJPTest2/SBV2_HoloJPTest2.safetensors",
    speaker: "NakiriAyame",
    primaryLang: "JP",
    styles: ["Neutral"],
  },
];

export function normalizeSpaceUrl(raw: string): string {
  const trimmed = raw.trim().replace(/\/+$/, "");
  if (!trimmed) return DEFAULT_HOLOLIVE_SPACE_URL;
  const parsed = new URL(trimmed);
  if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
    throw new Error("Style-Bert-VITS2 URL must use http:// or https://");
  }
  return parsed.origin + parsed.pathname.replace(/\/+$/, "");
}

/** Parse a Gradio 4 `/call/tts_fn/{event_id}` SSE response body to extract the generated audio URL. */
export function parseGradioSseAudioUrl(sseText: string, baseUrl: string): { audioUrl: string; message: string } {
  let lastEvent = "";
  const lines = sseText.split(/\r?\n/);
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (line.startsWith("event:")) {
      lastEvent = line.slice(6).trim();
      continue;
    }
    if (!line.startsWith("data:")) continue;
    const jsonPart = line.slice(5).trim();
    if (lastEvent === "error") {
      throw new Error(`Style-Bert-VITS2 Space error: ${jsonPart || "synthesis failed"}`);
    }
    if (lastEvent !== "complete") continue;
    let parsed: unknown;
    try {
      parsed = JSON.parse(jsonPart);
    } catch {
      continue;
    }
    if (!Array.isArray(parsed)) continue;
    const message = typeof parsed[0] === "string" ? parsed[0] : "";
    const fileObj = parsed[1] as { url?: string; path?: string } | null | undefined;
    const rawUrl = fileObj?.url || (fileObj?.path ? `${baseUrl}/file=${fileObj.path}` : "");
    if (!rawUrl) {
      throw new Error(message || "Style-Bert-VITS2 returned no audio.");
    }
    return { audioUrl: rawUrl, message };
  }
  throw new Error("Style-Bert-VITS2 stream ended without an audio result.");
}

export interface HololiveTtsOptions {
  text: string;
  voice: HololiveTtsVoice;
  language?: HololiveTtsLanguage;
  style?: string;
  styleWeight?: number;
  lengthScale?: number;
  spaceUrl?: string;
  signal?: AbortSignal;
}

export async function synthesizeHololiveTts(
  opts: HololiveTtsOptions,
): Promise<{ audioBlob: Blob; audioUrl: string; message: string }> {
  const text = opts.text.trim();
  if (text.length < 2) {
    throw new Error("Enter at least 2 characters to synthesize.");
  }
  const baseUrl = normalizeSpaceUrl(opts.spaceUrl ?? DEFAULT_HOLOLIVE_SPACE_URL);
  const clipped = baseUrl.includes(".hf.space") ? text.slice(0, 150) : text;
  const language = opts.language ?? opts.voice.primaryLang;

  const payload = {
    data: [
      opts.voice.modelName,
      opts.voice.modelPath,
      clipped,
      language,
      null, // reference_audio_path
      0.2, // sdp_ratio
      0.6, // noise_scale
      0.8, // noise_scale_w
      opts.lengthScale ?? 1.0,
      true, // line_split
      0.5, // split_interval
      "", // assist_text
      0.7, // assist_text_weight
      false, // use_assist_text
      opts.style ?? "Neutral",
      opts.styleWeight ?? 3.0,
      "", // kata_tone_json_str
      false, // use_tone
      opts.voice.speaker,
    ],
  };

  const joinRes = await fetch(`${baseUrl}/call/tts_fn`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal: opts.signal,
  });
  if (!joinRes.ok) {
    throw new Error(`Style-Bert-VITS2 Space returned HTTP ${joinRes.status}`);
  }
  const joinJson = (await joinRes.json()) as { event_id?: string };
  if (!joinJson.event_id) {
    throw new Error("Style-Bert-VITS2 Space returned no event_id.");
  }

  const sseRes = await fetch(`${baseUrl}/call/tts_fn/${encodeURIComponent(joinJson.event_id)}`, {
    signal: opts.signal,
  });
  if (!sseRes.ok) {
    throw new Error(`Style-Bert-VITS2 stream returned HTTP ${sseRes.status}`);
  }
  const sseText = await sseRes.text();
  const { audioUrl, message } = parseGradioSseAudioUrl(sseText, baseUrl);

  const audioRes = await fetch(audioUrl, { signal: opts.signal });
  if (!audioRes.ok) {
    throw new Error(`Failed to fetch synthesized WAV (HTTP ${audioRes.status}).`);
  }
  const audioBlob = await audioRes.blob();
  return { audioBlob, audioUrl, message };
}

/**
 * Play a synthesized audio Blob through Web Audio API while emitting 60fps normalized
 * mouth openness (0..1) for synchronized Live2D/VRM lip-sync (Open-LLM-VTuber style).
 */
export async function playAudioWithLipSync(
  blob: Blob,
  onMouthLevel: (mouth01: number) => void,
  signal?: AbortSignal,
): Promise<void> {
  const Ctx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new Ctx();
  try {
    const ab = await blob.arrayBuffer();
    const audioBuffer = await ctx.decodeAudioData(ab);
    if (signal?.aborted) return;

    const source = ctx.createBufferSource();
    source.buffer = audioBuffer;
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 512;
    analyser.smoothingTimeConstant = 0.45;
    source.connect(analyser);
    analyser.connect(ctx.destination);

    const timeBuf = new Float32Array(analyser.fftSize);
    let rafId = 0;
    let active = true;

    const tick = () => {
      if (!active) return;
      analyser.getFloatTimeDomainData(timeBuf);
      let sumSq = 0;
      for (let i = 0; i < timeBuf.length; i++) {
        const s = timeBuf[i] ?? 0;
        sumSq += s * s;
      }
      const rms = Math.sqrt(sumSq / timeBuf.length);
      const mouth = Math.max(0, Math.min(1, (rms - 0.012) * 5.2));
      onMouthLevel(mouth);
      rafId = requestAnimationFrame(tick);
    };

    await new Promise<void>((resolve) => {
      const cleanup = () => {
        active = false;
        if (rafId) cancelAnimationFrame(rafId);
        onMouthLevel(0);
        resolve();
      };
      source.onended = cleanup;
      signal?.addEventListener(
        "abort",
        () => {
          try {
            source.stop();
          } catch {
            // Already stopped
          }
          cleanup();
        },
        { once: true },
      );
      source.start();
      rafId = requestAnimationFrame(tick);
    });
  } finally {
    onMouthLevel(0);
    await ctx.close().catch(() => {});
  }
}
