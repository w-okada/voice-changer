/**
 * Open-LLM-VTuber inspired AI Companion helper.
 *
 * Calls any OpenAI-compatible or local Ollama `/v1/chat/completions` endpoint,
 * parses `[happy]` / `[sad]` / `[angry]` / `[surprised]` / `[relaxed]` emotion tags,
 * and returns clean spoken text + avatar emotion expression for synchronized TTS lip-sync.
 */

export type CompanionEmotion = "neutral" | "happy" | "sad" | "angry" | "surprised" | "relaxed";

const EMOTION_TAG_RE = /\[(happy|sad|angry|surprised|relaxed|neutral|joy|smile|blush|excited)\]/gi;

export function parseCompanionReply(rawText: string): {
  spokenText: string;
  emotion: CompanionEmotion;
} {
  let emotion: CompanionEmotion = "neutral";
  const matches = Array.from(rawText.matchAll(EMOTION_TAG_RE));
  for (const m of matches) {
    const tag = (m[1] ?? "").toLowerCase();
    if (tag === "joy" || tag === "smile" || tag === "blush" || tag === "excited" || tag === "happy") {
      emotion = "happy";
    } else if (tag === "sad" || tag === "angry" || tag === "surprised" || tag === "relaxed") {
      emotion = tag;
    } else if (tag === "neutral") {
      emotion = "neutral";
    }
  }
  const spokenText = rawText
    .replace(EMOTION_TAG_RE, "")
    .replace(/\s+/g, " ")
    .trim();
  return { spokenText, emotion };
}

export interface CompanionChatRequest {
  endpointUrl: string;
  model: string;
  apiKey?: string;
  characterName: string;
  userMessage: string;
  signal?: AbortSignal;
}

export async function requestCompanionReply(
  req: CompanionChatRequest,
): Promise<{ spokenText: string; emotion: CompanionEmotion }> {
  const base = req.endpointUrl.trim().replace(/\/+$/, "");
  if (!base) {
    throw new Error("Enter an OpenAI-compatible or Ollama endpoint URL (e.g. http://127.0.0.1:11434/v1).");
  }
  const url = base.endsWith("/chat/completions") ? base : `${base}/chat/completions`;
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (req.apiKey?.trim()) {
    headers["Authorization"] = `Bearer ${req.apiKey.trim()}`;
  }

  const res = await fetch(url, {
    method: "POST",
    headers,
    signal: req.signal,
    body: JSON.stringify({
      model: req.model.trim() || "llama3.2",
      max_tokens: 90,
      temperature: 0.75,
      messages: [
        {
          role: "system",
          content:
            `You are ${req.characterName}, a lively VTuber streaming inside KageVox. ` +
            "Reply concisely in 1-2 short natural sentences (under 140 characters). " +
            "Start your reply with one emotion tag: [happy], [surprised], [relaxed], [sad], [angry], or [neutral].",
        },
        { role: "user", content: req.userMessage.trim() },
      ],
    }),
  });
  if (!res.ok) {
    throw new Error(`LLM endpoint returned HTTP ${res.status}`);
  }
  const data = (await res.json()) as {
    choices?: Array<{ message?: { content?: string } }>;
  };
  const content = data.choices?.[0]?.message?.content?.trim();
  if (!content) {
    throw new Error("LLM endpoint returned an empty reply.");
  }
  return parseCompanionReply(content);
}
