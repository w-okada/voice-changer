import { describe, expect, it } from "vitest";
import {
  DEFAULT_HOLOLIVE_SPACE_URL,
  HOLOLIVE_TTS_VOICES,
  normalizeSpaceUrl,
  parseGradioSseAudioUrl,
} from "./hololiveTtsClient";
import { parseCompanionReply } from "./vtuberCompanion";
import {
  DEFAULT_LOCAL_FISH_SPEECH_URL,
  inferReferenceHintFromFilename,
  normalizeFishSpeechUrl,
} from "./fishSpeechClient";

describe("Hololive Style-Bert-VITS2 TTS client", () => {
  it("exposes curated EN and JP Hololive neural voices with valid safetensors paths", () => {
    expect(HOLOLIVE_TTS_VOICES.length).toBeGreaterThanOrEqual(20);
    expect(HOLOLIVE_TTS_VOICES.some((v) => v.speaker === "GawrGura" && v.primaryLang === "EN")).toBe(true);
    expect(HOLOLIVE_TTS_VOICES.some((v) => v.speaker === "HoshimachiSuisei" && v.primaryLang === "JP")).toBe(true);
    for (const v of HOLOLIVE_TTS_VOICES) {
      expect(v.modelPath).toMatch(/\.safetensors$/);
    }
  });

  it("normalizes Space URLs and rejects unsafe schemes", () => {
    expect(normalizeSpaceUrl("")).toBe(DEFAULT_HOLOLIVE_SPACE_URL);
    expect(normalizeSpaceUrl("https://example.hf.space///")).toBe("https://example.hf.space");
    expect(() => normalizeSpaceUrl("javascript:alert(1)")).toThrow(/http/);
  });

  it("parses Gradio 4 SSE complete events cleanly", () => {
    const sse = [
      "event: generating",
      "data: null",
      "",
      "event: complete",
      'data: ["Success, time: 2.1s.", {"url": "https://kit-lemonfoot-hololive-style-bert-vits2.hf.space/file=/tmp/gradio/abc/audio.wav"}, ""]',
    ].join("\n");
    const parsed = parseGradioSseAudioUrl(sse, DEFAULT_HOLOLIVE_SPACE_URL);
    expect(parsed.audioUrl).toContain("/file=/tmp/gradio/abc/audio.wav");
    expect(parsed.message).toContain("Success");
  });

  it("throws descriptive errors on Gradio SSE error events", () => {
    const sse = "event: error\ndata: \"Character limit exceeded\"\n";
    expect(() => parseGradioSseAudioUrl(sse, DEFAULT_HOLOLIVE_SPACE_URL)).toThrow(/Space error/);
  });
});

describe("Open-LLM-VTuber companion emotion parser", () => {
  it("extracts emotion tags and cleans spoken text for TTS", () => {
    expect(parseCompanionReply("[happy] Welcome back to the stream!")).toEqual({
      spokenText: "Welcome back to the stream!",
      emotion: "happy",
    });
    expect(parseCompanionReply("[surprised] Wait, really?! [blush]")).toEqual({
      spokenText: "Wait, really?!",
      emotion: "happy",
    });
    expect(parseCompanionReply("Just a normal greeting.")).toEqual({
      spokenText: "Just a normal greeting.",
      emotion: "neutral",
    });
  });
});

describe("Free self-hosted Fish Speech zero-shot client", () => {
  it("normalizes local Fish Speech URLs and blocks unsafe schemes", () => {
    expect(normalizeFishSpeechUrl("")).toBe(DEFAULT_LOCAL_FISH_SPEECH_URL);
    expect(normalizeFishSpeechUrl("http://127.0.0.1:8080///")).toBe("http://127.0.0.1:8080");
    expect(() => normalizeFishSpeechUrl("file:///etc/passwd")).toThrow(/http/);
  });

  it("infers character name & transcript hint from Fish Audio exported filenames", () => {
    expect(
      inferReferenceHintFromFilename(
        "Hinata-2026-12-01-18-24-Hi-Neo-Red-,-I-am-Hinata-Hyuga.-I-though-you-loo.mp3",
      ),
    ).toEqual({
      name: "Hinata",
      suggestedText: "Hi Neo Red, I am Hinata Hyuga. I though you loo",
    });
    expect(inferReferenceHintFromFilename("Makima_Sample.wav")).toEqual({
      name: "Makima_Sample",
      suggestedText: "",
    });
  });
});
