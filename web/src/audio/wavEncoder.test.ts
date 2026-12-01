import { describe, expect, it } from "vitest";
import { convertBufferViaServer, estimateBufferSpeakerF0Hz } from "./voiceEngine";
import { concatFloat32, encodeWav } from "./wavEncoder";

describe("wavEncoder", () => {
  it("writes a valid 16-bit mono RIFF/WAVE header and clamped PCM samples", async () => {
    const merged = concatFloat32([new Float32Array([0, 0.5]), new Float32Array([-0.5, 1.2])]);
    expect(merged.length).toBe(4);

    const blob = encodeWav(merged, 48000);
    expect(blob.type).toBe("audio/wav");
    const ab = await blob.arrayBuffer();
    expect(ab.byteLength).toBe(44 + 8);

    const view = new DataView(ab);
    const tag = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
    const wave = String.fromCharCode(view.getUint8(8), view.getUint8(9), view.getUint8(10), view.getUint8(11));
    expect(tag).toBe("RIFF");
    expect(wave).toBe("WAVE");
    expect(view.getUint32(24, true)).toBe(48000);
    expect(view.getUint16(34, true)).toBe(16);
    expect(view.getInt16(44 + 6, true)).toBe(32767);
  });

  it("rejects non-positive sample rates", () => {
    expect(() => encodeWav(new Float32Array([0]), 0)).toThrow(/Sample rate/);
  });

  it("estimates uploaded speaker F0 Hz accurately for male and female voice buffers", () => {
    const sr = 48000;
    const makeHarmonicBuffer = (f0Hz: number): AudioBuffer => {
      const len = sr * 1;
      const samples = new Float32Array(len);
      for (let i = 0; i < len; i++) {
        const t = i / sr;
        samples[i] =
          0.45 * Math.sin(2 * Math.PI * f0Hz * t) +
          0.22 * Math.sin(2 * Math.PI * f0Hz * 2 * t) +
          0.12 * Math.sin(2 * Math.PI * f0Hz * 3 * t);
      }
      return {
        length: len,
        duration: 1,
        numberOfChannels: 1,
        sampleRate: sr,
        getChannelData: () => samples,
      } as unknown as AudioBuffer;
    };

    const maleHz = estimateBufferSpeakerF0Hz(makeHarmonicBuffer(120));
    const femaleHz = estimateBufferSpeakerF0Hz(makeHarmonicBuffer(225));
    expect(maleHz).not.toBeNull();
    expect(maleHz!).toBeGreaterThan(112);
    expect(maleHz!).toBeLessThan(128);
    expect(femaleHz).not.toBeNull();
    expect(femaleHz!).toBeGreaterThan(215);
    expect(femaleHz!).toBeLessThan(235);
  });

  it("converts uploaded audio buffers chunk-by-chunk via server bridge and emits decoded PCM", async () => {
    const input = new Float32Array(24000);
    for (let i = 0; i < input.length; i++) input[i] = Math.sin((2 * Math.PI * 180 * i) / 24000) * 0.4;
    let decodedLen = 0;
    let decodedSr = 0;
    const wav = await convertBufferViaServer(
      input,
      24000,
      async (pcm) => ({ output: pcm, rttMs: 5 }),
      undefined,
      (samples, sr) => {
        decodedLen = samples.length;
        decodedSr = sr;
      },
    );
    expect(wav.type).toBe("audio/wav");
    expect(decodedSr).toBe(48000);
    expect(decodedLen).toBe(48000);
  });
});
