import { useEffect, useRef } from "react";

type OscilloscopeProps = {
  inputAnalyser: AnalyserNode | null;
  outputAnalyser: AnalyserNode | null;
  running: boolean;
  bypass: boolean;
  lowSpec?: boolean;
};

export function Oscilloscope({
  inputAnalyser,
  outputAnalyser,
  running,
  bypass,
  lowSpec = false,
}: OscilloscopeProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let rafId = 0;
    let lastDrawMs = 0;
    const targetFps = lowSpec ? 12 : 28;
    const minIntervalMs = 1000 / targetFps;
    const waveBuf = new Float32Array(512);
    const inBuf = new Float32Array(512);
    const freqBuf = new Uint8Array(256);

    // Cache CSS palette instead of forcing getComputedStyle() layout recalcs 60x/second
    let trace = "#ff8a3d";
    let dryColor = "#8b93a1";
    let line = "#262b33";
    const refreshPalette = () => {
      const cs = getComputedStyle(document.documentElement);
      trace = cs.getPropertyValue("--trace").trim() || "#ff8a3d";
      dryColor = cs.getPropertyValue("--text-muted").trim() || "#8b93a1";
      line = cs.getPropertyValue("--line").trim() || "#262b33";
    };
    refreshPalette();

    const paintOnce = () => {
      const dpr = lowSpec ? 1 : Math.min(window.devicePixelRatio || 1, 2);
      const w = canvas.clientWidth || 600;
      const h = canvas.clientHeight || 160;
      if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
        canvas.width = w * dpr;
        canvas.height = h * dpr;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      // Grid lines
      ctx.strokeStyle = line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, h / 2);
      ctx.lineTo(w, h / 2);
      for (let i = 1; i < 8; i++) {
        const x = (w / 8) * i;
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
      }
      ctx.stroke();

      if (running && outputAnalyser) {
        outputAnalyser.getByteFrequencyData(freqBuf);
        const barCount = lowSpec ? 24 : 48;
        const barW = w / barCount;
        const binStride = lowSpec ? 4 : 2;
        ctx.fillStyle = bypass ? "rgba(139, 147, 161, 0.16)" : "rgba(255, 138, 61, 0.16)";
        for (let b = 0; b < barCount; b++) {
          const val = (freqBuf[b * binStride] ?? 0) / 255;
          const bh = val * (h * 0.72);
          ctx.fillRect(b * barW + 1, h - bh, Math.max(1, barW - 2), bh);
        }

        const sampleStep = lowSpec ? 2 : 1;
        if (inputAnalyser) {
          inputAnalyser.getFloatTimeDomainData(inBuf);
          ctx.beginPath();
          ctx.strokeStyle = dryColor;
          ctx.globalAlpha = 0.45;
          ctx.lineWidth = 1.3;
          for (let i = 0; i < inBuf.length; i += sampleStep) {
            const x = (i / (inBuf.length - 1)) * w;
            const y = h / 2 + (inBuf[i] ?? 0) * (h * 0.38);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.stroke();
          ctx.globalAlpha = 1;
        }

        outputAnalyser.getFloatTimeDomainData(waveBuf);
        ctx.beginPath();
        ctx.strokeStyle = bypass ? dryColor : trace;
        ctx.lineWidth = 2.1;
        for (let i = 0; i < waveBuf.length; i += sampleStep) {
          const x = (i / (waveBuf.length - 1)) * w;
          const y = h / 2 + (waveBuf[i] ?? 0) * (h * 0.42);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      } else {
        // Static zero-CPU idle carrier trace (drawn once, 0 FPS at idle)
        ctx.beginPath();
        ctx.strokeStyle = trace;
        ctx.globalAlpha = 0.58;
        ctx.lineWidth = 1.65;
        const steps = 120;
        for (let i = 0; i <= steps; i++) {
          const x = (i / steps) * w;
          const t = (i / steps) * Math.PI * 5;
          const env = 0.25 + 0.75 * Math.sin((i / steps) * Math.PI);
          const y = h / 2 + Math.sin(t) * 11 * env + Math.sin(t * 2.1 + 1.2) * 5 * env;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.globalAlpha = 1;
      }
    };

    const observer = new MutationObserver(() => {
      refreshPalette();
      if (!running) paintOnce();
    });
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["data-theme", "class", "style"],
    });

    const onResize = () => {
      if (!running) paintOnce();
    };
    window.addEventListener("resize", onResize, { passive: true });

    // When voice engine is idle or reduced-motion is preferred: paint once and sleep (0% CPU)!
    if (!running || reduceMotion) {
      paintOnce();
      return () => {
        observer.disconnect();
        window.removeEventListener("resize", onResize);
      };
    }

    const tick = (nowMs: number) => {
      if (!document.hidden && nowMs - lastDrawMs >= minIntervalMs) {
        lastDrawMs = nowMs;
        paintOnce();
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);

    return () => {
      if (rafId) cancelAnimationFrame(rafId);
      observer.disconnect();
      window.removeEventListener("resize", onResize);
    };
  }, [inputAnalyser, outputAnalyser, running, bypass, lowSpec]);

  return (
    <canvas
      ref={canvasRef}
      className="scope-canvas"
      aria-label="Realtime audio oscilloscope and frequency analyzer"
    />
  );
}
