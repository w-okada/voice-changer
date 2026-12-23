// このブラウザを音声クライアントにする: マイク (getUserMedia) → AudioWorklet → /ws/audio → 変換結果 → AudioWorklet → スピーカー。
// 画面 (React) には依存しない。サーバとのやりとりは docs/api.md の「WebSocket /ws/audio」のとおり (レート変換はサーバ側)。

/** AudioWorklet の中で動く処理 (別スレッド)。文字列のまま Blob にして読み込む。 */
const WORKLET = `
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    // 約 10 ms ずつまとめて送る (チャンク長より十分小さく、送る回数は多すぎない)
    this.size = Math.round(sampleRate / 100);
    this.buf = new Float32Array(this.size);
    this.fill = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    let i = 0;
    while (i < ch.length) {
      const n = Math.min(ch.length - i, this.size - this.fill);
      this.buf.set(ch.subarray(i, i + n), this.fill);
      this.fill += n;
      i += n;
      if (this.fill === this.size) {
        this.port.postMessage(this.buf, [this.buf.buffer]);
        this.buf = new Float32Array(this.size);
        this.fill = 0;
      }
    }
    return true;
  }
}
// 受け取った音声をためて再生する (ジッタバッファ)。
// 変換結果は 1 チャンク分ずつまとまって届くので、「次の塊が届く直前の残量」(low) がこのバッファの余裕になる。
// - 最初の塊が届いてから余裕の分 (target) と、ゆらぎの見込みの分だけ待って再生を始める (見込みは多めに取り、
//   残量が測れてから詰める)。
// - ふだんの low (直近 5 秒の下から 1 割の値) が target に寄るように、再生の速さを最大 ±0.5 % だけ変える
//   (届く間隔のゆらぎと、送り手と出力デバイスの時計のずれを、音を切らずに吸収する)。合っている間は速さを変えず、
//   サンプルをそのまま出す。
// - 余裕 (target) は、下限 + ゆらぎの分 (ふだんの low を、届く直前の残量がどれだけ下回ったか) + guard。
// - 枯れたら (次の塊が間に合わなかったら) 無音にして、遅れた分だけ余裕 (guard) を増やしてからやり直す。
//   まれな大きな遅れは、この guard で受ける。guard は、使われない時間が続いたら少しずつ戻す。
// - 途切れに数えないもの: 枯れたあと長く届かなかった場合 (変換の停止、エンジンの作り直し)、サーバが入力を捨てた直後、
//   流れ始めてから 2 秒の間 (最初の数チャンクは変換に時間がかかり、届く間隔が落ち着いていない)。これらでは余裕も増やさない。
class Playback extends AudioWorkletProcessor {
  constructor() {
    super();
    this.size = sampleRate * 4;
    this.ring = new Float32Array(this.size);
    this.write = 0;
    this.pos = 0;
    this.count = 0;
    // 余裕 = 下限 (出力 1 回分の 128 サンプル + 4 ms) + ゆらぎの分 + guard (枯れるたびに増やす分)
    this.base = 128 + Math.round(sampleRate * 0.004);
    this.guard = 0;
    this.guardMax = Math.round(sampleRate * 0.15);
    // 届く間隔のゆらぎの見積もり (平均の残量 - ふだんの下限)。最初は 30 ms とみなす
    this.spread = Math.round(sampleRate * 0.03);
    this.playing = false;
    this.hold = -1;
    // 直近 5 秒の「届く直前の残量」(pres) と時刻 (times)。bias は、速さの補正や捨てた分で残量を動かした累計で、
    // 記録した値をいまの残量と比べられるように、足して覚えておく
    this.pres = [];
    this.times = [];
    this.bias = 0;
    this.low = 0;
    this.avg = 0;
    // ふだんの下限 (low) を、届く直前の残量がどれだけ下回ったか。大きく見積もって始め、30 秒で半分の速さで忘れる
    this.tail = this.spread;
    this.ratio = 1;
    this.starvedAt = -1;
    this.lastLow = 0;
    this.guardUsed = -1e9;
    this.settleUntil = 0;
    this.lastDropped = 0;
    this.underruns = 0;
    this.pauses = 0;
    this.drops = 0;
    this.quanta = 0;
    this.peak = 0;
    this.port.onmessage = (e) => this.push(e.data.samples, e.data.dropped);
  }
  // ゆらぎの分は「ふだんの下限より、どれだけ下まで減ったことがあるか」(tail)。1 回だけの大きな遅れを追いかけないよう、
  // 平均と下限の差 (avg - low) の 0.5〜1.5 倍の範囲に収める
  target() {
    const spread = Math.max(0, this.avg - this.low);
    return this.base + this.guard + Math.max(0.5 * spread, Math.min(1.5 * spread, this.tail));
  }
  push(d, dropped) {
    if (this.playing) {
      // 届く直前の残量を覚える (5 秒より古いものは忘れる)
      // 増やした余裕の半分より下まで減ったら、その余裕はまだ要る (戻すのを先へ延ばす)
      if (this.guard > 0 && this.count < this.base + this.guard * 0.5) this.guardUsed = currentTime;
      if (this.pres.length > 0 && this.low - this.count > this.tail) this.tail = this.low - this.count;
      this.pres.push(this.count + this.bias);
      this.times.push(currentTime);
      while (this.times.length > 1 && currentTime - this.times[0] > 5) {
        this.times.shift();
        this.pres.shift();
      }
      this.measure();
    } else if (this.hold < 0) {
      // 再生していないところへ届いた: 余裕の分だけ待ってから始める
      // late = この塊が遅れた分。次の塊がいつもどおりに届けば、その分はそのまま余裕になるので、待つ長さから引く
      let late = 0;
      if (this.starvedAt < 0) {
        this.settleUntil = currentTime + 2;
      } else {
        const gap = currentTime - this.starvedAt;
        if (gap >= 0.4 || dropped !== this.lastDropped) {
          this.pauses++;
          this.settleUntil = currentTime + 2;
        } else {
          late = this.lastLow + gap * sampleRate;
          if (currentTime >= this.settleUntil) {
            // 途切れ: 無音になっていた長さだけ余裕を増やす
            this.underruns++;
            this.guardUsed = currentTime;
            const more = Math.round(gap * sampleRate) + Math.round(sampleRate * 0.003);
            this.guard = Math.min(this.guardMax, this.guard + more);
          }
        }
        this.starvedAt = -1;
      }
      this.pres.length = 0;
      this.times.length = 0;
      this.low = 0;
      this.avg = 0;
      // 遅れが続く場合 (届く時刻がずれたまま) でも枯れないよう、下限の分は必ず待つ
      const want = this.target() + this.spread;
      this.hold = Math.max(this.base, want - late);
      // 次の塊が届くまでの仮の見積もり (届けば、測った値に置き換わる)
      this.low = Math.max(this.hold, want);
      this.avg = this.low;
    }
    this.lastDropped = dropped;
    for (let i = 0; i < d.length; i++) {
      this.ring[this.write] = d[i];
      this.write = this.write + 1 === this.size ? 0 : this.write + 1;
    }
    this.count += d.length;
    if (this.count > this.size - 256) this.skip(this.count - (this.size >> 1));
  }
  // 覚えている残量から、いまの残量に直した「ふだんの下限」(low: 下から 1 割の値) と平均 (avg) を出す
  measure() {
    const k = this.pres.length;
    if (k === 0) return;
    const sorted = Float64Array.from(this.pres).sort();
    let sum = 0;
    for (let i = 0; i < k; i++) sum += sorted[i];
    this.low = sorted[Math.floor(k * 0.1)] - this.bias;
    this.avg = sum / k - this.bias;
  }
  // 古い方を n サンプル捨てる (たまりすぎたとき)
  skip(n) {
    this.pos = (this.pos + n) % this.size;
    this.count -= n;
    this.bias += n;
    this.measure();
    this.drops++;
  }
  process(_inputs, outputs) {
    const out = outputs[0];
    const n = out[0].length;
    if (!this.playing && this.hold >= 0) {
      this.hold -= n;
      if (this.hold <= 0) {
        this.playing = true;
        this.hold = -1;
        this.ratio = 1;
      }
    }
    if (this.playing) {
      this.tail *= Math.pow(0.5, n / sampleRate / 30);
      // 増やした余裕は、1 分使われなければ、3 分で半分の速さで戻す
      if (currentTime - this.guardUsed > 60) this.guard *= Math.pow(0.5, n / sampleRate / 180);
      const target = this.target();
      let err = this.low - target;
      // たまりすぎ (0.25 秒以上の余り) は、速さでは追いつかないので捨てる
      if (err > sampleRate * 0.25) {
        this.skip(Math.floor(err));
        err = this.low - target;
      }
      const frac = this.pos - Math.floor(this.pos);
      let ratio = 1;
      // 余裕が目標を割っていたらすぐ遅らせる。2 ms 以上余っていたら速めるが、流れ始めてから 3 秒は、
      // 残量の記録が少なく見積もりが甘いので、速めない
      const settled = this.times.length > 1 && currentTime - this.times[0] > 3;
      if (err < -sampleRate * 0.0005 || (settled && err > sampleRate * 0.002)) {
        // 足りないときは強めに (0.5 秒で埋める速さ)、余っているときは緩やかに (2 秒で詰める速さ)
        ratio = 1 + Math.max(-0.005, Math.min(0.005, err / (sampleRate * (err < 0 ? 0.5 : 2))));
      } else if (frac > 0) {
        // 合っている: 読む位置をサンプルの境目まで進めて、あとはそのまま出す
        ratio = 1 + Math.min(1 - frac, n * 0.0005) / n;
      }
      const need = n * ratio + 3;
      if (this.count < need) {
        // 枯れた: 残りを出し切って止める
        const have = Math.max(0, Math.floor(this.count));
        let p = Math.floor(this.pos);
        for (let i = 0; i < have; i++) {
          const v = this.ring[p];
          p = p + 1 === this.size ? 0 : p + 1;
          for (let c = 0; c < out.length; c++) out[c][i] = v;
        }
        this.pos = this.write;
        this.count = 0;
        // 実際に測れていたときだけ、枯れる前の下限を覚える (次の塊の遅れの見積もりに使う)
        this.lastLow = this.pres.length >= 3 ? Math.max(0, this.low) : 0;
        this.spread = Math.max(0, Math.min(this.guardMax, this.avg - this.low));
        this.playing = false;
        this.starvedAt = currentTime;
      } else if (ratio === 1 && frac === 0) {
        let p = this.pos;
        for (let i = 0; i < n; i++) {
          const v = this.ring[p];
          p = p + 1 === this.size ? 0 : p + 1;
          if (v > this.peak) this.peak = v;
          else if (-v > this.peak) this.peak = -v;
          for (let c = 0; c < out.length; c++) out[c][i] = v;
        }
        this.pos = p;
        this.count -= n;
      } else {
        // 速さを変えている間は、4 点の補間 (Catmull-Rom) で読む
        const ring = this.ring;
        const size = this.size;
        let pos = this.pos;
        for (let i = 0; i < n; i++) {
          const i0 = Math.floor(pos);
          const f = pos - i0;
          const a = ring[i0 === 0 ? size - 1 : i0 - 1];
          const b = ring[i0];
          const c1 = ring[i0 + 1 >= size ? i0 + 1 - size : i0 + 1];
          const d1 = ring[i0 + 2 >= size ? i0 + 2 - size : i0 + 2];
          const v =
            b + 0.5 * f * (c1 - a + f * (2 * a - 5 * b + 4 * c1 - d1 + f * (3 * (b - c1) + d1 - a)));
          if (v > this.peak) this.peak = v;
          else if (-v > this.peak) this.peak = -v;
          for (let c = 0; c < out.length; c++) out[c][i] = v;
          pos += ratio;
          if (pos >= size) pos -= size;
        }
        const near = Math.round(pos);
        this.pos = Math.abs(pos - near) < 1e-6 ? (near === size ? 0 : near) : pos;
        const used = n * ratio;
        this.count -= used;
        // 速さを変えて余分に進めた分だけ、残量の見積もりもずらす
        this.bias += used - n;
        this.low -= used - n;
        this.avg -= used - n;
      }
      this.ratio = ratio;
    }
    if (++this.quanta % 40 === 0) {
      this.port.postMessage({
        queued: this.playing ? Math.max(0, this.avg) : 0,
        low: this.playing ? Math.max(0, this.low) : 0,
        target: this.target(),
        ratio: this.ratio,
        underruns: this.underruns,
        pauses: this.pauses,
        drops: this.drops,
        peak: this.peak,
      });
      this.peak = 0;
    }
    return true;
  }
}
registerProcessor("vc-capture", Capture);
registerProcessor("vc-playback", Playback);
`;

export interface BrowserAudioSupport {
  /** マイクと AudioWorklet が使えるか。 */
  audio: boolean;
  /**
   * 使えない理由: "insecure" = HTTPS でも localhost でもないページ (ブラウザの制限)、
   * "unsupported" = このブラウザ / アプリの WebView にマイクや AudioWorklet の機能が無い。使えるときは null。
   */
  reason: "insecure" | "unsupported" | null;
  /** 出力デバイスを選べるか (AudioContext.setSinkId。Chromium 系のみ)。 */
  sinkId: boolean;
}

export function browserAudioSupport(): BrowserAudioSupport {
  const api =
    typeof navigator.mediaDevices?.getUserMedia === "function" &&
    typeof AudioWorkletNode !== "undefined" &&
    typeof AudioContext !== "undefined";
  // セキュアコンテキストでないと、ブラウザは mediaDevices そのものを出さない。先にそちらを理由にする
  const reason = !window.isSecureContext ? "insecure" : !api ? "unsupported" : null;
  const audio = reason === null;
  return { audio, reason, sinkId: audio && "setSinkId" in AudioContext.prototype };
}

export interface BrowserDevice {
  id: string;
  label: string;
}

/** このブラウザの入出力デバイス。マイクの許可が出るまでは名前 (label) が空になる。 */
export async function listBrowserDevices(): Promise<{
  inputs: BrowserDevice[];
  outputs: BrowserDevice[];
  /** 名前が取れているか (= マイクの許可が出ているか)。 */
  named: boolean;
}> {
  const all = await navigator.mediaDevices.enumerateDevices();
  const pick = (kind: MediaDeviceKind) =>
    all.filter((d) => d.kind === kind && d.deviceId !== "").map((d) => ({ id: d.deviceId, label: d.label }));
  const inputs = pick("audioinput");
  return { inputs, outputs: pick("audiooutput"), named: inputs.some((d) => d.label !== "") };
}

/** マイクの許可を求める (デバイス名を取れるようにする)。取り込みはすぐ止める。 */
export async function requestMicrophone(): Promise<void> {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  for (const t of stream.getTracks()) t.stop();
}

export interface BrowserAudioOptions {
  /** "ws://host:port" / "wss://host:port" */
  wsBase: string;
  token: string | null;
  inputId: string | null;
  outputId: string | null;
  /** 2 つ目の出力 (モニタ)。null ならなし。 */
  monitorId: string | null;
  /** モニタの音量 (線形)。 */
  monitorGain: number;
  echoCancellation: boolean;
  noiseSuppression: boolean;
  autoGainControl: boolean;
  onStats: (stats: BrowserAudioStats) => void;
  /** 接続が切れた / 失敗した。 */
  onEnd: (error: string | null) => void;
}

export interface BrowserAudioStats {
  inRate: number;
  outRate: number;
  /** 送信の 1 回分 (ms)。 */
  captureBatchMs: number;
  /**
   * 再生バッファ: 次の塊が届く直前の残量の平均 (ms。これが再生側で加わる遅延)、その最小の見積もり、目標にしている余裕。
   */
  playQueueMs: number;
  playLowMs: number;
  playTargetMs: number;
  /** 再生の速さの補正 (1 = そのまま。届く間隔のゆらぎや時計のずれを吸収している間だけ 1 から離れる)。 */
  playRate: number;
  /** 途切れた回数 (次の塊が間に合わず、無音が入った)。変換の停止や作り直しで長く届かなかった分は pauses に数える。 */
  underruns: number;
  pauses: number;
  /** たまりすぎて捨てた回数。 */
  drops: number;
  /** 往復: ブロックの最後の入力を送ってから、変換結果を受け取るまで (ms。サーバの処理時間を含む)。 */
  rttMs: number;
  rttMsMax: number;
  /** ブラウザが報告する出力の遅れ (ms。報告しないブラウザでは 0)。 */
  outputLatencyMs: number;
  frames: number;
  /** 直近の再生のピーク (0〜1)。 */
  peak: number;
  monitor: boolean;
}

type SinkContext = AudioContext & { setSinkId?: (id: string) => Promise<void> };

async function playbackContext(sinkId: string | null): Promise<AudioContext> {
  const ctx: SinkContext = new AudioContext({ latencyHint: "interactive" });
  try {
    if (sinkId && sinkId !== "default" && ctx.setSinkId) await ctx.setSinkId(sinkId);
  } catch (e) {
    // まだ呼び出し側の contexts に入っていないので、ここで閉じる (開いたまま残すと、デバイスを使い続ける)
    void ctx.close();
    throw e;
  }
  return ctx;
}

/** 動いている音声クライアント。`stop()` で止める。 */
export class BrowserAudio {
  private contexts: AudioContext[] = [];
  private stream: MediaStream | null = null;
  private socket: WebSocket | null = null;
  private timer: ReturnType<typeof setInterval> | undefined;
  private stopped = false;
  private monitorGainNode: GainNode | null = null;

  static async start(o: BrowserAudioOptions): Promise<BrowserAudio> {
    const self = new BrowserAudio();
    try {
      await self.run(o);
    } catch (e) {
      self.stop();
      throw e;
    }
    return self;
  }

  setMonitorGain(gain: number) {
    if (this.monitorGainNode) this.monitorGainNode.gain.value = gain;
  }

  private async run(o: BrowserAudioOptions) {
    const module = URL.createObjectURL(new Blob([WORKLET], { type: "text/javascript" }));
    try {
      await this.open(o, module);
    } finally {
      URL.revokeObjectURL(module);
    }
  }

  private async open(o: BrowserAudioOptions, module: string) {
    // ---- 取り込み
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        deviceId: o.inputId ? { exact: o.inputId } : undefined,
        channelCount: 1,
        echoCancellation: o.echoCancellation,
        noiseSuppression: o.noiseSuppression,
        autoGainControl: o.autoGainControl,
      },
    });
    const capture = new AudioContext({ latencyHint: "interactive" });
    this.contexts.push(capture);
    await capture.audioWorklet.addModule(module);
    const captureNode = new AudioWorkletNode(capture, "vc-capture", {
      numberOfInputs: 1,
      numberOfOutputs: 0,
    });
    capture.createMediaStreamSource(this.stream).connect(captureNode);
    // ---- 再生 (主の出力と、あればモニタ)
    const play = await playbackContext(o.outputId);
    this.contexts.push(play);
    await play.audioWorklet.addModule(module);
    const playNode = new AudioWorkletNode(play, "vc-playback", {
      numberOfInputs: 0,
      outputChannelCount: [2],
    });
    playNode.connect(play.destination);
    let monitorNode: AudioWorkletNode | null = null;
    if (o.monitorId) {
      const mon = await playbackContext(o.monitorId);
      this.contexts.push(mon);
      await mon.audioWorklet.addModule(module);
      monitorNode = new AudioWorkletNode(mon, "vc-playback", { numberOfInputs: 0, outputChannelCount: [2] });
      this.monitorGainNode = mon.createGain();
      this.monitorGainNode.gain.value = o.monitorGain;
      monitorNode.connect(this.monitorGainNode).connect(mon.destination);
    }
    // モニタのデバイスのレートが主の出力と違う場合は、主の出力のレートで受けた音をそのまま渡すと速さが変わるので、モニタは使わない
    if (monitorNode && this.contexts[2] && this.contexts[2].sampleRate !== play.sampleRate) {
      monitorNode.disconnect();
      monitorNode = null;
      this.monitorGainNode = null;
      void this.contexts.pop()?.close();
    }

    // ---- WebSocket
    const stats: BrowserAudioStats = {
      inRate: capture.sampleRate,
      outRate: play.sampleRate,
      captureBatchMs: (Math.round(capture.sampleRate / 100) / capture.sampleRate) * 1000,
      playQueueMs: 0,
      playLowMs: 0,
      playTargetMs: 0,
      playRate: 1,
      underruns: 0,
      pauses: 0,
      drops: 0,
      rttMs: 0,
      rttMsMax: 0,
      outputLatencyMs: 0,
      frames: 0,
      peak: 0,
      monitor: monitorNode !== null,
    };
    const socket = new WebSocket(
      `${o.wsBase}/ws/audio${o.token ? `?token=${encodeURIComponent(o.token)}` : ""}`,
    );
    socket.binaryType = "arraybuffer";
    this.socket = socket;
    let ready = false;
    let sentSamples = 0;
    // 送った塊ごとの (ここまでの通し番号, 送った時刻)。往復の計測に使う
    const sent: [number, number][] = [];
    const recent: number[] = [];
    await new Promise<void>((resolve, reject) => {
      socket.onopen = () =>
        socket.send(
          JSON.stringify({
            type: "hello",
            sample_rate: capture.sampleRate,
            format: "f32",
            channels: 1,
            out_sample_rate: play.sampleRate,
            out_format: "f32",
          }),
        );
      socket.onerror = () =>
        reject(new Error("the audio WebSocket could not be opened (another audio client may be connected)"));
      socket.onclose = () => {
        if (!ready)
          reject(
            new Error("the audio WebSocket was closed by the server (another audio client may be connected)"),
          );
        else if (!this.stopped) {
          this.stop();
          o.onEnd("the audio connection was closed");
        }
      };
      socket.onmessage = (event) => {
        if (typeof event.data === "string") {
          const m = JSON.parse(event.data) as { type: string; message?: string };
          if (m.type === "ready") {
            ready = true;
            resolve();
          } else if (m.type === "error") {
            reject(new Error(m.message ?? "the server refused the audio connection"));
          }
          return;
        }
        const buffer = event.data as ArrayBuffer;
        const head = new DataView(buffer);
        const n = head.getUint32(4, true);
        const inputEnd = Number(head.getBigUint64(8, true));
        const dropped = Number(head.getBigUint64(16, true));
        const now = performance.now();
        // このブロックを完成させた入力 (input_end 番目のサンプル) を含む塊を探す: 通し番号が input_end 以上の最初の塊
        while (sent.length > 0 && sent[0]![0] < inputEnd) sent.shift();
        const first = sent[0];
        if (first && first[0] >= inputEnd) {
          recent.push(now - first[1]);
          if (recent.length > 50) recent.shift();
        }
        // 受け取ったバッファをそのまま使い、複製せずに再生側へ渡す (ヘッダの 24 バイトは 4 の倍数)
        const samples = new Float32Array(buffer, 24, n);
        if (monitorNode) {
          const copy = samples.slice();
          monitorNode.port.postMessage({ samples: copy, dropped }, [copy.buffer]);
        }
        playNode.port.postMessage({ samples, dropped }, [samples.buffer]);
        stats.frames++;
      };
    });
    // マイクが抜かれた / 許可が取り消された: 黙って無音を送り続けずに、止めて知らせる
    for (const track of this.stream.getAudioTracks()) {
      track.onended = () => {
        if (this.stopped) return;
        this.stop();
        o.onEnd("the microphone was disconnected or its permission was revoked");
      };
    }
    // 回線が詰まったときに送信待ちをためない上限 (1 秒分)。ためると、メモリが増え続け、遅れも戻らない
    const maxBuffered = capture.sampleRate * Float32Array.BYTES_PER_ELEMENT;
    captureNode.port.onmessage = (e) => {
      const data = e.data as Float32Array;
      if (socket.readyState !== WebSocket.OPEN || socket.bufferedAmount > maxBuffered) return;
      socket.send(data.buffer);
      sentSamples += data.length;
      sent.push([sentSamples, performance.now()]);
      if (sent.length > 2000) sent.shift();
    };
    playNode.port.onmessage = (e) => {
      const d = e.data as {
        queued: number;
        low: number;
        target: number;
        ratio: number;
        underruns: number;
        pauses: number;
        drops: number;
        peak: number;
      };
      const toMs = 1000 / play.sampleRate;
      stats.playQueueMs = d.queued * toMs;
      stats.playLowMs = d.low * toMs;
      stats.playTargetMs = d.target * toMs;
      stats.playRate = d.ratio;
      stats.underruns = d.underruns;
      stats.pauses = d.pauses;
      stats.drops = d.drops;
      stats.peak = d.peak;
    };
    this.timer = setInterval(() => {
      const sorted = [...recent].sort((a, b) => a - b);
      stats.rttMs = sorted.length ? sorted[Math.floor(sorted.length / 2)]! : 0;
      stats.rttMsMax = sorted.length ? sorted[sorted.length - 1]! : 0;
      stats.outputLatencyMs = (play.outputLatency || play.baseLatency || 0) * 1000;
      o.onStats({ ...stats });
    }, 500);
    await Promise.all(this.contexts.map((c) => c.resume()));
  }

  stop() {
    this.stopped = true;
    clearInterval(this.timer);
    this.socket?.close();
    for (const t of this.stream?.getTracks() ?? []) t.stop();
    for (const c of this.contexts) void c.close();
    this.contexts = [];
  }
}
