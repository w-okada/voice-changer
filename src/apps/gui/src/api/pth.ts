// 声のモデル (.pth) の種類を、ブラウザの中でファイルから読む (送る前に画面へ出すため)。
//
// .pth は zip で、その中の data.pkl (pickle) に設定が入っている。ここでは data.pkl だけを取り出し、pickle の命令を
// 「値を積むだけ」の小さな解釈器でたどる。関数の呼び出しや型の生成は実行せず、印 (名前と引数) として持つだけなので、
// ファイルの中身がコードとして動くことはない。重みの本体 (data/ 以下) は読まない。
// 読めなかったときは null を返す。登録できるかどうかの最終的な検査は、取り込み時にサーバが行う。

/** ファイルから読んだ、声のモデルの種類。 */
export interface PthInfo {
  /** "v1" / "v2"。 */
  version: string | null;
  sampleRate: number | null;
  hasF0: boolean;
  nSpeakers: number | null;
  /** 学習に使われた特徴抽出モデル (.pth に記載が無ければ null = ContentVec)。 */
  embedder: string | null;
  /** ボコーダ (.pth に記載が無ければ null = HiFi-GAN)。 */
  vocoder: string | null;
}

/** サーバが扱える特徴抽出モデル (Applio の表記)。 */
export const KNOWN_EMBEDDERS = [
  "contentvec",
  "chinese-hubert-base",
  "japanese-hubert-base",
  "korean-hubert-base",
  "spin",
  "spin-v2",
];

/** サーバが扱えるボコーダ (Applio の表記)。 */
export const KNOWN_VOCODERS = ["HiFi-GAN", "RefineGAN"];

/** 登録できない理由 (登録できそうなら null)。サーバの検査と同じ条件。 */
export function pthProblem(info: PthInfo): string | null {
  if (info.version !== "v2") return `RVC ${info.version ?? "?"}`;
  if (info.vocoder !== null && !KNOWN_VOCODERS.includes(info.vocoder)) return `vocoder: ${info.vocoder}`;
  if (info.vocoder === "RefineGAN" && !info.hasF0) return "RefineGAN, F0 = 0";
  if (info.embedder !== null && !KNOWN_EMBEDDERS.includes(info.embedder)) return `embedder: ${info.embedder}`;
  const rates = info.vocoder === "RefineGAN" ? [24000, 32000, 40000, 48000] : [32000, 40000, 48000];
  if (info.sampleRate !== null && !rates.includes(info.sampleRate)) return `${info.sampleRate} Hz`;
  return null;
}

const MAX_PICKLE_BYTES = 32 << 20;

async function bytes(file: Blob, start: number, end: number): Promise<DataView> {
  return new DataView(await file.slice(start, end).arrayBuffer());
}

function u64(v: DataView, at: number): number {
  return v.getUint32(at, true) + v.getUint32(at + 4, true) * 4294967296;
}

/** zip の中の `…/data.pkl` を取り出す。 */
async function readPickle(file: Blob): Promise<Uint8Array | null> {
  const tailStart = Math.max(0, file.size - 65557 - 20);
  const tail = await bytes(file, tailStart, file.size);
  let eocd = -1;
  for (let i = tail.byteLength - 22; i >= 0; i--) {
    if (tail.getUint32(i, true) === 0x06054b50) {
      eocd = i;
      break;
    }
  }
  if (eocd < 0) return null;
  let count = tail.getUint16(eocd + 10, true);
  let size = tail.getUint32(eocd + 12, true);
  let offset = tail.getUint32(eocd + 16, true);
  if (offset === 0xffffffff || size === 0xffffffff || count === 0xffff) {
    // zip64: EOCD の直前にある案内から、本当の位置を読む
    if (eocd < 20 || tail.getUint32(eocd - 20, true) !== 0x07064b50) return null;
    const at = u64(tail, eocd - 20 + 8);
    const rec = await bytes(file, at, at + 56);
    if (rec.byteLength < 56 || rec.getUint32(0, true) !== 0x06064b50) return null;
    count = u64(rec, 32);
    size = u64(rec, 40);
    offset = u64(rec, 48);
  }
  if (size > 64 << 20 || offset + size > file.size) return null;
  const cd = await bytes(file, offset, offset + size);
  const text = new TextDecoder();
  let p = 0;
  for (let n = 0; n < count && p + 46 <= cd.byteLength; n++) {
    if (cd.getUint32(p, true) !== 0x02014b50) return null;
    const method = cd.getUint16(p + 10, true);
    let packed = cd.getUint32(p + 20, true);
    let plain = cd.getUint32(p + 24, true);
    const nameLen = cd.getUint16(p + 28, true);
    const extraLen = cd.getUint16(p + 30, true);
    const commentLen = cd.getUint16(p + 32, true);
    let local = cd.getUint32(p + 42, true);
    const name = text.decode(new Uint8Array(cd.buffer, cd.byteOffset + p + 46, nameLen));
    // zip64 の追加欄: 0xffffffff になっている項目の本当の値が、この順に並ぶ
    let e = p + 46 + nameLen;
    const extraEnd = e + extraLen;
    while (e + 4 <= extraEnd) {
      const id = cd.getUint16(e, true);
      const len = cd.getUint16(e + 2, true);
      if (id === 1) {
        let q = e + 4;
        if (plain === 0xffffffff) {
          plain = u64(cd, q);
          q += 8;
        }
        if (packed === 0xffffffff) {
          packed = u64(cd, q);
          q += 8;
        }
        if (local === 0xffffffff) local = u64(cd, q);
      }
      e += 4 + len;
    }
    p = extraEnd + commentLen;
    if (name !== "data.pkl" && !name.endsWith("/data.pkl")) continue;
    if (packed > MAX_PICKLE_BYTES || plain > MAX_PICKLE_BYTES) return null;
    const head = await bytes(file, local, local + 30);
    if (head.byteLength < 30 || head.getUint32(0, true) !== 0x04034b50) return null;
    const start = local + 30 + head.getUint16(26, true) + head.getUint16(28, true);
    const body = file.slice(start, start + packed);
    if (method === 0) return new Uint8Array(await body.arrayBuffer());
    if (method !== 8) return null;
    const stream = body.stream().pipeThrough(new DecompressionStream("deflate-raw"));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }
  return null;
}

// ---- pickle ----
// 値: 数・文字列・真偽・null はそのまま。辞書は Map、リストとタプルは配列。
// 型や関数の名前は Global、その呼び出し (REDUCE / NEWOBJ) は Call、外部の実体 (重み) は Persistent として持つだけ。
class Global {
  name: string;
  constructor(name: string) {
    this.name = name;
  }
}
class Call {
  fn: unknown;
  args: unknown;
  constructor(fn: unknown, args: unknown) {
    this.fn = fn;
    this.args = args;
  }
}
class Persistent {}
const MARK = Symbol("mark");

function unpickle(data: Uint8Array): unknown {
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const text = new TextDecoder();
  const stack: unknown[] = [];
  const memo = new Map<number, unknown>();
  let p = 0;
  const need = (n: number) => {
    if (p + n > data.length) throw new Error("truncated pickle");
  };
  const str = (n: number) => {
    need(n);
    const s = text.decode(data.subarray(p, p + n));
    p += n;
    return s;
  };
  const line = () => {
    const end = data.indexOf(10, p);
    if (end < 0) throw new Error("truncated pickle");
    const s = text.decode(data.subarray(p, end));
    p = end + 1;
    return s;
  };
  const pop = () => {
    if (stack.length === 0) throw new Error("pickle stack underflow");
    return stack.pop();
  };
  const popMark = () => {
    const at = stack.lastIndexOf(MARK);
    if (at < 0) throw new Error("pickle mark missing");
    return stack.splice(at).slice(1);
  };
  const top = () => stack[stack.length - 1];
  const setItems = (target: unknown, items: unknown[]) => {
    if (!(target instanceof Map)) return; // 型の印 (OrderedDict 以外) への代入は捨てる
    for (let i = 0; i + 1 < items.length; i += 2) target.set(items[i], items[i + 1]);
  };
  for (let steps = 0; steps < 5_000_000; steps++) {
    need(1);
    const op = view.getUint8(p++);
    switch (op) {
      case 0x80: // PROTO
        p += 1;
        break;
      case 0x95: // FRAME
        p += 8;
        break;
      case 0x2e: // STOP
        return pop();
      case 0x7d: // EMPTY_DICT
        stack.push(new Map());
        break;
      case 0x5d: // EMPTY_LIST
      case 0x29: // EMPTY_TUPLE
        stack.push([]);
        break;
      case 0x28: // MARK
        stack.push(MARK);
        break;
      case 0x71: // BINPUT
        need(1);
        memo.set(view.getUint8(p++), top());
        break;
      case 0x72: // LONG_BINPUT
        need(4);
        memo.set(view.getUint32(p, true), top());
        p += 4;
        break;
      case 0x94: // MEMOIZE
        memo.set(memo.size, top());
        break;
      case 0x68: // BINGET
        need(1);
        stack.push(memo.get(view.getUint8(p++)));
        break;
      case 0x6a: // LONG_BINGET
        need(4);
        stack.push(memo.get(view.getUint32(p, true)));
        p += 4;
        break;
      case 0x58: // BINUNICODE
      case 0x54: {
        // BINSTRING
        need(4);
        const n = view.getUint32(p, true);
        p += 4;
        stack.push(str(n));
        break;
      }
      case 0x8c: // SHORT_BINUNICODE
      case 0x55: {
        // SHORT_BINSTRING
        need(1);
        const n = view.getUint8(p++);
        stack.push(str(n));
        break;
      }
      case 0x8d: {
        // BINUNICODE8
        need(8);
        const n = u64(view, p);
        p += 8;
        stack.push(str(n));
        break;
      }
      case 0x4a: // BININT
        need(4);
        stack.push(view.getInt32(p, true));
        p += 4;
        break;
      case 0x4b: // BININT1
        need(1);
        stack.push(view.getUint8(p++));
        break;
      case 0x4d: // BININT2
        need(2);
        stack.push(view.getUint16(p, true));
        p += 2;
        break;
      case 0x8a: {
        // LONG1 (符号つき、リトルエンディアン)
        need(1);
        const n = view.getUint8(p++);
        need(n);
        let v = 0;
        for (let i = n - 1; i >= 0; i--) v = v * 256 + view.getUint8(p + i);
        if (n > 0 && view.getUint8(p + n - 1) & 0x80) v -= 2 ** (8 * n);
        p += n;
        stack.push(v);
        break;
      }
      case 0x47: // BINFLOAT
        need(8);
        stack.push(view.getFloat64(p, false));
        p += 8;
        break;
      case 0x88: // NEWTRUE
        stack.push(true);
        break;
      case 0x89: // NEWFALSE
        stack.push(false);
        break;
      case 0x4e: // NONE
        stack.push(null);
        break;
      case 0x74: // TUPLE
      case 0x6c: // LIST
        stack.push(popMark());
        break;
      case 0x85: // TUPLE1
        stack.push([pop()]);
        break;
      case 0x86: {
        // TUPLE2
        const b = pop();
        stack.push([pop(), b]);
        break;
      }
      case 0x87: {
        // TUPLE3
        const c = pop();
        const b = pop();
        stack.push([pop(), b, c]);
        break;
      }
      case 0x64: {
        // DICT
        const items = popMark();
        const d = new Map();
        setItems(d, items);
        stack.push(d);
        break;
      }
      case 0x73: {
        // SETITEM
        const value = pop();
        const key = pop();
        setItems(top(), [key, value]);
        break;
      }
      case 0x75: {
        // SETITEMS
        const items = popMark();
        setItems(top(), items);
        break;
      }
      case 0x61: {
        // APPEND
        const value = pop();
        const list = top();
        if (Array.isArray(list)) list.push(value);
        break;
      }
      case 0x65: {
        // APPENDS
        const items = popMark();
        const list = top();
        if (Array.isArray(list)) list.push(...items);
        break;
      }
      case 0x63: {
        // GLOBAL
        const module = line();
        stack.push(new Global(`${module}.${line()}`));
        break;
      }
      case 0x93: {
        // STACK_GLOBAL
        const name = pop();
        stack.push(new Global(`${String(pop())}.${String(name)}`));
        break;
      }
      case 0x52: // REDUCE
      case 0x81: {
        // NEWOBJ
        const args = pop();
        const fn = pop();
        // OrderedDict() は辞書として扱う (公式の RVC が書く重みの入れ物)
        stack.push(
          fn instanceof Global && fn.name === "collections.OrderedDict" ? new Map() : new Call(fn, args),
        );
        break;
      }
      case 0x62: // BUILD (状態の設定は捨てる)
        pop();
        break;
      case 0x51: // BINPERSID
        pop();
        stack.push(new Persistent());
        break;
      default:
        throw new Error(`unsupported pickle opcode 0x${op.toString(16)}`);
    }
  }
  throw new Error("pickle too long");
}

/** 声のモデルのファイルから種類を読む。RVC のモデルとして読めなければ null。 */
export async function inspectPth(file: Blob): Promise<PthInfo | null> {
  try {
    const pickle = await readPickle(file);
    if (!pickle) return null;
    const root = unpickle(pickle);
    if (!(root instanceof Map)) return null;
    const config: unknown = root.get("config");
    const weight: unknown = root.get("weight");
    if (!Array.isArray(config) || !(weight instanceof Map)) return null;
    const text = (key: string) => {
      const v: unknown = root.get(key);
      return typeof v === "string" ? v : null;
    };
    // サンプリング周波数: config の最後 (Hz、または "48k" のような表記)。無ければ "sr"
    const rate = (v: unknown): number | null => {
      if (typeof v === "number") return v;
      const m = typeof v === "string" ? /^(\d+)k$/.exec(v) : null;
      return m ? Number(m[1]) * 1000 : null;
    };
    // 話者数: 話者の埋め込み表の行数 (テンソルは「復元の呼び出し」の印で、引数の 3 番目が形)
    const speakers = () => {
      const t: unknown = weight.get("emb_g.weight");
      const shape: unknown = t instanceof Call && Array.isArray(t.args) ? t.args[2] : null;
      const n: unknown = Array.isArray(shape) ? shape[0] : null;
      return typeof n === "number" ? n : null;
    };
    const f0: unknown = root.has("f0") ? root.get("f0") : 1;
    return {
      version: text("version"),
      sampleRate: rate(config[config.length - 1]) ?? rate(root.get("sr")),
      hasF0: f0 === 1 || f0 === true,
      nSpeakers: speakers(),
      embedder: text("embedder_model"),
      vocoder: text("vocoder"),
    };
  } catch {
    return null;
  }
}
