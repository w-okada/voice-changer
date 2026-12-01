/**
 * KageVox — Unified Model & Voice Model Fetch Catalog
 * ============================================================================
 * A single, typed, dependency-free registry that the whole studio reads from:
 *
 *   • MODEL_UPSTREAM_SOURCES  — every upstream host we trust (Hugging Face,
 *                               jsDelivr, GitHub, Meta's Piper CDN, …)
 *   • MODEL_FAMILIES          — the Model Hub fetch scope (VRM 3D avatars,
 *                               neural TTS voices, RVC voice conversion, face
 *                               tracking, vocoders)
 *   • VOICE_MODEL_CATEGORIES  — how the Voice Deck groups voice models
 *   • FETCH_JOBS              — every concrete, downloadable model file with
 *                               an https URL, a size estimate, a license tag
 *                               and whether it is fetched into the browser or
 *                               installed into the local Python AI server
 *
 * Everything here is data only (no network calls at import time), so it is
 * safe to consume from React, Vitest, and Node build scripts alike.
 *
 * "Hololive-class" coverage means: the same class of models VTubers like the
 * Hololive talents use on stream — rigged 3D VRM avatars, high-quality anime
 * character neural voices (v-tuber TTS + RVC voice conversion of anime
 * characters) and the browser DSP fallbacks that make them work with zero GPU.
 */

// ---------------------------------------------------------------------------
// 1. Upstream sources
// ---------------------------------------------------------------------------

export type SourceKind = 'huggingface' | 'github' | 'jsdelivr' | 'piper-cdn';

export interface ModelUpstreamSource {
  id: string;
  kind: SourceKind;
  label: string;
  baseUrl: string;
  /** A short, user-facing description of what this upstream contributes. */
  provides: string;
  licenseNote: string;
  /** Every file fetched from the host must be HTTPS and CORS-enabled. */
  cors: boolean;
}

export const MODEL_UPSTREAM_SOURCES: readonly ModelUpstreamSource[] = [
  {
    id: 'hf-wok000-vcclient',
    kind: 'huggingface',
    label: 'Hugging Face · wok000/vcclient_model',
    baseUrl: 'https://huggingface.co/wok000/vcclient_model',
    provides: 'Official VC Client RVC v2 voice models (ONNX + PyTorch) and their FAISS .index files',
    licenseNote: 'Per-model terms_of_use.txt (CC BY-SA 4.0 for JVNV, character-specific otherwise)',
    cors: true,
  },
  {
    id: 'hf-wok000-weights',
    kind: 'huggingface',
    label: 'Hugging Face · wok000/weights + weights_gpl',
    baseUrl: 'https://huggingface.co/wok000/weights',
    provides: 'CREPE pitch trackers (tiny…full) and the ContentVec feature extractor (weights_gpl)',
    licenseNote: 'MIT (model wrappers) / upstream ContentVec license',
    cors: true,
  },
  {
    id: 'hf-kuma6',
    kind: 'huggingface',
    label: 'Hugging Face · Kuma6 (Kuma6/Maki-Zenin, Misa-Amane, Mikasa-Ackerman)',
    baseUrl: 'https://huggingface.co/Kuma6',
    provides: 'Community anime-character RVC v2 PyTorch checkpoints + FAISS indexes',
    licenseNote: 'Community model cards — check each repo before stream use',
    cors: true,
  },
  {
    id: 'hf-community-rvc',
    kind: 'huggingface',
    label: 'Hugging Face · community anime RVC authors',
    baseUrl: 'https://huggingface.co',
    provides: 'Tsuinzues, Tre2003, gorogorogorochan, Kamsaka, liilliliiiliil, mikasa3939 anime RVC zips',
    licenseNote: 'Community model cards — check each repo before stream use',
    cors: true,
  },
  {
    id: 'hf-hololive-community',
    kind: 'huggingface',
    label: 'Hugging Face · Hololive-style community RVC',
    baseUrl: 'https://huggingface.co',
    provides: 'VTuber-styled RVC v2 character checkpoints (Hololive-class stream voices)',
    licenseNote: 'Fan/community models — non-commercial personal use only; no affiliation with COVER Corp.',
    cors: true,
  },
  {
    id: 'hf-rhasspy-piper',
    kind: 'huggingface',
    label: 'Hugging Face · rhasspy/piper-voices',
    baseUrl: 'https://huggingface.co/rhasspy/piper-voices',
    provides: 'Piper neural TTS voices (en_US, en_GB) for on-stream text-to-speech',
    licenseNote: 'Mixed per voice (CC BY 4.0 / CC0 / public domain) — see each voice MODEL_CARD',
    cors: true,
  },
  {
    id: 'jsdelivr-vrm-samples',
    kind: 'jsdelivr',
    label: 'jsDelivr CDN · madjin/vrm-samples',
    baseUrl: 'https://cdn.jsdelivr.net/gh/madjin/vrm-samples@master',
    provides: 'CC0 VRoid 3D VRM avatars (Sendagaya Shino/Shibu, Victoria Rubin, Vivi, Vita, …)',
    licenseNote: 'CC0 / VRoid sample license — free for stream use',
    cors: true,
  },
  {
    id: 'github-vrm-samples',
    kind: 'github',
    label: 'GitHub Raw · madjin/vrm-samples (fallback)',
    baseUrl: 'https://raw.githubusercontent.com/madjin/vrm-samples/master',
    provides: 'Direct GitHub fallback for every CDN VRM avatar',
    licenseNote: 'CC0 / VRoid sample license',
    cors: true,
  },
  {
    id: 'jsdelivr-live2d-samples',
    kind: 'jsdelivr',
    label: 'jsDelivr CDN · Live2D/CubismWebSamples',
    baseUrl: 'https://cdn.jsdelivr.net/gh/Live2D/CubismWebSamples@develop/Samples/Resources',
    provides: 'Official Live2D Cubism 3/4/5 (.model3.json + .moc3) VTube Studio-class sample rigs',
    licenseNote: 'Live2D Free Material License — free for personal & small-scale VTuber use',
    cors: true,
  },
];

// ---------------------------------------------------------------------------
// 2. Fetch jobs (Models & Voice Models)
// ---------------------------------------------------------------------------

/** `avatar` = 3D VRM model, `voice` = voice model, `support` = shared helper graph. */
export type FetchModelKind = 'avatar' | 'voice' | 'support';
/** Where a fetched artifact is consumed: the browser or the local Python server. */
export type FetchTarget = 'browser' | 'server';
/** Upstream serialization of the artifact. */
export type FetchFormat = 'vrm' | 'onnx' | 'pth' | 'zip' | 'index' | 'json';

export interface FetchJob {
  /** Stable ID (matches BROWSER_ONNX_MODELS / CURATED_AI_MODELS ids where relevant). */
  id: string;
  kind: FetchModelKind;
  target: FetchTarget;
  format: FetchFormat;
  name: string;
  /** Series / franchise / corpus the model is voiced or rigged from. */
  franchise?: string;
  /** "Hololive-class" = the same class of rig/voice a Hololive-style stream rig uses. */
  hololiveClass?: boolean;
  /** Exact HTTPS download URL. */
  url: string;
  /** Optional fallback URL (CDN → raw GitHub, mirror, etc.). */
  fallbackUrl?: string;
  /** Companion files fetched/uploaded with this model (.index, .json config, extra parts). */
  companions?: Array<{ label: string; url: string; format: FetchFormat }>;
  /** License / terms URL for the model card. */
  termsUrl?: string;
  license: string;
  credit: string;
  description: string;
  /** Estimated size string (from upstream file metadata). */
  sizeLabel: string;
  /** Sample rate for voice models (Hz). */
  sampleRate?: number;
  /** Recommended pitch transposition in semitones. */
  recommendedTune?: number;
}

const HFC = 'https://huggingface.co';

/** Browser-fetched neural RVC v2 ONNX voice models (on-device WebGPU/WASM inference). */
const BROWSER_VOICE_JOBS: FetchJob[] = [
  {
    id: 'TokinaShigure_o',
    kind: 'voice',
    target: 'browser',
    format: 'onnx',
    name: 'Yae Miko · Tokina Shigure (Velvety Alto)',
    franchise: 'Official VC Client anime character',
    hololiveClass: true,
    url: `${HFC}/wok000/vcclient_model/resolve/main/rvc_v2_alpha/tokina_shigure/tokina_shigure_v2_40k_e100_simple.onnx`,
    termsUrl: `${HFC}/wok000/vcclient_model/raw/main/rvc_v2_alpha/tokina_shigure/terms_of_use.txt`,
    license: 'Character-specific (see terms_of_use.txt)',
    credit: '刻鳴時雨 / wok000',
    description: '40 kHz RVC v2 · cool composed alto (Yae Miko)',
    sizeLabel: '55 MB',
    sampleRate: 40000,
    recommendedTune: 10,
  },
  {
    id: 'Tsukuyomi-chan_o',
    kind: 'voice',
    target: 'browser',
    format: 'onnx',
    name: 'Hinata / Sakura · Tsukuyomi-chan (Gentle Anime)',
    franchise: 'Tsukuyomi-chan Project',
    hololiveClass: true,
    url: `${HFC}/wok000/vcclient_model/resolve/main/rvc_v2_alpha/tsukuyomi-chan/tsukuyomi_v2_40k_e100_simple.onnx`,
    termsUrl: `${HFC}/wok000/vcclient_model/raw/main/rvc_v2_alpha/tsukuyomi-chan/terms_of_use.txt`,
    license: 'Tsukuyomi-chan Corpus Terms (non-commercial, no attacking content)',
    credit: 'Tsukuyomi-chan Project / wok000',
    description: '40 kHz RVC v2 · refined gentle anime voice (Hinata / Sakura)',
    sizeLabel: '55 MB',
    sampleRate: 40000,
    recommendedTune: 12,
  },
  {
    id: 'KikotoKurage_o',
    kind: 'voice',
    target: 'browser',
    format: 'onnx',
    name: 'Mikasa / Cyber · Kikoto Kurage (Clear Alto)',
    franchise: 'Replica doll (Kikoto Kurage)',
    hololiveClass: true,
    url: `${HFC}/wok000/vcclient_model/resolve/main/rvc_v2_alpha/kikoto_kurage/kikoto_kurage_v2_40k_e100_simple.onnx`,
    termsUrl: `${HFC}/wok000/vcclient_model/raw/main/rvc_v2_alpha/kikoto_kurage/terms_of_use.txt`,
    license: 'Replica doll Terms of Service',
    credit: '黄琴海月 / wok000',
    description: '40 kHz RVC v2 · clear composed feminine anime voice (Mikasa / Cyber)',
    sizeLabel: '55 MB',
    sampleRate: 40000,
    recommendedTune: 8,
  },
  {
    id: 'KikotoMahiro_o',
    kind: 'voice',
    target: 'browser',
    format: 'onnx',
    name: 'Power / Maki · Kikoto Mahiro (Sharp Energetic)',
    franchise: 'Replica doll (Kikoto Mahiro)',
    hololiveClass: true,
    url: `${HFC}/wok000/vcclient_model/resolve/main/rvc_v2_alpha/kikoto_mahiro/kikoto_mahiro_v2_40k_simple.onnx`,
    termsUrl: `${HFC}/wok000/vcclient_model/raw/main/rvc_v2_alpha/kikoto_mahiro/terms_of_use.txt`,
    license: 'Replica doll Terms of Service',
    credit: '黄琴まひろ / wok000',
    description: '40 kHz RVC v2 · crisp energetic anime voice (Power / Maki / Kitsune)',
    sizeLabel: '55 MB',
    sampleRate: 40000,
    recommendedTune: 10,
  },
  {
    id: 'Amitaro_o',
    kind: 'voice',
    target: 'browser',
    format: 'onnx',
    name: 'Misa / Neko · Amitaro (Bright Idol Soprano)',
    franchise: "Amitaro's Voice Studio",
    hololiveClass: true,
    url: `${HFC}/wok000/vcclient_model/resolve/main/rvc_v2_alpha/amitaro/amitaro_v2_40k_e100_simple.onnx`,
    termsUrl: `${HFC}/wok000/vcclient_model/raw/main/rvc_v2_alpha/amitaro/terms_of_use.txt`,
    license: "Amitaro's koe-sozai kobo Terms",
    credit: "Amitaro's Voice Studio / wok000",
    description: '40 kHz RVC v2 · cute high soprano (Misa / Neko)',
    sizeLabel: '55 MB',
    sampleRate: 40000,
    recommendedTune: 12,
  },
  {
    id: 'JVNV_F1_o',
    kind: 'voice',
    target: 'browser',
    format: 'onnx',
    name: 'Raiden Shogun · JVNV Female 1 (Resonant Alto)',
    franchise: 'JVNV Japanese Voice Corpus',
    hololiveClass: true,
    url: `${HFC}/wok000/vcclient_model/resolve/main/v2.1/sample/JVNV_F1/JVNV_F1_20e_920s_best_epoch.onnx`,
    termsUrl: `${HFC}/wok000/vcclient_model/raw/main/v2.1/sample/JVNV_F1/terms_of_use.txt`,
    license: 'CC BY-SA 4.0 (JVNV corpus)',
    credit: 'JVNV Corpus / wok000',
    description: '40 kHz RVC v2 · resonant expressive Japanese female (Raiden Shogun)',
    sizeLabel: '110 MB',
    sampleRate: 40000,
    recommendedTune: 8,
  },
  {
    id: 'JVNV_F2_o',
    kind: 'voice',
    target: 'browser',
    format: 'onnx',
    name: 'Makima · JVNV Female 2 (Calm Mature)',
    franchise: 'JVNV Japanese Voice Corpus',
    hololiveClass: true,
    url: `${HFC}/wok000/vcclient_model/resolve/main/v2.1/sample/JVNV_F2/JVNV_F2_20e_1040s_best_epoch.onnx`,
    termsUrl: `${HFC}/wok000/vcclient_model/raw/main/v2.1/sample/JVNV_F2/terms_of_use.txt`,
    license: 'CC BY-SA 4.0 (JVNV corpus)',
    credit: 'JVNV Corpus / wok000',
    description: '40 kHz RVC v2 · calm commanding alto (Makima)',
    sizeLabel: '110 MB',
    sampleRate: 40000,
    recommendedTune: 8,
  },
  {
    id: 'JVNV_M1_o',
    kind: 'voice',
    target: 'browser',
    format: 'onnx',
    name: 'Gojo Satoru · JVNV Male 1 (Natural Tenor)',
    franchise: 'JVNV Japanese Voice Corpus',
    hololiveClass: true,
    url: `${HFC}/wok000/vcclient_model/resolve/main/v2.1/sample/JVNV_M1/JVNV_M1_100e_4600s.onnx`,
    termsUrl: `${HFC}/wok000/vcclient_model/raw/main/v2.1/sample/JVNV_M1/terms_of_use.txt`,
    license: 'CC BY-SA 4.0 (JVNV corpus)',
    credit: 'JVNV Corpus / wok000',
    description: '40 kHz RVC v2 · calm tenor (Gojo Satoru / male VTuber rigs)',
    sizeLabel: '110 MB',
    sampleRate: 40000,
    recommendedTune: 0,
  },
  {
    id: 'JVNV_M2_o',
    kind: 'voice',
    target: 'browser',
    format: 'onnx',
    name: 'Midnight · JVNV Male 2 (Deep Baritone)',
    franchise: 'JVNV Japanese Voice Corpus',
    hololiveClass: true,
    url: `${HFC}/wok000/vcclient_model/resolve/main/v2.1/sample/JVNV_M2/JVNV_M2_100e_4900s.onnx`,
    termsUrl: `${HFC}/wok000/vcclient_model/raw/main/v2.1/sample/JVNV_M2/terms_of_use.txt`,
    license: 'CC BY-SA 4.0 (JVNV corpus)',
    credit: 'JVNV Corpus / wok000',
    description: '40 kHz RVC v2 · deep baritone (Midnight / antagonist rigs)',
    sizeLabel: '110 MB',
    sampleRate: 40000,
    recommendedTune: -3,
  },
];

/** Server-side PyTorch/zip RVC checkpoints installed into the local AI server catalog. */
const SERVER_VOICE_JOBS: FetchJob[] = [
  {
    id: 'ZeninMaki_RVC',
    kind: 'voice',
    target: 'server',
    format: 'zip',
    name: 'Zenin Maki (Jujutsu Kaisen)',
    franchise: 'Jujutsu Kaisen',
    hololiveClass: true,
    url: `${HFC}/Kuma6/Maki-Zenin/resolve/main/Maki.zip`,
    termsUrl: `${HFC}/Kuma6/Maki-Zenin`,
    license: 'Community model card',
    credit: 'Kuma6',
    description: 'RVC v2 Maki Zenin (600 epochs) + FAISS index',
    sizeLabel: '~55 MB',
    sampleRate: 48000,
    recommendedTune: 8,
  },
  {
    id: 'MisaAmane_RVC',
    kind: 'voice',
    target: 'server',
    format: 'zip',
    name: 'Misa Amane (Death Note)',
    franchise: 'Death Note',
    hololiveClass: true,
    url: `${HFC}/Kuma6/Misa-Amane/resolve/main/Misa.zip`,
    termsUrl: `${HFC}/Kuma6/Misa-Amane`,
    license: 'Community model card',
    credit: 'Kuma6',
    description: 'RVC v2 Misa Amane (350 epochs) + FAISS index',
    sizeLabel: '~55 MB',
    sampleRate: 48000,
    recommendedTune: 12,
  },
  {
    id: 'MikasaAckerman_RVC',
    kind: 'voice',
    target: 'server',
    format: 'zip',
    name: 'Mikasa Ackerman (Attack on Titan)',
    franchise: 'Attack on Titan',
    hololiveClass: true,
    url: `${HFC}/Kuma6/Mikasa-Ackerman/resolve/main/Mikasa.zip`,
    termsUrl: `${HFC}/Kuma6/Mikasa-Ackerman`,
    license: 'Community model card',
    credit: 'Kuma6',
    description: 'RVC v2 Mikasa Ackerman (600 epochs) + FAISS index',
    sizeLabel: '~55 MB',
    sampleRate: 48000,
    recommendedTune: 8,
  },
  {
    id: 'HinataHyuga_RVC',
    kind: 'voice',
    target: 'server',
    format: 'zip',
    name: 'Hinata Hyuga (Naruto)',
    franchise: 'Naruto',
    hololiveClass: true,
    url: `${HFC}/Tsuinzues/hinatahyuga/resolve/main/hinatahyuga.zip`,
    termsUrl: `${HFC}/Tsuinzues/hinatahyuga`,
    license: 'Community model card',
    credit: 'Tsuinzues',
    description: 'RVC v2 Hinata Hyuga + FAISS index',
    sizeLabel: '~60 MB',
    sampleRate: 48000,
    recommendedTune: 12,
  },
  {
    id: 'Power_RVC',
    kind: 'voice',
    target: 'server',
    format: 'zip',
    name: 'Power (Chainsaw Man)',
    franchise: 'Chainsaw Man',
    hololiveClass: true,
    url: `${HFC}/Tre2003/PowerENGLISH_CSM/resolve/main/PowerENG.zip`,
    termsUrl: `${HFC}/Tre2003/PowerENGLISH_CSM`,
    license: 'Community model card',
    credit: 'Tre2003',
    description: 'RVC v2 Power (Chainsaw Man, English) + FAISS index',
    sizeLabel: '~60 MB',
    sampleRate: 40000,
    recommendedTune: 10,
  },
  {
    id: 'Makima_RVC',
    kind: 'voice',
    target: 'server',
    format: 'zip',
    name: 'Makima (Chainsaw Man)',
    franchise: 'Chainsaw Man',
    hololiveClass: true,
    url: `${HFC}/gorogorogorochan/MakimaRVC/resolve/main/MakimaVocal.zip`,
    termsUrl: `${HFC}/gorogorogorochan/MakimaRVC`,
    license: 'Community model card',
    credit: 'gorogorogorochan',
    description: 'RVC v2 Makima + FAISS index',
    sizeLabel: '~55 MB',
    sampleRate: 40000,
    recommendedTune: 8,
  },
  {
    id: 'RaidenShogun_RVC',
    kind: 'voice',
    target: 'server',
    format: 'zip',
    name: 'Raiden Shogun (Genshin Impact)',
    franchise: 'Genshin Impact',
    hololiveClass: true,
    url: `${HFC}/Kamsaka/Raiden_Shogun/resolve/main/Raiden_Shogun.zip`,
    termsUrl: `${HFC}/Kamsaka/Raiden_Shogun`,
    license: 'Community model card',
    credit: 'Kamsaka',
    description: 'RVC v2 Raiden Shogun + FAISS index',
    sizeLabel: '~60 MB',
    sampleRate: 40000,
    recommendedTune: 8,
  },
  {
    id: 'YaeMiko_RVC',
    kind: 'voice',
    target: 'server',
    format: 'zip',
    name: 'Yae Miko (Genshin Impact)',
    franchise: 'Genshin Impact',
    hololiveClass: true,
    url: `${HFC}/liilliliiiliil/yaemiko-RVC_V2_500Epoch/resolve/main/yaemiko-RVC_V2_500epoch.zip`,
    termsUrl: `${HFC}/liilliliiiliil/yaemiko-RVC_V2_500Epoch`,
    license: 'Community model card',
    credit: 'liilliliiiliil',
    description: 'RVC v2 Yae Miko (500 epochs) + FAISS index',
    sizeLabel: '~55 MB',
    sampleRate: 40000,
    recommendedTune: 10,
  },
  {
    id: 'GojoSatoru_RVC',
    kind: 'voice',
    target: 'server',
    format: 'zip',
    name: 'Gojo Satoru (Jujutsu Kaisen)',
    franchise: 'Jujutsu Kaisen',
    hololiveClass: true,
    url: `${HFC}/mikasa3939/gojorvc/resolve/main/gojorvc.zip`,
    termsUrl: `${HFC}/mikasa3939/gojorvc`,
    license: 'Community model card',
    credit: 'mikasa3939',
    description: 'RVC v2 Gojo Satoru + FAISS index',
    sizeLabel: '~60 MB',
    sampleRate: 40000,
    recommendedTune: 0,
  },
  {
    id: 'GawrGura_RVC',
    kind: 'voice',
    target: 'server',
    format: 'pth',
    name: 'Gawr Gura — shark idol (Hololive-class)',
    franchise: 'Hololive (fan model)',
    hololiveClass: true,
    url: `${HFC}/binant/Gawr_Gura__Hololive_EN__RVC_v1/resolve/main/model.pth`,
    termsUrl: `${HFC}/binant/Gawr_Gura__Hololive_EN__RVC_v1`,
    license: 'Unofficial fan model — personal/non-commercial use only',
    credit: 'binant',
    description: 'RVC v1 · bright English shark-idol voice + FAISS index',
    sizeLabel: '56 MB + 24 MB index',
    sampleRate: 40000,
    recommendedTune: 12,
    companions: [
      {
        label: 'model.index',
        url: `${HFC}/binant/Gawr_Gura__Hololive_EN__RVC_v1/resolve/main/model.index`,
        format: 'index',
      },
    ],
  },
  {
    id: 'CeresFauna_RVC',
    kind: 'voice',
    target: 'server',
    format: 'pth',
    name: 'Ceres Fauna — kirin nature healer (Hololive-class)',
    franchise: 'Hololive (fan model)',
    hololiveClass: true,
    url: `${HFC}/alias8797/ceres-fauna-hololive-rvc-v2/resolve/main/fauna.pth`,
    termsUrl: `${HFC}/alias8797/ceres-fauna-hololive-rvc-v2`,
    license: 'Unofficial fan model — personal/non-commercial use only',
    credit: 'alias8797',
    description: 'RVC v2 · soft ASMR nature-healer voice + FAISS index',
    sizeLabel: '58 MB + 167 MB index',
    sampleRate: 40000,
    recommendedTune: 6,
    companions: [
      {
        label: 'fauna.index',
        url: `${HFC}/alias8797/ceres-fauna-hololive-rvc-v2/resolve/main/fauna.index`,
        format: 'index',
      },
    ],
  },
];

/** Shared neural helper graphs fetched by the browser ONNX engine. */
const SUPPORT_JOBS: FetchJob[] = [
  {
    id: 'contentvec-f',
    kind: 'support',
    target: 'browser',
    format: 'onnx',
    name: 'ContentVec feature extractor',
    url: `${HFC}/wok000/weights_gpl/resolve/main/content-vec/contentvec-f.onnx`,
    license: 'MIT (wrapper) / ContentVec upstream',
    credit: 'wok000',
    description: '768-ch / 256-ch ContentVec embeddings for every RVC voice',
    sizeLabel: '361 MB',
  },
  {
    id: 'crepe-tiny',
    kind: 'support',
    target: 'browser',
    format: 'onnx',
    name: 'CREPE-tiny pitch tracker',
    url: `${HFC}/wok000/weights/resolve/main/crepe/onnx/tiny.onnx`,
    license: 'MIT',
    credit: 'wok000',
    description: 'Accurate F0 pitch extraction for expressive singing/stream voices',
    sizeLabel: '1.9 MB',
  },
];

/** Neural TTS voices (Piper) for "type → talk as your VTuber" captions/TTS. */
const PIPER_VOICE_JOBS: FetchJob[] = [
  {
    id: 'piper-en-us-hfc-female',
    kind: 'voice',
    target: 'browser',
    format: 'onnx',
    name: 'Piper · hfc_female (en_US)',
    franchise: 'Piper neural TTS',
    hololiveClass: true,
    url: `${HFC}/rhasspy/piper-voices/resolve/main/en/en_US/hfc_female/medium/en_US-hfc_female-medium.onnx`,
    termsUrl: `${HFC}/rhasspy/piper-voices/raw/main/en/en_US/hfc_female/medium/MODEL_CARD`,
    license: 'See MODEL_CARD (public domain / CC)',
    credit: 'rhasspy/piper-voices',
    description: '22 kHz neural TTS · warm English female stream voice',
    sizeLabel: '63 MB',
    sampleRate: 22050,
    companions: [
      {
        label: 'config .json',
        url: `${HFC}/rhasspy/piper-voices/resolve/main/en/en_US/hfc_female/medium/en_US-hfc_female-medium.onnx.json`,
        format: 'json',
      },
    ],
  },
  {
    id: 'piper-en-gb-jenny',
    kind: 'voice',
    target: 'browser',
    format: 'onnx',
    name: 'Piper · jenny_dioco (en_GB)',
    franchise: 'Piper neural TTS',
    hololiveClass: true,
    url: `${HFC}/rhasspy/piper-voices/resolve/main/en/en_GB/jenny_dioco/medium/en_GB-jenny_dioco-medium.onnx`,
    termsUrl: `${HFC}/rhasspy/piper-voices/raw/main/en/en_GB/jenny_dioco/medium/MODEL_CARD`,
    license: 'See MODEL_CARD (CC BY 4.0)',
    credit: 'rhasspy/piper-voices',
    description: '22 kHz neural TTS · polished British female idol voice',
    sizeLabel: '63 MB',
    sampleRate: 22050,
    companions: [
      {
        label: 'config .json',
        url: `${HFC}/rhasspy/piper-voices/resolve/main/en/en_GB/jenny_dioco/medium/en_GB-jenny_dioco-medium.onnx.json`,
        format: 'json',
      },
    ],
  },
  {
    id: 'piper-en-us-lessac',
    kind: 'voice',
    target: 'browser',
    format: 'onnx',
    name: 'Piper · lessac (en_US)',
    franchise: 'Piper neural TTS',
    url: `${HFC}/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx`,
    termsUrl: `${HFC}/rhasspy/piper-voices/raw/main/en/en_US/lessac/medium/MODEL_CARD`,
    license: 'See MODEL_CARD (public domain)',
    credit: 'rhasspy/piper-voices',
    description: '22 kHz neural TTS · neutral narrator voice (goofy co-host / announcer)',
    sizeLabel: '63 MB',
    sampleRate: 22050,
    companions: [
      {
        label: 'config .json',
        url: `${HFC}/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json`,
        format: 'json',
      },
    ],
  },
];

/** 3D VRM avatars — the actual "models" a Hololive-class stream rig uses. */
const VRM_AVATAR_JOBS: FetchJob[] = [
  {
    id: 'sendagaya-shino',
    kind: 'avatar',
    target: 'browser',
    format: 'vrm',
    name: 'Sendagaya Shino',
    franchise: 'VRoid Studio · CC0 sample',
    hololiveClass: true,
    url: 'https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/beta/Sendagaya_Shino.vrm',
    fallbackUrl: 'https://api.github.com/repos/madjin/vrm-samples/contents/vroid/beta/Sendagaya_Shino.vrm?ref=master',
    license: 'CC0',
    credit: 'VRoid / madjin/vrm-samples',
    description: 'Long hime-cut hair · the flagship rig for Yae Miko / Raiden / Hinata cosplay',
    sizeLabel: '15 MB',
  },
  {
    id: 'sendagaya-shibu',
    kind: 'avatar',
    target: 'browser',
    format: 'vrm',
    name: 'Sendagaya Shibu',
    franchise: 'VRoid Studio · CC0 sample',
    hololiveClass: true,
    url: 'https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/beta/Sendagaya_Shibu.vrm',
    fallbackUrl: 'https://api.github.com/repos/madjin/vrm-samples/contents/vroid/beta/Sendagaya_Shibu.vrm?ref=master',
    license: 'CC0',
    credit: 'VRoid / madjin/vrm-samples',
    description: 'Sleek chin-length bob · Mikasa / Cyber rig',
    sizeLabel: '17 MB',
  },
  {
    id: 'victoria-rubin',
    kind: 'avatar',
    target: 'browser',
    format: 'vrm',
    name: 'Victoria Rubin',
    franchise: 'VRoid Studio · CC0 sample',
    hololiveClass: true,
    url: 'https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/beta/Victoria_Rubin.vrm',
    fallbackUrl: 'https://api.github.com/repos/madjin/vrm-samples/contents/vroid/beta/Victoria_Rubin.vrm?ref=master',
    license: 'CC0',
    credit: 'VRoid / madjin/vrm-samples',
    description: 'Side ponytail idol · Misa / Maki rig',
    sizeLabel: '15 MB',
  },
  {
    id: 'vivi',
    kind: 'avatar',
    target: 'browser',
    format: 'vrm',
    name: 'Vivi',
    franchise: 'VRoid Studio · CC0 sample',
    hololiveClass: true,
    url: 'https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/beta/Vivi.vrm',
    fallbackUrl: 'https://api.github.com/repos/madjin/vrm-samples/contents/vroid/beta/Vivi.vrm?ref=master',
    license: 'CC0',
    credit: 'VRoid / madjin/vrm-samples',
    description: 'Twin-bun playful anime · Neko / Sakura rig',
    sizeLabel: '18 MB',
  },
  {
    id: 'vita',
    kind: 'avatar',
    target: 'browser',
    format: 'vrm',
    name: 'Vita',
    franchise: 'VRoid Studio · CC0 sample',
    hololiveClass: true,
    url: 'https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/beta/Vita.vrm',
    fallbackUrl: 'https://api.github.com/repos/madjin/vrm-samples/contents/vroid/beta/Vita.vrm?ref=master',
    license: 'CC0',
    credit: 'VRoid / madjin/vrm-samples',
    description: 'Silver cyber heterochromia · Kitsune / Cyber rig',
    sizeLabel: '14 MB',
  },
  {
    id: 'darkness-shibu',
    kind: 'avatar',
    target: 'browser',
    format: 'vrm',
    name: 'Darkness Shibu',
    franchise: 'VRoid Studio · CC0 sample',
    hololiveClass: true,
    url: 'https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/beta/Darkness_Shibu.vrm',
    fallbackUrl: 'https://api.github.com/repos/madjin/vrm-samples/contents/vroid/beta/Darkness_Shibu.vrm?ref=master',
    license: 'CC0',
    credit: 'VRoid / madjin/vrm-samples',
    description: 'Crimson gothic anime · Midnight rig',
    sizeLabel: '20 MB',
  },
  {
    id: 'sakurada-fumiriya',
    kind: 'avatar',
    target: 'browser',
    format: 'vrm',
    name: 'Sakurada Fumiriya',
    franchise: 'VRoid Studio · CC0 sample',
    hololiveClass: true,
    url: 'https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/beta/Sakurada_Fumiriya.vrm',
    fallbackUrl: 'https://api.github.com/repos/madjin/vrm-samples/contents/vroid/beta/Sakurada_Fumiriya.vrm?ref=master',
    license: 'CC0',
    credit: 'VRoid / madjin/vrm-samples',
    description: 'Spiky anime male · male VTuber rigs',
    sizeLabel: '19 MB',
  },
  {
    id: 'avatar-sample-a',
    kind: 'avatar',
    target: 'browser',
    format: 'vrm',
    name: 'VRoid Sample A',
    franchise: 'VRoid Studio sample',
    url: 'https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/stable/AvatarSample_A.vrm',
    fallbackUrl: 'https://api.github.com/repos/madjin/vrm-samples/contents/vroid/stable/AvatarSample_A.vrm?ref=master',
    license: 'VRoid sample license',
    credit: 'VRoid / madjin/vrm-samples',
    description: 'Classic brunette anime',
    sizeLabel: '15 MB',
  },
  {
    id: 'avatar-sample-b',
    kind: 'avatar',
    target: 'browser',
    format: 'vrm',
    name: 'VRoid Sample B',
    franchise: 'VRoid Studio sample',
    url: 'https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/stable/AvatarSample_B.vrm',
    fallbackUrl: 'https://api.github.com/repos/madjin/vrm-samples/contents/vroid/stable/AvatarSample_B.vrm?ref=master',
    license: 'VRoid sample license',
    credit: 'VRoid / madjin/vrm-samples',
    description: 'Twintail cyber idol',
    sizeLabel: '15 MB',
  },
  {
    id: 'avatar-sample-c',
    kind: 'avatar',
    target: 'browser',
    format: 'vrm',
    name: 'VRoid Sample C',
    franchise: 'VRoid Studio sample',
    url: 'https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/stable/AvatarSample_C.vrm',
    fallbackUrl: 'https://api.github.com/repos/madjin/vrm-samples/contents/vroid/stable/AvatarSample_C.vrm?ref=master',
    license: 'VRoid sample license',
    credit: 'VRoid / madjin/vrm-samples',
    description: 'Dark high-collar male · Gojo rig',
    sizeLabel: '13 MB',
  },
  {
    id: 'seed-san',
    kind: 'avatar',
    target: 'browser',
    format: 'vrm',
    name: 'Seed-san (VRM 1.0)',
    franchise: 'VRM Consortium official sample',
    url: 'https://raw.githubusercontent.com/madjin/vrm-samples/master/Seed-san/vrm/Seed-san.vrm',
    fallbackUrl: 'https://api.github.com/repos/madjin/vrm-samples/contents/Seed-san/vrm/Seed-san.vrm?ref=master',
    license: 'VRM 1.0 sample license',
    credit: 'VRM Consortium / madjin/vrm-samples',
    description: 'Official VRM 1.0 mascot · proves the modern VRM 1.0 pipeline',
    sizeLabel: '11 MB',
  },
];

export const FETCH_JOBS: readonly FetchJob[] = [
  ...VRM_AVATAR_JOBS,
  ...BROWSER_VOICE_JOBS,
  ...SERVER_VOICE_JOBS,
  ...PIPER_VOICE_JOBS,
  ...SUPPORT_JOBS,
];

// ---------------------------------------------------------------------------
// 3. Model families & voice-model categories (Model Hub nav)
// ---------------------------------------------------------------------------

export interface ModelFamily {
  id: string;
  label: string;
  kind: FetchModelKind;
  description: string;
  /** How many FETCH_JOBS rows belong to this family. */
  count: () => number;
}

export const MODEL_FAMILIES: readonly ModelFamily[] = [
  {
    id: 'vrm',
    label: 'VRM 3D Avatars',
    kind: 'avatar',
    description: 'Rigged VRM 0.x & 1.0 rigs loaded live from CDN with Cache API persistence.',
    count: () => VRM_AVATAR_JOBS.length,
  },
  {
    id: 'rvc-browser',
    label: 'Neural RVC (in-browser)',
    kind: 'voice',
    description: 'ONNX RVC v2 voice models running 100% on-device with onnxruntime-web.',
    count: () => BROWSER_VOICE_JOBS.length,
  },
  {
    id: 'rvc-server',
    label: 'RVC (local server)',
    kind: 'voice',
    description: 'PyTorch / .zip RVC checkpoints installed into the local KageVox AI server.',
    count: () => SERVER_VOICE_JOBS.length,
  },
  {
    id: 'tts',
    label: 'Neural TTS Voices',
    kind: 'voice',
    description: 'Piper speech-synthesis voices for captions, skits and stream narration.',
    count: () => PIPER_VOICE_JOBS.length,
  },
  {
    id: 'support',
    label: 'Shared Neural Graphs',
    kind: 'support',
    description: 'ContentVec + CREPE weights every ONNX voice model depends on.',
    count: () => SUPPORT_JOBS.length,
  },
];

export type VoiceModelCategory = 'hololive-class' | 'anime-rvc' | 'official-character' | 'tts' | 'support';

export interface VoiceModelCategoryMeta {
  id: VoiceModelCategory;
  label: string;
  blurb: string;
}

export const VOICE_MODEL_CATEGORIES: readonly VoiceModelCategoryMeta[] = [
  {
    id: 'hololive-class',
    label: 'Hololive-Class Stream Voices',
    blurb: 'Idol/healer/shark VTuber-styled RVC voices modelled on the famous Hololive archetypes.',
  },
  {
    id: 'anime-rvc',
    label: 'Anime Character RVC',
    blurb: 'Community RVC v2 anime checkpoints (Chainsaw Man, Jujutsu Kaisen, Genshin, Naruto, …).',
  },
  {
    id: 'official-character',
    label: 'Official Character Voices',
    blurb: 'Cleared-for-conversion Tsukuyomi-chan, Kikoto, Amitaro, Tokina & JVNV character voices.',
  },
  {
    id: 'tts',
    label: 'Neural TTS (Piper)',
    blurb: 'Text → speech voices that can lip-sync the 3D rig without a microphone.',
  },
  {
    id: 'support',
    label: 'Shared Neural Graphs',
    blurb: 'ContentVec + CREPE — fetched once, reused by every ONNX voice.',
  },
];

export function categorizeVoiceJob(job: FetchJob): VoiceModelCategory {
  if (job.kind === 'support') return 'support';
  if (job.id.startsWith('piper-')) return 'tts';
  if (job.id.startsWith('JVNV') || job.id.endsWith('_o') || job.id === 'Tsukuyomi-chan_o') {
    return 'official-character';
  }
  if (job.id === 'GawrGura_RVC' || job.id === 'CeresFauna_RVC') return 'hololive-class';
  return 'anime-rvc';
}

// ---------------------------------------------------------------------------
// 4. Query helpers
// ---------------------------------------------------------------------------

export interface FetchCatalogQuery {
  kind?: FetchModelKind;
  target?: FetchTarget;
  family?: string;
  category?: VoiceModelCategory;
  hololiveClass?: boolean;
  search?: string;
}

const matchesText = (job: FetchJob, q: string): boolean => {
  const haystack = [
    job.id,
    job.name,
    job.franchise ?? '',
    job.credit,
    job.description,
    job.license,
    job.format,
  ]
    .join(' ')
    .toLowerCase();
  return q
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean)
    .every((token) => haystack.includes(token));
};

/** Filter FETCH_JOBS with a typed query — used by the Model Hub & unit tests. */
export function queryFetchJobs(query: FetchCatalogQuery = {}): FetchJob[] {
  const family = query.family ? MODEL_FAMILIES.find((f) => f.id === query.family) : undefined;
  return FETCH_JOBS.filter((job) => {
    if (query.kind && job.kind !== query.kind) return false;
    if (query.target && job.target !== query.target) return false;
    if (family && job.kind !== family.kind) return false;
    if (family?.id === 'rvc-browser' && !(job.kind === 'voice' && job.id.endsWith('_o'))) return false;
    if (family?.id === 'rvc-server' && !(job.kind === 'voice' && job.target === 'server')) return false;
    if (family?.id === 'tts' && !job.id.startsWith('piper-')) return false;
    if (family?.id === 'vrm' && job.kind !== 'avatar') return false;
    if (query.category && categorizeVoiceJob(job) !== query.category) return false;
    if (query.hololiveClass === true && !job.hololiveClass) return false;
    if (query.search && !matchesText(job, query.search.trim())) return false;
    return true;
  });
}

export function getFetchJobById(id: string): FetchJob | undefined {
  return FETCH_JOBS.find((job) => job.id === id);
}

/** All voice models grouped by their Voice Deck category. */
export function groupVoiceModelsByCategory(): Record<VoiceModelCategory, FetchJob[]> {
  const groups: Record<VoiceModelCategory, FetchJob[]> = {
    'hololive-class': [],
    'anime-rvc': [],
    'official-character': [],
    tts: [],
    support: [],
  };
  for (const job of FETCH_JOBS) {
    if (job.kind === 'avatar') continue;
    groups[categorizeVoiceJob(job)].push(job);
  }
  return groups;
}

export interface CatalogSummary {
  avatars: number;
  voiceModels: number;
  hololiveClass: number;
  browserVoiceModels: number;
  serverVoiceModels: number;
  ttsVoices: number;
  supportGraphs: number;
  total: number;
}

/** One-glance counts for the Model Hub header. */
export function summarizeCatalog(): CatalogSummary {
  const avatars = FETCH_JOBS.filter((j) => j.kind === 'avatar').length;
  const voiceModels = FETCH_JOBS.filter((j) => j.kind === 'voice').length;
  return {
    avatars,
    voiceModels,
    hololiveClass: FETCH_JOBS.filter((j) => j.hololiveClass).length,
    browserVoiceModels: FETCH_JOBS.filter((j) => j.kind === 'voice' && j.target === 'browser').length,
    serverVoiceModels: FETCH_JOBS.filter((j) => j.kind === 'voice' && j.target === 'server').length,
    ttsVoices: FETCH_JOBS.filter((j) => j.id.startsWith('piper-')).length,
    supportGraphs: FETCH_JOBS.filter((j) => j.kind === 'support').length,
    total: FETCH_JOBS.length,
  };
}
