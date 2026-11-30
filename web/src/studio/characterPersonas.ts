import type { AvatarPresetId } from '../types';

export interface CharacterPersona {
  id: string;
  name: string;
  shortName: string;
  series: string;
  group: 'anime' | 'studio';
  avatarPresetId: Exclude<AvatarPresetId, 'custom'>;
  /** Built-in 3D VRM rig fetched from the Model Hub catalog (see studio/vrmCatalog.ts). */
  vrmModelId: string;
  /** True when this persona's voice stack models the Hololive-class stream archetype. */
  hololiveClass?: boolean;
  /** Optional bundled 768x768 RGBA illustrated portrait for 1-click PNGTuber mode. */
  portraitUrl?: string;
  /** Matching entry in BROWSER_ONNX_MODELS (in-browser neural RVC). */
  onnxModelId: string;
  /** Matching entry in CURATED_AI_MODELS (local Python RVC server catalog). */
  serverSampleId?: string;
  /** Matching entry in VOICE_PRESETS (zero-latency AudioWorklet DSP fallback). */
  dspPresetId: string;
  recommendedPitch: number;
  accentHex: string;
  secondaryHex: string;
  tagline: string;
}

/**
 * Unified KageVox Character Personas pairing EasyVtuber avatars (Studio 2D + illustrated
 * PNGTuber portraits) with VoiceChanger models (in-browser ONNX, AudioWorklet DSP, and
 * local PyTorch RVC server models).
 */
export const CHARACTER_PERSONAS: readonly CharacterPersona[] = [
  {
    id: 'yae-miko',
    name: 'Yae Miko',
    shortName: 'Yae Miko',
    series: 'Genshin Impact',
    group: 'anime',
    avatarPresetId: 'yae-miko',
    vrmModelId: 'sendagaya-shino',
    portraitUrl: './avatars/yae-miko.webp',
    onnxModelId: 'TokinaShigure_o',
    serverSampleId: 'YaeMiko_RVC',
    dspPresetId: 'velvet-alto',
    recommendedPitch: 10,
    accentHex: '#f598b6',
    secondaryHex: '#a855f7',
    tagline: 'Kitsune shrine maiden · teasing alto neural voice',
  },
  {
    id: 'makima',
    name: 'Makima',
    shortName: 'Makima',
    series: 'Chainsaw Man',
    group: 'anime',
    avatarPresetId: 'makima',
    vrmModelId: 'sendagaya-shino',
    portraitUrl: './avatars/makima.webp',
    onnxModelId: 'JVNV_F2_o',
    serverSampleId: 'Makima_RVC',
    dspPresetId: 'velvet-alto',
    recommendedPitch: 8,
    accentHex: '#d9655b',
    secondaryHex: '#e8a832',
    tagline: 'Calm commanding presence · ringed eyes & portrait rig',
  },
  {
    id: 'power',
    name: 'Power',
    shortName: 'Power',
    series: 'Chainsaw Man',
    group: 'anime',
    avatarPresetId: 'power',
    vrmModelId: 'sendagaya-shino',
    portraitUrl: './avatars/power.webp',
    onnxModelId: 'KikotoMahiro_o',
    serverSampleId: 'Power_RVC',
    dspPresetId: 'anime-bright',
    recommendedPitch: 10,
    accentHex: '#f4c4ba',
    secondaryHex: '#dc2626',
    tagline: 'Chaotic blood fiend · energetic high soprano & portrait rig',
  },
  {
    id: 'hinata',
    name: 'Hinata Hyuga',
    shortName: 'Hinata',
    series: 'Naruto',
    group: 'anime',
    avatarPresetId: 'hinata',
    vrmModelId: 'sendagaya-shino',
    portraitUrl: './avatars/hinata.webp',
    onnxModelId: 'Tsukuyomi-chan_o',
    serverSampleId: 'HinataHyuga_RVC',
    dspPresetId: 'natural-fem',
    recommendedPitch: 12,
    accentHex: '#4c5887',
    secondaryHex: '#dcd2f4',
    tagline: 'Soft gentle shinobi · 48 kHz neural voice & portrait rig',
  },
  {
    id: 'mikasa',
    name: 'Mikasa Ackerman',
    shortName: 'Mikasa',
    series: 'Attack on Titan',
    group: 'anime',
    avatarPresetId: 'mikasa',
    vrmModelId: 'sendagaya-shibu',
    portraitUrl: './avatars/mikasa.webp',
    onnxModelId: 'TokinaShigure_o',
    serverSampleId: 'MikasaAckerman_RVC',
    dspPresetId: 'velvet-alto',
    recommendedPitch: 8,
    accentHex: '#b91c1c',
    secondaryHex: '#64748b',
    tagline: 'Composed crimson scarf · 48 kHz alto voice & portrait rig',
  },
  {
    id: 'misa',
    name: 'Misa Amane',
    shortName: 'Misa',
    series: 'Death Note',
    group: 'anime',
    avatarPresetId: 'misa',
    vrmModelId: 'victoria-rubin',
    portraitUrl: './avatars/misa.webp',
    onnxModelId: 'Amitaro_o',
    serverSampleId: 'MisaAmane_RVC',
    dspPresetId: 'anime-bright',
    recommendedPitch: 12,
    accentHex: '#f3cf68',
    secondaryHex: '#e11d48',
    tagline: 'Gothic idol twintails · bright 48 kHz voice & portrait rig',
  },
  {
    id: 'raiden',
    name: 'Raiden Shogun',
    shortName: 'Raiden',
    series: 'Genshin Impact',
    group: 'anime',
    avatarPresetId: 'raiden',
    vrmModelId: 'sendagaya-shino',
    portraitUrl: './avatars/raiden.webp',
    onnxModelId: 'JVNV_F2_o',
    serverSampleId: 'RaidenShogun_RVC',
    dspPresetId: 'velvet-alto',
    recommendedPitch: 8,
    accentHex: '#8b5cf6',
    secondaryHex: '#c084fc',
    tagline: 'Electro eternity · regal composed neural voice',
  },
  {
    id: 'maki',
    name: 'Zenin Maki',
    shortName: 'Maki',
    series: 'Jujutsu Kaisen',
    group: 'anime',
    avatarPresetId: 'maki',
    vrmModelId: 'victoria-rubin',
    portraitUrl: './avatars/maki.webp',
    onnxModelId: 'KikotoMahiro_o',
    serverSampleId: 'ZeninMaki_RVC',
    dspPresetId: 'velvet-alto',
    recommendedPitch: 8,
    accentHex: '#3a755b',
    secondaryHex: '#d97706',
    tagline: 'Fierce cursed-tool specialist · crisp 48 kHz neural voice',
  },
  {
    id: 'gojo',
    name: 'Gojo Satoru',
    shortName: 'Gojo',
    series: 'Jujutsu Kaisen',
    group: 'anime',
    avatarPresetId: 'gojo',
    vrmModelId: 'avatar-sample-c',
    portraitUrl: './avatars/gojo.webp',
    onnxModelId: 'JVNV_M1_o',
    serverSampleId: 'GojoSatoru_RVC',
    dspPresetId: 'studio-clean',
    recommendedPitch: 0,
    accentHex: '#38bdf8',
    secondaryHex: '#e8eef7',
    tagline: 'Six Eyes sorcerer · natural tenor neural voice',
  },
  {
    id: 'sakura',
    name: 'Sakura',
    shortName: 'Sakura',
    series: 'KageVox Original',
    group: 'studio',
    avatarPresetId: 'sakura',
    vrmModelId: 'vivi',
    onnxModelId: 'Tsukuyomi-chan_o',
    dspPresetId: 'natural-fem',
    recommendedPitch: 10,
    accentHex: '#ff5c94',
    secondaryHex: '#a34fd6',
    tagline: 'Flagship studio idol · Tsukuyomi-chan ONNX pairing',
  },
  {
    id: 'kitsune',
    name: 'Kitsune',
    shortName: 'Kitsune',
    series: 'KageVox Original',
    group: 'studio',
    avatarPresetId: 'kitsune',
    vrmModelId: 'vita',
    onnxModelId: 'KikotoMahiro_o',
    dspPresetId: 'velvet-alto',
    recommendedPitch: 10,
    accentHex: '#f48fb1',
    secondaryHex: '#dc2626',
    tagline: 'Mystic fox spirit · Kikoto Mahiro ONNX pairing',
  },
  {
    id: 'neko',
    name: 'Neko',
    shortName: 'Neko',
    series: 'KageVox Original',
    group: 'studio',
    avatarPresetId: 'neko',
    vrmModelId: 'vivi',
    onnxModelId: 'Amitaro_o',
    dspPresetId: 'anime-bright',
    recommendedPitch: 12,
    accentHex: '#5b8def',
    secondaryHex: '#f59e0b',
    tagline: 'Playful neon catgirl · Amitaro ONNX pairing',
  },
  {
    id: 'cyber',
    name: 'Cyber',
    shortName: 'Cyber',
    series: 'KageVox Original',
    group: 'studio',
    avatarPresetId: 'cyber',
    vrmModelId: 'avatar-sample-b',
    onnxModelId: 'KikotoKurage_o',
    dspPresetId: 'cyber-radio',
    recommendedPitch: 12,
    accentHex: '#22d3ee',
    secondaryHex: '#8b5cf6',
    tagline: 'Netrunner synth · Kikoto Kurage ONNX + Cyber Comms DSP',
  },
  {
    id: 'midnight',
    name: 'Midnight',
    shortName: 'Midnight',
    series: 'KageVox Original',
    group: 'studio',
    avatarPresetId: 'midnight',
    vrmModelId: 'darkness-shibu',
    onnxModelId: 'JVNV_M2_o',
    dspPresetId: 'deep-baritone',
    recommendedPitch: 8,
    accentHex: '#ef4444',
    secondaryHex: '#2d2438',
    tagline: 'Nocturnal gothic demon · Tokina Shigure ONNX pairing',
  },
];

export const ILLUSTRATED_PORTRAITS = CHARACTER_PERSONAS.filter(
  (p): p is CharacterPersona & { portraitUrl: string } => typeof p.portraitUrl === 'string',
);

export function getPersonaById(id: string): CharacterPersona | undefined {
  return CHARACTER_PERSONAS.find((p) => p.id === id);
}

export function findPersonaByAvatarPreset(
  avatarPresetId: AvatarPresetId,
): CharacterPersona | undefined {
  if (avatarPresetId === 'custom') return undefined;
  return CHARACTER_PERSONAS.find((p) => p.avatarPresetId === avatarPresetId);
}

export function findPersonaByOnnxModel(onnxModelId: string): CharacterPersona | undefined {
  return CHARACTER_PERSONAS.find((p) => p.onnxModelId === onnxModelId);
}

export function findPersonaByServerSample(serverSampleId: string): CharacterPersona | undefined {
  return CHARACTER_PERSONAS.find((p) => p.serverSampleId === serverSampleId);
}
