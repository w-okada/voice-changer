import type { AvatarPresetId } from '../types';
import type { VrmCharacterStyle } from '../utils/vrmRenderer';

export interface CharacterPersona {
  id: string;
  name: string;
  shortName: string;
  series: string;
  group: 'anime' | 'studio';
  avatarPresetId: Exclude<AvatarPresetId, 'custom'>;
  /** Default verified open-source 3D VRM base model ID in BUILTIN_VRM_MODELS. */
  vrmModelId: string;
  /** Default verified Live2D Cubism (VTube Studio) model ID in BUILTIN_LIVE2D_MODELS. */
  live2dModelId: string;
  /** Real-time 3D VRM hair/eye/outfit/accessory cosplay styling. */
  vrmStyle: VrmCharacterStyle;
  /** Optional bundled 768x768 RGBA illustrated portrait for Cast preview & 2.5D mode. */
  portraitUrl?: string;
  /** Verified HTTP-200 HuggingFace ONNX RVC v2 voice model ID in BROWSER_ONNX_MODELS. */
  onnxModelId: string;
  /** Matching exact character PyTorch RVC checkpoint in CURATED_AI_MODELS (Local AI Server). */
  serverSampleId?: string;
  /** Tailored zero-latency AudioWorklet Live DSP preset ID in VOICE_PRESETS. */
  dspPresetId: string;
  recommendedPitch: number;
  /** Target character vocal fundamental frequency in Hz for Male/Female/Auto mic adaptation. */
  targetF0Hz: number;
  accentHex: string;
  secondaryHex: string;
  tagline: string;
}

/**
 * Unified KageVox Character Personas pairing real 3D rigged VRM avatars (with
 * full face tracking, blinking, gaze, lip-sync visemes, and SpringBone hair)
 * with instant Live DSP voice profiles, verified HTTP-200 Browser ONNX RVC v2
 * models, and Local AI Server PyTorch RVC models.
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
    live2dModelId: 'l2d-rice',
    vrmStyle: {
      hairColor: '#f598b6',
      hairShade: '#a44a72',
      eyeColor: '#a855f7',
      outfitColor: '#b91c1c',
      accentColor: '#fde68a',
      rimColor: '#f472b6',
      accessory: 'fox-ears',
    },
    portraitUrl: './avatars/yae-miko.webp',
    onnxModelId: 'TokinaShigure_o',
    serverSampleId: 'YaeMiko_RVC',
    dspPresetId: 'yae-miko-dsp',
    recommendedPitch: 10,
    targetF0Hz: 215,
    accentHex: '#f598b6',
    secondaryHex: '#a855f7',
    tagline: '2.5D kitsune shrine maiden rig · sakura fox ears, gold earrings & teasing alto voice',
  },
  {
    id: 'makima',
    name: 'Makima',
    shortName: 'Makima',
    series: 'Chainsaw Man',
    group: 'anime',
    avatarPresetId: 'makima',
    vrmModelId: 'avatar-sample-a',
    live2dModelId: 'l2d-haru',
    vrmStyle: {
      hairColor: '#d9655b',
      hairShade: '#7c2420',
      eyeColor: '#eab308',
      outfitColor: '#1f232c',
      rimColor: '#ef4444',
      accessory: 'none',
    },
    portraitUrl: './avatars/makima.webp',
    onnxModelId: 'JVNV_F2_o',
    serverSampleId: 'Makima_RVC',
    dspPresetId: 'makima-dsp',
    recommendedPitch: 8,
    targetF0Hz: 204,
    accentHex: '#d9655b',
    secondaryHex: '#e8a832',
    tagline: '2.5D Public Safety suit rig · ringed golden gaze, coral braid & commanding alto voice',
  },
  {
    id: 'power',
    name: 'Power',
    shortName: 'Power',
    series: 'Chainsaw Man',
    group: 'anime',
    avatarPresetId: 'power',
    vrmModelId: 'sendagaya-shino',
    live2dModelId: 'l2d-mao',
    vrmStyle: {
      hairColor: '#f6c9bc',
      hairShade: '#b86c60',
      eyeColor: '#f59e0b',
      outfitColor: '#1e293b',
      rimColor: '#ef4444',
      accessory: 'horns',
    },
    portraitUrl: './avatars/power.webp',
    onnxModelId: 'KikotoMahiro_o',
    serverSampleId: 'Power_RVC',
    dspPresetId: 'power-dsp',
    recommendedPitch: 10,
    targetF0Hz: 256,
    accentHex: '#f4c4ba',
    secondaryHex: '#dc2626',
    tagline: '2.5D blood-fiend rig · crimson horns, cross-pupil eyes & chaotic soprano voice',
  },
  {
    id: 'hinata',
    name: 'Hinata Hyuga',
    shortName: 'Hinata',
    series: 'Naruto',
    group: 'anime',
    avatarPresetId: 'hinata',
    vrmModelId: 'sendagaya-shino',
    live2dModelId: 'l2d-hiyori',
    vrmStyle: {
      hairColor: '#363f6b',
      hairShade: '#151933',
      eyeColor: '#d8cef7',
      outfitColor: '#5c4b7d',
      rimColor: '#a78bfa',
      accessory: 'none',
    },
    portraitUrl: './avatars/hinata.webp',
    onnxModelId: 'Tsukuyomi-chan_o',
    serverSampleId: 'HinataHyuga_RVC',
    dspPresetId: 'hinata-dsp',
    recommendedPitch: 12,
    targetF0Hz: 248,
    accentHex: '#4c5887',
    secondaryHex: '#dcd2f4',
    tagline: '2.5D hime-cut indigo rig · pearl lavender eyes & gentle soft-spoken voice',
  },
  {
    id: 'mikasa',
    name: 'Mikasa Ackerman',
    shortName: 'Mikasa',
    series: 'Attack on Titan',
    group: 'anime',
    avatarPresetId: 'mikasa',
    vrmModelId: 'sendagaya-shibu',
    live2dModelId: 'l2d-hiyori',
    vrmStyle: {
      hairColor: '#252936',
      hairShade: '#0d0f17',
      eyeColor: '#64748b',
      outfitColor: '#2c2520',
      accentColor: '#b91c1c',
      rimColor: '#dc2626',
      accessory: 'none',
    },
    portraitUrl: './avatars/mikasa.webp',
    onnxModelId: 'KikotoKurage_o',
    serverSampleId: 'MikasaAckerman_RVC',
    dspPresetId: 'mikasa-dsp',
    recommendedPitch: 8,
    targetF0Hz: 208,
    accentHex: '#b91c1c',
    secondaryHex: '#64748b',
    tagline: '2.5D sleek jet-black bob · crimson scarf & composed alto voice',
  },
  {
    id: 'misa',
    name: 'Misa Amane',
    shortName: 'Misa',
    series: 'Death Note',
    group: 'anime',
    avatarPresetId: 'misa',
    vrmModelId: 'avatar-sample-b',
    live2dModelId: 'l2d-mao',
    vrmStyle: {
      hairColor: '#f5d77a',
      hairShade: '#b5842a',
      eyeColor: '#a36b4f',
      outfitColor: '#18141f',
      rimColor: '#e11d48',
      accessory: 'none',
    },
    portraitUrl: './avatars/misa.webp',
    onnxModelId: 'Amitaro_o',
    serverSampleId: 'MisaAmane_RVC',
    dspPresetId: 'misa-dsp',
    recommendedPitch: 12,
    targetF0Hz: 266,
    accentHex: '#f3cf68',
    secondaryHex: '#e11d48',
    tagline: '2.5D gothic blonde twin-tail idol rig · bright energetic soprano voice',
  },
  {
    id: 'raiden',
    name: 'Raiden Shogun',
    shortName: 'Raiden',
    series: 'Genshin Impact',
    group: 'anime',
    avatarPresetId: 'raiden',
    vrmModelId: 'darkness-shibu',
    live2dModelId: 'l2d-rice',
    vrmStyle: {
      hairColor: '#5c3c99',
      hairShade: '#26144d',
      eyeColor: '#c084fc',
      outfitColor: '#3b1d6a',
      accentColor: '#a855f7',
      rimColor: '#a855f7',
      accessory: 'electro-pin',
    },
    portraitUrl: './avatars/raiden.webp',
    onnxModelId: 'JVNV_F1_o',
    serverSampleId: 'RaidenShogun_RVC',
    dspPresetId: 'raiden-dsp',
    recommendedPitch: 8,
    targetF0Hz: 198,
    accentHex: '#8b5cf6',
    secondaryHex: '#c084fc',
    tagline: '2.5D electro-violet braided rig · regal composed alto voice',
  },
  {
    id: 'maki',
    name: 'Zenin Maki',
    shortName: 'Maki',
    series: 'Jujutsu Kaisen',
    group: 'anime',
    avatarPresetId: 'maki',
    vrmModelId: 'victoria-rubin',
    live2dModelId: 'l2d-haru',
    vrmStyle: {
      hairColor: '#2c5e4b',
      hairShade: '#112a22',
      eyeColor: '#d97706',
      outfitColor: '#171c2b',
      rimColor: '#10b981',
      accessory: 'glasses',
    },
    portraitUrl: './avatars/maki.webp',
    onnxModelId: 'KikotoKurage_o',
    serverSampleId: 'ZeninMaki_RVC',
    dspPresetId: 'maki-dsp',
    recommendedPitch: 8,
    targetF0Hz: 210,
    accentHex: '#3a755b',
    secondaryHex: '#d97706',
    tagline: '2.5D emerald ponytail rig · tinted glasses & sharp assertive voice',
  },
  {
    id: 'gojo',
    name: 'Gojo Satoru',
    shortName: 'Gojo',
    series: 'Jujutsu Kaisen',
    group: 'anime',
    avatarPresetId: 'gojo',
    vrmModelId: 'avatar-sample-c',
    live2dModelId: 'l2d-natori',
    vrmStyle: {
      hairColor: '#eef4ff',
      hairShade: '#9fb4d4',
      eyeColor: '#38bdf8',
      outfitColor: '#141722',
      accentColor: '#1e293b',
      rimColor: '#38bdf8',
      accessory: 'shades',
    },
    portraitUrl: './avatars/gojo.webp',
    onnxModelId: 'JVNV_M1_o',
    serverSampleId: 'GojoSatoru_RVC',
    dspPresetId: 'gojo-dsp',
    recommendedPitch: 0,
    targetF0Hz: 126,
    accentHex: '#38bdf8',
    secondaryHex: '#e8eef7',
    tagline: '2.5D high-collar sorcerer rig · snow-white hair, Six Eyes cyan & tenor voice',
  },
  {
    id: 'sakura',
    name: 'Sakura',
    shortName: 'Sakura',
    series: 'KageVox Original',
    group: 'studio',
    avatarPresetId: 'sakura',
    vrmModelId: 'avatar-sample-a',
    live2dModelId: 'l2d-hiyori',
    vrmStyle: {
      hairColor: '#ff7eb3',
      hairShade: '#b83b72',
      eyeColor: '#a855f7',
      rimColor: '#ff5c94',
      accessory: 'none',
    },
    onnxModelId: 'Tsukuyomi-chan_o',
    dspPresetId: 'natural-fem',
    recommendedPitch: 10,
    targetF0Hz: 224,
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
    vrmModelId: 'sendagaya-shino',
    live2dModelId: 'l2d-mao',
    vrmStyle: {
      hairColor: '#f48fb1',
      hairShade: '#9f3b62',
      eyeColor: '#ef4444',
      rimColor: '#f48fb1',
      accessory: 'fox-ears',
    },
    onnxModelId: 'KikotoMahiro_o',
    dspPresetId: 'velvet-alto',
    recommendedPitch: 10,
    targetF0Hz: 205,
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
    live2dModelId: 'l2d-wanko',
    vrmStyle: {
      hairColor: '#5b8def',
      hairShade: '#264994',
      eyeColor: '#f59e0b',
      rimColor: '#5b8def',
      accessory: 'none',
    },
    onnxModelId: 'Amitaro_o',
    dspPresetId: 'anime-bright',
    recommendedPitch: 12,
    targetF0Hz: 262,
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
    vrmModelId: 'vita',
    live2dModelId: 'l2d-ren',
    vrmStyle: {
      hairColor: '#e2f4ff',
      hairShade: '#5ea5c7',
      eyeColor: '#22d3ee',
      rimColor: '#22d3ee',
      accessory: 'none',
    },
    onnxModelId: 'KikotoKurage_o',
    dspPresetId: 'cyber-radio',
    recommendedPitch: 12,
    targetF0Hz: 220,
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
    live2dModelId: 'l2d-mark',
    vrmStyle: {
      hairColor: '#991b1b',
      hairShade: '#380912',
      eyeColor: '#ef4444',
      rimColor: '#ef4444',
      accessory: 'horns',
    },
    onnxModelId: 'JVNV_M2_o',
    dspPresetId: 'deep-baritone',
    recommendedPitch: -3,
    targetF0Hz: 96,
    accentHex: '#ef4444',
    secondaryHex: '#2d2438',
    tagline: 'Nocturnal gothic demon · JVNV Male Baritone ONNX pairing',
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

export function findPersonaByOnnxModel(
  onnxModelId: string,
  preferredPersonaId?: string | null,
): CharacterPersona | undefined {
  if (preferredPersonaId) {
    const preferred = CHARACTER_PERSONAS.find(
      (p) => p.id === preferredPersonaId && p.onnxModelId === onnxModelId,
    );
    if (preferred) return preferred;
  }
  return CHARACTER_PERSONAS.find((p) => p.onnxModelId === onnxModelId);
}

export function findPersonaByDspPreset(dspPresetId: string): CharacterPersona | undefined {
  return CHARACTER_PERSONAS.find((p) => p.dspPresetId === dspPresetId);
}

export function findPersonaByServerSample(serverSampleId: string): CharacterPersona | undefined {
  return CHARACTER_PERSONAS.find((p) => p.serverSampleId === serverSampleId);
}
