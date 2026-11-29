import type {
  AvatarAccessory,
  AvatarAppearance,
  AvatarEyeStyle,
  AvatarHairStyle,
  AvatarOutfitStyle,
  AvatarPresetId,
} from '../types';
import {
  COL_HAIR,
  COL_HAIR_DARK,
  COL_HAIR_LIGHT,
  COL_IRIS,
  COL_IRIS_DARK,
  COL_SKIN,
  COL_SKIN_SHADE,
} from './spec';

const APPEARANCE_STORAGE_KEY = 'easyvtuber.appearance.v1';

const VALID_ACCESSORIES: readonly AvatarAccessory[] = [
  'none',
  'fox-ears',
  'cat-ears',
  'halo',
  'glasses',
  'horns',
];

const VALID_HAIR_STYLES: readonly AvatarHairStyle[] = ['long', 'braid', 'hime', 'bob', 'twintails'];

const VALID_EYE_STYLES: readonly AvatarEyeStyle[] = ['standard', 'ringed', 'cross', 'pearl'];

const VALID_OUTFIT_STYLES: readonly AvatarOutfitStyle[] = [
  'sailor',
  'suit',
  'scarf',
  'choker',
  'shinobi',
];

const VALID_PRESETS: readonly AvatarPresetId[] = [
  'makima',
  'power',
  'hinata',
  'mikasa',
  'misa',
  'yae-miko',
  'raiden',
  'maki',
  'gojo',
  'sakura',
  'kitsune',
  'neko',
  'cyber',
  'midnight',
  'custom',
];

export const AVATAR_PRESETS: Record<Exclude<AvatarPresetId, 'custom'>, AvatarAppearance> = {
  makima: {
    presetId: 'makima',
    hairColor: '#d9655b',
    hairDark: '#9e3c36',
    hairLight: '#f39e93',
    eyeColor: '#e8a832',
    eyeDark: '#9a590f',
    skinColor: '#fce8df',
    skinShade: '#ebcabd',
    outfitColor: '#1b1d26',
    outfitAccent: '#14151c',
    accessory: 'none',
    hairStyle: 'braid',
    eyeStyle: 'ringed',
    outfitStyle: 'suit',
  },
  power: {
    presetId: 'power',
    hairColor: '#f4c4ba',
    hairDark: '#c68a7f',
    hairLight: '#ffe5df',
    eyeColor: '#f09e2e',
    eyeDark: '#b35310',
    skinColor: '#fff0ea',
    skinShade: '#efd0c5',
    outfitColor: '#1e2433',
    outfitAccent: '#dc2626',
    accessory: 'horns',
    hairStyle: 'long',
    eyeStyle: 'cross',
    outfitStyle: 'suit',
  },
  hinata: {
    presetId: 'hinata',
    hairColor: '#252c4a',
    hairDark: '#131729',
    hairLight: '#4c5887',
    eyeColor: '#dcd2f4',
    eyeDark: '#9e90c9',
    skinColor: '#fcece5',
    skinShade: '#e8cdc3',
    outfitColor: '#c4b5dc',
    outfitAccent: '#ede7f6',
    accessory: 'none',
    hairStyle: 'hime',
    eyeStyle: 'pearl',
    outfitStyle: 'shinobi',
  },
  mikasa: {
    presetId: 'mikasa',
    hairColor: '#20242e',
    hairDark: '#101218',
    hairLight: '#454c5e',
    eyeColor: '#64748b',
    eyeDark: '#334155',
    skinColor: '#f9e6dd',
    skinShade: '#e5c6b8',
    outfitColor: '#8b6f4e',
    outfitAccent: '#b91c1c',
    accessory: 'none',
    hairStyle: 'bob',
    eyeStyle: 'standard',
    outfitStyle: 'scarf',
  },
  misa: {
    presetId: 'misa',
    hairColor: '#f3cf68',
    hairDark: '#bf9130',
    hairLight: '#fff0ab',
    eyeColor: '#d49a38',
    eyeDark: '#7c4c12',
    skinColor: '#fff0e9',
    skinShade: '#efd0c4',
    outfitColor: '#16141b',
    outfitAccent: '#e11d48',
    accessory: 'none',
    hairStyle: 'twintails',
    eyeStyle: 'standard',
    outfitStyle: 'choker',
  },
  'yae-miko': {
    presetId: 'yae-miko',
    hairColor: '#f598b6',
    hairDark: '#c0557b',
    hairLight: '#ffd1e0',
    eyeColor: '#a855f7',
    eyeDark: '#5b21b6',
    skinColor: '#fff0ea',
    skinShade: '#f1cfc4',
    outfitColor: '#f8fafc',
    outfitAccent: '#dc2626',
    accessory: 'fox-ears',
    hairStyle: 'long',
    eyeStyle: 'standard',
    outfitStyle: 'sailor',
  },
  raiden: {
    presetId: 'raiden',
    hairColor: '#4c2c7a',
    hairDark: '#261442',
    hairLight: '#8057b8',
    eyeColor: '#c084fc',
    eyeDark: '#6b21a8',
    skinColor: '#fcece7',
    skinShade: '#e8ccc3',
    outfitColor: '#2e1a47',
    outfitAccent: '#c084fc',
    accessory: 'none',
    hairStyle: 'braid',
    eyeStyle: 'ringed',
    outfitStyle: 'shinobi',
  },
  maki: {
    presetId: 'maki',
    hairColor: '#1b4332',
    hairDark: '#0d241b',
    hairLight: '#3a755b',
    eyeColor: '#d97706',
    eyeDark: '#78350f',
    skinColor: '#f9e6dd',
    skinShade: '#e3c3b5',
    outfitColor: '#171c28',
    outfitAccent: '#d97706',
    accessory: 'glasses',
    hairStyle: 'long',
    eyeStyle: 'standard',
    outfitStyle: 'suit',
  },
  gojo: {
    presetId: 'gojo',
    hairColor: '#e8eef7',
    hairDark: '#b2bfd4',
    hairLight: '#ffffff',
    eyeColor: '#38bdf8',
    eyeDark: '#0369a1',
    skinColor: '#fceee8',
    skinShade: '#e8cfc5',
    outfitColor: '#11141f',
    outfitAccent: '#38bdf8',
    accessory: 'none',
    hairStyle: 'bob',
    eyeStyle: 'ringed',
    outfitStyle: 'suit',
  },
  sakura: {
    presetId: 'sakura',
    hairColor: COL_HAIR,
    hairDark: COL_HAIR_DARK,
    hairLight: COL_HAIR_LIGHT,
    eyeColor: COL_IRIS,
    eyeDark: COL_IRIS_DARK,
    skinColor: COL_SKIN,
    skinShade: COL_SKIN_SHADE,
    outfitColor: '#2a1f36',
    outfitAccent: '#f472b6',
    accessory: 'none',
    hairStyle: 'long',
    eyeStyle: 'standard',
    outfitStyle: 'sailor',
  },
  kitsune: {
    presetId: 'kitsune',
    hairColor: '#f48fb1',
    hairDark: '#c2557d',
    hairLight: '#ffc1d6',
    eyeColor: '#b76ee8',
    eyeDark: '#6b2899',
    skinColor: '#fff0e8',
    skinShade: '#f5d2c4',
    outfitColor: '#f8fafc',
    outfitAccent: '#dc2626',
    accessory: 'fox-ears',
    hairStyle: 'long',
    eyeStyle: 'standard',
    outfitStyle: 'sailor',
  },
  neko: {
    presetId: 'neko',
    hairColor: '#5b8def',
    hairDark: '#335db8',
    hairLight: '#93b8ff',
    eyeColor: '#f59e0b',
    eyeDark: '#b45309',
    skinColor: '#ffe5d9',
    skinShade: '#f8c9b8',
    outfitColor: '#1e293b',
    outfitAccent: '#38bdf8',
    accessory: 'cat-ears',
    hairStyle: 'long',
    eyeStyle: 'standard',
    outfitStyle: 'sailor',
  },
  cyber: {
    presetId: 'cyber',
    hairColor: '#22d3ee',
    hairDark: '#0e7490',
    hairLight: '#a5f3fc',
    eyeColor: '#ec4899',
    eyeDark: '#9d174d',
    skinColor: '#fce4da',
    skinShade: '#edc3b4',
    outfitColor: '#14172a',
    outfitAccent: '#8b5cf6',
    accessory: 'glasses',
    hairStyle: 'bob',
    eyeStyle: 'standard',
    outfitStyle: 'suit',
  },
  midnight: {
    presetId: 'midnight',
    hairColor: '#2d2438',
    hairDark: '#16111d',
    hairLight: '#5a4a70',
    eyeColor: '#ef4444',
    eyeDark: '#991b1b',
    skinColor: '#f7e7e2',
    skinShade: '#e3c7be',
    outfitColor: '#18131d',
    outfitAccent: '#e11d48',
    accessory: 'horns',
    hairStyle: 'long',
    eyeStyle: 'ringed',
    outfitStyle: 'choker',
  },
};

export const DEFAULT_AVATAR_APPEARANCE: AvatarAppearance = AVATAR_PRESETS.sakura;

function clampByte(n: number): number {
  return Math.max(0, Math.min(255, Math.round(n)));
}

/** Shift a `#rrggbb` hex color brighter (delta > 0) or darker (delta < 0). */
export function shadeHex(hex: string, factor: number): string {
  const clean = hex.replace('#', '');
  if (!/^[0-9a-fA-F]{6}$/.test(clean)) return hex;
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  const mix = (channel: number) =>
    factor >= 0 ? channel + (255 - channel) * factor : channel * (1 + factor);
  const toHex = (n: number) => clampByte(n).toString(16).padStart(2, '0');
  return `#${toHex(mix(r))}${toHex(mix(g))}${toHex(mix(b))}`;
}

function sanitizeHex(v: unknown, fallback: string): string {
  return typeof v === 'string' && /^#[0-9a-fA-F]{6}$/.test(v) ? v : fallback;
}

export function sanitizeAppearance(raw: unknown): AvatarAppearance {
  if (!raw || typeof raw !== 'object') return DEFAULT_AVATAR_APPEARANCE;
  const obj = raw as Record<string, unknown>;
  const presetId = VALID_PRESETS.includes(obj.presetId as AvatarPresetId)
    ? (obj.presetId as AvatarPresetId)
    : 'custom';
  const base = presetId !== 'custom' ? AVATAR_PRESETS[presetId] : DEFAULT_AVATAR_APPEARANCE;
  const hairColor = sanitizeHex(obj.hairColor, base.hairColor);
  const eyeColor = sanitizeHex(obj.eyeColor, base.eyeColor);
  const skinColor = sanitizeHex(obj.skinColor, base.skinColor);
  return {
    presetId,
    hairColor,
    hairDark: sanitizeHex(obj.hairDark, shadeHex(hairColor, -0.26)),
    hairLight: sanitizeHex(obj.hairLight, shadeHex(hairColor, 0.34)),
    eyeColor,
    eyeDark: sanitizeHex(obj.eyeDark, shadeHex(eyeColor, -0.35)),
    skinColor,
    skinShade: sanitizeHex(obj.skinShade, shadeHex(skinColor, -0.1)),
    outfitColor: sanitizeHex(obj.outfitColor, base.outfitColor),
    outfitAccent: sanitizeHex(obj.outfitAccent, base.outfitAccent),
    accessory: VALID_ACCESSORIES.includes(obj.accessory as AvatarAccessory)
      ? (obj.accessory as AvatarAccessory)
      : base.accessory,
    hairStyle: VALID_HAIR_STYLES.includes(obj.hairStyle as AvatarHairStyle)
      ? (obj.hairStyle as AvatarHairStyle)
      : base.hairStyle,
    eyeStyle: VALID_EYE_STYLES.includes(obj.eyeStyle as AvatarEyeStyle)
      ? (obj.eyeStyle as AvatarEyeStyle)
      : base.eyeStyle,
    outfitStyle: VALID_OUTFIT_STYLES.includes(obj.outfitStyle as AvatarOutfitStyle)
      ? (obj.outfitStyle as AvatarOutfitStyle)
      : base.outfitStyle,
  };
}

export function readAppearance(): AvatarAppearance {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return DEFAULT_AVATAR_APPEARANCE;
    const raw = window.localStorage.getItem(APPEARANCE_STORAGE_KEY);
    if (!raw) return DEFAULT_AVATAR_APPEARANCE;
    return sanitizeAppearance(JSON.parse(raw));
  } catch {
    return DEFAULT_AVATAR_APPEARANCE;
  }
}

export function writeAppearance(appearance: AvatarAppearance): void {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return;
    window.localStorage.setItem(APPEARANCE_STORAGE_KEY, JSON.stringify(appearance));
  } catch {
    // Ignore storage quota / privacy mode errors.
  }
}
