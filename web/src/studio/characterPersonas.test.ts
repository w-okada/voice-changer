import { describe, expect, it } from 'vitest';
import { CURATED_AI_MODELS } from '../api/vcServerClient';
import { VOICE_PRESETS } from '../audio/dspCore';
import { BROWSER_ONNX_MODELS } from '../audio/onnxRvcEngine';
import { AVATAR_PRESETS } from '../character/avatarAppearance';
import { BUILTIN_VRM_MODELS, getBuiltInVrmById } from './vrmCatalog';
import {
  CHARACTER_PERSONAS,
  ILLUSTRATED_PORTRAITS,
  findPersonaByAvatarPreset,
  findPersonaByOnnxModel,
  findPersonaByServerSample,
  getPersonaById,
} from './characterPersonas';

describe('KageVox unified characterPersonas registry', () => {
  it('pairs every persona with a real 3D VRM rig, AvatarPreset, verified ONNX voice, and Live DSP preset', () => {
    const onnxIds = new Set(BROWSER_ONNX_MODELS.map((m) => m.id));
    const dspIds = new Set(VOICE_PRESETS.map((p) => p.id));
    const serverIds = new Set(CURATED_AI_MODELS.map((m) => m.id));

    expect(CHARACTER_PERSONAS.length).toBe(14);
    expect(BUILTIN_VRM_MODELS.length).toBeGreaterThanOrEqual(11);
    const animePersonas = CHARACTER_PERSONAS.filter((p) => p.group === 'anime');
    expect(animePersonas.length).toBe(9);

    for (const persona of CHARACTER_PERSONAS) {
      expect(AVATAR_PRESETS[persona.avatarPresetId]).toBeDefined();
      expect(getBuiltInVrmById(persona.vrmModelId)).toBeDefined();
      expect(persona.vrmStyle.hairColor).toMatch(/^#[0-9a-f]{6}$/i);
      expect(persona.vrmStyle.eyeColor).toMatch(/^#[0-9a-f]{6}$/i);
      expect(onnxIds.has(persona.onnxModelId)).toBe(true);
      expect(dspIds.has(persona.dspPresetId)).toBe(true);
      if (persona.serverSampleId) {
        expect(serverIds.has(persona.serverSampleId)).toBe(true);
      }
      if (persona.portraitUrl) {
        expect(persona.portraitUrl).toMatch(/^\.\/avatars\/[a-z-]+\.webp$/);
      }
    }
  });

  it('provides all 9 anime personas with 3D VRM rigs, previews, and bidirectional lookups', () => {
    expect(ILLUSTRATED_PORTRAITS.map((p) => p.id)).toEqual([
      'yae-miko',
      'makima',
      'power',
      'hinata',
      'mikasa',
      'misa',
      'raiden',
      'maki',
      'gojo',
    ]);

    expect(getPersonaById('yae-miko')?.vrmModelId).toBe('sendagaya-shino');
    expect(getPersonaById('yae-miko')?.dspPresetId).toBe('yae-miko-dsp');
    expect(getPersonaById('yae-miko')?.onnxModelId).toBe('TokinaShigure_o');
    expect(getPersonaById('gojo')?.vrmModelId).toBe('avatar-sample-c');
    expect(getPersonaById('gojo')?.onnxModelId).toBe('JVNV_M1_o');
    expect(findPersonaByAvatarPreset('makima')?.dspPresetId).toBe('makima-dsp');
    expect(findPersonaByAvatarPreset('custom')).toBeUndefined();
    expect(findPersonaByOnnxModel('JVNV_M1_o')?.avatarPresetId).toBe('gojo');
    expect(findPersonaByServerSample('GojoSatoru_RVC')?.avatarPresetId).toBe('gojo');
  });
});
