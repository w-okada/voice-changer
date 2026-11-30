import { describe, expect, it } from 'vitest';
import { CURATED_AI_MODELS } from '../api/vcServerClient';
import { VOICE_PRESETS } from '../audio/dspCore';
import { BROWSER_ONNX_MODELS } from '../audio/onnxRvcEngine';
import { AVATAR_PRESETS } from '../character/avatarAppearance';
import { getBuiltInVrmById } from './vrmCatalog';
import {
  CHARACTER_PERSONAS,
  ILLUSTRATED_PORTRAITS,
  findPersonaByAvatarPreset,
  findPersonaByOnnxModel,
  findPersonaByServerSample,
  getPersonaById,
} from './characterPersonas';

describe('KageVox unified characterPersonas registry', () => {
  it('pairs every persona with a valid AvatarPreset, 3D VRM rig, ONNX voice model, and DSP preset', () => {
    const onnxIds = new Set(BROWSER_ONNX_MODELS.map((m) => m.id));
    const dspIds = new Set(VOICE_PRESETS.map((p) => p.id));
    const serverIds = new Set(CURATED_AI_MODELS.map((m) => m.id));

    expect(CHARACTER_PERSONAS.length).toBe(14);
    const animePersonas = CHARACTER_PERSONAS.filter((p) => p.group === 'anime');
    expect(animePersonas.length).toBe(9);

    for (const persona of CHARACTER_PERSONAS) {
      expect(AVATAR_PRESETS[persona.avatarPresetId]).toBeDefined();
      expect(getBuiltInVrmById(persona.vrmModelId)).toBeDefined();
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

  it('provides all 9 bundled illustrated anime portraits and bidirectional lookups', () => {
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

    expect(getPersonaById('yae-miko')?.onnxModelId).toBe('TokinaShigure_o');
    expect(getPersonaById('yae-miko')?.vrmModelId).toBe('sendagaya-shino');
    expect(findPersonaByAvatarPreset('makima')?.onnxModelId).toBe('JVNV_F2_o');
    expect(findPersonaByAvatarPreset('custom')).toBeUndefined();
    expect(findPersonaByOnnxModel('JVNV_M1_o')?.avatarPresetId).toBe('gojo');
    expect(findPersonaByServerSample('GojoSatoru_RVC')?.avatarPresetId).toBe('gojo');
  });
});
