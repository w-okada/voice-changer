import { describe, expect, it } from 'vitest';
import { classifyVrmMaterialRole } from './vrmRenderer';
import { buildJsDelivrMirror, buildGithubApiRawFallback } from '../studio/vrmCatalog';
import { resolveRelativeUrl } from '../studio/live2dCatalog';

describe('classifyVrmMaterialRole', () => {
  it('classifies ALL VRoid hair layers including Hair_00_HAIR_02 as hair', () => {
    expect(classifyVrmMaterialRole('F00_000_Hair_00_HAIR_01 (Instance)')).toBe('hair');
    expect(classifyVrmMaterialRole('F00_000_Hair_00_HAIR_02 (Instance)')).toBe('hair');
    expect(classifyVrmMaterialRole('N00_000_HairBack_00_HAIR_01')).toBe('hair');
    expect(classifyVrmMaterialRole('Hair_00_HAIR_02_OUTLINE', false)).toBe('other');
    expect(classifyVrmMaterialRole('F00_000_Hair_00_HAIR_01', true)).toBe('other');
  });

  it('classifies hairpins and ribbons without accidentally tinting them as hair', () => {
    expect(classifyVrmMaterialRole('F00_000_Hairpin_01')).toBe('other');
    expect(classifyVrmMaterialRole('F00_000_Ribbon_01')).toBe('accent');
  });

  it('separates neck accessories/scarves into accent and tops/bottoms into cloth', () => {
    expect(classifyVrmMaterialRole('F00_001_01_AccessoryNeck_01_CLOTH')).toBe('accent');
    expect(classifyVrmMaterialRole('Scarf_Red_Mat')).toBe('accent');
    expect(classifyVrmMaterialRole('F00_001_01_Tops_01_CLOTH')).toBe('cloth');
    expect(classifyVrmMaterialRole('F00_001_01_Bottoms_01_CLOTH')).toBe('cloth');
    expect(classifyVrmMaterialRole('Onepiece_Dress_01')).toBe('cloth');
    expect(classifyVrmMaterialRole('F00_000_00_Body_00_SKIN')).toBe('other');
  });

  it('classifies brows and eye irises accurately while protecting sclera and highlights', () => {
    expect(classifyVrmMaterialRole('F00_000_00_FaceBrow_00_FACE')).toBe('brow');
    expect(classifyVrmMaterialRole('F00_000_00_EyeIris_00_EYE')).toBe('eye');
    expect(classifyVrmMaterialRole('F00_000_00_EyeWhite_00_EYE')).toBe('other');
    expect(classifyVrmMaterialRole('F00_000_00_EyeHighlight_00_EYE')).toBe('other');
  });
});

describe('VRM & Live2D mirror / URL resolution', () => {
  it('builds a jsDelivr mirror and GitHub API raw fallback for raw.githubusercontent.com VRMs', () => {
    const raw =
      'https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/stable/AvatarSample_A.vrm';
    expect(buildJsDelivrMirror(raw)).toBe(
      'https://cdn.jsdelivr.net/gh/madjin/vrm-samples@master/vroid/stable/AvatarSample_A.vrm',
    );
    expect(buildGithubApiRawFallback(raw)).toBe(
      'https://api.github.com/repos/madjin/vrm-samples/contents/vroid/stable/AvatarSample_A.vrm?ref=master',
    );
  });

  it('resolves Live2D relative paths including ../ and query params cleanly', () => {
    const base =
      'https://api.github.com/repos/Live2D/CubismWebSamples/contents/Samples/Resources/Mao/Mao.model3.json?ref=develop';
    expect(resolveRelativeUrl(base, 'Mao.4096/texture_00.png')).toBe(
      'https://api.github.com/repos/Live2D/CubismWebSamples/contents/Samples/Resources/Mao/Mao.4096/texture_00.png?ref=develop',
    );
    expect(resolveRelativeUrl(base, '../Shared/common.png')).toBe(
      'https://api.github.com/repos/Live2D/CubismWebSamples/contents/Samples/Resources/Shared/common.png?ref=develop',
    );
  });
});
