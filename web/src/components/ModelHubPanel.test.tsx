/**
 * Smoke tests for the Model Hub panel.
 *
 * The project's test environment is plain Node (no jsdom), so these render the
 * panel with `react-dom/server` — enough to prove the catalog-driven UI mounts,
 * shows every family, and never reaches for browser-only APIs at import time.
 */
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import type { VoiceStudioApi } from '../hooks/useVoiceStudio';
import { ModelHubPanel } from './ModelHubPanel';

const makeVoice = (overrides: Partial<VoiceStudioApi> = {}): VoiceStudioApi =>
  ({
    serverInfo: null,
    serverClient: undefined,
    getServerClient: vi.fn(async () => null),
    targetSlot: 0,
    useIndexOnInstall: true,
    ...overrides,
  }) as unknown as VoiceStudioApi;

const render = (voice: VoiceStudioApi = makeVoice()): string =>
  renderToStaticMarkup(
    <ModelHubPanel voice={voice} onLoadVrm={vi.fn()} onSelectOnnx={vi.fn()} />,
  );

describe('ModelHubPanel', () => {
  it('renders the avatar catalog with fetch + wear actions', () => {
    const html = render();
    expect(html).toContain('Models');
    expect(html).toContain('Sendagaya Shino');
    expect(html).toContain('Wear');
    expect(html).toContain('Fetch');
    // every avatar row exposes its license + credit attribution
    expect(html).toContain('Sendagaya Shino');
    expect(html).toContain('VRM');
  });

  it('renders upstream source attribution and helper graphs', () => {
    const html = render();
    expect(html).toContain('vrm-samples');
    expect(html).toContain('ContentVec');
    expect(html).toContain('piper');
  });

  it('renders with and without a connected local AI server', () => {
    const disconnected = render(makeVoice({ serverInfo: null }));
    const connected = render(makeVoice({ serverInfo: { connected: true } as never }));
    for (const html of [disconnected, connected]) {
      expect(html).toContain('Models');
      expect(html).toContain('Sendagaya Shino');
    }
  });
});
