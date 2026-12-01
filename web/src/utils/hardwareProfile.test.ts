import { describe, expect, it } from 'vitest';
import {
  detectHardwareCapabilities,
  isPerformanceTier,
  isWeakGpuRenderer,
  resolvePerformanceBudget,
} from './hardwareProfile';

describe('hardwareProfile (Low-End PC detection & performance budgeting)', () => {
  it('identifies weak integrated and software WebGL GPU strings accurately', () => {
    expect(isWeakGpuRenderer('ANGLE (Intel, Intel(R) HD Graphics 4000 Direct3D11)')).toBe(true);
    expect(isWeakGpuRenderer('ANGLE (Intel, Intel(R) UHD Graphics 620 Direct3D11)')).toBe(true);
    expect(isWeakGpuRenderer('Google SwiftShader')).toBe(true);
    expect(isWeakGpuRenderer('Microsoft Basic Render Driver')).toBe(true);
    expect(isWeakGpuRenderer('NVIDIA GeForce RTX 3060')).toBe(false);
    expect(isWeakGpuRenderer('AMD Radeon RX 6600')).toBe(false);
  });

  it('auto-selects Low-End tier on <=4 CPU threads, <=4 GB RAM, or weak iGPU', () => {
    const potato = detectHardwareCapabilities({
      cpuCores: 2,
      deviceMemoryGb: 4,
      gpuRenderer: 'Intel(R) HD Graphics 520',
    });
    expect(potato.isLowEndHardware).toBe(true);

    const budget = resolvePerformanceBudget('auto', potato, 30);
    expect(budget.resolvedTier).toBe('low');
    expect(budget.isLowSpec).toBe(true);
    expect(budget.stageSizePx).toBe(512);
    expect(budget.stageMaxFps).toBe(24);
    expect(budget.cameraWidth).toBe(320);
    expect(budget.cameraHeight).toBe(240);
    expect(budget.springBoneStride).toBe(2);
    expect(budget.onnxLowMemory).toBe(true);
    expect(budget.onnxLiveHop16k).toBe(14400);
  });

  it('selects Ultra tier on 8+ core machines with discrete GPUs and honors explicit overrides', () => {
    const desktop = detectHardwareCapabilities({
      cpuCores: 12,
      deviceMemoryGb: 16,
      gpuRenderer: 'NVIDIA GeForce RTX 4070',
    });
    expect(desktop.isLowEndHardware).toBe(false);

    const autoBudget = resolvePerformanceBudget('auto', desktop, 60);
    expect(autoBudget.resolvedTier).toBe('ultra');
    expect(autoBudget.stageSizePx).toBe(1024);
    expect(autoBudget.stageMaxFps).toBe(60);

    const forcedLow = resolvePerformanceBudget('low', desktop, 60);
    expect(forcedLow.resolvedTier).toBe('low');
    expect(forcedLow.isLowSpec).toBe(true);
    expect(forcedLow.stageSizePx).toBe(512);
  });

  it('validates performance tier strings', () => {
    expect(isPerformanceTier('auto')).toBe(true);
    expect(isPerformanceTier('low')).toBe(true);
    expect(isPerformanceTier('balanced')).toBe(true);
    expect(isPerformanceTier('ultra')).toBe(true);
    expect(isPerformanceTier('extreme')).toBe(false);
  });
});
