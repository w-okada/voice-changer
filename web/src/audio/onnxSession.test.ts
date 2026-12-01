import { afterEach, describe, expect, it, vi } from "vitest";
import * as ort from "onnxruntime-web/webgpu";
import { createBrowserSession } from "./onnxSession";

vi.mock("onnxruntime-web/webgpu", () => ({ InferenceSession: { create: vi.fn() } }));
const create = vi.mocked(ort.InferenceSession.create);
const bytes = new ArrayBuffer(8);
const session = {} as ort.InferenceSession;
const setGpu = (requestAdapter = vi.fn().mockResolvedValue({})) => {
  vi.stubGlobal("isSecureContext", true);
  vi.stubGlobal("navigator", { gpu: { requestAdapter } });
};
afterEach(() => { vi.unstubAllGlobals(); vi.resetAllMocks(); });

describe("browser ONNX provider selection", () => {
  it("prefers GPU with CPU operator fallback and preserves memory options", async () => {
    setGpu();
    create.mockResolvedValue(session);
    expect(await createBrowserSession(bytes, { enableMemPattern: false })).toBe(session);
    expect(create).toHaveBeenCalledExactlyOnceWith(bytes, {
      enableMemPattern: false, executionProviders: ["webgpu", "wasm"],
    });
  });
  it.each([null, new Error("adapter denied")])("uses CPU when adapter lookup fails: %s", async (result) => {
    setGpu(result instanceof Error ? vi.fn().mockRejectedValue(result) : vi.fn().mockResolvedValue(result));
    create.mockResolvedValue(session);
    await createBrowserSession(bytes);
    expect(create).toHaveBeenCalledExactlyOnceWith(bytes, { executionProviders: ["wasm"] });
  });
  it("uses CPU when WebGPU is absent", async () => {
    vi.stubGlobal("navigator", {});
    vi.stubGlobal("isSecureContext", true);
    create.mockResolvedValue(session);
    await createBrowserSession(bytes);
    expect(create).toHaveBeenCalledExactlyOnceWith(bytes, { executionProviders: ["wasm"] });
  });
  it("does not request an adapter in insecure contexts", async () => {
    const request = vi.fn();
    setGpu(request);
    vi.stubGlobal("isSecureContext", false);
    create.mockResolvedValue(session);
    await createBrowserSession(bytes);
    expect(request).not.toHaveBeenCalled();
    expect(create).toHaveBeenCalledExactlyOnceWith(bytes, { executionProviders: ["wasm"] });
  });
  it("retries rejected GPU graphs on CPU", async () => {
    setGpu();
    create.mockRejectedValueOnce(new Error("unsupported operator")).mockResolvedValueOnce(session);
    expect(await createBrowserSession(bytes)).toBe(session);
    expect(create).toHaveBeenNthCalledWith(2, bytes, { executionProviders: ["wasm"] });
  });
  it("propagates CPU errors for invalid models", async () => {
    setGpu();
    create.mockRejectedValueOnce(new Error("GPU failed")).mockRejectedValueOnce(new Error("invalid model"));
    await expect(createBrowserSession(bytes)).rejects.toThrow("invalid model");
  });
});
