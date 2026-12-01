import * as ort from "onnxruntime-web/webgpu";

/** navigator.gpu may exist even when no usable adapter is available. */
export const canUseWebGpu = async (): Promise<boolean> => {
  if (typeof navigator === "undefined" || !globalThis.isSecureContext) return false;
  const gpu = (navigator as Navigator & {
    gpu?: { requestAdapter(): Promise<unknown | null> };
  }).gpu;
  if (!gpu) return false;
  try {
    return (await gpu.requestAdapter()) != null;
  } catch {
    return false;
  }
};

/** Fall back per graph when operators, drivers or GPU memory prevent initialization. */
export const createBrowserSession = async (
  bytes: ArrayBuffer,
  options: ort.InferenceSession.SessionOptions = {},
): Promise<ort.InferenceSession> => {
  if (await canUseWebGpu()) {
    try {
      return await ort.InferenceSession.create(bytes, {
        ...options, executionProviders: ["webgpu", "wasm"],
      });
    } catch {
      // Retry on CPU; propagate the CPU error if the model itself is invalid.
    }
  }
  return ort.InferenceSession.create(bytes, { ...options, executionProviders: ["wasm"] });
};
