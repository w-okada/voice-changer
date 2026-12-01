import torch
import onnxruntime
from const import EnumInferenceTypes
from voice_changer.RVC.deviceManager.DeviceManager import DeviceManager
from voice_changer.RVC.inferencer.Inferencer import Inferencer
import numpy as np


class OnnxRVCInferencer(Inferencer):
    def loadModel(self, file: str, gpu: int, inferencerTypeVersion: str | None = None):
        self.setProps(EnumInferenceTypes.onnxRVC, file, True, gpu)
        (
            onnxProviders,
            onnxProviderOptions,
            onnxSessionOptions,
        ) = DeviceManager.get_instance().getOnnxExecutionProvider(gpu)

        onnx_session = onnxruntime.InferenceSession(
            file, sess_options=onnxSessionOptions, providers=onnxProviders, provider_options=onnxProviderOptions
        )

        # check half-precision
        first_input_type = onnx_session.get_inputs()[0].type
        if first_input_type == "tensor(float)":
            self.isHalf = False
        else:
            self.isHalf = True

        self.model = onnx_session

        self.inferencerTypeVersion = inferencerTypeVersion

        return self

    def infer(
        self,
        feats: torch.Tensor,
        pitch_length: torch.Tensor,
        pitch: torch.Tensor,
        pitchf: torch.Tensor,
        sid: torch.Tensor,
        convert_length: int | None,
    ) -> torch.Tensor:
        if pitch is None or pitchf is None:
            raise RuntimeError("[Voice Changer] Pitch or Pitchf is not found.")

        input_types = {inp.name: inp.type for inp in self.model.get_inputs()}
        output_name = self.model.get_outputs()[0].name if self.model.get_outputs() else "audio"

        feats_key = "feats" if "feats" in input_types else ("phone" if "phone" in input_types else next(iter(input_types), "feats"))
        len_key = "p_len" if "p_len" in input_types else ("phone_lengths" if "phone_lengths" in input_types else None)
        sid_key = "sid" if "sid" in input_types else ("ds" if "ds" in input_types else None)

        feeds = {
            feats_key: feats.cpu().numpy().astype(
                np.float16 if input_types.get(feats_key) == "tensor(float16)" else np.float32
            ),
        }
        if len_key:
            feeds[len_key] = pitch_length.cpu().numpy().astype(np.int64)
        if "pitch" in input_types:
            feeds["pitch"] = pitch.cpu().numpy().astype(np.int64)
        if "pitchf" in input_types:
            feeds["pitchf"] = pitchf.cpu().numpy().astype(
                np.float16 if input_types.get("pitchf") == "tensor(float16)" else np.float32
            )
        if sid_key:
            feeds[sid_key] = sid.cpu().numpy().astype(np.int64)
        if "rnd" in input_types:
            t_frames = int(feats.shape[1])
            rnd_dtype = np.float16 if input_types.get("rnd") == "tensor(float16)" else np.float32
            feeds["rnd"] = np.random.randn(1, 192, t_frames).astype(rnd_dtype)

        audio1 = self.model.run([output_name], feeds)

        raw = np.asarray(audio1[0])
        if raw.dtype == np.int16:
            raw = raw.astype(np.float32) / 32768.0
        if self.inferencerTypeVersion in ("v2.1", "v2.2", "v1.1"):
            res = raw
        else:
            res = np.clip(raw.reshape(-1), -1.0, 1.0)
        return torch.tensor(res)

        # return torch.tensor(np.array(audio1))

    def getInferencerInfo(self):
        inferencer = super().getInferencerInfo()
        inferencer["onnxExecutionProvider"] = self.model.get_providers()
        return inferencer
