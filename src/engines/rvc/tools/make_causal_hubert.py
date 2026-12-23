"""Writes the causal HuBERT file read by rvcn::CausalHubert (lite mode 2 of the core API).

  make_causal_hubert.py --base pytorch_model.bin --causal causal.pt --out contentvec_causal.pt

--base    transformers HubertModel state dict of the model the causal encoder was distilled from (ContentVec).
          Only the convolutional feature extractor is taken from it.
--causal  the distilled causal encoder: a state dict (or {"state": state dict}) with
            proj.layer_norm.* / proj.projection.*   feature projection
            pos_w [768, 48, 128], pos_b [768]       positional convolution, weight norm already folded
            norm.*                                  encoder layer norm
            layers.N.*                              encoder layers, transformers HubertEncoderLayer names
--left    frames of left context of the self-attention the encoder was trained with (default 150)

The output is a plain PyTorch state dict in fp16 with the transformers HubertModel names, except
  encoder.pos_conv_embed.conv.weight [768, 48, 65]  folded weight, only the taps at input offsets -64 .. 0
  causal.left_context                [1] int64      the value of --left
Both inputs are read with weights_only=True (no code from the files is executed).  Needs only PyTorch.
"""

import argparse

import torch

FRONT = "feature_extractor."


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--base", required=True)
    ap.add_argument("--causal", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--left", type=int, default=None)
    a = ap.parse_args()

    base = torch.load(a.base, map_location="cpu", weights_only=True)
    ck = torch.load(a.causal, map_location="cpu", weights_only=True)
    st = ck["state"] if "state" in ck else ck
    left = a.left
    if left is None:
        left = int(ck.get("args", {}).get("left", 150)) if "state" in ck else 150

    out = {k: v for k, v in base.items() if k.startswith(FRONT)}
    if len(out) != 9:
        raise SystemExit(
            f"--base: expected the 9 feature extractor tensors of a HuBERT base model, found {len(out)}"
        )
    for k, v in st.items():
        if k.startswith("proj."):
            out["feature_projection." + k[5:]] = v
        elif k.startswith("norm."):
            out["encoder.layer_norm." + k[5:]] = v
        elif k.startswith("layers."):
            out["encoder." + k] = v
        elif k not in ("pos_w", "pos_b"):
            raise SystemExit(f"--causal: unexpected tensor {k}")
    w = st["pos_w"]
    half = w.shape[-1] // 2  # tap index of input offset 0
    out["encoder.pos_conv_embed.conv.weight"] = w[..., : half + 1].contiguous()
    out["encoder.pos_conv_embed.conv.bias"] = st["pos_b"]
    out = {k: v.detach().to(torch.float16).contiguous() for k, v in out.items()}
    out["causal.left_context"] = torch.tensor([left], dtype=torch.int64)
    torch.save(out, a.out)
    n = sum(v.numel() for v in out.values())
    print(f"{a.out}: {len(out)} tensors, {n} values, left context {left} frames")


if __name__ == "__main__":
    main()
