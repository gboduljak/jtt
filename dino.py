import os
from typing import TypedDict

import torch
from einops import rearrange
from transformers import AutoImageProcessor, AutoModel

DINO_PATH = os.environ.get("JTT_DINO_PATH", "facebook/dinov2-small")


class DINO(TypedDict):
    pooler_output: torch.Tensor
    last_hidden_state: torch.Tensor


@torch.no_grad()
def encode_frames(
    frames: torch.Tensor,
    processor: AutoImageProcessor,
    dino: AutoModel,
    device: torch.device
):
    b, t, *_ = frames.shape
    frames = rearrange(
        frames,
        "b t h w c -> (b t) h w c"
    )
    # Encode reference frames
    inputs = processor(
        images=frames.detach().cpu(),
        size={"height": 224, "width": 224},
        return_tensors="pt"
    )  # type: ignore
    inputs = {
        k: v.to(device)
        for k, v in inputs.items()
    }
    return rearrange(
        dino(**inputs)["last_hidden_state"][:, 1:, :],
        "(b t) (h w) d -> b t h w d",
        b=b,
        t=t,
        h=16,
        w=16
    )
