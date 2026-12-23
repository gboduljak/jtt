import os
from typing import List

import torch
import torch.nn as nn
from einops import rearrange

_HUB = os.environ.get("JTT_HUB_DIR") or torch.hub.get_dir()
DINOV3_REPO: str = os.environ.get("DINOV3_REPO_DIR", os.path.join(_HUB, "dinov3"))
DINOV3_LARGE: str = "dinov3_vitl16"
DINOV3_WEIGHTS = {
    DINOV3_LARGE: os.environ.get(
        "DINOV3_VITL16_WEIGHTS",
        os.path.join(_HUB, "checkpoints", "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"),
    ),
}
DINOV3_EMBED_DIM = {DINOV3_LARGE: 1024}
DINOV3_LARGE_LAYERS: List[int] = [5, 11, 17, 23]

IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)

DINOV3_LAYER_STD = {
    DINOV3_LARGE: {5: 1.802, 11: 1.710, 17: 1.066, 23: 0.292},
}


def load_dinov3(version: str, device: torch.device) -> nn.Module:
    model = torch.hub.load(
        DINOV3_REPO,
        version,
        source="local",
        pretrained=False,
    )
    state_dict = torch.load(
        DINOV3_WEIGHTS[version],
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()


def preprocess_dinov3(rgb: torch.Tensor) -> torch.Tensor:
    x = rearrange(rgb, "b h w c -> b c h w").float()
    x = x.clamp(0, 255).to(torch.uint8).float() / 255.0
    mean = x.new_tensor(IMAGENET_DEFAULT_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(IMAGENET_DEFAULT_STD).view(1, 3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def extract_patch_features_dinov3(
    model: nn.Module,
    rgb: torch.Tensor,
    version: str = DINOV3_LARGE,
    export_feat_layers: List[int] = DINOV3_LARGE_LAYERS,
    norm: bool = True,
    standardize: bool = True,
) -> torch.Tensor:
    with torch.autocast(device_type=rgb.device.type, enabled=False):
        fs = model.get_intermediate_layers(
            preprocess_dinov3(rgb),
            n=export_feat_layers,
            reshape=True,
            norm=norm,
        )
    if standardize and norm:
        scales = DINOV3_LAYER_STD[version]
        fs = [f / scales[layer] for f, layer in zip(fs, export_feat_layers)]
    f = torch.cat(fs, dim=1)
    return rearrange(f, "b c h w -> b h w c")
