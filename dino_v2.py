import os
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torchvision.transforms.functional as F
from einops import rearrange
from torchvision import transforms

# --- Paths ---
HUB_DIR: str = os.environ.get("JTT_HUB_DIR") or torch.hub.get_dir()
torch.hub.set_dir(HUB_DIR)
DINOV2_REPO: str = f"{HUB_DIR}/facebookresearch_dinov2_main"
DINOV2_LARGE_REGISTERS: str = "dinov2_vitl14_reg"
DINOV2_LARGE_REGISTERS_WEIGHTS: str = f"{HUB_DIR}/checkpoints/{DINOV2_LARGE_REGISTERS}4_pretrain.pth"
DINOV2_SMALL_REGISTERS: str = "dinov2_vits14_reg"
DINOV2_SMALL_REGISTERS_WEIGHTS: str = f"{HUB_DIR}/checkpoints/{DINOV2_SMALL_REGISTERS}4_pretrain.pth"
DINOV2_GIANT_REGISTERS: str = "dinov2_vitg14_reg"
DINOV2_GIANT_REGISTERS_WEIGHTS: str = f"{HUB_DIR}/checkpoints/{DINOV2_GIANT_REGISTERS}4_pretrain.pth"
DINOV2_SMALL: str = "dinov2_vits14"
DINOV2_SMALL_WEIGHTS: str = f"{HUB_DIR}/checkpoints/{DINOV2_SMALL}_pretrain.pth"

DINOV2_WEIGHTS = {
    DINOV2_SMALL : DINOV2_SMALL_WEIGHTS,
    DINOV2_SMALL_REGISTERS: DINOV2_SMALL_REGISTERS_WEIGHTS,
    DINOV2_LARGE_REGISTERS: DINOV2_LARGE_REGISTERS_WEIGHTS,
    DINOV2_GIANT_REGISTERS: DINOV2_GIANT_REGISTERS_WEIGHTS
}
DINOV2_EMBED_DIM = {
    DINOV2_SMALL: 384,
    DINOV2_SMALL_REGISTERS: 384,
    DINOV2_LARGE_REGISTERS: 1024,
    DINOV2_GIANT_REGISTERS: 1536
}
# Standard ImageNet Statistics
# Use timm's names
IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)

class MaybeToTensor(transforms.ToTensor):
    def __call__(self, pic):
        if isinstance(pic, torch.Tensor):
            return pic
        return super().__call__(pic)

def make_normalize_transform(
    mean: Sequence[float] = IMAGENET_DEFAULT_MEAN,
    std: Sequence[float] = IMAGENET_DEFAULT_STD,
) -> transforms.Normalize:
    return transforms.Normalize(mean=mean, std=std)

def make_classification_eval_transform(
    *,
    resize_size: int = 256,
    interpolation=transforms.InterpolationMode.BICUBIC,
    crop_size: int = 224,
    mean: Sequence[float] = IMAGENET_DEFAULT_MEAN,
    std: Sequence[float] = IMAGENET_DEFAULT_STD,
) -> transforms.Compose:
    transforms_list = [
        transforms.Resize(resize_size, interpolation=interpolation),
        transforms.CenterCrop(crop_size),
        MaybeToTensor(),
        make_normalize_transform(mean=mean, std=std),
    ]
    return transforms.Compose(transforms_list)

def make_kubric_transform(
    *,
    resize_size: int = 256,
    interpolation=transforms.InterpolationMode.BICUBIC,
    mean: Sequence[float] = IMAGENET_DEFAULT_MEAN,
    std: Sequence[float] = IMAGENET_DEFAULT_STD,
) -> transforms.Compose:
    transforms_list = [
        transforms.Resize(resize_size, interpolation=interpolation),
        MaybeToTensor(),
        make_normalize_transform(mean=mean, std=std),
    ]
    return transforms.Compose(transforms_list)

make_transform = make_kubric_transform

DINOV2_KUBRIC_TRANSFORM = make_kubric_transform(resize_size=224)
DINOV2_PHYSICS101_TRANSFORM = make_kubric_transform(resize_size=(252, 462))

def preprocess(rgb: torch.Tensor, transform=DINOV2_KUBRIC_TRANSFORM) -> torch.Tensor:
  from PIL import Image
  b, *_ = rgb.shape
  device = rgb.device
  # rgb: [b, h, w, c]
  x = torch.stack([
      transform(Image.fromarray(rgb[idx].detach().cpu().numpy()))
      for idx in range(b)
  ]) # type: ignore
  x = x.to(device)
  return x

@torch.no_grad
def extract_patch_features(
    model: nn.Module,
    imgs: torch.Tensor,
    export_feat_layers: int | List[int] = 1,
    norm: bool = True
):
  fs = model.get_intermediate_layers(
    imgs,
    n=export_feat_layers,
    reshape=True,
    norm=norm
  ) # type: ignore
  f = torch.cat(fs, dim=1)
  f = rearrange(f, "b c h w -> b h w c")
  return f

