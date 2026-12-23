import os
from typing import Sequence, Tuple, Union

import torch
import torch.nn as nn
from einops import rearrange
from torchvision import transforms

VJEPA_2_1_BASE: str = "vjepa2_1_vit_base_384"
VJEPA_2_1_FILES = {VJEPA_2_1_BASE: "vjepa2_1_vitb_dist_vitG_384.pt"}
EMBED_DIM = {VJEPA_2_1_BASE: 768}
PATCH_SIZE = 16

IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)


class MaybeToTensor(transforms.ToTensor):
    def __call__(self, pic):
        if isinstance(pic, torch.Tensor):
            return pic
        return super().__call__(pic)


def make_transform(
    *,
    resize_size: Union[int, Tuple[int, int]] = 256,
    interpolation=transforms.InterpolationMode.BICUBIC,
    mean: Sequence[float] = IMAGENET_DEFAULT_MEAN,
    std: Sequence[float] = IMAGENET_DEFAULT_STD,
) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(resize_size, interpolation=interpolation),
        MaybeToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


VJEPA_2_1_KUBRIC_256_256_TRANSFORM = make_transform(resize_size=(256, 256))


def preprocess(rgb: torch.Tensor, transform=VJEPA_2_1_KUBRIC_256_256_TRANSFORM) -> torch.Tensor:
    from PIL import Image
    b, *_ = rgb.shape
    x = torch.stack([
        transform(Image.fromarray(rgb[idx].detach().cpu().numpy()))
        for idx in range(b)
    ])
    return x.to(rgb.device)


def hub_dir() -> str:
    return os.environ.get("JTT_HUB_DIR", torch.hub.get_dir())


def load(version: str, device) -> nn.Module:
    root = hub_dir()
    path = os.path.join(root, "checkpoints", VJEPA_2_1_FILES[version])
    assert os.path.isfile(path), f"missing {path} (see vjepa.py)"
    torch.hub.set_dir(root)
    encoder, _ = torch.hub.load(
        os.path.join(root, "facebookresearch_vjepa2_main"), version, source="local", pretrained=True)
    encoder.return_hierarchical = True
    return encoder.to(device).eval()


@torch.no_grad
def patchify_vjepa2_1(
    feature_extractor: nn.Module,
    rgb: torch.Tensor,
    transform=VJEPA_2_1_KUBRIC_256_256_TRANSFORM
) -> torch.Tensor:
    b, t, H, W, _ = rgb.shape
    x = rearrange(rgb, "b t h w c -> (b t) h w c")
    x = preprocess(x, transform=transform)
    x = rearrange(x, "(b t) c h w -> b c t h w", b=b, t=t)
    f = feature_extractor.forward(x)
    return rearrange(
        f, "(b t) (h w) c -> b t h w c", b=b, t=t, h=H // PATCH_SIZE, w=W // PATCH_SIZE)
