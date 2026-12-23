from typing import Literal, Tuple

import torch
import torch.nn.functional as F
from einops import rearrange

#################################################################################
#                                   Sampling                                    #
#################################################################################

def pixel_center_grid(h, w, device=torch.device('cpu')):
    w, h = torch.meshgrid(
        torch.arange(h, dtype=torch.float, device=device) + 0.5,
        torch.arange(w, dtype=torch.float, device=device) + 0.5,
        indexing='xy'
    )
    return torch.stack([w, h], dim=-1)  # Shape (h, w, 2)


def get_normalized_patch_centers(
    image_size: Tuple[int, int],
    num_horizontal_patches: int,
    num_vertical_patches: int,
    device: torch.device
) -> torch.Tensor:
    [h, w] = image_size
    # Create meshgrid of patch indices
    i, j = torch.meshgrid(
        torch.linspace(
            0.5,
            num_vertical_patches - 0.5,
            num_vertical_patches,
            device=device
        ),
        torch.linspace(
            0.5,
            num_horizontal_patches - 0.5,
            num_horizontal_patches,
            device=device
        ),
        indexing='ij'
    )
    # Calculate centers
    centers_x = j * (w / num_horizontal_patches)
    centers_y = i * (h / num_vertical_patches)
    # Stack coordinates
    centers = (
        torch.stack([centers_x, centers_y], dim=-1).view(
            (num_vertical_patches * num_horizontal_patches, -1)
        )
    )
    scale = torch.tensor([w, h], device=device)
    # Normalize to [-1,1]
    centers = (
        (centers / scale) * 2 - 1
    )  # [(p * p), 2]
    return centers


def sample(
    features: torch.Tensor,
    coords: torch.Tensor,
    mode: Literal["bilinear", "nearest"] = "bilinear",
    align_corners: bool = True
) -> torch.Tensor:
    # features: BxNxCxHxW
    # coords: BxNx2
    # Assumes coords are normalized, expressed according to 'xy' notation.
    B, N, C, H, W = features.shape
    B, N, _ = coords.shape
    # transpose grid coords (indexes to height width)
    # coords = coords[:, :, [1, 0]]
    features = rearrange(
        features,
        "b n c h w -> (b n) c h w"
    )
    # normalized_coords = (
    #     (coords / (max_coord - 1)) * 2 - 1
    # )  # [B, N, 2]
    sampling_grid = rearrange(
        coords,
        "b n k -> (b n) () () k"
    )  # [(BxN) 1 1 k]
    sampled_features = F.grid_sample(
        features,
        sampling_grid,
        mode=mode,
        align_corners=align_corners
    )  # [(B N), C, 1, 1]
    return (
        sampled_features
        .view((B, N, C))
    )  # [B, N, C]
