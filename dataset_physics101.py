from typing import Tuple

import numpy as np
import torch

from parametrizations import deltas2tracks
from utils.normalization import normalize_points

PHYSICS101_ROOT = "data/physics101"
IMG_HEIGHT = 256
IMG_WIDTH = 464
TRAJ_LENGTH = 30
GRID_HEIGHT = 64
GRID_WIDTH = 116
GRID_STEP = 4.0
GRID_OFFSET = 2.5
EVAL_STRIDE = 2
PATCH_GRID_HEIGHT = 18
PATCH_GRID_WIDTH = 33
SCENARIOS = ("fall", "liquid", "multi", "ramp", "spring")
VIEWS = ("camera", "kinect")

TRACK_MEAN = (232.55009, 128.93567)
TRACK_STD = 109.64359
DELTA_MEAN = (-1.8095384e-05, 0.00022699789)
DELTA_STD = 0.01165339
OFFSET_MEAN = (-0.0003048595, 0.0032449317)
OFFSET_STD = 0.14239473


def grid_queries(stride: int = 1, phase: Tuple[int, int] = (0, 0)) -> np.ndarray:
    ys = GRID_OFFSET + GRID_STEP * np.arange(GRID_HEIGHT, dtype=np.float32)[phase[0]::stride]
    xs = GRID_OFFSET + GRID_STEP * np.arange(GRID_WIDTH, dtype=np.float32)[phase[1]::stride]
    return np.stack(np.meshgrid(xs, ys, indexing="xy"), axis=-1).reshape(-1, 2)


def grid_index(stride: int = EVAL_STRIDE, phase: Tuple[int, int] = (0, 0)) -> np.ndarray:
    index = np.arange(GRID_HEIGHT * GRID_WIDTH).reshape(GRID_HEIGHT, GRID_WIDTH)
    return index[phase[0]::stride, phase[1]::stride].reshape(-1)


def encode_queries(queries: torch.Tensor, traj_length: int = TRAJ_LENGTH) -> Tuple[torch.Tensor, torch.Tensor]:
    b, n, _ = queries.shape
    x = queries.new_zeros((b, traj_length, n, 2))
    x[:, 0] = normalize_points(queries, IMG_WIDTH, IMG_HEIGHT)
    denoising_mask = torch.ones_like(x)
    denoising_mask[:, 0] = 0.0
    return x, denoising_mask


def decode_tracks(x: torch.Tensor, queries: torch.Tensor, parametrization: str = "deltas") -> torch.Tensor:
    mean = x.new_tensor(TRACK_MEAN)
    start = ((queries - mean) / TRACK_STD)[:, None]
    match parametrization:
        case "deltas":
            deltas = x[:, 1:] * DELTA_STD + x.new_tensor(DELTA_MEAN)
            tracks = deltas2tracks(deltas, start, dim=1)
        case "offsets":
            offsets = x[:, 1:] * OFFSET_STD + x.new_tensor(OFFSET_MEAN)
            tracks = torch.cat([start, start + offsets], dim=1)
        case "absolute":
            tracks = torch.cat([start, x[:, 1:]], dim=1)
        case _:
            raise NotImplementedError(parametrization)
    return tracks * TRACK_STD + mean
