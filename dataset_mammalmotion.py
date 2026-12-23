import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from models.shared.grid_sampler import get_normalized_patch_centers
from parametrizations import deltas2tracks, tracks2deltas
from utils.normalization import normalize_points

MAMMALMOTION_ROOT = "data/mammalmotion"
IMG_SIZE = 256
TRAJ_LENGTH = 32
MAX_POINTS = 500
MIN_POINTS = 32
NUM_HISTORY = 4
GRID_SIZE = 16

EXCLUDED_WINDOWS = Path(__file__).with_name("mammalmotion") / "mammalmotion_excluded_windows.json"

TRACK_MEAN = (127.929, 129.769)
TRACK_STD = 48.088
DELTA_MEAN = (3.5786e-06, 2.3993e-05)
DELTA_STD = 0.0370463
DISPLACEMENT_STD = 0.108
SLOW_REF_DISPLACEMENT = 0.167
SLOW_REF_HISTORY = 0.735


class MammalMotion(Dataset):
    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        names: Optional[Sequence[str]] = None,
        point_index: Optional[Dict[str, Sequence[int]]] = None,
        traj_length: int = TRAJ_LENGTH,
        max_points: int = MAX_POINTS,
        min_points: int = MIN_POINTS,
        return_name: bool = False,
    ):
        self.dir = Path(root_dir) / split / "query_frame-00"
        self.traj_length = traj_length
        self.max_points = max_points
        self.point_index = point_index
        self.return_name = return_name
        self.segments: Optional[List[np.ndarray]] = None
        if names is None:
            excluded = set()
            if EXCLUDED_WINDOWS.exists():
                excluded = set(json.loads(EXCLUDED_WINDOWS.read_text()).get(split, []))
            names, segments = [], defaultdict(list)
            with open(Path(root_dir) / split / "manifest.jsonl") as f:
                for line in f:
                    row = json.loads(line)
                    if (
                        row["num_steps"] != traj_length
                        or row["num_valid_t0"] < min_points
                        or row["name"] in excluded
                    ):
                        continue
                    key = (row["video_id"], row["chunk_id"], row["animal"])
                    segments[key].append(len(names))
                    names.append(row["name"])
            self.segments = [np.asarray(v) for v in segments.values()]
        self.names = list(names)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        with h5py.File(self.dir / f"{name}.h5", "r") as f:
            video = f["video"][()]
            tracks = f["tracks_2d"][()]
            occluded = f["occluded"][()]
            in_mask = f["in_mask"][()]
        if self.point_index is not None:
            keep = np.asarray(self.point_index[name], dtype=np.int64)
        else:
            keep = np.flatnonzero(~occluded[:, 0] & in_mask[:, 0])
        if len(keep) > self.max_points:
            keep = np.sort(np.random.choice(keep, self.max_points, replace=False))
        n, t = len(keep), tracks.shape[1]
        tracks_2d = np.zeros((self.max_points, t, 2), dtype=np.float32)
        visible = np.zeros((self.max_points, t), dtype=bool)
        point_mask = np.zeros((self.max_points,), dtype=bool)
        tracks_2d[:n] = tracks[keep]
        visible[:n] = ~occluded[keep]
        point_mask[:n] = True
        example = {
            "video": torch.from_numpy(video),
            "tracks_2d": torch.from_numpy(tracks_2d),
            "visible": torch.from_numpy(visible),
            "point_mask": torch.from_numpy(point_mask),
        }
        if self.return_name:
            example["name"] = name
        return example


class SegmentBalancedSampler(Sampler):
    def __init__(self, segments: List[np.ndarray], num_replicas: int = 1, rank: int = 0, seed: int = 0):
        self.segments = segments
        self.sizes = np.asarray([len(s) for s in segments])
        self.flat = np.concatenate(segments)
        self.starts = np.concatenate([[0], np.cumsum(self.sizes)[:-1]])
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return len(self.segments) // self.num_replicas

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        order = rng.permutation(len(self.segments))
        picks = self.flat[self.starts + rng.integers(0, self.sizes)]
        indices = picks[order][: len(self) * self.num_replicas]
        return iter(indices[self.rank::self.num_replicas].tolist())


def displacement_condition(tracks: torch.Tensor, visible: torch.Tensor, point_mask: torch.Tensor) -> torch.Tensor:
    b, t, n, _ = tracks.shape
    vis = visible & point_mask[:, None, :]
    steps = torch.arange(t, device=tracks.device)[None, :, None]
    first = torch.where(vis, steps, t).amin(dim=1).clamp(max=t - 1)
    last = torch.where(vis, steps, -1).amax(dim=1).clamp(min=0)
    ok = vis.sum(dim=1) >= 2

    def at(index):
        return tracks.gather(1, index[:, None, :, None].expand(b, 1, n, 2))[:, 0]

    disp = (at(last) - at(first)) / IMG_SIZE * ok[..., None]
    return disp.sum(dim=1) / ok.sum(dim=1, keepdim=True).clamp(min=1)


def history_speed(tracks: torch.Tensor, visible: torch.Tensor, point_mask: torch.Tensor,
                  num_history: int = NUM_HISTORY) -> torch.Tensor:
    ok = visible[:, 1:num_history] & visible[:, :num_history - 1] & point_mask[:, None, :]
    step = (tracks[:, 1:num_history] - tracks[:, :num_history - 1]).norm(dim=-1)
    return (step * ok).sum(dim=(1, 2)) / ok.sum(dim=(1, 2))


def slow_window_weight(displacement: torch.Tensor, history: torch.Tensor, use_displacement: torch.Tensor,
                       w_max: float, traj_length: int = TRAJ_LENGTH) -> torch.Tensor:
    s_disp = displacement.norm(dim=-1) * IMG_SIZE / (traj_length - 1)
    w_disp = SLOW_REF_DISPLACEMENT / s_disp.clamp(min=1e-6)
    w_hist = torch.nan_to_num(SLOW_REF_HISTORY / history.clamp(min=1e-6), nan=1.0)
    w = torch.where(use_displacement, w_disp, w_hist).clamp(1.0 / w_max, w_max)
    return w / w.mean()


def encode_tracks(
    tracks: torch.Tensor,
    visible: torch.Tensor,
    point_mask: torch.Tensor,
    num_history: int = NUM_HISTORY,
    visibility_scale: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    mean = tracks.new_tensor(TRACK_MEAN)
    delta_mean = tracks.new_tensor(DELTA_MEAN)
    queries = normalize_points(tracks[:, 0], IMG_SIZE, IMG_SIZE)
    deltas = tracks2deltas((tracks - mean) / TRACK_STD, dim=1)
    deltas = (deltas - delta_mean) / DELTA_STD
    x = torch.cat([queries[:, None], deltas], dim=1)
    if visibility_scale > 0:
        v = (visible.to(x.dtype) * 2 - 1) * visibility_scale
        x = torch.cat([x, v[..., None]], dim=-1)
    valid = point_mask[:, None, :, None].to(x.dtype)
    x = x * valid
    denoising_mask = torch.ones_like(x)
    denoising_mask[:, :num_history] = 0.0
    return x, denoising_mask * valid


def decode_tracks(x: torch.Tensor, queries: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    mean = x.new_tensor(TRACK_MEAN)
    delta_mean = x.new_tensor(DELTA_MEAN)
    deltas = x[:, 1:, :, :2] * DELTA_STD + delta_mean
    start = ((queries - mean) / TRACK_STD)[:, None]
    tracks = deltas2tracks(deltas, start, dim=1) * TRACK_STD + mean
    visible = x[..., 2] > 0 if x.shape[-1] > 2 else None
    return tracks, visible


def static_patch_tracks(batch_size: int, traj_length: int, device: torch.device, visibility_scale: float = 0.0) -> torch.Tensor:
    centers = get_normalized_patch_centers((IMG_SIZE, IMG_SIZE), GRID_SIZE, GRID_SIZE, device)
    static = (0.0 - centers.new_tensor(DELTA_MEAN)) / DELTA_STD
    p = static.expand(traj_length, centers.shape[0], 2).clone()
    p[0] = centers
    if visibility_scale > 0:
        p = torch.cat([p, torch.full_like(p[..., :1], visibility_scale)], dim=-1)
    return p[None].expand(batch_size, -1, -1, -1)


def eval_support_mask(point_mask: torch.Tensor, stride: int = 1) -> torch.Tensor:
    index = torch.arange(point_mask.shape[1], device=point_mask.device)
    return point_mask & (index % stride == 0)[None]
