from pathlib import Path
from typing import List, Optional, Tuple

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
from torch.utils.data import Dataset

from dataset_kubric import get_normalized_patch_centers, load_recursive_hdf5, to_torch, unflatten_dict

EXTRACTORS = {
    "4rc": dict(layers=[19, 27, 33, 39], width=1536, resolution=(336, 336), patch_size=14),
    "vggt_omega": dict(layers=[4, 11, 17, 23], width=1024, resolution=(512, 512), patch_size=16),
}
EMBED_DIM = {name: e["width"] for name, e in EXTRACTORS.items()}


def patch_grid(feature_extractor: str, feature_resolution: Optional[Tuple[int, int]] = None):
    e = EXTRACTORS[feature_extractor]
    H, W = tuple(feature_resolution or e["resolution"])
    return H // e["patch_size"], W // e["patch_size"], (H, W)


def patch_centers(feature_extractor: str, feature_resolution=None, device=torch.device("cpu")) -> torch.Tensor:
    rows, cols, resolution = patch_grid(feature_extractor, feature_resolution)
    return get_normalized_patch_centers(resolution, cols, rows, device)


def select_layers(f: torch.Tensor, feature_extractor: str, feature_layers: List[int]) -> torch.Tensor:
    if feature_extractor != "vggt_omega":
        return f
    stored = EXTRACTORS["vggt_omega"]["layers"]
    fs = f.chunk(len(stored), dim=-1)
    return torch.cat([fs[stored.index(layer)] for layer in feature_layers], dim=-1)


def context_feats(batch, feature_extractor: str, feature_layers: List[int], device) -> torch.Tensor:
    return select_layers(batch["context_feats"].to(device), feature_extractor, feature_layers)


def load_scene_feats(features_dir: str, benchmark: str, scene: int, feature_extractor: str,
                     feature_layers: List[int]) -> torch.Tensor:
    path = Path(features_dir) / f"movi_a_{benchmark}_movi_a_{benchmark}_{scene:06d}.npy"
    f = torch.from_numpy(np.load(path))[None]
    rows, cols, _ = patch_grid(feature_extractor)
    assert f.shape[:4] == (1, 1, rows, cols), (path, f.shape)
    return select_layers(f, feature_extractor, feature_layers)


class KubricWithTrackingAndFeats(Dataset):
    def __init__(
        self,
        root_dir: str,
        features_root: str,
        split: str,
        feature_extractor: str,
        feature_resolution: Optional[Tuple[int, int]] = None,
        keys: Optional[List[str]] = None,
        context_length: int = 1,
    ):
        self.paths = sorted((Path(root_dir) / split / "query_frame-00").iterdir())
        self.features_dir = Path(features_root) / split / f"context_length={context_length}"
        missing = [p.stem for p in self.paths if not (self.features_dir / f"{p.stem}.npy").exists()]
        assert not missing, f"{len(missing)} videos have no features in {self.features_dir}, e.g. {missing[:3]}"
        self.keys = None if keys is None else sorted(set(keys) | {"video_name"})
        self.centers = patch_centers(feature_extractor, feature_resolution)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        with h5py.File(path, "r") as f:
            example = load_recursive_hdf5(f, self.keys)
        name = example.pop("video_name")
        name = name.decode("utf-8") if isinstance(name, bytes) else str(name)
        assert name == path.stem, (name, path)
        example = to_torch(unflatten_dict(example))
        example["patch_2d_centers"] = self.centers.clone()
        example["context_feats"] = torch.from_numpy(np.load(self.features_dir / f"{path.stem}.npy"))
        return example
