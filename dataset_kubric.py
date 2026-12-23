from pathlib import Path
from typing import List, Optional, Tuple

import h5py
import hdf5plugin
import numpy as np
import torch
from torch.utils.data import Dataset


KUBRIC_MOVI_A_WITH_TRACKING_ROOT = "data/kubric_movi_a_dense_2d_3d_preprocessed"


class KubricWithTracking(Dataset):
    def __init__(
        self,
        root_dir: str,
        split: str,
        query_frames: List[int] = [0],
        transform=None,
        return_filename=False,
        keys: Optional[List[str]] = None
    ):
        self.keys = keys
        self.paths = []
        for qf in query_frames:
            self.paths.extend(
                list(
                    sorted(
                        (
                            Path(root_dir) /
                            split /
                            f"query_frame-{qf:02d}"
                        ).iterdir()
                    )
                )
            )
        self.transform = transform
        self.return_filename = return_filename

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with h5py.File(self.paths[idx], "r") as f:
            example = load_recursive_hdf5(f, self.keys)

        example = to_torch(unflatten_dict(example))

        if self.transform is not None:
            proc_example = self.transform(example)
        else:
            proc_example = example

        if self.return_filename:
            return proc_example, self.paths[idx].stem
        else:
            return proc_example


def training_keys(in_channels: int, sample_map: str) -> Optional[List[str]]:
    if in_channels != 2:
        return None
    keys = ["video", "tracks_2d", "patch_2d_centers"]
    if sample_map in ("fg_bg_segm", "instance_segm"):
        keys.append("segmentation")
    if sample_map == "inv_depth":
        keys.append("inv_depth")
    return keys


def unflatten_dict(d, sep='__'):
    result = {}

    for k, v in d.items():
        parts = k.split(sep)
        current = result

        # Traverse and build the nested dictionaries for all but the last key part
        for part in parts[:-1]:
            if part not in current:
                current[part] = {}
            current = current[part]

        # Assign the actual value to the final key part
        current[parts[-1]] = v

    return result


def load_recursive_hdf5(group, keys=None):
    result = {}

    # 1. Load Attributes (Metadata)
    for key, value in group.attrs.items():
        # Handle bytes-to-string conversion for attributes
        if isinstance(value, bytes):
            result[key] = value.decode('utf-8')
        else:
            result[key] = value

    # 2. Load Groups and Datasets
    for key, item in group.items():
        if keys is not None and key not in keys:
            continue
        if isinstance(item, h5py.Group):
            result[key] = load_recursive_hdf5(item)

        elif isinstance(item, h5py.Dataset):
            data = item[()]

            # Handle String Datasets (often returned as bytes or object arrays)
            if data.dtype.kind in ['S', 'O', 'U']:  # Byte, Object, or Unicode
                if isinstance(data, np.ndarray):
                    # Convert array of bytes to array of strings
                    if data.dtype.kind == 'S':
                        data = data.astype(str)
                    if data.ndim == 1 and data.size == 1:
                        data = data[0]
                elif isinstance(data, bytes):
                    data = data.decode('utf-8')

            result[key] = data

    return result


def to_torch(data, device="cpu"):
    if isinstance(data, dict):
        return {k: to_torch(v, device) for k, v in data.items()}

    elif isinstance(data, (list, tuple)):
        # If it's a list of numbers, it's often more efficient to convert the whole
        # list at once, but for nested structures, we recurse.
        try:
            # Attempt to convert directly if it's a simple list of numbers
            return torch.as_tensor(data).to(device)
        except (TypeError, ValueError):
            # Fallback for nested lists/tuples
            converted = [to_torch(i, device) for i in data]
            return tuple(converted) if isinstance(data, tuple) else converted

    elif isinstance(data, np.ndarray):
        # Convert numpy array to torch tensor
        return torch.from_numpy(data).to(device)

    elif isinstance(data, (int, float, np.generic)):
        # Convert naked scalars and numpy scalars to tensors
        return torch.tensor(data, device=device)

    elif isinstance(data, torch.Tensor):
        # Already a tensor? Just ensure it's on the right device
        return data.to(device)

    else:
        # Return as-is (strings, booleans, or None)
        return data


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
