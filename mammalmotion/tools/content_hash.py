import hashlib
import json
import os
import sys

import numpy as np


def array_sha256(arr, dtype):
    a = np.ascontiguousarray(np.asarray(arr), dtype=np.dtype(dtype))
    h = hashlib.sha256(f"{a.dtype.str}{tuple(a.shape)}".encode())
    h.update(a.tobytes(order="C"))
    return h.hexdigest()


def image_sha256(rgb):
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected uint8 (H, W, 3), got {rgb.dtype} {rgb.shape}")
    return array_sha256(rgb, "|u1")


def tracks_sha256(tracks):
    return array_sha256(tracks, "<f4")


def visibility_sha256(visibility):
    return array_sha256(visibility, "<f4")


def example_hashes(example_dir):
    from PIL import Image
    rgb = np.asarray(Image.open(os.path.join(example_dir, "image.png")).convert("RGB"))
    z = np.load(os.path.join(example_dir, "tracks.npz"))
    for key in ("tracks", "visibility"):
        if z[key].dtype != np.float32:
            raise ValueError(f"{example_dir}: {key} is {z[key].dtype}, expected float32")
    return {
        "image_sha256": image_sha256(rgb),
        "tracks_sha256": tracks_sha256(z["tracks"]),
        "visibility_sha256": visibility_sha256(z["visibility"]),
    }


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(json.dumps({"example": os.path.basename(os.path.normpath(d)), **example_hashes(d)}))
