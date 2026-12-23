import argparse
import pickle

import torch


def load_checkpoint(path, map_location="cpu"):
    try:
        with torch.serialization.safe_globals([argparse.Namespace]):
            ckpt = torch.load(path, map_location=map_location, weights_only=True)
    except pickle.UnpicklingError:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
    return as_namespace(ckpt)


def as_namespace(ckpt):
    if isinstance(ckpt.get("args"), dict):
        ckpt["args"] = argparse.Namespace(**ckpt["args"])
    return ckpt
