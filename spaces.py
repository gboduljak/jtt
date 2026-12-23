import os
import re
from functools import lru_cache

import numpy as np
import torch

T_STEPS = 23

_CONSTANTS = {
    "movi_a": dict(
        track_mean=(126.476, 131.08899), track_std=73.03724,
        offset_mean=(-0.0003294, 0.0628317), offset_std=0.28791937,
        delta_mean=(-0.00011139, 0.00379214), delta_std=0.02542253,
    ),
    "movi_d": dict(
        track_mean=(126.07829, 128.92595), track_std=74.16799,
        offset_mean=(-0.00568807, 0.03271103), offset_std=0.2976439,
        delta_mean=(-0.00049705, 0.00202395), delta_std=0.02740116,
    ),
}
_STATS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stats")


def dataset_key(dataset_root: str) -> str:
    return "movi_d" if "movi_d" in dataset_root else "movi_a"


def cumsum_matrix(t: int = T_STEPS) -> np.ndarray:
    return np.tril(np.ones((t, t)))


def difference_matrix(t: int = T_STEPS) -> np.ndarray:
    return np.eye(t) - np.eye(t, k=-1)


def tilt_matrix(alpha: float, t: int = T_STEPS) -> np.ndarray:
    lam, u = np.linalg.eigh(cumsum_matrix(t) @ cumsum_matrix(t).T)
    return (u * lam ** (-alpha / 2.0)) @ u.T


KERNEL_JITTER = 1e-4
_KERNEL_NAME = r"(ou|gp)(\d+(?:\.\d+)?)(std)?|wiener(std)?"


def kernel_matrix(kind: str, param: float = 0.0, t: int = T_STEPS) -> np.ndarray:
    times = np.arange(1, t + 1) / t
    dist = np.abs(np.subtract.outer(times, times))
    if kind == "ou":
        return np.exp(-param * dist) + KERNEL_JITTER * np.eye(t)
    if kind == "gp":
        return np.exp(-np.square(dist / param)) + KERNEL_JITTER * np.eye(t)
    if kind == "wiener":
        return np.minimum.outer(times, times)
    raise ValueError(kind)


@lru_cache(maxsize=None)
def offset_moments(dataset: str):
    path = os.path.join(_STATS_DIR, f"{dataset}_train_offset_moments.npz")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found")
    s = np.load(path)
    std = _CONSTANTS[dataset]["track_std"]
    mean = s["all_mean"].T / std
    cov = s["all_cov"] / std ** 2
    return mean, cov


class Space:
    def __init__(self, name: str, A: np.ndarray, m: np.ndarray):
        assert A.shape == (T_STEPS, T_STEPS) and m.shape == (T_STEPS, 2)
        self.name = name
        self.A = np.asarray(A, dtype=np.float64)
        self.m = np.asarray(m, dtype=np.float64)
        self.A_inv = np.linalg.inv(self.A)


@lru_cache(maxsize=None)
def get_space(name: str, dataset: str = "movi_a") -> Space:
    c = _CONSTANTS[dataset]
    t = T_STEPS
    ones = np.ones((t, 1))
    if name == "deltas":
        return Space(name, difference_matrix(t) / c["delta_std"],
                     -ones * np.array(c["delta_mean"]) / c["delta_std"])
    if name == "offsets":
        return Space(name, np.eye(t) / c["offset_std"],
                     -ones * np.array(c["offset_mean"]) / c["offset_std"])
    if name == "offsets_abs":
        return Space(name, np.eye(t), -ones * np.array(c["offset_mean"]))
    if name == "offsets_raw":
        return Space(name, np.eye(t), np.zeros((t, 2)))
    mean, cov = offset_moments(dataset)
    if name == "offsets_pf":
        std_t = np.sqrt(np.stack([np.diag(cov[0]), np.diag(cov[1])]).mean(0))
        A = np.diag(1.0 / std_t)
        return Space(name, A, -A @ mean)
    match = re.fullmatch(r"tilt(\d+(?:\.\d+)?)", name)
    if match:
        B = tilt_matrix(float(match.group(1)), t)
        var_t = np.stack([np.diag(B @ cov[0] @ B.T), np.diag(B @ cov[1] @ B.T)])
        A = B / np.sqrt(var_t.mean())
        return Space(name, A, -A @ mean)
    match = re.fullmatch(_KERNEL_NAME, name)
    if match:
        kind = match.group(1) or "wiener"
        K = kernel_matrix(kind, float(match.group(2) or 0.0), t)
        B = np.linalg.inv(np.linalg.cholesky(K))
        if name.endswith("std"):
            var_t = np.stack([np.diag(B @ cov[0] @ B.T), np.diag(B @ cov[1] @ B.T)])
            A = B / np.sqrt(var_t.mean())
            return Space(name, A, -A @ mean)
        return Space(name, B / c["offset_std"],
                     B @ (-ones * np.array(c["offset_mean"]) / c["offset_std"]))
    raise ValueError(f"unknown space {name}")


def is_space_name(name: str) -> str:
    if (name in ("absolute", "deltas", "offsets", "offsets_pf", "offsets_abs")
            or re.fullmatch(r"tilt(\d+(?:\.\d+)?)", name) or re.fullmatch(_KERNEL_NAME, name)):
        return name
    raise ValueError(name)


class Converter:
    def __init__(self, src: Space, dst: Space):
        self.src, self.dst = src.name, dst.name
        W = dst.A @ src.A_inv
        self.identity = src.name == dst.name
        self._W = torch.tensor(W, dtype=torch.float32)
        self._c = torch.tensor(dst.m - W @ src.m, dtype=torch.float32)

    def _on(self, x):
        if self._W.device != x.device:
            self._W, self._c = self._W.to(x.device), self._c.to(x.device)
        return self._W, self._c

    def state(self, z: torch.Tensor) -> torch.Tensor:
        if self.identity:
            return z
        W, c = self._on(z)
        with torch.autocast(device_type=z.device.type, enabled=False):
            return torch.einsum("st,btnd->bsnd", W, z.float()) + c[None, :, None, :]

    def velocity(self, v: torch.Tensor) -> torch.Tensor:
        if self.identity:
            return v
        W, _ = self._on(v)
        with torch.autocast(device_type=v.device.type, enabled=False):
            return torch.einsum("st,btnd->bsnd", W, v.float())


def offsets_to_space(offsets: torch.Tensor, space: Space) -> torch.Tensor:
    A = torch.tensor(space.A, dtype=torch.float32, device=offsets.device)
    m = torch.tensor(space.m, dtype=torch.float32, device=offsets.device)
    return torch.einsum("st,btnd->bsnd", A, offsets.float()) + m[None, :, None, :]


def space_to_offsets(z: torch.Tensor, space: Space) -> torch.Tensor:
    A_inv = torch.tensor(space.A_inv, dtype=torch.float32, device=z.device)
    m = torch.tensor(space.m, dtype=torch.float32, device=z.device)
    return torch.einsum("st,btnd->bsnd", A_inv, z.float() - m[None, :, None, :])


class SpaceBridge:
    def __init__(self, noise: str, loss: str, io: str, dataset: str = "movi_a", image_size=(256, 256)):
        self.noise, self.loss, self.io, self.dataset = noise, loss, io, dataset
        self.io_is_absolute = io == "absolute"
        assert "absolute" not in (noise, loss), "absolute coordinates are an I/O space only"
        self.noise_space = get_space(noise, dataset)
        self.loss_space = get_space(loss, dataset)
        self.io_space = get_space("offsets_raw" if self.io_is_absolute else io, dataset)
        self.noise_to_io = Converter(self.noise_space, self.io_space)
        self.io_to_noise = Converter(self.io_space, self.noise_space)
        self.noise_to_loss = Converter(self.noise_space, self.loss_space)
        c = _CONSTANTS[dataset]
        self._wh = torch.tensor(image_size, dtype=torch.float32)
        self._track_mean = torch.tensor(c["track_mean"], dtype=torch.float32)
        self._track_std = float(c["track_std"])

    @property
    def trivial(self) -> bool:
        return self.noise == self.io == self.loss

    def query_track_units(self, q: torch.Tensor) -> torch.Tensor:
        wh, mean = self._wh.to(q.device), self._track_mean.to(q.device)
        with torch.autocast(device_type=q.device.type, enabled=False):
            return ((q.float() + 1) * 0.5 * wh - mean) / self._track_std

    def wrap(self, model, output: str = "velocity"):
        assert output in ("velocity", "data", "noise"), output
        if self.noise == self.io:
            return model
        assert output != "data" or not self.io_is_absolute, "data prediction with absolute I/O: not implemented"
        back = {"velocity": self.io_to_noise.velocity, "data": self.io_to_noise.state,
                "noise": lambda e: e.float()}[output]

        def wrapped(x, t, **kwargs):
            z = self.noise_to_io.state(x[:, 1:])
            if self.io_is_absolute:
                z = z + self.query_track_units(x[:, :1])
            v = model(torch.cat([x[:, :1], z], dim=1), t, **kwargs)
            return torch.cat([v[:, :1].float(), back(v[:, 1:])], dim=1)

        return wrapped

    def loss_transform(self, err: torch.Tensor) -> torch.Tensor:
        if self.noise == self.loss:
            return err
        return torch.cat([err[:, :1].float(), self.noise_to_loss.velocity(err[:, 1:])], dim=1)

    def data_to_noise_space(self, offsets: torch.Tensor) -> torch.Tensor:
        return offsets_to_space(offsets, self.noise_space)

    def noise_space_to_offsets(self, z: torch.Tensor) -> torch.Tensor:
        return space_to_offsets(z, self.noise_space)

    def static_io(self, like: torch.Tensor) -> torch.Tensor:
        assert not self.io_is_absolute
        return torch.tensor(self.io_space.m, dtype=torch.float32, device=like.device)
