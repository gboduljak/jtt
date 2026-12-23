import torch


def quat2rot(quats):
    w, x, y, z = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    rot = torch.stack([
        1 - 2*(y**2 + z**2), 2*(x*y - w*z),       2*(x*z + w*y),
        2*(x*y + w*z),        1 - 2*(x**2 + z**2), 2*(y*z - w*x),
        2*(x*z - w*y),        2*(y*z + w*x),        1 - 2*(x**2 + y**2)
    ], dim=1).reshape(-1, 3, 3)
    return rot
