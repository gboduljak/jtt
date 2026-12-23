import torch


def normalize_points(
    points: torch.Tensor,
    max_width: float,
    max_height: float
) -> torch.Tensor:
    scale = torch.tensor([max_width, max_height], device=points.device)
    return (2 * (points / scale) - 1)


def denormalize_points(
    normalized_points: torch.Tensor,
    max_width: float,
    max_height: float
) -> torch.Tensor:
    scale = torch.tensor(
        [max_width, max_height],
        device=normalized_points.device
    )
    return (
        (normalized_points + 1) * 0.5 * scale
    )
