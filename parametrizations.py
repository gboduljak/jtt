import torch


def tracks2deltas(tracks: torch.Tensor, dim: int = 1) -> torch.Tensor:
    return tracks.diff(dim=dim)

def deltas2tracks(deltas: torch.Tensor, queries: torch.Tensor, dim: int = 1) -> torch.Tensor:
    return torch.cat([queries, queries + deltas.cumsum(dim=dim)], dim=dim)

def tracks2offsets(tracks: torch.Tensor, dim: int = 1) -> torch.Tensor:
    return tracks - tracks.narrow(dim=dim, start=0, length=1)

def offsets2tracks(offsets: torch.Tensor, queries: torch.Tensor, dim: int = 1) -> torch.Tensor:
    return torch.cat([queries, queries + offsets], dim=dim)
