# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import logging
import os
from collections import OrderedDict
from copy import deepcopy
from glob import glob
from pathlib import Path
from time import time
from typing import List, Literal, NamedTuple, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchinfo import summary
from transformers import AutoImageProcessor, AutoModel

import utils.wandb as wandb_utils
from dino import DINO_PATH, encode_frames
from dino_v2 import (DINOV2_EMBED_DIM,
                     DINOV2_GIANT_REGISTERS, DINOV2_KUBRIC_TRANSFORM,
                     DINOV2_LARGE_REGISTERS,
                     DINOV2_PHYSICS101_TRANSFORM, DINOV2_SMALL,
                     DINOV2_SMALL_REGISTERS, DINOV2_WEIGHTS,
                     extract_patch_features, preprocess)
from dino_v3 import (DINOV3_EMBED_DIM, DINOV3_LARGE, DINOV3_WEIGHTS,
                     extract_patch_features_dinov3, load_dinov3)
from engine.sit.transport import create_transport
from dataset_kubric import (KUBRIC_MOVI_A_WITH_TRACKING_ROOT, KubricWithTracking,
                            training_keys)
from dataset_mammalmotion import (DISPLACEMENT_STD, MammalMotion,
                                  SegmentBalancedSampler, displacement_condition,
                                  encode_tracks, history_speed, slow_window_weight,
                                  static_patch_tracks)
from models.jtt_fourier import JtT_models as JtT_Fourier_models
from models.jtt_fourier_ddt import JtT_models as JtT_Fourier_DDT_models
import dataset_physics101 as physics101
from parametrizations import tracks2deltas, tracks2offsets
from seed import seed_everything
from spaces import SpaceBridge, dataset_key, is_space_name
from utils.normalization import denormalize_points, normalize_points
from utils.train import (TIME_SAMPLING_DEFAULT, checkpoint_time_sampling,
                         parse_transport_args, resolve_time_sampling,
                         time_sampling_tag)
import features_precomputed
import vjepa

# the first flag below was False when we tested this script but True makes A100 training a lot faster:
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


#################################################################################
#                             Training Helper Functions                         #
#################################################################################

import argparse
from typing import List, Literal


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')
    

@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())

    for name, param in model_params.items():
        # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def requires_grad(model, flag=True):
    for p in model.parameters():
        p.requires_grad = flag


def cleanup():
    dist.destroy_process_group()


def create_logger(logging_dir):
    if dist.get_rank() == 0:  # real logger
        logging.basicConfig(
            level=logging.INFO,
            format='[\033[34m%(asctime)s\033[0m] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[logging.StreamHandler(), logging.FileHandler(
                f"{logging_dir}/log.txt")]
        )
        logger = logging.getLogger(__name__)
    else:  # dummy logger (does nothing)
        logger = logging.getLogger(__name__)
        logger.addHandler(logging.NullHandler())
    return logger


class Batch(NamedTuple):
    context_frames: torch.Tensor
    context_feats: torch.Tensor
    sampling_map: Optional[torch.Tensor]
    tracks: torch.Tensor
    patch_coords: torch.Tensor
    track_idx: torch.Tensor
    denoising_mask: torch.Tensor  # 1 if should be denoised 0 otherwise
    support_mask: Optional[torch.Tensor] = None


def get_support_mask(num_points, device, min_ratio=0.1, max_ratio=1.0):
    # 1. Sample a random ratio between the min and max
    ratio = min_ratio + torch.rand(1).item() * (max_ratio - min_ratio)
    # 2. Calculate k (ensure at least 1 point is selected to avoid crashing)
    k = max(1, int(num_points * ratio))
    # 3. Generate random indices
    indices = torch.randperm(num_points, device=device)[:k]
    # 4. Create boolean mask
    mask = torch.zeros(num_points, dtype=torch.bool, device=device)
    mask[indices] = True
    return mask


def get_padded_support_mask(point_mask, min_ratio=0.1, max_ratio=1.0):
    # 1. Sample a random ratio between the min and max
    ratio = min_ratio + torch.rand(1).item() * (max_ratio - min_ratio)
    num_points = point_mask.sum(dim=1)
    k = (num_points * ratio).long().clamp(min=1)
    scores = torch.rand(point_mask.shape, device=point_mask.device)
    scores = scores.masked_fill(~point_mask, 2.0)
    ranks = scores.argsort(dim=1).argsort(dim=1)
    return (ranks < k[:, None]) & point_mask


class ForecastBatch(NamedTuple):
    tracks: torch.Tensor
    denoising_mask: torch.Tensor  # 1 if should be denoised 0 otherwise
    context_feats: torch.Tensor
    patch_coords: torch.Tensor
    sampling_map: Optional[torch.Tensor]
    displacement: torch.Tensor
    point_mask: torch.Tensor
    support_mask: Optional[torch.Tensor] = None
    history_speed: Optional[torch.Tensor] = None


def patchify(
  model: nn.Module,
  rgb: torch.Tensor,
  feature_extractor: Literal["dinov2"] = "dinov2",
  feature_layers: List[int] = [1],
  norm: bool = True,
  transform = DINOV2_KUBRIC_TRANSFORM
):
    # rgb: [b, t, h, w, c], 0-255, byte()
    # out: [b, t, h, w, d]
    assert feature_extractor == "dinov2"
    b, t, *_ = rgb.shape
    x = rgb
    x = rearrange(
        x,
        "b t h w c -> (b t) h w c"
    )
    x = preprocess(
      x,
      transform=transform
    )
    f = extract_patch_features(model, x, feature_layers, norm)
    f = rearrange(f, "(b t) h w c -> b t h w c", b=b, t=t)
    return f

def shuffle_segm_labels(masks):
    B, H, W, C = masks.shape
    device = masks.device
    # 1. Determine the range of labels
    max_label = int(masks.max())
    if max_label == 0:
        return masks
    # 2. Generate batch-wise random permutations for labels [1, max_label]
    # torch.rand(B, max_label).argsort(dim=1) creates B independent permutations
    # of the sequence [0, 1, ..., max_label-1].
    # We add 1 to ensure we only map to non-zero labels.
    perms = torch.rand(B, max_label, device=device).argsort(dim=1) + 1
    # 3. Create the 2D Lookup Table (B, max_label + 1)
    # Column 0 is the background (0), which remains 0.
    zeros = torch.zeros((B, 1), device=device, dtype=perms.dtype)
    lut = torch.cat([zeros, perms], dim=1)
    # 4. Apply the LUT using gather
    # We flatten the spatial dimensions to (B, H*W*C) to use gather efficiently
    flat_masks = masks.view(B, -1).long()
    randomized_flat = torch.gather(lut, 1, flat_masks)
    return randomized_flat.view(B, H, W, C)

def prepare_2d(
    batch,
    dataset_root: str,
    min_num_tracks: int,
    max_num_tracks: int,
    processor: AutoImageProcessor,
    model: AutoModel,
    device: torch.device,
    sampling_map: Literal["rgb", "feats", "inv_depth", "instance_segm", "fg_bg_segm", "none"],
    parametrization: Literal["absolute", "offsets", "deltas"],
    feature_extractor: Literal["dinov2_hf", "dinov2"] = "dinov2_hf",
    feature_layers: List[int] = [11],
    feature_norm: bool = True,
    support: bool = False,
    bridge: Optional[SpaceBridge] = None,
) -> Batch:
    dinov2_transform = DINOV2_KUBRIC_TRANSFORM
    if "physics101" in dataset_root:
      dinov2_transform = DINOV2_PHYSICS101_TRANSFORM
      TRACK_MEAN = torch.tensor(physics101.TRACK_MEAN, device=device)
      TRACK_STD = torch.tensor([physics101.TRACK_STD], device=device)
      OFFSET_MEAN = torch.tensor(physics101.OFFSET_MEAN, device=device)
      OFFSET_STD = torch.tensor([physics101.OFFSET_STD], device=device)
      DELTA_MEAN = torch.tensor(physics101.DELTA_MEAN, device=device)
      DELTA_STD = torch.tensor([physics101.DELTA_STD], device=device)
    elif "movi_d" in dataset_root:
      TRACK_MEAN = torch.tensor(
          [126.07829, 128.92595],
          device=device
      )
      TRACK_STD = torch.tensor(
          [74.16799],
          device=device
      )
      OFFSET_MEAN = torch.tensor(
          [-0.00568807, 0.03271103],
          device=device
      )
      OFFSET_STD = torch.tensor(
          [0.2976439],
          device=device
      )
      DELTA_MEAN = torch.tensor(
          [-0.00049705, 0.00202395],
          device=device
      )
      DELTA_STD = torch.tensor(
          [0.02740116],
          device=device
      )
    else:
      TRACK_MEAN = torch.tensor(
          [126.476, 131.08899],
          device=device
      )
      TRACK_STD = torch.tensor(
          [73.03724],
          device=device
      )
      OFFSET_MEAN = torch.tensor(
          [-0.0003294, 0.0628317],
          device=device
      )
      OFFSET_STD = torch.tensor(
          [0.28791937],
          device=device
      )
      DELTA_MEAN = torch.tensor(
          [-0.00011139,  0.00379214],
          device=device
      )
      DELTA_STD = torch.tensor(
          [0.02542253],
          device=device
      )
    frames = batch["video"]
    tracks = rearrange(batch["tracks_2d"], "b n t d -> b t n d")
    patch_coords = batch["patch_2d_centers"]
    b, t, h, w, c = frames.shape
    b, t, n, d = tracks.shape
    assert d == 2
    assert c == 3
    frames = frames.to(device)
    tracks = tracks.to(device)
    patch_coords = patch_coords.to(device)
    # sample tracks
    num_tracks = torch.randint(
        max(min_num_tracks, 1),
        min(max_num_tracks, h*w) + 1,
        (1,),
        device=device
    )
    track_idx = torch.randperm(n, device=device)[:num_tracks]
    tracks = tracks[:, :, track_idx, :]
    support_mask = None
    if support:
        kubric_a = not any(
            name in dataset_root
            for name in ("physics101", "movi_d")
        )
        support_mask = get_support_mask(
            num_tracks if kubric_a else tracks.shape[2],
            device
        )
    # context
    context_frames = frames[:, [0], ...]
    context_rgb = rearrange(
        (context_frames / 255.0)[:, 0, ...],
        "b h w c -> b c h w"
    )
    # mask
    denoising_mask = torch.ones_like(tracks)  # all points should be denoised
    denoising_mask[:, 0, ...] = 0.0  # initial positions should not be denoised
    # normalize tracks
    queries = tracks[:, 0, :, :]
    # queries and patch coords are in [-1, 1]
    queries = normalize_points(queries, w, h)
    # build patch coordinate static tracks
    patch_tracks = denormalize_points(patch_coords, w, h)
    patch_tracks = repeat(patch_tracks, "b n d -> b t n d", t=t)
    # center and scale tracks isotropically
    tracks = (tracks - TRACK_MEAN) / TRACK_STD
    patch_tracks = (patch_tracks - TRACK_MEAN) / TRACK_STD
    if bridge is not None:
      track_offsets = tracks2offsets(tracks, dim=1)
      tracks[:, 1:, :, :] = bridge.data_to_noise_space(track_offsets[:, 1:, :, :])
      if not bridge.io_is_absolute:
        patch_tracks[:, 1:, :, :] = bridge.static_io(patch_tracks)[None, :, None, :]
      parametrization = None
    match parametrization:
      case "absolute":
        tracks[:, 1:, :, :] = tracks[:, 1:, :, :]
        patch_tracks[:, 1:, :, :] = patch_tracks[:, 1:, :, :]
      case "deltas":
        # compute deltas
        track_deltas = tracks2deltas(tracks, dim=1)
        patch_deltas = tracks2deltas(patch_tracks, dim=1)
        # center and scale offsets isotropically
        track_deltas = (track_deltas - DELTA_MEAN) / DELTA_STD
        patch_deltas = (patch_deltas - DELTA_MEAN) / DELTA_STD
        tracks[:, 1:, :, :] = track_deltas
        patch_tracks[:, 1:, :, :] = patch_deltas
      case "offsets":
        # compute offsets
        track_offsets = tracks2offsets(tracks, dim=1)
        patch_offsets = tracks2offsets(patch_tracks, dim=1)
        # center and scale offsets isotropically
        track_offsets = (track_offsets - OFFSET_MEAN) / OFFSET_STD
        patch_offsets = (patch_offsets - OFFSET_MEAN) / OFFSET_STD
        tracks[:, 1:, :, :] = track_offsets[:, 1:, :, :]
        patch_tracks[:, 1:, :, :] = patch_offsets[:, 1:, :, :]
    # query points are absolute
    tracks[:, 0, :, :] = queries
    patch_tracks[:, 0, :, :] = patch_coords
    # encode frames
    if feature_extractor == "dinov2_hf":
      context_feats = encode_frames(
          context_frames,
          processor,
          model,
          device
      )
    elif feature_extractor in features_precomputed.EXTRACTORS:
      context_feats = features_precomputed.context_feats(batch, feature_extractor, feature_layers, device)
    elif feature_extractor == "vjepa2_1":
      context_feats = vjepa.patchify_vjepa2_1(model, context_frames)
    else:
      context_feats = patchify(
        model,
        context_frames,
        feature_extractor,
        feature_layers,
        feature_norm,
        dinov2_transform
      )
    match sampling_map:
      case "rgb":
        sample_map = context_rgb # [b, c, h, w]
      case "feats":
        sample_map = rearrange(
          context_feats[:, 0, :, :, :],
          "b h w c -> b c h w"
        )
      case "fg_bg_segm":
        NUM_CLASSES = 2
        segm = batch["segmentation"].to(device)
        segm = segm[:, 0, :, :]
        segm = shuffle_segm_labels(segm)
        segm = segm[..., 0]
        segm = segm > 0
        segm = F.one_hot(segm.long(), NUM_CLASSES)
        segm = segm.float()
        sample_map = rearrange(
            segm,
            "b h w c -> b c h w"
        )
      case "instance_segm":
        NUM_CLASSES = 11
        segm = batch["segmentation"].to(device)
        segm = segm[:, 0, :, :]
        segm = shuffle_segm_labels(segm)
        segm = segm[..., 0]
        segm = F.one_hot(segm.long(), NUM_CLASSES)
        segm = segm.float()
        sample_map = rearrange(
            segm,
            "b h w c -> b c h w"
        )
      case "inv_depth":
        inv_depth = batch['inv_depth'].to(device)
        inv_depth = inv_depth[:, 0, :, :]
        sample_map = rearrange(
            inv_depth,
            "b h w -> b 1 h w"
        )
      case "none":
        sample_map = None

    return Batch(
        context_rgb,
        context_feats,
        sample_map,
        tracks,
        patch_tracks,
        track_idx,
        denoising_mask,
        support_mask
    )

def prepare_mammalmotion(
    batch,
    model: nn.Module,
    device: torch.device,
    sampling_map: Literal["rgb", "none"],
    num_history: int,
    visibility_scale: float,
    feature_extractor_version: str = DINOV3_LARGE,
    feature_layers: List[int] = [5, 11, 17, 23],
    feature_norm: bool = True,
    support: bool = False,
) -> ForecastBatch:
    frames = batch["video"].to(device)
    tracks = rearrange(batch["tracks_2d"].to(device), "b n t d -> b t n d")
    visible = rearrange(batch["visible"].to(device), "b n t -> b t n")
    point_mask = batch["point_mask"].to(device)
    n = int(point_mask.sum(dim=1).max())
    tracks = tracks[:, :, :n]
    visible = visible[:, :, :n]
    point_mask = point_mask[:, :n]
    b, t, *_ = tracks.shape
    x, denoising_mask = encode_tracks(
        tracks,
        visible,
        point_mask,
        num_history=num_history,
        visibility_scale=visibility_scale
    )
    displacement = (
        displacement_condition(tracks, visible, point_mask) /
        DISPLACEMENT_STD
    )
    # encode frames
    context_feats = extract_patch_features_dinov3(
        model,
        frames[:, 0],
        feature_extractor_version,
        feature_layers,
        feature_norm
    )
    context_feats = rearrange(context_feats, "b h w c -> b () h w c")
    match sampling_map:
      case "rgb":
        sample_map = rearrange(
            frames[:, 0] / 255.0,
            "b h w c -> b c h w"
        )
      case "none":
        sample_map = None
      case _:
        raise NotImplementedError()
    return ForecastBatch(
        x,
        denoising_mask,
        context_feats,
        static_patch_tracks(b, t, device, visibility_scale),
        sample_map,
        displacement,
        point_mask,
        get_padded_support_mask(point_mask) if support else None,
        history_speed=history_speed(tracks, visible, point_mask, num_history)
    )


def space_bridge(args) -> Optional[SpaceBridge]:
    noise = args.noise_space or args.parametrization
    loss = args.loss_space or args.parametrization
    if (noise == loss == args.parametrization and args.parametrization in ("absolute", "deltas", "offsets")
            and not args.force_bridge):
        return None
    assert args.dataset == "kubric" and args.in_channels == 2, "trajectory spaces: --dataset kubric, 2D"
    assert "absolute" not in (noise, loss), "absolute coordinates are an I/O space only (--parametrization)"
    assert args.prediction in ("velocity", "data", "noise"), args.prediction
    assert args.prediction != "data" or args.loss_weight == "velocity", "--prediction data: --loss-weight velocity"
    assert args.prediction != "noise" or args.loss_weight in (None, "velocity"), args.loss_weight
    return SpaceBridge(noise=noise, loss=loss, io=args.parametrization, dataset=dataset_key(args.dataset_root))


def feature_width(feature_extractor_version: str) -> int:
    return {**DINOV2_EMBED_DIM, **DINOV3_EMBED_DIM, **features_precomputed.EMBED_DIM,
            **vjepa.EMBED_DIM}.get(feature_extractor_version, 384)


def create_model(args) -> nn.Module:
    match args.model_name:
        case "JtT_Fourier":
            feature_dim = feature_width(args.feature_extractor_version)
            return JtT_Fourier_models[args.model_size](
                traj_length=args.traj_length,
                in_channels=args.in_channels,
                frame_feature_size=len(args.feature_layers) * feature_dim,
                sample_channels=args.sample_channels,
                sample_patch_size=args.sample_patch_size,
                sample_method=args.sample_method,
                cond_channels=2 if args.cond_displacement else 0
            )
        case "JtT_Fourier_DDT":
            feature_dim = feature_width(args.feature_extractor_version)
            return JtT_Fourier_DDT_models[args.model_size](
                traj_length=args.traj_length,
                in_channels=args.in_channels,
                decoder_depth=args.decoder_depth,
                frame_feature_size=len(args.feature_layers) * feature_dim,
                sample_channels=args.sample_channels,
                sample_patch_size=args.sample_patch_size,
                sample_method=args.sample_method,
                cond_channels=(
                    2 if getattr(args, "cond_displacement", False)
                    else 0
                )
            )
        case _:
            raise NotImplementedError()


#################################################################################
#                                  Training Loop                                #
#################################################################################


def main(args):
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."

    # Setup DDP:
    dist.init_process_group("nccl")
    assert args.global_batch_size % dist.get_world_size(
    ) == 0, f"Batch size must be divisible by world size."
    rank = dist.get_rank()
    device = torch.device(f"cuda:{rank % torch.cuda.device_count()}")
    seed = args.global_seed * dist.get_world_size() + rank
    worker_init_fn = seed_everything(seed)
    torch.manual_seed(seed)
    torch.cuda.set_device(device)
    print(
        f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}.")
    local_batch_size = int(
        args.global_batch_size //
        (args.gradient_accumulation_steps * dist.get_world_size())
    )
    ckpt_args = None
    if args.ckpt is not None:
        ckpt_args = torch.load(
            args.ckpt, map_location="cpu", mmap=True, weights_only=False
        )["args"]
    resolve_time_sampling(args, ckpt_args)
    if args.dataset == "mammalmotion":
        assert args.parametrization == "deltas"
        assert args.feature_extractor == "dinov3"
        assert args.sample_map in ("rgb", "none")
        args.in_channels = 3 if args.visibility_scale > 0 else 2
    if args.dataset == "physics101":
        assert "physics101" in args.dataset_root and args.feature_extractor == "dinov2"
        assert args.in_channels == 2 and args.traj_length == physics101.TRAJ_LENGTH
    if args.model_name == "JtT_Fourier_DDT":
        assert args.dataset == "mammalmotion" or args.in_channels == 2
    if args.sample_map == "none":
        args.sample_channels = 0
    # Setup an experiment folder:
    if rank == 0:
        # Make results folder (holds all experiment subfolders)
        os.makedirs(args.results_dir, exist_ok=True)
        experiment_index = len(glob(f"{args.results_dir}/*"))
        if args.run_index is not None:
            experiment_index = args.run_index
            assert not glob(f"{args.results_dir}/{experiment_index:03d}-*"), \
                f"run {experiment_index:03d} exists in {args.results_dir}"
        model_string_name = args.model_name.replace("/", "-")
        dataset_string_name = Path(args.dataset_root).stem
        experiment_name = (
            f"{experiment_index:03d}-{model_string_name}-{args.model_size}-{dataset_string_name}-sparse-{args.in_channels}d-absolute-queries-{args.sample_map}-{args.sample_patch_size}"
            f"param-{args.parametrization}-"
            f"feats-{args.feature_extractor}-{args.feature_extractor_version}-{args.feature_layers}-norm-{args.feature_norm}-"
            f"tracks-{args.min_num_tracks}-{args.max_num_tracks}-"
            f"frames-{args.min_num_frames}-{args.max_num_frames}-"
            f"{args.path_type}-{args.prediction}-{args.loss_weight}-"
            f"whn-shift-"
            f"lr-{args.lr}"
        )
        if args.dataset == "mammalmotion":
            feature_layers = "_".join(str(l) for l in args.feature_layers)
            experiment_name = (
                f"{experiment_index:03d}-{model_string_name}-{args.model_size}-mammalmotion-"
                f"T{args.traj_length}-hist{args.num_history}-vis{args.visibility_scale}-"
                f"disp{int(args.cond_displacement)}-{args.sample_map}-{args.sample_patch_size}-"
                f"param-{args.parametrization}-"
                f"feats-{args.feature_extractor_version}-{feature_layers}-norm-{args.feature_norm}-"
                f"pts-{args.max_points}-"
                f"{args.path_type}-{args.prediction}-{args.loss_weight}-"
                f"clip-{args.clip_grad}-"
                f"lr-{args.lr}"
            )
        if args.dataset in ("physics101",):
            feature_layers = "_".join(str(l) for l in args.feature_layers)
            experiment_name = (
                f"{experiment_index:03d}-{model_string_name}-{args.model_size}-{args.dataset}-"
                f"T{args.traj_length}-{args.sample_map}-{args.sample_patch_size}-"
                f"param-{args.parametrization}-"
                f"feats-{args.feature_extractor_version}-{feature_layers}-norm-{args.feature_norm}-"
                f"tracks-{args.min_num_tracks}-{args.max_num_tracks}-"
                f"{args.path_type}-{args.prediction}-{args.loss_weight}-"
                f"clip-{args.clip_grad}-"
                f"lr-{args.lr}"
            )
        if args.model_name == "JtT_Fourier_DDT":
            experiment_name += f"-ddepth-{args.decoder_depth}"
        if time_sampling_tag(args) != time_sampling_tag(argparse.Namespace(**TIME_SAMPLING_DEFAULT)):
            experiment_name += f"-t-{time_sampling_tag(args)}"
        if args.loss_norm != "l2":
            experiment_name += f"-{args.loss_norm}"
        if not (args.noise_space or args.parametrization) == (args.loss_space or args.parametrization) == args.parametrization:
            experiment_name += f"-n{args.noise_space or args.parametrization}-l{args.loss_space or args.parametrization}"
        if args.force_bridge:
            experiment_name += "-bridge"
        if args.loss_scale != 1:
            experiment_name += f"-x{args.loss_scale:g}"
        if getattr(args, "slow_weight_max", 0) > 0:
            experiment_name += f"-sw{args.slow_weight_max:g}"
        if args.ckpt is not None and args.resume_suffix:
            parent = Path(args.ckpt).resolve().parent.parent.name
            suffix = f"-{args.resume_suffix}"
            experiment_name = parent if parent.endswith(suffix) else parent + suffix
        # Create an experiment folder
        experiment_dir = f"{args.results_dir}/{experiment_name}"
        # Stores saved model checkpoints
        checkpoint_dir = f"{experiment_dir}/checkpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")
        if args.wandb:
            wandb_utils.initialize(
                args,
                experiment_name,
                "jtt"
            )
    else:
        logger = create_logger(None)

    # Create model:
    processor = None
    match args.feature_extractor:
      case "dinov2_hf":
        processor = AutoImageProcessor.from_pretrained(DINO_PATH, backend="pil")
        feature_extractor = AutoModel.from_pretrained(DINO_PATH)
        feature_extractor = feature_extractor.to(device)
        feature_extractor = feature_extractor.eval()
      case "dinov2":
        if rank == 0:
            print(f"loading {args.feature_extractor_version} @ {DINOV2_WEIGHTS[args.feature_extractor_version]}...")
        feature_extractor = torch.hub.load(
          'facebookresearch/dinov2',
          args.feature_extractor_version,
          weights=DINOV2_WEIGHTS[args.feature_extractor_version],
        )
        feature_extractor = feature_extractor.to(device)
        feature_extractor = feature_extractor.eval()
      case "dinov3":
        if rank == 0:
            print(f"loading {args.feature_extractor_version} @ {DINOV3_WEIGHTS[args.feature_extractor_version]}...")
        feature_extractor = load_dinov3(
          args.feature_extractor_version,
          device
        )
      case "4rc" | "vggt_omega":
        feature_extractor = None
      case "vjepa2_1":
        feature_extractor = vjepa.load(args.feature_extractor_version, device)
      case _: 
        raise NotImplementedError()
    if rank == 0:
        print("-" * 30)
        print(f"Sample map:         {args.sample_map}")
        print(f"Sample method:      {args.sample_method}")
        print(f"Sample patch size:  {args.sample_patch_size}")
        print(f"Parametrization:    {args.parametrization}")
        print(f"Extractor:          {args.feature_extractor}")
        print(f"Version:            {args.feature_extractor_version}")
        print(f"Weights:            {({**DINOV2_WEIGHTS, **DINOV3_WEIGHTS}).get(args.feature_extractor_version, args.feature_extractor)}")
        print(f"Layers:             {args.feature_layers}")
        print(f"Norm:               {args.feature_norm}")
        print("-" * 30)
    model = create_model(args)

    if rank == 0:
        summary(model)
    # Note that parameter initialization is done within the SiT constructor
    # Create an EMA of the model for use after training
    ema = deepcopy(model).to(device)

    train_steps = 0

    restore_state_dicts = None
    target_steps = args.steps

    if args.ckpt is not None:
        ckpt_path = args.ckpt
        assert os.path.isfile(ckpt_path)
        restore_state_dicts = torch.load(
            ckpt_path,
            map_location=lambda storage, loc: storage,
            weights_only=False
        )
        model.load_state_dict(restore_state_dicts["model"])
        ema.load_state_dict(restore_state_dicts["ema"])
        cli_args = args
        args = restore_state_dicts["args"]
        for key, value in vars(cli_args).items():
            if not hasattr(args, key):
                setattr(args, key, value)
        for key in TIME_SAMPLING_DEFAULT:
            before = checkpoint_time_sampling(ckpt_args)[key]
            if getattr(cli_args, key) != before:
                logger.info(f"{key}: {before} in the checkpoint -> {getattr(cli_args, key)}")
            setattr(args, key, getattr(cli_args, key))
        train_steps = restore_state_dicts["step"]
        args.steps = target_steps
        for key in ("noise_space", "loss_space"):
            given = getattr(cli_args, key)
            assert given is None or given == (getattr(args, key) or args.parametrization), \
                f"--{key} {given}: the checkpoint was trained with {getattr(args, key) or args.parametrization}"
        for key in ("loss_scale", "force_bridge"):
            assert getattr(cli_args, key) in (getattr(args, key), {"loss_scale": 1.0, "force_bridge": False}[key]), \
                f"--{key} {getattr(cli_args, key)}: the checkpoint was trained with {getattr(args, key)}"
        args.wandb = cli_args.wandb
        args.resumed_from = f"{ckpt_path} (step {train_steps})"
        logger.info(f"Resumed from {args.resumed_from}")

    requires_grad(ema, False)

    model = DDP(model.to(device), device_ids=[device])
    transport = create_transport(
        args.path_type,
        args.prediction,
        args.loss_weight,
        args.train_eps,
        args.sample_eps,
        **{key: getattr(args, key) for key in TIME_SAMPLING_DEFAULT},
        loss_norm=args.loss_norm,
        t_eps=args.t_eps
    )  # default: velocity;
    bridge = space_bridge(args)
    net = model if bridge is None else bridge.wrap(model, output=args.prediction)
    loss_transform = (
        None if bridge is None or bridge.noise == bridge.loss else bridge.loss_transform
    )
    diagnostics = None
    noise_space = args.noise_space or args.parametrization
    if (bridge is not None or args.noise_space is not None or args.loss_space is not None) \
            and noise_space != "absolute":
        assert args.dataset == "kubric" and args.in_channels == 2, "trajectory spaces: --dataset kubric, 2D"
        diagnostics = {
            name: SpaceBridge(noise=noise_space, loss=name, io=noise_space,
                              dataset=dataset_key(args.dataset_root))
            for name in ("deltas", "offsets")
        }
    if bridge is not None or diagnostics is not None:
        logger.info(
            f"Spaces: I/O {args.parametrization}, noise {noise_space}, loss "
            f"{args.loss_space or args.parametrization} "
            f"({'original code path' if bridge is None else 'SpaceBridge'}), loss scale {args.loss_scale:g}"
        )
    logger.info(f"Training time distribution: {time_sampling_tag(args)}")
    logger.info(
        f"Prediction: {args.prediction}, loss: {args.loss_norm}, "
        f"weight: {args.loss_weight}, t_eps: {args.t_eps}"
    )
    slow_weight_max = getattr(args, "slow_weight_max", 0.0)
    if slow_weight_max > 0:
        assert args.dataset == "mammalmotion", "--slow_weight_max needs MammalMotion's speed proxies"
        logger.info(f"Slow windows up-weighted: clip(s_ref / s, 1/{slow_weight_max:g}, {slow_weight_max:g}), "
                    f"mean 1 per batch (dataset_mammalmotion.slow_window_weight)")

    logger.info(
        f"{args.model_name} parameters: {sum(p.numel() for p in model.parameters()):,}"
    )

    # Setup optimizer (we used default Adam betas=(0.9, 0.999) and a constant learning rate of 6e-5):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0)

    # Setup data:
    logger.info(f"Setting up dataset: {args.dataset_root} ...")
    if args.dataset == "mammalmotion":
        dataset = MammalMotion(
            args.dataset_root,
            split="train",
            traj_length=args.traj_length,
            max_points=args.max_points
        )
        sampler = SegmentBalancedSampler(
            dataset.segments,
            num_replicas=dist.get_world_size(),
            rank=rank,
            seed=args.global_seed
        )
        logger.info(
            f"{len(dataset):,} windows in {len(dataset.segments):,} segments"
        )
    elif args.feature_extractor in features_precomputed.EXTRACTORS:
        dataset = features_precomputed.KubricWithTrackingAndFeats(
            args.dataset_root,
            args.features_root,
            split="train",
            feature_extractor=args.feature_extractor,
            feature_resolution=args.feature_resolution,
            keys=training_keys(args.in_channels, args.sample_map)
        )
        sampler = DistributedSampler(
            dataset,
            num_replicas=dist.get_world_size(),
            rank=rank,
            shuffle=True,
            seed=args.global_seed
        )
    else:
        dataset = KubricWithTracking(
            args.dataset_root,
            split="train",
            keys=training_keys(args.in_channels, args.sample_map)
        )
        sampler = DistributedSampler(
            dataset,
            num_replicas=dist.get_world_size(),
            rank=rank,
            shuffle=True,
            seed=args.global_seed
        )
    train_loader = DataLoader(
        dataset,
        batch_size=local_batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
        worker_init_fn=worker_init_fn
    )
    # Prepare models for training:
    # Ensure EMA is initialized with synced weights
    if restore_state_dicts is None:
        # There is nothing to restore, initialize ema
        update_ema(ema, model.module, decay=0)
        logger.info("Initializing EMA...")
    else:
        # EMA is initialized when ckpt was loaded, load optimizer
        opt.load_state_dict(restore_state_dicts["opt"])
        logger.info("Loading EMA from checkpoint...")

    model.train()  # important! This enables embedding dropout for classifier-free guidance
    ema.eval()  # EMA model should always be in eval mode

    # Variables for monitoring/logging purposes:
    log_steps = 0
    log_time = time()
    skipped_steps = 0
    running_loss = torch.zeros((), device=device)
    running_grad_norm = torch.zeros((), device=device)
    max_grad_norm = torch.zeros((), device=device)

    logger.info(f"Training for {args.steps} steps...")
    while train_steps < args.steps:
        sampler.set_epoch(train_steps // len(train_loader))
        for batch in train_loader:
            if train_steps == args.steps:
                break
            assert args.max_num_frames == 1
            window_weight = None
            if args.dataset == "mammalmotion":
                sample = prepare_mammalmotion(
                    batch,
                    model=feature_extractor,
                    device=device,
                    sampling_map=args.sample_map,
                    num_history=args.num_history,
                    visibility_scale=args.visibility_scale,
                    feature_extractor_version=args.feature_extractor_version,
                    feature_layers=args.feature_layers,
                    feature_norm=args.feature_norm,
                    support=args.model_name == "JtT_Fourier_DDT"
                )
                (x, mask) = (sample.tracks, sample.denoising_mask)
                model_kwargs = dict(
                    f=sample.context_feats,
                    p=sample.patch_coords,
                    s=sample.sampling_map,
                    point_mask=sample.point_mask
                )
                if args.model_name == "JtT_Fourier_DDT":
                    model_kwargs["m"] = sample.support_mask
                if args.cond_displacement:
                    d_keep = (
                        torch.rand(x.shape[0], device=device) >=
                        args.cond_dropout
                    )
                    model_kwargs.update(
                        d=sample.displacement,
                        d_keep=d_keep.to(x.dtype)
                    )
                if slow_weight_max > 0:
                    window_weight = slow_window_weight(
                        sample.displacement * DISPLACEMENT_STD,
                        sample.history_speed,
                        d_keep if args.cond_displacement else torch.zeros_like(sample.history_speed, dtype=torch.bool),
                        slow_weight_max,
                        args.traj_length
                    )
            elif args.in_channels == 2:
                sample = prepare_2d(
                    batch,
                    dataset_root=args.dataset_root,
                    min_num_tracks=args.min_num_tracks,
                    max_num_tracks=args.max_num_tracks,
                    processor=processor,
                    model=feature_extractor,
                    sampling_map=args.sample_map,
                    parametrization=args.parametrization,
                    feature_extractor=args.feature_extractor,
                    feature_layers=args.feature_layers,
                    feature_norm=args.feature_norm,
                    support=args.model_name == "JtT_Fourier_DDT",
                    device=device,
                    bridge=bridge
                )
                (x, p, f, s, mask) = (
                    sample.tracks,
                    sample.patch_coords,
                    sample.context_feats,
                    sample.sampling_map,
                    sample.denoising_mask
                )
                model_kwargs = dict(f=f, p=p, s=s)
                if args.model_name == "JtT_Fourier_DDT":
                    model_kwargs["m"] = sample.support_mask
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss_dict = transport.training_losses(
                    net,
                    x,
                    model_kwargs,
                    mask=mask,
                    loss_transform=loss_transform
                )
                per_window = loss_dict["loss"]
                if window_weight is not None:
                    per_window = per_window * window_weight
                loss = (
                    per_window.mean() /
                    args.gradient_accumulation_steps
                )

            (loss if args.loss_scale == 1 else loss * args.loss_scale).backward()
            if (
                (train_steps + 1) % args.gradient_accumulation_steps == 0
            ):
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    args.clip_grad if args.clip_grad > 0 else float("inf")
                )
                if torch.isfinite(grad_norm):
                    opt.step()
                    update_ema(ema, model.module)
                else:
                    skipped_steps += 1
                    logger.info(
                        f"(step={train_steps:07d}) non-finite gradient, step skipped")
                opt.zero_grad()
                running_grad_norm += torch.nan_to_num(
                    grad_norm.detach(), nan=0.0, posinf=0.0)
                max_grad_norm = torch.maximum(
                    max_grad_norm, torch.nan_to_num(
                        grad_norm.detach(), nan=0.0, posinf=0.0))

            # Log loss values:
            running_loss += loss.detach() * args.gradient_accumulation_steps
            log_steps += 1
            train_steps += 1

            if train_steps % args.log_every == 0:
                step_loss = (
                    loss * args.gradient_accumulation_steps
                )
                steps_per_sec = log_steps / (time() - log_time)
                logger.info(
                    f"(step={train_steps:07d}) loss: {step_loss:.4f} "
                    f"mean loss: {(running_loss / log_steps).item():.4f} "
                    f"grad norm: {(running_grad_norm / log_steps).item():.3f} "
                    f"(max {max_grad_norm.item():.3f}) "
                    f"steps/sec: {steps_per_sec:.2f}")
                space_losses = {}
                if diagnostics is not None and rank == 0:
                    with torch.no_grad():
                        err = (loss_dict["pred"] - loss_dict["target"]).float()
                        for name, diag in diagnostics.items():
                            sq = diag.loss_transform(err) ** 2
                            space_losses[f"train_loss_in_{name}"] = ((sq * mask).sum() / mask.sum()).item()
                if args.wandb:
                    wandb_utils.log(
                        {
                            "train_loss": step_loss,
                            "train_loss_mean": running_loss / log_steps,
                            "grad_norm_mean": running_grad_norm / log_steps,
                            "grad_norm_max": max_grad_norm,
                            "steps_per_sec": steps_per_sec,
                            "skipped_steps": skipped_steps,
                            **space_losses
                        },
                        step=train_steps
                    )
                log_steps = 0
                log_time = time()
                running_loss.zero_()
                running_grad_norm.zero_()
                max_grad_norm.zero_()

            # Save SiT checkpoint:
            if train_steps % args.ckpt_every == 0 and train_steps > 0:
                if rank == 0:
                    checkpoint = {
                        "model": model.module.state_dict(),
                        "ema": ema.state_dict(),
                        "opt": opt.state_dict(),
                        "args": args,
                        "step": train_steps
                    }
                    checkpoint_path = f"{checkpoint_dir}/{train_steps:07d}.pt"
                    torch.save(checkpoint, checkpoint_path)
                    logger.info(f"Saved checkpoint to {checkpoint_path}")
                dist.barrier()

    model.eval()  # important! This disables randomized embedding dropout
    # do any sampling/FID calculation/etc. with ema (or model) in eval mode ...
    logger.info("Done!")
    cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument(
        "--model_name",
        type=str,
        choices=["JtT_Fourier", "JtT_Fourier_DDT"],
        default="JtT_Fourier"
    )
    parser.add_argument(
        "--model_size",
        type=str,
        choices=["XS", "S", "B", "L"],
        default="B"
    )
    parser.add_argument(
        "--min_num_tracks",
        type=int,
        default=1
    )
    parser.add_argument(
        "--max_num_tracks",
        type=int,
        default=512
    )
    parser.add_argument(
        "--min_num_frames",
        type=int,
        default=1
    )
    parser.add_argument(
        "--max_num_frames",
        type=int,
        default=1
    )
    parser.add_argument(
        "--in_channels",
        type=int,
        default=2
    )
    parser.add_argument("--steps", type=int, default=400000)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--global-batch-size", type=int, default=256)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--decoder_depth", type=int, default=2)
    # --- Token Sampling ---
    parser.add_argument(
      "--sample_channels",
      type=int,
      default=3
    )
    parser.add_argument(
      "--sample_patch_size",
      type=int,
      default=1
    )
    parser.add_argument(
        "--sample_map", 
        type=str, 
        choices=["rgb", "feats", "inv_depth", "instance_segm", "fg_bg_segm", "none"], 
        default="rgb"
    )
    parser.add_argument(
        "--sample_method", 
        type=str, 
        choices=["bilinear", "nearest"], 
        default="bilinear"
    )
    # --- Parametrization ---
    parser.add_argument(
        "--parametrization", 
        type=str, 
        choices=["absolute", "offsets", "deltas", "offsets_pf", "offsets_abs"], 
        default="offsets",
        help="I/O space of the network"
    )
    parser.add_argument(
        "--noise_space",
        type=is_space_name,
        default=None,
        help="Space of the diffusion noise; default: --parametrization"
    )
    parser.add_argument(
        "--loss_space",
        type=is_space_name,
        default=None,
        help="Space of the velocity loss; default: --parametrization"
    )
    parser.add_argument(
        "--loss_scale",
        type=float,
        default=1.0,
        help="Loss multiplier before the backward pass"
    )
    parser.add_argument(
        "--force_bridge",
        action="store_true",
        help="Always take the SpaceBridge code path"
    )
    # --- Feature extractor ---
    parser.add_argument(
        "--feature_extractor", 
        type=str, 
        choices=["dinov2_hf", "dinov2", "dinov3", "4rc", "vggt_omega", "vjepa2_1"], 
        default="dinov2_hf"
    )
    parser.add_argument(
        "--feature_extractor_version", 
        type=str, 
        choices=[
            DINOV2_SMALL,
            DINOV2_SMALL_REGISTERS,
            DINOV2_LARGE_REGISTERS,
            DINOV2_GIANT_REGISTERS,
            DINOV3_LARGE,
            "4rc",
            "vggt_omega",
            vjepa.VJEPA_2_1_BASE
        ],
        default=DINOV2_SMALL
    )
    parser.add_argument(
        "--feature_layers", 
        type=int, 
        nargs='+', 
        default=[11],
        help="List of feature layers. Pass multiple values separated by spaces."
    )
    parser.add_argument(
        "--feature_norm", 
        type=str2bool, 
        default=True,
        help="Enable feature norm (True or False). Default is True."
    )
    parser.add_argument(
        "--features_root",
        type=str,
        default=None,
        help="4rc / vggt_omega: folder with <split>/context_length=1/<video>.npy"
    )
    parser.add_argument(
        "--feature_resolution",
        type=int,
        nargs=2,
        default=None,
        help="4rc / vggt_omega: (H, W) the features were computed at; default 336 336 (4rc), 512 512 (vggt_omega)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["kubric", "mammalmotion", "physics101"],
        default="kubric"
    )
    parser.add_argument(
        "--traj_length",
        type=int,
        default=24
    )
    parser.add_argument(
        "--max_points",
        type=int,
        default=500,
        help="Tracks per example; all valid tracks are used, padded to this."
    )
    parser.add_argument(
        "--num_history",
        type=int,
        default=4,
        help="Observed steps (the query and num_history - 1 deltas) kept clean."
    )
    parser.add_argument(
        "--visibility_scale",
        type=float,
        default=0.0,
        help="If > 0, visibility is generated as a third channel of +-scale."
    )
    parser.add_argument(
        "--cond_displacement",
        type=str2bool,
        default=False,
        help="Condition on the mean displacement of the window (adaLN)."
    )
    parser.add_argument(
        "--cond_dropout",
        type=float,
        default=0.3,
        help="Probability of dropping the displacement (classifier-free guidance)."
    )
    parser.add_argument(
        "--clip-grad",
        type=float,
        default=0.0,
        help="Max global gradient norm; 0 disables clipping."
    )
    # ----------------------
    # Choice doesn't affect training
    parser.add_argument(
        "--dataset_root",
        type=str,
        default=KUBRIC_MOVI_A_WITH_TRACKING_ROOT
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--ckpt-every", type=int, default=50_000)
    parser.add_argument("--sample-every", type=int, default=10_000)
    parser.add_argument("--cfg-scale", type=float, default=4.0)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--disable_rgb", action="store_true")
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="Optional path to a custom SiT checkpoint"
    )
    parser.add_argument(
        "--resume-suffix",
        type=str,
        default=None,
        help="with --ckpt: suffix of the run name"
    )
    parser.add_argument(
        "--slow_weight_max",
        type=float,
        default=0.0,
        help="MammalMotion: max weight of slow windows; 0 = off"
    )
    parser.add_argument(
        "--run-index",
        type=int,
        default=None,
        help="number of the run in its name; default: the number of entries of --results-dir"
    )
    parse_transport_args(parser)
    args = parser.parse_args()
    main(args)
