import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from PIL import Image

from seed import seed_everything

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def get_inverse_depth(depth: torch.Tensor) -> torch.Tensor:
    # 1. Safety clamp: Prevents division by zero (0.1mm)
    depth_clamped = torch.clamp(depth, min=1e-4)
    # 2. Invert the metric depth
    inv_z = 1.0 / depth_clamped
    # 3. Compute scaling boundaries from the actual data
    inv_z_min = inv_z.min()
    inv_z_max = inv_z.max()
    # 4. Handle uniform depth maps (where min == max)
    diff = inv_z_max - inv_z_min
    if diff < 1e-7:
        # If the scene is a flat plane, return a map of zeros
        return torch.zeros_like(inv_z)
    # 5. Scale to [0, 1] range
    inv_depth_scaled = (inv_z - inv_z_min) / diff
    # 6. Explicitly clip the output to [0, 1]
    # This protects against infinitesimal precision errors (e.g., 1.0000001)
    return torch.clamp(inv_depth_scaled, 0.0, 1.0)


def get_sampling_seed(rollout_index: int) -> int:
    np.random.seed(42)
    seeds = np.random.randint(0, 2**32, size=64 + 1, dtype=np.uint32)
    return seeds[rollout_index].item()


CHECKPOINT_DEFAULTS = dict(
    sample_map="rgb", sample_channels=3, sample_patch_size=1, sample_method="bilinear", traj_length=24,
    decoder_depth=2, cond_displacement=False, dataset="kubric", feature_resolution=None,
)


def model_args(ckpt_args: argparse.Namespace) -> argparse.Namespace:
    a = argparse.Namespace(**{**CHECKPOINT_DEFAULTS, **vars(ckpt_args)})
    if a.sample_map == "none":
        a.sample_channels = 0
    return a


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--input_dir_base", required=True,
                   help="folder with movi_a_<benchmark>/<seq>/<seq name>_00.png (and _00_mask.png)")
    p.add_argument("--depth_dir", default=None,
                   help="inv_depth models: folder with movi_a_<benchmark>/<seq>/<seq name>_00_depth.npy; "
                        "default: --input_dir_base")
    p.add_argument("--features_dir", default=None,
                   help="4rc / vggt_omega models: folder with movi_a_<benchmark>_movi_a_<benchmark>_<scene>.npy")
    p.add_argument("--benchmark", default="rval", choices=["rval"])
    p.add_argument("--scene_index", type=int, required=True, help="42..57")
    p.add_argument("--rollout_index", type=int, default=None, help="one rollout, 1..64")
    p.add_argument("--rollouts", type=int, nargs="+", default=None, help="several rollouts, one after the other")
    p.add_argument("--weights", choices=["model", "ema"], default="ema")
    p.add_argument("--path_type", default="Linear")
    p.add_argument("--prediction_type", default="velocity")
    p.add_argument("--sampler_type", choices=["ODE", "SDE"], default="SDE")
    p.add_argument("--sampler_method", default="Euler",
                   help="SDE: Euler (Euler-Maruyama) or Heun; ODE: euler, heun2, dopri5, ...")
    p.add_argument("--sampler_steps", type=int, default=1000,
                   help="time grid size")
    p.add_argument("--seed_at_sampling", action="store_true",
                   help="build the extractor and model once, seed right before sampling")
    p.add_argument("--no_eval_cache", action="store_true",
                   help="SDE: evaluate the model twice per step")
    p.add_argument("--overwrite", action="store_true", help="resample rollouts whose output exists")
    p.add_argument("--save_vis", action="store_true", help="also write gridtracks32x32.png (tracks on frame 0)")
    args = p.parse_args()
    assert (args.rollout_index is None) != (args.rollouts is None), "give --rollout_index or --rollouts"
    if args.rollouts is None:
        args.rollouts = [args.rollout_index]
    return args


def main():
    args = get_args()
    from dino import DINO_PATH, encode_frames
    from dino_v2 import DINOV2_KUBRIC_TRANSFORM, DINOV2_REPO, DINOV2_WEIGHTS
    from engine.sit.transport import create_transport
    from engine.sit.transport.transport import Sampler
    from dataset_kubric import get_normalized_patch_centers
    from models.shared.grid_sampler import pixel_center_grid
    from parametrizations import (deltas2tracks, offsets2tracks, tracks2deltas,
                                  tracks2offsets)
    from train import create_model, patchify
    from utils.checkpoint import load_checkpoint
    from utils.normalization import denormalize_points, normalize_points
    import features_precomputed
    import vjepa

    device = torch.device("cuda:0")
    ckpt = load_checkpoint(args.ckpt_path)
    a = model_args(ckpt["args"])
    state = ckpt[args.weights]
    step = ckpt.get("step")
    del ckpt
    assert a.in_channels == 2, "2D models only"
    assert "movi_d" not in a.dataset_root, "the WHN benchmark is MOVi-A; this model was trained on MOVi-D"
    precomputed = a.feature_extractor in features_precomputed.EXTRACTORS
    if precomputed:
        assert args.features_dir, f"{a.feature_extractor}: give --features_dir"
    dense = a.model_name == "JtT_Fourier_DDT"
    print(f"{a.model_name}-{a.model_size} step {step}, {args.weights} weights; sample map {a.sample_map} "
          f"({a.sample_channels} channels, {a.sample_method}); {a.parametrization}; {a.feature_extractor} "
          f"{a.feature_extractor_version} layers {a.feature_layers}; "
          f"{args.sampler_type} {args.sampler_method} NFE={args.sampler_steps}", flush=True)

    TRACK_MEAN = torch.tensor([126.476, 131.08899], device=device)
    TRACK_STD = torch.tensor([73.03724], device=device)
    OFFSET_MEAN = torch.tensor([-0.0003294, 0.0628317], device=device)
    OFFSET_STD = torch.tensor([0.28791937], device=device)
    DELTA_MEAN = torch.tensor([-0.00011139, 0.00379214], device=device)
    DELTA_STD = torch.tensor([0.02542253], device=device)

    def load_extractor():
        match a.feature_extractor:
            case "dinov2_hf":
                from transformers import AutoImageProcessor, AutoModel
                processor = AutoImageProcessor.from_pretrained(DINO_PATH, backend="pil")
                return AutoModel.from_pretrained(DINO_PATH).to(device).eval(), processor
            case "dinov2":
                return torch.hub.load(
                    DINOV2_REPO,
                    a.feature_extractor_version,
                    weights=DINOV2_WEIGHTS[a.feature_extractor_version],
                    source="local",
                ).to(device).eval(), None
            case "vjepa2_1":
                return vjepa.load(a.feature_extractor_version, device), None
            case _:
                assert precomputed, a.feature_extractor
                return None, None

    def build_model():
        model = create_model(a)
        model.load_state_dict(state)
        return model.to(device).eval()

    def features(extractor, frame):
        encoder, processor = extractor
        centers = get_normalized_patch_centers((224, 224), 16, 16, device)
        if a.feature_extractor == "dinov2_hf":
            f = encode_frames(frame, processor, encoder, device)
        elif a.feature_extractor == "dinov2":
            f = patchify(encoder, frame.to(device), a.feature_extractor, a.feature_layers, a.feature_norm,
                         DINOV2_KUBRIC_TRANSFORM)
        elif a.feature_extractor == "vjepa2_1":
            f = vjepa.patchify_vjepa2_1(encoder, frame.to(device))
        else:
            f = features_precomputed.load_scene_feats(
                args.features_dir, args.benchmark, args.scene_index, a.feature_extractor,
                a.feature_layers).to(device)
            centers = features_precomputed.patch_centers(a.feature_extractor, a.feature_resolution, device)
        return f, rearrange(centers, "n d -> () n d")

    match args.sampler_type:
        case "ODE":
            transport = create_transport(args.path_type, args.prediction_type)
            sample_fn = Sampler(transport).sample_ode(
                sampling_method=args.sampler_method,
                num_steps=args.sampler_steps,
                atol=1e-6,
                rtol=1e-3
            )
        case "SDE":
            transport = create_transport(
                args.path_type,
                args.prediction_type,
                train_eps=1e-3,
                sample_eps=1e-3
            )
            sample_fn = Sampler(transport).sample_sde(
                sampling_method=args.sampler_method,
                diffusion_form="SBDM",
                diffusion_norm=1,
                num_steps=args.sampler_steps,
                last_step_size=1 / args.sampler_steps,
                last_step="Mean"
            )

    bench = args.benchmark
    out_root = Path(args.output_dir) / args.sampler_type / args.sampler_method / f"NFE={args.sampler_steps}"
    built = None
    for rollout in args.rollouts:
        seq = f"movi_a_{bench}_{args.scene_index:06d}-{rollout:06d}"
        scene_str = f"movi_a_{bench}_{seq}"
        out_folder = out_root / scene_str
        if (out_folder / "gridtracks32x32.pt").exists() and not args.overwrite:
            print(f"{scene_str}: exists, skipped")
            continue
        t0 = time.time()
        sampling_seed = get_sampling_seed(rollout)
        if args.seed_at_sampling:
            if built is None:
                built = (load_extractor(), build_model())
            extractor, model = built
        else:
            seed_everything(sampling_seed)
            extractor = load_extractor()
        rollout_folder = Path(args.input_dir_base) / f"movi_a_{bench}" / scene_str
        reference_frame = torch.from_numpy(np.array(Image.open(rollout_folder / f"{seq}_00.png")))
        H, W, C = reference_frame.shape
        reference_frame = rearrange(reference_frame, "h w c -> () () h w c")
        f, patch_centers = features(extractor, reference_frame)
        if not args.seed_at_sampling:
            model = build_model()
        patch_tracks = denormalize_points(patch_centers, W, H)
        patch_tracks = repeat(patch_tracks, "b n d -> b t n d", t=24)
        patch_tracks = (patch_tracks - TRACK_MEAN) / TRACK_STD
        match a.parametrization:
            case "absolute":
                patch_tracks[:, 0, :, :] = patch_centers
            case "deltas":
                patch_deltas = tracks2deltas(patch_tracks, dim=1)
                patch_deltas = (patch_deltas - DELTA_MEAN) / DELTA_STD
                patch_tracks[:, 0, :, :] = patch_centers
                patch_tracks[:, 1:, :, :] = patch_deltas
            case "offsets":
                patch_offsets = tracks2offsets(patch_tracks, dim=1)
                patch_offsets = (patch_offsets - OFFSET_MEAN) / OFFSET_STD
                patch_tracks[:, 0, :, :] = patch_centers
                patch_tracks[:, 1:, :, :] = patch_offsets[:, 1:, :, :]
        query_pts = pixel_center_grid(H, W, device)[::8, ::8, :]
        query_pts = rearrange(query_pts, "h w d -> () () (h w) d")
        query_pts_dataset_normed = (query_pts - TRACK_MEAN) / TRACK_STD
        query_pts = normalize_points(query_pts, W, H)
        b, _, n, d = query_pts.shape
        noise = torch.randn(
            (b, 23, n, 2),
            device=device,
            generator=torch.Generator(device).manual_seed(sampling_seed)
        )
        x0 = torch.cat([query_pts, noise], dim=1)
        denoising_mask = torch.ones_like(x0)  # all points should be denoised
        denoising_mask[:, 0, ...] = 0.0  # initial positions should not be denoised
        match a.sample_map:
            case "rgb":
                sample_map = rearrange((reference_frame[0] / 255.0), "b h w c -> b c h w").to(device)
            case "feats":
                sample_map = rearrange(f[:, 0, :, :, :], "b h w c -> b c h w")
            case "fg_bg_segm" | "instance_segm":
                segm = torch.from_numpy(np.array(Image.open(rollout_folder / f"{seq}_00_mask.png")))[None]
                segm = segm.to(device)
                if a.sample_map == "fg_bg_segm":
                    segm = F.one_hot((segm > 0).long(), 2)
                else:
                    segm = F.one_hot(segm.long(), 11)
                sample_map = rearrange(segm.float(), "b h w c -> b c h w")
            case "inv_depth":
                depth_folder = Path(args.depth_dir or args.input_dir_base) / f"movi_a_{bench}" / scene_str
                depth = np.load(depth_folder / f"{seq}_00_depth.npy")
                inv_depth = get_inverse_depth(torch.from_numpy(depth).to(device))[None]
                inv_depth = inv_depth.clip(0, 1)
                inv_depth = inv_depth[..., 0]
                sample_map = rearrange(inv_depth, "b h w -> b 1 h w")
            case "none":
                sample_map = None
        model_kwargs = dict(f=f.to(device), p=patch_tracks.to(device), s=sample_map)
        if dense:
            model_kwargs["m"] = torch.ones(n, dtype=torch.bool, device=device)
        last = dict(x=None, t=None, y=None)

        def forward(x, t, **kw):
            if not args.no_eval_cache and last["x"] is x and last["t"] is t:
                return last["y"]
            y = model.forward(x, t, **kw)
            last.update(x=x, t=t, y=y)
            return y

        if args.seed_at_sampling:
            seed_everything(sampling_seed)
        with torch.inference_mode():
            samples = sample_fn(x0, forward, denoising_mask, **model_kwargs)[-1]
        x = samples.clone()
        match a.parametrization:
            case "deltas":
                x[:, 1:, :, :] = x[:, 1:, :, :] * DELTA_STD + DELTA_MEAN
                x = deltas2tracks(deltas=x[:, 1:, :, :], queries=query_pts_dataset_normed[:, [0], :, :], dim=1)
            case "offsets":
                x[:, 1:, :, :] = x[:, 1:, :, :] * OFFSET_STD + OFFSET_MEAN
                x = offsets2tracks(offsets=x[:, 1:, :, :], queries=query_pts_dataset_normed[:, [0], :, :])
            case "absolute":
                pass
        x[:, 0, :, :] = denormalize_points(query_pts[:, 0, :, :], W, H)
        x[:, 1:, :, :] = x[:, 1:, :, :] * TRACK_STD + TRACK_MEAN
        x = x.float().cpu()
        assert x.shape == (1, 24, 1024, 2) and torch.isfinite(x).all(), x.shape
        out_folder.mkdir(parents=True, exist_ok=True)
        if args.save_vis:
            from vis.two import plot_tracks_on_reference_frame
            plot_img = plot_tracks_on_reference_frame(
                tracks=rearrange(x[0], "t n d -> () n t d").numpy(),
                reference_frames=reference_frame[0].numpy()
            )[0, ...]
            Image.fromarray(plot_img).save(out_folder / "gridtracks32x32.png")
        tmp = out_folder / "gridtracks32x32.pt.tmp"
        torch.save(x, tmp)
        os.replace(tmp, out_folder / "gridtracks32x32.pt")
        print(f"{scene_str}: {time.time() - t0:.0f} s -> {out_folder}", flush=True)


if __name__ == "__main__":
    main()
