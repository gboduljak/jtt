import argparse
import json
import os
import time
from pathlib import Path

import torch

NUM_ROLLOUTS = 64


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--assets", default=None,
                   help="dir with facebookresearch_dinov2_main/ and checkpoints/; default: $JTT_HUB_DIR")
    p.add_argument("--ckpt_path", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--input_dir_base", required=True)
    p.add_argument("--benchmark", default="rval", choices=["rval"])
    p.add_argument("--scenes", type=int, nargs="+", required=True, help="scene indices, 42..57")
    p.add_argument("--rollouts", type=int, nargs="+", default=None, help="default: 1..64")
    p.add_argument("--sampler_type", choices=["ODE", "SDE", "EULER"], default="SDE",
                   help="SDE: Euler-Maruyama; ODE: heun2; EULER: Euler ODE")
    p.add_argument("--sampling_steps", type=int, default=None, help="default: 1000 (SDE), 250 (ODE)")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--weights", choices=["ema", "model"], default="ema")
    p.add_argument("--support_grid_stride", type=int, default=8,
                   help="Dense model: support point stride in pixels (8 = every query)")
    p.add_argument("--expect", default=None, help="model_name:model_size the checkpoint must have")
    p.add_argument("--full_forward", action="store_true",
                   help="Dense model: also run the decoder blocks")
    p.add_argument("--no_eval_cache", action="store_true",
                   help="SDE: evaluate the model twice per step")
    p.add_argument("--seed_offset", type=int, default=0,
                   help="0: the seeds of sample_kubric.py; k > 0: another set of seeds")
    p.add_argument("--status_file", default=None)
    return p.parse_args()


def main():
    args = get_args()
    if args.assets is None:
        assert os.environ.get("JTT_HUB_DIR"), "give --assets or set JTT_HUB_DIR"
        args.assets = os.environ["JTT_HUB_DIR"]
    for k in ("assets", "ckpt_path", "out_dir", "input_dir_base", "status_file"):
        if getattr(args, k) is not None:
            setattr(args, k, os.path.abspath(getattr(args, k)))
    import numpy as np
    from einops import rearrange, repeat
    from PIL import Image

    import dino_v2

    assets = Path(args.assets)
    weights = {
        dino_v2.DINOV2_SMALL: str(assets / "checkpoints/dinov2_vits14_pretrain.pth"),
        dino_v2.DINOV2_SMALL_REGISTERS: str(assets / "checkpoints/dinov2_vits14_reg4_pretrain.pth"),
    }
    repo = str(assets / "facebookresearch_dinov2_main")
    torch.hub.set_dir(str(assets / "torch_hub"))
    dino_v2.DINOV2_REPO, dino_v2.DINOV2_WEIGHTS = repo, weights

    import sample_kubric  # noqa: F401
    from dino_v2 import DINOV2_KUBRIC_TRANSFORM
    from engine.sit.transport import create_transport
    from engine.sit.transport.transport import Sampler
    from dataset_kubric import get_normalized_patch_centers
    from models.jtt_fourier import JtT_models as JtT_Fourier_models
    from models.jtt_fourier_ddt import JtT_models as JtT_Fourier_DDT_models
    from models.shared.grid_sampler import pixel_center_grid
    from parametrizations import deltas2tracks, tracks2deltas
    from sample_kubric import get_sampling_seed
    from seed import seed_everything
    from train import patchify
    from utils.checkpoint import load_checkpoint
    from utils.normalization import denormalize_points, normalize_points

    assert torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
    device = torch.device("cuda:0")

    ckpt = load_checkpoint(args.ckpt_path)
    a = ckpt["args"]
    step = ckpt.get("step")
    assert a.in_channels == 2 and a.sample_patch_size == 1, (a.in_channels, a.sample_patch_size)
    assert a.feature_extractor == "dinov2" and a.parametrization == "deltas"
    assert a.path_type == "Linear" and a.prediction == "velocity"
    assert "movi_d" not in a.dataset_root
    if args.expect is not None:
        got = f"{a.model_name}:{a.model_size}"
        assert got == args.expect, f"checkpoint has {got}, expected {args.expect}"

    TRACK_MEAN = torch.tensor([126.476, 131.08899], device=device)
    TRACK_STD = torch.tensor([73.03724], device=device)
    DELTA_MEAN = torch.tensor([-0.00011139, 0.00379214], device=device)
    DELTA_STD = torch.tensor([0.02542253], device=device)

    dense = a.model_name == "JtT_Fourier_DDT"
    if dense:
        model = JtT_Fourier_DDT_models[a.model_size](
            in_channels=2, sample_patch_size=1, decoder_depth=a.decoder_depth,
            frame_feature_size=len(a.feature_layers) * 384)
    else:
        assert a.model_name == "JtT_Fourier", a.model_name
        model = JtT_Fourier_models[a.model_size](
            in_channels=2, sample_patch_size=1, frame_feature_size=len(a.feature_layers) * 384)
    model.load_state_dict(ckpt[args.weights])
    model = model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    del ckpt

    def forward_all_support(x, t, f, p, s, m):
        assert bool(m.all())
        x = model.embed_tracks(x, s)
        t = model.embed_time(t)
        f = model.embed_frames(f, p, s)
        h = x[:, m, :]
        h = model.read(h, t, x)
        for block in model.encoder_blocks:
            h = block(h, t, f)
        x = model.final_layer(h, t)
        return rearrange(x, "b n (t d) -> b t n d", d=model.in_channels)

    skip_decoder = dense and args.support_grid_stride == 8 and not args.full_forward
    forward = forward_all_support if skip_decoder else model.forward
    fname = "gridtracks32x32.pt"

    feature_extractor = torch.hub.load(
        repo, a.feature_extractor_version, weights=weights[a.feature_extractor_version], source="local",
    ).to(device).eval()

    if args.sampler_type in ("ODE", "EULER"):
        steps = args.sampling_steps or 250
        transport = create_transport(a.path_type, a.prediction)
        sample_fn = Sampler(transport).sample_ode(
            sampling_method="heun2" if args.sampler_type == "ODE" else "euler", num_steps=steps, atol=1e-6, rtol=1e-3)
    else:
        steps = args.sampling_steps or 1000
        transport = create_transport(a.path_type, a.prediction, train_eps=1e-3, sample_eps=1e-3)
        sample_fn = Sampler(transport).sample_sde(
            sampling_method="Euler", diffusion_form="SBDM", diffusion_norm=1,
            num_steps=steps, last_step_size=1 / steps, last_step="Mean")

    out_dir = Path(args.out_dir)
    (out_dir / ".done").mkdir(parents=True, exist_ok=True)
    bench = args.benchmark
    print(f"{a.model_name}-{a.model_size} step {step}, {n_params:,} parameters, {args.weights} weights, "
          f"{args.sampler_type} {steps} steps, batch {args.batch_size}, {bench} scenes {args.scenes}"
          f"{', decoder skipped (all queries are support)' if skip_decoder else ''}", flush=True)

    def status(**kw):
        if args.status_file:
            tmp = args.status_file + ".tmp"
            with open(tmp, "w") as f:
                json.dump(dict(ckpt=args.ckpt_path, out_dir=args.out_dir, step=step, benchmark=bench,
                               sampler=f"{args.sampler_type} {steps}", scenes=args.scenes, time=time.time(), **kw), f)
            os.replace(tmp, args.status_file)

    progress = dict(nfe=0, scene=None, t0=time.time(), total=1)

    last_eval = dict(x=None, t=None, y=None)

    def counted_forward(x, t, **kw):
        if not args.no_eval_cache and last_eval["x"] is x and last_eval["t"] is t:
            return last_eval["y"]
        y = forward(x, t, **kw)
        last_eval.update(x=x, t=t, y=y)
        progress["nfe"] += 1
        if progress["nfe"] % 25 == 0:
            status(scene=progress["scene"], state="sampling", nfe=progress["nfe"], nfe_total=progress["total"],
                   t0=progress["t0"])
        return y

    def seq_name(scene, rollout):
        return f"movi_a_{bench}_movi_a_{bench}_{scene:06d}-{rollout:06d}"

    def prepare(scene, rollout):
        sampling_seed = (get_sampling_seed(rollout) + args.seed_offset * 1000003) % 2**32
        rollout_folder = Path(args.input_dir_base) / f"movi_a_{bench}" / seq_name(scene, rollout)
        ref_path = rollout_folder / f"movi_a_{bench}_{scene:06d}-{rollout:06d}_00.png"
        reference_frame_torch = torch.from_numpy(np.array(Image.open(ref_path)))
        H, W, C = reference_frame_torch.shape
        assert (H, W, C) == (256, 256, 3), (H, W, C)
        reference_frame_torch = rearrange(reference_frame_torch, "h w c -> () () h w c")
        f = patchify(feature_extractor, reference_frame_torch.to(device), a.feature_extractor,
                     a.feature_layers, a.feature_norm, DINOV2_KUBRIC_TRANSFORM)
        GRID_STRIDE = 8
        SUPPORT_GRID_STRIDE = args.support_grid_stride
        assert SUPPORT_GRID_STRIDE % GRID_STRIDE == 0
        stride_ratio = SUPPORT_GRID_STRIDE // GRID_STRIDE
        query_pts_2d = pixel_center_grid(H, W, device)[::GRID_STRIDE, ::GRID_STRIDE, :]
        h_dense, w_dense, _ = query_pts_2d.shape
        query_pts = rearrange(query_pts_2d, "h w d -> () () (h w) d")
        m_2d = torch.zeros((h_dense, w_dense), dtype=torch.bool, device=device)
        m_2d[::stride_ratio, ::stride_ratio] = True
        m = rearrange(m_2d, "h w -> (h w)")
        patch_centers = get_normalized_patch_centers((224, 224), 16, 16, device)
        patch_centers = rearrange(patch_centers, "n d -> () n d")
        patch_tracks = denormalize_points(patch_centers, W, H)
        patch_tracks = repeat(patch_tracks, "b n d -> b t n d", t=24)
        patch_tracks = (patch_tracks - TRACK_MEAN) / TRACK_STD
        patch_deltas = tracks2deltas(patch_tracks, dim=1)
        patch_deltas = (patch_deltas - DELTA_MEAN) / DELTA_STD
        patch_tracks[:, 0, :, :] = patch_centers
        patch_tracks[:, 1:, :, :] = patch_deltas
        query_pts_dataset_normed = (query_pts - TRACK_MEAN) / TRACK_STD
        query_pts = normalize_points(query_pts, W, H)
        b, _, n, d = query_pts.shape
        noise = torch.randn((b, 23, n, 2), device=device,
                            generator=torch.Generator(device).manual_seed(sampling_seed))
        x0 = torch.cat([query_pts, noise], dim=1)
        denoising_mask = torch.ones_like(x0)
        denoising_mask[:, 0, ...] = 0.0
        rgb = rearrange((reference_frame_torch[0] / 255.0), "b h w c -> b c h w").to(device)
        return dict(rollout=rollout, seed=sampling_seed, W=W, H=H, x0=x0, mask=denoising_mask, f=f,
                    p=patch_tracks, r=rgb, m=m, q=query_pts, qn=query_pts_dataset_normed)

    def sample_chunk(scene, chunk):
        items = [prepare(scene, r) for r in chunk]

        def cat(ts):
            return ts[0] if len(ts) == 1 else torch.cat(ts)

        x0 = cat([it["x0"] for it in items])
        mask = cat([it["mask"] for it in items])
        kw = dict(f=cat([it["f"] for it in items]), p=cat([it["p"] for it in items]),
                  s=cat([it["r"] for it in items]))
        if dense:
            kw["m"] = items[0]["m"]
            assert all(torch.equal(it["m"], kw["m"]) for it in items)
        qn = cat([it["qn"] for it in items])
        q = cat([it["q"] for it in items])
        W, H = items[0]["W"], items[0]["H"]
        seed_everything(items[0]["seed"])
        samples = sample_fn(x0, counted_forward, mask, **kw)[-1]
        x = samples.clone()
        x[:, 1:, :, :] = x[:, 1:, :, :] * DELTA_STD + DELTA_MEAN
        x = deltas2tracks(deltas=x[:, 1:, :, :], queries=qn[:, [0], :, :], dim=1)
        x[:, 0, :, :] = denormalize_points(q[:, 0, :, :], W, H)
        x[:, 1:, :, :] = x[:, 1:, :, :] * TRACK_STD + TRACK_MEAN
        x = x.float().cpu()
        assert x.shape == (len(chunk), 24, 32 ** 2, 2) and torch.isfinite(x).all(), x.shape
        for i, it in enumerate(items):
            d = out_dir / seq_name(scene, it["rollout"])
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / (fname + ".tmp")
            torch.save(x[i:i + 1].clone(), tmp)
            os.replace(tmp, d / fname)

    all_rollouts = list(range(1, NUM_ROLLOUTS + 1))
    for scene in args.scenes:
        done_marker = out_dir / ".done" / f"scene_{scene:06d}"
        rollouts = all_rollouts if args.rollouts is None else args.rollouts
        todo = [r for r in rollouts if not (out_dir / seq_name(scene, r) / fname).exists()]
        if todo:
            t0 = time.time()
            n_eval = {"SDE": steps * (2 if args.no_eval_cache else 1), "EULER": steps - 1,
                      "ODE": 2 * (steps - 1)}[args.sampler_type]
            progress.update(nfe=0, scene=scene, t0=t0, total=n_eval * -(-len(todo) // args.batch_size))
            status(scene=scene, state="sampling", nfe=0, nfe_total=progress["total"], t0=t0)
            for start in range(0, len(todo), args.batch_size):
                chunk = todo[start:start + args.batch_size]
                with torch.inference_mode():
                    sample_chunk(scene, chunk)
            dt = time.time() - t0
            print(f"[{time.strftime('%H:%M:%S')}] step {step} scene {scene}: {len(todo)} rollouts in {dt:.0f} s"
                  f" -> {out_dir}", flush=True)
            status(scene=scene, state="scene done", seconds=dt)
        if all((out_dir / seq_name(scene, r) / fname).exists() for r in all_rollouts):
            done_marker.touch()


if __name__ == "__main__":
    main()
