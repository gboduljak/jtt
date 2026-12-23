import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from torch.utils.data import DataLoader, Subset

from dino_v3 import load_dinov3
from engine.sit.transport import create_transport
from engine.sit.transport.transport import Sampler
from dataset_mammalmotion import (DISPLACEMENT_STD, IMG_SIZE, MAMMALMOTION_ROOT,
                                  MAX_POINTS, MammalMotion, decode_tracks,
                                  eval_support_mask)
from train import create_model, prepare_mammalmotion, str2bool
from utils.checkpoint import load_checkpoint

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

EVAL_POINTS = 320


def get_args():
    parser = argparse.ArgumentParser(
        description="MammalMotion evaluation sampling"
    )
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--dataset_root", type=str, default=MAMMALMOTION_ROOT)
    parser.add_argument(
        "--eval_index_dir",
        type=str,
        default="data/mammalmotion_eval"
    )
    parser.add_argument(
        "--eval_sets",
        type=str,
        nargs="+",
        default=["all_species", "panthera"]
    )
    parser.add_argument("--weights", type=str,
                        choices=["model", "ema"], default="ema")
    parser.add_argument("--num_samples", type=int, default=5,
                        help="Samples per example and mode (best-of-K)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cfg_scale", type=float, default=1.0,
                        help="Guidance on the displacement; 1 = plain conditional")
    parser.add_argument("--noise_scale", type=float, default=1.0,
                        help="Std of the initial noise (sampling temperature); 1 = the prior")
    parser.add_argument("--sampler_type", type=str,
                        choices=["ODE", "SDE"], default="ODE")
    parser.add_argument("--sampling_method", type=str, default="euler",
                        help="ODE: torchdiffeq fixed-step solver (euler, heun2, ...)")
    parser.add_argument("--sampling_steps", type=int, default=100)
    parser.add_argument("--time_grid", type=str, choices=["uniform", "logit-normal"], default="uniform",
                        help="ODE: uniform or logit-normal steps")
    parser.add_argument("--time_shift", type=float, default=1.0,
                        help="ODE: timestep shift of the grid")
    parser.add_argument("--support_stride", type=int, default=1,
                        help="JtT_Fourier_DDT: every k-th point is a support point")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--autocast", type=str2bool, default=True,
                        help="Run the model in bf16 as in train.py")
    parser.add_argument("--gpus", type=str, default="0",
                        help="Comma-separated; examples are split between them")
    parser.add_argument("--max_examples", type=int, default=None)
    parser.add_argument("--examples", type=str, nargs="*", default=None,
                        help="Only these evaluation examples (eval_name)")
    parser.add_argument("--shard", type=int, default=None,
                        help="Run only rank <n> of the --gpus split; then --check_only")
    parser.add_argument("--check_only", action="store_true",
                        help="Sample nothing; fail unless every rank of the --gpus split has written its examples")
    return parser.parse_args()


def create_sample_fn(model_args, sampler_type, sampling_method, sampling_steps,
                     time_grid="uniform", time_shift=1.0):
    match sampler_type:
        case "ODE":
            transport = create_transport(
                model_args.path_type,
                model_args.prediction
            )
            return Sampler(transport).sample_ode(
                sampling_method=sampling_method,
                num_steps=sampling_steps + 1,
                atol=1e-6,
                rtol=1e-3,
                time_grid=time_grid,
                time_shift=time_shift
            )
        case "SDE":
            assert time_grid == "uniform" and time_shift == 1.0, "the SDE sampler steps uniformly"
            transport = create_transport(
                model_args.path_type,
                model_args.prediction,
                train_eps=1e-3,
                sample_eps=1e-3
            )
            return Sampler(transport).sample_sde(
                sampling_method="Euler",
                diffusion_form="SBDM",
                diffusion_norm=1,
                num_steps=sampling_steps,
                last_step_size=1 / sampling_steps,
                last_step="Mean"
            )
        case _:
            raise NotImplementedError()


def guided(model, conditional: bool, cfg_scale: float, autocast: bool):
    def fn(x, t, d=None, **kwargs):
        keep = torch.ones(x.shape[0], device=x.device, dtype=x.dtype)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=autocast):
            if d is None:
                v = model(x, t, **kwargs)
            elif not conditional:
                v = model(x, t, d=d, d_keep=0 * keep, **kwargs)
            elif cfg_scale == 1.0:
                v = model(x, t, d=d, d_keep=keep, **kwargs)
            else:
                v_null = model(x, t, d=d, d_keep=0 * keep, **kwargs)
                v_cond = model(x, t, d=d, d_keep=keep, **kwargs)
                v = v_null + cfg_scale * (v_cond - v_null)
        v = v.float()
        return v
    return fn


def example_noise(shape, seeds, device):
    b, t, n, c = shape
    noise = []
    for seed in seeds:
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        noise.append(torch.randn((t, MAX_POINTS, c), generator=g)[:, :n])
    return torch.stack(noise).to(device)


def is_support_model(model) -> bool:
    return hasattr(model, "decoder_blocks")


@torch.no_grad()
def sample_batch(model, sample_fn, sample, queries, seeds, conditional,
                 cfg_scale=1.0, autocast=True, noise_scale=1.0, support_stride=1):
    x, mask = sample.tracks, sample.denoising_mask
    noise = noise_scale * example_noise(x.shape, seeds, x.device)
    init = torch.where(mask.bool(), noise, x)
    model_kwargs = dict(
        f=sample.context_feats,
        p=sample.patch_coords,
        s=sample.sampling_map,
        point_mask=sample.point_mask
    )
    if model.cond_channels > 0:
        model_kwargs["d"] = sample.displacement
    if is_support_model(model):
        model_kwargs["m"] = eval_support_mask(sample.point_mask, support_stride)
    else:
        assert support_stride == 1, "a support stride is for JtT_Fourier_DDT"
    torch.manual_seed(int(seeds[0]))
    out = sample_fn(
        init,
        guided(model, conditional, cfg_scale, autocast),
        mask,
        **model_kwargs
    )[-1]
    return decode_tracks(out, queries)


def pad_points(a: np.ndarray, axis: int) -> np.ndarray:
    pad = [(0, 0)] * a.ndim
    pad[axis] = (0, EVAL_POINTS - a.shape[axis])
    return np.pad(a, pad)


def worker(rank, gpu, num_shards, args):
    torch.cuda.set_device(gpu)
    device = torch.device(f"cuda:{gpu}")
    ckpt = load_checkpoint(args.ckpt_path)
    model_args = ckpt["args"]
    model = create_model(model_args)
    model.load_state_dict(ckpt[args.weights])
    model = model.to(device).eval()
    feature_extractor = load_dinov3(model_args.feature_extractor_version, device)
    sample_fn = create_sample_fn(
        model_args,
        args.sampler_type,
        args.sampling_method,
        args.sampling_steps,
        args.time_grid,
        args.time_shift
    )
    modes = [("uncond", False)]
    if model.cond_channels > 0:
        modes.append(("cond", True))
    for eval_set in args.eval_sets:
        out_dir = Path(args.output_dir) / eval_set
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(Path(args.eval_index_dir) / f"{eval_set}.jsonl") as f:
            rows = [json.loads(line) for line in f][:args.max_examples]
        dataset = MammalMotion(
            args.dataset_root,
            rows[0]["jtt_split"],
            names=[r["jtt_name"] for r in rows],
            point_index={r["jtt_name"]: r["point_indices"] for r in rows},
            traj_length=model_args.traj_length,
            max_points=EVAL_POINTS
        )
        selected = [
            i for i in range(len(rows))
            if not args.examples or rows[i]["eval_name"] in args.examples
        ]
        mine = [
            i for i in selected[rank::num_shards]
            if not (out_dir / f"{rows[i]['eval_name']}.npz").exists()
        ]
        loader = DataLoader(
            Subset(dataset, mine),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4
        )
        done = 0
        for batch in loader:
            index = mine[done:done + len(batch["video"])]
            sample = prepare_mammalmotion(
                batch,
                model=feature_extractor,
                device=device,
                sampling_map=model_args.sample_map,
                num_history=model_args.num_history,
                visibility_scale=model_args.visibility_scale,
                feature_extractor_version=model_args.feature_extractor_version,
                feature_layers=model_args.feature_layers,
                feature_norm=model_args.feature_norm
            )
            n = sample.point_mask.shape[1]
            tracks = rearrange(
                batch["tracks_2d"][:, :n].to(device),
                "b n t d -> b t n d"
            )
            visible = rearrange(batch["visible"][:, :n], "b n t -> b t n")
            preds = {name: [] for name, _ in modes}
            pred_vis = {name: [] for name, _ in modes}
            for name, conditional in modes:
                for k in range(args.num_samples):
                    seeds = [
                        (args.seed + k) * 1_000_003 + i for i in index
                    ]
                    pred, vis = sample_batch(
                        model,
                        sample_fn,
                        sample,
                        tracks[:, 0],
                        seeds,
                        conditional,
                        cfg_scale=args.cfg_scale,
                        autocast=args.autocast,
                        noise_scale=args.noise_scale,
                        support_stride=args.support_stride
                    )
                    if vis is None:
                        vis = torch.ones_like(pred[..., 0], dtype=torch.bool)
                    preds[name].append((pred / IMG_SIZE).cpu().numpy())
                    pred_vis[name].append(vis.float().cpu().numpy())
            if "cond" not in preds:
                preds["cond"], pred_vis["cond"] = preds["uncond"], pred_vis["uncond"]
            gt = (tracks / IMG_SIZE).cpu().numpy()
            displacement = (sample.displacement * DISPLACEMENT_STD).cpu().numpy()
            for j, i in enumerate(index):
                path = out_dir / f"{rows[i]['eval_name']}.npz"
                tmp = open(out_dir / f"{rows[i]['eval_name']}.tmp", "wb")
                np.savez_compressed(
                    tmp,
                    gt=pad_points(gt[j], 1),
                    gt_input=pad_points(gt[j], 1),
                    visibility=pad_points(visible[j].float().numpy(), 1),
                    point_mask=pad_points(sample.point_mask[j].cpu().numpy(), 0),
                    displacement=displacement[j],
                    **{
                        f"pred_{m}": pad_points(np.stack([p[j] for p in preds[m]]), 2)
                        for m in ("cond", "uncond")
                    },
                    **{
                        f"predvis_{m}": pad_points(np.stack([p[j] for p in pred_vis[m]]), 2)
                        for m in ("cond", "uncond")
                    },
                )
                tmp.close()
                os.replace(tmp.name, path)
            done += len(index)
            print(f"[gpu{gpu}] {eval_set}: {done}/{len(mine)} examples", flush=True)


def main():
    args = get_args()
    shard, check = args.shard, args.check_only
    del args.shard, args.check_only
    gpus = [int(g) for g in args.gpus.split(",")]
    if shard is not None or check:
        from mammalmotion import mammalmotion_shards
        if check:
            mammalmotion_shards.check_only(args, len(gpus), mammalmotion_shards.sample_rows)
        else:
            mammalmotion_shards.run_shard(worker, args, shard, len(gpus), mammalmotion_shards.sample_rows)
        return
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(args.output_dir) / "sampling_args.json", "w") as f:
        json.dump(vars(args), f, indent=1)
    if len(gpus) == 1:
        worker(0, gpus[0], 1, args)
        return
    ctx = torch.multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(target=worker, args=(rank, gpu, len(gpus), args))
        for rank, gpu in enumerate(gpus)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    failed = [p.exitcode for p in procs if p.exitcode != 0]
    if failed:
        raise SystemExit(f"workers failed: {failed}")


if __name__ == "__main__":
    main()
