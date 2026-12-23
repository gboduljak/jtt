import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from torch.utils.data import DataLoader, Subset

import dataset_physics101 as physics101
from dino_v2 import DINOV2_REPO, DINOV2_WEIGHTS
from engine.sit.transport import create_transport
from engine.sit.transport.transport import Sampler
from dataset_kubric import KubricWithTracking, training_keys
from train import create_model, prepare_2d, str2bool
from utils.checkpoint import load_checkpoint

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

BEST_OF = (1, 2, 8, 16)
PAPER_STEPS = 25


def parse_setting(name):
    m = re.fullmatch(r"(ode|sde)-(\d+)((?:-(?:s[\d.]+|heun|n[\d.]+|sup\d+|rs))*)(?:@(\d+))?", name)
    assert m, f"bad sampler setting: {name}"
    setting = dict(
        sampler=m.group(1).upper(), steps=int(m.group(2)), shift=1.0, method="euler",
        noise=1.0, support=1, read="all", k=int(m.group(4) or 1), name=name.split("@")[0]
    )
    for part in filter(None, m.group(3).split("-")):
        if part == "heun":
            setting["method"] = "heun2"
        elif part == "rs":
            setting["read"] = "support"
        elif part.startswith("sup"):
            setting["support"] = int(part[3:])
        elif part[0] == "s":
            setting["shift"] = float(part[1:])
        else:
            setting["noise"] = float(part[1:])
    return setting


def create_sample_fn(model_args, setting):
    match setting["sampler"]:
        case "ODE":
            transport = create_transport(model_args.path_type, model_args.prediction)
            assert not (model_args.prediction == "data" and setting["method"] != "euler"), \
                "a data model is sampled with Euler: Heun's last stage divides by 1 - t = 0.001"
            return Sampler(transport).sample_ode(
                sampling_method=setting["method"],
                num_steps=setting["steps"] + 1,
                atol=1e-6,
                rtol=1e-3,
                time_shift=setting["shift"]
            )
        case "SDE":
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
                num_steps=setting["steps"],
                last_step_size=1 / setting["steps"],
                last_step="Mean",
                time_shift=setting["shift"]
            )


def load_feature_extractor(model_args, device):
    assert model_args.feature_extractor == "dinov2", model_args.feature_extractor
    version = model_args.feature_extractor_version
    model = torch.hub.load(DINOV2_REPO, version, weights=DINOV2_WEIGHTS[version], source="local")
    return model.to(device).eval()


def example_noise(shape, seeds, device):
    noise = []
    for seed in seeds:
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        noise.append(torch.randn(shape, generator=g))
    return torch.stack(noise).to(device)


def support_mask(stride, support, device):
    m = torch.zeros((len(range(0, physics101.GRID_HEIGHT, stride)), len(range(0, physics101.GRID_WIDTH, stride))),
                    dtype=torch.bool, device=device)
    m[::support, ::support] = True
    return m.reshape(-1)


def model_inputs(batch, queries, model_args, feature_extractor, device, stride=physics101.EVAL_STRIDE, support=1,
                 read="all"):
    b = batch["video"].shape[0]
    t = model_args.traj_length
    n = queries.shape[0]
    still = queries[None, :, None, :].expand(b, n, t, 2)
    sample = prepare_2d(
        dict(batch, tracks_2d=still),
        dataset_root=model_args.dataset_root,
        min_num_tracks=n,
        max_num_tracks=n,
        processor=None,
        model=feature_extractor,
        device=device,
        sampling_map=model_args.sample_map,
        parametrization=model_args.parametrization,
        feature_extractor=model_args.feature_extractor,
        feature_layers=model_args.feature_layers,
        feature_norm=model_args.feature_norm
    )
    order = torch.argsort(sample.track_idx)
    x = sample.tracks[:, :, order]
    mask = sample.denoising_mask[:, :, order]
    kwargs = dict(f=sample.context_feats, p=sample.patch_coords, s=sample.sampling_map)
    if model_args.model_name == "JtT_Fourier_DDT":
        kwargs["m"] = support_mask(stride, support, device)
        assert kwargs["m"].shape[0] == n
        if read == "support":
            kwargs["r"] = kwargs["m"]
    else:
        assert support == 1 and read == "all", "sup<k> and rs settings are for JtT_Fourier_DDT"
    return x, mask, kwargs


@torch.no_grad()
def sample_tracks(model, sample_fn, x, mask, kwargs, queries, seeds, model_args, autocast=True, noise_scale=1.0):
    def fn(x, t, **kw):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=autocast):
            return model(x, t, **kw).float()

    noise = noise_scale * example_noise(x.shape[1:], seeds, x.device)
    init = torch.where(mask.bool(), noise, x)
    torch.manual_seed(int(seeds[0]))
    out = sample_fn(init, fn, mask, **kwargs)[-1]
    return physics101.decode_tracks(
        out, queries[None].expand(x.shape[0], -1, -1), model_args.parametrization
    )


def read_manifest(root, split):
    with open(Path(root) / split / "manifest.jsonl") as f:
        return [json.loads(line) for line in f]


def squared_errors(pred, gt):
    err = (pred - gt).double().square()
    return err[:, 1:].mean(dim=(1, 2, 3)), err[:, 0].mean(dim=(1, 2))


def step_errors(pred, gt):
    return (pred - gt).double().square().mean(dim=(2, 3))


def worker(rank, gpu, num_shards, args):
    torch.cuda.set_device(gpu)
    device = torch.device(f"cuda:{gpu}")
    ckpt = load_checkpoint(args.ckpt_path)
    model_args = ckpt["args"]
    assert "physics101" in model_args.dataset_root, model_args.dataset_root
    model = create_model(model_args)
    model.load_state_dict(ckpt[args.weights])
    model = model.to(device).eval()
    feature_extractor = load_feature_extractor(model_args, device)
    rows = read_manifest(args.dataset_root, args.split)
    dataset = KubricWithTracking(args.dataset_root, split=args.split, keys=training_keys(2, "rgb"))
    assert [p.stem for p in dataset.paths] == [r["name"] for r in rows]
    selected = list(range(len(rows)))[::args.every][:args.max_examples]
    if args.examples:
        selected = sorted(args.examples)
    mine = selected[rank::num_shards]
    eval_index = torch.from_numpy(physics101.grid_index(args.stride))
    grid = torch.from_numpy(physics101.grid_queries(args.stride)).to(device)
    for setting in map(parse_setting, args.settings):
        out_dir = Path(args.output_dir) / setting["name"]
        out_dir.mkdir(parents=True, exist_ok=True)
        shard = out_dir / f"shard_{rank:02d}_of_{num_shards:02d}.npz"
        if shard.exists() or (out_dir / "metrics.json").exists():
            continue
        sample_fn = create_sample_fn(model_args, setting)
        k_total = setting["k"]
        loader = DataLoader(Subset(dataset, mine), batch_size=args.batch_size, shuffle=False, num_workers=4)
        mse = np.zeros((len(mine), k_total))
        first = np.zeros((len(mine), k_total))
        mean_t = np.zeros((len(mine),))
        sq_steps = np.zeros((len(mine), k_total, model_args.traj_length), dtype=np.float32)
        mean_t_steps = np.zeros((len(mine), model_args.traj_length), dtype=np.float32)
        keep = {}
        done, start = 0, time.time()
        for batch in loader:
            b = batch["video"].shape[0]
            index = mine[done:done + b]
            gt = rearrange(batch["tracks_2d"][:, eval_index], "b n t d -> b t n d").to(device)
            assert args.queries == "grid", "per-example queries are not implemented"
            x, mask, kwargs = model_inputs(
                batch, grid, model_args, feature_extractor, device, args.stride, setting["support"], setting["read"])
            total = torch.zeros_like(gt)
            for k in range(k_total):
                seeds = [(args.seed + k) * 1_000_003 + i for i in index]
                pred = sample_tracks(
                    model, sample_fn, x, mask, kwargs, grid, seeds, model_args,
                    autocast=args.autocast, noise_scale=setting["noise"]
                )
                e, e0 = squared_errors(pred, gt)
                mse[done:done + b, k] = e.cpu().numpy()
                first[done:done + b, k] = e0.cpu().numpy()
                sq_steps[done:done + b, k] = step_errors(pred, gt).cpu().numpy()
                total += pred
                if k < args.keep_samples:
                    for j, i in enumerate(index):
                        if i in args.keep_examples or len(args.keep_examples) == 0:
                            keep.setdefault(rows[i]["name"], []).append(pred[j].cpu().numpy().astype(np.float32))
            mean_t[done:done + b] = squared_errors(total / k_total, gt)[0].cpu().numpy()
            mean_t_steps[done:done + b] = step_errors(total / k_total, gt).cpu().numpy()
            done += b
            rate = done * k_total / (time.time() - start)
            print(f"[gpu{gpu}] {setting['name']}: {done}/{len(mine)} examples, {rate:.2f} samples/s", flush=True)
        tmp = shard.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            np.savez(f, index=np.asarray(mine), mse=mse, first=first, mean_t=mean_t,
                     sq_steps=sq_steps, mean_t_steps=mean_t_steps)
        os.replace(tmp, shard)
        if args.keep_samples:
            with open(out_dir / f"samples_{rank:02d}.tmp", "wb") as f:
                np.savez_compressed(f, **{name: np.stack(v) for name, v in keep.items()})
            os.replace(out_dir / f"samples_{rank:02d}.tmp", out_dir / f"samples_{rank:02d}.npz")


def merge(args, num_shards):
    rows = read_manifest(args.dataset_root, args.split)
    results = {}
    for setting in map(parse_setting, args.settings):
        out_dir = Path(args.output_dir) / setting["name"]
        if (out_dir / "metrics.json").exists():
            results[setting["name"]] = json.loads((out_dir / "metrics.json").read_text())
            continue
        shards = [np.load(out_dir / f"shard_{r:02d}_of_{num_shards:02d}.npz") for r in range(num_shards)]
        index = np.concatenate([s["index"] for s in shards])
        order = np.argsort(index)
        errors = dict(
            index=index[order],
            names=np.asarray([rows[i]["name"] for i in index[order]]),
            scenario=np.asarray([rows[i]["scenario"] for i in index[order]]),
            **{key: np.concatenate([s[key] for s in shards])[order]
               for key in ("mse", "first", "mean_t", "sq_steps", "mean_t_steps")}
        )
        np.savez(out_dir / "errors.npz", **errors)
        metrics = summarize(errors)
        metrics["setting"] = dict(setting, stride=args.stride, queries=args.queries, seed=args.seed,
                                  weights=args.weights, ckpt=str(args.ckpt_path), autocast=args.autocast)
        with open(out_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=1)
        for r in range(num_shards):
            (out_dir / f"shard_{r:02d}_of_{num_shards:02d}.npz").unlink()
        results[setting["name"]] = metrics
    return results


def summarize(errors):
    mse, scenario = errors["mse"], errors["scenario"]
    k_total = mse.shape[1]
    per_example = {}
    if "sq_steps" in errors:
        steps = np.asarray(errors["sq_steps"], dtype=np.float64)
        steps = steps.mean(axis=-1) if steps.ndim == 4 else steps
        paper = steps[:, :, :PAPER_STEPS].mean(axis=-1)
        per_example.update({"mse_25": paper[:, 0], f"mean_25@{k_total}": paper.mean(axis=1)})
        if "mean_t_steps" in errors:
            per_example[f"mean_t_25@{k_total}"] = np.asarray(
                errors["mean_t_steps"], dtype=np.float64)[:, :PAPER_STEPS].mean(axis=-1)
        for k in BEST_OF:
            if k <= k_total:
                per_example[f"min_25@{k}"] = paper[:, :k].min(axis=1)
    per_example.update({"mse": mse[:, 0], f"mean@{k_total}": mse.mean(axis=1), f"mean_t@{k_total}": errors["mean_t"]})
    for k in BEST_OF:
        if k <= k_total:
            per_example[f"min@{k}"] = mse[:, :k].min(axis=1)
    first = errors["first"][:, 0]
    per_example["mse_30"] = (29 * mse[:, 0] + first) / 30
    per_example["sq_dist"] = 2 * mse[:, 0]
    per_example["sq_dist_30"] = 2 * per_example["mse_30"]
    out = {"num_examples": int(len(mse)), "num_samples": int(k_total), "scenarios": {}}
    for name in physics101.SCENARIOS:
        sel = scenario == name
        if sel.any():
            out["scenarios"][name] = {"num_examples": int(sel.sum()), **{m: float(v[sel].mean()) for m, v in per_example.items()}}
    out["overall"] = {m: float(np.mean([s[m] for s in out["scenarios"].values()])) for m in per_example}
    out["all"] = {m: float(v.mean()) for m, v in per_example.items()}
    return out


def print_table(results):
    columns = list(physics101.SCENARIOS) + ["overall"]
    for name, metrics in results.items():
        print(f"\n{name}: {metrics['num_examples']} examples, {metrics['num_samples']} samples")
        print(f"{'':12s}" + "".join(f"{c:>10s}" for c in columns))
        for m in metrics["overall"]:
            cells = [metrics["scenarios"].get(c, {}).get(m, float("nan")) for c in physics101.SCENARIOS]
            print(f"{m:12s}" + "".join(f"{v:10.2f}" for v in cells + [metrics["overall"][m]]))


def get_args():
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--dataset_root", type=str, default=physics101.PHYSICS101_ROOT)
    parser.add_argument("--split", type=str, default="validation")
    parser.add_argument("--settings", type=str, nargs="+", default=["ode-10@16"],
                        help="<ode|sde>-<steps>[-s<shift>][-heun][-n<noise>][-sup<k>]@<samples>")
    parser.add_argument("--weights", type=str, choices=["model", "ema"], default="ema")
    parser.add_argument("--stride", type=int, default=physics101.EVAL_STRIDE,
                        help="2: WHN's 32x58 grid; 1: all 64x116 points")
    parser.add_argument("--queries", type=str, choices=["grid"], default="grid")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--autocast", type=str2bool, default=True, help="bf16 as in train.py")
    parser.add_argument("--gpus", type=str, default="0", help="Comma-separated; examples are split between them")
    parser.add_argument("--shard", type=int, default=None,
                        help="run only shard <n> of the --gpus split; then --merge_only")
    parser.add_argument("--merge_only", action="store_true",
                        help="merge the --shard outputs")
    parser.add_argument("--every", type=int, default=1, help="evaluate every n-th example")
    parser.add_argument("--max_examples", type=int, default=None)
    parser.add_argument("--examples", type=int, nargs="*", default=[], help="only these example indices")
    parser.add_argument("--keep_samples", type=int, default=0,
                        help="store the first n samples of --keep_examples")
    parser.add_argument("--keep_examples", type=int, nargs="*", default=[], help="example indices; none = all")
    return parser.parse_args()


def main():
    args = get_args()
    gpus = [int(g) for g in args.gpus.split(",")]
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    if args.merge_only:
        print_table(merge(args, len(gpus)))
        return
    if args.shard is not None:
        assert 0 <= args.shard < len(gpus), "--shard counts the entries of --gpus"
        worker(args.shard, 0, len(gpus), args)
        return
    if len(gpus) == 1:
        worker(0, gpus[0], 1, args)
    else:
        ctx = torch.multiprocessing.get_context("spawn")
        procs = [ctx.Process(target=worker, args=(rank, gpu, len(gpus), args)) for rank, gpu in enumerate(gpus)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        failed = [p.exitcode for p in procs if p.exitcode != 0]
        if failed:
            raise SystemExit(f"workers failed: {failed}")
    print_table(merge(args, len(gpus)))


if __name__ == "__main__":
    main()
