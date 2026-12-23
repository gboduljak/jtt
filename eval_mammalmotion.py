import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
BUCKETS = ("low", "medium", "high", "combined")
TASKS = ("eval", "sweep")
SWEEP_CONFIGS = ("ode-3-s12@5",)


def parse_sweep_config(name):
    spec, _, samples = name.partition("@")
    parts = spec.split("-")
    cfg_scale, time_shift, time_grid, support_stride = 1.0, 1.0, "uniform", 1
    while parts[-1] == "ln" or parts[-1][:1] in ("w", "s"):
        option = parts.pop()
        if option == "ln":
            time_grid = "logit-normal"
        elif option.startswith("sup"):
            support_stride = int(option[3:])
        elif option[0] == "w":
            cfg_scale = float(option[1:])
        else:
            time_shift = float(option[1:])
    if parts[0] == "sde":
        sampler = dict(sampler_type="SDE", sampling_method="Euler")
    else:
        sampler = dict(sampler_type="ODE", sampling_method=parts[1] if len(parts) == 3 else "euler")
    return dict(sampler, sampling_steps=int(parts[-1]), cfg_scale=cfg_scale, time_grid=time_grid,
                time_shift=time_shift, support_stride=support_stride, num_samples=int(samples or 1))


def cmd_pack(args):
    out = Path(args.out)
    (out / "eval").mkdir(parents=True, exist_ok=True)
    copied = 0
    for eval_set in args.eval_sets:
        src = Path(args.eval_index_dir) / f"{eval_set}.jsonl"
        shutil.copy(src, out / "eval" / src.name)
        for line in open(src):
            row = json.loads(line)
            rel = Path(row["jtt_split"]) / "query_frame-00" / f"{row['jtt_name']}.h5"
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            if not (out / rel).exists():
                shutil.copy(Path(args.dataset_root) / rel, out / rel)
                copied += 1
    print(f"pack at {out}: {copied} evaluation windows copied")


def cmd_job(args):
    import torch
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    pack = Path(args.pack).expanduser()
    gpus = args.gpus or ",".join(str(i) for i in range(torch.cuda.device_count()))
    rank = ["--shard", str(args.shard)] if args.shard is not None else ["--check_only"] if args.merge_only else []
    if args.task == "sweep":
        results = {}
        for name in args.sweep_configs:
            config = parse_sweep_config(name)
            config_out = out / "sweep" / name.replace("@", "_x")
            t0 = time.time()
            if not all((config_out / f"{s}_report.json").exists() for s in args.sweep_sets):
                subprocess.run(
                    [
                        sys.executable, str(REPO / "sample_mammalmotion.py"),
                        "--ckpt_path", str(Path(args.ckpt).expanduser()),
                        "--output_dir", str(config_out),
                        "--dataset_root", str(pack),
                        "--eval_index_dir", str(pack / "eval"),
                        "--eval_sets", *args.sweep_sets,
                        "--num_samples", str(config["num_samples"]),
                        "--sampler_type", config["sampler_type"],
                        "--sampling_method", config["sampling_method"],
                        "--sampling_steps", str(config["sampling_steps"]),
                        "--time_grid", config["time_grid"],
                        "--time_shift", str(config["time_shift"]),
                        "--cfg_scale", str(config["cfg_scale"]),
                        "--support_stride", str(config["support_stride"]),
                        "--batch_size", str(args.batch_size),
                        "--gpus", gpus,
                        *rank,
                    ],
                    check=True,
                    cwd=REPO,
                )
                if args.shard is not None:
                    continue
                for eval_set in args.sweep_sets:
                    subprocess.run(
                        [
                            sys.executable, str(REPO / "eval_mammalmotion.py"), "report",
                            "--pred_dir", str(config_out / eval_set),
                            "--baseline_repo", args.baseline_repo,
                            "--workers", str(args.report_workers),
                        ],
                        check=True,
                        stdout=subprocess.DEVNULL,
                    )
                    shutil.rmtree(config_out / eval_set)
            results[name] = {
                "config": config,
                "seconds": time.time() - t0,
                **{s: json.load(open(config_out / f"{s}_report.json")) for s in args.sweep_sets},
            }
            print(f"sweep {name}: {time.time() - t0:.0f}s", flush=True)
        if args.shard is not None:
            return
        with open(out / "sweep.json", "w") as f:
            json.dump(results, f, indent=1)
        return
    timing = {"gpus": gpus, "gpu_name": None if args.merge_only else torch.cuda.get_device_name(0)}
    t0 = time.time()
    subprocess.run(
        [
            sys.executable, str(REPO / "sample_mammalmotion.py"),
            "--ckpt_path", str(Path(args.ckpt).expanduser()),
            "--output_dir", str(out),
            "--dataset_root", str(pack),
            "--eval_index_dir", str(pack / "eval"),
            "--eval_sets", *args.eval_sets,
            "--num_samples", str(args.num_samples),
            "--sampler_type", args.sampler_type,
            "--sampling_method", args.sampling_method,
            "--sampling_steps", str(args.sampling_steps),
            "--time_grid", args.time_grid,
            "--time_shift", str(args.time_shift),
            "--cfg_scale", str(args.cfg_scale),
            "--batch_size", str(args.batch_size),
            "--gpus", gpus,
            *rank,
        ],
        check=True,
        cwd=REPO,
    )
    if args.shard is not None:
        return
    timing["sampling_seconds"] = time.time() - t0
    if args.merge_only:
        from mammalmotion.mammalmotion_shards import shard_timing
        timing.update(shard_timing(out))
    t0 = time.time()
    reports = [
        subprocess.Popen(
            [
                sys.executable, str(REPO / "eval_mammalmotion.py"), "report",
                "--pred_dir", str(out / eval_set),
                "--baseline_repo", args.baseline_repo,
                "--workers", str(args.report_workers),
            ],
            stdout=open(out / f"{eval_set}_report.txt", "w"),
            stderr=subprocess.STDOUT,
        )
        for eval_set in args.eval_sets
    ]
    if any(p.wait() != 0 for p in reports):
        raise SystemExit("report failed, see *_report.txt")
    timing["report_seconds"] = time.time() - t0
    with open(out / "DONE", "w") as f:
        json.dump(timing, f, indent=1)
    print(json.dumps(timing))


OURS = ("ours_uncond", "ours_uncond_k1", "ours_cond", "ours_cond_k1")
_EP = None
_GROUPS = None


def _distribution_task(key):
    bucket, method = key
    samples = [
        {
            "pred_tracks": item[1]["first_sample"][method],
            "gt_tracks": item[2][0],
            "visibility": item[2][1],
            "point_mask": item[2][2],
            "num_point_cond": _EP.NUM_COND,
            "pixel_info": {"img_size": 256},
        }
        for item in _GROUPS[bucket]
    ]
    return key, _EP.distribution_metrics(samples)


def cmd_report(args):
    global _EP, _GROUPS
    import collections
    import glob
    import multiprocessing

    import numpy as np

    baseline = Path(args.baseline_repo).expanduser()
    sys.path.insert(0, str(baseline))
    sys.path.insert(0, str(baseline / "tools"))
    import eval_paper
    _EP = eval_paper

    pred_dir = Path(args.pred_dir).expanduser()
    files = sorted(glob.glob(str(pred_dir / "*.npz")))
    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(args.workers) as pool:
        scored = pool.map(eval_paper._score_file, files)
    groups = collections.defaultdict(list)
    for item in scored:
        groups[item[0].split("_", 1)[0]].append(item)
        groups["combined"].append(item)
    _GROUPS = groups
    buckets = [b for b in BUCKETS[:-1] if b in groups] + ["combined"]
    methods = OURS
    tasks = [(b, m) for b in buckets for m in methods if not m.endswith("_k1")]
    with ctx.Pool(min(len(tasks), args.workers)) as pool:
        distribution = dict(pool.map(_distribution_task, tasks, chunksize=1))
    report = {}
    for bucket in buckets:
        items = groups[bucket]
        report[bucket] = {"n": len(items)}
        for method in methods:
            ex = np.array([item[1]["example"][method] for item in items])
            row = {
                "ADE": ex[:, 0].mean(),
                "FDE": ex[:, 1].mean(),
                "PWT": 100 * ex[:, 2].mean(),
                "VMD": ex[:, 3].mean(),
            }
            row.update(distribution.get((bucket, method), {}))
            report[bucket][method] = {k: float(v) for k, v in row.items()}
            print(f"{bucket:9s} {method:16s} " + " ".join(f"{k} {v:.4f}" for k, v in row.items()), flush=True)
    out = pred_dir.parent / f"{pred_dir.name}_report.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"wrote {out}")


TABLES = (
    ("Without the motion vector", "ours_uncond",
     (("FD(V)x1e3", 3, min), ("FD(A)x1e3", 3, min), ("FVMD/1e3", 2, min))),
    ("Given the motion vector", "ours_cond",
     (("ADE", 4, min), ("FDE", 4, min), ("VMD", 2, min), ("PWT", 2, max))),
)


def cmd_table(args):
    root = Path(args.root)
    steps = sorted(d.name for d in root.iterdir() if d.is_dir() and d.name.isdigit())
    values = {}
    for step in steps:
        sweeps = [json.load(open(f)) for f in sorted(root.glob(f"{step}_*/sweep.json"))]
        sweep = next((s[args.sweep_config] for s in sweeps if args.sweep_config in s), None)
        if sweep is None:
            raise SystemExit(f"{root}: no {step}_*/sweep.json with {args.sweep_config}")
        for eval_set in args.eval_sets:
            report = json.load(open(root / step / f"{eval_set}_report.json"))
            for bucket in args.buckets:
                for _, method, metrics in TABLES:
                    source = report if method == "ours_uncond" else sweep[eval_set]
                    for key, _, _ in metrics:
                        values.setdefault((eval_set, bucket, key), []).append(source[bucket][method][key])
    print(f"Average (Best) over {len(steps)} checkpoints: {' '.join(steps)}")
    for title, _, metrics in TABLES:
        print(f"\n{title}")
        print(f"{'set':12s} {'motion':9s} " + " ".join(f"{key:>18s}" for key, _, _ in metrics))
        for eval_set in args.eval_sets:
            for bucket in args.buckets:
                cells = []
                for key, digits, best in metrics:
                    v = values[(eval_set, bucket, key)]
                    cells.append(f"{sum(v) / len(v):.{digits}f} ({best(v):.{digits}f})")
                print(f"{eval_set:12s} {bucket:9s} " + " ".join(f"{c:>18s}" for c in cells))


def add_sweep_args(p):
    p.add_argument("--sweep_configs", nargs="+", default=list(SWEEP_CONFIGS),
                   help="<ode|sde>[-<method>]-<steps>[-ln][-s<shift>][-w<guidance>][-sup<k>]@<samples>")
    p.add_argument("--sweep_sets", nargs="+", default=["all_species"])


def add_sampling_args(p):
    p.add_argument("--eval_sets", nargs="+", default=["all_species", "panthera"])
    p.add_argument("--num_samples", type=int, default=5)
    p.add_argument("--sampler_type", default="ODE", choices=["ODE", "SDE"])
    p.add_argument("--sampling_method", default="euler")
    p.add_argument("--sampling_steps", type=int, default=100)
    p.add_argument("--time_grid", default="uniform", choices=["uniform", "logit-normal"])
    p.add_argument("--time_shift", type=float, default=1.0, help="ODE: > 1 puts more of the steps at high noise")
    p.add_argument("--cfg_scale", type=float, default=1.0)
    p.add_argument("--batch_size", type=int, default=64)


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("pack")
    p.add_argument("--dataset_root", required=True)
    p.add_argument("--eval_index_dir", required=True)
    p.add_argument("--eval_sets", nargs="+", default=["all_species", "panthera"])
    p.add_argument("--out", required=True)

    p = sub.add_parser("job")
    p.add_argument("--task", default="eval", choices=list(TASKS))
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--pack", required=True)
    p.add_argument("--baseline_repo", required=True, help="the MotionForecasting checkout with our tools")
    p.add_argument("--gpus", default=None, help="default: all")
    p.add_argument("--shard", type=int, default=None,
                   help="sample only rank <n> of the --gpus split; then --merge_only")
    p.add_argument("--merge_only", action="store_true",
                   help="check the --shard samples and score them")
    p.add_argument("--report_workers", type=int, default=64)
    add_sampling_args(p)
    add_sweep_args(p)

    p = sub.add_parser("report")
    p.add_argument("--pred_dir", required=True)
    p.add_argument("--baseline_repo", required=True, help="the MotionForecasting checkout with our tools")
    p.add_argument("--workers", type=int, default=64)

    p = sub.add_parser("table")
    p.add_argument("root", help="the folder with the <step> and <step>_* folders of the job commands")
    p.add_argument("--eval_sets", nargs="+", default=["all_species", "panthera"])
    p.add_argument("--buckets", nargs="+", default=["high", "combined"], choices=BUCKETS)
    p.add_argument("--sweep_config", default=SWEEP_CONFIGS[0])

    args = parser.parse_args()
    if args.cmd == "job" and (args.shard is not None or args.merge_only):
        if args.task not in ("eval", "sweep") or not args.gpus or (args.shard is not None and args.merge_only):
            parser.error("--shard or --merge_only: --task eval or sweep, with --gpus (the full command's)")
    commands = {
        "pack": cmd_pack,
        "job": cmd_job,
        "report": cmd_report,
        "table": cmd_table,
    }
    commands[args.cmd](args)


if __name__ == "__main__":
    main()
