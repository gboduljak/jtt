import json
import os
import socket
import time
from pathlib import Path


def sample_rows(args, rows):
    rows = rows[:args.max_examples]
    return [i for i in range(len(rows)) if not args.examples or rows[i]["eval_name"] in args.examples]


def rank_names(args, eval_set, rank, num_shards, select):
    with open(Path(args.eval_index_dir) / f"{eval_set}.jsonl") as f:
        rows = [json.loads(line) for line in f]
    return [rows[i]["eval_name"] for i in select(args, rows)[rank::num_shards]]


def write_args(args):
    path = Path(args.output_dir) / "sampling_args.json"
    tmp = path.with_name(f".sampling_args.json.{socket.gethostname()}.{os.getpid()}")
    with open(tmp, "w") as f:
        json.dump(vars(args), f, indent=1)
    os.replace(tmp, path)


def align_to_batches(args, rank, num_shards, select):
    todo = {}
    for eval_set in args.eval_sets:
        out_dir = Path(args.output_dir) / eval_set
        names = rank_names(args, eval_set, rank, num_shards, select)
        for name in names:
            (out_dir / f"{name}.tmp").unlink(missing_ok=True)
        have = [(out_dir / f"{name}.npz").exists() for name in names]
        done = next((k for k, h in enumerate(have) if not h), len(have))
        if done < len(have):
            keep = done - done % args.batch_size
            stale = [name for name, h in zip(names[keep:], have[keep:]) if h]
            for name in stale:
                (out_dir / f"{name}.npz").unlink()
            if stale:
                print(f"[rank {rank}] {eval_set}: removed {len(stale)} .npz of an incomplete batch "
                      f"(kept the first {keep} rows)", flush=True)
            done = keep
        todo[eval_set] = (len(names) - done, len(names))
    return todo


def run_shard(worker, args, rank, num_shards, select):
    import torch
    assert 0 <= rank < num_shards, "--shard counts the entries of --gpus"
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    write_args(args)
    todo = align_to_batches(args, rank, num_shards, select)
    print(f"[rank {rank}/{num_shards}] rows to sample (of the rank's rows): {todo}", flush=True)
    record = dict(rank=rank, num_shards=num_shards, host=socket.gethostname(),
                  job=os.environ.get("SLURM_JOB_ID", "local"), restarts=int(os.environ.get("SLURM_RESTART_COUNT", 0)),
                  gpu_name=torch.cuda.get_device_name(0), torch=torch.__version__,
                  start=time.strftime("%Y-%m-%dT%H:%M:%S"), todo={s: t for s, (t, _) in todo.items()})
    t0 = time.time()
    if any(t for t, _ in todo.values()):
        worker(rank, 0, num_shards, args)
    record["seconds"] = time.time() - t0
    left = {s: sum(not (Path(args.output_dir) / s / f"{n}.npz").exists()
                   for n in rank_names(args, s, rank, num_shards, select)) for s in args.eval_sets}
    record["left"] = left
    path = Path(args.output_dir) / "shards" / f"rank_{rank}.json"
    path.parent.mkdir(exist_ok=True)
    records = json.loads(path.read_text()) if path.exists() else []
    path.with_suffix(".tmp").write_text(json.dumps(records + [record], indent=1))
    os.replace(path.with_suffix(".tmp"), path)
    print(f"[rank {rank}/{num_shards}] {record['gpu_name']}: {record['seconds']:.0f} s, rows left {left}", flush=True)
    if any(left.values()):
        raise SystemExit(f"rank {rank}: rows without .npz: {left}")


def check_only(args, num_shards, select):
    ok = True
    for eval_set in args.eval_sets:
        out_dir = Path(args.output_dir) / eval_set
        files = set(os.listdir(out_dir)) if out_dir.exists() else set()
        ranks = [rank_names(args, eval_set, r, num_shards, select) for r in range(num_shards)]
        expected = {f"{n}.npz" for names in ranks for n in names}
        stray = {f for f in files if f.endswith(".tmp") or (f.endswith(".npz") and f not in expected)}
        done = [sum(f"{n}.npz" in files for n in names) for names in ranks]
        ok &= expected <= files and not stray
        print(f"{eval_set}: " + " ".join(f"r{r}:{d}/{len(n)}" for r, (d, n) in enumerate(zip(done, ranks)))
              + f"  missing {len(expected - files)}, other .npz/.tmp {len(stray)}", flush=True)
    if not ok:
        raise SystemExit(f"{args.output_dir}: not every rank has finished")


def shard_timing(output_dir):
    records = [json.loads(p.read_text()) for p in sorted(Path(output_dir).glob("shards/rank_*.json"))]
    names = sorted({a["gpu_name"] for r in records for a in r if any(a["todo"].values())})
    return {"gpu_name": " + ".join(names) or "unknown",
            "sampling_seconds": max((sum(a["seconds"] for a in r) for r in records), default=0.0)}
