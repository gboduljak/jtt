import argparse
import io
import json
import os
import tarfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np

from dataset_physics101 import (GRID_HEIGHT, GRID_WIDTH, IMG_HEIGHT, IMG_WIDTH,
                                PATCH_GRID_HEIGHT, PATCH_GRID_WIDTH, SCENARIOS,
                                TRAJ_LENGTH, VIEWS, grid_queries)

SPLITS = ("train", "validation")
NUM_TRACKS = GRID_HEIGHT * GRID_WIDTH


def patch_centers() -> np.ndarray:
    xs = (np.arange(PATCH_GRID_WIDTH, dtype=np.float32) + 0.5) / PATCH_GRID_WIDTH * 2 - 1
    ys = (np.arange(PATCH_GRID_HEIGHT, dtype=np.float32) + 0.5) / PATCH_GRID_HEIGHT * 2 - 1
    return np.stack(np.meshgrid(xs, ys, indexing="xy"), axis=-1).reshape(-1, 2)


def read_samples(tar_path, fields):
    key, sample = None, {}
    with tarfile.open(tar_path, "r:") as tf:
        for member in tf:
            if not member.isfile():
                continue
            member_key, _, field = os.path.basename(member.name).partition(".")
            if member_key != key:
                if key is not None:
                    yield key, sample
                key, sample = member_key, {}
            if field in fields:
                sample[field] = tf.extractfile(member).read()
    if key is not None:
        yield key, sample


def load_npy(data: bytes) -> np.ndarray:
    return np.load(io.BytesIO(data), allow_pickle=False)


def source_fields(view):
    return (
        f"{view}_frames.npy",
        f"{view}_trajectories__trajectories.npy",
        f"{view}_trajectories__visibility.npy",
    )


ALL_FIELDS = tuple(f for v in VIEWS for f in source_fields(v)) + ("object.txt", "scenario.txt")


def describe(name, key, view, scenario, obj, tar_name, tracks, visibility):
    step = np.linalg.norm(np.diff(tracks, axis=1), axis=-1)
    travel = np.linalg.norm(tracks[:, -1] - tracks[:, 0], axis=-1)
    start_error = np.abs(tracks[:, 0] - grid_queries()).max()
    return {
        "name": name,
        "clip": key,
        "view": view,
        "scenario": scenario,
        "object": obj,
        "tar": tar_name,
        "num_points": int(tracks.shape[0]),
        "num_steps": int(tracks.shape[1]),
        "motion_all": float(step.mean()),
        "motion_moving": float(step[travel > 1].mean()) if (travel > 1).any() else 0.0,
        "moving_frac": float((travel > 1).mean()),
        "max_travel": float(travel.max()),
        "min_xy": [float(tracks[..., 0].min()), float(tracks[..., 1].min())],
        "max_xy": [float(tracks[..., 0].max()), float(tracks[..., 1].max())],
        "start_error": float(start_error),
        "visible_frac": float(visibility.mean()),
    }


def export_tar(tar_path, out_dir, full_video, overwrite):
    out_dir = Path(out_dir)
    rows = []
    centers = patch_centers()
    lz4 = hdf5plugin.LZ4()
    for key, sample in read_samples(tar_path, ALL_FIELDS):
        scenario = sample["scenario.txt"].decode().strip()
        obj = sample["object.txt"].decode().strip()
        assert scenario in SCENARIOS, (tar_path, key, scenario)
        for view in VIEWS:
            f_frames, f_tracks, f_vis = source_fields(view)
            frames = load_npy(sample[f_frames])
            tracks = load_npy(sample[f_tracks])
            visibility = load_npy(sample[f_vis])
            assert frames.shape == (TRAJ_LENGTH, IMG_HEIGHT, IMG_WIDTH, 3) and frames.dtype == np.uint8, (key, frames.shape)
            assert tracks.shape == (NUM_TRACKS, TRAJ_LENGTH, 2) and tracks.dtype == np.float32, (key, tracks.shape)
            assert visibility.shape == (NUM_TRACKS, TRAJ_LENGTH), (key, visibility.shape)
            assert np.isfinite(tracks).all(), (key, view)
            name = f"{key}_{view}"
            rows.append(describe(name, key, view, scenario, obj, Path(tar_path).name, tracks, visibility))
            path = out_dir / f"{name}.h5"
            if path.exists() and not overwrite:
                continue
            tmp = path.with_suffix(f".tmp{os.getpid()}")
            with h5py.File(tmp, "w") as f:
                f.create_dataset("video", data=frames[:1], **lz4)
                f.create_dataset("tracks_2d", data=tracks, **lz4)
                f.create_dataset("patch_2d_centers", data=centers, **lz4)
                if full_video:
                    f.create_dataset("video_full", data=frames, chunks=(1, IMG_HEIGHT, IMG_WIDTH, 3), **lz4)
            os.replace(tmp, path)
    return rows


def cmd_export(args):
    for split in args.splits:
        tars = sorted((Path(args.src) / split).glob("*.tar"))
        assert tars, f"no tars in {args.src}/{split}"
        if args.max_tars:
            tars = tars[:args.max_tars]
        out_dir = Path(args.out) / split / "query_frame-00"
        out_dir.mkdir(parents=True, exist_ok=True)
        full_video = split in args.full_video
        rows = []
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = {pool.submit(export_tar, str(t), str(out_dir), full_video, args.overwrite): t for t in tars}
            for i, job in enumerate(as_completed(jobs)):
                rows.extend(job.result())
                print(f"[{split}] {i + 1}/{len(tars)} tars, {len(rows)} files", flush=True)
        rows.sort(key=lambda r: r["name"])
        names = [r["name"] for r in rows]
        assert len(set(names)) == len(names), "a clip appears in two tars"
        if not args.max_tars:
            on_disk = sorted(p.stem for p in out_dir.glob("*.h5"))
            assert on_disk == names, f"{split}: {len(on_disk)} files on disk, {len(names)} in the tars"
        with open(Path(args.out) / split / "manifest.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        counts = {s: sum(r["scenario"] == s for r in rows) for s in SCENARIOS}
        print(f"[{split}] {len(rows)} files ({len(rows) // 2} clips x 2 views), per scenario: {counts}")


def read_manifest(root, split):
    with open(Path(root) / split / "manifest.jsonl") as f:
        return [json.loads(line) for line in f]


def verify_tar(tar_path, out_dir, names):
    checked = 0
    clips = {n.rsplit("_", 1)[0] for n in names}
    centers = patch_centers()
    for key, sample in read_samples(tar_path, ALL_FIELDS):
        if key not in clips:
            continue
        for view in VIEWS:
            name = f"{key}_{view}"
            if name not in names:
                continue
            f_frames, f_tracks, _ = source_fields(view)
            frames, tracks = load_npy(sample[f_frames]), load_npy(sample[f_tracks])
            with h5py.File(Path(out_dir) / f"{name}.h5", "r") as f:
                assert set(f.keys()) <= {"video", "tracks_2d", "patch_2d_centers", "video_full"}, (name, list(f.keys()))
                assert np.array_equal(f["video"][()], frames[:1]), name
                assert np.array_equal(f["tracks_2d"][()], tracks), name
                assert np.array_equal(f["patch_2d_centers"][()], centers), name
                if "video_full" in f:
                    assert np.array_equal(f["video_full"][()], frames), name
                assert not f.attrs, name
            assert names[name] == sample["scenario.txt"].decode().strip(), name
            checked += 1
    return checked


def cmd_verify(args):
    import torch

    from dataset_kubric import KubricWithTracking, training_keys
    from models.shared.grid_sampler import get_normalized_patch_centers
    rng = np.random.default_rng(args.seed)
    for split in args.splits:
        rows = read_manifest(args.out, split)
        out_dir = Path(args.out) / split / "query_frame-00"
        on_disk = sorted(p.stem for p in out_dir.glob("*.h5"))
        assert on_disk == [r["name"] for r in rows], f"{split}: files and manifest differ"
        assert not list(out_dir.glob("*.tmp*")), f"{split}: unfinished files"
        clips = {}
        for tar in sorted((Path(args.src) / split).glob("*.tar")):
            with tarfile.open(tar, "r:") as tf:
                for member in tf:
                    clips.setdefault(os.path.basename(member.name).partition(".")[0], tar.name)
        expected = sorted(f"{c}_{v}" for c in clips for v in VIEWS)
        assert expected == on_disk, f"{split}: {len(expected)} expected, {len(on_disk)} on disk"
        pick = rng.choice(len(rows), size=min(args.num, len(rows)), replace=False) if args.num else np.arange(len(rows))
        by_tar = {}
        for i in pick:
            by_tar.setdefault(rows[i]["tar"], {})[rows[i]["name"]] = rows[i]["scenario"]
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = [pool.submit(verify_tar, str(Path(args.src) / split / tar), str(out_dir), names)
                    for tar, names in by_tar.items()]
            checked = sum(job.result() for job in jobs)
        assert checked == len(pick), (checked, len(pick))
        dataset = KubricWithTracking(args.out, split=split, keys=training_keys(2, "rgb"))
        assert len(dataset) == len(rows)
        example = dataset[int(pick[0])]
        assert set(example) == {"video", "tracks_2d", "patch_2d_centers"}, set(example)
        assert example["video"].shape == (1, IMG_HEIGHT, IMG_WIDTH, 3) and example["video"].dtype == torch.uint8
        assert example["tracks_2d"].shape == (NUM_TRACKS, TRAJ_LENGTH, 2)
        reference = get_normalized_patch_centers(
            (IMG_HEIGHT, IMG_WIDTH), PATCH_GRID_WIDTH, PATCH_GRID_HEIGHT, torch.device("cpu"))
        assert torch.allclose(example["patch_2d_centers"], reference, atol=1e-6)
        counts = {s: sum(r["scenario"] == s for r in rows) for s in SCENARIOS}
        start = max(r["start_error"] for r in rows)
        print(f"[{split}] OK: {len(rows)} files = {len(clips)} clips x 2 views; {checked} compared with the tars "
              f"exactly; per scenario {counts}; first positions within {start:.2f} px of the grid; "
              f"visible steps {np.mean([r['visible_frac'] for r in rows]):.3f}")


def stats_chunk(paths):
    n = 0
    s1, s2 = np.zeros(2), np.zeros(2)
    d_n, d1, d2 = 0, np.zeros(2), np.zeros(2)
    o_n, o1, o2 = 0, np.zeros(2), np.zeros(2)
    for path in paths:
        with h5py.File(path, "r") as f:
            tracks = f["tracks_2d"][()].astype(np.float64)
        flat = tracks.reshape(-1, 2)
        n += len(flat); s1 += flat.sum(0); s2 += (flat ** 2).sum(0)
        deltas = np.diff(tracks, axis=1).reshape(-1, 2)
        d_n += len(deltas); d1 += deltas.sum(0); d2 += (deltas ** 2).sum(0)
        offsets = (tracks - tracks[:, :1]).reshape(-1, 2)
        o_n += len(offsets); o1 += offsets.sum(0); o2 += (offsets ** 2).sum(0)
    return n, s1, s2, d_n, d1, d2, o_n, o1, o2


def isotropic(n, s1, s2):
    mean = s1 / n
    var = (s2 - n * mean ** 2).sum() / (2 * n - 1)
    return mean, float(np.sqrt(var))


def cmd_stats(args):
    paths = sorted(str(p) for p in (Path(args.out) / "train" / "query_frame-00").glob("*.h5"))
    chunks = [paths[i::args.workers] for i in range(args.workers)]
    with ProcessPoolExecutor(args.workers) as pool:
        parts = list(pool.map(stats_chunk, chunks))
    n, s1, s2, d_n, d1, d2, o_n, o1, o2 = (sum(p[i] for p in parts) for i in range(9))
    track_mean, track_std = isotropic(n, s1, s2)
    delta_mean, delta_std = isotropic(d_n, d1, d2)
    offset_mean, offset_std = isotropic(o_n, o1, o2)
    stats = {
        "files": len(paths),
        "TRACK_MEAN": track_mean.tolist(),
        "TRACK_STD": track_std,
        "DELTA_MEAN": (delta_mean / track_std).tolist(),
        "DELTA_STD": delta_std / track_std,
        "OFFSET_MEAN": (offset_mean / track_std).tolist(),
        "OFFSET_STD": offset_std / track_std,
        "delta_std_px": delta_std,
        "offset_std_px": offset_std,
        "track_std_px_per_axis": np.sqrt(s2 / n - (s1 / n) ** 2).tolist(),
        "delta_std_px_per_axis": np.sqrt(d2 / d_n - (d1 / d_n) ** 2).tolist(),
    }
    with open(Path(args.out) / "stats_2d_train.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
    print("\n# dataset_physics101.py")
    for key in ("TRACK", "DELTA", "OFFSET"):
        mean = stats[f"{key}_MEAN"]
        print(f"{key}_MEAN = ({mean[0]:.8g}, {mean[1]:.8g})")
        print(f"{key}_STD = {stats[f'{key}_STD']:.8g}")


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("export")
    p.add_argument("--src", required=True, help="WHN release: <src>/{train,validation}/*.tar")
    p.add_argument("--out", required=True, help="JtT root, e.g. $WORK/data/physics101/export")
    p.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    p.add_argument("--full_video", nargs="*", default=["validation"], choices=SPLITS,
                   help="splits whose files also keep the whole clip (video_full)")
    p.add_argument("--workers", type=int, default=16, help="tars read in parallel")
    p.add_argument("--max_tars", type=int, default=0, help="only the first tars of each split (for a test)")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("verify")
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    p.add_argument("--num", type=int, default=400, help="files per split compared with the tars; 0 = all")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=16)
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("stats")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=32)
    p.set_defaults(fn=cmd_stats)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
