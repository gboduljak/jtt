import argparse
import collections
import glob
import json
import os
import pickle
import random
import sys
from multiprocessing import Pool

import numpy as np

INPUTS = os.environ.get("MAMMALMOTION_INPUTS", "")
RELEASE = os.path.join(INPUTS, "mammalnet_data")
TRACKS = os.path.join(RELEASE, "using_three_quarters_dt_animal_500_points_8_seconds_256x256")
SEG = os.path.join(RELEASE, "segmentation_outputs_1000_confidence_0.4")
VIDEOS = os.path.join(INPUTS, "mammalnet_videos", "full_videos")
ANNOTATIONS = os.path.join(INPUTS, "mammalnet_videos", "annotation", "annotation", "detection_annotations.json")
SUBSETS = {"train": "training", "validation": "validation", "test": "testing"}

STEPS, STEP, WINDOW_STRIDE, MIN_CHUNK = 32, 2, 8, 16
PAD, MIN_CROP, MAX_ASPECT, IMG = 0.5, 200, 3.0, 256
KEYS = {"video": np.uint8, "tracks_2d": np.float32, "occluded": np.bool_,
        "in_mask": np.bool_, "query_points": np.int16, "segmentation": np.uint8,
        "patch_2d_centers": np.float32, "video_name": object}


class _NumpyOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] != "numpy":
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        return super().find_class(module, name)


def load_pkl(path):
    with open(path, "rb") as f:
        return _NumpyOnly(f).load()


def rle_box(rle):
    from pycocotools import mask as mu
    r = {"size": rle["size"], "counts": rle["counts"].encode()}
    if mu.area(r) == 0:
        return None
    x, y, w, h = mu.toBbox(r)
    return x, y, w, h


def square_crop(box, W, H):
    if box is None:
        return None
    x, y, w, h = box
    if w <= 0 or h <= 0 or max(w, h) > MAX_ASPECT * min(w, h):
        return None
    side = max(w, h) * (1 + 2 * PAD)
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = max(0.0, cx - side / 2), max(0.0, cy - side / 2)
    x1, y1 = min(float(W), cx + side / 2), min(float(H), cy + side / 2)
    if x1 - x0 < MIN_CROP or y1 - y0 < MIN_CROP:
        return None
    return x0, y0, x1 - x0, y1 - y0


def expected_windows(video_id, chunk_id, seg):
    hpath = os.path.join(TRACKS, "homographies", f"{video_id}_chunk_{chunk_id}_homographies.pkl")
    if not os.path.exists(hpath):
        return []
    t = load_pkl(os.path.join(TRACKS, "tracks", f"{video_id}_chunk_{chunk_id}_tracks.pkl"))
    h = load_pkl(hpath)
    if h["singular_matrices_ratio"] > 0:
        return []
    Hs = h["transform_full_res"]
    n = Hs.shape[0]
    span = (STEPS - 1) * STEP + 1
    starts = list(range(0, n - span + 1, WINDOW_STRIDE)) if n >= span else ([0] if n >= MIN_CHUNK else [])
    f0 = int(t["frame_range"][0])
    out = []
    for a in t["valid_animals"]:
        if a not in t["animal_tracks"] or t["animal_tracks"][a].shape[1] != n:
            continue
        for s in starts:
            rle = seg.get(str(f0 + s), {}).get(str(a), {}).get("0")
            crop = square_crop(rle_box(rle), h["width"], h["height"]) if rle else None
            if crop is None:
                continue
            frames = np.arange(s, min(s + span, n), STEP)
            tracks = recompute_tracks(t["animal_tracks"][a], t["animal_visibles"][a], Hs, s, frames, crop)
            if tracks is None:
                continue
            out.append((f"{video_id}_c{chunk_id}_a{a}_f{s}", {
                "tracks": tracks, "occluded": ~t["animal_visibles"][a][:, frames],
                "in_mask": t["animal_tracks_within_seg"][a][:, frames],
                "query_points": t["query_points"][a], "crop": crop, "abs_frame": f0 + s,
                "size": (h["height"], h["width"])}))
    return out


def recompute_tracks(trk, vis, Hs, s, frames, crop):
    import cv2
    ref_inv = np.linalg.inv(Hs[s])
    cols = []
    for f in frames:
        M = ref_inv @ Hs[f]
        if not np.isfinite(M).all():
            return None
        cols.append(cv2.perspectiveTransform(trk[:, f][None].astype(np.float64), M)[0])
    p = np.stack(cols, axis=1)
    if not np.isfinite(p).all():
        return None
    v = vis[:, frames]
    T = len(frames)
    tt = np.arange(T)
    for i in np.where(~v.all(1) & v.any(1))[0]:
        vi = v[i]
        for c in range(2):
            p[i, ~vi, c] = np.interp(tt[~vi], tt[vi], p[i, vi, c])
    x0, y0, w, h = crop
    return np.stack([(p[..., 0] - x0) / w * IMG, (p[..., 1] - y0) / h * IMG], -1)


def check_video(job):
    import h5py
    import hdf5plugin  # noqa: F401
    vid, chunks, qdir = job
    try:
        with open(os.path.join(SEG, f"{vid}_segmentation.json")) as f:
            seg = json.load(f)
    except FileNotFoundError:
        seg = {}
    expected = {}
    for c in chunks:
        for name, info in expected_windows(vid, c, seg):
            expected[name] = info
    errors, stats = [], []
    for name, e in expected.items():
        path = os.path.join(qdir, name + ".h5")
        if not os.path.exists(path):
            continue
        try:
            with h5py.File(path, "r") as f:
                if set(f.keys()) != set(KEYS):
                    errors.append((name, f"keys {sorted(f.keys())}"))
                    continue
                d = {k: f[k][()] for k in KEYS}
        except Exception as ex:
            errors.append((name, f"unreadable: {ex!r}"))
            continue
        N, T = e["tracks"].shape[:2]
        shapes = {"video": (1, IMG, IMG, 3), "tracks_2d": (N, T, 2), "occluded": (N, T),
                  "in_mask": (N, T), "query_points": (N, 3), "segmentation": (1, IMG, IMG, 1),
                  "patch_2d_centers": (256, 2), "video_name": (1,)}
        bad = [k for k in KEYS if d[k].shape != shapes[k] or
               (KEYS[k] is not object and d[k].dtype != KEYS[k])]
        if bad:
            errors.append((name, f"shape/dtype {bad}"))
            continue
        vn = d["video_name"][0]
        if (vn.decode() if isinstance(vn, bytes) else vn) != name:
            errors.append((name, "video_name"))
        tol = np.maximum(1e-2, 4 * np.finfo(np.float32).eps * np.abs(e["tracks"]))
        diff = np.abs(d["tracks_2d"].astype(np.float64) - e["tracks"])
        if not (diff <= tol).all():
            errors.append((name, f"tracks max |diff| {diff.max():.3g} px"))
        far = np.abs(d["tracks_2d"]) > 384
        stats.append((name, int(far.any(1).sum()), int(d["tracks_2d"].shape[0])))
        if not (d["occluded"] == e["occluded"]).all():
            errors.append((name, "occluded"))
        if not (d["in_mask"] == e["in_mask"]).all():
            errors.append((name, "in_mask"))
        if not (d["query_points"] == e["query_points"]).all():
            errors.append((name, "query_points"))
    return vid, sorted(expected), errors, stats


def check_images(job):
    import av
    import h5py
    import hdf5plugin  # noqa: F401
    from PIL import Image
    vid, items, qdir = job
    want = collections.defaultdict(list)
    for name, f, crop in items:
        want[f].append((name, crop))
    errors, last = [], max(want)
    with av.open(os.path.join(VIDEOS, f"{vid}.mp4")) as c:
        for i, fr in enumerate(c.decode(video=0)):
            if i > last:
                break
            for name, (x0, y0, w, h) in want.get(i, []):
                img = fr.to_ndarray(format="rgb24")
                X0, Y0 = int(round(x0)), int(round(y0))
                X1, Y1 = int(round(x0 + w)), int(round(y0 + h))
                ref = np.asarray(Image.fromarray(img[Y0:Y1, X0:X1]).resize((IMG, IMG), Image.BILINEAR))
                with h5py.File(os.path.join(qdir, name + ".h5"), "r") as f:
                    got = f["video"][0]
                if not np.array_equal(ref, got):
                    errors.append((name, f"image differs (max {np.abs(ref.astype(int) - got).max()})"))
    return errors


def verify_split(split, args, ann):
    qdir = os.path.join(args.jtt_root, split, "query_frame-00")
    by_video = collections.defaultdict(list)
    for f in os.listdir(os.path.join(TRACKS, "tracks")):
        if f.endswith("_tracks.pkl"):
            vid = f[:11]
            if vid in ann and ann[vid]["subset"] == SUBSETS[split]:
                by_video[vid].append(int(f[18:-len("_tracks.pkl")]))
    jobs = [(v, sorted(c), qdir) for v, c in sorted(by_video.items(), key=lambda kv: -len(kv[1]))]
    print(f"[{split}] {len(jobs)} videos: deriving windows and checking every sample...", flush=True)
    expected, content_errors, far_points, n_points = set(), [], 0, 0
    samples_with_far = 0
    with Pool(args.workers) as pool:
        for i, (vid, names, errs, stats) in enumerate(pool.imap_unordered(check_video, jobs)):
            expected.update(names)
            content_errors += errs
            for _, far, n in stats:
                far_points += far
                n_points += n
                samples_with_far += far > 0
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1}/{len(jobs)} videos", flush=True)
    files = os.listdir(qdir)
    tmp = [f for f in files if not f.endswith(".h5")]
    on_disk = {f[:-3] for f in files if f.endswith(".h5")}
    rows = [json.loads(l)["name"] for l in open(os.path.join(args.jtt_root, split, "manifest.jsonl"))]
    dup_rows = [n for n, k in collections.Counter(rows).items() if k > 1]
    missing, extra = expected - on_disk, on_disk - expected
    manifest_diff = set(rows) ^ on_disk

    rng = random.Random(0)
    sample = rng.sample(sorted(expected & on_disk), min(args.image_check, len(expected & on_disk)))
    meta = {}
    for l in open(os.path.join(args.jtt_root, split, "manifest.jsonl")):
        r = json.loads(l)
        if r["name"] in sample:
            c = r["crop"]
            meta[r["name"]] = (r["video_id"], r["abs_frame"], (c["x"], c["y"], c["w"], c["h"]))
    img_jobs = collections.defaultdict(list)
    for name in sample:
        vid, f, crop = meta[name]
        img_jobs[vid].append((name, f, crop))
    image_errors = []
    with Pool(args.workers) as pool:
        for errs in pool.imap_unordered(check_images, [(v, it, qdir) for v, it in img_jobs.items()]):
            image_errors += errs

    report = {"split": split, "expected": len(expected), "on_disk": len(on_disk),
              "manifest_rows": len(rows), "missing": len(missing), "extra": len(extra),
              "manifest_vs_disk": len(manifest_diff), "duplicate_manifest_rows": len(dup_rows),
              "leftover_tmp": len(tmp), "content_errors": len(content_errors),
              "image_checked": len(sample), "image_errors": len(image_errors),
              "points_total": n_points, "points_beyond_384px": far_points,
              "samples_with_points_beyond_384px": samples_with_far,
              "examples": {"missing": sorted(missing)[:5], "extra": sorted(extra)[:5],
                           "content": content_errors[:5], "image": image_errors[:5]}}
    ok = not (missing or extra or manifest_diff or dup_rows or tmp or content_errors or image_errors)
    print(f"[{split}] {'PASS' if ok else 'FAIL'}: " + json.dumps({k: v for k, v in report.items() if k != 'examples'}), flush=True)
    if not ok:
        print(json.dumps(report["examples"], indent=1, default=str))
    return ok, report


def verify_eval(eval_dir, args):
    import h5py
    import hdf5plugin  # noqa: F401
    from PIL import Image
    qdir = os.path.join(args.jtt_root, "validation", "query_frame-00")
    dirs = sorted(d for d in glob.glob(os.path.join(eval_dir, "*")) if os.path.isdir(d))
    errors = []
    for d in dirs:
        name = os.path.basename(d).split("_", 1)[1]
        path = os.path.join(qdir, name + ".h5")
        if not os.path.exists(path):
            errors.append((name, "no JtT sample"))
            continue
        ev = np.load(os.path.join(d, "tracks.npz"))
        img = np.asarray(Image.open(os.path.join(d, "image.png")).convert("RGB"))
        with h5py.File(path, "r") as f:
            video, tr, occ = f["video"][0], f["tracks_2d"][()], f["occluded"][()]
        if not np.array_equal(img, video):
            errors.append((name, "image differs"))
        rows = {(tr[i] / IMG).astype(np.float32).tobytes(): i for i in range(tr.shape[0])}
        et = np.transpose(ev["tracks"], (1, 0, 2)).astype(np.float32)
        evis = ev["visibility"].T > 0.5
        for k in range(et.shape[0]):
            i = rows.get(et[k].tobytes())
            if i is None:
                errors.append((name, f"eval track {k} not found exactly"))
                break
            if not np.array_equal(~occ[i], evis[k]):
                errors.append((name, f"visibility of eval track {k}"))
                break
    ok = not errors
    print(f"[eval {os.path.basename(eval_dir)}] {'PASS' if ok else 'FAIL'}: "
          f"{len(dirs)} examples, {len(errors)} errors {errors[:5]}", flush=True)
    return ok, {"eval_dir": eval_dir, "examples": len(dirs), "errors": errors[:50]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jtt_root", required=True)
    ap.add_argument("--splits", nargs="*", default=["validation", "test", "train"])
    ap.add_argument("--eval_dirs", nargs="*", default=[])
    ap.add_argument("--image_check", type=int, default=2000, help="random samples per split")
    ap.add_argument("--workers", type=int, default=128)
    args = ap.parse_args()
    if not INPUTS:
        ap.error("set MAMMALMOTION_INPUTS to the folder holding mammalnet_data/ and mammalnet_videos/")
    ann = json.load(open(ANNOTATIONS))
    results, all_ok = [], True
    for split in args.splits:
        ok, rep = verify_split(split, args, ann)
        all_ok &= ok
        results.append(rep)
    for d in args.eval_dirs:
        ok, rep = verify_eval(d, args)
        all_ok &= ok
        results.append(rep)
    with open(os.path.join(args.jtt_root, "verification_report.json"), "w") as f:
        json.dump({"pass": all_ok, "results": results}, f, indent=1, default=str)
    print("ALL PASS" if all_ok else "VERIFICATION FAILED")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
