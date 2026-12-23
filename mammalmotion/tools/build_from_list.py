import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import collections  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import content_hash  # noqa: E402

ANNOTATIONS = "mammalnet_videos/annotation/annotation/detection_annotations.json"
SCHEMA = "mammalmotion-eval/v1"
LOCK_NAME = "environment.data.lock"
DEFAULT_PINS = {"numpy": "2.2.6", "pillow": "12.3.0", "av": "17.1.0", "pycocotools": "2.0.11"}
CHECKED_PACKAGES = ("numpy", "pillow", "av", "pycocotools")

RAW_FPS = 30
SUBSAMPLE = 2
NUM_STEPS = 32
STRIDE = 8
MAX_POINTS = 320
MIN_POINTS = 32
PAD_FRAC = 0.5
MIN_SIDE = 200
MAX_ASPECT = 3.0
MAX_ABS_COORD = 8.0
NUM_COND = 4
IMG_SIZE = 256
BUCKETS = (("low", 0.0, 0.5), ("medium", 0.5, 1.5), ("high", 1.5, float("inf")))
MOTION_RTOL = 1e-9
TRACKS_ATOL = 1e-6


class _NumpyOnlyUnpickler(pickle.Unpickler):
    _ALLOWED = {
        ("numpy", "ndarray"), ("numpy", "dtype"),
        ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
    }

    def find_class(self, module, name):
        if (module, name) not in self._ALLOWED:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name}")
        return super().find_class(module, name)


def load_pickle(path):
    with open(path, "rb") as f:
        return _NumpyOnlyUnpickler(f).load()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 23), b""):
            h.update(block)
    return h.hexdigest()


def _hash_job(args):
    root, rel = args
    path = os.path.join(root, rel)
    if not os.path.isfile(path):
        return rel, None
    return rel, file_sha256(path)


def needed_inputs(rows):
    files = {ANNOTATIONS}
    for r in rows:
        files.update((r["tracks_file"], r["homographies_file"], r["segmentation_file"],
                      r["video_file"]))
    return sorted(files)


def verify_inputs(rows, inputs_root, manifest_path, workers):
    expected = {}
    with open(manifest_path) as f:
        for line in f:
            if line.strip():
                digest, rel = line.rstrip("\n").split("  ", 1)
                expected[rel] = digest
    files = needed_inputs(rows)
    not_listed = [rel for rel in files if rel not in expected]
    todo = [(inputs_root, rel) for rel in files if rel in expected]
    missing, mismatched = [], []
    with Pool(workers) as pool:
        for rel, digest in pool.imap_unordered(_hash_job, todo, chunksize=4):
            if digest is None:
                missing.append(rel)
            elif digest != expected[rel]:
                mismatched.append(rel)
    return {"manifest": os.path.abspath(manifest_path), "needed": len(files),
            "verified": len(todo) - len(missing) - len(mismatched),
            "not_in_manifest": sorted(not_listed), "missing": sorted(missing),
            "sha256_mismatch": sorted(mismatched)}


def ref_keys(eval_set, eval_name):
    return f"{eval_set}/{eval_name}/tracks", f"{eval_set}/{eval_name}/visibility"


def reference_entry(ref, row):
    kt, kv = ref_keys(row["eval_set"], row["eval_name"])
    if kt not in ref.files or kv not in ref.files:
        raise RowError("no entry in --reference_tracks")
    t, v = ref[kt], ref[kv]
    if t.dtype != np.float32 or v.dtype != np.bool_:
        raise RowError(f"reference dtypes {t.dtype}, {v.dtype}; expected float32, bool")
    v = v.astype(np.float32)
    if (content_hash.tracks_sha256(t) != row["tracks_sha256"]
            or content_hash.visibility_sha256(v) != row["visibility_sha256"]):
        raise RowError("reference entry does not hash to the list's digests")
    return t, v


def _ref_job(args):
    ref_path, chunk = args
    ref = np.load(ref_path)
    bad = []
    for row in chunk:
        try:
            reference_entry(ref, row)
        except RowError as e:
            bad.append(f"{row['eval_set']}/{row['eval_name']}: {e}")
    return len(chunk), bad


def verify_reference(rows, ref_path, workers):
    keep = ("eval_set", "eval_name", "tracks_sha256", "visibility_sha256")
    slim = [{k: r[k] for k in keep} for r in rows]
    chunks = [(ref_path, slim[i:i + 32]) for i in range(0, len(slim), 32)]
    n, bad = 0, []
    with Pool(workers) as pool:
        for k, b in pool.imap_unordered(_ref_job, chunks):
            n += k
            bad.extend(b)
    return {"file": os.path.abspath(ref_path), "sha256": file_sha256(ref_path),
            "checked": n, "bad": sorted(bad)}


def read_lock(list_path):
    path = os.path.join(os.path.dirname(os.path.abspath(list_path)), LOCK_NAME)
    if not os.path.isfile(path):
        return dict(DEFAULT_PINS), "built-in pins"
    pins = {}
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if "==" in line and not line.startswith("-"):
                name, ver = (s.strip() for s in line.split("==", 1))
                pins[name.lower().replace("_", "-")] = ver.split(";")[0].strip()
    return {p: pins.get(p, DEFAULT_PINS[p]) for p in CHECKED_PACKAGES}, path


def installed_versions():
    from importlib import metadata
    out = {}
    for p in CHECKED_PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def environment():
    import av
    return {"python": sys.version.split()[0], **installed_versions(),
            "libavcodec": ".".join(map(str, av.library_versions["libavcodec"])),
            "machine": platform.machine(), "processor": platform.processor() or None,
            "OPENBLAS_CORETYPE": os.environ.get("OPENBLAS_CORETYPE"),
            "NPY_DISABLE_CPU_FEATURES": os.environ.get("NPY_DISABLE_CPU_FEATURES")}


def crop_from_rle(rle, width, height):
    from pycocotools import mask as mask_utils
    r = {"size": rle["size"], "counts": rle["counts"].encode("ascii")}
    if mask_utils.area(r) == 0:
        return None, "empty mask"
    bx, by, bw, bh = mask_utils.toBbox(r)
    x0, y0, x1, y1 = float(bx), float(by), float(bx + bw), float(by + bh)
    w, h = x1 - x0, y1 - y0
    longer, shorter = max(w, h), min(w, h)
    if w <= 0 or h <= 0 or longer / shorter > MAX_ASPECT:
        return None, "aspect ratio"
    side = longer + 2 * (PAD_FRAC * longer)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = max(0.0, cx - side / 2), max(0.0, cy - side / 2)
    right, bottom = min(float(width), cx + side / 2), min(float(height), cy + side / 2)
    if right - left < MIN_SIDE or bottom - top < MIN_SIDE:
        return None, "crop too small"
    return {"x": left, "y": top, "w": right - left, "h": bottom - top}, None


def homography_apply(Hm, pts):
    ones = np.ones(pts.shape[:-1] + (1,))
    q = np.concatenate([pts, ones], axis=-1) @ Hm.T
    return q[..., :2] / q[..., 2:3]


def fill_occluded(tracks, vis):
    steps = np.arange(tracks.shape[0])
    for j in range(tracks.shape[1]):
        seen = vis[:, j]
        if seen.all() or not seen.any():
            continue
        hidden = ~seen
        for c in range(2):
            tracks[hidden, j, c] = np.interp(steps[hidden], steps[seen], tracks[seen, j, c])
    return tracks


def motion_stats(tracks, vis):
    speed = np.linalg.norm(np.diff(tracks, axis=0), axis=-1) * 256.0
    both = vis[1:] & vis[:-1]
    out = {}
    for key, part in (("motion_all", slice(0, None)),
                      ("motion_future", slice(NUM_COND - 1, None))):
        m = both[part]
        out[key] = float(speed[part][m].mean()) if m.any() else 0.0
    return out


def bucket_of(motion):
    for name, lo, hi in BUCKETS:
        if lo <= motion < hi:
            return name
    return None


def model_free_errors(tracks, vis):
    T = tracks.shape[0]
    last = tracks[NUM_COND - 1]
    steps = (np.arange(T) - (NUM_COND - 1))[:, None, None]
    moves = []
    for j in range(tracks.shape[1]):
        t = np.where(vis[:, j] > 0)[0]
        if len(t) >= 2:
            moves.append(tracks[t[-1], j] - tracks[t[0], j])
    total = np.mean(moves, axis=0) if moves else np.zeros(2)
    preds = {
        "no_motion": np.repeat(last[None], T, axis=0),
        "const_vel": last[None] + steps * ((tracks[NUM_COND - 1] - tracks[0])
                                           / (NUM_COND - 1))[None],
        "oracle_vel": last[None] + steps * (total / (T - 1))[None, None],
    }
    out = {}
    for name, p in preds.items():
        p[:NUM_COND] = tracks[:NUM_COND]
        d = np.linalg.norm(p[NUM_COND:] - tracks[NUM_COND:], axis=-1)
        v = vis[NUM_COND:] > 0
        ade = float(d[v].mean()) if v.any() else 0.0
        fde = float(d[-1][v[-1]].mean()) if v[-1].any() else 0.0
        dpx = d * 256.0
        pwt = (float(np.mean([(dpx[v] < th).mean() for th in (1, 2, 4, 8, 16)]))
               if v.any() else 0.0)
        out[name] = [ade, fde, pwt]
    return out


def behaviour_at(segments, t_sec):
    for label, (start, end) in segments:
        if start <= t_sec <= end:
            return label
    return "none"


class RowError(Exception):
    pass


def require(cond, msg):
    if not cond:
        raise RowError(msg)


def build_window(row, tr, hm, seg):
    s, a = int(row["chunk_frame"]), int(row["animal"])
    require(row["num_steps"] == NUM_STEPS, f"num_steps {row['num_steps']}")
    require(hm.get("singular_matrices_ratio", 1.0) == 0, "chunk has singular homographies")
    H = np.asarray(hm["transform_full_res"])
    width, height = int(hm["width"]), int(hm["height"])
    require((width, height) == (row["width"], row["height"]),
            f"size {(width, height)} != list {(row['width'], row['height'])}")
    f0 = int(tr["frame_range"][0])
    require(f0 + s == row["abs_frame"], f"abs_frame {f0 + s} != list {row['abs_frame']}")
    T_chunk = H.shape[0]
    span = (NUM_STEPS - 1) * SUBSAMPLE + 1
    require(s % STRIDE == 0 and s + span <= T_chunk, f"start {s} not on the window grid")
    require(a in tr["valid_animals"] and a in tr["animal_tracks"], f"animal {a} not valid")
    trk = tr["animal_tracks"][a]
    vis_all = tr["animal_visibles"][a]
    in_seg = tr["animal_tracks_within_seg"][a]
    require(trk.shape[1] == T_chunk, "tracks shorter than the chunk")

    rle = seg.get(str(row["abs_frame"]), {}).get(str(a), {}).get("0")
    require(rle is not None, "no mask at abs_frame")
    crop, why = crop_from_rle(rle, width, height)
    require(crop is not None, f"crop rejected: {why}")
    require(crop == {k: row["crop"][k] for k in ("x", "y", "w", "h")},
            f"crop {crop} != list {row['crop']}")

    sel = np.asarray(row["point_indices"], dtype=np.int64)
    n_all = trk.shape[0]
    require(len(sel) == row["num_points"] and MIN_POINTS <= len(sel) <= MAX_POINTS,
            f"{len(sel)} points (num_points {row['num_points']})")
    require(bool(np.all(np.diff(sel) > 0)) and sel[0] >= 0 and sel[-1] < n_all,
            "point_indices not ascending / in range")
    frames = s + SUBSAMPLE * np.arange(NUM_STEPS)
    vis = vis_all[:, frames].T
    eligible = np.flatnonzero(vis[0] & in_seg[:, s])
    require(np.isin(sel, eligible).all(), "a point is not visible / on the mask at step 0")
    if len(eligible) <= MAX_POINTS:
        require(np.array_equal(sel, eligible), "all eligible points should be kept")
    else:
        require(len(sel) == MAX_POINTS, "expected a 320-point subset")

    M = np.linalg.inv(H[s])[None] @ H[frames]
    pts = np.transpose(trk[:, frames], (1, 0, 2)).astype(np.float64)
    stab = np.stack([homography_apply(M[k], pts[k]) for k in range(NUM_STEPS)])
    require(bool(np.isfinite(stab).all()), "non-finite stabilised coordinates")

    tracks = fill_occluded(stab[:, sel].copy(), vis[:, sel])
    tracks[..., 0] = (tracks[..., 0] - crop["x"]) / crop["w"]
    tracks[..., 1] = (tracks[..., 1] - crop["y"]) / crop["h"]
    require(float(np.abs(tracks).max()) <= MAX_ABS_COORD, "stabilisation blow-up")
    stats = motion_stats(tracks, vis[:, sel])
    return {"tracks": tracks.astype(np.float32), "visibility": vis[:, sel].astype(np.float32),
            "crop": crop, **stats}


def decode_frames(path, wanted):
    import av
    wanted = set(int(w) for w in wanted)
    out = {}
    with av.open(path) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if i in wanted:
                out[i] = frame.to_ndarray(format="rgb24")
                if len(out) == len(wanted):
                    break
    return out


def crop_image(frame, crop):
    from PIL import Image
    x0, y0 = int(round(crop["x"])), int(round(crop["y"]))
    x1, y1 = int(round(crop["x"] + crop["w"])), int(round(crop["y"] + crop["h"]))
    return Image.fromarray(frame[y0:y1, x0:x1]).resize((IMG_SIZE, IMG_SIZE),
                                                       Image.Resampling.BILINEAR)


def float32_ulps(a, b):
    def ordered(x):
        i = np.ascontiguousarray(x, dtype=np.float32).view(np.int32).astype(np.int64)
        return np.where(i < 0, -(i & 0x7FFFFFFF), i)
    return np.abs(ordered(a) - ordered(b))


_ANN = None
_REF = None
_PILLOW_NOTE = ""


def _init_worker(annotations_path, ref_path, pillow_note):
    global _ANN, _REF, _PILLOW_NOTE
    with open(annotations_path) as f:
        _ANN = json.load(f)
    _REF = np.load(ref_path) if ref_path else None
    _PILLOW_NOTE = pillow_note


def _check_example(d, r, res):
    got = content_hash.example_hashes(d)
    res["hashes"] = got
    messages = res.setdefault("messages", [])
    image_ok = got["image_sha256"] == r["image_sha256"]
    if not image_ok:
        messages.append("image hash differs from the list; " + _PILLOW_NOTE)
    ref_arrays = None
    if (got["tracks_sha256"], got["visibility_sha256"]) == (r["tracks_sha256"],
                                                            r["visibility_sha256"]):
        res["arrays"] = "exact"
    elif _REF is None:
        res["arrays"] = "mismatch"
        messages.append("tracks / visibility hash differs from the list")
    else:
        rt, rv = reference_entry(_REF, r)
        z = np.load(os.path.join(d, "tracks.npz"))
        t, v = z["tracks"], z["visibility"]
        tol = {"visibility_equal": bool(v.shape == rv.shape and np.array_equal(v, rv)),
               "shape_equal": t.shape == rt.shape}
        if tol["shape_equal"]:
            diff = np.abs(t.astype(np.float64) - rt.astype(np.float64))
            tol["max_abs_diff"] = float(diff.max())
            tol["max_ulps"] = int(float32_ulps(t, rt).max())
            tol["values_differing"] = int(np.sum(t != rt))
        res["tolerance"] = tol
        if tol["visibility_equal"] and tol["shape_equal"] and tol["max_abs_diff"] <= TRACKS_ATOL:
            res["arrays"] = "within_tolerance"
            ref_arrays = (rt, rv)
        else:
            res["arrays"] = "mismatch"
            messages.append(f"tracks differ from the reference beyond {TRACKS_ATOL} "
                            f"(max {tol.get('max_abs_diff')}) or visibility differs")
    res["image"] = "exact" if image_ok else "mismatch"
    return ref_arrays


def _build_video(job):
    video_id, rows, inputs_root, out_dir, check = job
    results = []
    try:
        seg_files = {r["segmentation_file"] for r in rows}
        video_files = {r["video_file"] for r in rows}
        require(len(seg_files) == 1 and len(video_files) == 1, "inconsistent per-video files")
        with open(os.path.join(inputs_root, seg_files.pop())) as f:
            seg = json.load(f)
        frames = decode_frames(os.path.join(inputs_root, video_files.pop()),
                               [r["abs_frame"] for r in rows])
    except Exception as e:  # noqa: BLE001
        return [{"eval_set": r["eval_set"], "eval_name": r["eval_name"],
                 "status": "error", "messages": [f"video: {type(e).__name__}: {e}"]}
                for r in rows]
    chunks = {}
    for r in rows:
        res = {"eval_set": r["eval_set"], "eval_name": r["eval_name"], "messages": []}
        try:
            key = (r["tracks_file"], r["homographies_file"])
            if key not in chunks:
                chunks[key] = (load_pickle(os.path.join(inputs_root, key[0])),
                               load_pickle(os.path.join(inputs_root, key[1])))
            tr, hm = chunks[key]
            require(r["schema"] == SCHEMA, f"schema {r['schema']}")
            stem = f"{r['video_id']}_c{r['chunk_id']}_a{r['animal']}_f{r['chunk_frame']}"
            require(r["jtt_name"] == stem and r["eval_name"] == f"{r['bucket']}_{stem}",
                    "eval_name / jtt_name do not match the window")
            require(os.path.basename(r["tracks_file"])
                    == f"{r['video_id']}_chunk_{r['chunk_id']}_tracks.pkl", "tracks_file name")
            w = build_window(r, tr, hm, seg)

            md = {}
            for k in ("motion_all", "motion_future"):
                rel = abs(w[k] - r[k]) / abs(r[k]) if r[k] != 0 else abs(w[k])
                md[k] = {"recomputed": w[k], "rel_err": rel}
            md["bucket_recomputed"], md["bucket_list"] = bucket_of(w["motion_all"]), r["bucket"]
            info = _ANN[r["video_id"]]
            tax = info["taxnomy"][0]
            segments = [(x["label"], x["segment"]) for x in info["annotations"]]
            derived = {"genus": tax["genus"], "family": tax["family"], "order": tax["order"],
                       "behavior": behaviour_at(segments, r["abs_frame"] / RAW_FPS)}
            md["annotations_equal"] = all(derived[k] == r[k] for k in derived)
            md["ok"] = (all(md[k]["rel_err"] <= MOTION_RTOL for k in ("motion_all",
                                                                     "motion_future"))
                        and md["bucket_recomputed"] == r["bucket"]
                        and bucket_of(r["motion_all"]) == r["bucket"]
                        and md["annotations_equal"])
            if not md["ok"]:
                res["messages"].append(f"metadata differs from the list: {md}")
            res["metadata"] = md

            frame = frames.get(int(r["abs_frame"]))
            require(frame is not None, "frame not decoded")
            require(frame.shape[:2] == (r["height"], r["width"]),
                    f"decoded frame {frame.shape[:2]} != {(r['height'], r['width'])}")
            image = crop_image(frame, w["crop"])

            d = os.path.join(out_dir, r["eval_set"], r["eval_name"])
            os.makedirs(d, exist_ok=True)
            image.save(os.path.join(d, "image.png"))
            np.savez(os.path.join(d, "tracks.npz"), tracks=w["tracks"],
                     visibility=w["visibility"])
            ref_arrays = _check_example(d, r, res) if check else None
            if check:
                parts = (res["image"], res["arrays"], "exact" if md["ok"] else "mismatch")
                res["status"] = ("mismatch" if "mismatch" in parts else
                                 "within_tolerance" if "within_tolerance" in parts else "exact")
            else:
                res["status"] = "unchecked"

            mt, mv = ref_arrays if ref_arrays is not None else (w["tracks"], w["visibility"])
            meta = {"video_id": r["video_id"], "chunk_id": r["chunk_id"], "animal": r["animal"],
                    "chunk_frame": r["chunk_frame"], "abs_frame": r["abs_frame"],
                    "width": r["width"], "height": r["height"],
                    "crop": {k: r["crop"][k] for k in ("x", "y", "w", "h")},
                    "motion_all": r["motion_all"], "motion_future": r["motion_future"],
                    "genus": r["genus"], "family": r["family"], "order": r["order"],
                    "num_points": r["num_points"], "behavior": r["behavior"],
                    **model_free_errors(mt, mv),
                    "bucket": r["bucket"], "name": r["eval_name"]}
            with open(os.path.join(d, "meta.json"), "w") as f:
                json.dump(meta, f, indent=1)
        except Exception as e:  # noqa: BLE001
            res["status"] = "error"
            res["messages"].append(f"{type(e).__name__}: {e}")
        results.append(res)
    return results


def load_rows(path, sets):
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if sets:
        rows = [r for r in rows if r["eval_set"] in sets]
    return rows


def stale_folders(out_dir, names):
    stale = []
    if not os.path.isdir(out_dir):
        return stale
    for s in sorted(os.listdir(out_dir)):
        sd = os.path.join(out_dir, s)
        if not os.path.isdir(sd):
            continue
        for n in sorted(os.listdir(sd)):
            p = os.path.join(sd, n)
            if (os.path.isdir(p) and (s, n) not in names
                    and any(os.path.exists(os.path.join(p, f))
                            for f in ("image.png", "tracks.npz", "meta.json"))):
                stale.append(f"{s}/{n}")
    return stale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True, help="eval_windows_v1.jsonl")
    ap.add_argument("--inputs_root", required=True,
                    help="folder the list's *_file paths are relative to")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--sets", nargs="*", default=None, help="eval sets to build (default all)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--subset", type=int, default=None,
                    help="build only this many rows, drawn at random")
    ap.add_argument("--subset_seed", type=int, default=0)
    ap.add_argument("--reference_tracks", default=None,
                    help="reference tracks (.npz): lets 1-ulp track differences count as "
                         "within tolerance")
    ap.add_argument("--inputs_sha256", default=None,
                    help="input manifest (default: inputs.sha256 next to --list)")
    ap.add_argument("--no_verify_inputs", action="store_true",
                    help="skip the sha256 check of the inputs (development only)")
    ap.add_argument("--no_check", action="store_true",
                    help="do not compare the examples with the list (development only)")
    args = ap.parse_args()
    check = not args.no_check

    t_start = time.time()
    rows = load_rows(args.list, args.sets)
    if args.subset is not None:
        pick = np.random.RandomState(args.subset_seed).choice(
            len(rows), min(args.subset, len(rows)), replace=False)
        rows = [rows[i] for i in sorted(pick)]
    names = [(r["eval_set"], r["eval_name"]) for r in rows]
    if len(set(names)) != len(names):
        sys.exit("duplicate (eval_set, eval_name) rows in the list")
    print(f"{len(rows)} rows, {len({r['video_id'] for r in rows})} videos", flush=True)

    pins, lock_source = read_lock(args.list)
    env = environment()
    off_pin = {p: (env[p], pins[p]) for p in CHECKED_PACKAGES if env[p] != pins[p]}
    if off_pin:
        print("WARNING: package versions differ from " + lock_source + ": "
              + ", ".join(f"{p} {have} (pinned {want})" for p, (have, want) in off_pin.items())
              + "; install the pinned versions to reproduce exactly.",
              file=sys.stderr, flush=True)
    pillow_note = (f"installed Pillow {env['pillow']}, the list was made with Pillow "
                   f"{pins['pillow']}")

    stale = stale_folders(args.out_dir, set(names))
    if stale:
        print(f"WARNING: {args.out_dir} holds {len(stale)} example folders this run does "
              f"not write (stale), e.g. {stale[:3]}", file=sys.stderr, flush=True)

    report = {"list": os.path.abspath(args.list), "list_sha256": file_sha256(args.list),
              "inputs_root": args.inputs_root, "out_dir": os.path.abspath(args.out_dir),
              "sets": args.sets, "workers": args.workers, "subset": args.subset,
              "subset_seed": args.subset_seed if args.subset is not None else None,
              "check": check, "reference_tracks": args.reference_tracks,
              "environment": env, "lock": {"source": lock_source, "pins": pins,
                                           "differs": off_pin},
              "stale_folders": stale, "rows": len(rows)}
    os.makedirs(args.out_dir, exist_ok=True)
    report_path = os.path.join(args.out_dir, "build_report.json")

    def finish(code, why):
        report["seconds_total"] = round(time.time() - t_start, 1)
        report["exit"] = {"code": code, "reason": why}
        with open(report_path, "w") as f:
            json.dump(report, f, indent=1)
        sys.exit(code)

    if not args.no_verify_inputs:
        t0 = time.time()
        manifest = args.inputs_sha256 or os.path.join(os.path.dirname(os.path.abspath(args.list)),
                                                      "inputs.sha256")
        v = verify_inputs(rows, args.inputs_root, manifest, args.workers)
        bad = v["not_in_manifest"] + v["missing"] + v["sha256_mismatch"]
        if args.reference_tracks and check:
            v["reference"] = verify_reference(rows, args.reference_tracks, args.workers)
            bad += v["reference"]["bad"]
        v["seconds"] = round(time.time() - t0, 1)
        report["verify_inputs"] = v
        print(f"inputs: {v['verified']}/{v['needed']} verified"
              + (f", reference {v['reference']['checked'] - len(v['reference']['bad'])}/"
                 f"{v['reference']['checked']} entries hash to the list"
                 if "reference" in v else "")
              + f" in {v['seconds']} s" + (f"; {len(bad)} bad: {bad[:5]}" if bad else ""),
              flush=True)
        if bad:
            print("summary: input verification failed (exit 2)")
            finish(2, "input verification failed")

    t0 = time.time()
    by_video = collections.defaultdict(list)
    for r in rows:
        by_video[r["video_id"]].append(r)
    jobs = [(vid, sorted(rs, key=lambda r: (r["eval_set"], r["eval_name"])),
             args.inputs_root, args.out_dir, check)
            for vid, rs in sorted(by_video.items(),
                                  key=lambda kv: (-max(r["abs_frame"] for r in kv[1]), kv[0]))]
    init = (os.path.join(args.inputs_root, ANNOTATIONS),
            args.reference_tracks if check else None, pillow_note)
    results = []
    with Pool(args.workers, initializer=_init_worker, initargs=init) as pool:
        for i, res in enumerate(pool.imap_unordered(_build_video, jobs, chunksize=1)):
            results.extend(res)
            if (i + 1) % 100 == 0 or i + 1 == len(jobs):
                print(f"  {i + 1}/{len(jobs)} videos, {len(results)} rows", flush=True)
    results.sort(key=lambda x: (x["eval_set"], x["eval_name"]))
    counts = collections.Counter(x["status"] for x in results)
    report["build_seconds"] = round(time.time() - t0, 1)

    md = [x["metadata"] for x in results if "metadata" in x]
    tol = [x["tolerance"] for x in results if x.get("arrays") == "within_tolerance"]
    report["summary"] = {
        "exact": counts["exact"], "within_tolerance": counts["within_tolerance"],
        "mismatch": counts["mismatch"], "error": counts["error"],
        "unchecked": counts["unchecked"],
        "image_mismatch": sum(x.get("image") == "mismatch" for x in results),
        "arrays": dict(collections.Counter(x["arrays"] for x in results if "arrays" in x)),
        "within_tolerance_max_abs_diff": max((t["max_abs_diff"] for t in tol), default=None),
        "within_tolerance_max_ulps": max((t["max_ulps"] for t in tol), default=None),
        "within_tolerance_values_differing": sum(t["values_differing"] for t in tol),
        "motion_all_max_rel_err": max((m["motion_all"]["rel_err"] for m in md), default=None),
        "motion_future_max_rel_err": max((m["motion_future"]["rel_err"] for m in md),
                                         default=None),
        "metadata_mismatch": sum(not m["ok"] for m in md),
        "bucket_recomputed_differs": sum(m["bucket_recomputed"] != m["bucket_list"] for m in md),
    }
    report["examples"] = results
    s = report["summary"]
    print(f"built {len(results) - counts['error']}/{len(rows)} in {report['build_seconds']} s; "
          f"motion max rel err {s['motion_all_max_rel_err']:.2g} / "
          f"{s['motion_future_max_rel_err']:.2g}"
          if md else f"built {len(results) - counts['error']}/{len(rows)}", flush=True)
    shown = 0
    for x in results:
        if x["status"] in ("error", "mismatch") and shown < 20:
            print(f"  {x['status']} {x['eval_set']}/{x['eval_name']}: "
                  + " | ".join(x.get("messages", [])))
            shown += 1
    if tol:
        print(f"  within tolerance: {len(tol)} examples, {s['within_tolerance_values_differing']}"
              f" values, max |d| {s['within_tolerance_max_abs_diff']:.3g}, "
              f"max {s['within_tolerance_max_ulps']} ulp")
    line = (f"summary: exact {s['exact']} / within_tolerance {s['within_tolerance']} / "
            f"mismatch {s['mismatch']} / error {s['error']}"
            + (f" / unchecked {s['unchecked']}" if s["unchecked"] else ""))
    failed = s["mismatch"] + s["error"] > 0
    print(line + f"  ({round(time.time() - t_start, 1)} s, exit {1 if failed else 0})",
          flush=True)
    finish(1 if failed else 0, "mismatch or error" if failed else "ok")


if __name__ == "__main__":
    main()
