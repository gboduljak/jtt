import argparse
import collections
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mammalmotion as mm  # noqa: E402

INPUTS = os.environ.get("MAMMALMOTION_INPUTS", "")
DATA_ROOT = os.path.join(INPUTS, "mammalnet_data")
VIDEO_DIR = os.path.join(INPUTS, "mammalnet_videos", "full_videos")
ANNOTATIONS = os.path.join(INPUTS, "mammalnet_videos", "annotation", "annotation", "detection_annotations.json")
SPLIT_NAMES = {"train": "training", "validation": "validation", "test": "testing"}
IMG = 256


def patch_2d_centers(grid=16):
    c = (np.arange(grid, dtype=np.float32) + 0.5) / grid * 2 - 1
    yy, xx = np.meshgrid(c, c, indexing="ij")
    return np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float32)


PATCH_CENTERS = patch_2d_centers()


def _box(crop):
    x0, y0 = int(round(crop["x"])), int(round(crop["y"]))
    return x0, y0, int(round(crop["x"] + crop["w"])), int(round(crop["y"] + crop["h"]))


def crop_image(frame, crop):
    from PIL import Image
    x0, y0, x1, y1 = _box(crop)
    return np.asarray(Image.fromarray(frame[y0:y1, x0:x1]).resize((IMG, IMG), Image.BILINEAR))


def crop_labels(labels, crop):
    import cv2
    x0, y0, x1, y1 = _box(crop)
    return cv2.resize(labels[y0:y1, x0:x1], (IMG, IMG), interpolation=cv2.INTER_NEAREST)


def instance_map(seg_frame, height, width):
    labels = np.zeros((height, width), np.uint8)
    for a, v in sorted(seg_frame.items(), key=lambda kv: int(kv[0])):
        m = mm.decode_mask(v["0"])
        if m.shape == labels.shape:
            labels[m] = min(int(a) + 1, 255)
    return labels


def write_h5(path, sample):
    import h5py
    import hdf5plugin
    tmp = path + ".tmp"
    with h5py.File(tmp, "w") as f:
        for key in ("video", "tracks_2d", "occluded", "in_mask", "query_points",
                    "segmentation", "patch_2d_centers"):
            f.create_dataset(key, data=sample[key], **hdf5plugin.LZ4())
        f.create_dataset("video_name", data=np.array([sample["video_name"]], dtype=object),
                         dtype=h5py.string_dtype(), **hdf5plugin.LZ4())
    os.replace(tmp, path)


def sample_name(w):
    return f"{w['video_id']}_c{w['chunk_id']}_a{w['animal']}_f{w['chunk_frame']}"


def write_sample(w, image, labels, out_dir, info):
    name = sample_name(w)
    vis = w["visibility"]
    write_h5(os.path.join(out_dir, name + ".h5"), {
        "video": image[None].astype(np.uint8),
        "tracks_2d": np.transpose(w["tracks"] * IMG, (1, 0, 2)).astype(np.float32),
        "occluded": np.transpose(~vis, (1, 0)),
        "in_mask": np.transpose(w["in_mask"], (1, 0)),
        "query_points": w["query_points"],
        "segmentation": labels[None, :, :, None],
        "patch_2d_centers": PATCH_CENTERS,
        "video_name": name,
    })
    return {
        "name": name, "video_id": w["video_id"], "chunk_id": w["chunk_id"],
        "animal": w["animal"], "instance_id": w["animal"] + 1,
        "chunk_frame": w["chunk_frame"], "abs_frame": w["abs_frame"],
        "num_steps": int(vis.shape[0]), "num_points": int(vis.shape[1]),
        "num_valid_t0": int((vis[0] & w["in_mask"][0]).sum()),
        "num_visible_t0": int(vis[0].sum()),
        "occluded_frac": float(1 - vis.mean()),
        "crop": w["crop"], "width": w["width"], "height": w["height"],
        "motion_all": w["motion_all"], "motion_future": w["motion_future"],
        **info,
    }


def process_video(job):
    import av
    video_id, chunks, info, out_dir, video_dir, overwrite = job
    path = os.path.join(video_dir, f"{video_id}.mp4")
    if not os.path.exists(path):
        return video_id, [], "missing video"
    try:
        seg = mm.load_segmentation(DATA_ROOT, video_id)
    except FileNotFoundError:
        return video_id, [], "missing segmentation"
    needed = collections.defaultdict(list)
    for chunk_id in chunks:
        for w in mm.enumerate_all_windows(DATA_ROOT, video_id, chunk_id, seg):
            if overwrite or not os.path.exists(os.path.join(out_dir, sample_name(w) + ".h5")):
                needed[w["abs_frame"]].append(w)
    if not needed:
        return video_id, [], "ok"
    rows, status, last = [], "ok", max(needed)
    try:
        with av.open(path) as c:
            stream = c.streams.video[0]
            stream.thread_type = "AUTO"
            for i, fr in enumerate(c.decode(stream)):
                if i > last:
                    break
                ws = needed.pop(i, None)
                if not ws:
                    continue
                img = fr.to_ndarray(format="rgb24")
                if img.shape[:2] != (ws[0]["height"], ws[0]["width"]):
                    status = f"resolution mismatch {img.shape[:2]}"
                    continue
                labels = instance_map(seg.get(str(i), {}), *img.shape[:2])
                for w in ws:
                    rows.append(write_sample(w, crop_image(img, w["crop"]),
                                             crop_labels(labels, w["crop"]), out_dir, info))
    except Exception as e:
        status = f"decode error: {e!r}"[:200]
    if needed and status == "ok":
        status = f"video ended early, {sum(map(len, needed.values()))} windows unwritten"
    return video_id, rows, status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=list(SPLIT_NAMES))
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--video_dir", default=VIDEO_DIR)
    ap.add_argument("--ids", default=None, help="restrict to video ids listed in this file")
    ap.add_argument("--max_videos", type=int, default=None)
    ap.add_argument("--workers", type=int, default=128)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if not INPUTS:
        ap.error("set MAMMALMOTION_INPUTS to the folder holding mammalnet_data/ and mammalnet_videos/")

    ann = json.load(open(ANNOTATIONS))
    ids = set(open(args.ids).read().split()) if args.ids else None
    tracks_dir = os.path.join(DATA_ROOT, mm.TRACKS_SUBDIR, "tracks")
    by_video = collections.defaultdict(list)
    for f in os.listdir(tracks_dir):
        if not f.endswith("_tracks.pkl"):
            continue
        vid = f[:11]
        chunk = int(f[len(vid) + len("_chunk_"):-len("_tracks.pkl")])
        if (vid in ann and ann[vid]["subset"] == SPLIT_NAMES[args.split]
                and (ids is None or vid in ids)):
            by_video[vid].append(chunk)
    out_dir = os.path.join(args.out_root, args.split, "query_frame-00")
    os.makedirs(out_dir, exist_ok=True)
    jobs = []
    for vid in sorted(by_video)[:args.max_videos]:
        tax = ann[vid]["taxnomy"][0]
        info = {"genus": tax["genus"], "family": tax["family"], "order": tax["order"],
                "keyword": tax.get("keyword"), "subset": ann[vid]["subset"]}
        jobs.append((vid, sorted(by_video[vid]), info, out_dir, args.video_dir, args.overwrite))
    jobs.sort(key=lambda j: -len(j[1]))
    print(f"{args.split}: {len(jobs)} videos, {sum(len(j[1]) for j in jobs)} chunks", flush=True)
    manifest = os.path.join(args.out_root, args.split, "manifest.jsonl")
    n, statuses, t0 = 0, collections.Counter(), time.time()
    with Pool(args.workers, maxtasksperchild=10) as pool, open(manifest, "a") as mf:
        for i, (vid, rows, status) in enumerate(pool.imap_unordered(process_video, jobs)):
            for r in rows:
                mf.write(json.dumps(r) + "\n")
            mf.flush()
            n += len(rows)
            statuses["ok" if status == "ok" else status.split(" ")[0]] += 1
            if status != "ok":
                print(f"  {vid}: {status}", flush=True)
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(jobs)} videos, {n} samples, "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
    with open(os.path.join(args.out_root, f"build_args_{args.split}.json"), "w") as f:
        json.dump(vars(args), f, indent=1)
    print(f"done: {n} new samples in {(time.time() - t0) / 60:.1f} min, "
          f"video status {dict(statuses)}")


if __name__ == "__main__":
    main()
