import json
import os

import numpy as np

import safe_pickle

RAW_FPS = 30
SUBSAMPLE = 2
HORIZON = 32
NUM_POINTS = 320
MIN_POINTS = 32
CROP_PAD_FRAC = 0.5
MIN_CROP_PX = 200
MAX_ASPECT = 3.0

TRACKS_SUBDIR = "using_three_quarters_dt_animal_500_points_8_seconds_256x256"
SEG_SUBDIR = "segmentation_outputs_1000_confidence_0.4"


def paths(data_root, video_id, chunk_id):
    base = os.path.join(data_root, TRACKS_SUBDIR)
    return (os.path.join(base, "tracks", f"{video_id}_chunk_{chunk_id}_tracks.pkl"),
            os.path.join(base, "homographies", f"{video_id}_chunk_{chunk_id}_homographies.pkl"))


def load_segmentation(data_root, video_id):
    path = os.path.join(data_root, SEG_SUBDIR, f"{video_id}_segmentation.json")
    with open(path) as f:
        return json.load(f)


def decode_mask(rle):
    from pycocotools import mask as mask_utils
    rle = {"size": rle["size"], "counts": rle["counts"].encode("ascii")}
    return mask_utils.decode(rle).astype(bool)


def mask_bbox(rle):
    from pycocotools import mask as mask_utils
    rle = {"size": rle["size"], "counts": rle["counts"].encode("ascii")}
    if mask_utils.area(rle) == 0:
        return None
    x, y, w, h = mask_utils.toBbox(rle)
    return float(x), float(y), float(x + w), float(y + h)


def padded_square(box, width, height):
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    if bw <= 0 or bh <= 0 or max(bw, bh) / min(bw, bh) > MAX_ASPECT:
        return None
    pad = CROP_PAD_FRAC * max(bw, bh)
    side = max(bw, bh) + 2 * pad
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    sx0, sy0 = max(0.0, cx - side / 2), max(0.0, cy - side / 2)
    sx1, sy1 = min(float(width), cx + side / 2), min(float(height), cy + side / 2)
    w, h = sx1 - sx0, sy1 - sy0
    if w < MIN_CROP_PX or h < MIN_CROP_PX:
        return None
    return {"x": sx0, "y": sy0, "w": w, "h": h}


def apply_h(H, pts):
    ph = np.concatenate([pts, np.ones(pts.shape[:-1] + (1,))], axis=-1) @ H.T
    return ph[..., :2] / ph[..., 2:3]


def interpolate_occluded(tracks, vis):
    T, N, _ = tracks.shape
    t = np.arange(T)
    for n in range(N):
        v = vis[:, n]
        if v.all() or not v.any():
            continue
        for c in range(2):
            tracks[~v, n, c] = np.interp(t[~v], t[v], tracks[v, n, c])
    return tracks


def window_motion_stats(tracks01, vis, num_cond=4):
    vel = np.linalg.norm(np.diff(tracks01, axis=0), axis=-1) * 256.0
    pair_vis = vis[1:] & vis[:-1]
    out = {}
    for key, sl in (("motion_all", slice(0, None)), ("motion_future", slice(num_cond - 1, None))):
        m = pair_vis[sl]
        out[key] = float(vel[sl][m].mean()) if m.any() else 0.0
    return out


def enumerate_windows(data_root, video_id, chunk_id, seg, stride=8, rng=None,
                      horizon=HORIZON, subsample=SUBSAMPLE, num_points=NUM_POINTS,
                      min_points=MIN_POINTS):
    span = (horizon - 1) * subsample + 1
    tpath, hpath = paths(data_root, video_id, chunk_id)
    if not (os.path.exists(tpath) and os.path.exists(hpath)):
        return
    tr = safe_pickle.load(tpath)
    hm = safe_pickle.load(hpath)
    if hm.get("singular_matrices_ratio", 1.0) > 0:
        return
    H = hm["transform_full_res"]
    width, height = int(hm["width"]), int(hm["height"])
    f0 = int(tr["frame_range"][0])
    T_chunk = H.shape[0]
    Hinv = np.linalg.inv(H)

    for a in tr["valid_animals"]:
        trk = tr["animal_tracks"][a]
        vis = tr["animal_visibles"][a]
        in_seg = tr["animal_tracks_within_seg"][a]
        if trk.shape[1] != T_chunk:
            continue
        for s in range(0, T_chunk - span + 1, stride):
            abs_frame = f0 + s
            rle = seg.get(str(abs_frame), {}).get(str(a), {}).get("0")
            if rle is None:
                continue
            box = mask_bbox(rle)
            if box is None:
                continue
            crop = padded_square(box, width, height)
            if crop is None:
                continue
            idx = np.arange(s, s + span, subsample)
            v = vis[:, idx].T.copy()
            pts = np.transpose(trk[:, idx], (1, 0, 2)).astype(np.float64)
            M = Hinv[s][None] @ H[idx]
            stab = np.stack([apply_h(M[i], pts[i]) for i in range(len(idx))])
            if not np.isfinite(stab).all():
                continue
            keep = np.where(v[0] & in_seg[:, s])[0]
            if len(keep) < min_points:
                continue
            stab, v = stab[:, keep], v[:, keep]
            stab = interpolate_occluded(stab, v)
            norm = stab.copy()
            norm[..., 0] = (norm[..., 0] - crop["x"]) / crop["w"]
            norm[..., 1] = (norm[..., 1] - crop["y"]) / crop["h"]
            if norm.shape[1] > num_points:
                sel = np.sort((rng or np.random).choice(norm.shape[1], num_points, replace=False))
                norm, v = norm[:, sel], v[:, sel]
            if np.abs(norm).max() > 8:
                continue
            yield {
                "video_id": video_id, "chunk_id": int(chunk_id), "animal": int(a),
                "chunk_frame": int(s), "abs_frame": int(abs_frame),
                "width": width, "height": height, "crop": crop,
                "tracks": norm.astype(np.float32), "visibility": v.astype(np.float32),
                "raw_frames": (f0 + idx).astype(np.int64),
                "stabilization": M,
                **window_motion_stats(norm, v),
            }


def enumerate_all_windows(data_root, video_id, chunk_id, seg, horizon=HORIZON,
                          subsample=SUBSAMPLE, stride=8, min_chunk_frames=16):
    tpath, hpath = paths(data_root, video_id, chunk_id)
    if not (os.path.exists(tpath) and os.path.exists(hpath)):
        return
    tr = safe_pickle.load(tpath)
    hm = safe_pickle.load(hpath)
    if hm.get("singular_matrices_ratio", 1.0) > 0:
        return
    H = hm["transform_full_res"]
    width, height = int(hm["width"]), int(hm["height"])
    f0 = int(tr["frame_range"][0])
    T_chunk = H.shape[0]
    Hinv = np.linalg.inv(H)
    span = (horizon - 1) * subsample + 1
    if T_chunk >= span:
        starts = range(0, T_chunk - span + 1, stride)
    elif T_chunk >= min_chunk_frames:
        starts = [0]
    else:
        return

    for a in tr["valid_animals"]:
        if a not in tr["animal_tracks"]:
            continue
        trk = tr["animal_tracks"][a]
        vis = tr["animal_visibles"][a]
        in_seg = tr["animal_tracks_within_seg"][a]
        if trk.shape[1] != T_chunk:
            continue
        for s in starts:
            rle = seg.get(str(f0 + s), {}).get(str(a), {}).get("0")
            box = mask_bbox(rle) if rle is not None else None
            crop = padded_square(box, width, height) if box is not None else None
            if crop is None:
                continue
            idx = np.arange(s, min(s + span, T_chunk), subsample)
            v = vis[:, idx].T.copy()
            pts = np.transpose(trk[:, idx], (1, 0, 2)).astype(np.float64)
            M = Hinv[s][None] @ H[idx]
            stab = np.stack([apply_h(M[i], pts[i]) for i in range(len(idx))])
            if not np.isfinite(stab).all():
                continue
            stab = interpolate_occluded(stab, v)
            norm = stab.copy()
            norm[..., 0] = (norm[..., 0] - crop["x"]) / crop["w"]
            norm[..., 1] = (norm[..., 1] - crop["y"]) / crop["h"]
            yield {
                "video_id": video_id, "chunk_id": int(chunk_id), "animal": int(a),
                "chunk_frame": int(s), "abs_frame": int(f0 + s),
                "width": width, "height": height, "crop": crop,
                "tracks": norm.astype(np.float32), "visibility": v,
                "in_mask": in_seg[:, idx].T.copy(),
                "query_points": tr["query_points"][a].astype(np.int16),
                **window_motion_stats(norm, v),
            }
