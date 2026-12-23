import argparse
import collections
import glob
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

NUM_COND = 4


def baseline_preds(gt, vis, pm, disp):
    T = gt.shape[0]
    last = gt[NUM_COND - 1]
    steps = (np.arange(T) - (NUM_COND - 1))[:, None, None]
    out = {
        "no_motion": np.repeat(last[None], T, 0),
        "const_vel": last[None] + steps * ((gt[NUM_COND - 1] - gt[0]) / (NUM_COND - 1))[None],
        "oracle_vel": last[None] + steps * (disp / (T - 1))[None, None],
    }
    for p in out.values():
        p[:NUM_COND] = gt[:NUM_COND]
    return out


def example_metrics(pred, gt, vis, pm, pred_vis):
    from motion_forecasting.metrics import compute_metrics_with_roundtrip, compute_mvd_distance
    m = compute_metrics_with_roundtrip(pred, gt, vis, pm, {"img_size": 256},
                                       apply_gt_roundtrip=False, use_bfloat16=False,
                                       predicted_only=True, num_point_cond=NUM_COND)
    vmd = compute_mvd_distance(pred[NUM_COND:], gt[NUM_COND:], vis[NUM_COND:],
                               None if pred_vis is None else pred_vis[NUM_COND:], pm, {})
    return m["track_ade"], m["track_fde"], m["average_pts_within_thresh"], vmd


def _stable_fd(pred, gt):
    if pred.size == 0 or pred.shape[0] < 2:
        return np.nan
    mu1, mu2 = pred.mean(0), gt.mean(0)
    s1, s2 = np.cov(pred, rowvar=False), np.cov(gt, rowvar=False)
    ev = np.linalg.eigvals(s1 @ s2).real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2)
                 - 2 * np.sqrt(np.clip(ev, 0, None)).sum())


def compute_frechet_distance_velocity(samples):
    from motion_forecasting.metrics import extract_perfect_tracks_velocity
    return _stable_fd(*extract_perfect_tracks_velocity(samples))


def compute_frechet_distance_acceleration(samples):
    from motion_forecasting.metrics import extract_perfect_tracks_acceleration
    return _stable_fd(*extract_perfect_tracks_acceleration(samples))


def distribution_metrics(samples):
    from motion_forecasting.metrics.frechet_distance import (
        compute_variance_pred_velocity, compute_variance_gt_velocity,
        compute_variance_pred_acceleration, compute_variance_gt_acceleration)
    from motion_forecasting.metrics.fvmd import compute_fvmd_tw4
    return {
        "FD(V)x1e3": 1e3 * compute_frechet_distance_velocity(samples),
        "FD(A)x1e3": 1e3 * compute_frechet_distance_acceleration(samples),
        "Var(V)x1e5": 1e5 * (compute_variance_pred_velocity(samples) or 0.0),
        "Var(A)x1e5": 1e5 * (compute_variance_pred_acceleration(samples) or 0.0),
        "GT_Var(V)x1e5": 1e5 * (compute_variance_gt_velocity(samples) or 0.0),
        "GT_Var(A)x1e5": 1e5 * (compute_variance_gt_acceleration(samples) or 0.0),
        "FVMD/1e3": compute_fvmd_tw4(samples) / 1e3,
    }


def _score_file(path):
    d = np.load(path)
    gt, vis, pm = d["gt"], d["visibility"], d["point_mask"]
    out = {"example": {}, "first_sample": {}}
    for mode in ("cond", "uncond"):
        per_k = [example_metrics(d[f"pred_{mode}"][k], gt, vis, pm, d[f"predvis_{mode}"][k])
                 for k in range(d[f"pred_{mode}"].shape[0])]
        a = np.array(per_k)
        out["example"][f"ours_{mode}"] = [a[:, 0].min(), a[:, 1].min(), a[:, 2].max(), a[:, 3].min()]
        out["example"][f"ours_{mode}_k1"] = list(a[0])
        out["first_sample"][f"ours_{mode}"] = d[f"pred_{mode}"][0]
    for name, p in baseline_preds(gt, vis, pm, d["displacement"]).items():
        out["example"][name] = list(example_metrics(p, gt, vis, pm, None))
        out["first_sample"][name] = p
    return os.path.basename(path)[:-4], out, (gt, vis, pm)


def cmd_report(args):
    from multiprocessing import Pool
    files = sorted(glob.glob(os.path.join(args.pred_dir, "*.npz")))
    with Pool(args.workers) as pool:
        scored = pool.map(_score_file, files)
    groups = collections.defaultdict(list)
    for item in scored:
        groups[item[0].split("_", 1)[0]].append(item)
        groups["combined"].append(item)
    methods = ["no_motion", "const_vel", "ours_uncond", "ours_uncond_k1",
               "oracle_vel", "ours_cond", "ours_cond_k1"]
    report = {}
    for g in [b for b in ("low", "medium", "high") if b in groups] + ["combined"]:
        items = groups[g]
        report[g] = {"n": len(items)}
        print(f"\n=== {g} (n={len(items)}) ===")
        print(f"{'method':16s} {'ADE':>7s} {'FDE':>7s} {'VMD':>6s} {'PWT%':>6s} | "
              f"{'FD(V)':>7s} {'FD(A)':>7s} {'Var(V)':>7s} {'Var(A)':>7s} {'FVMD':>8s}")
        for m in methods:
            ex = np.array([it[1]["example"][m] for it in items])
            row = {"ADE": ex[:, 0].mean(), "FDE": ex[:, 1].mean(),
                   "PWT": 100 * ex[:, 2].mean(), "VMD": ex[:, 3].mean()}
            if not m.endswith("_k1"):
                samples = [{"pred_tracks": it[1]["first_sample"][m], "gt_tracks": it[2][0],
                            "visibility": it[2][1], "point_mask": it[2][2],
                            "num_point_cond": NUM_COND, "pixel_info": {"img_size": 256}}
                           for it in items]
                row.update(distribution_metrics(samples))
            report[g][m] = {k: float(v) for k, v in row.items()}
            dist = (f"{row['FD(V)x1e3']:7.3f} {row['FD(A)x1e3']:7.3f} {row['Var(V)x1e5']:7.3f} "
                    f"{row['Var(A)x1e5']:7.3f} {row['FVMD/1e3']:8.2f}") if "FVMD/1e3" in row else ""
            print(f"{m:16s} {row['ADE']:7.3f} {row['FDE']:7.3f} {row['VMD']:6.2f} "
                  f"{row['PWT']:6.2f} | {dist}")
        r = report[g]["no_motion"]
        print(f"{'GT':16s} {'':7s} {'':7s} {'':6s} {'':6s} | {'':7s} {'':7s} "
              f"{r['GT_Var(V)x1e5']:7.3f} {r['GT_Var(A)x1e5']:7.3f}")
    with open(os.path.join(args.pred_dir, "..", os.path.basename(
            os.path.normpath(args.pred_dir)) + "_report.json"), "w") as f:
        json.dump(report, f, indent=1)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("report")
    s.add_argument("--pred_dir", required=True)
    s.add_argument("--workers", type=int, default=64)
    args = p.parse_args()
    {"report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
