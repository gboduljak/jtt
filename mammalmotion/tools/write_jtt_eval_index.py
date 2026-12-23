import argparse
import collections
import hashlib
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.dont_write_bytecode = True

FIELDS = ("eval_name", "bucket", "jtt_split", "jtt_name", "point_indices", "genus",
          "motion_all")


def index_rows(list_path, sets):
    with open(list_path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    out = collections.OrderedDict((s, []) for s in (sets or []))
    for r in rows:
        if sets and r["eval_set"] not in sets:
            continue
        out.setdefault(r["eval_set"], []).append({k: r[k] for k in FIELDS})
    return out


def _check_row(args):
    import h5py
    import hdf5plugin  # noqa: F401
    new, old, jtt_root, mf_dir = args
    res = {"eval_name": new["eval_name"]}
    path = os.path.join(jtt_root, new["jtt_split"], "query_frame-00", new["jtt_name"] + ".h5")
    with h5py.File(path, "r") as f:
        arrays = {k: f[k][()] for k in ("tracks_2d", "occluded", "in_mask", "query_points")}
    a = np.asarray(new["point_indices"], dtype=np.int64)
    res["num_rows_in_export"] = int(arrays["tracks_2d"].shape[0])
    if old is not None:
        res["metadata_equal"] = all(old[k] == new[k] for k in FIELDS if k != "point_indices")
        b = np.asarray(old["point_indices"], dtype=np.int64)
        res["indices_equal"] = bool(np.array_equal(a, b))
        res["positions_differing"] = int(np.sum(a != b)) if len(a) == len(b) else None
        same = len(a) == len(b)
        for k in ("tracks_2d", "occluded", "in_mask", "query_points"):
            eq = same and bool(np.array_equal(arrays[k][a], arrays[k][b]))
            res[f"{k}_equal"] = eq
        res["data_equal"] = all(res[f"{k}_equal"] for k in ("tracks_2d", "occluded", "in_mask"))
    if mf_dir is not None:
        d = os.path.join(mf_dir, new["eval_name"])
        z = np.load(os.path.join(d, "tracks.npz"))
        t = np.transpose(arrays["tracks_2d"][a] / 256.0, (1, 0, 2)).astype(np.float32)
        res["mf_tracks_equal"] = bool(np.array_equal(t, z["tracks"]))
        vis = (~arrays["occluded"][a]).T.astype(np.float32)
        res["mf_visibility_equal"] = bool(np.array_equal(vis, z["visibility"]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True, help="eval_windows_v1.jsonl")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--jtt_root", required=True)
    ap.add_argument("--old_index_dir", default=None,
                    help="earlier index to compare with (<dir>/<set>.jsonl)")
    ap.add_argument("--mf_examples", default=None,
                    help="motion-forecasting example root (<root>/<set>/<eval_name>/tracks.npz)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    sets = index_rows(args.list, args.sets)
    os.makedirs(args.out_dir, exist_ok=True)
    report = {"list": os.path.abspath(args.list), "out_dir": os.path.abspath(args.out_dir),
              "sets": {}}
    failed = False
    for name, rows in sets.items():
        path = os.path.join(args.out_dir, f"{name}.jsonl")
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        info = {"rows": len(rows), "file": path, "sha256": digest}
        print(f"{name}: {len(rows)} rows -> {path}", flush=True)
        if not rows:
            print("  (no rows in the list for this set; nothing to check)", flush=True)
        elif args.old_index_dir or args.mf_examples:
            old_rows = None
            if args.old_index_dir:
                with open(os.path.join(args.old_index_dir, f"{name}.jsonl")) as f:
                    old_rows = [json.loads(line) for line in f if line.strip()]
                info["same_order"] = [o["eval_name"] for o in old_rows] == \
                    [r["eval_name"] for r in rows]
                failed |= not info["same_order"]
                old_by_name = {o["eval_name"]: o for o in old_rows}
            mf = os.path.join(args.mf_examples, name) if args.mf_examples else None
            jobs = [(r, old_by_name.get(r["eval_name"]) if old_rows is not None else None,
                     args.jtt_root, mf) for r in rows]
            with Pool(args.workers) as pool:
                res = list(pool.map(_check_row, jobs, chunksize=8))
            keys = [k for k in res[0] if isinstance(res[0][k], bool)]
            info["counts"] = {k: sum(bool(x[k]) for x in res) for k in keys}
            if old_rows is not None:
                info["rows_with_different_indices"] = sum(not x["indices_equal"] for x in res)
                info["positions_differing"] = sum(x["positions_differing"] or 0 for x in res)
                info["rows_with_different_data"] = [x["eval_name"] for x in res
                                                    if not x["data_equal"]
                                                    or not x["metadata_equal"]]
                info["rows_with_different_query_points"] = [
                    x["eval_name"] for x in res if not x["query_points_equal"]]
                failed |= bool(info["rows_with_different_data"])
            if mf is not None:
                info["rows_not_matching_mf"] = [x["eval_name"] for x in res
                                                if not (x["mf_tracks_equal"]
                                                        and x["mf_visibility_equal"])]
                failed |= bool(info["rows_not_matching_mf"])
            print(f"  checks: {info['counts']}", flush=True)
        report["sets"][name] = info
    report["exit"] = "failed" if failed else "ok"
    if args.report:
        with open(args.report, "w") as f:
            json.dump(report, f, indent=1)
    print(report["exit"])
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
