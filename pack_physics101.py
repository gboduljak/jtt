import argparse
import json
from pathlib import Path


def cmd_pack(args):
    import h5py
    import hdf5plugin
    src = Path(args.dataset_root) / args.split
    out = Path(args.out) / args.split
    (out / "query_frame-00").mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in open(src / "manifest.jsonl")]
    for row in rows:
        target = out / "query_frame-00" / f"{row['name']}.h5"
        if target.exists():
            continue
        tmp = target.with_suffix(".tmp")
        with h5py.File(src / "query_frame-00" / f"{row['name']}.h5", "r") as f, h5py.File(tmp, "w") as g:
            for key in ("video", "tracks_2d", "patch_2d_centers"):
                g.create_dataset(key, data=f[key][()], **hdf5plugin.LZ4())
        tmp.rename(target)
    (out / "manifest.jsonl").write_text((src / "manifest.jsonl").read_text())
    print(f"pack at {args.out}: {len(rows)} {args.split} files")


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("pack")
    p.add_argument("--dataset_root", required=True)
    p.add_argument("--split", default="validation")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_pack)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
