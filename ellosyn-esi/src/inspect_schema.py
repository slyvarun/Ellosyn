"""Phase 1.1: Read-only schema & physics inspection of frozen kaggle_dataset v1.0."""
import argparse
import glob
import os
import h5py
import numpy as np
import scipy.io as sio
import yaml

from physics_engine import resolve_data_root


def inspect_mat_or_h5(path):
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as f:
            out = {}
            for k in sorted(f.keys()):
                obj = f[k]
                if isinstance(obj, h5py.Dataset):
                    out[k] = (obj.shape, str(obj.dtype))
                else:
                    out[k] = (f"Group({sorted(obj.keys())})", "")
            return "hdf5(h5py)", out
    d = sio.loadmat(path)
    return "matlab(scipy.io)", {
        k: (v.shape, str(v.dtype)) if hasattr(v, "shape") else (type(v).__name__, "")
        for k, v in d.items()
        if not k.startswith("__")
    }


def main():
    parser = argparse.ArgumentParser(description="Inspect frozen dataset schema and physics.")
    parser.add_argument("--config", default="configs/default_config.yaml")
    parser.add_argument("--data-root", default=None)
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg_path = args.config if os.path.isabs(args.config) else os.path.join(base_dir, args.config)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    data_root = resolve_data_root(base_dir, cli_root=args.data_root, cfg_root=cfg["dataset"].get("root"))
    print(f"Using dataset root: {data_root}")

    for suite in ("v2", "v3_realistic"):
        sdir = os.path.join(data_root, suite)
        print(f"\n================ {suite} ================")
        for fn in ("Lead_Field.mat", "G_short_dist_mat.mat", "eLORETA_operators.mat"):
            p = os.path.join(sdir, fn)
            if os.path.exists(p):
                kind, keys = inspect_mat_or_h5(p)
                print(f"[{fn}] ({kind}) -> {keys}")

        # Inspect G_short_dist_mat cross-hemisphere & radius<=15mm edges
        with h5py.File(os.path.join(sdir, "G_short_dist_mat.mat"), "r") as fg:
            D = fg["G_short_dist_mat"][:]
            if D.shape != (2052, 2052):
                D = D.T
            cross = D[:1026, 1026:]
            cross_finite = np.isfinite(cross) & (cross <= 500.0)
            intra_edges_15 = int(((D > 0) & (D <= 15.0) & np.isfinite(D)).sum())
            print(
                f"  G_short_dist_mat: shape={D.shape}, inf_count={int(np.isinf(D).sum())}, "
                f"cross_hemi_<=500mm={int(cross_finite.sum())}, intra_edges(0<d<=15mm)={intra_edges_15}"
            )

        # Inspect file extensions present in train/val/test
        for split in ("train", "val", "test"):
            sp_files = sorted(glob.glob(os.path.join(sdir, split, "*")))
            print(f"  {split}/: {len(sp_files)} files -> {[os.path.basename(x) for x in sp_files]}")
            if sp_files:
                kind, keys = inspect_mat_or_h5(sp_files[0])
                print(f"    sample[{os.path.basename(sp_files[0])}] ({kind}): {keys}")
                if len(sp_files) > 1 and split == "test":
                    for extra in sp_files[1:]:
                        k2, keys2 = inspect_mat_or_h5(extra)
                        print(f"    extra[{os.path.basename(extra)}] ({k2}): {keys2}")

        # Check CAR mean of first EEG trial
        first_train = sorted(glob.glob(os.path.join(sdir, "train", "*.mat")))[0]
        with h5py.File(first_train, "r") as ft:
            eeg0 = ft["EEG"][:100, :]  # (100, 128)
            print(f"  train[0] EEG[:100] mean_abs_across_ch={float(np.abs(eeg0.mean(axis=1)).mean()):.4e}")


if __name__ == "__main__":
    main()
