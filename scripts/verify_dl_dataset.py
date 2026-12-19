import glob
import json
import os
import h5py
import numpy as np
import scipy.io as sio

root = r"c:\projects\startup Source localization\data"
files = sorted(glob.glob(os.path.join(root, "**", "*.mat"), recursive=True))
total_bytes = 0
split_configs = {"train": set(), "val": set(), "test": set()}
train_vertices = set()
summary = {"files": [], "splits": {}}

for p in files:
    rel = os.path.relpath(p, root)
    sz = os.path.getsize(p)
    total_bytes += sz
    if rel == "Lead_Field.mat":
        d = sio.loadmat(p)
        L = d["L"]
        assert not np.isnan(L).any()
        print(f"{rel}: {sz / (1024**2):.2f} MiB | L={L.shape} {L.dtype}")
        summary["files"].append({"path": rel.replace("\\", "/"), "bytes": sz, "L_shape": list(L.shape)})
        continue
    if rel == "G_short_dist_mat.mat":
        with h5py.File(p, "r") as f:
            gs = f["G_short_dist_mat"].shape
            print(f"{rel}: {sz / (1024**2):.2f} MiB | keys={sorted(f.keys())} | G_short_dist_mat={gs}")
            summary["files"].append({"path": rel.replace("\\", "/"), "bytes": sz, "keys": sorted(f.keys())})
        continue

    with h5py.File(p, "r") as f:
        eeg_s = f["EEG"].shape
        src_s = f["source"].shape
        centers = f["trial_centers"][:]
        # h5py stores MATLAB (trials, 4) transposed as (4, trials)
        if centers.shape[0] == 4 and centers.shape[1] != 4:
            centers = centers.T
        regs = f["trial_regions"][:].ravel()
        nbs = f["trial_neighbors"][:].ravel()
        snrs = f["trial_snr_sensor"][:].ravel()
        snr_src = f["trial_snr_source"][:].ravel()
        e0 = f["EEG"][:200, :]
        s0 = f["source"][:200, :]
        assert not np.isnan(e0).any() and not np.isnan(s0).any(), f"NaN in {rel}"

        split = rel.split(os.sep)[0]
        for row, r in zip(centers, regs):
            tup = tuple(int(x) for x in sorted(row[: int(r)]) if x > 0)
            split_configs[split].add((int(r), tup))
            if split == "train":
                train_vertices.update(tup)

        info = {
            "path": rel.replace("\\", "/"),
            "bytes": sz,
            "size_mib": round(sz / (1024**2), 2),
            "h5_eeg_shape": list(eeg_s),
            "h5_source_shape": list(src_s),
            "trials": int(len(regs)),
            "regions": [int(x) for x in np.unique(regs)],
            "neighbors": [int(x) for x in np.unique(nbs)],
            "snr_sensor_db": [int(x) for x in np.unique(snrs)],
            "snr_source_db": [int(x) for x in np.unique(snr_src)],
        }
        summary["files"].append(info)
        print(
            f"{rel}: {info['size_mib']:.2f} MiB | EEG(h5)={eeg_s} source(h5)={src_s} | "
            f"trials={info['trials']} | r={info['regions']} nb={info['neighbors']} snr={info['snr_sensor_db']}"
        )

tv_overlap = split_configs["train"] & split_configs["val"]
tt_overlap = split_configs["train"] & split_configs["test"]
vt_overlap = split_configs["val"] & split_configs["test"]

summary["total_bytes"] = total_bytes
summary["total_gib"] = round(total_bytes / (1024**3), 3)
summary["train_center_vertices_covered"] = len(train_vertices)
summary["cross_split_overlaps"] = {
    "train_val": len(tv_overlap),
    "train_test": len(tt_overlap),
    "val_test": len(vt_overlap),
}
summary["unique_configs"] = {k: len(v) for k, v in split_configs.items()}

with open(os.path.join(root, "dataset_info.json"), "w", encoding="utf-8") as fp:
    json.dump(summary, fp, indent=2)

print(f"TOTAL SIZE: {total_bytes / (1024**3):.3f} GiB ({len(files)} .mat files)")
print(f"Unique spatial configs -> train={len(split_configs['train'])}, val={len(split_configs['val'])}, test={len(split_configs['test'])}")
print(f"Train cortical center vertices covered: {len(train_vertices)} / 2052")
print(f"Cross-split overlaps -> train&val={len(tv_overlap)}, train&test={len(tt_overlap)}, val&test={len(vt_overlap)}")
