import glob
import json
import os
import h5py
import numpy as np

root = r"c:\projects\startup Source localization\data\v3_realistic"
files = sorted(glob.glob(os.path.join(root, "**", "*.mat"), recursive=True))

with h5py.File(os.path.join(root, "G_short_dist_mat.mat"), "r") as fg:
    dist_mat = fg["G_short_dist_mat"][:]
    if dist_mat.shape != (2052, 2052):
        dist_mat = dist_mat.T

with h5py.File(os.path.join(root, "eLORETA_operators.mat"), "r") as fe:
    K_005 = fe["K_005"][:]
    if K_005.shape != (2052, 128):
        K_005 = K_005.T

total_bytes = 0
split_configs = {"train": set(), "val": set(), "test": set()}
train_vertices = set()
summary = {"files": [], "eloreta_baselines": {}}


def eval_eloreta(src_h5, sel_h5, centers_mat, regs):
    Nt = 100
    cos_sims, mles = [], []
    for t in range(len(regs)):
        s_true = src_h5[t * Nt : (t + 1) * Nt, :].T
        s_est = sel_h5[t * Nt : (t + 1) * Nt, :].T
        denom = (np.linalg.norm(s_true) * np.linalg.norm(s_est)) + 1e-12
        cos_sims.append(float(np.sum(s_true * s_est) / denom))
        p_est = np.sqrt(np.mean(s_est ** 2, axis=1))
        pred_peak = int(np.argmax(p_est))
        true_c = [int(c) - 1 for c in centers_mat[t, : int(regs[t])] if c > 0]
        dists = [float(dist_mat[pred_peak, c]) for c in true_c]
        finite_d = [d for d in dists if np.isfinite(d)]
        mles.append(min(finite_d) if finite_d else 150.0)
    return {
        "mean_cosine_sim": round(float(np.mean(cos_sims)), 4),
        "mean_primary_mle_mm": round(float(np.mean(mles)), 2),
        "median_primary_mle_mm": round(float(np.median(mles)), 2),
    }


for p in files:
    rel = os.path.relpath(p, root)
    sz = os.path.getsize(p)
    total_bytes += sz
    if rel in ("Lead_Field.mat", "G_short_dist_mat.mat", "eLORETA_operators.mat") or rel.endswith("real_human_audvis_evoked.mat"):
        print(f"{rel}: {sz / (1024**2):.2f} MiB")
        summary["files"].append({"path": rel.replace("\\", "/"), "size_mib": round(sz / (1024**2), 2)})
        continue

    with h5py.File(p, "r") as f:
        regs = f["trial_regions"][:].ravel()
        centers = f["trial_centers"][:]
        anat = f["trial_anatomy"][:].ravel()
        hw = f["trial_hw_fault"][:].ravel()
        ipsi = f["trial_is_ipsi"][:].ravel()
        has_sel = "S_eloreta" in f
        assert not np.isnan(f["EEG"][:200, :]).any()
        assert not np.isnan(f["source"][:200, :]).any()

        split = rel.split(os.sep)[0]
        for row, r in zip(centers, regs):
            tup = tuple(int(x) for x in sorted(row[: int(r)]) if x > 0)
            split_configs[split].add((int(r), tup))
            if split == "train":
                train_vertices.update(tup)

        anat_counts = {int(k): int((anat == k).sum()) for k in np.unique(anat)}
        info = {
            "path": rel.replace("\\", "/"),
            "size_mib": round(sz / (1024**2), 2),
            "trials": int(len(regs)),
            "anatomy_counts": anat_counts,
            "ipsi_trials": int(ipsi.sum()),
            "hw_fault_trials": int((hw > 0).sum()),
            "has_S_eloreta": bool(has_sel),
        }
        print(
            f"{rel}: {info['size_mib']:.2f} MiB | trials={info['trials']} | "
            f"anat(0=fs,1=pert,2=sampleMRI)={anat_counts} | hw_faults={info['hw_fault_trials']} | S_eloreta={has_sel}"
        )
        if split == "test" and has_sel:
            base = eval_eloreta(f["source"], f["S_eloreta"], centers, regs)
            info["eloreta_baseline"] = base
            summary["eloreta_baselines"][rel.replace("\\", "/")] = base
            print(f"   -> eLORETA baseline: {base}")
        summary["files"].append(info)

tv = split_configs["train"] & split_configs["val"]
tt = split_configs["train"] & split_configs["test"]
vt = split_configs["val"] & split_configs["test"]
summary["total_gib"] = round(total_bytes / (1024**3), 3)
summary["train_center_vertices_covered"] = len(train_vertices)
summary["cross_split_overlaps"] = {"train_val": len(tv), "train_test": len(tt), "val_test": len(vt)}
with open(os.path.join(root, "dataset_info.json"), "w", encoding="utf-8") as fp:
    json.dump(summary, fp, indent=2)

print(f"\nTOTAL V3 REALISTIC SIZE: {total_bytes / (1024**3):.3f} GiB ({len(files)} files)")
print(f"Train cortical center vertices covered: {len(train_vertices)} / 2052")
print(f"Cross-split overlaps -> train&val={len(tv)}, train&test={len(tt)}, val&test={len(vt)}")
