import glob
import json
import os
import h5py
import numpy as np
import scipy.io as sio

root = r"c:\projects\startup Source localization\data\v2"
files = sorted(glob.glob(os.path.join(root, "**", "*.mat"), recursive=True))

with h5py.File(os.path.join(root, "G_short_dist_mat.mat"), "r") as fg:
    dist_mat = fg["G_short_dist_mat"][:]
    if dist_mat.shape != (2052, 2052):
        dist_mat = dist_mat.T

with h5py.File(os.path.join(root, "eLORETA_operators.mat"), "r") as fe:
    K_005 = fe["K_005"][:]
    if K_005.shape != (2052, 128):
        K_005 = K_005.T

lf = sio.loadmat(os.path.join(root, "Lead_Field.mat"))
L = lf["L"]

total_bytes = 0
split_configs = {"train": set(), "val": set(), "test": set()}
train_vertices = set()
summary = {"files": [], "eloreta_baselines": {}}


def eval_eloreta_baseline(eeg_h5, src_h5, sel_h5, centers_mat, regs):
    """Evaluate standalone eLORETA (lambda=0.05) across all trials in a test set."""
    n_trials = len(regs)
    Nt = 100
    cos_sims = []
    mles_mm = []
    for t in range(n_trials):
        s_true = src_h5[t * Nt : (t + 1) * Nt, :].T   # (2052, 100)
        s_est  = sel_h5[t * Nt : (t + 1) * Nt, :].T   # (2052, 100)
        # Trial-level spatial power profile (RMS over time)
        p_true = np.sqrt(np.mean(s_true ** 2, axis=1))
        p_est  = np.sqrt(np.mean(s_est ** 2, axis=1))

        denom = (np.linalg.norm(s_true) * np.linalg.norm(s_est)) + 1e-12
        cos_sims.append(float(np.sum(s_true * s_est) / denom))

        # Primary localization error: geodesic distance from predicted peak to nearest true center
        pred_peak = int(np.argmax(p_est))
        true_c = [int(c) - 1 for c in centers_mat[t, : int(regs[t])] if c > 0]
        dists = [float(dist_mat[pred_peak, c]) for c in true_c]
        finite_d = [d for d in dists if np.isfinite(d)]
        mles_mm.append(min(finite_d) if finite_d else 150.0)
    return {
        "mean_cosine_sim": round(float(np.mean(cos_sims)), 4),
        "mean_primary_mle_mm": round(float(np.mean(mles_mm)), 2),
        "median_primary_mle_mm": round(float(np.median(mles_mm)), 2),
    }


for p in files:
    rel = os.path.relpath(p, root)
    sz = os.path.getsize(p)
    total_bytes += sz
    if rel in ("Lead_Field.mat", "G_short_dist_mat.mat", "eLORETA_operators.mat"):
        print(f"{rel}: {sz / (1024**2):.2f} MiB")
        summary["files"].append({"path": rel.replace("\\", "/"), "size_mib": round(sz / (1024**2), 2)})
        continue

    with h5py.File(p, "r") as f:
        eeg_s = f["EEG"].shape
        src_s = f["source"].shape
        has_sel = "S_eloreta" in f
        centers = f["trial_centers"][:]
        if centers.shape[0] == 4 and centers.shape[1] != 4:
            centers = centers.T
        regs = f["trial_regions"][:].ravel()
        wfs = f["trial_waveform"][:].ravel()
        ipsi = f["trial_is_ipsi"][:].ravel()
        lf_id = f["trial_leadfield_id"][:].ravel()
        art = f["trial_has_artifact"][:].ravel()
        snrs = f["trial_snr_sensor"][:].ravel()

        assert not np.isnan(f["EEG"][:200, :]).any()
        assert not np.isnan(f["source"][:200, :]).any()

        split = rel.split(os.sep)[0]
        for row, r in zip(centers, regs):
            tup = tuple(int(x) for x in sorted(row[: int(r)]) if x > 0)
            split_configs[split].add((int(r), tup))
            if split == "train":
                train_vertices.update(tup)

        info = {
            "path": rel.replace("\\", "/"),
            "size_mib": round(sz / (1024**2), 2),
            "h5_eeg_shape": list(eeg_s),
            "h5_source_shape": list(src_s),
            "has_S_eloreta": bool(has_sel),
            "trials": int(len(regs)),
            "ipsi_trials": int(ipsi.sum()),
            "pert_leadfield_trials": int((lf_id > 0).sum()),
            "artifact_trials": int(art.sum()),
            "waveforms": {int(k): int((wfs == k).sum()) for k in np.unique(wfs)},
            "snr_sensor_db": [int(x) for x in np.unique(snrs)],
        }
        print(
            f"{rel}: {info['size_mib']:.2f} MiB | trials={info['trials']} | has_S_eloreta={has_sel} | "
            f"ipsi={info['ipsi_trials']} | pert_L={info['pert_leadfield_trials']} | art={info['artifact_trials']} | wf={info['waveforms']}"
        )

        if split == "test" and has_sel:
            # Verify S_eloreta matches K_005 @ EEG
            e_check = f["EEG"][:100, :].T
            sel_check = f["S_eloreta"][:100, :].T
            max_diff = float(np.max(np.abs(sel_check - (K_005 @ e_check))))
            assert max_diff < 1e-3, f"S_eloreta mismatch {max_diff} in {rel}"
            base_metrics = eval_eloreta_baseline(f["EEG"], f["source"], f["S_eloreta"], centers, regs)
            info["eloreta_baseline"] = base_metrics
            summary["eloreta_baselines"][rel.replace("\\", "/")] = base_metrics
            print(f"   -> eLORETA baseline: {base_metrics} (operator diff={max_diff:.2e})")

        summary["files"].append(info)

tv_overlap = split_configs["train"] & split_configs["val"]
tt_overlap = split_configs["train"] & split_configs["test"]
vt_overlap = split_configs["val"] & split_configs["test"]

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

print(f"\nTOTAL V2 SIZE: {total_bytes / (1024**3):.3f} GiB ({len(files)} .mat files)")
print(f"Unique spatial configs -> train={len(split_configs['train'])}, val={len(split_configs['val'])}, test={len(split_configs['test'])}")
print(f"Train cortical center vertices covered: {len(train_vertices)} / 2052")
print(f"Cross-split overlaps -> train&val={len(tv_overlap)}, train&test={len(tt_overlap)}, val&test={len(vt_overlap)}")
