"""
Dynamic eLORETA Solver, 64-Channel Montage Ablation Baseline, Real-Human AudVis Evaluation,
and Exact 2,052-Dipole Cortical Anatomy Extractor for Ellosyn Omni-1.
"""
import argparse
import json
import os
import tempfile
import time
import h5py
import numpy as np
import scipy.io as sio
import yaml

os.environ.setdefault("_MNE_FAKE_HOME_DIR", tempfile.gettempdir())
import mne  # noqa: E402

from evaluate import compute_emd_mm, compute_gle_mm, compute_pearson_r, set_seed
from physics_engine import PhysicsEngine, resolve_data_root


BIOSEMI128_10_20_MAP = {
    "Fp1": 92, "Fp2": 79,
    "F7": 102, "F3": 99, "Fz": 84, "F4": 67, "F8": 70,
    "T3": 119, "C3": 114, "Cz": 0, "C4": 53, "T4": 45,
    "T5": 9, "P3": 17, "Pz": 18, "P4": 35, "T6": 38,
    "O1": 15, "O2": 28,
}

LONGITUDINAL_PAIRS = [
    ("Fp1-F7", "Fp1", "F7"), ("F7-T3", "F7", "T3"), ("T3-T5", "T3", "T5"), ("T5-O1", "T5", "O1"),
    ("Fp1-F3", "Fp1", "F3"), ("F3-C3", "F3", "C3"), ("C3-P3", "C3", "P3"), ("P3-O1", "P3", "O1"),
    ("Fz-Cz", "Fz", "Cz"), ("Cz-Pz", "Cz", "Pz"),
    ("Fp2-F4", "Fp2", "F4"), ("F4-C4", "F4", "C4"), ("C4-P4", "C4", "P4"), ("P4-O2", "P4", "O2"),
    ("Fp2-F8", "Fp2", "F8"), ("F8-T4", "F8", "T4"), ("T4-T6", "T4", "T6"), ("T6-O2", "T6", "O2"),
]

CIRCUMFERENTIAL_PAIRS = [
    ("1-2 (Fp1-F7)", "Fp1", "F7"), ("2-3 (F7-T3)", "F7", "T3"),
    ("3-4 (T3-T5)", "T3", "T5"), ("4-5 (T5-O1)", "T5", "O1"),
    ("6-7 (Fp2-F8)", "Fp2", "F8"), ("7-8 (F8-T4)", "F8", "T4"),
    ("8-9 (T4-T6)", "T4", "T6"), ("9-10 (T6-O2)", "T6", "O2"),
]

LAMBDA_VALUES = {"K_0005": 0.005, "K_005": 0.05, "K_025": 0.25}


def compute_eloreta_operator(L, lam=0.05, max_iter=35, tol=1e-6):
    """Compute exact 1D fixed-orientation eLORETA inverse operator K (N_src, N_ch) float32."""
    L64 = np.asarray(L, dtype=np.float64)
    n_ch, n_src = L64.shape
    w = np.ones(n_src, dtype=np.float64)
    eye_m = np.eye(n_ch, dtype=np.float64)

    for _ in range(max_iter):
        winv = 1.0 / np.maximum(w, 1e-12)
        k_mat = (L64 * winv[None, :]) @ L64.T
        alpha = float(lam) * np.trace(k_mat) / n_ch
        inv_m = np.linalg.inv(k_mat + alpha * eye_m)
        w_new = np.sqrt(np.maximum(np.sum(L64 * (inv_m @ L64), axis=0), 1e-18))
        rel = np.linalg.norm(w_new - w) / max(np.linalg.norm(w), 1e-12)
        w = w_new
        if rel < tol:
            break

    winv = 1.0 / np.maximum(w, 1e-12)
    k_mat = (L64 * winv[None, :]) @ L64.T
    alpha = float(lam) * np.trace(k_mat) / n_ch
    inv_m = np.linalg.inv(k_mat + alpha * eye_m)
    K = (winv[:, None] * L64.T) @ inv_m
    return np.ascontiguousarray(K, dtype=np.float32)


def classify_cortical_lobe(xyz_mm):
    """Assign broad anatomical region labels from FreeSurfer RAS coordinates (mm)."""
    x, y, z = float(xyz_mm[0]), float(xyz_mm[1]), float(xyz_mm[2])
    hemi = "LH" if x < 0 else "RH"
    if abs(x) < 22.0 and z < 18.0 and -35.0 < y < 35.0:
        lobe = "Medial / Limbic"
    elif y >= 15.0:
        lobe = "Frontal"
    elif y <= -58.0:
        lobe = "Occipital"
    elif z <= 5.0 and abs(x) >= 30.0 and -55.0 < y < 25.0:
        lobe = "Temporal"
    else:
        lobe = "Parietal / Central"
    return f"{hemi} {lobe}"


def extract_cortical_anatomy(data_root, mesh_dir):
    """Build exact 2,052-vertex oct-5 cortical mesh + 128-ch sensor & montage layout."""
    s1 = sio.loadmat(os.path.join(mesh_dir, "src_1.mat"))["src_1"][0, 0]
    s2 = sio.loadmat(os.path.join(mesh_dir, "src_2.mat"))["src_2"][0, 0]

    verts_list = []
    tris_list = []
    for hemi_offset, src in ((0, s1), (1026, s2)):
        rr_mm = src["rr"].astype(np.float64) * 1000.0
        vertno = src["vertno"].ravel().astype(np.int64) - 1  # 0-based into rr
        vmap = {int(v): i + hemi_offset for i, v in enumerate(vertno)}
        verts_list.append(rr_mm[vertno])
        use_tris = src["use_tris"].astype(np.int64) - 1
        mapped_tris = np.vectorize(vmap.__getitem__)(use_tris)
        tris_list.append(mapped_tris)

    vertices_mm = np.vstack(verts_list).astype(np.float32)  # (2052, 3)
    triangles = np.vstack(tris_list).astype(np.int32)     # (4096, 3)

    # Smooth vertex normals from triangles
    normals = np.zeros_like(vertices_mm, dtype=np.float64)
    v0 = vertices_mm[triangles[:, 0]]
    v1 = vertices_mm[triangles[:, 1]]
    v2 = vertices_mm[triangles[:, 2]]
    fnorm = np.cross(v1 - v0, v2 - v0)
    for k in range(3):
        np.add.at(normals, triangles[:, k], fnorm)
    nlen = np.linalg.norm(normals, axis=1, keepdims=True).clip(min=1e-8)
    normals = (normals / nlen).astype(np.float32)

    # Center geometry around cortical centroid for clean 3D orbit controls, preserving raw RAS
    centroid_mm = vertices_mm.mean(axis=0).astype(np.float32)
    lobes = [classify_cortical_lobe(pt) for pt in vertices_mm]

    lf = sio.loadmat(os.path.join(data_root, "v2", "Lead_Field.mat"))
    sensor_xyz_mm = (lf["sensor_xyz"].astype(np.float32) * 1000.0)
    montage128 = mne.channels.make_standard_montage("biosemi128")
    ch_names = list(montage128.ch_names)

    return {
        "n_sources": 2052,
        "n_lh": 1026,
        "vertices_mm": vertices_mm,
        "normals": normals,
        "triangles": triangles,
        "centroid_mm": centroid_mm,
        "lobes": lobes,
        "sensor_xyz_mm": sensor_xyz_mm,
        "ch_names": ch_names,
        "ch64_indices": list(range(0, 128, 2)),
        "map_10_20": BIOSEMI128_10_20_MAP,
        "longitudinal_pairs": LONGITUDINAL_PAIRS,
        "circumferential_pairs": CIRCUMFERENTIAL_PAIRS,
    }


class ELORETALocalizer:
    """Dynamic eLORETA solver supporting 128-ch, 64-ch zero-shot, and multi-lambda sweeps."""

    def __init__(self, suite_dir, radius_mm=15.0):
        self.engine = PhysicsEngine(suite_dir, radius_mm=radius_mm)
        self.ch64_idx = np.arange(0, self.engine.n_ch, 2, dtype=np.int64)
        self._ops_64 = {}
        self._L64 = np.ascontiguousarray(self.engine.L[self.ch64_idx, :], dtype=np.float32)
        self._H64 = (
            np.eye(64, dtype=np.float32) - (1.0 / 64.0) * np.ones((64, 64), dtype=np.float32)
        )

    def get_operator(self, op_key="K_005", montage="128ch"):
        if montage == "64ch":
            if op_key not in self._ops_64:
                lam = LAMBDA_VALUES[op_key]
                self._ops_64[op_key] = compute_eloreta_operator(self._L64, lam=lam)
            return self._ops_64[op_key], self._L64, self._H64, self.ch64_idx
        return self.engine.operators[op_key], self.engine.L, self.engine.H_car, None

    def localize(self, eeg_128_t, op_key="K_005", montage="128ch", apply_car=True):
        """
        eeg_128_t: (128, T) float32 array.
        Returns S_hat (2052, T), forward_cos (float), power_2052 (2052,).
        """
        K, L_use, H_use, ch_idx = self.get_operator(op_key=op_key, montage=montage)
        y = np.asarray(eeg_128_t, dtype=np.float32)
        if ch_idx is not None:
            y = y[ch_idx, :]
        if apply_car:
            y = H_use @ y
        s_hat = np.ascontiguousarray(K @ y, dtype=np.float32)
        power = np.sqrt(np.mean(s_hat ** 2, axis=1) + 1e-12).astype(np.float32)

        y_rec = H_use @ (L_use @ s_hat) if apply_car else (L_use @ s_hat)
        denom = float(np.linalg.norm(y) * np.linalg.norm(y_rec))
        fwd_cos = float(np.sum(y * y_rec) / denom) if denom > 1e-12 else 0.0
        return s_hat, power, fwd_cos


def evaluate_suite_64ch(data_root, cfg):
    results = {
        "model": "eLORETA-64ch",
        "lambda": 0.05,
        "operator_key": "K_005",
        "montage": "64ch (even subset 0::2)",
        "benchmarks": [],
    }
    nt = int(cfg["dataset"]["nt"])
    gle_t = float(cfg["evaluation"]["gle_power_threshold"])
    top_k = int(cfg["evaluation"]["emd_top_k"])
    sent_mm = float(cfg["physics"]["cross_hemi_sentinel_mm"])

    for suite in ("v2", "v3_realistic"):
        scfg = cfg["dataset"][suite]
        sdir = os.path.join(data_root, scfg["dir"])
        loc = ELORETALocalizer(sdir, radius_mm=float(cfg["physics"]["graph_radius_mm"]))
        for rel_test in scfg["test_files"]:
            fpath = os.path.join(sdir, rel_test)
            t0 = time.time()
            gle_l, emd_l, r_l = [], [], []
            with h5py.File(fpath, "r") as f:
                n_trials = int(f["EEG"].shape[0]) // nt
                for i in range(n_trials):
                    s0, s1 = i * nt, (i + 1) * nt
                    eeg = f["EEG"][s0:s1, :].T.astype(np.float32)
                    src = f["source"][s0:s1, :].T.astype(np.float32)
                    s_hat, _, _ = loc.localize(eeg, op_key="K_005", montage="64ch", apply_car=True)
                    e_t = np.sum(src ** 2, axis=1)
                    e_p = np.sum(s_hat ** 2, axis=1)
                    gle_l.append(compute_gle_mm(e_t, e_p, loc.engine.dist_mat, gle_t, sent_mm))
                    emd_l.append(compute_emd_mm(e_t, e_p, loc.engine.dist_mat, top_k, sent_mm))
                    r_l.append(compute_pearson_r(src, s_hat, e_t))
            row = {
                "suite": suite,
                "split": rel_test,
                "trials": n_trials,
                "GLE_mm_mean": round(float(np.mean(gle_l)), 3),
                "GLE_mm_median": round(float(np.median(gle_l)), 3),
                "EMD_mm_mean": round(float(np.mean(emd_l)), 3),
                "Pearson_r_mean": round(float(np.mean(r_l)), 4),
                "elapsed_s": round(time.time() - t0, 2),
            }
            results["benchmarks"].append(row)
            print(f"[64ch {suite}/{rel_test}] GLE={row['GLE_mm_mean']}mm EMD={row['EMD_mm_mean']}mm r={row['Pearson_r_mean']}", flush=True)
    return results


def evaluate_real_human_audvis(data_root, mesh_dir):
    v3_dir = os.path.join(data_root, "v3_realistic")
    anat = extract_cortical_anatomy(data_root, mesh_dir)
    loc = ELORETALocalizer(v3_dir)
    fpath = os.path.join(v3_dir, "test", "real_human_audvis_evoked.mat")
    report = {"file": fpath, "conditions": {}}
    conds = ["Auditory_Left", "Auditory_Right", "Visual_Left", "Visual_Right"]

    with h5py.File(fpath, "r") as f:
        for c in conds:
            eeg = f[f"evoked_{c}_EEG"][:].T.astype(np.float32)  # (128, 100)
            for montage in ("128ch", "64ch"):
                s_hat, power, fwd_cos = loc.localize(eeg, op_key="K_005", montage=montage, apply_car=True)
                # N100 window ~90-140ms (samples 9..14 at 100 Hz assuming t=0 at start, plus full RMS peak)
                peak_idx = int(np.argmax(power))
                lh_e = float(np.sum(power[:1026] ** 2))
                rh_e = float(np.sum(power[1026:] ** 2))
                lh_frac = lh_e / max(lh_e + rh_e, 1e-12)
                report["conditions"][f"{c}_{montage}"] = {
                    "peak_dipole": peak_idx,
                    "peak_lobe": anat["lobes"][peak_idx],
                    "peak_xyz_mm": [round(float(v), 1) for v in anat["vertices_mm"][peak_idx]],
                    "lh_energy_fraction": round(lh_frac, 4),
                    "fwd_cosine": round(fwd_cos, 4),
                }
    return report


def main():
    parser = argparse.ArgumentParser(description="Run 64-ch & Real-Human eLORETA baselines.")
    parser.add_argument("--config", default="configs/default_config.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--run-baselines", action="store_true")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg_path = args.config if os.path.isabs(args.config) else os.path.join(base_dir, args.config)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    data_root = resolve_data_root(base_dir, cli_root=args.data_root, cfg_root=cfg["dataset"].get("root"))
    mesh_dir = os.path.join(
        os.path.dirname(os.path.abspath(base_dir)),
        "DSG-STGCN-main", "MATLAB", "generate_brain_data", "2052_files",
    )

    if args.run_baselines:
        res_dir = os.path.join(base_dir, "results")
        os.makedirs(res_dir, exist_ok=True)
        audvis = evaluate_real_human_audvis(data_root, mesh_dir)
        with open(os.path.join(res_dir, "eloreta_audvis_report.json"), "w", encoding="utf-8") as f:
            json.dump(audvis, f, indent=2)
        print("Saved results/eloreta_audvis_report.json")

        res64 = evaluate_suite_64ch(data_root, cfg)
        with open(os.path.join(res_dir, "baseline_eloreta_64ch.json"), "w", encoding="utf-8") as f:
            json.dump(res64, f, indent=2)
        print("Saved results/baseline_eloreta_64ch.json")


if __name__ == "__main__":
    main()
