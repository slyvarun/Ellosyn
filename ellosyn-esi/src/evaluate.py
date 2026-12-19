"""
Phase 1.3: Classical eLORETA (lambda=0.05) Baseline Evaluation for Ellosyn Omni-1.
Strictly implements .agent/skills/esi-benchmark-reporter/SKILL.md:
  - GLE_mm: Symmetric bidirectional nearest-peak geodesic distance (nodes >= 50% peak power)
  - EMD_mm: Wasserstein-1 optimal transport via scipy.optimize.linprog(method="highs") over top-80 energy nodes
  - Pearson_r: Temporal Pearson correlation at ground-truth peak vertex (100 samples)
Evaluates lazily trial-by-trial from frozen kaggle_dataset/*.mat files and saves results/baseline_eloreta.json & .csv.
"""
import argparse
import csv
import json
import os
import random
import time
import h5py
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix
import yaml

from physics_engine import PhysicsEngine, resolve_data_root


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def compute_gle_mm(e_true, e_pred, dist_mat, threshold=0.50, sentinel_mm=200.0):
    t_max = float(e_true.max())
    p_max = float(e_pred.max())
    if t_max <= 0.0 or p_max <= 0.0:
        return sentinel_mm

    a_true = np.where(e_true >= threshold * t_max)[0]
    a_pred = np.where(e_pred >= threshold * p_max)[0]
    d_sub = dist_mat[np.ix_(a_pred, a_true)].copy()
    d_sub[~np.isfinite(d_sub)] = sentinel_mm

    d_p2t = float(np.mean(np.min(d_sub, axis=1)))
    d_t2p = float(np.mean(np.min(d_sub, axis=0)))
    return 0.5 * (d_p2t + d_t2p)


def compute_emd_mm(e_true, e_pred, dist_mat, top_k=80, sentinel_mm=200.0):
    nz_t = np.where(e_true > 0.0)[0]
    nz_p = np.where(e_pred > 0.0)[0]
    if len(nz_t) == 0 or len(nz_p) == 0:
        return sentinel_mm

    if len(nz_t) > top_k:
        idx_t = nz_t[np.argpartition(e_true[nz_t], -top_k)[-top_k:]]
    else:
        idx_t = nz_t

    if len(nz_p) > top_k:
        idx_p = nz_p[np.argpartition(e_pred[nz_p], -top_k)[-top_k:]]
    else:
        idx_p = nz_p

    w_t = e_true[idx_t].astype(np.float64)
    w_p = e_pred[idx_p].astype(np.float64)
    w_t /= w_t.sum()
    w_p /= w_p.sum()

    kp, kt = len(idx_p), len(idx_t)
    if kp == 1 and kt == 1:
        d = float(dist_mat[idx_p[0], idx_t[0]])
        return d if np.isfinite(d) else sentinel_mm

    cost = dist_mat[np.ix_(idx_p, idx_t)].copy()
    cost[~np.isfinite(cost)] = sentinel_mm

    # Build sparse equality constraints for kp*kt variables (drop last redundant row)
    n_vars = kp * kt
    n_eq = kp + kt - 1
    A_eq = lil_matrix((n_eq, n_vars), dtype=np.float64)
    for i in range(kp):
        A_eq[i, i * kt : (i + 1) * kt] = 1.0
    for j in range(kt - 1):
        A_eq[kp + j, j::kt] = 1.0
    b_eq = np.concatenate([w_p, w_t[:-1]])

    res = linprog(c=cost.ravel(), A_eq=A_eq.tocsc(), b_eq=b_eq, bounds=(0.0, None), method="highs")
    if res.success:
        return float(res.fun)
    return sentinel_mm


def compute_pearson_r(s_true, s_pred, e_true):
    v_peak = int(np.argmax(e_true))
    yt = s_true[v_peak].astype(np.float64)
    yp = s_pred[v_peak].astype(np.float64)
    yt_c = yt - yt.mean()
    yp_c = yp - yp.mean()
    denom = float(np.sqrt(np.sum(yt_c ** 2) * np.sum(yp_c ** 2)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(yt_c * yp_c) / denom)


def evaluate_eloreta_file(fpath, engine, op_key="K_005", nt=100, gle_thresh=0.50, top_k=80, sentinel_mm=200.0, apply_car=True):
    gle_list, emd_list, r_list, abs_r_list = [], [], [], []
    with h5py.File(fpath, "r") as f:
        n_samples = f["EEG"].shape[0]
        n_trials = n_samples // nt
        for t in range(n_trials):
            s0, s1 = t * nt, (t + 1) * nt
            eeg_t = f["EEG"][s0:s1, :].T.astype(np.float32)      # (128, 100)
            src_t = f["source"][s0:s1, :].T.astype(np.float32)   # (2052, 100)
            pred_t = engine.apply_eloreta(eeg_t, op_key=op_key, center=apply_car)

            e_true = np.sum(src_t.astype(np.float64) ** 2, axis=1)
            e_pred = np.sum(pred_t.astype(np.float64) ** 2, axis=1)

            gle_list.append(compute_gle_mm(e_true, e_pred, engine.dist_mat, gle_thresh, sentinel_mm))
            emd_list.append(compute_emd_mm(e_true, e_pred, engine.dist_mat, top_k, sentinel_mm))
            pr = compute_pearson_r(src_t, pred_t, e_true)
            r_list.append(pr)
            abs_r_list.append(abs(pr))

    return {
        "trials": int(n_trials),
        "GLE_mm_mean": round(float(np.mean(gle_list)), 3),
        "GLE_mm_std": round(float(np.std(gle_list)), 3),
        "GLE_mm_median": round(float(np.median(gle_list)), 3),
        "EMD_mm_mean": round(float(np.mean(emd_list)), 3),
        "EMD_mm_std": round(float(np.std(emd_list)), 3),
        "EMD_mm_median": round(float(np.median(emd_list)), 3),
        "Pearson_r_mean": round(float(np.mean(r_list)), 4),
        "Pearson_r_std": round(float(np.std(r_list)), 4),
        "Abs_Pearson_r_mean": round(float(np.mean(abs_r_list)), 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate classical eLORETA baseline.")
    parser.add_argument("--config", default="configs/default_config.yaml")
    parser.add_argument("--data-root", default=None)
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg_path = args.config if os.path.isabs(args.config) else os.path.join(base_dir, args.config)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    ds_root = resolve_data_root(base_dir, cli_root=args.data_root, cfg_root=cfg["dataset"].get("root"))
    nt = int(cfg["dataset"]["nt"])
    radius_mm = float(cfg["physics"]["graph_radius_mm"])
    sentinel_mm = float(cfg["physics"]["cross_hemi_sentinel_mm"])
    apply_car = bool(cfg["physics"]["apply_car"])
    gle_thresh = float(cfg["evaluation"]["gle_power_threshold"])
    top_k = int(cfg["evaluation"]["emd_top_k"])
    op_key = cfg["evaluation"]["baseline_lambda_key"]

    t0 = time.time()
    results = {
        "model": "eLORETA",
        "lambda": 0.05,
        "operator_key": op_key,
        "seed": cfg["seed"],
        "car_applied": apply_car,
        "gle_power_threshold": gle_thresh,
        "emd_top_k": top_k,
        "cross_hemi_sentinel_mm": sentinel_mm,
        "benchmarks": [],
    }

    for suite in ("v2", "v3_realistic"):
        suite_cfg = cfg["dataset"][suite]
        eng = PhysicsEngine(os.path.join(ds_root, suite_cfg["dir"]), radius_mm=radius_mm)
        for rel_test in suite_cfg["test_files"]:
            fpath = os.path.join(ds_root, suite_cfg["dir"], rel_test)
            t_b = time.time()
            metrics = evaluate_eloreta_file(
                fpath, eng, op_key=op_key, nt=nt,
                gle_thresh=gle_thresh, top_k=top_k, sentinel_mm=sentinel_mm, apply_car=apply_car,
            )
            row = {"suite": suite, "split": rel_test, **metrics, "elapsed_s": round(time.time() - t_b, 2)}
            results["benchmarks"].append(row)
            print(
                f"[{suite}/{rel_test}] n={metrics['trials']} | "
                f"GLE={metrics['GLE_mm_mean']:.2f} mm | "
                f"EMD={metrics['EMD_mm_mean']:.2f} mm | "
                f"r={metrics['Pearson_r_mean']:.4f} ({row['elapsed_s']}s)",
                flush=True,
            )

    results["total_elapsed_s"] = round(time.time() - t0, 2)

    out_json = os.path.join(base_dir, cfg["evaluation"]["baseline_out_json"])
    out_csv = os.path.join(base_dir, cfg["evaluation"]["baseline_out_csv"])
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fj:
        json.dump(results, fj, indent=2)

    fieldnames = [
        "suite", "split", "trials",
        "GLE_mm_mean", "GLE_mm_std", "GLE_mm_median",
        "EMD_mm_mean", "EMD_mm_std", "EMD_mm_median",
        "Pearson_r_mean", "Pearson_r_std", "Abs_Pearson_r_mean", "elapsed_s",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as fc:
        w = csv.DictWriter(fc, fieldnames=fieldnames)
        w.writeheader()
        for row in results["benchmarks"]:
            w.writerow(row)

    print(f"Saved {out_json} and {out_csv} in {results['total_elapsed_s']}s")


if __name__ == "__main__":
    main()
