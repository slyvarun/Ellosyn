"""
Phase 3 Evaluation Script for OmniNet-ESI (Ellosyn Omni-1).
Executes strictly in accordance with .agent/skills/esi-benchmark-reporter/SKILL.md,
esi-physics-integrity/SKILL.md, and mne-real-data-validation/SKILL.md:
  3.1 Full 128-ch benchmark evaluation vs results/baseline_eloreta.json -> results/ieee_main_table.csv & .json
  3.2 Zero-shot 64-ch montage ablation (ch64 = 0::2, recomputed K_64 via set_operators) -> results/ablation_64ch.json
  3.3 Real-human validation on real_human_audvis_evoked.mat (N100 & full RMS) -> results/real_human_audvis_report.json
"""
import argparse
import csv
import json
import os
import struct
import tempfile
import time
import h5py
import numpy as np
import torch
import yaml

os.environ.setdefault("_MNE_FAKE_HOME_DIR", tempfile.gettempdir())
import mne  # noqa: E402
from mne.source_space._source_space import _check_spacing  # noqa: E402
from mne.surface import (  # noqa: E402
    _compute_nearest,
    _get_surf_neighbors,
    _normalize_vectors,
    complete_surface_info,
)

from eloreta import LAMBDA_VALUES, classify_cortical_lobe, compute_eloreta_operator
from evaluate import compute_emd_mm, compute_gle_mm, compute_pearson_r, set_seed
from model import OmniNetESI
from physics_engine import PhysicsEngine, resolve_data_root
from train import build_normalized_adjacency


def load_omninet(ckpt_path, engine, device):
    adj_norm = build_normalized_adjacency(engine)
    model = OmniNetESI(
        K_low=engine.operators["K_0005"],
        K_mid=engine.operators["K_005"],
        K_high=engine.operators["K_025"],
        L=engine.L,
        adj_norm=adj_norm,
        n_lh=engine.n_lh,
        hidden_dim=24,
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    # Load model weights while keeping the suite's physics operators via set_operators
    model.load_state_dict(state, strict=True)
    model.set_operators(
        engine.operators["K_0005"],
        engine.operators["K_005"],
        engine.operators["K_025"],
        engine.L,
    )
    model.eval()
    return model, ckpt


def evaluate_model_file(
    fpath,
    model,
    dist_mat,
    device,
    ch_indices=None,
    nt=100,
    batch_size=16,
    gle_thresh=0.50,
    top_k=80,
    sentinel_mm=200.0,
):
    gle_list, emd_list, r_list, abs_r_list, cos_list = [], [], [], [], []
    with h5py.File(fpath, "r") as f:
        n_samples = int(f["EEG"].shape[0])
        n_trials = n_samples // nt

        for b0 in range(0, n_trials, batch_size):
            b1 = min(b0 + batch_size, n_trials)
            s0, s1 = b0 * nt, b1 * nt
            eeg_raw = f["EEG"][s0:s1, :].astype(np.float32)  # ((b1-b0)*nt, 128)
            src_raw = f["source"][s0:s1, :].astype(np.float32)  # ((b1-b0)*nt, 2052)

            nb = b1 - b0
            eeg_b = np.transpose(eeg_raw.reshape(nb, nt, 128), (0, 2, 1))
            src_b = np.transpose(src_raw.reshape(nb, nt, 2052), (0, 2, 1))
            if ch_indices is not None:
                eeg_b = eeg_b[:, ch_indices, :]
            eeg_t = torch.from_numpy(np.ascontiguousarray(eeg_b)).to(device)

            with torch.no_grad():
                pred_b = model(eeg_t).cpu().numpy().astype(np.float32)

            for i in range(nb):
                s_true = src_b[i]
                s_pred = pred_b[i]
                e_true = np.sum(s_true.astype(np.float64) ** 2, axis=1)
                e_pred = np.sum(s_pred.astype(np.float64) ** 2, axis=1)

                gle_list.append(compute_gle_mm(e_true, e_pred, dist_mat, gle_thresh, sentinel_mm))
                emd_list.append(compute_emd_mm(e_true, e_pred, dist_mat, top_k, sentinel_mm))
                pr = compute_pearson_r(s_true, s_pred, e_true)
                r_list.append(pr)
                abs_r_list.append(abs(pr))

                denom = float(np.linalg.norm(e_true) * np.linalg.norm(e_pred))
                cos_list.append(float(np.sum(e_true * e_pred) / denom) if denom > 1e-12 else 0.0)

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
        "Spatial_cos_mean": round(float(np.mean(cos_list)), 4),
    }


def _read_fs_surf(path):
    with open(path, "rb") as f:
        magic = int.from_bytes(f.read(3), "big")
        assert magic == 16777214, f"Unexpected FreeSurfer surface magic: {magic}"
        for _ in range(2):
            while f.read(1) != b"\n":
                pass
        nv, nf = struct.unpack(">2i", f.read(8))
        rr = np.frombuffer(f.read(nv * 3 * 4), dtype=">f4").reshape(nv, 3).astype(np.float64)
        tris = np.frombuffer(f.read(nf * 3 * 4), dtype=">i4").reshape(nf, 3).astype(np.int32)
        return {"rr": rr, "tris": tris, "np": nv, "ntri": nf}


def _read_fs_annot(path):
    with open(path, "rb") as f:
        n_verts = struct.unpack(">i", f.read(4))[0]
        vno_labels = np.frombuffer(f.read(n_verts * 2 * 4), dtype=">i4").reshape(n_verts, 2)
        vnos = vno_labels[:, 0]
        label_ids = vno_labels[:, 1]
        tag = struct.unpack(">i", f.read(4))[0]
        assert tag == 1
        ctab_ver = struct.unpack(">i", f.read(4))[0]
        assert ctab_ver < 0
        max_struc = struct.unpack(">i", f.read(4))[0]
        orig_len = struct.unpack(">i", f.read(4))[0]
        f.read(orig_len)
        num_entries = struct.unpack(">i", f.read(4))[0]
        id_to_name = {}
        for _ in range(num_entries):
            idx = struct.unpack(">i", f.read(4))[0]
            name_len = struct.unpack(">i", f.read(4))[0]
            name = f.read(name_len).rstrip(b"\x00").decode("utf-8", errors="replace")
            r, g, b, flag = struct.unpack(">4i", f.read(16))
            rgb_id = r + (g << 8) + (b << 16) + (flag << 24)
            id_to_name[rgb_id] = name
    out = ["unknown"] * n_verts
    for v, lid in zip(vnos, label_ids):
        if 0 <= v < n_verts:
            out[int(v)] = id_to_name.get(int(lid), "unknown")
    return out


def build_fsaverage_oct5_anatomy():
    """Map 2,052 fsaverage oct-5 cortical dipoles (1026 LH + 1026 RH) to RAS xyz & aparc labels."""
    fs_dir = mne.datasets.fetch_fsaverage(verbose=False)
    _, _, ico_surf, _ = _check_spacing("oct5")
    _normalize_vectors(ico_surf["rr"])

    all_xyz = []
    all_aparc = []
    all_lobes = []
    for hemi in ("lh", "rh"):
        surf = _read_fs_surf(os.path.join(fs_dir, "surf", f"{hemi}.white"))
        complete_surface_info(surf, False, copy=False)
        from_surf = _read_fs_surf(os.path.join(fs_dir, "surf", f"{hemi}.sphere"))
        _normalize_vectors(from_surf["rr"])
        mmap = _compute_nearest(from_surf["rr"], ico_surf["rr"])
        surf["inuse"] = np.zeros(surf["np"], int)
        for k in range(len(mmap)):
            if surf["inuse"][mmap[k]]:
                neigh = _get_surf_neighbors(surf, mmap[k])
                inds = np.where(np.logical_not(surf["inuse"][neigh]))[0]
                mmap[k] = neigh[inds[-1]]
            surf["inuse"][mmap[k]] = True
        vertno = np.where(surf["inuse"])[0]
        assert len(vertno) == 1026
        aparc_all = _read_fs_annot(os.path.join(fs_dir, "label", f"{hemi}.aparc.annot"))
        for v in vertno:
            xyz = surf["rr"][v]
            all_xyz.append(xyz)
            all_aparc.append(f"{hemi}.{aparc_all[v]}")
            all_lobes.append(classify_cortical_lobe(xyz))
    return {
        "xyz_mm": np.asarray(all_xyz, dtype=np.float32),
        "aparc": all_aparc,
        "lobes": all_lobes,
    }


def evaluate_real_human(model, eng_v3, device, ops_64_v3):
    fpath = os.path.join(eng_v3.suite_dir, "test", "real_human_audvis_evoked.mat")
    anat = build_fsaverage_oct5_anatomy()
    conds = ["Auditory_Left", "Auditory_Right", "Visual_Left", "Visual_Right"]
    ch64 = np.arange(0, 128, 2, dtype=np.int64)
    report = {
        "file": fpath,
        "time_axis_note": "100 samples at 100 Hz ([-0.2, +0.8] s; stimulus onset t=0 at sample 20, N100 90-120 ms at samples 29-32)",
        "conditions": {},
        "localize_mi": {
            "status": "not_available_locally",
            "note": "No Localize-MI dataset files found on local workstation.",
        },
    }

    with h5py.File(fpath, "r") as f:
        for c in conds:
            eeg_128 = f[f"evoked_{c}_EEG"][:].T.astype(np.float32)  # (128, 100)
            gfp = np.std(eeg_128, axis=0)
            gfp_peak_sample = int(np.argmax(gfp))

            for montage in ("128ch", "64ch"):
                if montage == "128ch":
                    model.set_operators(
                        eng_v3.operators["K_0005"],
                        eng_v3.operators["K_005"],
                        eng_v3.operators["K_025"],
                        eng_v3.L,
                    )
                    y_in = eeg_128
                else:
                    K0005_64, K005_64, K025_64, L_64 = ops_64_v3
                    model.set_operators(K0005_64, K005_64, K025_64, L_64)
                    y_in = eeg_128[ch64, :]

                with torch.no_grad():
                    xt = torch.from_numpy(y_in[None, ...]).to(device)
                    j_hat = model(xt)[0].cpu().numpy().astype(np.float32)  # (2052, 100)

                # Forward consistency under CAR
                y_car = model.H_car.cpu().numpy() @ y_in
                y_rec = model.H_car.cpu().numpy() @ (model.L_mat.cpu().numpy() @ j_hat)
                denom = float(np.linalg.norm(y_car) * np.linalg.norm(y_rec))
                fwd_cos = float(np.sum(y_car * y_rec) / denom) if denom > 1e-12 else 0.0

                # Full epoch RMS power
                p_full = np.sqrt(np.mean(j_hat ** 2, axis=1) + 1e-12)
                pk_full = int(np.argmax(p_full))
                lh_e = float(np.sum(p_full[:1026] ** 2))
                rh_e = float(np.sum(p_full[1026:] ** 2))
                lh_frac = lh_e / max(lh_e + rh_e, 1e-12)
                top100_full = float(np.sum(np.sort(p_full ** 2)[-100:]) / max(np.sum(p_full ** 2), 1e-12))

                # N100 window (90-120 ms post-stimulus = samples 29..32)
                p_n100 = np.sqrt(np.mean(j_hat[:, 29:33] ** 2, axis=1) + 1e-12)
                pk_n100 = int(np.argmax(p_n100))

                # Top-5 distinct aparc regions in N100 window by summed energy
                region_energy = {}
                e_n100 = p_n100 ** 2
                tot_n100 = float(np.sum(e_n100)) + 1e-12
                for idx_v, reg in enumerate(anat["aparc"]):
                    region_energy[reg] = region_energy.get(reg, 0.0) + float(e_n100[idx_v])
                top_regions = [
                    {"region": k, "energy_frac": round(v / tot_n100, 4)}
                    for k, v in sorted(region_energy.items(), key=lambda kv: kv[1], reverse=True)[:5]
                ]

                report["conditions"][f"{c}_{montage}"] = {
                    "gfp_peak_sample": gfp_peak_sample,
                    "full_epoch_peak_dipole": pk_full,
                    "full_epoch_peak_aparc": anat["aparc"][pk_full],
                    "full_epoch_peak_lobe": anat["lobes"][pk_full],
                    "full_epoch_peak_xyz_mm": [round(float(v), 1) for v in anat["xyz_mm"][pk_full]],
                    "n100_peak_dipole": pk_n100,
                    "n100_peak_aparc": anat["aparc"][pk_n100],
                    "n100_peak_lobe": anat["lobes"][pk_n100],
                    "n100_peak_xyz_mm": [round(float(v), 1) for v in anat["xyz_mm"][pk_n100]],
                    "n100_top5_aparc_regions": top_regions,
                    "lh_energy_fraction": round(lh_frac, 4),
                    "top100_concentration": round(top100_full, 4),
                    "fwd_cosine": round(fwd_cos, 4),
                }
    return report


def main():
    parser = argparse.ArgumentParser(description="Phase 3 evaluation for OmniNet-ESI.")
    parser.add_argument("--config", default="configs/default_config.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--checkpoint", default="checkpoints/omninet_final_v3.pt")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg_path = args.config if os.path.isabs(args.config) else os.path.join(base_dir, args.config)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    ds_root = resolve_data_root(base_dir, cli_root=args.data_root, cfg_root=cfg["dataset"].get("root"))
    ckpt_path = args.checkpoint if os.path.isabs(args.checkpoint) else os.path.join(base_dir, args.checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    nt = int(cfg["dataset"]["nt"])
    radius_mm = float(cfg["physics"]["graph_radius_mm"])
    sentinel_mm = float(cfg["physics"]["cross_hemi_sentinel_mm"])
    gle_thresh = float(cfg["evaluation"]["gle_power_threshold"])
    top_k = int(cfg["evaluation"]["emd_top_k"])

    eng_v2 = PhysicsEngine(os.path.join(ds_root, cfg["dataset"]["v2"]["dir"]), radius_mm=radius_mm)
    eng_v3 = PhysicsEngine(os.path.join(ds_root, cfg["dataset"]["v3_realistic"]["dir"]), radius_mm=radius_mm)
    engines = {"v2": eng_v2, "v3_realistic": eng_v3}

    model, ckpt = load_omninet(ckpt_path, eng_v3, device)
    print(f"Loaded {ckpt_path} (best_epoch={ckpt.get('epoch')}, val_loss={ckpt.get('val_loss'):.4f}) on {device}", flush=True)

    # Load baselines
    with open(os.path.join(base_dir, "results", "baseline_eloreta.json"), "r", encoding="utf-8") as f:
        base_128 = json.load(f)
    base_128_map = {(r["suite"], r["split"]): r for r in base_128["benchmarks"]}

    with open(os.path.join(base_dir, "results", "baseline_eloreta_64ch.json"), "r", encoding="utf-8") as f:
        base_64 = json.load(f)
    base_64_map = {(r["suite"], r["split"]): r for r in base_64["benchmarks"]}

    # === 3.1 Full 128-ch Benchmarks ===
    print("\n=== Phase 3.1: Full 128-Channel Benchmarks ===", flush=True)
    t_31 = time.time()
    main_rows = []
    for suite in ("v2", "v3_realistic"):
        eng = engines[suite]
        model.set_operators(eng.operators["K_0005"], eng.operators["K_005"], eng.operators["K_025"], eng.L)
        for rel_test in cfg["dataset"][suite]["test_files"]:
            fpath = os.path.join(eng.suite_dir, rel_test)
            t_b = time.time()
            m = evaluate_model_file(
                fpath, model, eng.dist_mat, device, ch_indices=None,
                nt=nt, batch_size=args.batch_size, gle_thresh=gle_thresh, top_k=top_k, sentinel_mm=sentinel_mm,
            )
            b = base_128_map[(suite, rel_test)]
            row = {
                "suite": suite,
                "split": rel_test,
                "trials": m["trials"],
                "eloreta_GLE_mm_mean": b["GLE_mm_mean"],
                "omninet_GLE_mm_mean": m["GLE_mm_mean"],
                "eloreta_GLE_mm_median": b["GLE_mm_median"],
                "omninet_GLE_mm_median": m["GLE_mm_median"],
                "omninet_GLE_mm_std": m["GLE_mm_std"],
                "eloreta_EMD_mm_mean": b["EMD_mm_mean"],
                "omninet_EMD_mm_mean": m["EMD_mm_mean"],
                "eloreta_EMD_mm_median": b["EMD_mm_median"],
                "omninet_EMD_mm_median": m["EMD_mm_median"],
                "omninet_EMD_mm_std": m["EMD_mm_std"],
                "eloreta_Pearson_r_mean": b["Pearson_r_mean"],
                "omninet_Pearson_r_mean": m["Pearson_r_mean"],
                "omninet_Pearson_r_std": m["Pearson_r_std"],
                "eloreta_Abs_Pearson_r_mean": b["Abs_Pearson_r_mean"],
                "omninet_Abs_Pearson_r_mean": m["Abs_Pearson_r_mean"],
                "omninet_Spatial_cos_mean": m["Spatial_cos_mean"],
                "elapsed_s": round(time.time() - t_b, 2),
            }
            main_rows.append(row)
            print(
                f"[128ch {suite}/{rel_test}] GLE: {b['GLE_mm_mean']:.2f}->{m['GLE_mm_mean']:.2f}mm | "
                f"EMD: {b['EMD_mm_mean']:.2f}->{m['EMD_mm_mean']:.2f}mm | "
                f"r: {b['Pearson_r_mean']:.4f}->{m['Pearson_r_mean']:.4f} ({row['elapsed_s']}s)",
                flush=True,
            )

    res_dir = os.path.join(base_dir, "results")
    os.makedirs(res_dir, exist_ok=True)
    main_json = {
        "model": "OmniNet-ESI",
        "checkpoint": args.checkpoint,
        "checkpoint_epoch": ckpt.get("epoch"),
        "checkpoint_val_loss": ckpt.get("val_loss"),
        "n_params": sum(p.numel() for p in model.parameters()),
        "seed": cfg["seed"],
        "total_elapsed_s": round(time.time() - t_31, 2),
        "benchmarks": main_rows,
    }
    with open(os.path.join(res_dir, "ieee_main_table.json"), "w", encoding="utf-8") as fj:
        json.dump(main_json, fj, indent=2)
    with open(os.path.join(res_dir, "ieee_main_table.csv"), "w", newline="", encoding="utf-8") as fc:
        w = csv.DictWriter(fc, fieldnames=list(main_rows[0].keys()))
        w.writeheader()
        w.writerows(main_rows)
    print("Saved results/ieee_main_table.json and results/ieee_main_table.csv", flush=True)

    # === 3.2 Zero-Shot 64-Channel Montage Ablation ===
    print("\n=== Phase 3.2: Zero-Shot 64-Channel Montage Ablation ===", flush=True)
    t_32 = time.time()
    ch64 = np.arange(0, 128, 2, dtype=np.int64)
    ops_64_by_suite = {}
    for suite, eng in engines.items():
        L_64 = np.ascontiguousarray(eng.L[ch64, :], dtype=np.float32)
        K0005_64 = compute_eloreta_operator(L_64, lam=LAMBDA_VALUES["K_0005"])
        K005_64 = compute_eloreta_operator(L_64, lam=LAMBDA_VALUES["K_005"])
        K025_64 = compute_eloreta_operator(L_64, lam=LAMBDA_VALUES["K_025"])
        ops_64_by_suite[suite] = (K0005_64, K005_64, K025_64, L_64)

    ablation_rows = []
    for suite in ("v2", "v3_realistic"):
        eng = engines[suite]
        K0005_64, K005_64, K025_64, L_64 = ops_64_by_suite[suite]
        model.set_operators(K0005_64, K005_64, K025_64, L_64)
        for rel_test in cfg["dataset"][suite]["test_files"]:
            fpath = os.path.join(eng.suite_dir, rel_test)
            t_b = time.time()
            m = evaluate_model_file(
                fpath, model, eng.dist_mat, device, ch_indices=ch64,
                nt=nt, batch_size=args.batch_size, gle_thresh=gle_thresh, top_k=top_k, sentinel_mm=sentinel_mm,
            )
            b64 = base_64_map[(suite, rel_test)]
            row = {
                "suite": suite,
                "split": rel_test,
                "trials": m["trials"],
                "eloreta64_GLE_mm_mean": b64["GLE_mm_mean"],
                "omninet64_GLE_mm_mean": m["GLE_mm_mean"],
                "eloreta64_GLE_mm_median": b64["GLE_mm_median"],
                "omninet64_GLE_mm_median": m["GLE_mm_median"],
                "omninet64_GLE_mm_std": m["GLE_mm_std"],
                "eloreta64_EMD_mm_mean": b64["EMD_mm_mean"],
                "omninet64_EMD_mm_mean": m["EMD_mm_mean"],
                "omninet64_EMD_mm_median": m["EMD_mm_median"],
                "omninet64_EMD_mm_std": m["EMD_mm_std"],
                "eloreta64_Pearson_r_mean": b64["Pearson_r_mean"],
                "omninet64_Pearson_r_mean": m["Pearson_r_mean"],
                "omninet64_Pearson_r_std": m["Pearson_r_std"],
                "omninet64_Abs_Pearson_r_mean": m["Abs_Pearson_r_mean"],
                "omninet64_Spatial_cos_mean": m["Spatial_cos_mean"],
                "elapsed_s": round(time.time() - t_b, 2),
            }
            ablation_rows.append(row)
            print(
                f"[64ch {suite}/{rel_test}] GLE: {b64['GLE_mm_mean']:.2f}->{m['GLE_mm_mean']:.2f}mm | "
                f"EMD: {b64['EMD_mm_mean']:.2f}->{m['EMD_mm_mean']:.2f}mm | "
                f"r: {b64['Pearson_r_mean']:.4f}->{m['Pearson_r_mean']:.4f} ({row['elapsed_s']}s)",
                flush=True,
            )

    ablation_json = {
        "model": "OmniNet-ESI-64ch-ZeroShot",
        "checkpoint": args.checkpoint,
        "montage": "64ch (even subset 0::2, zero retraining, dynamic K_64 via set_operators)",
        "seed": cfg["seed"],
        "total_elapsed_s": round(time.time() - t_32, 2),
        "benchmarks": ablation_rows,
    }
    with open(os.path.join(res_dir, "ablation_64ch.json"), "w", encoding="utf-8") as fa:
        json.dump(ablation_json, fa, indent=2)
    print("Saved results/ablation_64ch.json", flush=True)

    # === 3.3 Real Human AudVis Validation ===
    print("\n=== Phase 3.3: Real Human AudVis Validation ===", flush=True)
    audvis_report = evaluate_real_human(model, eng_v3, device, ops_64_by_suite["v3_realistic"])
    with open(os.path.join(res_dir, "real_human_audvis_report.json"), "w", encoding="utf-8") as fr:
        json.dump(audvis_report, fr, indent=2)
    for k, v in audvis_report["conditions"].items():
        print(
            f"  [{k}] full={v['full_epoch_peak_aparc']} ({v['full_epoch_peak_xyz_mm']}) | "
            f"N100={v['n100_peak_aparc']} ({v['n100_peak_xyz_mm']}) | fwd_cos={v['fwd_cosine']}",
            flush=True,
        )
    print("Saved results/real_human_audvis_report.json", flush=True)


if __name__ == "__main__":
    main()
