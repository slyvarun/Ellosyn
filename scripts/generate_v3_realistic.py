import os
import time
import shutil
import numpy as np
import scipy.io as sio
from scipy import signal
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import h5py
import mne
from mne.channels.interpolation import _make_interpolation_matrix


def build_sample_adjacency(src_samp):
    """Build sparse cortical geodesic distance matrix (mm) for sample subject."""
    rr_used = np.vstack([
        src_samp[0]["rr"][src_samp[0]["inuse"].astype(bool)],
        src_samp[1]["rr"][src_samp[1]["inuse"].astype(bool)],
    ])
    lh_n = int(src_samp[0]["inuse"].sum())
    n_tot = rr_used.shape[0]
    rows, cols, vals = [], [], []
    for hemi_idx, off in [(0, 0), (1, lh_n)]:
        vmap = {int(v): i + off for i, v in enumerate(src_samp[hemi_idx]["vertno"])}
        for tri in src_samp[hemi_idx]["use_tris"]:
            idx = [vmap[int(v)] for v in tri if int(v) in vmap]
            for a in range(len(idx)):
                for b in range(a + 1, len(idx)):
                    u, v = idx[a], idx[b]
                    d_mm = float(np.linalg.norm(rr_used[u] - rr_used[v]) * 1000.0)
                    rows.extend([u, v])
                    cols.extend([v, u])
                    vals.extend([d_mm, d_mm])
    return csr_matrix((vals, (rows, cols)), shape=(n_tot, n_tot)), lh_n


def generate_ar_500hz(rng, n_ch, n_samp, sos_bp):
    """Generate AR(5) [1-40 Hz] oscillatory time series directly at 500 Hz."""
    waves = np.zeros((n_ch, n_samp), dtype=np.float64)
    n0 = 400
    for c in range(n_ch):
        r1 = rng.uniform(0.92, 0.992)
        f1 = rng.uniform(4.0, 26.0) / 500.0 * 2 * np.pi
        r2 = rng.uniform(0.85, 0.97)
        f2 = rng.uniform(1.5, 38.0) / 500.0 * 2 * np.pi
        p_real = rng.uniform(-0.8, 0.85)
        roots = [
            r1 * np.exp(1j * f1), r1 * np.exp(-1j * f1),
            r2 * np.exp(1j * f2), r2 * np.exp(-1j * f2),
            p_real,
        ]
        a_poly = np.real(np.poly(roots))
        u = rng.normal(0.0, 1.0, size=n_samp + n0)
        y = signal.lfilter([1.0], a_poly, u)[n0:]
        y = signal.sosfiltfilt(sos_bp, y)
        waves[c] = y / max(np.std(y), 1e-8)
    return waves


def generate_waveforms_500hz(rng, r, n_pad, fs, wf_type, sos_bp):
    t = np.arange(n_pad, dtype=np.float64) / fs
    waves = np.zeros((r, n_pad), dtype=np.float64)
    if wf_type == 1:
        waves = generate_ar_500hz(rng, r, n_pad, sos_bp)
    elif wf_type == 2:
        for k in range(r):
            bg = (
                0.22 * np.sin(2 * np.pi * rng.uniform(8.0, 12.0) * t + rng.uniform(0, 2 * np.pi))
                + 0.14 * np.sin(2 * np.pi * rng.uniform(4.0, 7.0) * t + rng.uniform(0, 2 * np.pi))
            )
            spk = np.zeros(n_pad, dtype=np.float64)
            for _ in range(rng.integers(1, 4)):
                ts = rng.uniform(0.28, 1.12)
                pol = -1.0 if rng.random() < 0.85 else 1.0
                spk += pol * 2.9 * np.exp(-((t - ts) / 0.016) ** 2)
                spk -= pol * 1.15 * np.exp(-((t - (ts + 0.085)) / 0.055) ** 2)
            w = signal.sosfiltfilt(sos_bp, bg + spk)
            waves[k] = w / max(np.std(w), 1e-8)
    else:
        for k in range(r):
            w = 0.16 * np.sin(2 * np.pi * rng.uniform(8.5, 12.5) * t + rng.uniform(0, 2 * np.pi))
            for _ in range(rng.integers(1, 3)):
                tb = rng.uniform(0.30, 1.10)
                f0 = rng.uniform(7.0, 28.0)
                w += 2.3 * np.exp(-((t - tb) / 0.075) ** 2) * np.cos(
                    2 * np.pi * f0 * (t - tb) + rng.uniform(0, 2 * np.pi)
                )
            w = signal.sosfiltfilt(sos_bp, w)
            waves[k] = w / max(np.std(w), 1e-8)
    return waves


def pink_noise_1f(rng, n_ch, n_samp):
    f = np.fft.rfftfreq(n_samp)
    scale = np.zeros_like(f)
    scale[1:] = 1.0 / np.sqrt(f[1:])
    spec = (rng.normal(size=(n_ch, len(f))) + 1j * rng.normal(size=(n_ch, len(f)))) * scale[None, :]
    return np.fft.irfft(spec, n=n_samp, axis=1)


def interp_patch_lagged(sig_k, dvec_act, max_lag, n_pad):
    """Vectorized fractional delay interpolation for all patch vertices."""
    t_grid = np.arange(n_pad, dtype=np.float64)
    if max_lag <= 0.0:
        return np.broadcast_to(sig_k, (len(dvec_act), n_pad)).copy()
    lags = np.where(dvec_act > 0.0, np.minimum(max_lag, (dvec_act / 30.0) * max_lag), 0.0)
    idx_q = np.maximum(0.0, t_grid[None, :] - lags[:, None])
    i0 = np.floor(idx_q).astype(np.int32)
    i1 = np.minimum(n_pad - 1, i0 + 1)
    frac = idx_q - i0
    return sig_k[i0] * (1.0 - frac) + sig_k[i1] * frac


def build_batch_v3(
    rng, precomp, dist_fs, G_samp, sample_keep_idx, M_samp_to_fs, fs_to_samp_peak,
    num_trials, reg_list, r1_slice, seen_multi, bg_slice_range, cfg,
    cz_idx, mastoid_pair, adj_neighbors, pos_sphere, sos_bp, notch_50, notch_60
):
    L_fs_3d = precomp["L_fs_3d"]
    L_pert_3d = precomp["L_pert_3d"]
    L_samp_3d = precomp["L_samp_3d"]
    L_bg_samp = precomp["L_bg_samp"]
    M_bg_fs = precomp["M_bg_fs"]
    L_bg_fs = precomp["L_bg_fs"]
    L_bg_pert = precomp["L_bg_pert"]
    P_bg_fs = precomp["P_bg_fs"]
    real_bg_500 = precomp["real_bg_500"]

    M = 128
    N_fs = 2052
    n_lh_fs = 1026
    fs_hw = 500.0
    pad = 100
    n_hw = 500
    n_pad = n_hw + 2 * pad
    Nt = 100
    n_bg_modes = P_bg_fs.shape[1]
    t_pad = np.arange(n_pad, dtype=np.float64) / fs_hw

    xyz = precomp["sensor_xyz"]
    eog_top = np.maximum(0.0, xyz[:, 1] - 0.02) ** 1.5
    if np.linalg.norm(eog_top) > 0:
        eog_top /= np.linalg.norm(eog_top)
    emg_top = (np.abs(xyz[:, 0]) > 0.055).astype(np.float64)
    if np.linalg.norm(emg_top) > 0:
        emg_top /= np.linalg.norm(emg_top)

    EEG_out = np.zeros((num_trials * Nt, M), dtype=np.float32)
    src_out = np.zeros((num_trials * Nt, N_fs), dtype=np.float32)

    meta = {
        "trial_regions": np.zeros(num_trials, dtype=np.int32),
        "trial_snr_sensor": np.zeros(num_trials, dtype=np.int32),
        "trial_centers": np.zeros((num_trials, 4), dtype=np.int32),
        "trial_waveform": np.zeros(num_trials, dtype=np.int32),
        "trial_sigma_mm": np.zeros(num_trials, dtype=np.float32),
        "trial_is_ipsi": np.zeros(num_trials, dtype=np.int32),
        "trial_anatomy": np.zeros(num_trials, dtype=np.int32),
        "trial_hw_fault": np.zeros(num_trials, dtype=np.int32),
    }

    bg_start, bg_end = bg_slice_range
    r1_idx = 0

    for i in range(num_trials):
        r = int(reg_list[i])
        sn = int(rng.choice(cfg["snr_choices"]))

        is_ipsi = 0
        if r == 1:
            centers_0 = [int(r1_slice[r1_idx])]
            r1_idx += 1
        else:
            want_ipsi = rng.random() < cfg["prob_ipsi"]
            want_close = want_ipsi and (rng.random() < cfg["prob_close_ipsi"])
            while True:
                if want_ipsi:
                    is_ipsi = 1
                    hemi_off = 0 if rng.random() < 0.5 else n_lh_fs
                    if want_close:
                        c1 = int(rng.integers(0, n_lh_fs)) + hemi_off
                        drow = dist_fs[c1]
                        cands = np.where((drow >= 10.0) & (drow <= 35.0))[0]
                        if len(cands) == 0:
                            cands = np.where((drow > 0.0) & (drow <= 45.0))[0]
                        picked = [c1] + list(rng.choice(cands, size=r - 1, replace=False))
                        centers_0 = sorted(set(int(x) for x in picked))
                        if len(centers_0) < r:
                            continue
                    else:
                        centers_0 = sorted(int(x) for x in (rng.choice(n_lh_fs, size=r, replace=False) + hemi_off))
                else:
                    n_l = r // 2
                    n_r = r - n_l
                    lh_c = rng.choice(n_lh_fs, size=n_l, replace=False)
                    rh_c = rng.choice(n_lh_fs, size=n_r, replace=False) + n_lh_fs
                    centers_0 = sorted(int(x) for x in np.concatenate([lh_c, rh_c]))
                key = tuple(centers_0)
                if key not in seen_multi:
                    seen_multi.add(key)
                    break

        if "force_anatomy" in cfg:
            anat = cfg["force_anatomy"]
        else:
            u = rng.random()
            anat = 2 if u < 0.40 else (1 if u < 0.75 else 0)

        wf_type = int(rng.choice([1, 2, 3], p=[0.45, 0.35, 0.20]))
        waves_500 = generate_waveforms_500hz(rng, r, n_pad, fs_hw, wf_type, sos_bp)
        sigma_mm = float(rng.uniform(4.0, 18.0))
        amps = np.ones(r, dtype=np.float64)
        if r >= 2:
            amps[1:] = rng.uniform(0.30, 0.95, size=r - 1)
            rng.shuffle(amps)

        # Whole-cortex background modes (pre-projected for instant multiplication)
        bg_modes = pink_noise_1f(rng, n_bg_modes, n_pad)
        bg_eff = (rng.normal(0.0, 0.015, size=(n_bg_modes, n_bg_modes)) / np.sqrt(n_bg_modes)) @ bg_modes

        if anat == 2:
            centers_samp_7k = [int(fs_to_samp_peak[c]) for c in centers_0]
            centers_samp_8k = [int(sample_keep_idx[c7]) for c7 in centers_samp_7k]
            d_samp = dijkstra(G_samp, directed=False, indices=centers_samp_8k)[:, sample_keep_idx]

            patch_vecs = []
            idx_sets = []
            for k in range(r):
                dvec = d_samp[k]
                idx_act = np.where(dvec <= min(3.0 * sigma_mm, 45.0))[0]
                if len(idx_act) == 0:
                    idx_act = np.array([centers_samp_7k[k]])
                idx_sets.append(idx_act)
                w_sp = np.exp(-(dvec[idx_act] ** 2) / (2.0 * sigma_mm ** 2))
                max_lag = rng.uniform(0.0, 7.5)
                sv = interp_patch_lagged(waves_500[k] * amps[k], dvec[idx_act], max_lag, n_pad) * w_sp[:, None]
                patch_vecs.append(sv)

            idx_all = np.unique(np.concatenate(idx_sets))
            pos_map = {int(v): p for p, v in enumerate(idx_all)}
            S_sub_3d = np.zeros((len(idx_all), 3, n_pad), dtype=np.float64)
            for k, idx_act in enumerate(idx_sets):
                mapped = [pos_map[int(v)] for v in idx_act]
                sv = patch_vecs[k]
                S_sub_3d[mapped, 2, :] += sv
                S_sub_3d[mapped, 0, :] += rng.normal(0.0, 0.22) * sv
                S_sub_3d[mapped, 1, :] += rng.normal(0.0, 0.22) * sv

            L_sub = L_samp_3d[:, idx_all, :].reshape(M, len(idx_all) * 3)
            EEG_clean = L_sub @ S_sub_3d.reshape(len(idx_all) * 3, n_pad) + L_bg_samp @ bg_eff
            S_fs_norm = M_samp_to_fs[:, idx_all] @ S_sub_3d[:, 2, :] + M_bg_fs @ bg_eff
        else:
            patch_vecs = []
            idx_sets = []
            for k in range(r):
                dvec = dist_fs[centers_0[k]]
                idx_act = np.where(dvec <= min(3.0 * sigma_mm, 45.0))[0]
                idx_sets.append(idx_act)
                w_sp = np.exp(-(dvec[idx_act] ** 2) / (2.0 * sigma_mm ** 2))
                max_lag = rng.uniform(0.0, 7.5)
                sv = interp_patch_lagged(waves_500[k] * amps[k], dvec[idx_act], max_lag, n_pad) * w_sp[:, None]
                patch_vecs.append(sv)

            idx_all = np.unique(np.concatenate(idx_sets))
            pos_map = {int(v): p for p, v in enumerate(idx_all)}
            S_sub_3d = np.zeros((len(idx_all), 3, n_pad), dtype=np.float64)
            for k, idx_act in enumerate(idx_sets):
                mapped = [pos_map[int(v)] for v in idx_act]
                sv = patch_vecs[k]
                S_sub_3d[mapped, 2, :] += sv
                S_sub_3d[mapped, 0, :] += rng.normal(0.0, 0.22) * sv
                S_sub_3d[mapped, 1, :] += rng.normal(0.0, 0.22) * sv

            if anat == 1:
                p_idx = int(rng.integers(0, L_pert_3d.shape[0]))
                mix = rng.uniform(0.30, 1.0)
                L_sub_3d = (1.0 - mix) * L_fs_3d[:, idx_all, :] + mix * L_pert_3d[p_idx][:, idx_all, :]
                L_sub_3d = L_sub_3d / (np.linalg.norm(L_sub_3d[:, :, 2], axis=0)[None, :, None] + 1e-12)
                L_bg_use = (1.0 - mix) * L_bg_fs + mix * L_bg_pert[p_idx]
            else:
                L_sub_3d = L_fs_3d[:, idx_all, :]
                L_bg_use = L_bg_fs

            EEG_clean = L_sub_3d.reshape(M, len(idx_all) * 3) @ S_sub_3d.reshape(len(idx_all) * 3, n_pad) + L_bg_use @ bg_eff
            S_fs_norm = P_bg_fs @ bg_eff
            S_fs_norm[idx_all, :] += S_sub_3d[:, 2, :]

        # === HARDWARE ACQUISITION SIMULATION @ 500 Hz ===
        if rng.random() < 0.5:
            ref = EEG_clean[cz_idx : cz_idx + 1, :]
        else:
            ref = 0.5 * (EEG_clean[mastoid_pair[0] : mastoid_pair[0] + 1, :] + EEG_clean[mastoid_pair[1] : mastoid_pair[1] + 1, :])
        EEG_hw = EEG_clean - ref

        t0_bg = int(rng.integers(bg_start, bg_end - n_pad))
        real_noise = real_bg_500[:, t0_bg : t0_bg + n_pad].astype(np.float64)
        real_noise = real_noise - real_noise.mean(axis=1, keepdims=True)
        w_noise = rng.normal(size=(M, n_pad))
        real_noise /= max(np.linalg.norm(real_noise), 1e-12)
        w_noise /= max(np.linalg.norm(w_noise), 1e-12)
        comb_noise = 0.80 * real_noise + 0.20 * w_noise
        if rng.random() < 0.25:
            if rng.random() < 0.6:
                tb = rng.uniform(0.25, 1.10)
                art = eog_top[:, None] * np.exp(-((t_pad - tb) / 0.14) ** 2)[None, :]
            else:
                art = emg_top[:, None] * (rng.normal(size=(1, n_pad)) * np.sin(2 * np.pi * rng.uniform(28, 42) * t_pad))
            comb_noise += art / max(np.linalg.norm(art), 1e-12) * 0.45

        n_pwr = np.sum(EEG_hw ** 2) / (10.0 ** (sn / 10.0))
        EEG_hw = EEG_hw + comb_noise / max(np.linalg.norm(comb_noise), 1e-12) * np.sqrt(n_pwr)

        drift = np.cumsum(rng.normal(0.0, 0.008, size=(M, n_pad)), axis=1)
        hum50 = rng.uniform(0.05, 0.20) * np.std(EEG_hw) * np.sin(2 * np.pi * 50.0 * t_pad + rng.uniform(0, 2 * np.pi, size=(M, 1)))
        EEG_hw = EEG_hw + drift + hum50

        hw_mask = 0
        if rng.random() < cfg["prob_bridge"]:
            hw_mask |= 1
            ch_a = int(rng.integers(0, M))
            ch_b = int(rng.choice(adj_neighbors[ch_a]))
            alpha_br = rng.uniform(0.20, 0.35)
            va, vb = EEG_hw[ch_a].copy(), EEG_hw[ch_b].copy()
            EEG_hw[ch_a] = (1 - alpha_br) * va + alpha_br * vb
            EEG_hw[ch_b] = (1 - alpha_br) * vb + alpha_br * va

        if rng.random() < cfg["prob_pop"]:
            hw_mask |= 2
            ch_p = int(rng.integers(0, M))
            tp = int(rng.integers(pad + 30, n_pad - pad - 30))
            pop_amp = rng.choice([-1.0, 1.0]) * rng.uniform(3.0, 7.0) * np.std(EEG_hw[ch_p])
            decay = np.exp(-np.maximum(0.0, np.arange(n_pad) - tp) / 70.0)
            decay[:tp] = 0.0
            EEG_hw[ch_p] += pop_amp * decay

        bad_chs = []
        if rng.random() < cfg["prob_bad_ch"]:
            hw_mask |= 4
            n_bad = int(rng.integers(1, 3))
            bad_chs = list(int(x) for x in rng.choice(M, size=n_bad, replace=False))
            for ch_bad in bad_chs:
                EEG_hw[ch_bad] += rng.normal(0.0, 4.0 * np.std(EEG_hw), size=n_pad)

        # === CLINICAL PREPROCESSING CHAIN ===
        if bad_chs:
            good_mask = np.ones(M, dtype=bool)
            good_mask[bad_chs] = False
            W_int = _make_interpolation_matrix(pos_sphere[good_mask], pos_sphere[bad_chs])
            EEG_hw[bad_chs] = W_int @ EEG_hw[good_mask]

        EEG_proc = signal.filtfilt(notch_60[0], notch_60[1], EEG_hw, axis=1)
        EEG_proc = signal.filtfilt(notch_50[0], notch_50[1], EEG_proc, axis=1)
        EEG_proc = signal.sosfiltfilt(sos_bp, EEG_proc, axis=1)
        EEG_proc -= EEG_proc.mean(axis=0, keepdims=True)
        EEG_100 = signal.resample_poly(EEG_proc[:, pad : pad + n_hw], up=1, down=5, axis=1)[:, :Nt]

        S_filt = signal.sosfiltfilt(sos_bp, S_fs_norm, axis=1)
        S_100 = signal.resample_poly(S_filt[:, pad : pad + n_hw], up=1, down=5, axis=1)[:, :Nt]

        EEG_out[i * Nt : (i + 1) * Nt, :] = EEG_100.T.astype(np.float32)
        src_out[i * Nt : (i + 1) * Nt, :] = S_100.T.astype(np.float32)

        meta["trial_regions"][i] = r
        meta["trial_snr_sensor"][i] = sn
        meta["trial_centers"][i, :r] = np.array(centers_0, dtype=np.int32) + 1
        meta["trial_waveform"][i] = wf_type
        meta["trial_sigma_mm"][i] = sigma_mm
        meta["trial_is_ipsi"][i] = is_ipsi
        meta["trial_anatomy"][i] = anat
        meta["trial_hw_fault"][i] = hw_mask

    return EEG_out, src_out, meta


def save_v3_h5(fpath, EEG_out, src_out, meta, K_005=None):
    with h5py.File(fpath, "w") as f:
        f.create_dataset("EEG", data=EEG_out, compression="gzip", compression_opts=4)
        f.create_dataset("source", data=src_out, compression="gzip", compression_opts=4)
        if K_005 is not None:
            S_el = (EEG_out @ K_005.T).astype(np.float32)
            f.create_dataset("S_eloreta", data=S_el, compression="gzip", compression_opts=4)
        for k, v in meta.items():
            f.create_dataset(k, data=v)
        f.create_dataset("fs", data=np.array([[100.0]]))
        f.create_dataset("Nt", data=np.array([[100.0]]))


def main():
    t_start = time.time()
    rng = np.random.default_rng(20261213)
    assets_path = r"c:\projects\startup Source localization\DSG-STGCN-main\MATLAB\generate_brain_data\v3_assets\v3_assets.npz"
    assets = np.load(assets_path)

    out_root = r"c:\projects\startup Source localization\data\v3_realistic"
    for d in (out_root, os.path.join(out_root, "train"), os.path.join(out_root, "val"), os.path.join(out_root, "test")):
        os.makedirs(d, exist_ok=True)

    v2_dist_file = r"c:\projects\startup Source localization\data\v2\G_short_dist_mat.mat"
    shutil.copyfile(v2_dist_file, os.path.join(out_root, "G_short_dist_mat.mat"))
    with h5py.File(v2_dist_file, "r") as fg:
        dist_fs = fg["G_short_dist_mat"][:]
        if dist_fs.shape != (2052, 2052):
            dist_fs = dist_fs.T

    sio.savemat(os.path.join(out_root, "Lead_Field.mat"), {
        "L": assets["L_nom_fixed"].astype(np.float64),
        "raw_col_norms": assets["col_norms_raw"].astype(np.float64),
        "sensor_xyz": assets["sensor_xyz"].astype(np.float64),
    })
    with h5py.File(os.path.join(out_root, "eLORETA_operators.mat"), "w") as fe:
        fe.create_dataset("K_0005", data=assets["K_0005"])
        fe.create_dataset("K_005", data=assets["K_005"])
        fe.create_dataset("K_025", data=assets["K_025"])

    sdir = str(mne.datasets.sample.data_path(download=False))
    src_samp = mne.read_source_spaces(os.path.join(sdir, "subjects", "sample", "bem", "sample-oct-6-src.fif"), verbose=False)
    G_samp, _ = build_sample_adjacency(src_samp)
    sample_keep_idx = assets["sample_keep_idx"]
    M_samp_to_fs = assets["M_samp_to_fs"].astype(np.float64)
    fs_to_samp_peak = np.argmax(M_samp_to_fs, axis=1)

    # Precompute contiguous float64 arrays & rank-48 cortical background projections
    L_fs_3d = np.ascontiguousarray(assets["L_fs_3d_norm"], dtype=np.float64)
    L_pert_3d = np.ascontiguousarray(assets["L_fs_pert_3d"], dtype=np.float64)
    L_samp_3d = np.ascontiguousarray(assets["L_samp_3d_norm"], dtype=np.float64)
    n_modes = 48
    P_bg_samp = rng.normal(0.0, 1.0, size=(L_samp_3d.shape[1], n_modes))
    P_bg_fs = rng.normal(0.0, 1.0, size=(2052, n_modes))
    precomp = {
        "L_fs_3d": L_fs_3d,
        "L_pert_3d": L_pert_3d,
        "L_samp_3d": L_samp_3d,
        "L_bg_samp": L_samp_3d[:, :, 2] @ P_bg_samp,
        "M_bg_fs": M_samp_to_fs @ P_bg_samp,
        "L_bg_fs": L_fs_3d[:, :, 2] @ P_bg_fs,
        "L_bg_pert": [L_pert_3d[k, :, :, 2] @ P_bg_fs for k in range(L_pert_3d.shape[0])],
        "P_bg_fs": P_bg_fs,
        "real_bg_500": assets["real_bg_500"],
        "sensor_xyz": assets["sensor_xyz"].astype(np.float64),
    }

    montage = mne.channels.make_standard_montage("biosemi128")
    ch_names = list(montage.ch_names)
    cz_idx = ch_names.index("A1")
    mastoid_pair = (ch_names.index("D23"), ch_names.index("B26"))

    xyz = precomp["sensor_xyz"]
    pos_sphere = xyz - xyz.mean(axis=0)
    pos_sphere /= np.linalg.norm(pos_sphere, axis=1, keepdims=True)
    d_sens = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)
    adj_neighbors = [np.argsort(d_sens[c])[1:5] for c in range(128)]

    sos_bp = signal.butter(4, [0.5, 45.0], btype="bandpass", fs=500.0, output="sos")
    notch_60 = signal.iirnotch(60.0, 30.0, fs=500.0)
    notch_50 = signal.iirnotch(50.0, 30.0, fs=500.0)

    all_perm = rng.permutation(2052)
    train_r1_pool = all_perm[:1642]
    val_r1_pool = all_perm[1642:1847]
    test_r1_pool = all_perm[1847:]
    seen_multi = set()

    T_bg = assets["real_bg_500"].shape[1]
    bg_train = (0, int(0.68 * T_bg))
    bg_val = (int(0.68 * T_bg), int(0.82 * T_bg))
    bg_test = (int(0.82 * T_bg), T_bg)

    cfg_base = {
        "snr_choices": [0, 5, 10, 15, 20, 30],
        "prob_ipsi": 0.50,
        "prob_close_ipsi": 0.50,
        "prob_bridge": 0.12,
        "prob_pop": 0.10,
        "prob_bad_ch": 0.15,
    }

    r1_train_order = rng.permutation(train_r1_pool)
    r1_cur = 0
    for shard in range(1, 5):
        n_tr = 1000
        reg_list = rng.permutation(np.tile([1, 2, 3, 4], n_tr // 4))
        n_r1 = int((reg_list == 1).sum())
        r1_slice = r1_train_order[r1_cur : r1_cur + n_r1]
        r1_cur += n_r1
        e_tr, s_tr, m_tr = build_batch_v3(
            rng, precomp, dist_fs, G_samp, sample_keep_idx, M_samp_to_fs, fs_to_samp_peak,
            n_tr, reg_list, r1_slice, seen_multi, bg_train, cfg_base,
            cz_idx, mastoid_pair, adj_neighbors, pos_sphere, sos_bp, notch_50, notch_60
        )
        p_out = os.path.join(out_root, "train", f"train_v3_part_{shard}.mat")
        save_v3_h5(p_out, e_tr, s_tr, m_tr, K_005=None)
        print(f"Saved {p_out} | shape={e_tr.shape} [{time.time() - t_start:.1f}s]", flush=True)

    reg_val = rng.permutation(np.tile([1, 2, 3, 4], 500 // 4))
    r1_val = rng.choice(val_r1_pool, size=int((reg_val == 1).sum()), replace=False)
    e_val, s_val, m_val = build_batch_v3(
        rng, precomp, dist_fs, G_samp, sample_keep_idx, M_samp_to_fs, fs_to_samp_peak,
        500, reg_val, r1_val, seen_multi, bg_val, cfg_base,
        cz_idx, mastoid_pair, adj_neighbors, pos_sphere, sos_bp, notch_50, notch_60
    )
    save_v3_h5(os.path.join(out_root, "val", "val_v3_dataset.mat"), e_val, s_val, m_val, K_005=assets["K_005"])
    print(f"Saved val_v3_dataset.mat [{time.time() - t_start:.1f}s]", flush=True)

    reg_test = rng.permutation(np.tile([1, 2, 3, 4], 800 // 4))
    r1_test = rng.choice(test_r1_pool, size=int((reg_test == 1).sum()), replace=False)
    e_te, s_te, m_te = build_batch_v3(
        rng, precomp, dist_fs, G_samp, sample_keep_idx, M_samp_to_fs, fs_to_samp_peak,
        800, reg_test, r1_test, seen_multi, bg_test, cfg_base,
        cz_idx, mastoid_pair, adj_neighbors, pos_sphere, sos_bp, notch_50, notch_60
    )
    save_v3_h5(os.path.join(out_root, "test", "test_v3_mixed.mat"), e_te, s_te, m_te, K_005=assets["K_005"])
    print(f"Saved test_v3_mixed.mat [{time.time() - t_start:.1f}s]", flush=True)

    cfg_cs = dict(cfg_base, snr_choices=[10, 15, 20], force_anatomy=2)
    e_cs, s_cs, m_cs = build_batch_v3(
        rng, precomp, dist_fs, G_samp, sample_keep_idx, M_samp_to_fs, fs_to_samp_peak,
        200, np.full(200, 2), [], seen_multi, bg_test, cfg_cs,
        cz_idx, mastoid_pair, adj_neighbors, pos_sphere, sos_bp, notch_50, notch_60
    )
    save_v3_h5(os.path.join(out_root, "test", "bench_v3_cross_subject_sample.mat"), e_cs, s_cs, m_cs, K_005=assets["K_005"])
    print(f"Saved bench_v3_cross_subject_sample.mat [{time.time() - t_start:.1f}s]", flush=True)

    cfg_hw = dict(cfg_base, snr_choices=[10, 15], prob_bridge=0.60, prob_pop=0.50, prob_bad_ch=0.70)
    e_hw, s_hw, m_hw = build_batch_v3(
        rng, precomp, dist_fs, G_samp, sample_keep_idx, M_samp_to_fs, fs_to_samp_peak,
        200, np.full(200, 2), [], seen_multi, bg_test, cfg_hw,
        cz_idx, mastoid_pair, adj_neighbors, pos_sphere, sos_bp, notch_50, notch_60
    )
    save_v3_h5(os.path.join(out_root, "test", "bench_v3_hardware_faults.mat"), e_hw, s_hw, m_hw, K_005=assets["K_005"])
    print(f"Saved bench_v3_hardware_faults.mat [{time.time() - t_start:.1f}s]", flush=True)

    K_005 = assets["K_005"]
    with h5py.File(os.path.join(out_root, "test", "real_human_audvis_evoked.mat"), "w") as fr:
        for cond_key in ("evoked_Auditory_Left", "evoked_Auditory_Right", "evoked_Visual_Left", "evoked_Visual_Right"):
            ev = assets[cond_key]
            fr.create_dataset(cond_key + "_EEG", data=ev.T)
            fr.create_dataset(cond_key + "_S_eloreta", data=(K_005 @ ev).T.astype(np.float32))
        fr.create_dataset("stc_aud_l_ref_lh", data=assets["stc_aud_l_data"])
    print(f"ALL V3 REALISTIC DATASETS COMPLETED in {time.time() - t_start:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
