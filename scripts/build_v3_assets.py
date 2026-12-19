import os
import numpy as np
import scipy.io as sio
from scipy.spatial.transform import Rotation
import mne
from mne.channels.interpolation import _make_interpolation_matrix


def compute_eloreta_1d(L, lam=0.05):
    L = L.astype(np.float64)
    M, N = L.shape
    w = np.ones(N, dtype=np.float64)
    u0 = np.eye(M, dtype=np.float64)
    for _ in range(35):
        winv = 1.0 / np.maximum(w, 1e-12)
        K_mat = (L * winv[None, :]) @ L.T
        alpha = lam * np.trace(K_mat) / M
        invM = np.linalg.inv(K_mat + alpha * u0)
        w_new = np.sqrt(np.maximum(np.sum(L * (invM @ L), axis=0), 1e-18))
        if np.linalg.norm(w_new - w) / max(np.linalg.norm(w), 1e-12) < 1e-6:
            w = w_new
            break
        w = w_new
    winv = 1.0 / np.maximum(w, 1e-12)
    K_mat = (L * winv[None, :]) @ L.T
    alpha = lam * np.trace(K_mat) / M
    invM = np.linalg.inv(K_mat + alpha * u0)
    return (winv[:, None] * L.T) @ invM


def main():
    out_dir = r"c:\projects\startup Source localization\DSG-STGCN-main\MATLAB\generate_brain_data\v3_assets"
    os.makedirs(out_dir, exist_ok=True)

    fs_dir = mne.datasets.fetch_fsaverage(verbose=False)
    subjects_fs = os.path.dirname(fs_dir)
    sdir = str(mne.datasets.sample.data_path(download=False))
    subjects_sample = os.path.join(sdir, "subjects")
    meg_sample = os.path.join(sdir, "MEG", "sample")

    src_fs = mne.read_source_spaces(os.path.join(fs_dir, "bem", "fsaverage-oct-5-src.fif"), verbose=False)
    montage = mne.channels.make_standard_montage("biosemi128")
    ch_names = list(montage.ch_names)
    base_pos = montage.get_positions()["ch_pos"]
    sensor_xyz = np.array([base_pos[c] for c in ch_names], dtype=np.float64)

    # 1. fsaverage nominal 3D surf_ori leadfield (128, 2052, 3) -> [tang1, tang2, normal]
    info_fs = mne.create_info(ch_names=ch_names, sfreq=500.0, ch_types="eeg")
    info_fs.set_montage(montage)
    bem_fs = os.path.join(fs_dir, "bem", "fsaverage-5120-5120-5120-bem-sol.fif")
    fwd_fs = mne.make_forward_solution(info_fs, trans="fsaverage", src=src_fs, bem=bem_fs, meg=False, eeg=True, mindist=5.0, verbose=False)
    fwd_fs_3d = mne.convert_forward_solution(fwd_fs, surf_ori=True, force_fixed=False, use_cps=True, verbose=False)
    L_fs_3d = fwd_fs_3d["sol"]["data"].reshape(128, 2052, 3).astype(np.float64)
    col_norms_raw = np.linalg.norm(L_fs_3d[:, :, 2], axis=0)  # raw normal column norms
    L_nom_fixed = L_fs_3d[:, :, 2] / (col_norms_raw[None, :] + 1e-12)
    L_fs_3d_norm = L_fs_3d / (col_norms_raw[None, :, None] + 1e-12)
    print("L_fs_3d_norm:", L_fs_3d_norm.shape, "L_nom_fixed:", L_nom_fixed.shape)

    # 2. eLORETA operators for L_nom_fixed
    K_0005 = compute_eloreta_1d(L_nom_fixed, 0.005).astype(np.float32)
    K_005 = compute_eloreta_1d(L_nom_fixed, 0.05).astype(np.float32)
    K_025 = compute_eloreta_1d(L_nom_fixed, 0.25).astype(np.float32)
    print("eLORETA operators built:", K_005.shape)

    # 3. 2 perturbed fsaverage 3D leadfields (skull cond + cap shift)
    rng = np.random.default_rng(20261213)
    L_fs_pert_3d = []
    for cond in ([0.33, 0.0045, 0.33], [0.29, 0.0105, 0.29]):
        bm = mne.make_bem_model("fsaverage", ico=4, conductivity=cond, subjects_dir=subjects_fs, verbose=False)
        bs = mne.make_bem_solution(bm, verbose=False)
        rot = Rotation.from_euler("xyz", rng.uniform(-4.0, 4.0, size=3), degrees=True).as_matrix()
        shift = rng.uniform(-0.004, 0.004, size=3)
        ppos = {c: base_pos[c] @ rot.T + shift + rng.normal(0.0, 0.002, size=3) for c in ch_names}
        pmon = mne.channels.make_dig_montage(
            ch_pos=ppos,
            nasion=montage.get_positions()["nasion"],
            lpa=montage.get_positions()["lpa"],
            rpa=montage.get_positions()["rpa"],
            coord_frame="head",
        )
        ip = mne.create_info(ch_names, 500.0, "eeg")
        ip.set_montage(pmon)
        fp = mne.make_forward_solution(ip, trans="fsaverage", src=src_fs, bem=bs, meg=False, eeg=True, mindist=5.0, verbose=False)
        fp3 = mne.convert_forward_solution(fp, surf_ori=True, force_fixed=False, use_cps=True, verbose=False)
        lp = fp3["sol"]["data"].reshape(128, 2052, 3).astype(np.float64)
        lp_norm = lp / (np.linalg.norm(lp[:, :, 2], axis=0)[None, :, None] + 1e-12)
        L_fs_pert_3d.append(lp_norm.astype(np.float32))
    L_fs_pert_3d = np.stack(L_fs_pert_3d, axis=0)
    print("L_fs_pert_3d:", L_fs_pert_3d.shape)

    # 4. Real human 'sample' subject MRI forward model + morph matrix to fsaverage
    # Align biosemi128 fiducials to sample subject's MRI fiducials via sample_audvis_raw.fif dig head frame
    raw = mne.io.read_raw_fif(os.path.join(meg_sample, "sample_audvis_raw.fif"), preload=True, verbose=False)
    events = mne.find_events(raw, stim_channel="STI 014", verbose=False)
    raw_eeg = raw.copy().pick("eeg")
    raw_eeg.interpolate_bads(reset_bads=True, verbose=False)

    # Fit sphere / shift biosemi128 into sample's real head digitization frame
    sample_eeg_xyz = np.array([ch["loc"][:3] for ch in raw_eeg.info["chs"]], dtype=np.float64)
    sample_center = sample_eeg_xyz.mean(axis=0)
    bio_center = sensor_xyz.mean(axis=0)
    scale_ratio = np.mean(np.linalg.norm(sample_eeg_xyz - sample_center, axis=1)) / np.mean(np.linalg.norm(sensor_xyz - bio_center, axis=1))
    bio_in_sample_head = (sensor_xyz - bio_center) * scale_ratio + sample_center

    # Extract sample fiducials in head coordinates from raw_eeg.info['dig']
    fids = {d["ident"]: d["r"] for d in raw_eeg.info["dig"] if d["kind"] == mne.io.constants.FIFF.FIFFV_POINT_CARDINAL}
    sample_mon = mne.channels.make_dig_montage(
        ch_pos={c: bio_in_sample_head[i] for i, c in enumerate(ch_names)},
        nasion=fids[mne.io.constants.FIFF.FIFFV_POINT_NASION],
        lpa=fids[mne.io.constants.FIFF.FIFFV_POINT_LPA],
        rpa=fids[mne.io.constants.FIFF.FIFFV_POINT_RPA],
        coord_frame="head",
    )
    info_samp = mne.create_info(ch_names, 500.0, "eeg")
    info_samp.set_montage(sample_mon)

    src_samp = mne.read_source_spaces(os.path.join(subjects_sample, "sample", "bem", "sample-oct-6-src.fif"), verbose=False)
    bem_samp = os.path.join(subjects_sample, "sample", "bem", "sample-5120-5120-5120-bem-sol.fif")
    trans_samp = os.path.join(meg_sample, "sample_audvis_raw-trans.fif")
    fwd_samp = mne.make_forward_solution(info_samp, trans=trans_samp, src=src_samp, bem=bem_samp, meg=False, eeg=True, mindist=5.0, verbose=False)
    fwd_samp_3d = mne.convert_forward_solution(fwd_samp, surf_ori=True, force_fixed=False, use_cps=True, verbose=False)
    n_samp_src = fwd_samp_3d["nsource"]
    L_samp_3d = fwd_samp_3d["sol"]["data"].reshape(128, n_samp_src, 3).astype(np.float64)
    L_samp_3d_norm = L_samp_3d / (np.linalg.norm(L_samp_3d[:, :, 2], axis=0)[None, :, None] + 1e-12)

    morph = mne.compute_source_morph(src_samp, subject_from="sample", subject_to="fsaverage", src_to=src_fs, subjects_dir=subjects_sample, verbose=False)
    M_samp_to_fs = morph.morph_mat.toarray().astype(np.float32)  # (2052, 8196)
    print("L_samp_3d_norm:", L_samp_3d_norm.shape, "M_samp_to_fs:", M_samp_to_fs.shape)

    # 5. Map real 60-ch sample EEG background (500 Hz) onto 128 biosemi scalp coords via spherical spline
    # Project both onto unit sphere around sample_center for exact spherical spline mapping
    pos_from = sample_eeg_xyz - sample_center
    pos_from /= np.linalg.norm(pos_from, axis=1, keepdims=True)
    pos_to = bio_in_sample_head - sample_center
    pos_to /= np.linalg.norm(pos_to, axis=1, keepdims=True)
    W_60_to_128 = _make_interpolation_matrix(pos_from, pos_to).astype(np.float32)  # (128, 60)

    raw_eeg_500 = raw_eeg.copy().resample(500.0, verbose=False)
    real_bg_500 = (W_60_to_128 @ raw_eeg_500.get_data()).astype(np.float32)  # (128, ~138850)
    print("Real human background 500Hz shape:", real_bg_500.shape)

    # 6. Extract real evoked auditory/visual ERPs mapped to biosemi128 (0.5-45 Hz, CAR, 100 Hz)
    raw_ev = raw_eeg.copy().filter(0.5, 45.0, verbose=False).set_eeg_reference("average", verbose=False)
    event_id = {"Auditory/Left": 1, "Auditory/Right": 2, "Visual/Left": 3, "Visual/Right": 4}
    epochs = mne.Epochs(raw_ev, events, event_id=event_id, tmin=-0.2, tmax=0.8, baseline=(-0.2, 0.0), preload=True, verbose=False)
    epochs_100 = epochs.copy().resample(100.0, verbose=False)

    evoked_eeg = {}
    for name in event_id:
        ev = epochs_100[name].average()
        ev_128 = W_60_to_128 @ ev.data  # (128, 100)
        ev_128 -= ev_128.mean(axis=0, keepdims=True)
        evoked_eeg[name.replace("/", "_")] = ev_128[:, :100].astype(np.float32)

    # Load reference fsaverage stc from sample (MEG+EEG ground reference)
    stc_aud_l = mne.read_source_estimate(os.path.join(meg_sample, "fsaverage_audvis-meg-eeg-lh.stc"))
    # Interpolate/align info
    np.savez(
        os.path.join(out_dir, "v3_assets.npz"),
        L_nom_fixed=L_nom_fixed.astype(np.float32),
        L_fs_3d_norm=L_fs_3d_norm.astype(np.float32),
        L_fs_pert_3d=L_fs_pert_3d,
        L_samp_3d_norm=L_samp_3d_norm.astype(np.float32),
        M_samp_to_fs=M_samp_to_fs,
        col_norms_raw=col_norms_raw.astype(np.float32),
        sensor_xyz=sensor_xyz.astype(np.float32),
        K_0005=K_0005,
        K_005=K_005,
        K_025=K_025,
        real_bg_500=real_bg_500,
        stc_aud_l_data=stc_aud_l.data.astype(np.float32),
        **{f"evoked_{k}": v for k, v in evoked_eeg.items()},
    )
    print("Saved v3_assets.npz successfully to", out_dir)


if __name__ == "__main__":
    main()
