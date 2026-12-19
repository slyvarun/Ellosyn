import os
import numpy as np
import scipy.io as sio
from scipy.spatial.transform import Rotation
import mne


def main():
    out_dir = r"c:\projects\startup Source localization\DSG-STGCN-main\MATLAB\generate_brain_data\2052_files"
    fs_dir = mne.datasets.fetch_fsaverage(verbose=False)
    bem_dir = os.path.join(fs_dir, "bem")

    src = mne.read_source_spaces(os.path.join(bem_dir, "fsaverage-oct-5-src.fif"), verbose=False)
    montage = mne.channels.make_standard_montage("biosemi128")
    base_pos = montage.get_positions()["ch_pos"]
    ch_names = list(montage.ch_names)

    # Nominal fsaverage BEM (default MNE conductivities: 0.3, 0.006, 0.3)
    bem_nom = os.path.join(bem_dir, "fsaverage-5120-5120-5120-bem-sol.fif")
    info_nom = mne.create_info(ch_names=ch_names, sfreq=500.0, ch_types="eeg")
    info_nom.set_montage(montage)
    fwd_nom = mne.make_forward_solution(
        info_nom, trans="fsaverage", src=src, bem=bem_nom, meg=False, eeg=True, mindist=5.0, verbose=False
    )
    fwd_nom_fixed = mne.convert_forward_solution(fwd_nom, surf_ori=True, force_fixed=True, use_cps=True, verbose=False)
    L_nom_raw = fwd_nom_fixed["sol"]["data"].astype(np.float64)
    raw_col_norms = np.linalg.norm(L_nom_raw, axis=0)  # reflects physical dipole depth & orientation

    # Also save sensor coordinates (for realistic frontal/temporal artifact topography)
    sensor_xyz = np.array([base_pos[c] for c in ch_names], dtype=np.float64)

    # Generate 4 physically perturbed leadfields (shifted/rotated EEG cap + jitter + skull conductivity shift)
    rng = np.random.default_rng(20261212)
    surf_file = os.path.join(bem_dir, "fsaverage-5120-5120-5120-bem.fif")
    bem_surfs = mne.read_bem_surfaces(surf_file, verbose=False)

    perturbed_list = []
    # 4 realistic skull conductivities (nominal is 0.006 S/m)
    cond_variants = [
        [0.33, 0.0042, 0.33],
        [0.30, 0.0090, 0.30],
        [0.28, 0.0120, 0.28],
        [0.35, 0.0050, 0.35],
    ]

    for k, cond in enumerate(cond_variants):
        bem_model = mne.make_bem_model(
            subject="fsaverage", ico=4, conductivity=cond,
            subjects_dir=os.path.dirname(fs_dir), verbose=False
        )
        bem_sol_k = mne.make_bem_solution(bem_model, verbose=False)

        # Perturb cap: random rotation (3-5 deg), translation (3-6 mm), per-electrode jitter (2 mm)
        rot = Rotation.from_euler("xyz", rng.uniform(-5.0, 5.0, size=3), degrees=True).as_matrix()
        shift = rng.uniform(-0.005, 0.005, size=3)
        pert_pos = {}
        for ch in ch_names:
            p = base_pos[ch] @ rot.T + shift + rng.normal(0.0, 0.002, size=3)
            pert_pos[ch] = p
        pert_montage = mne.channels.make_dig_montage(
            ch_pos=pert_pos,
            nasion=montage.get_positions()["nasion"],
            lpa=montage.get_positions()["lpa"],
            rpa=montage.get_positions()["rpa"],
            coord_frame="head",
        )
        info_k = mne.create_info(ch_names=ch_names, sfreq=500.0, ch_types="eeg")
        info_k.set_montage(pert_montage)

        fwd_k = mne.make_forward_solution(
            info_k, trans="fsaverage", src=src, bem=bem_sol_k, meg=False, eeg=True, mindist=5.0, verbose=False
        )
        fwd_k_fixed = mne.convert_forward_solution(fwd_k, surf_ori=True, force_fixed=True, use_cps=True, verbose=False)
        L_k = fwd_k_fixed["sol"]["data"].astype(np.float64)
        # Column-normalize identically to L_nom (so magnitude mismatch is directional/geometric, not trivial scale)
        L_k_norm = L_k / (np.linalg.norm(L_k, axis=0, keepdims=True) + 1e-12)
        perturbed_list.append(L_k_norm)
        rel_diff = np.linalg.norm(L_k_norm - (L_nom_raw / np.linalg.norm(L_nom_raw, axis=0, keepdims=True))) / np.linalg.norm(L_nom_raw / np.linalg.norm(L_nom_raw, axis=0, keepdims=True))
        print(f"Perturbed L_{k+1} (cond={cond}): relative Frobenius diff = {rel_diff:.4f}")

    L_pert = np.stack(perturbed_list, axis=0)  # (4, 128, 2052)
    sio.savemat(
        os.path.join(out_dir, "perturbed_leadfields.mat"),
        {
            "L_pert": L_pert,
            "raw_col_norms": raw_col_norms.reshape(1, -1),
            "sensor_xyz": sensor_xyz,
        },
    )
    print("Saved perturbed_leadfields.mat successfully.")


if __name__ == "__main__":
    main()
