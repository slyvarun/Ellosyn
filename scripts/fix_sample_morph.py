import os
import numpy as np
import mne

v3_npz = r"c:\projects\startup Source localization\DSG-STGCN-main\MATLAB\generate_brain_data\v3_assets\v3_assets.npz"
data = dict(np.load(v3_npz))

fs_dir = mne.datasets.fetch_fsaverage(verbose=False)
src_fs = mne.read_source_spaces(os.path.join(fs_dir, "bem", "fsaverage-oct-5-src.fif"), verbose=False)

sdir = str(mne.datasets.sample.data_path(download=False))
subjects_sample = os.path.join(sdir, "subjects")
meg_sample = os.path.join(sdir, "MEG", "sample")

montage = mne.channels.make_standard_montage("biosemi128")
ch_names = list(montage.ch_names)
base_pos = montage.get_positions()["ch_pos"]
sensor_xyz = np.array([base_pos[c] for c in ch_names], dtype=np.float64)

raw = mne.io.read_raw_fif(os.path.join(meg_sample, "sample_audvis_raw.fif"), preload=False, verbose=False)
raw.pick("eeg")
sample_eeg_xyz = np.array([ch["loc"][:3] for ch in raw.info["chs"]], dtype=np.float64)
sample_center = sample_eeg_xyz.mean(axis=0)
bio_center = sensor_xyz.mean(axis=0)
scale_ratio = np.mean(np.linalg.norm(sample_eeg_xyz - sample_center, axis=1)) / np.mean(np.linalg.norm(sensor_xyz - bio_center, axis=1))
bio_in_sample_head = (sensor_xyz - bio_center) * scale_ratio + sample_center
fids = {d["ident"]: d["r"] for d in raw.info["dig"] if d["kind"] == mne.io.constants.FIFF.FIFFV_POINT_CARDINAL}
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

# Compute exact keep_idx (length 7498 inside 8196) and morph directly from fwd_samp['src']
lh_orig = list(src_samp[0]["vertno"])
rh_orig = list(src_samp[1]["vertno"])
lh_fwd = set(int(v) for v in fwd_samp["src"][0]["vertno"])
rh_fwd = set(int(v) for v in fwd_samp["src"][1]["vertno"])
keep_mask = np.array([int(v) in lh_fwd for v in lh_orig] + [int(v) in rh_fwd for v in rh_orig], dtype=bool)
keep_idx = np.where(keep_mask)[0].astype(np.int32)
print("keep_idx len:", len(keep_idx), "expected:", data["L_samp_3d_norm"].shape[1])
assert len(keep_idx) == data["L_samp_3d_norm"].shape[1]

morph = mne.compute_source_morph(fwd_samp["src"], subject_from="sample", subject_to="fsaverage", src_to=src_fs, subjects_dir=subjects_sample, verbose=False)
M_samp_to_fs = morph.morph_mat.toarray().astype(np.float32)
print("Aligned M_samp_to_fs:", M_samp_to_fs.shape)
assert M_samp_to_fs.shape == (2052, len(keep_idx))

data["M_samp_to_fs"] = M_samp_to_fs
data["sample_keep_idx"] = keep_idx
np.savez(v3_npz, **data)
print("Updated v3_assets.npz with aligned M_samp_to_fs and sample_keep_idx.")
