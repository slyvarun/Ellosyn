import os
import numpy as np
import scipy.io as sio
from scipy.sparse import csc_matrix
from scipy.sparse.csgraph import shortest_path
import mne

def main():
    out_dir = r"c:\projects\startup Source localization\DSG-STGCN-main\MATLAB\generate_brain_data\2052_files"
    os.makedirs(out_dir, exist_ok=True)

    fs_dir = mne.datasets.fetch_fsaverage(verbose=False)
    subjects_dir = os.path.dirname(fs_dir)
    bem_dir = os.path.join(fs_dir, "bem")

    # Use fsaverage oct-5 source space (1026 vertices per hemisphere = 2052 total)
    oct5_path = os.path.join(bem_dir, "fsaverage-oct-5-src.fif")
    if os.path.exists(oct5_path):
        src = mne.read_source_spaces(oct5_path)
    else:
        src = mne.setup_source_space("fsaverage", spacing="oct5", subjects_dir=subjects_dir, add_dist=True)

    # Ensure patch info / use_tris exist
    if src[0].get("use_tris") is None:
        src = mne.add_source_space_distances(src, dist_limit=0.05)

    lh_n = len(src[0]["vertno"])
    rh_n = len(src[1]["vertno"])
    print(f"Loaded source space: LH={lh_n}, RH={rh_n}, total={lh_n + rh_n}")
    assert lh_n == 1026 and rh_n == 1026, f"Expected 1026 per hemi, got {lh_n}, {rh_n}"

    # Build 128-channel EEG montage & forward solution
    montage = mne.channels.make_standard_montage("biosemi128")
    info = mne.create_info(ch_names=montage.ch_names, sfreq=500.0, ch_types="eeg")
    info.set_montage(montage)

    bem_sol = os.path.join(bem_dir, "fsaverage-5120-5120-5120-bem-sol.fif")
    fwd = mne.make_forward_solution(
        info,
        trans="fsaverage",
        src=src,
        bem=bem_sol,
        meg=False,
        eeg=True,
        mindist=5.0,
        verbose=False,
    )
    fwd_fixed = mne.convert_forward_solution(
        fwd, surf_ori=True, force_fixed=True, use_cps=True, verbose=False
    )
    leadfield = fwd_fixed["sol"]["data"].astype(np.float64) * 1000.0  # shape (128, 2052)
    print(f"Leadfield shape: {leadfield.shape}")
    assert leadfield.shape == (128, 2052)

    sio.savemat(os.path.join(out_dir, "new_leadfield.mat"), {"leadfield": leadfield})

    # Convert src[0], src[1] to MATLAB-compatible structs (1-based indices)
    def to_mat_src(s):
        return {
            "rr": s["rr"].astype(np.float64),
            "inuse": s["inuse"].astype(np.float64).reshape(1, -1),
            "use_tris": (s["use_tris"] + 1).astype(np.float64),
            "vertno": (s["vertno"] + 1).astype(np.float64).reshape(1, -1),
            "pinfo": np.arange(1, len(s["vertno"]) + 1, dtype=np.float64).reshape(-1, 1),
        }

    sio.savemat(os.path.join(out_dir, "src_1.mat"), {"src_1": to_mat_src(src[0])})
    sio.savemat(os.path.join(out_dir, "src_2.mat"), {"src_2": to_mat_src(src[1])})

    # Build sparse neighbor adjacency matrix matching get_source_neighbor_matrix.m
    rr_used = np.vstack([
        src[0]["rr"][src[0]["inuse"].astype(bool)],
        src[1]["rr"][src[1]["inuse"].astype(bool)],
    ])
    nsource = rr_used.shape[0]
    G = np.zeros((nsource, nsource), dtype=np.float64)
    G_weighted = np.zeros((nsource, nsource), dtype=np.float64)

    for hemi_idx, offset in [(0, 0), (1, lh_n)]:
        vertno = src[hemi_idx]["vertno"]
        use_tris = src[hemi_idx]["use_tris"]
        vert_to_local = {int(v): i for i, v in enumerate(vertno)}
        for tri in use_tris:
            idx = [vert_to_local[int(v)] + offset for v in tri if int(v) in vert_to_local]
            for a in range(len(idx)):
                for b in range(a + 1, len(idx)):
                    u, v = idx[a], idx[b]
                    G[u, v] = 1.0
                    G[v, u] = 1.0
                    dist = float(np.linalg.norm(rr_used[u] - rr_used[v]))
                    G_weighted[u, v] = dist
                    G_weighted[v, u] = dist

    G_sparse = csc_matrix(G)
    Gw_sparse = csc_matrix(G_weighted)
    # All-pairs shortest path in mm (matches graphallshortestpaths(G_weighted) * 1000)
    G_short_dist_mat = shortest_path(Gw_sparse, directed=False, unweighted=False) * 1000.0

    sio.savemat(
        os.path.join(out_dir, "G_short_dist_mat.mat"),
        {
            "src_graph_binary": G_sparse,
            "src_graph_weighted": Gw_sparse,
            "G_short_dist_mat": G_short_dist_mat,
        },
    )
    print(f"Saved all 2052_files to {out_dir}")


if __name__ == "__main__":
    main()
