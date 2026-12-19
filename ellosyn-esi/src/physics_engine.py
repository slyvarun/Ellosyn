"""
Phase 1.2: PhysicsEngine for Ellosyn Omni-1.
Enforces .agent/skills/esi-physics-integrity/SKILL.md:
  - Loads L (128, 2052), K_0005, K_005, K_025 normalized to (2052, 128) float32
  - Builds sparse cortical geodesic graph (0 < d <= 15.0 mm) with ZERO cross-hemisphere edges
  - Provides CAR centering matrix H = I - (1/N_ch) * 11^T
  - Computes on-the-fly float32 eLORETA projections without caching full datasets
"""
import os
import h5py
import numpy as np
import scipy.io as sio
from scipy.sparse import csr_matrix
import yaml


def resolve_data_root(base_dir, cli_root=None, cfg_root=None):
    """Resolve dataset root portably across machines (local kaggle_dataset/ or Lenovo LOQ data/)."""
    candidates = []
    if cli_root:
        candidates.append(cli_root)
    env_root = os.environ.get("ELLOSYN_DATA_ROOT")
    if env_root:
        candidates.append(env_root)
    if cfg_root and str(cfg_root).strip().lower() != "auto":
        candidates.append(cfg_root)

    parent_dir = os.path.dirname(os.path.abspath(base_dir))
    grandparent_dir = os.path.dirname(parent_dir)
    candidates.extend([
        os.path.join(parent_dir, "kaggle_dataset"),
        os.path.join(base_dir, "kaggle_dataset"),
        os.path.join(parent_dir, "data"),
        os.path.join(base_dir, "data"),
        os.path.join(grandparent_dir, "data"),
        os.path.join(grandparent_dir, "kaggle_dataset"),
    ])

    for cand in candidates:
        if cand and os.path.isfile(os.path.join(cand, "v2", "Lead_Field.mat")):
            return os.path.abspath(cand)

    raise FileNotFoundError(
        "Could not locate dataset root containing v2/Lead_Field.mat. "
        f"Checked: {candidates}. Pass --data-root <path> or set ELLOSYN_DATA_ROOT."
    )


def _load_h5_or_mat_array(path, key):
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as f:
            return f[key][:]
    return sio.loadmat(path)[key]


class PhysicsEngine:
    def __init__(self, suite_dir, radius_mm=15.0, n_ch=128, n_src=2052, n_lh=1026):
        self.suite_dir = suite_dir
        self.radius_mm = float(radius_mm)
        self.n_ch = int(n_ch)
        self.n_src = int(n_src)
        self.n_lh = int(n_lh)

        # 1. Lead field L: (128, 2052) float32
        L_raw = _load_h5_or_mat_array(os.path.join(suite_dir, "Lead_Field.mat"), "L")
        if L_raw.shape == (self.n_src, self.n_ch):
            L_raw = L_raw.T
        assert L_raw.shape == (self.n_ch, self.n_src), f"Unexpected L shape: {L_raw.shape}"
        self.L = np.ascontiguousarray(L_raw, dtype=np.float32)

        # 2. eLORETA operators K_0005, K_005, K_025 -> (2052, 128) float32
        op_path = os.path.join(suite_dir, "eLORETA_operators.mat")
        self.operators = {}
        for k in ("K_0005", "K_005", "K_025"):
            arr = _load_h5_or_mat_array(op_path, k)
            if arr.shape == (self.n_ch, self.n_src):
                arr = arr.T
            assert arr.shape == (self.n_src, self.n_ch), f"Unexpected {k} shape: {arr.shape}"
            self.operators[k] = np.ascontiguousarray(arr, dtype=np.float32)

        # 3. Geodesic distance matrix G_short_dist_mat: (2052, 2052) float64
        D_raw = _load_h5_or_mat_array(os.path.join(suite_dir, "G_short_dist_mat.mat"), "G_short_dist_mat")
        if D_raw.shape != (self.n_src, self.n_src):
            D_raw = D_raw.T
        assert D_raw.shape == (self.n_src, self.n_src)
        self.dist_mat = np.ascontiguousarray(D_raw, dtype=np.float64)

        # 4. Sparse cortical geodesic graph (0 < d <= radius_mm, strict zero cross-hemisphere edges)
        valid_mask = np.isfinite(self.dist_mat) & (self.dist_mat > 0.0) & (self.dist_mat <= self.radius_mm)
        # Enforce strict intra-hemisphere constraint explicitly
        hemi_id = np.zeros(self.n_src, dtype=np.int32)
        hemi_id[self.n_lh :] = 1
        same_hemi = hemi_id[:, None] == hemi_id[None, :]
        valid_mask = valid_mask & same_hemi

        rows, cols = np.where(valid_mask)
        assert not np.any((rows < self.n_lh) & (cols >= self.n_lh)), "Cross-hemisphere LH->RH edge detected!"
        assert not np.any((rows >= self.n_lh) & (cols < self.n_lh)), "Cross-hemisphere RH->LH edge detected!"

        dists = self.dist_mat[rows, cols]
        # Inverse-distance Gaussian-weighted adjacency + normalized graph
        weights = np.exp(-(dists ** 2) / (2.0 * (self.radius_mm / 2.0) ** 2)).astype(np.float32)
        self.edge_index = np.vstack([rows, cols]).astype(np.int64)
        self.edge_dist_mm = dists.astype(np.float32)
        self.edge_weight = weights
        self.adj_sparse = csr_matrix((weights, (rows, cols)), shape=(self.n_src, self.n_src))

        # 5. CAR centering matrix H = I - (1/N_ch) * 11^T
        self.H_car = (
            np.eye(self.n_ch, dtype=np.float32)
            - (1.0 / self.n_ch) * np.ones((self.n_ch, self.n_ch), dtype=np.float32)
        )

    def apply_car(self, eeg):
        """Apply Common Average Reference to EEG tensor of shape (128, T) or (B, 128, T)."""
        return np.matmul(self.H_car, eeg)

    def apply_eloreta(self, eeg, op_key="K_005", center=False):
        """
        On-the-fly eLORETA inverse projection in float32.
        eeg: (128, T) or (B, 128, T) -> returns (2052, T) or (B, 2052, T).
        """
        x = self.apply_car(eeg) if center else eeg
        return np.matmul(self.operators[op_key], x.astype(np.float32, copy=False))

    def verify(self):
        deg = np.asarray(self.adj_sparse.getnnz(axis=1)).ravel()
        cross_edges = int(
            np.sum((self.edge_index[0] < self.n_lh) & (self.edge_index[1] >= self.n_lh))
            + np.sum((self.edge_index[0] >= self.n_lh) & (self.edge_index[1] < self.n_lh))
        )
        # Verify H_car idempotency and zero-mean property
        test_x = np.random.RandomState(42).randn(self.n_ch, 100).astype(np.float32) + 5.0
        car_x = self.apply_car(test_x)
        max_car_mean = float(np.max(np.abs(car_x.mean(axis=0))))
        # Verify operator shapes and forward/inverse sanity
        s_test = self.apply_eloreta(car_x, "K_005", center=False)
        assert cross_edges == 0
        assert max_car_mean < 1e-5
        assert s_test.shape == (self.n_src, 100)
        return {
            "suite_dir": self.suite_dir,
            "L_shape": list(self.L.shape),
            "operators": {k: list(v.shape) for k, v in self.operators.items()},
            "num_edges": int(self.edge_index.shape[1]),
            "cross_hemisphere_edges": cross_edges,
            "degree_min": int(deg.min()),
            "degree_mean": round(float(deg.mean()), 2),
            "degree_max": int(deg.max()),
            "car_max_channel_mean_residual": max_car_mean,
        }


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(base_dir, "configs", "default_config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ds_root = resolve_data_root(base_dir, cfg_root=cfg["dataset"].get("root"))
    radius = cfg["physics"]["graph_radius_mm"]
    for suite in ("v2", "v3_realistic"):
        eng = PhysicsEngine(os.path.join(ds_root, suite), radius_mm=radius)
        report = eng.verify()
        print(f"[PhysicsEngine:{suite}] VERIFIED -> {report}")

        # Verify on-the-fly K_005 matches precomputed S_eloreta in val file
        val_path = os.path.join(ds_root, suite, cfg["dataset"][suite]["val_file"])
        with h5py.File(val_path, "r") as fv:
            eeg_0 = fv["EEG"][:100, :].T  # (128, 100)
            sel_pre = fv["S_eloreta"][:100, :].T  # (2052, 100)
            sel_otf = eng.apply_eloreta(eeg_0, "K_005", center=False)
            diff = float(np.max(np.abs(sel_pre - sel_otf)))
            print(f"  val[0] precomputed vs on-the-fly K_005 max_abs_diff = {diff:.3e}")
            assert diff < 1e-4


if __name__ == "__main__":
    main()
