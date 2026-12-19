"""
Lazy HDF5 PyTorch Dataset for frozen kaggle_dataset v1.0 (v2 & v3_realistic).
Strictly obeys AGENTS.md & .agent/skills/esi-physics-integrity/SKILL.md:
  - Never loads full shards or caches K @ Y into RAM/disk
  - Never mixes val/ or test/ shards into training dataloaders
  - Slices (N*100, 128) EEG and (N*100, 2052) source into (128, 100) and (2052, 100) float32 tensors
"""
import glob
import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class ESIDataset(Dataset):
    def __init__(self, mat_paths, split="train", nt=100, n_ch=128, n_src=2052):
        self.nt = int(nt)
        self.n_ch = int(n_ch)
        self.n_src = int(n_src)
        self.split = split

        if isinstance(mat_paths, str):
            paths = sorted(glob.glob(mat_paths))
        else:
            paths = sorted(list(mat_paths))

        assert len(paths) > 0, f"No dataset files matched for split={split}: {mat_paths}"

        # Enforce zero val/test leakage into training dataloaders
        if split == "train":
            for p in paths:
                norm_p = p.replace("\\", "/").lower()
                assert "/val/" not in norm_p and "/test/" not in norm_p, (
                    f"Data leakage blocked: {p} cannot be loaded in train split!"
                )

        self.paths = paths
        self.index = []
        for p in self.paths:
            with h5py.File(p, "r") as f:
                n_samples = int(f["EEG"].shape[0])
                assert f["EEG"].shape[1] == self.n_ch, f"Expected {self.n_ch} ch, got {f['EEG'].shape}"
                assert f["source"].shape[1] == self.n_src, f"Expected {self.n_src} src, got {f['source'].shape}"
                n_trials = n_samples // self.nt
            for t in range(n_trials):
                self.index.append((p, t))

        self._handles = {}

    def _get_handle(self, path):
        pid = os.getpid()
        key = (pid, path)
        if key not in self._handles:
            self._handles[key] = h5py.File(path, "r", rdcc_nbytes=16 * 1024 * 1024, rdcc_nslots=10007)
        return self._handles[key]

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_handles"] = {}
        return state

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        path, trial_idx = self.index[idx]
        f = self._get_handle(path)
        s0 = trial_idx * self.nt
        s1 = s0 + self.nt

        # HDF5 stores (N_trials*100, ch/src); transpose to (128, 100) and (2052, 100) float32
        eeg = np.ascontiguousarray(f["EEG"][s0:s1, :].T, dtype=np.float32)
        src = np.ascontiguousarray(f["source"][s0:s1, :].T, dtype=np.float32)

        return torch.from_numpy(eeg), torch.from_numpy(src)

    def close(self):
        for h in self._handles.values():
            try:
                h.close()
            except Exception:
                pass
        self._handles.clear()
