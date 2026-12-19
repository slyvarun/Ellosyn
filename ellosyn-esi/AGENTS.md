# AGENTS.md — Ellosyn Omni-1 (`ellosyn-esi`) Master Rules

## Mission & Strict Scope
You are building the **Ellosyn Omni-1** hybrid EEG Source Imaging (`eLORETA + Deep Learning`) software prototype and reproducible IEEE experimental pipeline.
- **ONLY** work on tasks checked as active (`[ ]`) in `AGENDA.md`.
- **DO NOT** regenerate, modify, move, or overwrite any files inside `C:/projects/startup Source localization/kaggle_dataset/`. That dataset (`v2/` and `v3_realistic/`) is **FROZEN v1.0**.
- **DO NOT** build web UIs, React dashboards, or cloud services until Phase 4 is completed.

## Mandatory Pre-Flight Protocol
1. Read `AGENDA.md` to locate the next unchecked task.
2. Read `DATA_CONTRACT.md` to verify exact tensor shapes and `.mat` / HDF5 keys.
3. Load the matching skill in `.agent/skills/` before writing physics, evaluation, or MNE validation code.
4. Inspect actual HDF5/.mat keys in `kaggle_dataset/` with a read-only check before running training.

## Hardware & Memory Constraints
- **Target Machine:** Windows 11, Intel Core Ultra 5 125H, 16 GB RAM, Intel Arc iGPU (plus optional Google Colab GPU for training).
- **Memory Rule:** Never load all 14,300 trials (`11.56 GiB`) or cache `K @ Y` to disk/RAM. Use lazy `h5py` indexing and on-the-fly `float32` matrix multiplication.
- **Reproducibility:** Set `seed=42` across PyTorch, NumPy, and Python in every script. Save all metrics to `results/*.json` and `results/*.csv`.
