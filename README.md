# Ellosyn Omni-1 — Hybrid eLORETA + Deep Learning EEG Source Localization

**Ellosyn Omni-1** is a clinical EEG Source Imaging (ESI) prototype and reproducible experimental pipeline combining classical **eLORETA** inverse operators (`K_0005`, `K_005`, `K_025`) with **`OmniNet-ESI`**, a physics-informed spatio-temporal cortical graph neural network (`10,466` parameters) over `2,052` FreeSurfer `fsaverage` cortical dipoles and `128` BioSemi scalp channels.

## Repository Structure

- **`frontend/`** — React + Vite + Three.js clinical workstation UI:
  - BESA-style EEG waveform review (`Butterfly + GFP` & unclipped `Stacked` modes, fixed/auto `µV` sensitivity, `Neg↑ / Pos↑` polarity, DSP bandpass/notch/CAR controls)
  - Guided click-and-drag time-slice selection (`>= 0.20 s`) driving both solvers
  - Single-solver and **3-Panel Comparison** mini windows (Classical `eLORETA` 3D Brain, `OmniNet-ESI` 3D Brain, side-by-side 2D Axial MNI152 MRI slices, and quantitative geodesic/EMD/correlation deltas) with frame-by-frame slice playback
- **`backend/`** — FastAPI inference & patient data service (`app.py`), long-recording HDF5 generator (`generate_long_patients.py`), MNE real-human sample exporter (`export_real_patient.py`), and MNI152 T1 MRI volume (`assets/mni152_t1.nii.gz`)
- **`ellosyn-esi/`** — `OmniNetESI` PyTorch architecture (`src/model.py`), `PhysicsInformedESILoss` (`src/losses.py`), training/evaluation pipelines (`src/train.py`, `src/eval_omninet.py`), checkpoints (`checkpoints/omninet_final_v3.pt`), ONNX/OpenVINO exports (`exports/`), and benchmark JSON/CSV reports (`results/`)
- **`scripts/`** — MNE-Python forward modeling, `500 Hz -> 100 Hz` DSP simulation, and verification utilities
- **`DSG-STGCN-main/MATLAB/`** — Cortical forward/simulation MATLAB scripts (`compute_eloreta_1d.m`, `generate_v2_dataset.m`)
- **`manual_test_patients/`** — Instructions for generating/uploading standalone local `.h5` test recordings

*(Large `.mat`, `.h5`, and `.zip` datasets are excluded via `.gitignore`; `manual_test_patients/README.txt` and `backend/export_real_patient.py` document local dataset generation.)*

## Quantitative Highlights (`v2` & `v3_realistic` Benchmarks)

Evaluated via `ellosyn-esi/results/ieee_main_table.json` (`OmniNet-ESI`, `omninet_final_v3.pt`, epoch 16):

| Split | eLORETA GLE / EMD (mm) | OmniNet-ESI GLE / EMD (mm) | Mean Pearson `r` (eLORETA -> OmniNet-ESI) |
| :--- | :---: | :---: | :---: |
| `v2/bench_ipsilateral_close` (`200`) | `24.08` / `47.56` | **`9.51`** / **`16.45`** | `0.7726` -> **`0.7986`** |
| `v2/bench_unequal_deep_superficial` (`200`) | `25.70` / `53.44` | **`14.90`** / **`40.82`** | `0.8717` -> `0.8711` |
| `v2/bench_spikes_snr10` (`200`) | `34.75` / `56.84` | **`32.11`** / **`41.29`** | `0.7810` -> **`0.8060`** |
| `v3_realistic/test_v3_mixed` (`800`) | `41.16` / `67.64` | **`38.49`** / **`51.95`** | `0.7104` -> **`0.7627`** |
| `v3_realistic/bench_v3_hardware_faults` (`200`) | `42.37` / `68.25` | **`37.52`** / **`53.68`** | `0.7484` -> **`0.7826`** |
| `v3_realistic/bench_v3_cross_subject_sample` (`200`) | **`39.02`** / `64.11` | `40.02` / **`50.85`** | `0.7746` -> **`0.7971`** |

Zero-shot `64-ch` montage evaluation (`ablation_64ch.json`, operator hot-swap via `set_operators()`) maintains `35.84 mm` GLE / `49.78 mm` EMD on `v2/test_v2_mixed` vs `39.32 mm` / `65.94 mm` for `eLORETA-64`.

## Local Quickstart

```powershell
# 1. Build frontend production bundle
cd frontend
npm install
npm run build
cd ..

# 2. Install backend dependencies & launch FastAPI server
pip install -r backend/requirements.txt
python backend/app.py
```

Open `http://127.0.0.1:8000` in your browser. Use `backend/generate_long_patients.py` to synthesize local continuous patient `.h5` recordings or `backend/export_real_patient.py` to convert MNE `sample_audvis_raw.fif` into a local `128-ch` HDF5 test file.
