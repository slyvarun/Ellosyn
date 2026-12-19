# Ellosyn Omni-1 (`ellosyn-esi`)

Hybrid EEG Source Imaging (`eLORETA + Deep Learning`) research & edge-inference workspace.

## Quick Setup on Lenovo LOQ (RTX 3050)

1. Extract `ellosyn-esi.zip` next to your existing `data/` folder (so `data/` and `ellosyn-esi/` sit in the same parent folder, **or** move `data/` inside `ellosyn-esi/data/`).
   - Data path auto-resolves across `--data-root`, `$env:ELLOSYN_DATA_ROOT`, `../kaggle_dataset`, `../data`, and `./data` (configured via `configs/default_config.yaml`).
2. Run the environment setup script inside `ellosyn-esi/`:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\setup_lenovo_loq.ps1
   .\.venv\Scripts\Activate.ps1
   ```
3. Verify schema & physics:
   ```powershell
   python src/inspect_schema.py
   python src/physics_engine.py
   ```

## Folder Layout
- `src/` — Dataset loader, physics engine, baseline evaluation, loss, model, and training scripts.
- `configs/default_config.yaml` — Portable dataset & evaluation settings.
- `checkpoints/` — Saved model checkpoints (`omninet_stage1_v2.pt`, `omninet_final_v3.pt`).
- `exports/` — ONNX export (`omninet_final_v3.onnx`).
- `results/` — Classical eLORETA baselines (`baseline_eloreta.json/.csv`) & Lenovo LOQ benchmark tables (`ieee_main_table.csv/.json`, `baseline_eloreta_loq.json`).
- `.agent/skills/` — ESI & scientific skills (`esi-physics-integrity`, `esi-benchmark-reporter`, `mne-real-data-validation`, `neurokit2`, `scientific-visualization`, `scientific-writing`).
- `.agents/skills/` — Concise response/review/commit skills (`caveman`, `caveman-commit`, `caveman-review`).
- `train_lenovo_loq.ipynb` — Standalone training notebook.

> **Important Note for `checkpoints/omninet_final_v3.pt`:**  
> `checkpoints/omninet_final_v3.pt` uses the `184,093`-parameter U-Net architecture trained on the Lenovo LOQ (`sensor_calib`, `enc1/2`, `bottleneck`, `dec1/2`, `gate_graph`), whereas `src/model.py` currently contains the initial `10,466`-parameter `CorticalGraphBlock` architecture. Copy your updated LOQ `.py`/`.ipynb` model definition into `src/model.py` on the Lenovo laptop before resuming/evaluating `omninet_final_v3.pt` in PyTorch.
