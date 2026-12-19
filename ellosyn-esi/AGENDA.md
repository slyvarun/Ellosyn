# AGENDA.md — Execution Checklist

Work strictly in sequential order. Mark `[x]` only after running verification and saving outputs.

## Phase 1: Schema Verification & Classical Baselines (Completed)
- [x] **1.1 Inspect Dataset Keys:** Run a read-only inspection script on `v2/train/*.mat`, `v3_realistic/train/*.mat`, `Lead_Field.mat`, `G_short_dist_mat.mat`, and `eLORETA_operators.mat` to confirm exact array keys and shapes (`(128, 100)` EEG, `(2052, 100)` sources).
- [x] **1.2 Physics & Graph Verification:** Verify `PhysicsEngine` loads `K_0005`, `K_005`, `K_025`, builds the sparse geodesic graph (`radius <= 15 mm`, zero cross-hemisphere edges), and applies `CAR` centering.
- [x] **1.3 Classical Baseline Table:** Run `src/evaluate.py` to compute `eLORETA (lambda=0.05)` GLE (mm), Cortical EMD (mm), and Temporal Pearson `r` across all `v2` and `v3_realistic` test/benchmark splits. Save to `results/baseline_eloreta.json`.

## Phase 2: Hybrid Model Training (`OmniNet-ESI`)
- [x] **2.1 Smoke Test:** Run 1 batch forward + backward pass of `OmniNetESI` + `PhysicsInformedESILoss` verifying zero NaNs and peak RAM usage under 4 GB.
- [x] **2.2 Stage 1 Training (`v2/train`):** Train for 25 epochs on `v2` (6,000 trials), validating on `v2/val` (600 trials). Save `checkpoints/omninet_stage1_v2.pt`.
- [x] **2.3 Stage 2 Leadfield Perturbation Fine-Tune:** Fine-tune with `L_pert_1..4` (if present in `v2/`) to harden against skull/cap mismatch. *(Verified `L_pert_1..4` not separate in `v2/`; perturbed leadfield trials are built into `v2/train` via `trial_leadfield_id`.)*
- [x] **2.4 Stage 3 Realistic Hardware Adaptation (`v3_realistic/train`):** Fine-tune for 20 epochs on `v3_realistic` (4,000 trials), validating on `v3_realistic/val` (500 trials). Save `checkpoints/omninet_final_v3.pt`.

## Phase 3: IEEE Manuscript Benchmarks & Real-Human Validation
- [x] **3.1 Full Benchmark Evaluation:** Evaluate `omninet_final_v3.pt` against `baseline_eloreta.json` across all 5 `v2` and 2 `v3_realistic` stress benchmarks. Save `results/ieee_main_table.csv`.
- [x] **3.2 64-Channel Montage Ablation:** Run zero-shot 64-channel evaluation (`run_64ch_montage_ablation`) without retraining the cortical graph backbone. Save `results/ablation_64ch.json`.
- [x] **3.3 Real Human Validation:** Run inference on `v3_realistic/real_human_audvis_evoked.mat` (verifying N100 auditory STG/Heschl's gyrus & V1 calcarine localization) and external **Localize-MI** intracranial stimulation runs. *(AudVis validated -> `results/real_human_audvis_report.json`; Localize-MI not present on local disk.)*

## Phase 4: Offline Edge Export (Ellosyn Omni-1 Prototype)
- [x] **4.1 ONNX & OpenVINO Export:** Export `omninet_final_v3.pt` to ONNX and OpenVINO FP16 IR (`exports/omninet_fp16.xml`).
- [ ] **4.2 Latency Benchmark:** Verify end-to-end single-epoch (`128 x 100`) latency is `< 15 ms` on Intel Core Ultra 5 CPU/iGPU. *(Benchmarked in `results/latency_benchmark.json` on Lenovo LOQ i5-13450HX / RaptorLake iGPU / RTX 3050: `< 15 ms` target NOT met on CPU/iGPU — OpenVINO FP16 CPU `106.65 ms`, Intel iGPU `180.23 ms`, OpenVINO RTX 3050 `16.48 ms`.)*
