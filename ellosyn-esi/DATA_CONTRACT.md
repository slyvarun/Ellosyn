# DATA_CONTRACT.md — Frozen Dataset Specification (`v1.0`)

## Root Location
`C:/projects/startup Source localization/kaggle_dataset/`

## Shared Physics Matrices (in both `v2/` and `v3_realistic/`)
1. **`Lead_Field.mat`**: Shape `(128, 2052)`. Maps 2,052 `fsaverage oct5` cortical dipoles (`1026` LH followed by `1026` RH) to `biosemi128` scalp electrodes.
2. **`G_short_dist_mat.mat`**: Shape `(2052, 2052)`, cortical geodesic distances in `mm`. Cross-hemisphere entries are `inf` or sentinel values (`> 500 mm`) — filter edges strictly by `0 < d <= 15.0 mm`.
3. **`eLORETA_operators.mat`**: Contains `K_0005` (`lambda=0.005`), `K_005` (`lambda=0.05`), `K_025` (`lambda=0.25`), each `(2052, 128)`.

## Suite 1: `v2/` (`8,600` trials, `100 Hz`, `Nt = 100`)
- `train/` (6 HDF5 shards, 6,000 trials), `val/` (600), `test/` (1,000)
- Targeted 200-trial benchmarks: `bench_ipsilateral_close`, `bench_spikes_snr10`, `bench_mismatched_leadfield`, `bench_unequal_deep_superficial`, `bench_multi_4regions_snr20`.

## Suite 2: `v3_realistic/` (`5,700` trials, `500 Hz -> 100 Hz` DSP chain)
- `train/` (4 shards, 4,000 trials), `val/` (500), `test/` (800)
- Stress tests & real data: `bench_v3_cross_subject_sample`, `bench_v3_hardware_faults`, `real_human_audvis_evoked.mat`.
