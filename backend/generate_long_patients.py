"""
Generate 4 long-duration (1.0 hr to 2.0 hr) continuous 128-channel synthetic EEG patient
recordings using exact frozen Lead_Field.mat (128, 2052) and intra-hemisphere geodesic
patches from G_short_dist_mat.mat.

Total generated continuous EEG: 5.5 hours (1,980,000 time samples @ 100 Hz, CAR-centered).
"""
import json
import os
import sys
import time
import h5py
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "ellosyn-esi", "src"))

from eloreta import extract_cortical_anatomy  # noqa: E402
from physics_engine import PhysicsEngine, resolve_data_root  # noqa: E402


WAVEFORM_NAMES = [
    "interictal_spike",
    "spike_wave_burst",
    "ictal_theta_chirp",
    "alpha_spindle",
    "postictal_delta",
]


def synth_waveform(wf_type, t_vec, amp, seed):
    rng = np.random.default_rng(seed)
    n = len(t_vec)
    rel = np.linspace(0.0, 1.0, n, dtype=np.float32)
    win = np.maximum(np.sin(np.pi * rel), 0.0) ** 1.2

    if wf_type == "interictal_spike":
        # 2 to 5 sharp triphasic spikes inside the window
        y = np.zeros(n, dtype=np.float32)
        n_spikes = int(rng.integers(2, 6))
        centers = np.linspace(0.15, 0.85, n_spikes) + rng.uniform(-0.04, 0.04, size=n_spikes)
        for c in centers:
            dt = (rel - c) * float(t_vec[-1] - t_vec[0] + 0.01)
            spike = np.exp(-((dt / 0.025) ** 2)) - 0.45 * np.exp(-(((dt - 0.045) / 0.055) ** 2))
            y += spike.astype(np.float32)
        return amp * y
    elif wf_type == "spike_wave_burst":
        f = float(rng.uniform(3.0, 4.5))
        sharp = np.sin(2 * np.pi * f * t_vec) + 0.5 * np.sin(4 * np.pi * f * t_vec + 0.4)
        return (amp * 0.7 * sharp * win).astype(np.float32)
    elif wf_type == "ictal_theta_chirp":
        f0 = float(rng.uniform(4.5, 7.5))
        f1 = f0 + float(rng.uniform(2.5, 5.0))
        phase = 2 * np.pi * (f0 * t_vec + 0.5 * (f1 - f0) * (t_vec ** 2) / max(float(t_vec[-1] - t_vec[0]), 0.5))
        return (amp * np.sin(phase) * win).astype(np.float32)
    elif wf_type == "alpha_spindle":
        f = float(rng.uniform(9.5, 13.5))
        return (amp * np.sin(2 * np.pi * f * t_vec) * (np.sin(np.pi * rel) ** 2)).astype(np.float32)
    else:  # postictal_delta
        f = float(rng.uniform(1.5, 3.5))
        return (amp * np.sin(2 * np.pi * f * t_vec + float(rng.uniform(0, np.pi))) * win).astype(np.float32)


def pink_noise_chunk(rng, n_rows, n_cols):
    """Fast 1/f spectral noise along last axis (n_rows, n_cols) in float32."""
    white = rng.standard_normal((n_rows, n_cols)).astype(np.float32)
    spec = np.fft.rfft(white, axis=1)
    freqs = np.fft.rfftfreq(n_cols, d=1.0 / 100.0)
    scale = 1.0 / np.maximum(freqs, 0.5) ** 0.65
    scale[0] = 0.0
    out = np.fft.irfft(spec * scale[None, :], n=n_cols, axis=1).astype(np.float32)
    out /= (np.std(out, axis=1, keepdims=True) + 1e-6)
    return out


def build_patch_weights(dist_mat, center_idx, sigma_mm, n_lh=1026):
    """Geodesic cortical Gaussian patch strictly within the center's hemisphere."""
    same_lh = center_idx < n_lh
    d_row = dist_mat[center_idx].copy()
    if same_lh:
        d_row[n_lh:] = np.inf
    else:
        d_row[:n_lh] = np.inf
    mask = np.isfinite(d_row) & (d_row <= 3.0 * sigma_mm)
    idx = np.where(mask)[0]
    if len(idx) == 0:
        idx = np.array([center_idx], dtype=np.int64)
        w = np.array([1.0], dtype=np.float32)
    else:
        w = np.exp(-0.5 * (d_row[idx] / sigma_mm) ** 2).astype(np.float32)
    return idx, w


def pick_region_candidates(lobes, vertices_mm, target_tags, deep=False):
    norms = np.linalg.norm(vertices_mm, axis=1)
    cands = []
    for i, lb in enumerate(lobes):
        if any(tag in lb for tag in target_tags):
            if deep and norms[i] <= 55.0:
                cands.append(i)
            elif not deep and norms[i] >= 52.0:
                cands.append(i)
    if not cands:
        cands = [i for i, lb in enumerate(lobes) if any(tag in lb for tag in target_tags)]
    return np.array(cands, dtype=np.int64)


def build_patient_schedule(spec, anat, rng):
    duration_s = int(spec["duration_s"])
    n_events = int(spec["n_events"])
    lobes = anat["lobes"]
    verts = anat["vertices_mm"]

    pools = [
        pick_region_candidates(lobes, verts, tags, deep=is_deep)
        for tags, is_deep in spec["region_pools"]
    ]

    # Space events cleanly across the entire 1–2 hr duration with organic jitter
    slot_len = duration_s / float(n_events)
    events = []
    for k in range(n_events):
        t0 = float(k * slot_len + rng.uniform(0.15 * slot_len, 0.55 * slot_len))
        dur = float(rng.uniform(spec["event_dur_range"][0], spec["event_dur_range"][1]))
        if t0 + dur >= duration_s - 2.0:
            t0 = max(1.0, duration_s - dur - 2.5)
        n_foci = int(rng.integers(spec["foci_range"][0], spec["foci_range"][1] + 1))
        centers = [-1, -1, -1, -1]
        for f_i in range(n_foci):
            pool = pools[(k + f_i) % len(pools)]
            centers[f_i] = int(rng.choice(pool))
        wf = str(rng.choice(spec["waveforms"]))
        sigma = float(rng.uniform(spec["sigma_range"][0], spec["sigma_range"][1]))
        amp = float(rng.uniform(spec["amp_range"][0], spec["amp_range"][1]))
        snr_db = float(rng.uniform(spec["snr_range"][0], spec["snr_range"][1]))
        events.append({
            "event_id": k,
            "t_start_s": round(t0, 2),
            "duration_s": round(dur, 2),
            "centers": centers,
            "n_foci": n_foci,
            "sigma_mm": round(sigma, 2),
            "amplitude": round(amp, 3),
            "snr_db": round(snr_db, 2),
            "waveform": wf,
            "label": anat["lobes"][centers[0]],
            "seed": int(rng.integers(1, 2_000_000_000)),
        })
    return events


def reconstruct_window_ground_truth(events, start_s, duration_s, fs, dist_mat, n_src=2052, n_lh=1026):
    """Exact ground-truth (2052, T) cortical activity for any requested time window."""
    nt = int(round(duration_s * fs))
    end_s = start_s + duration_s
    src_gt = np.zeros((n_src, nt), dtype=np.float32)

    for ev in events:
        ev_start = float(ev["t_start_s"])
        ev_dur = float(ev["duration_s"])
        ev_end = ev_start + ev_dur
        if ev_end <= start_s or ev_start >= end_s:
            continue
        i0 = max(0, int(np.floor((ev_start - start_s) * fs)))
        i1 = min(nt, int(np.ceil((ev_end - start_s) * fs)))
        if i1 <= i0:
            continue
        t_local = np.arange(i0, i1, dtype=np.float32) / fs + (start_s - ev_start)
        tc = synth_waveform(ev["waveform"], t_local, float(ev["amplitude"]), int(ev["seed"]))
        for f_i in range(int(ev["n_foci"])):
            c = int(ev["centers"][f_i])
            if c < 0:
                continue
            scale = 1.0 if f_i == 0 else float(0.65 / f_i)
            idx, w = build_patch_weights(dist_mat, c, float(ev["sigma_mm"]), n_lh=n_lh)
            src_gt[idx, i0:i1] += (w[:, None] * (tc[None, :] * scale))
    return src_gt


def generate_patient_file(spec, out_dir, engine, anat):
    fs = 100
    chunk_s = 10
    chunk_n = chunk_s * fs
    duration_s = int(spec["duration_s"])
    total_samples = duration_s * fs
    rng = np.random.default_rng(spec["seed"])

    events = build_patient_schedule(spec, anat, rng)
    out_path = os.path.join(out_dir, spec["filename"])
    os.makedirs(out_dir, exist_ok=True)

    t_wall = time.time()
    L = engine.L
    H = engine.H_car
    dist_mat = engine.dist_mat
    timeline_1hz = np.zeros((duration_s, 4), dtype=np.float32)

    with h5py.File(out_path, "w") as hf:
        hf.attrs["patient_id"] = spec["id"]
        hf.attrs["name"] = spec["name"]
        hf.attrs["clinical_profile"] = spec["clinical_profile"]
        hf.attrs["duration_s"] = duration_s
        hf.attrs["fs"] = fs
        hf.attrs["n_channels"] = 128
        hf.attrs["n_sources"] = 2052
        hf.attrs["car_applied"] = 1
        hf.attrs["events_json"] = json.dumps(events)

        d_eeg = hf.create_dataset(
            "EEG",
            shape=(total_samples, 128),
            chunks=(chunk_n, 128),
            dtype="float32",
            compression="gzip",
            compression_opts=1,
        )

        n_chunks = duration_s // chunk_s
        # Persistent 1/f background dipoles rotated slowly for realistic resting EEG
        bg_idx = rng.choice(2052, size=72, replace=False)

        for ci in range(n_chunks):
            s0_sec = ci * chunk_s
            row0 = ci * chunk_n
            row1 = row0 + chunk_n

            # 1. Realistic cortical 1/f background activity projected through L
            bg_tc = pink_noise_chunk(rng, len(bg_idx), chunk_n) * float(spec["bg_amp"])
            eeg_bg = (L[:, bg_idx] @ bg_tc)  # (128, chunk_n)

            # 2. Active focal / multi-focal clinical events inside this chunk
            src_active = reconstruct_window_ground_truth(events, float(s0_sec), float(chunk_s), fs, dist_mat)
            nz_mask = np.any(src_active != 0.0, axis=1)
            if np.any(nz_mask):
                nz_idx = np.where(nz_mask)[0]
                eeg_sig = L[:, nz_idx] @ src_active[nz_idx, :]
            else:
                eeg_sig = np.zeros((128, chunk_n), dtype=np.float32)

            # 3. Sensor noise + occasional hardware drift/blink artifacts
            sensor_noise = rng.normal(0.0, float(spec["sensor_noise"]), size=(128, chunk_n)).astype(np.float32)
            if spec.get("add_artifacts", False) and (ci % 9 == 4):
                # Simulated slow blink / frontal drift transient
                t_c = np.linspace(0, chunk_s, chunk_n, dtype=np.float32)
                blink = (2.5 * spec["bg_amp"] * np.exp(-((t_c - 3.2) / 0.18) ** 2)).astype(np.float32)
                frontal_w = np.maximum(0.0, anat["sensor_xyz_mm"][:, 1] / 95.0).astype(np.float32)
                sensor_noise += frontal_w[:, None] * blink[None, :]

            eeg_car = (H @ (eeg_sig + eeg_bg + sensor_noise)).astype(np.float32)
            d_eeg[row0:row1, :] = eeg_car.T

            # 4. 1 Hz summary row: [eeg_rms, gt_max_amp, gt_peak_dipole, active_event_id]
            for sec_off in range(chunk_s):
                sec_abs = s0_sec + sec_off
                i0 = sec_off * fs
                i1 = i0 + fs
                eeg_rms = float(np.sqrt(np.mean(eeg_car[:, i0:i1] ** 2)))
                sec_src = src_active[:, i0:i1]
                sec_pwr = np.sqrt(np.mean(sec_src ** 2, axis=1))
                gt_max = float(sec_pwr.max())
                gt_dip = float(np.argmax(sec_pwr)) if gt_max > 1e-6 else -1.0
                active_ev = -1.0
                for ev in events:
                    if ev["t_start_s"] <= sec_abs + 0.5 < (ev["t_start_s"] + ev["duration_s"]):
                        active_ev = float(ev["event_id"])
                        break
                timeline_1hz[sec_abs] = [eeg_rms, gt_max, gt_dip, active_ev]

        hf.create_dataset("timeline_1hz", data=timeline_1hz, dtype="float32")

    mb = os.path.getsize(out_path) / (1024.0 * 1024.0)
    print(
        f"[{spec['id']}] {duration_s/3600:.2f} hr ({total_samples:,} samples) -> "
        f"{spec['filename']} ({mb:.1f} MB, {len(events)} events) in {time.time() - t_wall:.1f}s",
        flush=True,
    )
    return out_path, mb


PATIENT_SPECS = [
    {
        "id": "P01",
        "name": "Patient 01 — Left Temporal Interictal Spikes (1.0 hr)",
        "filename": "patient_01_left_temporal_1hr.h5",
        "clinical_profile": "Focal left temporal epilepsy: interictal spikes & spike-wave discharges over LH Temporal cortex.",
        "duration_s": 3600,
        "n_events": 72,
        "event_dur_range": (2.5, 5.5),
        "foci_range": (1, 1),
        "region_pools": [(["LH Temporal"], False), (["LH Parietal"], False)],
        "waveforms": ["interictal_spike", "spike_wave_burst"],
        "sigma_range": (10.0, 16.0),
        "amp_range": (4.5, 8.5),
        "snr_range": (10.0, 22.0),
        "bg_amp": 0.45,
        "sensor_noise": 0.08,
        "add_artifacts": True,
        "seed": 101,
    },
    {
        "id": "P02",
        "name": "Patient 02 — Bilateral Frontal Ictal Evolution (2.0 hr)",
        "filename": "patient_02_bilateral_frontal_2hr.h5",
        "clinical_profile": "2-hour continuous overnight monitoring: bilateral frontal-parietal ictal chirps, sleep spindles, & postictal slowing.",
        "duration_s": 7200,
        "n_events": 144,
        "event_dur_range": (3.0, 7.0),
        "foci_range": (1, 2),
        "region_pools": [(["LH Frontal"], False), (["RH Frontal"], False), (["LH Parietal", "RH Parietal"], False)],
        "waveforms": ["ictal_theta_chirp", "alpha_spindle", "postictal_delta", "spike_wave_burst"],
        "sigma_range": (11.0, 19.0),
        "amp_range": (4.0, 8.0),
        "snr_range": (8.0, 20.0),
        "bg_amp": 0.50,
        "sensor_noise": 0.09,
        "add_artifacts": True,
        "seed": 202,
    },
    {
        "id": "P03",
        "name": "Patient 03 — Right Occipital & Deep Medial Bursts (1.5 hr)",
        "filename": "patient_03_occipital_deep_90m.h5",
        "clinical_profile": "1.5-hour monitoring alternating superficial RH Occipital alpha bursts with deeper Medial/Limbic foci.",
        "duration_s": 5400,
        "n_events": 108,
        "event_dur_range": (2.5, 6.0),
        "foci_range": (1, 2),
        "region_pools": [(["RH Occipital"], False), (["Medial / Limbic"], True), (["RH Temporal"], False)],
        "waveforms": ["alpha_spindle", "interictal_spike", "postictal_delta"],
        "sigma_range": (10.0, 17.0),
        "amp_range": (5.0, 9.0),
        "snr_range": (8.0, 19.0),
        "bg_amp": 0.48,
        "sensor_noise": 0.085,
        "add_artifacts": False,
        "seed": 303,
    },
    {
        "id": "P04",
        "name": "Patient 04 — Multi-Focal Shifting Network (1.0 hr)",
        "filename": "patient_04_multifocal_1hr.h5",
        "clinical_profile": "Complex multi-focal propagation across 2-4 bilateral cortical regions with blink/hardware transients.",
        "duration_s": 3600,
        "n_events": 80,
        "event_dur_range": (3.0, 6.0),
        "foci_range": (2, 4),
        "region_pools": [
            (["LH Frontal"], False),
            (["RH Temporal"], False),
            (["LH Occipital"], False),
            (["RH Parietal"], False),
        ],
        "waveforms": ["ictal_theta_chirp", "spike_wave_burst", "interictal_spike"],
        "sigma_range": (9.5, 16.5),
        "amp_range": (4.0, 7.5),
        "snr_range": (10.0, 20.0),
        "bg_amp": 0.45,
        "sensor_noise": 0.09,
        "add_artifacts": True,
        "seed": 404,
    },
]


def main():
    esi_dir = os.path.join(BASE_DIR, "ellosyn-esi")
    data_root = resolve_data_root(esi_dir)
    mesh_dir = os.path.join(BASE_DIR, "DSG-STGCN-main", "MATLAB", "generate_brain_data", "2052_files")
    out_dir = os.path.join(BASE_DIR, "patient_sim_data")

    engine = PhysicsEngine(os.path.join(data_root, "v3_realistic"), radius_mm=15.0)
    anat = extract_cortical_anatomy(data_root, mesh_dir)

    total_mb = 0.0
    for spec in PATIENT_SPECS:
        _, mb = generate_patient_file(spec, out_dir, engine, anat)
        total_mb += mb

    print(f"DONE: Generated 4 continuous patients (5.5 hours total, {total_mb:.1f} MB) in {out_dir}")


if __name__ == "__main__":
    main()
