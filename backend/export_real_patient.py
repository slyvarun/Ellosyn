"""
Export 100% real human continuous EEG from MNE Sample AudVis (`sample_audvis_raw.fif`)
into a standalone local 128-ch BioSemi HDF5 file at 100 Hz (`manual_test_patients/`).
Does NOT register the patient in `patient_sim_data/user_patients.json` so the user
can inspect or manually upload it in the workstation.
"""
import json
import os
import sys

os.environ["MNE_DONTWRITE_HOME"] = "true"
import h5py
import mne
from mne.channels.interpolation import _make_interpolation_matrix
import numpy as np


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "manual_test_patients")
FIF_PATH = r"C:\Users\VARUN\mne_data\MNE-sample-data\MEG\sample\sample_audvis_raw.fif"

TRIGGER_INFO = {
    1: ("evoked_auditory_left", "Auditory Left Tone (LA)"),
    2: ("evoked_auditory_right", "Auditory Right Tone (RA)"),
    3: ("evoked_visual_left", "Visual Left Checkerboard (LV)"),
    4: ("evoked_visual_right", "Visual Right Checkerboard (RV)"),
    5: ("evoked_smiley", "Visual Smiley Deviant"),
    32: ("evoked_motor", "Subject Button Press"),
}


def main():
    if not os.path.isfile(FIF_PATH):
        raise FileNotFoundError(f"MNE real human sample recording not found at {FIF_PATH}")

    os.makedirs(OUT_DIR, exist_ok=True)
    out_h5 = os.path.join(OUT_DIR, "real_human_audvis_sample_128ch.h5")

    raw = mne.io.read_raw_fif(FIF_PATH, preload=True, verbose=False)
    fs_orig = float(raw.info["sfreq"])
    first_samp = int(raw.first_samp)

    # Extract true hardware stimulus triggers before downsampling
    raw_evs = mne.find_events(raw, stim_channel="STI 014", verbose=False)

    # Pick only the 59 good real scalp EEG channels (excludes bad channel EEG 053 & MEG/EOG)
    picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
    _, origin_head, _ = mne.bem.fit_sphere_to_headshape(raw.info, verbose=False)
    pos_src = np.array([raw.info["chs"][i]["loc"][:3] for i in picks], dtype=np.float64)
    u_src = (pos_src - origin_head) / np.linalg.norm(pos_src - origin_head, axis=1, keepdims=True)

    # Target BioSemi128 montage unit-sphere coordinates in A1..D32 order
    mon = mne.channels.make_standard_montage("biosemi128")
    ch_pos = mon.get_positions()["ch_pos"]
    names_128 = [f"{b}{i}" for b in ("A", "B", "C", "D") for i in range(1, 33)]
    pos_dst = np.array([ch_pos[n] for n in names_128], dtype=np.float64)
    u_dst = pos_dst / np.linalg.norm(pos_dst, axis=1, keepdims=True)

    W_interp = _make_interpolation_matrix(u_src, u_dst).astype(np.float32)  # (128, 59)

    raw_eeg = raw.copy().pick(picks)
    raw_eeg.filter(0.5, 45.0, verbose=False)
    raw_eeg.resample(100.0, verbose=False)

    # Volts -> microvolts, interpolate 59 -> 128 channels, and CAR-center
    eeg_59_uv = (raw_eeg.get_data() * 1e6).astype(np.float32)  # (59, T)
    eeg_128_t = W_interp @ eeg_59_uv                            # (128, T)
    eeg_128_t -= eeg_128_t.mean(axis=0, keepdims=True)

    fs = 100
    n_sec = eeg_128_t.shape[1] // fs
    eeg_128_t = np.ascontiguousarray(eeg_128_t[:, : n_sec * fs], dtype=np.float32)
    eeg_t_128 = np.ascontiguousarray(eeg_128_t.T, dtype=np.float32)  # (T, 128)

    events = []
    for idx, (samp, _, code) in enumerate(raw_evs):
        t_s = (int(samp) - first_samp) / fs_orig
        if 0.0 <= t_s < n_sec - 0.5:
            wf, lbl = TRIGGER_INFO.get(int(code), ("evoked_stimulus", f"Trigger {int(code)}"))
            events.append({
                "event_id": idx,
                "t_start_s": round(float(t_s), 3),
                "duration_s": 0.6,
                "label": lbl,
                "waveform": wf,
                "category": "evoked",
                "trigger_code": int(code),
                "sigma_mm": 0.0,
                "snr_db": 0.0,
            })

    # 1-Hz timeline summary [eeg_rms, eeg_rms, -1, event_id] matching workstation HDF5 contract
    tl = np.zeros((n_sec, 4), dtype=np.float32)
    ev_by_sec = {}
    for ev in events:
        sec_idx = int(ev["t_start_s"])
        if 0 <= sec_idx < n_sec and sec_idx not in ev_by_sec:
            ev_by_sec[sec_idx] = float(ev["event_id"])

    for s in range(n_sec):
        blk = eeg_t_128[s * fs : (s + 1) * fs]
        rms = float(np.sqrt(np.mean(blk ** 2)))
        tl[s] = [rms, rms, -1.0, ev_by_sec.get(s, -1.0)]

    with h5py.File(out_h5, "w") as hf:
        hf.attrs["patient_id"] = "REAL-MNE-AUDVIS"
        hf.attrs["name"] = "Real Human Patient — MNE Sample AudVis (4.6 min)"
        hf.attrs["clinical_profile"] = (
            "Real human 59-ch scalp EEG mapped via MNE spherical spline onto BioSemi128 (0.5-45 Hz, 100 Hz, CAR). "
            "Stimulus triggers: Auditory Left/Right tones & Visual Left/Right checkerboards."
        )
        hf.attrs["fs"] = fs
        hf.attrs["duration_s"] = n_sec
        hf.attrs["n_channels"] = 128
        hf.attrs["n_sources"] = 2052
        hf.attrs["car_applied"] = 1
        hf.attrs["events_json"] = json.dumps(events)
        hf.create_dataset("EEG", data=eeg_t_128, compression="gzip", compression_opts=2)
        hf.create_dataset("timeline_1hz", data=tl)

    readme = os.path.join(OUT_DIR, "README.txt")
    with open(readme, "w", encoding="utf-8") as f:
        f.write(
            "Real Human EEG Patient Dataset (NOT pre-loaded on the website)\n"
            "==============================================================\n"
            f"File: {out_h5}\n"
            f"Source: MNE-sample-data (MGH real human scalp EEG, 59 good channels -> BioSemi128 spline)\n"
            f"Sampling Rate: {fs} Hz | Duration: {n_sec} s ({eeg_t_128.shape[0]} samples x 128 channels)\n"
            f"Hardware Triggers Preserved: {len(events)} real stimulus events\n\n"
            "How to inspect manually in the website:\n"
            "1. Log in (e.g. dr.varun / ellosyn123).\n"
            "2. Click '+ Upload Patient' on Patients List.\n"
            f"3. Select {out_h5} (Sampling Rate = 100 Hz).\n"
            "4. Inspect real alpha/eye-blinks or jump to any evoked stimulus (e.g. t=4.95s LA, t=3.62s RA, t=4.24s LV).\n"
            "   Select a ~0.20s-0.50s window spanning +80..+150 ms after stimulus onset to localize N100 in STG / V1.\n"
        )

    print(
        f"CREATED: {out_h5} | shape={eeg_t_128.shape} | dur={n_sec}s | "
        f"events={len(events)} | std={float(eeg_t_128.std()):.2f} uV | size={os.path.getsize(out_h5)} bytes"
    )


if __name__ == "__main__":
    main()
