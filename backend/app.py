"""
FastAPI Backend for Ellosyn Omni-1 Clinical EEG & eLORETA Workstation.
Provides:
  - Local clinician authentication (login/register in patient_sim_data/clinicians.json)
  - Per-clinician patient list (patient_sim_data/user_patients.json); pre-generated 1-2 hr
    synthetic .h5 archives remain saved locally in patient_sim_data/ without cluttering the UI
  - Smart EEG upload (.h5, .mat, .npy, .csv) preserving 100 Hz 128-ch HDF5 timelines/events
  - Peak-GFP focal localization vs Window-mean localization + true MNI152 T1 MRI slices
  - Real-time SciPy DSP filters + dynamic 128-ch / 64-ch / bipolar montages
"""
import gzip
import hashlib
import io
import json
import os
import struct
import sys
import time
from typing import Dict, List, Optional

import h5py
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from scipy import io as sio
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "ellosyn-esi", "src"))
sys.path.insert(0, os.path.join(BASE_DIR, "backend"))

from eloreta import (  # noqa: E402
    CIRCUMFERENTIAL_PAIRS,
    ELORETALocalizer,
    LONGITUDINAL_PAIRS,
    extract_cortical_anatomy,
)
from evaluate import compute_emd_mm, compute_gle_mm, compute_pearson_r  # noqa: E402
from generate_long_patients import reconstruct_window_ground_truth  # noqa: E402
from model import OmniNetESI  # noqa: E402
from physics_engine import resolve_data_root  # noqa: E402


LAM_TO_KEY = {"0.005": "K_0005", "0.05": "K_005", "0.25": "K_025"}

BAND_RANGES = {
    "raw": None,
    "all": (0.5, 45.0),
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


def _hash_pw(pw: str) -> str:
    return hashlib.sha256(("ellosyn_salt_" + pw).encode("utf-8")).hexdigest()


DEFAULT_CLINICIANS = [
    {"username": "dr.varun", "password_hash": _hash_pw("ellosyn123"), "full_name": "Dr. Varun (Neurology)", "role": "Chief Epileptologist"},
    {"username": "dr.neuro", "password_hash": _hash_pw("neuro2026"), "full_name": "Dr. Ananya Rao", "role": "Clinical Neurophysiologist"},
]


def classify_event_category(wf: str) -> str:
    w = (wf or "").lower()
    if "spike" in w:
        return "spikes"
    if "postictal" in w or "delta" in w:
        return "slowing"
    if "ictal" in w or "chirp" in w:
        return "ictal"
    if "spindle" in w or "alpha" in w:
        return "spindles"
    if "evoked" in w:
        return "evoked"
    return "other"


class LoginPayload(BaseModel):
    username: str
    password: str


class RegisterPayload(BaseModel):
    username: str
    password: str
    full_name: str
    role: str = "Clinician"


class PatientUpdate(BaseModel):
    name: Optional[str] = None
    case_id: Optional[str] = None
    age: Optional[int] = None
    sex: Optional[str] = None
    clinical_profile: Optional[str] = None
    physician_notes: Optional[str] = None
    medication: Optional[str] = None


def load_mni152_volume(nii_gz_path: str):
    with open(nii_gz_path, "rb") as f:
        nii = gzip.decompress(f.read())
    dims = struct.unpack("<8h", nii[40:56])[1:4]
    vol = np.frombuffer(nii[352:], dtype=np.int16).reshape(dims, order="F").astype(np.float32)
    vmax = float(np.percentile(vol[vol > 0], 99.5)) if np.any(vol > 0) else 1.0
    return np.clip((vol / max(vmax, 1.0)) * 255.0, 0.0, 255.0).astype(np.uint8)


def apply_eeg_filters(eeg_128_t, fs, band="all", notch="off", car=True):
    x = np.asarray(eeg_128_t, dtype=np.float64)
    n_samp = x.shape[1]
    nyq = 0.5 * float(fs)

    if notch in ("50", "60") and n_samp > 18:
        f0 = float(notch)
        if f0 < 0.92 * nyq:
            b, a = iirnotch(f0, 30.0, fs=fs)
            x = filtfilt(b, a, x, axis=1, padlen=min(15, n_samp - 1))
        elif f0 == 50.0 and nyq <= 52.0:
            sos = butter(3, 44.0 / nyq, btype="low", output="sos")
            x = sosfiltfilt(sos, x, axis=1, padlen=min(15, n_samp - 1))

    br = BAND_RANGES.get(band)
    if br is not None and n_samp > 20:
        lo, hi = br
        hi_c = min(hi, 0.92 * nyq)
        lo_c = max(0.2, lo)
        if lo_c < hi_c:
            sos = butter(3, [lo_c / nyq, hi_c / nyq], btype="bandpass", output="sos")
            x = sosfiltfilt(sos, x, axis=1, padlen=min(18, n_samp - 1))

    x32 = x.astype(np.float32)
    if car:
        x32 = x32 - x32.mean(axis=0, keepdims=True)
    return np.ascontiguousarray(x32, dtype=np.float32)


class BrainServiceState:
    def __init__(self):
        self.esi_dir = os.path.join(BASE_DIR, "ellosyn-esi")
        self.data_root = resolve_data_root(self.esi_dir)
        self.mesh_dir = os.path.join(BASE_DIR, "DSG-STGCN-main", "MATLAB", "generate_brain_data", "2052_files")
        self.sim_dir = os.path.join(BASE_DIR, "patient_sim_data")
        self.uploads_dir = os.path.join(self.sim_dir, "user_uploads")
        os.makedirs(self.uploads_dir, exist_ok=True)

        self.clinicians_path = os.path.join(self.sim_dir, "clinicians.json")
        self.user_patients_path = os.path.join(self.sim_dir, "user_patients.json")

        self.v3_dir = os.path.join(self.data_root, "v3_realistic")
        self.anat = extract_cortical_anatomy(self.data_root, self.mesh_dir)
        self.localizer = ELORETALocalizer(self.v3_dir, radius_mm=15.0)
        self.localizer.get_operator(op_key="K_005", montage="64ch")

        # Load trained OmniNet-ESI (Hybrid eLORETA + Deep Learning) checkpoint
        eng = self.localizer.engine
        adj = eng.adj_sparse.toarray().astype(np.float32)
        np.fill_diagonal(adj, 1.0)
        adj[:1026, 1026:] = 0.0
        adj[1026:, :1026] = 0.0
        adj /= adj.sum(axis=1, keepdims=True).clip(min=1e-8)
        self.omninet = OmniNetESI(
            eng.operators["K_0005"], eng.operators["K_005"], eng.operators["K_025"],
            eng.L, adj, n_lh=1026, hidden_dim=24,
        )
        ckpt_path = os.path.join(self.esi_dir, "checkpoints", "omninet_final_v3.pt")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.omninet.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.omninet.eval()

        mni_path = os.path.join(BASE_DIR, "backend", "assets", "mni152_t1.nii.gz")
        self.vol_t1 = load_mni152_volume(mni_path)
        self.grid_x = 2.0 * np.arange(97, dtype=np.float32) - 96.5
        self.grid_y = 2.0 * np.arange(115, dtype=np.float32) - 132.5
        self.grid_z = 2.0 * np.arange(97, dtype=np.float32) - 78.5

        self._handles: Dict[str, h5py.File] = {}
        self._clinicians = self._load_or_init_clinicians()
        self._user_patients: List[dict] = self._load_user_patients()

    def _load_or_init_clinicians(self) -> List[dict]:
        if os.path.isfile(self.clinicians_path):
            with open(self.clinicians_path, "r", encoding="utf-8") as f:
                return json.load(f)
        with open(self.clinicians_path, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_CLINICIANS, f, indent=2)
        return list(DEFAULT_CLINICIANS)

    def _save_clinicians(self):
        with open(self.clinicians_path, "w", encoding="utf-8") as f:
            json.dump(self._clinicians, f, indent=2)

    def _load_user_patients(self) -> List[dict]:
        if os.path.isfile(self.user_patients_path):
            with open(self.user_patients_path, "r", encoding="utf-8") as f:
                return json.load(f)
        with open(self.user_patients_path, "w", encoding="utf-8") as f:
            json.dump([], f, indent=2)
        return []

    def _save_user_patients(self):
        with open(self.user_patients_path, "w", encoding="utf-8") as f:
            json.dump(self._user_patients, f, indent=2)

    def authenticate(self, username: str, password: str) -> dict:
        u_norm = username.strip().lower()
        p_hash = _hash_pw(password)
        for c in self._clinicians:
            if c["username"].lower() == u_norm and c["password_hash"] == p_hash:
                return {"username": c["username"], "full_name": c["full_name"], "role": c["role"]}
        raise HTTPException(401, "Invalid username or password.")

    def register_clinician(self, username: str, password: str, full_name: str, role: str) -> dict:
        u_norm = username.strip().lower()
        if not u_norm or len(password) < 4:
            raise HTTPException(400, "Username required and password must be at least 4 characters.")
        if any(c["username"].lower() == u_norm for c in self._clinicians):
            raise HTTPException(409, "Username already exists.")
        rec = {
            "username": u_norm,
            "password_hash": _hash_pw(password),
            "full_name": full_name.strip() or u_norm,
            "role": role.strip() or "Clinician",
        }
        self._clinicians.append(rec)
        self._save_clinicians()
        return {"username": rec["username"], "full_name": rec["full_name"], "role": rec["role"]}

    def list_patients_for_owner(self, owner: Optional[str] = None) -> List[dict]:
        out = []
        owner_norm = owner.strip().lower() if owner else None
        for rec in self._user_patients:
            if owner_norm and rec.get("owner", "").lower() != owner_norm:
                continue
            copy = dict(rec)
            copy.pop("h5_path", None)
            out.append(copy)
        return out

    def get_patient_record(self, patient_id: str) -> Optional[dict]:
        for rec in self._user_patients:
            if rec["id"] == patient_id:
                return rec
        return None

    def update_patient(self, patient_id: str, patch: PatientUpdate) -> dict:
        rec = self.get_patient_record(patient_id)
        if rec is None:
            raise HTTPException(404, f"Unknown patient {patient_id}")
        for k, v in patch.model_dump(exclude_none=True).items():
            rec[k] = v
        self._save_user_patients()
        copy = dict(rec)
        copy.pop("h5_path", None)
        return copy

    def delete_patient(self, patient_id: str):
        rec = self.get_patient_record(patient_id)
        if rec is None:
            raise HTTPException(404, f"Unknown patient {patient_id}")
        h5_path = rec.get("h5_path")
        if h5_path and h5_path in self._handles:
            try:
                self._handles[h5_path].close()
            except Exception:
                pass
            del self._handles[h5_path]
        if h5_path and os.path.isfile(h5_path) and os.path.abspath(h5_path).startswith(os.path.abspath(self.uploads_dir)):
            os.remove(h5_path)
        self._user_patients = [r for r in self._user_patients if r["id"] != patient_id]
        self._save_user_patients()

    def get_h5_handle(self, patient_id: str) -> h5py.File:
        rec = self.get_patient_record(patient_id)
        if rec is None:
            raise HTTPException(404, f"Unknown patient {patient_id}")
        fpath = rec["h5_path"]
        if fpath not in self._handles:
            self._handles[fpath] = h5py.File(fpath, "r")
        return self._handles[fpath]

    def run_omninet_window(self, eeg_128_t: np.ndarray, apply_car: bool = True):
        """Run batched (B, 128, 100) OmniNet-ESI inference across an arbitrary-length window."""
        y = np.asarray(eeg_128_t, dtype=np.float32)
        eng = self.localizer.engine
        if apply_car:
            y = eng.H_car @ y
        t_len = y.shape[1]
        rem = t_len % 100
        if rem != 0:
            pad_n = 100 - rem
            y_pad = np.pad(y, ((0, 0), (0, pad_n)), mode="edge")
        else:
            y_pad = y
        n_chunks = y_pad.shape[1] // 100
        chunks = np.ascontiguousarray(y_pad.reshape(128, n_chunks, 100).transpose(1, 0, 2), dtype=np.float32)
        with torch.no_grad():
            j_hat = self.omninet(torch.from_numpy(chunks)).numpy()
        s_hat = np.ascontiguousarray(j_hat.transpose(1, 0, 2).reshape(2052, n_chunks * 100)[:, :t_len], dtype=np.float32)
        y_rec = eng.H_car @ (eng.L @ s_hat) if apply_car else (eng.L @ s_hat)
        denom = float(np.linalg.norm(y) * np.linalg.norm(y_rec))
        fwd_cos = float(np.sum(y * y_rec) / denom) if denom > 1e-12 else 0.0
        return s_hat, fwd_cos

    def ingest_upload(
        self,
        owner: str,
        raw_bytes: bytes,
        filename: str,
        name: str,
        case_id: str,
        age: int,
        sex: str,
        fs_in: int,
        clinical_profile: str,
        physician_notes: str,
        medication: str,
    ) -> dict:
        ext = os.path.splitext(filename.lower())[1]
        pid = f"PT-{int(time.time() * 100) % 1000000}"
        out_path = os.path.join(self.uploads_dir, f"{owner.strip().lower()}_{pid}.h5")
        events = []
        tl = None
        arr = None
        detected_fs = int(fs_in)

        if ext in (".h5", ".hdf5"):
            # Write directly & inspect if it already matches our 128-ch HDF5 schema
            with open(out_path, "wb") as fout:
                fout.write(raw_bytes)
            try:
                with h5py.File(out_path, "r") as hf:
                    if "EEG" in hf and hf["EEG"].ndim == 2 and hf["EEG"].shape[1] == 128 and "timeline_1hz" in hf:
                        detected_fs = int(hf.attrs.get("fs", fs_in))
                        events = json.loads(str(hf.attrs.get("events_json", "[]")))
                        for ev in events:
                            ev["category"] = classify_event_category(ev.get("waveform", ""))
                        duration_s = int(hf.attrs.get("duration_s", hf["EEG"].shape[0] // detected_fs))
                        rec = {
                            "id": pid,
                            "owner": owner.strip().lower(),
                            "name": name,
                            "case_id": case_id or pid,
                            "age": int(age),
                            "sex": sex,
                            "medication": medication,
                            "clinical_profile": clinical_profile,
                            "physician_notes": physician_notes,
                            "duration_s": duration_s,
                            "fs": detected_fs,
                            "n_channels": 128,
                            "n_sources": 2052,
                            "n_events": len(events),
                            "events": events[:240],
                            "kind": "continuous_sim" if events else "uploaded_eeg",
                            "h5_path": out_path,
                            "created_at": time.strftime("%Y-%m-%d %H:%M"),
                        }
                        self._user_patients.append(rec)
                        self._save_user_patients()
                        copy = dict(rec)
                        copy.pop("h5_path", None)
                        return copy
                    key = "EEG" if "EEG" in hf else next((k for k in hf.keys() if isinstance(hf[k], h5py.Dataset)), None)
                    if key is not None:
                        arr = hf[key][:]
            except Exception as exc:
                if os.path.isfile(out_path):
                    os.remove(out_path)
                raise HTTPException(400, f"Invalid HDF5 EEG file: {exc}")
        elif ext == ".mat":
            if raw_bytes[:4] == b"\x89HDF":
                with h5py.File(io.BytesIO(raw_bytes), "r") as f:
                    k = "EEG" if "EEG" in f else next(iter(f.keys()))
                    arr = f[k][:]
            else:
                d = sio.loadmat(io.BytesIO(raw_bytes))
                for k, v in d.items():
                    if not k.startswith("__") and isinstance(v, np.ndarray) and v.ndim == 2:
                        arr = v
                        break
        elif ext == ".npy":
            arr = np.load(io.BytesIO(raw_bytes))
        elif ext == ".csv":
            arr = np.loadtxt(io.BytesIO(raw_bytes), delimiter=",")
        else:
            raise HTTPException(400, f"Unsupported file extension '{ext}'. Use .h5, .mat, .npy, or .csv.")

        if arr is None or arr.ndim != 2:
            raise HTTPException(400, "Uploaded EEG must be a 2D array (samples x channels or channels x samples).")

        arr = np.asarray(arr, dtype=np.float32)
        if arr.shape[0] <= 128 and arr.shape[1] > arr.shape[0]:
            arr = arr.T
        n_samp, n_ch = arr.shape
        if n_samp < 50:
            raise HTTPException(400, "Uploaded recording must have at least 50 samples.")

        if n_ch < 128:
            padded = np.zeros((n_samp, 128), dtype=np.float32)
            padded[:, :n_ch] = arr
            arr = padded
        elif n_ch > 128:
            arr = arr[:, :128]

        target_fs = 100
        if detected_fs != target_fs and detected_fs > 0:
            new_n = max(100, int(round(n_samp * (target_fs / float(detected_fs)))))
            x_old = np.linspace(0.0, 1.0, n_samp)
            x_new = np.linspace(0.0, 1.0, new_n)
            resamp = np.empty((new_n, 128), dtype=np.float32)
            for ch in range(128):
                resamp[:, ch] = np.interp(x_new, x_old, arr[:, ch]).astype(np.float32)
            arr = resamp

        arr = arr - arr.mean(axis=1, keepdims=True)
        duration_s = max(1, arr.shape[0] // target_fs)
        arr = arr[: duration_s * target_fs, :]

        # Auto-detect RMS bursts into synthetic spike/event markers on uploaded recordings
        tl = np.zeros((duration_s, 4), dtype=np.float32)
        sec_rms = np.array([float(np.sqrt(np.mean(arr[s * target_fs : (s + 1) * target_fs] ** 2))) for s in range(duration_s)])
        thresh = float(np.median(sec_rms) + 1.8 * np.std(sec_rms)) if duration_s > 2 else float(sec_rms.max() + 1.0)
        for s in range(duration_s):
            ev_id = -1.0
            if sec_rms[s] > thresh and len(events) < 120:
                ev_id = float(len(events))
                events.append({
                    "event_id": int(ev_id),
                    "t_start_s": float(s),
                    "duration_s": 1.0,
                    "label": "Elevated GFP Transient",
                    "waveform": "interictal_spike",
                    "category": "spikes",
                    "snr_db": 15.0,
                    "sigma_mm": 0.0,
                })
            tl[s] = [sec_rms[s], sec_rms[s], -1.0, ev_id]

        with h5py.File(out_path, "w") as hf:
            hf.attrs["patient_id"] = pid
            hf.attrs["name"] = name
            hf.attrs["clinical_profile"] = clinical_profile
            hf.attrs["duration_s"] = duration_s
            hf.attrs["fs"] = target_fs
            hf.attrs["n_channels"] = 128
            hf.attrs["n_sources"] = 2052
            hf.attrs["kind"] = "uploaded_eeg"
            hf.attrs["events_json"] = json.dumps(events)
            hf.create_dataset("EEG", data=arr, chunks=(min(1000, arr.shape[0]), 128), dtype="float32", compression="gzip", compression_opts=1)
            hf.create_dataset("timeline_1hz", data=tl, dtype="float32")

        rec = {
            "id": pid,
            "owner": owner.strip().lower(),
            "name": name,
            "case_id": case_id or pid,
            "age": int(age),
            "sex": sex,
            "medication": medication,
            "clinical_profile": clinical_profile,
            "physician_notes": physician_notes,
            "duration_s": duration_s,
            "fs": target_fs,
            "n_channels": 128,
            "n_sources": 2052,
            "n_events": len(events),
            "events": events,
            "kind": "uploaded_eeg",
            "h5_path": out_path,
            "created_at": time.strftime("%Y-%m-%d %H:%M"),
        }
        self._user_patients.append(rec)
        self._save_user_patients()
        copy = dict(rec)
        copy.pop("h5_path", None)
        return copy


STATE: Optional[BrainServiceState] = None

app = FastAPI(title="Ellosyn Omni-1 Clinical EEG & eLORETA Workstation")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.on_event("startup")
def startup_event():
    global STATE
    STATE = BrainServiceState()


def compute_mri_slices(vol_t1, grid_x, grid_y, grid_z, verts_mm, power_sq_norm, peak_xyz_mm):
    px, py, pz = [float(v) for v in peak_xyz_mm]
    vi = int(np.clip(round((px + 96.5) / 2.0), 0, 96))
    vj = int(np.clip(round((py + 132.5) / 2.0), 0, 114))
    vk = int(np.clip(round((pz + 78.5) / 2.0), 0, 96))

    top_idx = np.where(power_sq_norm >= 0.08)[0]
    if len(top_idx) == 0:
        top_idx = np.array([int(np.argmax(power_sq_norm))])
    d_pos = verts_mm[top_idx]
    d_val = power_sq_norm[top_idx]
    inv_2sig2 = 1.0 / (2.0 * (13.0 ** 2))

    t1_ax = np.flipud(vol_t1[:, :, vk].T)
    ax_mask = np.abs(d_pos[:, 2] - pz) <= 28.0
    if np.any(ax_mask):
        dp, dv = d_pos[ax_mask], d_val[ax_mask]
        dx2 = (grid_x[None, :] - dp[:, 0][:, None]) ** 2
        dy2 = (grid_y[:, None] - dp[:, 1][None, :]) ** 2
        d3 = (grid_z[vk] - dp[:, 2]) ** 2
        h_ax = np.zeros((115, 97), dtype=np.float32)
        for m in range(len(dv)):
            h_ax = np.maximum(h_ax, dv[m] * np.exp(-(dy2[:, m][:, None] + dx2[m][None, :] + d3[m]) * inv_2sig2))
        h_ax = np.flipud(h_ax)
    else:
        h_ax = np.zeros((115, 97), dtype=np.float32)
    h_ax[t1_ax < 18] = 0.0

    t1_cor = np.flipud(vol_t1[:, vj, :].T)
    cor_mask = np.abs(d_pos[:, 1] - py) <= 28.0
    if np.any(cor_mask):
        dp, dv = d_pos[cor_mask], d_val[cor_mask]
        dx2 = (grid_x[None, :] - dp[:, 0][:, None]) ** 2
        dz2 = (grid_z[:, None] - dp[:, 2][None, :]) ** 2
        d3 = (grid_y[vj] - dp[:, 1]) ** 2
        h_cor = np.zeros((97, 97), dtype=np.float32)
        for m in range(len(dv)):
            h_cor = np.maximum(h_cor, dv[m] * np.exp(-(dz2[:, m][:, None] + dx2[m][None, :] + d3[m]) * inv_2sig2))
        h_cor = np.flipud(h_cor)
    else:
        h_cor = np.zeros((97, 97), dtype=np.float32)
    h_cor[t1_cor < 18] = 0.0

    t1_sag = np.flipud(vol_t1[vi, :, :].T)
    sag_mask = np.abs(d_pos[:, 0] - px) <= 28.0
    if np.any(sag_mask):
        dp, dv = d_pos[sag_mask], d_val[sag_mask]
        dy2 = (grid_y[None, :] - dp[:, 1][:, None]) ** 2
        dz2 = (grid_z[:, None] - dp[:, 2][None, :]) ** 2
        d3 = (grid_x[vi] - dp[:, 0]) ** 2
        h_sag = np.zeros((97, 115), dtype=np.float32)
        for m in range(len(dv)):
            h_sag = np.maximum(h_sag, dv[m] * np.exp(-(dz2[:, m][:, None] + dy2[m][None, :] + d3[m]) * inv_2sig2))
        h_sag = np.flipud(h_sag)
    else:
        h_sag = np.zeros((97, 115), dtype=np.float32)
    h_sag[t1_sag < 18] = 0.0

    return {
        "axial": {
            "w": 97, "h": 115, "t1": t1_ax.tolist(),
            "heat": np.round(np.clip(h_ax, 0.0, 1.0), 3).tolist(),
            "cross": [round(vi / 96.0, 4), round(1.0 - vj / 114.0, 4)],
            "world_w": 192.0, "world_h": 228.0, "world_center": [-0.5, -18.5, round(float(grid_z[vk]), 2)],
        },
        "coronal": {
            "w": 97, "h": 97, "t1": t1_cor.tolist(),
            "heat": np.round(np.clip(h_cor, 0.0, 1.0), 3).tolist(),
            "cross": [round(vi / 96.0, 4), round(1.0 - vk / 96.0, 4)],
            "world_w": 192.0, "world_h": 192.0, "world_center": [-0.5, round(float(grid_y[vj]), 2), 17.5],
        },
        "sagittal": {
            "w": 115, "h": 97, "t1": t1_sag.tolist(),
            "heat": np.round(np.clip(h_sag, 0.0, 1.0), 3).tolist(),
            "cross": [round(vj / 114.0, 4), round(1.0 - vk / 96.0, 4)],
            "world_w": 228.0, "world_h": 192.0, "world_center": [round(float(grid_x[vi]), 2), -18.5, 17.5],
        },
    }


def format_montage_traces(eeg_128_t, anat, montage, bank="landmarks"):
    ch_names = anat["ch_names"]
    m_map = anat["map_10_20"]

    if montage == "longitudinal":
        labels, arrs = [], []
        for name, a, b in LONGITUDINAL_PAIRS:
            labels.append(name)
            arrs.append(eeg_128_t[m_map[a]] - eeg_128_t[m_map[b]])
        traces = np.stack(arrs, axis=0)
        total_ch = len(labels)
    elif montage == "circumferential":
        labels, arrs = [], []
        for name, a, b in CIRCUMFERENTIAL_PAIRS:
            labels.append(name)
            arrs.append(eeg_128_t[m_map[a]] - eeg_128_t[m_map[b]])
        traces = np.stack(arrs, axis=0)
        total_ch = len(labels)
    else:
        if bank == "all128":
            sel = list(range(128))
            labels = [ch_names[i] for i in sel]
            traces = eeg_128_t[sel, :]
        elif bank in ("A", "B", "C", "D"):
            offset = {"A": 0, "B": 32, "C": 64, "D": 96}[bank]
            sel = list(range(offset, offset + 32))
            labels = [ch_names[i] for i in sel]
            traces = eeg_128_t[sel, :]
        else:
            labels = [f"{k} ({ch_names[idx]})" for k, idx in m_map.items()]
            traces = np.stack([eeg_128_t[idx] for idx in m_map.values()], axis=0)
        total_ch = 128

    rms_list = [round(float(np.sqrt(np.mean(tr ** 2))), 3) for tr in traces]
    ptp_list = [round(float(tr.max() - tr.min()), 3) for tr in traces]
    return {
        "channel_count": total_ch,
        "bank": bank,
        "labels": labels,
        "rms": rms_list,
        "ptp": ptp_list,
        "traces": np.round(traces, 3).tolist(),
    }


@app.get("/api/health")
def health():
    return {"status": "ok", "n_user_patients": len(STATE._user_patients), "n_sources": 2052, "n_channels": 128}


@app.post("/api/auth/login")
def login(payload: LoginPayload):
    return {"user": STATE.authenticate(payload.username, payload.password)}


@app.post("/api/auth/register")
def register(payload: RegisterPayload):
    return {"user": STATE.register_clinician(payload.username, payload.password, payload.full_name, payload.role)}


@app.get("/api/anatomy")
def anatomy():
    a = STATE.anat
    return {
        "n_sources": a["n_sources"],
        "n_lh": a["n_lh"],
        "vertices_mm": np.round(a["vertices_mm"], 2).tolist(),
        "centroid_mm": [round(float(x), 2) for x in a["centroid_mm"]],
        "lobes": a["lobes"],
        "sensor_xyz_mm": np.round(a["sensor_xyz_mm"], 2).tolist(),
        "ch_names": a["ch_names"],
        "map_10_20": a["map_10_20"],
        "montages": [
            {"id": "128ch", "label": "Full 128-Ch (BioSemi128)", "solver": "128ch"},
            {"id": "longitudinal", "label": "10-20 Longitudinal Bipolar", "solver": "128ch"},
            {"id": "circumferential", "label": "Circumferential Reduced Bipolar", "solver": "128ch"},
        ],
    }


@app.get("/api/mri_volume")
def mri_volume():
    """Serve MNI152 2mm T1 uint8 volume (97x115x97) in C-order for instant client layer slicing."""
    raw = np.ascontiguousarray(STATE.vol_t1, dtype=np.uint8).tobytes()
    return Response(
        content=raw,
        media_type="application/octet-stream",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/api/patients")
def list_patients(owner: Optional[str] = Query(None)):
    return {"patients": STATE.list_patients_for_owner(owner=owner)}


@app.put("/api/patients/{patient_id}")
def update_patient(patient_id: str, patch: PatientUpdate):
    return {"patient": STATE.update_patient(patient_id, patch)}


@app.delete("/api/patients/{patient_id}")
def delete_patient(patient_id: str):
    STATE.delete_patient(patient_id)
    return {"deleted": patient_id}


@app.post("/api/patients/upload")
async def upload_patient(
    file: UploadFile = File(...),
    owner: str = Form(...),
    name: str = Form("Uploaded Patient EEG"),
    case_id: str = Form("CASE-001"),
    age: int = Form(30),
    sex: str = Form("F"),
    fs: int = Form(100),
    clinical_profile: str = Form("Clinical EEG source localization recording."),
    physician_notes: str = Form(""),
    medication: str = Form("None"),
):
    raw_bytes = await file.read()
    patient = STATE.ingest_upload(
        owner=owner, raw_bytes=raw_bytes, filename=file.filename or "upload.h5",
        name=name, case_id=case_id, age=age, sex=sex, fs_in=fs,
        clinical_profile=clinical_profile, physician_notes=physician_notes, medication=medication,
    )
    return {"patient": patient}


@app.get("/api/patients/{patient_id}/timeline")
def patient_timeline(patient_id: str, bins: int = Query(360, ge=30, le=1800)):
    meta = STATE.get_patient_record(patient_id)
    if meta is None:
        raise HTTPException(404, f"Unknown patient {patient_id}")

    events = meta.get("events", [])
    counts = {"spikes": 0, "ictal": 0, "spindles": 0, "slowing": 0, "evoked": 0, "other": 0}
    for ev in events:
        cat = ev.get("category") or classify_event_category(ev.get("waveform", ""))
        counts[cat] = counts.get(cat, 0) + 1

    hf = STATE.get_h5_handle(patient_id)
    tl = hf["timeline_1hz"][:]
    n_sec = tl.shape[0]
    step = max(1, n_sec // bins)
    ev_by_id = {int(e["event_id"]): e for e in events if "event_id" in e}
    binned = []
    for i in range(0, n_sec, step):
        seg = tl[i : min(n_sec, i + step)]
        ev_vals = seg[:, 3]
        active = ev_vals[ev_vals >= 0]
        ev_id = int(active[0]) if len(active) > 0 else -1
        cat = ev_by_id.get(ev_id, {}).get("category", "none") if ev_id >= 0 else "none"
        binned.append({
            "t_s": float(i),
            "eeg_rms": round(float(np.max(seg[:, 0])), 4),
            "gt_amp": round(float(np.max(seg[:, 1])), 4),
            "event_id": ev_id,
            "category": cat,
        })
    return {
        "patient_id": patient_id,
        "duration_s": meta["duration_s"],
        "category_counts": counts,
        "bins": binned,
        "events": events,
    }


def _pack_active_dipoles(verts: np.ndarray, power_norm: np.ndarray, thresh: float = 0.06, limit: int = 220):
    act_idx = np.where(power_norm >= thresh)[0]
    if len(act_idx) > limit:
        act_idx = act_idx[np.argsort(-power_norm[act_idx])[:limit]]
    return [
        [round(float(verts[i, 0]), 1), round(float(verts[i, 1]), 1), round(float(verts[i, 2]), 1), round(float(power_norm[i]), 3)]
        for i in act_idx
    ]


def _evaluate_solver_slice(
    state: BrainServiceState,
    meta: dict,
    eeg_filt: np.ndarray,
    gt_src: Optional[np.ndarray],
    actual_start_s: float,
    actual_dur_s: float,
    sel_start_s: Optional[float],
    sel_end_s: Optional[float],
    fs: int,
    op_key: str,
    car: bool,
    focus_mode: str,
    solver_used: str,
    include_mri: bool = True,
):
    """Run one inverse solver on an optional >=0.20s sub-selection inside eeg_filt."""
    t_total = eeg_filt.shape[1]
    win_end = actual_start_s + actual_dur_s

    # Enforce >= 0.20 s minimum selection range inside [actual_start_s, win_end]
    if sel_start_s is not None and sel_end_s is not None:
        s_a = max(actual_start_s, min(float(sel_start_s), win_end - 0.20))
        s_b = min(win_end, max(float(sel_end_s), s_a + 0.20))
        if (s_b - s_a) < 0.20:
            s_a = max(actual_start_s, s_b - 0.20)
        i0 = max(0, int(round((s_a - actual_start_s) * fs)))
        i1 = min(t_total, max(i0 + max(1, int(round(0.20 * fs))), int(round((s_b - actual_start_s) * fs))))
    else:
        s_a, s_b = actual_start_s, win_end
        i0, i1 = 0, t_total

    if solver_used == "omninet":
        # If sub-selection < 100 samples (1.0s), center a 100-sample context block around it so temporal convs stay valid
        if (i1 - i0) < 100 and t_total >= 100:
            mid = (i0 + i1) // 2
            c0 = max(0, min(t_total - 100, mid - 50))
            c1 = c0 + 100
            s_chunk, fwd_cos = state.run_omninet_window(eeg_filt[:, c0:c1], apply_car=car)
            s_hat = s_chunk[:, (i0 - c0):(i1 - c0)]
            eeg_slice = eeg_filt[:, i0:i1]
        else:
            eeg_slice = eeg_filt[:, i0:i1]
            s_hat, fwd_cos = state.run_omninet_window(eeg_slice, apply_car=car)
    else:
        eeg_slice = eeg_filt[:, i0:i1]
        s_hat, _, fwd_cos = state.localizer.localize(
            eeg_slice, op_key=op_key, montage="128ch", apply_car=car
        )

    gfp = np.std(eeg_slice, axis=0)
    t_peak_idx = int(np.argmax(gfp))
    if focus_mode == "peak":
        half = max(3, int(round(0.05 * fs)))
        w0 = max(0, t_peak_idx - half)
        w1 = min(s_hat.shape[1], t_peak_idx + half + 1)
        power_sq = np.mean(s_hat[:, w0:w1] ** 2, axis=1)
    else:
        w0, w1 = 0, s_hat.shape[1]
        power_sq = np.mean(s_hat ** 2, axis=1)

    total_energy = float(np.sum(power_sq))
    top20_conc = float(np.sum(np.sort(power_sq)[-20:]) / max(total_energy, 1e-12))
    power_sq_norm = (power_sq / max(float(power_sq.max()), 1e-12)).astype(np.float32)

    peak_dip = int(np.argmax(power_sq_norm))
    lh_e = float(np.sum(power_sq_norm[:1026]))
    rh_e = float(np.sum(power_sq_norm[1026:]))
    lh_frac = lh_e / max(lh_e + rh_e, 1e-12)

    order = np.argsort(-power_sq_norm)
    top_foci = []
    verts = state.anat["vertices_mm"]
    dist_mat = state.localizer.engine.dist_mat
    for idx in order:
        idx_i = int(idx)
        if all(dist_mat[idx_i, prev["dipole"]] > 20.0 for prev in top_foci):
            top_foci.append({
                "dipole": idx_i,
                "lobe": state.anat["lobes"][idx_i],
                "xyz_mm": [round(float(v), 1) for v in verts[idx_i]],
                "norm_power": round(float(power_sq_norm[idx_i]), 3),
            })
        if len(top_foci) >= 5:
            break

    gt_metrics = None
    gt_power_norm = None
    if gt_src is not None:
        gt_sub = gt_src[:, i0:i1]
        gt_sq = np.mean(gt_sub[:, w0:w1] ** 2, axis=1) if focus_mode == "peak" else np.mean(gt_sub ** 2, axis=1)
        if float(gt_sq.max()) > 1e-6:
            gt_peak = int(np.argmax(gt_sq))
            e_t = np.sum(gt_sub ** 2, axis=1)
            e_p = np.sum(s_hat ** 2, axis=1)
            gle = compute_gle_mm(e_t, e_p, dist_mat, threshold=0.50, sentinel_mm=200.0)
            emd = compute_emd_mm(e_t, e_p, dist_mat, top_k=80, sentinel_mm=200.0)
            pr = compute_pearson_r(gt_sub, s_hat, e_t)
            peak_err = float(dist_mat[peak_dip, gt_peak]) if np.isfinite(dist_mat[peak_dip, gt_peak]) else 200.0
            gt_metrics = {
                "gt_peak_dipole": gt_peak,
                "gt_peak_lobe": state.anat["lobes"][gt_peak],
                "gt_peak_xyz_mm": [round(float(v), 1) for v in verts[gt_peak]],
                "peak_geodesic_error_mm": round(peak_err, 2),
                "gle_mm": round(gle, 2),
                "emd_mm": round(emd, 2),
                "pearson_r": round(pr, 4),
            }
            gt_power_norm = np.round(gt_sq / float(gt_sq.max()), 3).tolist()

    scalp_peak = eeg_slice[:, t_peak_idx]
    peak_xyz = [round(float(v), 1) for v in verts[peak_dip]]

    mri_slices = None
    if include_mri:
        mri_slices = compute_mri_slices(
            state.vol_t1, state.grid_x, state.grid_y, state.grid_z, verts, power_sq_norm, peak_xyz
        )

    active_dipoles = _pack_active_dipoles(verts, power_sq_norm, thresh=0.06, limit=220)

    # Time-resolved playback frames strictly within [sel_start_s, sel_end_s]
    n_sel = s_hat.shape[1]
    n_steps = min(n_sel, 26)
    step_idxs = sorted(set(int(round(v)) for v in np.linspace(0, max(0, n_sel - 1), n_steps)))
    raw_frame_pows = []
    for tidx in step_idxs:
        ta, tb = max(0, tidx - 1), min(n_sel, tidx + 2)
        raw_frame_pows.append(np.mean(s_hat[:, ta:tb] ** 2, axis=1))
    ref_max = max(max(float(p.max()) for p in raw_frame_pows), 1e-12) if raw_frame_pows else 1.0

    playback_frames = []
    for tidx, fp in zip(step_idxs, raw_frame_pows):
        fnorm = (fp / ref_max).astype(np.float32)
        fpk = int(np.argmax(fnorm))
        sc_t = eeg_slice[:, tidx]
        playback_frames.append({
            "t_s": round(s_a + tidx / float(fs), 3),
            "sample_idx": int(tidx),
            "peak_dipole": fpk,
            "peak_lobe": state.anat["lobes"][fpk],
            "peak_xyz_mm": [round(float(v), 1) for v in verts[fpk]],
            "active_dipoles": _pack_active_dipoles(verts, fnorm, thresh=0.08, limit=140),
            "scalp_peak_128": np.round(sc_t / max(float(np.abs(sc_t).max()), 1e-8), 3).tolist(),
        })

    ch_preview_idx = list(range(0, 128, 8))  # 16 spread BioSemi channels for mini butterfly preview

    return {
        "solver": solver_used,
        "sel_start_s": round(s_a, 2),
        "sel_end_s": round(s_b, 2),
        "sel_duration_s": round(s_b - s_a, 2),
        "fwd_cosine": round(fwd_cos, 4),
        "lh_energy_fraction": round(lh_frac, 4),
        "top20_concentration": round(top20_conc, 4),
        "peak_dipole": peak_dip,
        "peak_lobe": state.anat["lobes"][peak_dip],
        "peak_xyz_mm": peak_xyz,
        "power_norm": np.round(power_sq_norm, 4).tolist(),
        "active_dipoles": active_dipoles,
        "gt_power_norm": gt_power_norm,
        "top_foci": top_foci,
        "gt_metrics": gt_metrics,
        "mri_slices": mri_slices,
        "scalp_peak_128": np.round(scalp_peak / max(float(np.abs(scalp_peak).max()), 1e-8), 3).tolist(),
        "peak_time_s": round(s_a + t_peak_idx / float(fs), 2),
        "sel_times_s": [round(s_a + k / float(fs), 3) for k in range(n_sel)],
        "sel_gfp": np.round(gfp, 3).tolist(),
        "sel_eeg_preview": np.round(eeg_slice[ch_preview_idx, :], 2).tolist(),
        "playback_frames": playback_frames,
    }


def _prepare_window_eeg(
    patient_id: str, start_s: float, duration_s: float, band: str, notch: str, car: bool
):
    meta = STATE.get_patient_record(patient_id)
    if meta is None:
        raise HTTPException(404, f"Unknown patient {patient_id}")
    fs = int(meta["fs"])
    hf = STATE.get_h5_handle(patient_id)
    max_start = max(0.0, float(meta["duration_s"]) - duration_s)
    actual_start_s = min(start_s, max_start)
    actual_dur_s = min(duration_s, float(meta["duration_s"]))
    s0 = int(round(actual_start_s * fs))
    s1 = s0 + int(round(actual_dur_s * fs))
    eeg = hf["EEG"][s0:s1, :].T.astype(np.float32)

    gt_src = None
    events = meta.get("events", [])
    if events and "centers" in events[0]:
        gt_src = reconstruct_window_ground_truth(
            events, actual_start_s, actual_dur_s, fs, STATE.localizer.engine.dist_mat
        )
    eeg_filt = apply_eeg_filters(eeg, fs=fs, band=band, notch=notch, car=car)

    win_end = actual_start_s + actual_dur_s
    active_events = [
        ev for ev in events
        if (ev["t_start_s"] + ev["duration_s"]) > actual_start_s and ev["t_start_s"] < win_end
    ]
    return meta, fs, actual_start_s, actual_dur_s, eeg_filt, gt_src, active_events


@app.get("/api/patients/{patient_id}/window")
def localize_window(
    patient_id: str,
    start_s: float = Query(0.0, ge=0.0),
    duration_s: float = Query(2.0, ge=0.5, le=10.0),
    sel_start_s: Optional[float] = Query(None),
    sel_end_s: Optional[float] = Query(None),
    lam: str = Query("0.05"),
    montage: str = Query("128ch"),
    band: str = Query("all"),
    notch: str = Query("off"),
    car: bool = Query(True),
    bank: str = Query("landmarks"),
    focus_mode: str = Query("peak"),
    solver: str = Query("omninet"),
):
    t0_req = time.time()
    op_key = LAM_TO_KEY.get(lam, "K_005")
    solver_used = "omninet" if solver == "omninet" else "eloreta"

    meta, fs, actual_start_s, actual_dur_s, eeg_filt, gt_src, active_events = _prepare_window_eeg(
        patient_id, start_s, duration_s, band, notch, car
    )
    res = _evaluate_solver_slice(
        STATE, meta, eeg_filt, gt_src, actual_start_s, actual_dur_s,
        sel_start_s, sel_end_s, fs, op_key, car, focus_mode, solver_used, include_mri=True,
    )
    elapsed_ms = round((time.time() - t0_req) * 1000.0, 2)
    traces_payload = format_montage_traces(eeg_filt, STATE.anat, montage, bank=bank)

    return {
        "patient_id": patient_id,
        "start_s": round(actual_start_s, 2),
        "duration_s": round(actual_dur_s, 2),
        "fs": fs,
        "lambda": lam,
        "montage": montage,
        "filters": {"band": band, "notch": notch, "car": car},
        "solver_channels": 128,
        "focus_mode": focus_mode,
        "elapsed_ms": elapsed_ms,
        "active_events": active_events,
        "eeg": traces_payload,
        **res,
    }


@app.get("/api/patients/{patient_id}/compare")
def compare_window(
    patient_id: str,
    start_s: float = Query(0.0, ge=0.0),
    duration_s: float = Query(2.0, ge=0.5, le=10.0),
    sel_start_s: Optional[float] = Query(None),
    sel_end_s: Optional[float] = Query(None),
    lam: str = Query("0.05"),
    band: str = Query("raw"),
    notch: str = Query("off"),
    car: bool = Query(True),
    focus_mode: str = Query("peak"),
):
    """Run BOTH Classical eLORETA and Hybrid OmniNet-ESI side-by-side on the exact same slice."""
    t0_req = time.time()
    op_key = LAM_TO_KEY.get(lam, "K_005")
    meta, fs, actual_start_s, actual_dur_s, eeg_filt, gt_src, active_events = _prepare_window_eeg(
        patient_id, start_s, duration_s, band, notch, car
    )

    res_el = _evaluate_solver_slice(
        STATE, meta, eeg_filt, gt_src, actual_start_s, actual_dur_s,
        sel_start_s, sel_end_s, fs, op_key, car, focus_mode, "eloreta", include_mri=True,
    )
    res_om = _evaluate_solver_slice(
        STATE, meta, eeg_filt, gt_src, actual_start_s, actual_dur_s,
        sel_start_s, sel_end_s, fs, op_key, car, focus_mode, "omninet", include_mri=True,
    )

    dist_mat = STATE.localizer.engine.dist_mat
    d_pk = dist_mat[res_el["peak_dipole"], res_om["peak_dipole"]]
    peak_sep_mm = round(float(d_pk), 2) if np.isfinite(d_pk) else 200.0

    p_el = np.array(res_el["power_norm"], dtype=np.float32)
    p_om = np.array(res_om["power_norm"], dtype=np.float32)
    spatial_cos = float(np.sum(p_el * p_om) / (np.linalg.norm(p_el) * np.linalg.norm(p_om) + 1e-12))

    comparison = {
        "peak_separation_mm": peak_sep_mm,
        "spatial_cosine_similarity": round(spatial_cos, 4),
        "focus_gain_ratio": round(res_om["top20_concentration"] / max(res_el["top20_concentration"], 1e-6), 2),
        "fwd_cosine_delta": round(res_om["fwd_cosine"] - res_el["fwd_cosine"], 4),
    }
    if res_el["gt_metrics"] and res_om["gt_metrics"]:
        ge, go = res_el["gt_metrics"], res_om["gt_metrics"]
        comparison["gt_deltas"] = {
            "gle_delta_mm": round(go["gle_mm"] - ge["gle_mm"], 2),
            "emd_delta_mm": round(go["emd_mm"] - ge["emd_mm"], 2),
            "peak_err_delta_mm": round(go["peak_geodesic_error_mm"] - ge["peak_geodesic_error_mm"], 2),
            "r_delta": round(go["pearson_r"] - ge["pearson_r"], 4),
            "winner": "OmniNet-ESI" if go["gle_mm"] < ge["gle_mm"] else ("Tie" if go["gle_mm"] == ge["gle_mm"] else "eLORETA"),
        }

    return {
        "patient_id": patient_id,
        "sel_start_s": res_om["sel_start_s"],
        "sel_end_s": res_om["sel_end_s"],
        "sel_duration_s": res_om["sel_duration_s"],
        "elapsed_ms": round((time.time() - t0_req) * 1000.0, 2),
        "active_events": active_events,
        "eloreta": res_el,
        "omninet": res_om,
        "comparison": comparison,
    }


@app.get("/api/benchmarks")
def benchmarks():
    res_dir = os.path.join(STATE.esi_dir, "results")
    out = {}
    for key, fn in [
        ("baseline_128ch", "baseline_eloreta.json"),
        ("baseline_64ch", "baseline_eloreta_64ch.json"),
        ("audvis", "eloreta_audvis_report.json"),
        ("ieee_table", "ieee_main_table.json"),
        ("ablation_64ch", "ablation_64ch.json"),
        ("omninet_audvis", "real_human_audvis_report.json"),
        ("latency", "latency_benchmark.json"),
    ]:
        p = os.path.join(res_dir, fn)
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                out[key] = json.load(f)
    return out


DIST_DIR = os.path.join(BASE_DIR, "frontend", "dist")
if os.path.isdir(DIST_DIR):
    assets_dir = os.path.join(DIST_DIR, "assets")
    if os.path.isdir(assets_dir):
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        target = os.path.join(DIST_DIR, full_path)
        if full_path and os.path.isfile(target):
            return FileResponse(target)
        return FileResponse(
            os.path.join(DIST_DIR, "index.html"),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
