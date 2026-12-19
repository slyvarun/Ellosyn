import React, { useEffect, useState } from "react";
import { Upload, X } from "lucide-react";

export function EditPatientModal({ patient, onClose, onSaved }) {
  const [form, setForm] = useState({
    name: "",
    case_id: "",
    age: 35,
    sex: "F",
    medication: "",
    clinical_profile: "",
    physician_notes: "",
  });
  const [saving, setSaving] = useState(false);
  const [err, setErr] = useState("");

  useEffect(() => {
    if (patient) {
      setForm({
        name: patient.name || "",
        case_id: patient.case_id || "",
        age: patient.age ?? 35,
        sex: patient.sex || "U",
        medication: patient.medication || "",
        clinical_profile: patient.clinical_profile || "",
        physician_notes: patient.physician_notes || "",
      });
    }
  }, [patient]);

  if (!patient) return null;

  const submit = async (e) => {
    e.preventDefault();
    setSaving(true);
    setErr("");
    try {
      const res = await fetch(`/api/patients/${encodeURIComponent(patient.id)}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...form, age: Number(form.age) }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      onSaved(data.patient);
      onClose();
    } catch (e2) {
      setErr(e2.message);
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="modal-backdrop">
      <div className="modal-card">
        <div className="card-header">
          <div>
            <div className="card-title">Edit Patient Details ({patient.case_id || patient.id})</div>
            <div className="card-sub">Saved locally to clinician database</div>
          </div>
          <button className="btn" onClick={onClose} title="Close"><X size={14} /></button>
        </div>
        <form onSubmit={submit} className="card-body" style={{ display: "grid", gap: 10 }}>
          <label className="form-field">
            <span>Patient Name</span>
            <input value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} required />
          </label>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 90px 90px", gap: 8 }}>
            <label className="form-field">
              <span>Case / MRN ID</span>
              <input value={form.case_id} onChange={(e) => setForm({ ...form, case_id: e.target.value })} />
            </label>
            <label className="form-field">
              <span>Age</span>
              <input type="number" min="0" max="120" value={form.age} onChange={(e) => setForm({ ...form, age: e.target.value })} />
            </label>
            <label className="form-field">
              <span>Sex</span>
              <select value={form.sex} onChange={(e) => setForm({ ...form, sex: e.target.value })}>
                <option value="F">F</option>
                <option value="M">M</option>
                <option value="U">Other</option>
              </select>
            </label>
          </div>
          <label className="form-field">
            <span>Medication</span>
            <input value={form.medication} onChange={(e) => setForm({ ...form, medication: e.target.value })} />
          </label>
          <label className="form-field">
            <span>Clinical Profile / Diagnosis</span>
            <textarea rows={2} value={form.clinical_profile} onChange={(e) => setForm({ ...form, clinical_profile: e.target.value })} />
          </label>
          <label className="form-field">
            <span>Physician Notes</span>
            <textarea rows={2} value={form.physician_notes} onChange={(e) => setForm({ ...form, physician_notes: e.target.value })} />
          </label>
          {err && <div className="badge badge-red">{err}</div>}
          <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
            <button type="button" className="btn" onClick={onClose}>Cancel</button>
            <button type="submit" className="btn btn-primary" disabled={saving}>
              {saving ? "Saving..." : "Save Changes"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}

export function UploadPatientModal({ open, owner, onClose, onUploaded }) {
  const [file, setFile] = useState(null);
  const [name, setName] = useState("");
  const [caseId, setCaseId] = useState("");
  const [age, setAge] = useState(28);
  const [sex, setSex] = useState("F");
  const [fs, setFs] = useState(100);
  const [medication, setMedication] = useState("None");
  const [clinicalProfile, setClinicalProfile] = useState("");
  const [physicianNotes, setPhysicianNotes] = useState("");
  const [uploading, setUploading] = useState(false);
  const [err, setErr] = useState("");

  if (!open) return null;

  const submit = async (e) => {
    e.preventDefault();
    if (!file) {
      setErr("Choose an EEG file (.h5, .mat, .npy, or .csv) first.");
      return;
    }
    setUploading(true);
    setErr("");
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("owner", owner);
      fd.append("name", name || file.name.replace(/\.[^.]+$/, ""));
      fd.append("case_id", caseId || `CASE-${Math.floor(100 + Math.random() * 900)}`);
      fd.append("age", String(age));
      fd.append("sex", sex);
      fd.append("fs", String(fs));
      fd.append("medication", medication);
      fd.append("clinical_profile", clinicalProfile || "EEG source localization study.");
      fd.append("physician_notes", physicianNotes);

      const res = await fetch("/api/patients/upload", { method: "POST", body: fd });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      setFile(null);
      setName("");
      setCaseId("");
      setClinicalProfile("");
      setPhysicianNotes("");
      onUploaded(data.patient);
      onClose();
    } catch (e2) {
      setErr(e2.message);
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="modal-backdrop">
      <div className="modal-card">
        <div className="card-header">
          <div>
            <div className="card-title">Add & Upload Patient EEG (@{owner})</div>
            <div className="card-sub">Supports .h5, .mat, .npy, or .csv · Saved locally to this clinician</div>
          </div>
          <button className="btn" onClick={onClose} title="Close"><X size={14} /></button>
        </div>
        <form onSubmit={submit} className="card-body" style={{ display: "grid", gap: 8, overflow: "hidden" }}>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
            <label className="form-field">
              <span>EEG File (.h5 / .mat / .npy / .csv)</span>
              <input type="file" accept=".h5,.hdf5,.mat,.npy,.csv" onChange={(e) => setFile(e.target.files?.[0] || null)} required />
            </label>
            <label className="form-field">
              <span>Patient Name</span>
              <input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Patient 01" required />
            </label>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 70px 70px 85px", gap: 8 }}>
            <label className="form-field">
              <span>Case ID</span>
              <input value={caseId} onChange={(e) => setCaseId(e.target.value)} placeholder="CASE-101" />
            </label>
            <label className="form-field">
              <span>Age</span>
              <input type="number" min="0" max="120" value={age} onChange={(e) => setAge(e.target.value)} />
            </label>
            <label className="form-field">
              <span>Sex</span>
              <select value={sex} onChange={(e) => setSex(e.target.value)}>
                <option value="F">F</option>
                <option value="M">M</option>
                <option value="U">Other</option>
              </select>
            </label>
            <label className="form-field">
              <span>Sample Hz</span>
              <input type="number" min="50" max="2048" value={fs} onChange={(e) => setFs(e.target.value)} />
            </label>
          </div>
          <label className="form-field">
            <span>Medication</span>
            <input value={medication} onChange={(e) => setMedication(e.target.value)} />
          </label>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
            <label className="form-field">
              <span>Clinical Profile</span>
              <textarea rows={2} value={clinicalProfile} onChange={(e) => setClinicalProfile(e.target.value)} placeholder="Symptoms / type..." />
            </label>
            <label className="form-field">
              <span>Physician Notes</span>
              <textarea rows={2} value={physicianNotes} onChange={(e) => setPhysicianNotes(e.target.value)} />
            </label>
          </div>
          {err && <div className="badge badge-red">{err}</div>}
          <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
            <button type="button" className="btn" onClick={onClose}>Cancel</button>
            <button type="submit" className="btn btn-primary" disabled={uploading}>
              <Upload size={14} />
              {uploading ? "Uploading & Indexing..." : "Save & Open EEG Waves"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
