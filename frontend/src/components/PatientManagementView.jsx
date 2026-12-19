import React, { useState } from "react";
import { Activity, Edit3, FolderPlus, Trash2, Upload } from "lucide-react";

function fmtDur(sec) {
  if (!sec) return "0s";
  if (sec < 60) return `${sec}s`;
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  return h > 0 ? `${h}h ${String(m).padStart(2, "0")}m` : `${m}m`;
}

export default function PatientManagementView({
  user,
  patients,
  onViewData,
  onEditPatient,
  onDeletePatient,
  onOpenUpload,
}) {
  const [pageIdx, setPageIdx] = useState(0);
  const perPage = 6;
  const totalPages = Math.max(1, Math.ceil(patients.length / perPage));
  const safePage = Math.min(pageIdx, totalPages - 1);
  const pageItems = patients.slice(safePage * perPage, (safePage + 1) * perPage);

  return (
    <div style={{ maxWidth: 1180, margin: "0 auto", width: "100%", height: "100%", display: "flex", flexDirection: "column", overflow: "hidden" }}>
      <div className="card" style={{ height: "100%", overflow: "hidden" }}>
        <div className="card-header">
          <div>
            <div className="card-title" style={{ fontSize: 16 }}>
              Patients List — {user.full_name}
            </div>
            <div className="card-sub">
              Showing recordings saved under account <strong>@{user.username}</strong> ({user.role}). Stored locally in patient_sim_data.
            </div>
          </div>
          <button className="btn btn-primary" onClick={onOpenUpload} style={{ height: 34, padding: "0 14px" }}>
            <Upload size={14} />
            Add / Upload Patient EEG
          </button>
        </div>

        <div className="card-body" style={{ overflow: "hidden", display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
          {patients.length === 0 ? (
            <div
              style={{
                border: "2px dashed #cbd5e1",
                borderRadius: 12,
                padding: "40px 24px",
                textAlign: "center",
                background: "#f8fafc",
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                gap: 10,
              }}
            >
              <FolderPlus size={34} color="#1d4ed8" />
              <div style={{ fontWeight: 700, fontSize: 15, color: "#0f172a" }}>
                No patients added for @{user.username} yet
              </div>
              <div style={{ fontSize: 12, color: "#64748b", maxWidth: 480 }}>
                Add a patient by uploading an EEG file (.h5, .mat, .npy, or .csv) and filling in patient metadata. All data is saved locally under your login.
              </div>
              <button className="btn btn-primary" onClick={onOpenUpload} style={{ height: 36, padding: "0 16px", marginTop: 4 }}>
                <Upload size={14} />
                Add First Patient
              </button>
            </div>
          ) : (
            <>
              <table className="clean-table">
                <thead>
                  <tr>
                    <th>Case ID</th>
                    <th>Patient Name</th>
                    <th>Age / Sex</th>
                    <th>Duration</th>
                    <th>Channels / Hz</th>
                    <th>Events</th>
                    <th>Clinical Profile & Notes</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {pageItems.map((p) => (
                    <tr key={p.id}>
                      <td><span className="badge badge-blue">{p.case_id || p.id}</span></td>
                      <td style={{ fontWeight: 700 }}>{p.name}</td>
                      <td>{p.age ?? "—"} / {p.sex || "—"}</td>
                      <td>{fmtDur(p.duration_s)}</td>
                      <td>{p.n_channels} ch · {p.fs} Hz</td>
                      <td><span className="badge">{p.n_events ?? 0}</span></td>
                      <td style={{ maxWidth: 280, color: "#475569" }}>
                        <div>{p.clinical_profile}</div>
                        {p.physician_notes && (
                          <div style={{ fontSize: 11, color: "#64748b" }}>Notes: {p.physician_notes}</div>
                        )}
                      </td>
                      <td>
                        <div style={{ display: "flex", gap: 6 }}>
                          <button className="btn btn-primary" onClick={() => onViewData(p.id)}>
                            <Activity size={13} />
                            View Data
                          </button>
                          <button className="btn" onClick={() => onEditPatient(p)} title="Edit patient info">
                            <Edit3 size={13} />
                            Edit
                          </button>
                          <button
                            className="btn"
                            onClick={() => onDeletePatient(p.id)}
                            title="Remove patient"
                            style={{ color: "#dc2626" }}
                          >
                            <Trash2 size={13} />
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>

              {totalPages > 1 && (
                <div style={{ display: "flex", justifyContent: "flex-end", alignItems: "center", gap: 6, marginTop: 8 }}>
                  <button className="btn-chip" disabled={safePage === 0} onClick={() => setPageIdx((x) => Math.max(0, x - 1))}>Prev</button>
                  <span className="badge">Page {safePage + 1} / {totalPages}</span>
                  <button className="btn-chip" disabled={safePage >= totalPages - 1} onClick={() => setPageIdx((x) => Math.min(totalPages - 1, x + 1))}>Next</button>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
