import React, { useState } from "react";
import { X } from "lucide-react";

const POS_10_20 = {
  Fp1: [92, 42], Fp2: [148, 42],
  F7: [54, 76], F3: [88, 78], Fz: [120, 78], F4: [152, 78], F8: [186, 76],
  T3: [40, 120], C3: [84, 120], Cz: [120, 120], C4: [156, 120], T4: [200, 120],
  T5: [54, 164], P3: [88, 162], Pz: [120, 162], P4: [152, 162], T6: [186, 164],
  O1: [92, 198], O2: [148, 198],
};

const LONGITUDINAL_EDGES = [
  ["Fp1", "F7"], ["F7", "T3"], ["T3", "T5"], ["T5", "O1"],
  ["Fp1", "F3"], ["F3", "C3"], ["C3", "P3"], ["P3", "O1"],
  ["Fz", "Cz"], ["Cz", "Pz"],
  ["Fp2", "F4"], ["F4", "C4"], ["C4", "P4"], ["P4", "O2"],
  ["Fp2", "F8"], ["F8", "T4"], ["T4", "T6"], ["T6", "O2"],
];

const CIRCUMFERENTIAL_EDGES = [
  ["Fp1", "F7"], ["F7", "T3"], ["T3", "T5"], ["T5", "O1"],
  ["Fp2", "F8"], ["F8", "T4"], ["T4", "T6"], ["T6", "O2"],
];

export function MontageMiniWindow({ open, onClose, anatomy, montage, onSelectMontage, bank, onSelectBank }) {
  if (!open) return null;
  const edges =
    montage === "longitudinal"
      ? LONGITUDINAL_EDGES
      : montage === "circumferential"
      ? CIRCUMFERENTIAL_EDGES
      : [];

  return (
    <div className="modal-backdrop">
      <div className="modal-card" style={{ maxWidth: 640 }}>
        <div className="card-header">
          <div>
            <div className="card-title">Montage & Channel Array Visualizer</div>
            <div className="card-sub">Switch clinical montage or 128-ch / 64-ch bank (closes cleanly via ×)</div>
          </div>
          <button className="btn" onClick={onClose} title="Close"><X size={14} /></button>
        </div>

        <div className="card-body" style={{ display: "grid", gridTemplateColumns: "1fr 240px", gap: 16, alignItems: "center" }}>
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <div className="field-label">Select Montage</div>
            {(anatomy?.montages || []).map((m) => (
              <button
                key={m.id}
                className={`btn ${montage === m.id ? "btn-primary" : ""}`}
                style={{ justifyContent: "space-between", height: 34 }}
                onClick={() => onSelectMontage(m.id)}
              >
                <span>{m.label}</span>
                <span
                  className="badge"
                  style={{
                    background: montage === m.id ? "rgba(255,255,255,0.2)" : "#f1f5f9",
                    color: montage === m.id ? "#ffffff" : "#475569",
                    border: "none",
                  }}
                >
                  {m.solver}
                </span>
              </button>
            ))}

            {montage === "128ch" && (
              <div style={{ marginTop: 6 }}>
                <div className="field-label" style={{ marginBottom: 4 }}>Channel View</div>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                  {[
                    ["all128", "All 128"],
                    ["landmarks", "10-20"],
                    ["A", "A1-32"],
                    ["B", "B1-32"],
                    ["C", "C1-32"],
                    ["D", "D1-32"],
                  ].map(([id, lbl]) => (
                    <button key={id} className={`btn-chip ${bank === id ? "active" : ""}`} onClick={() => onSelectBank(id)}>
                      {lbl}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div style={{ border: "1px solid #e2e8f0", borderRadius: 10, padding: 10, background: "#ffffff" }}>
            <div style={{ fontSize: 11, fontWeight: 700, color: "#475569", marginBottom: 6, textAlign: "center" }}>
              {montage === "longitudinal"
                ? "Longitudinal Bipolar"
                : montage === "circumferential"
                ? "Circumferential Reduced"
                : "Full 128-Ch BioSemi"}
            </div>
            <svg viewBox="0 0 240 240" style={{ width: "100%", display: "block" }}>
              <polygon points="112,24 120,11 128,24" fill="none" stroke="#64748b" strokeWidth="1.5" />
              <ellipse cx="22" cy="120" rx="6" ry="14" fill="none" stroke="#64748b" strokeWidth="1.5" />
              <ellipse cx="218" cy="120" rx="6" ry="14" fill="none" stroke="#64748b" strokeWidth="1.5" />
              <circle cx="120" cy="120" r="95" fill="#f8fafc" stroke="#334155" strokeWidth="2" />
              <line x1="120" y1="25" x2="120" y2="215" stroke="#cbd5e1" strokeDasharray="4 4" />
              <line x1="25" y1="120" x2="215" y2="120" stroke="#cbd5e1" strokeDasharray="4 4" />

              {edges.map(([a, b], i) => {
                const [x1, y1] = POS_10_20[a];
                const [x2, y2] = POS_10_20[b];
                return <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} stroke={montage === "longitudinal" ? "#ea580c" : "#1d4ed8"} strokeWidth="3" />;
              })}

              {Object.entries(POS_10_20).map(([lbl, [x, y]]) => (
                <g key={lbl}>
                  <circle cx={x} cy={y} r="10" fill="#ffffff" stroke={montage === "64ch" ? "#1d4ed8" : "#334155"} strokeWidth="1.5" />
                  <text x={x} y={y + 3} textAnchor="middle" fontSize="8" fontWeight="700" fill="#0f172a">{lbl}</text>
                </g>
              ))}
            </svg>
          </div>
        </div>
      </div>
    </div>
  );
}

export function FiltersMiniWindow({
  open,
  onClose,
  band,
  onChangeBand,
  notch,
  onChangeNotch,
  car,
  onChangeCar,
  durationS,
  onChangeDurationS,
  lam,
  onChangeLam,
}) {
  if (!open) return null;
  return (
    <div className="modal-backdrop">
      <div className="modal-card" style={{ maxWidth: 480 }}>
        <div className="card-header">
          <div>
            <div className="card-title">DSP Filters & Solver Parameters</div>
            <div className="card-sub">Applies live to EEG waves and eLORETA localization</div>
          </div>
          <button className="btn" onClick={onClose} title="Close"><X size={14} /></button>
        </div>

        <div className="card-body" style={{ display: "grid", gap: 14 }}>
          <div>
            <div className="field-label" style={{ marginBottom: 6 }}>Frequency Bandpass</div>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
              {[
                ["all", "All (0.5–45 Hz)"],
                ["delta", "Delta (0.5–4 Hz)"],
                ["theta", "Theta (4–8 Hz)"],
                ["alpha", "Alpha (8–13 Hz)"],
                ["beta", "Beta (13–30 Hz)"],
                ["gamma", "Gamma (30–45 Hz)"],
                ["raw", "Raw Unfiltered"],
              ].map(([id, lbl]) => (
                <button key={id} className={`btn-chip ${band === id ? "active" : ""}`} onClick={() => onChangeBand(id)}>
                  {lbl}
                </button>
              ))}
            </div>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10 }}>
            <label className="form-field">
              <span>Line / Notch Filter</span>
              <select value={notch} onChange={(e) => onChangeNotch(e.target.value)}>
                <option value="off">Off</option>
                <option value="50">50 Hz / 44 Hz LP</option>
                <option value="60">60 Hz Notch</option>
              </select>
            </label>
            <label className="form-field">
              <span>Epoch Window</span>
              <select value={durationS} onChange={(e) => onChangeDurationS(parseFloat(e.target.value))}>
                <option value={1}>1.0 s</option>
                <option value={2}>2.0 s</option>
                <option value={4}>4.0 s</option>
              </select>
            </label>
            <label className="form-field">
              <span>eLORETA λ</span>
              <select value={lam} onChange={(e) => onChangeLam(e.target.value)}>
                <option value="0.005">0.005 (Sharp)</option>
                <option value="0.05">0.05 (Standard)</option>
                <option value="0.25">0.25 (Smooth)</option>
              </select>
            </label>
          </div>

          <label style={{ fontSize: 12, fontWeight: 600, color: "#0f172a", display: "flex", alignItems: "center", gap: 6 }}>
            <input type="checkbox" checked={car} onChange={(e) => onChangeCar(e.target.checked)} />
            Enable Common Average Reference (CAR)
          </label>
        </div>
      </div>
    </div>
  );
}

const CAT_COLORS = {
  spikes: { bg: "#fef2f2", fg: "#dc2626", label: "SPIKE" },
  ictal: { bg: "#fff7ed", fg: "#ea580c", label: "ICTAL" },
  spindles: { bg: "#eff6ff", fg: "#1d4ed8", label: "SPINDLE" },
  slowing: { bg: "#f3e8ff", fg: "#7e22ce", label: "SLOWING" },
  evoked: { bg: "#ecfdf5", fg: "#047857", label: "EVOKED" },
};

function fmtClock(sec) {
  const s = Math.max(0, Math.floor(sec));
  return [Math.floor(s / 3600), Math.floor((s % 3600) / 60), s % 60].map((v) => String(v).padStart(2, "0")).join(":");
}

export function EventsMiniWindow({ open, onClose, timeline, onJumpWaves, onJumpSource }) {
  const [filter, setFilter] = useState("all");
  const [pageIdx, setPageIdx] = useState(0);
  if (!open) return null;

  const events = timeline?.events || [];
  const counts = timeline?.category_counts || {};
  const list = filter === "all" ? events : events.filter((e) => e.category === filter);
  const perPage = 8;
  const totalPages = Math.max(1, Math.ceil(list.length / perPage));
  const safePage = Math.min(pageIdx, totalPages - 1);
  const pageItems = list.slice(safePage * perPage, (safePage + 1) * perPage);

  return (
    <div className="modal-backdrop">
      <div className="modal-card" style={{ maxWidth: 820, display: "flex", flexDirection: "column", overflow: "hidden" }}>
        <div className="card-header" style={{ flexWrap: "wrap", gap: 8 }}>
          <div>
            <div className="card-title">Spikes, Ictal Chirps & Clinical Events</div>
            <div className="card-sub">Jump directly to EEG waves or open the 3D Source Localization mini window</div>
          </div>
          <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
            {[
              ["all", `All (${events.length})`],
              ["spikes", `Spikes (${counts.spikes || 0})`],
              ["ictal", `Ictal (${counts.ictal || 0})`],
              ["spindles", `Spindles (${counts.spindles || 0})`],
              ["slowing", `Slowing (${counts.slowing || 0})`],
            ].map(([id, lbl]) => (
              <button
                key={id}
                className={`btn-chip ${filter === id ? "active" : ""}`}
                onClick={() => { setFilter(id); setPageIdx(0); }}
              >
                {lbl}
              </button>
            ))}
            <button className="btn" onClick={onClose} title="Close"><X size={14} /></button>
          </div>
        </div>

        <div className="card-body" style={{ overflow: "hidden" }}>
          {list.length === 0 ? (
            <div style={{ color: "#64748b", textAlign: "center", padding: 24 }}>No annotated events in this filter.</div>
          ) : (
            <>
              <table className="clean-table">
                <thead>
                  <tr>
                    <th>Time</th>
                    <th>Type</th>
                    <th>Waveform</th>
                    <th>Origin</th>
                    <th>Dur</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {pageItems.map((ev) => {
                    const cs = CAT_COLORS[ev.category] || { bg: "#f1f5f9", fg: "#334155", label: "EVENT" };
                    return (
                      <tr key={ev.event_id}>
                        <td style={{ fontWeight: 700 }}>{fmtClock(ev.t_start_s)}</td>
                        <td><span className="badge" style={{ background: cs.bg, color: cs.fg, borderColor: cs.fg }}>{cs.label}</span></td>
                        <td>{ev.waveform}</td>
                        <td>{ev.label}</td>
                        <td>{ev.duration_s}s</td>
                        <td style={{ display: "flex", gap: 6 }}>
                          <button className="btn-chip" onClick={() => onJumpWaves(ev.t_start_s)}>Waves</button>
                          <button className="btn-chip active" onClick={() => onJumpSource(ev.t_start_s)}>3D Brain</button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 10 }}>
                <span className="card-sub">Showing {safePage * perPage + 1}–{Math.min((safePage + 1) * perPage, list.length)} of {list.length}</span>
                <div style={{ display: "flex", gap: 6 }}>
                  <button className="btn-chip" disabled={safePage === 0} onClick={() => setPageIdx((p) => Math.max(0, p - 1))}>Prev</button>
                  <span className="badge">Page {safePage + 1} / {totalPages}</span>
                  <button className="btn-chip" disabled={safePage >= totalPages - 1} onClick={() => setPageIdx((p) => Math.min(totalPages - 1, p + 1))}>Next</button>
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
