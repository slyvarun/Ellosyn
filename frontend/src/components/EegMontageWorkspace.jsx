import React, { useEffect, useMemo, useRef, useState } from "react";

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

function MontageDiagram({ montage, onSelectMontage, montages }) {
  const edges =
    montage === "longitudinal"
      ? LONGITUDINAL_EDGES
      : montage === "circumferential"
      ? CIRCUMFERENTIAL_EDGES
      : [];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
        {(montages || []).map((m) => (
          <button
            key={m.id}
            className={`btn ${montage === m.id ? "btn-primary" : ""}`}
            style={{ justifyContent: "space-between", height: 32 }}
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
      </div>

      <div style={{ border: "1px solid #e2e8f0", borderRadius: 8, padding: 8, background: "#ffffff" }}>
        <div style={{ fontSize: 11, fontWeight: 700, color: "#475569", marginBottom: 4, textAlign: "center" }}>
          {montage === "longitudinal"
            ? "Longitudinal Bipolar Montage"
            : montage === "circumferential"
            ? "Circumferential Reduced Montage"
            : montage === "64ch"
            ? "64-Ch Zero-Shot Subsampled Array"
            : "Full 128-Ch BioSemi Array"}
        </div>
        <svg viewBox="0 0 240 240" style={{ width: "100%", maxWidth: 215, display: "block", margin: "0 auto" }}>
          <polygon points="112,24 120,11 128,24" fill="none" stroke="#64748b" strokeWidth="1.5" />
          <ellipse cx="22" cy="120" rx="6" ry="14" fill="none" stroke="#64748b" strokeWidth="1.5" />
          <ellipse cx="218" cy="120" rx="6" ry="14" fill="none" stroke="#64748b" strokeWidth="1.5" />
          <circle cx="120" cy="120" r="95" fill="#f8fafc" stroke="#334155" strokeWidth="2" />
          <line x1="120" y1="25" x2="120" y2="215" stroke="#cbd5e1" strokeDasharray="4 4" />
          <line x1="25" y1="120" x2="215" y2="120" stroke="#cbd5e1" strokeDasharray="4 4" />

          {edges.map(([a, b], i) => {
            const [x1, y1] = POS_10_20[a];
            const [x2, y2] = POS_10_20[b];
            const strokeCol = montage === "longitudinal" ? "#ea580c" : "#1d4ed8";
            return <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} stroke={strokeCol} strokeWidth="3" />;
          })}

          {Object.entries(POS_10_20).map(([lbl, [x, y]]) => (
            <g key={lbl}>
              <circle
                cx={x}
                cy={y}
                r="10"
                fill="#ffffff"
                stroke={montage === "64ch" ? "#1d4ed8" : "#334155"}
                strokeWidth="1.5"
              />
              <text x={x} y={y + 3} textAnchor="middle" fontSize="8" fontWeight="700" fill="#0f172a">
                {lbl}
              </text>
            </g>
          ))}
        </svg>
      </div>
    </div>
  );
}

export default function EegMontageWorkspace({
  anatomy,
  windowData,
  montage,
  onSelectMontage,
  bank,
  onSelectBank,
}) {
  const canvasRef = useRef(null);
  const [gain, setGain] = useState(1.0);
  const [selectedIdx, setSelectedIdx] = useState(null);
  const [hiddenMap, setHiddenMap] = useState({});

  useEffect(() => {
    setSelectedIdx(null);
    setHiddenMap({});
  }, [montage, bank]);

  const visibleChannels = useMemo(() => {
    const eeg = windowData?.eeg;
    if (!eeg?.labels) return [];
    return eeg.labels
      .map((lbl, idx) => ({
        idx,
        label: lbl,
        trace: eeg.traces[idx],
        rms: eeg.rms?.[idx] ?? 0,
        ptp: eeg.ptp?.[idx] ?? 0,
      }))
      .filter((c) => (selectedIdx !== null ? c.idx === selectedIdx : !hiddenMap[c.idx]));
  }, [windowData, selectedIdx, hiddenMap]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !windowData?.eeg || visibleChannels.length === 0) return;

    const nCh = visibleChannels.length;
    const nSamp = visibleChannels[0].trace.length;
    const w = canvas.clientWidth || 800;
    const h = Math.max(460, nCh * 30 + 36);
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, w, h);

    const padL = 128;
    const padR = 16;
    const padT = 16;
    const padB = 24;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const rowH = plotH / nCh;

    const nGrid = 5;
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#64748b";
    ctx.font = "10px sans-serif";
    for (let g = 0; g <= nGrid; g++) {
      const gx = padL + (g / nGrid) * plotW;
      ctx.beginPath();
      ctx.moveTo(gx, padT);
      ctx.lineTo(gx, padT + plotH);
      ctx.stroke();
      const tLabel = (windowData.start_s + (g / nGrid) * windowData.duration_s).toFixed(2) + "s";
      ctx.fillText(tLabel, Math.min(w - 36, gx - 10), h - 6);
    }

    let maxAbs = 1e-4;
    for (let c = 0; c < nCh; c++) {
      const tr = visibleChannels[c].trace;
      for (let t = 0; t < nSamp; t++) {
        const av = Math.abs(tr[t]);
        if (av > maxAbs) maxAbs = av;
      }
    }
    const yScale = ((rowH * 0.42) / maxAbs) * gain;

    for (let c = 0; c < nCh; c++) {
      const ch = visibleChannels[c];
      const yc = padT + (c + 0.5) * rowH;

      ctx.strokeStyle = "#f1f5f9";
      ctx.beginPath();
      ctx.moveTo(padL, yc);
      ctx.lineTo(padL + plotW, yc);
      ctx.stroke();

      ctx.fillStyle = "#0f172a";
      ctx.font = "600 11px sans-serif";
      ctx.fillText(ch.label, 8, yc + 3);
      ctx.fillStyle = "#64748b";
      ctx.font = "10px sans-serif";
      ctx.fillText(`RMS ${ch.rms}`, 8, yc + 14);

      ctx.strokeStyle = selectedIdx !== null ? "#dc2626" : c % 2 === 0 ? "#1e293b" : "#1d4ed8";
      ctx.lineWidth = selectedIdx !== null ? 1.75 : 1.25;
      ctx.beginPath();
      for (let t = 0; t < nSamp; t++) {
        const px = padL + (t / Math.max(1, nSamp - 1)) * plotW;
        const py = yc - ch.trace[t] * yScale;
        if (t === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
  }, [windowData, visibleChannels, gain, selectedIdx]);

  return (
    <div className="eeg-layout">
      <div className="card" style={{ height: "100%" }}>
        <div className="card-header">
          <div>
            <div className="card-title">Montage & Channel Controls</div>
            <div className="card-sub">Inspect dynamic channel banks or isolate single waves</div>
          </div>
        </div>
        <div className="card-body" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <MontageDiagram
            montage={montage}
            onSelectMontage={onSelectMontage}
            montages={anatomy?.montages}
          />

          {(montage === "128ch" || montage === "64ch") && (
            <div>
              <div className="field-label" style={{ marginBottom: 5 }}>
                Channel Bank ({montage === "128ch" ? "All 128 Ch" : "64 Ch"})
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                {(montage === "128ch"
                  ? [
                      ["landmarks", "10-20"],
                      ["A", "A1-32"],
                      ["B", "B1-32"],
                      ["C", "C1-32"],
                      ["D", "D1-32"],
                    ]
                  : [
                      ["A", "Even 1-32"],
                      ["C", "Even 33-64"],
                    ]
                ).map(([id, lbl]) => (
                  <button
                    key={id}
                    className={`btn-chip ${bank === id ? "active" : ""}`}
                    onClick={() => onSelectBank(id)}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>
          )}

          <div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
              <span className="field-label">Channel Focus ({windowData?.eeg?.labels?.length || 0})</span>
              {selectedIdx !== null && (
                <button className="btn-chip active" onClick={() => setSelectedIdx(null)}>
                  Show All
                </button>
              )}
            </div>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 4, maxHeight: 135, overflow: "auto" }}>
              {(windowData?.eeg?.labels || []).map((lbl, idx) => (
                <button
                  key={lbl}
                  className={`btn-chip ${selectedIdx === idx ? "active" : ""}`}
                  style={{ opacity: hiddenMap[idx] && selectedIdx === null ? 0.45 : 1 }}
                  onClick={() => setSelectedIdx(selectedIdx === idx ? null : idx)}
                  onContextMenu={(e) => {
                    e.preventDefault();
                    setHiddenMap((m) => ({ ...m, [idx]: !m[idx] }));
                  }}
                  title="Click to isolate channel · Right-click to hide/show"
                >
                  {lbl.split(" ")[0]}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">
              Dynamic Channel-Wise EEG Waves ({visibleChannels.length} Shown · {windowData?.solver_channels || 128}-Ch Solver)
            </div>
            <div className="card-sub">
              Window {windowData?.start_s ?? 0}s – {((windowData?.start_s ?? 0) + (windowData?.duration_s ?? 2)).toFixed(2)}s @ {windowData?.fs ?? 100} Hz · Band: {windowData?.filters?.band || "all"}
            </div>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <label style={{ fontSize: 11, fontWeight: 600, color: "#475569" }}>
              Gain ({gain.toFixed(1)}×)
              <input
                type="range"
                min="0.5"
                max="4.0"
                step="0.5"
                value={gain}
                onChange={(e) => setGain(parseFloat(e.target.value))}
                style={{ marginLeft: 6, verticalAlign: "middle", width: 80 }}
              />
            </label>
            <span className="badge badge-blue">λ = {windowData?.lambda || "0.05"}</span>
          </div>
        </div>
        <div className="card-body">
          <canvas ref={canvasRef} style={{ width: "100%", display: "block" }} />
        </div>
      </div>
    </div>
  );
}
