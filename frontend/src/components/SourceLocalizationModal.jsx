import React, { useEffect, useMemo, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Download, Maximize2, Minimize2, Pause, Play, RotateCcw, X } from "lucide-react";
import Brain3DViewer from "./Brain3DViewer.jsx";
import Axis3DModel from "./Axis3DModel.jsx";
import Cortical2DViews, { computeSliceClientSide, drawMriSlice } from "./Cortical2DViews.jsx";

function applyFrameOverlay(baseData, frameIdx) {
  if (!baseData || frameIdx === null || !baseData.playback_frames?.length) return baseData;
  const f = baseData.playback_frames[Math.min(frameIdx, baseData.playback_frames.length - 1)];
  if (!f) return baseData;
  return {
    ...baseData,
    active_dipoles: f.active_dipoles,
    peak_dipole: f.peak_dipole,
    peak_lobe: f.peak_lobe,
    peak_xyz_mm: f.peak_xyz_mm,
    scalp_peak_128: f.scalp_peak_128 || baseData.scalp_peak_128,
    peak_time_s: f.t_s,
  };
}

function SelectedSlicePlayer({
  sourceData,
  frameIdx,
  onChangeFrameIdx,
  playing,
  onTogglePlaying,
  speed,
  onChangeSpeed,
}) {
  const waveCanvasRef = useRef(null);
  const frames = sourceData?.playback_frames || [];
  const times = sourceData?.sel_times_s || [];
  const gfp = sourceData?.sel_gfp || [];
  const traces = sourceData?.sel_eeg_preview || [];

  const activeFrame = frameIdx !== null && frames[frameIdx] ? frames[frameIdx] : null;
  const curTimeS = activeFrame ? activeFrame.t_s : (sourceData?.peak_time_s ?? sourceData?.sel_start_s ?? 0);
  const selStartS = sourceData?.sel_start_s ?? 0;
  const selEndS = sourceData?.sel_end_s ?? selStartS + 0.2;
  const selDurS = Math.max(0.2, selEndS - selStartS);

  useEffect(() => {
    const canvas = waveCanvasRef.current;
    if (!canvas || !times.length) return;
    const w = Math.max(240, canvas.clientWidth || 560);
    const h = 42;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, w, h);

    // Subtle 100ms grid
    const nS = times.length;
    ctx.strokeStyle = "#f1f5f9";
    ctx.lineWidth = 1;
    for (let g = 1; g < 10; g++) {
      const gx = (g / 10) * w;
      ctx.beginPath();
      ctx.moveTo(gx, 0);
      ctx.lineTo(gx, h);
      ctx.stroke();
    }

    // Mini butterfly traces across selected slice
    if (traces.length > 0 && traces[0].length === nS) {
      let maxTr = 1e-4;
      for (let c = 0; c < traces.length; c++) {
        for (let t = 0; t < nS; t++) {
          const av = Math.abs(traces[c][t]);
          if (av > maxTr) maxTr = av;
        }
      }
      const cy = h * 0.5;
      const ySc = (h * 0.4) / maxTr;
      const MINI_COLORS = ["#0f766e", "#2563eb", "#dc2626", "#d97706", "#7c3aed", "#059669", "#db2777", "#0284c7"];
      ctx.lineWidth = 0.9;
      ctx.globalAlpha = 0.55;
      for (let c = 0; c < traces.length; c++) {
        ctx.strokeStyle = MINI_COLORS[c % MINI_COLORS.length];
        ctx.beginPath();
        for (let t = 0; t < nS; t++) {
          const px = (t / Math.max(1, nS - 1)) * w;
          const py = cy - traces[c][t] * ySc;
          if (t === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
      ctx.globalAlpha = 1.0;
    }

    // GFP envelope along bottom/overlay
    if (gfp.length === nS) {
      const gMax = Math.max(1e-6, ...gfp);
      ctx.fillStyle = "rgba(15, 118, 110, 0.12)";
      ctx.strokeStyle = "#0f766e";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(0, h);
      for (let t = 0; t < nS; t++) {
        const px = (t / Math.max(1, nS - 1)) * w;
        const py = h - 2 - (gfp[t] / gMax) * (h - 6);
        ctx.lineTo(px, py);
      }
      ctx.lineTo(w, h);
      ctx.closePath();
      ctx.fill();

      ctx.beginPath();
      for (let t = 0; t < nS; t++) {
        const px = (t / Math.max(1, nS - 1)) * w;
        const py = h - 2 - (gfp[t] / gMax) * (h - 6);
        if (t === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }

    // Playhead cursor line
    const frac = Math.max(0, Math.min(1, (curTimeS - selStartS) / selDurS));
    const px = frac * w;
    ctx.strokeStyle = activeFrame ? "#b91c1c" : "#0f766e";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, h);
    ctx.stroke();
  }, [times, gfp, traces, curTimeS, selStartS, selDurS, activeFrame]);

  const seekByClick = (e) => {
    if (!waveCanvasRef.current || !frames.length) return;
    const rect = waveCanvasRef.current.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const idx = Math.round(frac * (frames.length - 1));
    onChangeFrameIdx(idx);
  };

  if (!sourceData || !frames.length) return null;

  return (
    <div
      style={{
        background: "#ffffff",
        borderBottom: "1px solid #e2e8f0",
        padding: "5px 14px",
        display: "flex",
        alignItems: "center",
        gap: 10,
        flexShrink: 0,
      }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: 4, flexShrink: 0 }}>
        <button
          className="btn btn-primary"
          style={{ padding: "4px 10px", fontSize: 11 }}
          onClick={onTogglePlaying}
          title="Play / Pause selected EEG slice frame-by-frame on 3D Brain"
        >
          {playing ? <Pause size={12} /> : <Play size={12} />}
          {playing ? "Pause" : "Play Slice"}
        </button>

        <button
          className="btn"
          style={{ padding: "4px 6px" }}
          onClick={() => onChangeFrameIdx((frameIdx === null ? 0 : Math.max(0, frameIdx - 1)))}
          title="Previous frame"
        >
          <ChevronLeft size={13} />
        </button>
        <button
          className="btn"
          style={{ padding: "4px 6px" }}
          onClick={() => onChangeFrameIdx((frameIdx === null ? 0 : Math.min(frames.length - 1, frameIdx + 1)))}
          title="Next frame"
        >
          <ChevronRight size={13} />
        </button>

        <button
          className={`btn-chip ${frameIdx === null ? "active" : ""}`}
          onClick={() => onChangeFrameIdx(null)}
          title="Snap back to Peak GFP summary view"
        >
          <RotateCcw size={11} style={{ verticalAlign: "middle", marginRight: 3 }} />
          Peak
        </button>

        <select
          value={String(speed)}
          onChange={(e) => onChangeSpeed(Number(e.target.value))}
          style={{ height: 24, fontSize: 11 }}
          title="Playback speed"
        >
          <option value="0.25">0.25×</option>
          <option value="0.5">0.5×</option>
          <option value="1">1×</option>
        </select>
      </div>

      {/* Selected-Part Mini Waveform + GFP Scrubber */}
      <div style={{ flex: 1, minWidth: 160, display: "flex", flexDirection: "column", gap: 3 }}>
        <canvas
          ref={waveCanvasRef}
          onClick={seekByClick}
          title="Click anywhere inside selected slice to jump frame"
          style={{
            width: "100%",
            height: 42,
            border: "1px solid #cbd5e1",
            borderRadius: 5,
            cursor: "pointer",
            display: "block",
          }}
        />
        <input
          type="range"
          min="0"
          max={Math.max(0, frames.length - 1)}
          value={frameIdx === null ? Math.round((Math.max(0, Math.min(selDurS, curTimeS - selStartS)) / selDurS) * Math.max(0, frames.length - 1)) : frameIdx}
          onChange={(e) => onChangeFrameIdx(Number(e.target.value))}
          style={{ width: "100%", margin: 0, height: 12 }}
        />
      </div>

      <div style={{ flexShrink: 0, textAlign: "right", minWidth: 145 }}>
        <div style={{ fontSize: 11, fontWeight: 700, color: "#0f172a" }}>
          t = {curTimeS.toFixed(3)}s ({Math.round((curTimeS - selStartS) * 1000)} ms)
        </div>
        <div style={{ fontSize: 10, color: "#64748b" }}>
          {activeFrame ? `Frame ${frameIdx + 1} / ${frames.length}` : "GFP Peak Summary"} · {selStartS.toFixed(2)}–{selEndS.toFixed(2)}s
        </div>
      </div>
    </div>
  );
}

function AxialCompareCard({ eloreta, omninet, mriVolume }) {
  const eloCanvasRef = useRef(null);
  const omniCanvasRef = useRef(null);
  const [axIdx, setAxIdx] = useState(52);

  useEffect(() => {
    const pkZ = omninet?.peak_xyz_mm?.[2] ?? eloreta?.peak_xyz_mm?.[2];
    if (pkZ !== undefined) {
      setAxIdx(Math.max(0, Math.min(96, Math.round((pkZ + 78.5) / 2.0))));
    }
  }, [omninet?.peak_time_s, eloreta?.peak_time_s, omninet?.peak_dipole, eloreta?.peak_dipole]);

  useEffect(() => {
    if (mriVolume) {
      if (eloCanvasRef.current && eloreta) {
        const sl = computeSliceClientSide(mriVolume, eloreta.active_dipoles || [], "axial", axIdx);
        const [px, py] = eloreta.peak_xyz_mm || [0, 0, 0];
        const cx = Math.max(0, Math.min(1, (px + 96.5) / 2.0 / 97.0));
        const cy = Math.max(0, Math.min(1, 1.0 - (py + 132.5) / 2.0 / 115.0));
        drawMriSlice(eloCanvasRef.current, sl, [cx, cy], ["L", "R"]);
      }
      if (omniCanvasRef.current && omninet) {
        const sl = computeSliceClientSide(mriVolume, omninet.active_dipoles || [], "axial", axIdx);
        const [px, py] = omninet.peak_xyz_mm || [0, 0, 0];
        const cx = Math.max(0, Math.min(1, (px + 96.5) / 2.0 / 97.0));
        const cy = Math.max(0, Math.min(1, 1.0 - (py + 132.5) / 2.0 / 115.0));
        drawMriSlice(omniCanvasRef.current, sl, [cx, cy], ["L", "R"]);
      }
      return;
    }

    if (eloCanvasRef.current && eloreta?.mri_slices?.axial) {
      const a = eloreta.mri_slices.axial;
      drawMriSlice(eloCanvasRef.current, { w: a.t1[0].length, h: a.t1.length, t1: a.t1, heat: a.heat }, a.cross, ["L", "R"]);
    }
    if (omniCanvasRef.current && omninet?.mri_slices?.axial) {
      const a = omninet.mri_slices.axial;
      drawMriSlice(omniCanvasRef.current, { w: a.t1[0].length, h: a.t1.length, t1: a.t1, heat: a.heat }, a.cross, ["L", "R"]);
    }
  }, [mriVolume, eloreta, omninet, axIdx]);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
        <span style={{ fontSize: 11, fontWeight: 700, color: "#0f172a" }}>2D Axial MNI152 Overlay</span>
        {mriVolume && (
          <label style={{ fontSize: 10, fontWeight: 600, color: "#475569", display: "flex", alignItems: "center", gap: 5 }}>
            Z: {(2 * axIdx - 78.5).toFixed(0)} mm
            <input
              type="range"
              min="8"
              max="88"
              value={axIdx}
              onChange={(e) => setAxIdx(Number(e.target.value))}
              style={{ width: 76 }}
            />
          </label>
        )}
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
        <div style={{ textAlign: "center", background: "#102424", borderRadius: 6, padding: 4 }}>
          <div style={{ fontSize: 10, color: "#cbd5e1", fontWeight: 700, marginBottom: 2 }}>eLORETA Axial</div>
          <canvas ref={eloCanvasRef} style={{ width: "100%", maxHeight: 106, objectFit: "contain", borderRadius: 4, display: "block" }} />
        </div>
        <div style={{ textAlign: "center", background: "#102424", borderRadius: 6, padding: 4 }}>
          <div style={{ fontSize: 10, color: "#cce7e4", fontWeight: 700, marginBottom: 2 }}>Deep Learning Axial</div>
          <canvas ref={omniCanvasRef} style={{ width: "100%", maxHeight: 106, objectFit: "contain", borderRadius: 4, display: "block" }} />
        </div>
      </div>
    </div>
  );
}

function ComparisonThirdPanel({ compareData, eloretaView, omninetView, compareLoading, mriVolume }) {
  const elo = eloretaView || compareData?.eloreta;
  const omni = omninetView || compareData?.omninet;
  const cmp = compareData?.comparison;
  const gt = cmp?.gt_deltas;

  const winnerBadge = gt
    ? gt.winner === "OmniNet-ESI"
      ? { cls: "badge badge-green", text: `Closer to Reference: Deep Learning (GLE Δ ${gt.gle_delta_mm > 0 ? "+" : ""}${gt.gle_delta_mm} mm)` }
      : gt.winner === "eLORETA"
        ? { cls: "badge badge-red", text: `Closer to Reference: eLORETA (GLE Δ +${Math.abs(gt.gle_delta_mm)} mm)` }
        : { cls: "badge badge-blue", text: "Result: Tie in GLE" }
    : { cls: "badge", text: "Clinical Study (No Reference Map)" };

  const fmtDelta = (val, unit = "", lowerIsBetter = true) => {
    if (val === undefined || val === null) return "—";
    const good = lowerIsBetter ? val < 0 : val > 0;
    const sign = val > 0 ? "+" : "";
    return (
      <span style={{ fontWeight: 700, color: val === 0 ? "#475569" : good ? "#15803d" : "#b91c1c" }}>
        {sign}{val}{unit}
      </span>
    );
  };

  return (
    <div className="card" style={{ height: "100%", overflow: "hidden" }}>
      <div className="card-header" style={{ padding: "5px 10px" }}>
        <div>
          <div className="card-title" style={{ fontSize: 12 }}>3. Comparison Summary</div>
          <div className="card-sub" style={{ fontSize: 10 }}>
            {compareData
              ? `Slice ${compareData.sel_start_s.toFixed(2)}s–${compareData.sel_end_s.toFixed(2)}s (${compareData.sel_duration_s.toFixed(2)}s) · ${compareData.elapsed_ms} ms`
              : "Computing side-by-side metrics..."}
          </div>
        </div>
        {compareLoading ? <span className="badge">Updating...</span> : <span className={winnerBadge.cls}>{winnerBadge.text}</span>}
      </div>

      <div className="card-body" style={{ padding: 8, display: "flex", flexDirection: "column", justifyContent: "space-between", gap: 6, overflow: "hidden" }}>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 5 }}>
          <div className="metric-box" style={{ padding: "5px 8px" }}>
            <div className="metric-k">Peak Separation (Geodesic)</div>
            <div className="metric-v" style={{ fontSize: 13 }}>{cmp ? `${cmp.peak_separation_mm} mm` : "—"}</div>
          </div>
          <div className="metric-box" style={{ padding: "5px 8px" }}>
            <div className="metric-k">Spatial Map Cosine</div>
            <div className="metric-v" style={{ fontSize: 13 }}>{cmp ? cmp.spatial_cosine_similarity : "—"}</div>
          </div>
          <div className="metric-box" style={{ padding: "5px 8px" }}>
            <div className="metric-k">Top-20 Focus Gain</div>
            <div className="metric-v" style={{ fontSize: 13 }}>{cmp ? `${cmp.focus_gain_ratio}×` : "—"}</div>
          </div>
          <div className="metric-box" style={{ padding: "5px 8px" }}>
            <div className="metric-k">Forward Fit Δ (DL − eLORETA)</div>
            <div className="metric-v" style={{ fontSize: 13 }}>
              {cmp ? fmtDelta(cmp.fwd_cosine_delta, "", false) : "—"}
            </div>
          </div>
        </div>

        <AxialCompareCard eloreta={elo} omninet={omni} mriVolume={mriVolume} />

        <div style={{ border: "1px solid #e2e8f0", borderRadius: 6, overflow: "hidden", background: "#ffffff" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 11 }}>
            <thead>
              <tr style={{ background: "#f1f5f9", color: "#334155", textAlign: "left" }}>
                <th style={{ padding: "4px 6px" }}>Metric</th>
                <th style={{ padding: "4px 6px" }}>eLORETA</th>
                <th style={{ padding: "4px 6px" }}>Deep Learning</th>
                <th style={{ padding: "4px 6px" }}>Delta</th>
              </tr>
            </thead>
            <tbody>
              <tr style={{ borderTop: "1px solid #e2e8f0" }}>
                <td style={{ padding: "3px 6px", fontWeight: 600 }}>Peak Lobe</td>
                <td style={{ padding: "3px 6px" }}>{elo ? `#${elo.peak_dipole} ${elo.peak_lobe}` : "—"}</td>
                <td style={{ padding: "3px 6px", color: "#0f766e", fontWeight: 600 }}>{omni ? `#${omni.peak_dipole} ${omni.peak_lobe}` : "—"}</td>
                <td style={{ padding: "3px 6px" }}>{cmp ? `${cmp.peak_separation_mm} mm` : "—"}</td>
              </tr>
              <tr style={{ borderTop: "1px solid #e2e8f0" }}>
                <td style={{ padding: "3px 6px", fontWeight: 600 }}>Top-20 Focus</td>
                <td style={{ padding: "3px 6px" }}>{compareData?.eloreta ? `${(compareData.eloreta.top20_concentration * 100).toFixed(1)}%` : "—"}</td>
                <td style={{ padding: "3px 6px", fontWeight: 600 }}>{compareData?.omninet ? `${(compareData.omninet.top20_concentration * 100).toFixed(1)}%` : "—"}</td>
                <td style={{ padding: "3px 6px" }}>{cmp ? `${cmp.focus_gain_ratio}×` : "—"}</td>
              </tr>
              <tr style={{ borderTop: "1px solid #e2e8f0" }}>
                <td style={{ padding: "3px 6px", fontWeight: 600 }}>Fwd Cosine</td>
                <td style={{ padding: "3px 6px" }}>{compareData?.eloreta ? compareData.eloreta.fwd_cosine : "—"}</td>
                <td style={{ padding: "3px 6px", fontWeight: 600 }}>{compareData?.omninet ? compareData.omninet.fwd_cosine : "—"}</td>
                <td style={{ padding: "3px 6px" }}>{cmp ? fmtDelta(cmp.fwd_cosine_delta, "", false) : "—"}</td>
              </tr>
              {compareData?.eloreta?.gt_metrics && compareData?.omninet?.gt_metrics && (
                <>
                  <tr style={{ borderTop: "1px solid #e2e8f0", background: "#f8fafc" }}>
                    <td style={{ padding: "3px 6px", fontWeight: 600 }}>GLE (mm)</td>
                    <td style={{ padding: "3px 6px" }}>{compareData.eloreta.gt_metrics.gle_mm}</td>
                    <td style={{ padding: "3px 6px", fontWeight: 700 }}>{compareData.omninet.gt_metrics.gle_mm}</td>
                    <td style={{ padding: "3px 6px" }}>{fmtDelta(gt?.gle_delta_mm, " mm", true)}</td>
                  </tr>
                  <tr style={{ borderTop: "1px solid #e2e8f0", background: "#f8fafc" }}>
                    <td style={{ padding: "3px 6px", fontWeight: 600 }}>Peak Err (mm)</td>
                    <td style={{ padding: "3px 6px" }}>{compareData.eloreta.gt_metrics.peak_geodesic_error_mm}</td>
                    <td style={{ padding: "3px 6px", fontWeight: 700 }}>{compareData.omninet.gt_metrics.peak_geodesic_error_mm}</td>
                    <td style={{ padding: "3px 6px" }}>{fmtDelta(gt?.peak_err_delta_mm, " mm", true)}</td>
                  </tr>
                  <tr style={{ borderTop: "1px solid #e2e8f0", background: "#f8fafc" }}>
                    <td style={{ padding: "3px 6px", fontWeight: 600 }}>EMD (mm) · r</td>
                    <td style={{ padding: "3px 6px" }}>{compareData.eloreta.gt_metrics.emd_mm} · {compareData.eloreta.gt_metrics.pearson_r}</td>
                    <td style={{ padding: "3px 6px", fontWeight: 700 }}>{compareData.omninet.gt_metrics.emd_mm} · {compareData.omninet.gt_metrics.pearson_r}</td>
                    <td style={{ padding: "3px 6px" }}>{fmtDelta(gt?.r_delta, " r", false)}</td>
                  </tr>
                </>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

export default function SourceLocalizationModal({
  open,
  onClose,
  patient,
  anatomy,
  mriVolume,
  windowData,
  compareData,
  compareLoading,
  modalMode,
  onChangeModalMode,
  montage,
  onSelectMontage,
  lam,
  onSelectLam,
  focusMode,
  onSelectFocusMode,
  selection,
  onClearSelection,
  onPickNewSlice,
  onExport,
  loading,
}) {
  const [expanded, setExpanded] = useState(false);
  const [frameIdx, setFrameIdx] = useState(null);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(0.25);

  const isCompare = modalMode === "compare";
  const primarySource = isCompare ? (compareData?.omninet || compareData?.eloreta) : windowData;
  const frames = primarySource?.playback_frames || [];

  // Reset playback state cleanly whenever slice or modal open changes
  useEffect(() => {
    setPlaying(false);
    setFrameIdx(null);
  }, [open, selection?.startS, selection?.endS, windowData?.start_s, patient?.id]);

  useEffect(() => {
    if (!playing || !frames.length) return;
    const selDur = Math.max(0.2, (primarySource?.sel_end_s ?? 0.2) - (primarySource?.sel_start_s ?? 0));
    const dtMs = ((selDur / Math.max(1, frames.length - 1)) / Math.max(0.1, speed)) * 1000;
    const intervalMs = Math.max(75, Math.min(450, Math.round(dtMs)));
    const timer = setInterval(() => {
      setFrameIdx((cur) => (cur === null ? 0 : (cur + 1) % frames.length));
    }, intervalMs);
    return () => clearInterval(timer);
  }, [playing, frames.length, primarySource?.sel_start_s, primarySource?.sel_end_s, speed]);

  const eloretaView = useMemo(() => applyFrameOverlay(compareData?.eloreta, frameIdx), [compareData?.eloreta, frameIdx]);
  const omninetView = useMemo(() => applyFrameOverlay(compareData?.omninet, frameIdx), [compareData?.omninet, frameIdx]);
  const singleView = useMemo(() => applyFrameOverlay(windowData, frameIdx), [windowData, frameIdx]);

  if (!open) return null;

  const activeSliceStart = selection ? selection.startS : (windowData?.sel_start_s ?? windowData?.start_s ?? 0);
  const activeSliceEnd = selection ? selection.endS : (windowData?.sel_end_s ?? ((windowData?.start_s ?? 0) + (windowData?.duration_s ?? 2)));
  const activeSliceDur = Math.max(0.2, activeSliceEnd - activeSliceStart);

  return (
    <div className="modal-backdrop" style={{ padding: expanded ? 6 : 12, zIndex: 90 }}>
      <div
        className="mini-window-card"
        style={{
          width: expanded || isCompare ? "97vw" : "94vw",
          maxWidth: expanded ? "none" : isCompare ? 1560 : 1420,
          height: expanded ? "96vh" : "91vh",
          background: "#f8fafc",
          border: "1px solid #cbd5e1",
          borderRadius: 12,
          boxShadow: "0 24px 60px rgba(15, 23, 42, 0.28)",
          display: "flex",
          flexDirection: "column",
          overflow: "hidden",
        }}
      >
        <div
          style={{
            background: "#ffffff",
            borderBottom: "1px solid #e2e8f0",
            padding: "7px 14px",
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 8,
            flexShrink: 0,
          }}
        >
          <div>
            <div style={{ fontWeight: 700, fontSize: 14, color: "#0f2424", display: "flex", alignItems: "center", gap: 8 }}>
              <span>{isCompare ? "Source Localization Comparison" : "Cortical Source Localization"}</span>
              {patient && <span className="badge badge-blue">{patient.case_id || patient.id}</span>}
              {!isCompare && singleView && <span className="badge badge-red">{singleView.peak_lobe}</span>}
              {selection && (
                <span className="badge badge-green">
                  Slice: {activeSliceStart.toFixed(2)}s–{activeSliceEnd.toFixed(2)}s ({activeSliceDur.toFixed(2)}s)
                </span>
              )}
              {(loading || compareLoading) && <span className="badge">Solving...</span>}
            </div>
            <div style={{ fontSize: 11, color: "#64748b" }}>
              {selection ? `Active Selection ${activeSliceStart.toFixed(2)}s–${activeSliceEnd.toFixed(2)}s` : `Window ${windowData?.start_s ?? 0}s – ${((windowData?.start_s ?? 0) + (windowData?.duration_s ?? 2)).toFixed(2)}s`} ·
              Band: {windowData?.filters?.band || "raw"} · Montage: {montage.toUpperCase()}
            </div>
          </div>

          <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 6 }}>
            <div style={{ display: "flex", gap: 2, background: "#f1f5f9", padding: 2, borderRadius: 6, border: "1px solid #e2e8f0" }}>
              <button className={`btn-chip ${modalMode === "omninet" ? "active" : ""}`} onClick={() => onChangeModalMode("omninet")}>
                Deep Learning
              </button>
              <button className={`btn-chip ${modalMode === "eloreta" ? "active" : ""}`} onClick={() => onChangeModalMode("eloreta")}>
                eLORETA
              </button>
              <button className={`btn-chip ${modalMode === "compare" ? "active" : ""}`} onClick={() => onChangeModalMode("compare")}>
                Compare Both
              </button>
            </div>

            {onPickNewSlice && (
              <button className="btn-chip" onClick={onPickNewSlice} title="Return to waveform to drag a new time slice">
                Pick New Slice
              </button>
            )}
            {selection && (
              <button className="btn-chip" onClick={onClearSelection} title="Reset to full window">
                Reset Slice
              </button>
            )}

            <div className="field-group">
              <span className="field-label">Montage</span>
              <select value={montage} onChange={(e) => onSelectMontage(e.target.value)}>
                {(anatomy?.montages || []).map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="field-group">
              <span className="field-label">λ</span>
              <select
                value={lam}
                onChange={(e) => onSelectLam(e.target.value)}
                disabled={modalMode === "omninet"}
                title={modalMode === "omninet" ? "OmniNet fuses multi-λ internally" : "eLORETA regularization parameter"}
              >
                <option value="0.005">0.005</option>
                <option value="0.05">0.05</option>
                <option value="0.25">0.25</option>
              </select>
            </div>

            <div className="field-group">
              <span className="field-label">Focus</span>
              <select value={focusMode} onChange={(e) => onSelectFocusMode(e.target.value)}>
                <option value="peak">GFP Spike Peak (±50 ms)</option>
                <option value="window">Full Selection</option>
              </select>
            </div>

            <button className="btn" onClick={onExport} title="Export JSON">
              <Download size={13} />
            </button>
            <button className="btn" onClick={() => setExpanded((e) => !e)} title={expanded ? "Restore mini window" : "Maximize window"}>
              {expanded ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
            </button>
            <button className="btn btn-primary" onClick={onClose}>
              <X size={14} />
              Close
            </button>
          </div>
        </div>

        {/* Selected-Part Interactive Playback Timeline inside Modal */}
        <SelectedSlicePlayer
          sourceData={primarySource}
          frameIdx={frameIdx}
          onChangeFrameIdx={(idx) => {
            setPlaying(false);
            setFrameIdx(idx);
          }}
          playing={playing}
          onTogglePlaying={() => setPlaying((p) => !p)}
          speed={speed}
          onChangeSpeed={setSpeed}
        />

        <div style={{ flex: 1, minHeight: 0, padding: 10, overflow: "hidden" }}>
          {isCompare ? (
            <div
              style={{
                display: "grid",
                gridTemplateColumns: "1fr 1fr 1.05fr",
                gap: 10,
                height: "100%",
                minHeight: 0,
                overflow: "hidden",
              }}
            >
              <Brain3DViewer
                anatomy={anatomy}
                windowData={eloretaView}
                title={`1. eLORETA (λ=${lam})`}
                subtitle={eloretaView ? `#${eloretaView.peak_dipole} · ${eloretaView.peak_lobe} @ ${eloretaView.peak_time_s}s` : "Solving..."}
                compact
              />
              <Brain3DViewer
                anatomy={anatomy}
                windowData={omninetView}
                title="2. Deep Learning (OmniNet)"
                subtitle={omninetView ? `#${omninetView.peak_dipole} · ${omninetView.peak_lobe} @ ${omninetView.peak_time_s}s` : "Solving..."}
                compact
              />
              <ComparisonThirdPanel
                compareData={compareData}
                eloretaView={eloretaView}
                omninetView={omninetView}
                compareLoading={compareLoading}
                mriVolume={mriVolume}
              />
            </div>
          ) : (
            <div className="brain-grid">
              <Brain3DViewer anatomy={anatomy} windowData={singleView} />

              <div className="right-stack">
                <Axis3DModel anatomy={anatomy} windowData={singleView} />
                <Cortical2DViews anatomy={anatomy} windowData={singleView} mriVolume={mriVolume} />

                <div className="card" style={{ flexShrink: 0, overflow: "hidden" }}>
                  <div className="card-body" style={{ padding: "8px 10px", display: "flex", flexDirection: "column", gap: 6, overflow: "hidden" }}>
                    <div className="metrics-grid">
                      <div className="metric-box" style={{ padding: "5px 8px" }}>
                        <div className="metric-k">Peak Dipole</div>
                        <div className="metric-v" style={{ fontSize: 13 }}>#{singleView?.peak_dipole ?? "—"} ({singleView?.peak_lobe || "—"})</div>
                      </div>
                      <div className="metric-box" style={{ padding: "5px 8px" }}>
                        <div className="metric-k">RAS (mm)</div>
                        <div className="metric-v" style={{ fontSize: 12 }}>
                          {singleView ? `[${singleView.peak_xyz_mm.join(", ")}]` : "—"}
                        </div>
                      </div>
                      <div className="metric-box" style={{ padding: "5px 8px" }}>
                        <div className="metric-k">LH / RH · Fwd cos</div>
                        <div className="metric-v" style={{ fontSize: 12 }}>
                          {singleView
                            ? `${Math.round(singleView.lh_energy_fraction * 100)}% / ${Math.round((1 - singleView.lh_energy_fraction) * 100)}% · ${singleView.fwd_cosine}`
                            : "—"}
                        </div>
                      </div>
                    </div>

                    {singleView?.gt_metrics && (
                      <div className="badge badge-green" style={{ padding: "4px 8px", borderRadius: 6, width: "100%", justifyContent: "space-between", fontSize: 11 }}>
                        <span>True: {singleView.gt_metrics.gt_peak_lobe} (#{singleView.gt_metrics.gt_peak_dipole})</span>
                        <span>
                          Err: {singleView.gt_metrics.peak_geodesic_error_mm} mm · GLE: {singleView.gt_metrics.gle_mm} mm · r: {singleView.gt_metrics.pearson_r}
                        </span>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
