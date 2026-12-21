import React, { useEffect, useMemo, useRef, useState } from "react";

const REGION_PALETTE = [
  "#0f766e",
  "#2563eb",
  "#dc2626",
  "#d97706",
  "#7c3aed",
  "#059669",
  "#db2777",
  "#0284c7",
];
const MIN_SEL_S = 0.2;
const NICE_SCALE_UV = [0.5, 1, 2, 5, 10, 25, 50, 100, 250];

function snapNiceUv(v) {
  for (const n of NICE_SCALE_UV) {
    if (v <= n) return n;
  }
  return Math.ceil(v / 50) * 50;
}

export default function ChannelWavesPanel({
  windowData,
  montage,
  bank,
  onSelectBank,
  selection,
  onChangeSelection,
  onLocalizeSelection,
  selectingForSource = false,
  onCancelSelectionMode,
  onSelectionCompleted,
}) {
  const wrapRef = useRef(null);
  const canvasRef = useRef(null);
  const [boxSize, setBoxSize] = useState({ w: 1024, h: 480 });
  const [viewMode, setViewMode] = useState("butterfly"); // "butterfly" | "stacked"
  const [polarity, setPolarity] = useState("negUp"); // "negUp" | "posUp"
  const [scaleMode, setScaleMode] = useState("locked"); // "locked" | "auto" | "1" | "2" | "5" | "10" | "25" | "50" | "100"
  const [lockedMaxUv, setLockedMaxUv] = useState(null);
  const [gain, setGain] = useState(1.0);
  const [selectedIdx, setSelectedIdx] = useState(null);
  const [hoverX, setHoverX] = useState(null);
  const [dragRange, setDragRange] = useState(null); // { a, b } while mouse is down

  useEffect(() => {
    setLockedMaxUv(null);
  }, [windowData?.patient_id, montage, windowData?.filters?.band]);

  const clientXToTime = (clientX) => {
    const canvas = canvasRef.current;
    if (!canvas || !windowData) return null;
    const rect = canvas.getBoundingClientRect();
    const xCanvas = ((clientX - rect.left) / Math.max(1, rect.width)) * canvas.width;
    const padL = 122;
    const padR = 16;
    const plotW = Math.max(100, canvas.width - padL - padR);
    const dur = windowData.duration_s || 2.0;
    const winStart = windowData.start_s ?? 0;
    const frac = Math.min(1, Math.max(0, (xCanvas - padL) / plotW));
    return { xCanvas, timeS: Number((winStart + frac * dur).toFixed(3)), inPlot: xCanvas >= padL && xCanvas <= padL + plotW };
  };

  useEffect(() => {
    if (!dragRange) return;
    const handleUp = () => {
      const a = Math.min(dragRange.a, dragRange.b);
      const b = Math.max(dragRange.a, dragRange.b);
      setDragRange(null);
      if (!windowData) return;
      const winStart = windowData.start_s ?? 0;
      const winEnd = winStart + (windowData.duration_s || 2.0);
      if (b - a < 0.025) {
        onChangeSelection?.(null);
        return;
      }
      let s0 = a;
      let s1 = b;
      if (s1 - s0 < MIN_SEL_S) {
        const mid = 0.5 * (s0 + s1);
        s0 = mid - MIN_SEL_S * 0.5;
        s1 = mid + MIN_SEL_S * 0.5;
        if (s0 < winStart) {
          s0 = winStart;
          s1 = Math.min(winEnd, winStart + MIN_SEL_S);
        }
        if (s1 > winEnd) {
          s1 = winEnd;
          s0 = Math.max(winStart, winEnd - MIN_SEL_S);
        }
      }
      const slice = { startS: Number(s0.toFixed(3)), endS: Number(s1.toFixed(3)) };
      if (selectingForSource) {
        onSelectionCompleted?.(slice);
      } else {
        onChangeSelection?.(slice);
      }
    };
    window.addEventListener("mouseup", handleUp);
    return () => window.removeEventListener("mouseup", handleUp);
  }, [dragRange, windowData, onChangeSelection, selectingForSource, onSelectionCompleted]);

  useEffect(() => {
    setSelectedIdx(null);
  }, [montage, bank]);

  useEffect(() => {
    if (!wrapRef.current) return;
    const ro = new ResizeObserver((entries) => {
      for (const e of entries) {
        const w = Math.floor(e.contentRect.width);
        const h = Math.floor(e.contentRect.height);
        if (w > 50 && h > 50) {
          setBoxSize({ w, h });
        }
      }
    });
    ro.observe(wrapRef.current);
    return () => ro.disconnect();
  }, []);

  const visibleChannels = useMemo(() => {
    const eeg = windowData?.eeg;
    if (!eeg?.labels) return [];
    const list = eeg.labels.map((lbl, idx) => ({
      idx,
      label: lbl,
      trace: eeg.traces[idx],
      rms: eeg.rms?.[idx] ?? 0,
      ptp: eeg.ptp?.[idx] ?? 0,
    }));
    return selectedIdx !== null ? list.filter((c) => c.idx === selectedIdx) : list;
  }, [windowData, selectedIdx]);

  // Stacked mode gives every channel a comfortable 28 px clinical lane (scrolls ONLY inside wrapRef when > viewport)
  const stackedRowH = 28;
  const targetCanvasH =
    viewMode === "butterfly"
      ? boxSize.h
      : Math.max(boxSize.h, visibleChannels.length * stackedRowH + 28);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !windowData?.eeg || visibleChannels.length === 0) return;

    const nCh = visibleChannels.length;
    const nSamp = visibleChannels[0].trace.length;
    const w = Math.max(300, boxSize.w - (targetCanvasH > boxSize.h ? 14 : 0));
    const h = targetCanvasH;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, w, h);

    const padL = 122;
    const padR = 16;
    const padT = 10;
    const padB = 22;
    const plotW = Math.max(100, w - padL - padR);
    const plotH = Math.max(60, h - padT - padB);

    // Compute window peak and apply BESA fixed/locked/auto sensitivity
    let maxAbs = 1e-4;
    for (let c = 0; c < nCh; c++) {
      const tr = visibleChannels[c].trace;
      for (let t = 0; t < nSamp; t++) {
        const av = Math.abs(tr[t]);
        if (av > maxAbs) maxAbs = av;
      }
    }
    if (lockedMaxUv === null && maxAbs > 1e-3) {
      setLockedMaxUv(snapNiceUv(maxAbs * 1.15));
    }
    const baseUv =
      scaleMode === "auto"
        ? maxAbs
        : scaleMode === "locked"
          ? (lockedMaxUv || snapNiceUv(maxAbs * 1.15))
          : Number(scaleMode);
    const fullScaleUv = Math.max(0.1, baseUv / gain);
    const polSign = polarity === "negUp" ? 1 : -1;

    // Standard BESA/CURRY clinical EEG paper vertical grid (major 0.5s, minor 0.1s)
    const dur = windowData.duration_s || 2.0;
    const nMinor = Math.min(40, Math.max(5, Math.round(dur * 5)));
    for (let g = 0; g <= nMinor; g++) {
      const gx = padL + (g / nMinor) * plotW;
      const isMajor = g % 5 === 0 || g === nMinor;
      ctx.strokeStyle = isMajor ? "#cbd5e1" : "#f1f5f9";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(gx, padT);
      ctx.lineTo(gx, padT + plotH);
      ctx.stroke();
      if (isMajor) {
        ctx.fillStyle = "#64748b";
        ctx.font = "10px sans-serif";
        const tLbl = (windowData.start_s + (g / nMinor) * dur).toFixed(2) + "s";
        ctx.fillText(tLbl, Math.min(w - 38, gx - 12), h - 6);
      }
    }

    if (viewMode === "butterfly") {
      // === BESA / BRAINSTORM BUTTERFLY + GLOBAL FIELD POWER (GFP) ===
      const butterH = plotH * 0.64;
      const butterCy = padT + butterH * 0.5;
      const gfpTop = padT + butterH + 18;
      const gfpH = Math.max(40, plotH - butterH - 22);

      // Zero baseline for Butterfly
      ctx.strokeStyle = "#cbd5e1";
      ctx.beginPath();
      ctx.moveTo(padL, butterCy);
      ctx.lineTo(padL + plotW, butterCy);
      ctx.stroke();

      ctx.fillStyle = "#0f172a";
      ctx.font = "700 11px sans-serif";
      ctx.fillText(`Butterfly (${nCh} Ch)`, 8, padT + 16);
      ctx.fillStyle = "#64748b";
      ctx.font = "10px sans-serif";
      ctx.fillText(`±${fullScaleUv.toFixed(1)} µV · ${polarity === "negUp" ? "Neg Up" : "Pos Up"}`, 8, padT + 30);

      // Draw superimposed channels colored cleanly by bank/quadrant
      const yScaleB = (butterH * 0.44) / fullScaleUv;
      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, padT, plotW, butterH);
      ctx.clip();

      for (let c = 0; c < nCh; c++) {
        const ch = visibleChannels[c];
        const colIdx = Math.floor((c * REGION_PALETTE.length) / Math.max(1, nCh));
        ctx.strokeStyle = selectedIdx !== null ? "#dc2626" : REGION_PALETTE[colIdx];
        ctx.globalAlpha = nCh > 32 && selectedIdx === null ? 0.45 : 0.85;
        ctx.lineWidth = nCh > 32 ? 1.0 : 1.25;
        ctx.beginPath();
        for (let t = 0; t < nSamp; t++) {
          const px = padL + (t / Math.max(1, nSamp - 1)) * plotW;
          const py = butterCy + polSign * ch.trace[t] * yScaleB;
          if (t === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
      ctx.restore();
      ctx.globalAlpha = 1.0;

      // Compute & plot Global Field Power (GFP)
      const gfp = new Float32Array(nSamp);
      let gfpMax = 1e-6;
      let tPeak = 0;
      for (let t = 0; t < nSamp; t++) {
        let mean = 0;
        for (let c = 0; c < nCh; c++) mean += visibleChannels[c].trace[t];
        mean /= nCh;
        let v = 0;
        for (let c = 0; c < nCh; c++) {
          const d = visibleChannels[c].trace[t] - mean;
          v += d * d;
        }
        gfp[t] = Math.sqrt(v / nCh);
        if (gfp[t] > gfpMax) {
          gfpMax = gfp[t];
          tPeak = t;
        }
      }

      ctx.fillStyle = "#0f2424";
      ctx.font = "700 11px sans-serif";
      ctx.fillText("Global Field Power", 8, gfpTop + 14);
      ctx.fillStyle = "#0f766e";
      ctx.font = "10px sans-serif";
      ctx.fillText(`Peak ${gfpMax.toFixed(2)} µV`, 8, gfpTop + 28);

      ctx.strokeStyle = "#cbd5e1";
      ctx.strokeRect(padL, gfpTop, plotW, gfpH);

      ctx.fillStyle = "rgba(15, 118, 110, 0.12)";
      ctx.strokeStyle = "#0f766e";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(padL, gfpTop + gfpH);
      for (let t = 0; t < nSamp; t++) {
        const px = padL + (t / Math.max(1, nSamp - 1)) * plotW;
        const py = gfpTop + gfpH - (gfp[t] / gfpMax) * (gfpH - 6);
        ctx.lineTo(px, py);
      }
      ctx.lineTo(padL + plotW, gfpTop + gfpH);
      ctx.closePath();
      ctx.fill();

      ctx.beginPath();
      for (let t = 0; t < nSamp; t++) {
        const px = padL + (t / Math.max(1, nSamp - 1)) * plotW;
        const py = gfpTop + gfpH - (gfp[t] / gfpMax) * (gfpH - 6);
        if (t === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Peak GFP Latency Marker across both Butterfly & GFP
      const pkX = padL + (tPeak / Math.max(1, nSamp - 1)) * plotW;
      ctx.strokeStyle = "#dc2626";
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(pkX, padT);
      ctx.lineTo(pkX, gfpTop + gfpH);
      ctx.stroke();
      ctx.setLineDash([]);
    } else {
      // === BESA / CURRY STACKED CLINICAL TRACES (Unclipped peaks across lanes, fixed uV sensitivity) ===
      const rowH = plotH / nCh;
      const halfLane = Math.max(6, rowH * 0.44);
      const yScale = (halfLane * 0.90) / fullScaleUv;

      // Calibration scale indicator in top-left gutter
      ctx.fillStyle = "#475569";
      ctx.font = "700 9px sans-serif";
      ctx.fillText(`±${fullScaleUv.toFixed(1)} µV · ${polarity === "negUp" ? "Neg↑" : "Pos↑"}`, 8, padT + 9);

      // Draw channel labels + baselines cleanly outside clip
      for (let c = 0; c < nCh; c++) {
        const ch = visibleChannels[c];
        const yc = padT + (c + 0.5) * rowH;

        if (c > 0) {
          ctx.strokeStyle = "#f1f5f9";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(0, padT + c * rowH);
          ctx.lineTo(padL + plotW, padT + c * rowH);
          ctx.stroke();
        }

        const rowCol = REGION_PALETTE[c % REGION_PALETTE.length];
        ctx.fillStyle = selectedIdx !== null ? "#b91c1c" : rowCol;
        ctx.beginPath();
        ctx.arc(9, yc, 3, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = "#0f172a";
        ctx.font = "600 11px sans-serif";
        ctx.fillText(ch.label, 16, yc + 4);
        ctx.fillStyle = "#64748b";
        ctx.font = "9px sans-serif";
        ctx.fillText(`${ch.rms}`, 88, yc + 4);
      }

      // Single plot-area clip (never clips tall spikes inside individual lanes — authentic BESA behavior)
      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, padT, plotW, plotH);
      ctx.clip();

      for (let c = 0; c < nCh; c++) {
        const ch = visibleChannels[c];
        const yc = padT + (c + 0.5) * rowH;
        ctx.strokeStyle = selectedIdx !== null ? "#b91c1c" : REGION_PALETTE[c % REGION_PALETTE.length];
        ctx.lineWidth = selectedIdx !== null ? 1.6 : 1.2;
        ctx.beginPath();
        for (let t = 0; t < nSamp; t++) {
          const px = padL + (t / Math.max(1, nSamp - 1)) * plotW;
          const py = yc + polSign * ch.trace[t] * yScale;
          if (t === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
      ctx.restore();
    }

    // Selected or Dragging Time Slice Overlay (min 0.20s)
    const activeSlice = dragRange
      ? { startS: Math.min(dragRange.a, dragRange.b), endS: Math.max(dragRange.a, dragRange.b), dragging: true }
      : selection
        ? { startS: selection.startS, endS: selection.endS, dragging: false }
        : null;

    if (activeSlice) {
      const winStart = windowData.start_s ?? 0;
      const sx0 = padL + Math.max(0, Math.min(1, (activeSlice.startS - winStart) / dur)) * plotW;
      const sx1 = padL + Math.max(0, Math.min(1, (activeSlice.endS - winStart) / dur)) * plotW;
      const selDur = Math.max(0, activeSlice.endS - activeSlice.startS);
      const tooShort = activeSlice.dragging && selDur < MIN_SEL_S;
      if (sx1 - sx0 >= 1) {
        ctx.fillStyle = tooShort ? "rgba(180, 83, 9, 0.12)" : "rgba(15, 118, 110, 0.11)";
        ctx.fillRect(sx0, padT, sx1 - sx0, plotH);
        ctx.strokeStyle = tooShort ? "#b45309" : "#0f766e";
        ctx.lineWidth = 1.6;
        ctx.setLineDash(tooShort ? [4, 3] : []);
        ctx.beginPath();
        ctx.moveTo(sx0, padT);
        ctx.lineTo(sx0, padT + plotH);
        ctx.moveTo(sx1, padT);
        ctx.lineTo(sx1, padT + plotH);
        ctx.stroke();
        ctx.setLineDash([]);

        const pillTxt = tooShort
          ? `${selDur.toFixed(2)}s (min 0.20s)`
          : `${activeSlice.startS.toFixed(2)}–${activeSlice.endS.toFixed(2)}s (${selDur.toFixed(2)}s)`;
        ctx.font = "700 10px sans-serif";
        const tw = ctx.measureText(pillTxt).width + 12;
        const px = Math.min(w - tw - 6, Math.max(padL + 4, sx0 + 4));
        ctx.fillStyle = tooShort ? "#b45309" : "#0f766e";
        ctx.fillRect(px, padT + 2, tw, 16);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(pillTxt, px + 6, padT + 13);
      }
    }

    // Hover Latency Vertical Hairline
    if (hoverX !== null && hoverX >= padL && hoverX <= padL + plotW && !dragRange) {
      ctx.strokeStyle = "#0d9488";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hoverX, padT);
      ctx.lineTo(hoverX, padT + plotH);
      ctx.stroke();
      const frac = (hoverX - padL) / plotW;
      const tHover = (windowData.start_s + frac * dur).toFixed(3) + "s";
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(Math.min(w - 58, hoverX + 4), padT + 2, 50, 15);
      ctx.fillStyle = "#ffffff";
      ctx.font = "bold 9px sans-serif";
      ctx.fillText(tHover, Math.min(w - 54, hoverX + 8), padT + 12);
    }
  }, [windowData, visibleChannels, gain, polarity, scaleMode, lockedMaxUv, selectedIdx, boxSize, targetCanvasH, viewMode, hoverX, selection, dragRange]);

  const handleMouseDown = (e) => {
    if (!selectingForSource) return;
    const mapped = clientXToTime(e.clientX);
    if (!mapped || !mapped.inPlot) return;
    setDragRange({ a: mapped.timeS, b: mapped.timeS });
  };

  const handleMouseMove = (e) => {
    const mapped = clientXToTime(e.clientX);
    if (!mapped) return;
    setHoverX(mapped.xCanvas);
    if (dragRange) {
      setDragRange((prev) => (prev ? { ...prev, b: mapped.timeS } : null));
    }
  };

  return (
    <div
      className="card"
      style={{
        height: "100%",
        overflow: "hidden",
        border: selectingForSource ? "2px solid #0f766e" : undefined,
      }}
    >
      <div className="card-header" style={{ padding: "6px 12px", flexWrap: "wrap", gap: 6 }}>
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
            <div className="card-title">
              EEG Waveform Review ({visibleChannels.length} Ch · Montage: {montage.toUpperCase()})
            </div>
            {selection ? (
              <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
                <span className="badge badge-blue">
                  Selected: {selection.startS.toFixed(2)}s – {selection.endS.toFixed(2)}s ({(selection.endS - selection.startS).toFixed(2)}s)
                </span>
                <button
                  className="btn-chip active"
                  onClick={() => onLocalizeSelection?.()}
                  title="Open source localization for selected slice"
                >
                  Localize &amp; Compare
                </button>
                <button
                  className="btn-chip"
                  onClick={() => onChangeSelection?.(null)}
                  title="Clear time selection"
                >
                  Clear
                </button>
              </div>
            ) : (
              <span className="badge" style={{ color: "#526b6a" }}>
                Click &quot;Source Localization&quot; to select a &ge; 0.20s window
              </span>
            )}
          </div>
          <div className="card-sub">
            {windowData?.filters?.band === "raw" ? "Raw EEG" : `Filtered (${windowData?.filters?.band})`} ·
            {windowData?.start_s ?? 0}s – {((windowData?.start_s ?? 0) + (windowData?.duration_s ?? 2)).toFixed(2)}s @ {windowData?.fs ?? 100} Hz
          </div>
        </div>

        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 6 }}>
          <div style={{ display: "flex", gap: 2, background: "#f1f5f9", padding: 2, borderRadius: 6, border: "1px solid #e2e8f0" }}>
            <button
              className={`btn-chip ${viewMode === "butterfly" ? "active" : ""}`}
              onClick={() => setViewMode("butterfly")}
              title="BESA / Brainstorm 128-Ch Butterfly + GFP Overlay (No Scroll)"
            >
              Butterfly + GFP
            </button>
            <button
              className={`btn-chip ${viewMode === "stacked" ? "active" : ""}`}
              onClick={() => setViewMode("stacked")}
              title="BESA Stacked Channels (unclipped peaks across lanes)"
            >
              Stacked
            </button>
          </div>

          <div style={{ display: "flex", gap: 2, background: "#f1f5f9", padding: 2, borderRadius: 6, border: "1px solid #e2e8f0" }}>
            <button
              className={`btn-chip ${polarity === "negUp" ? "active" : ""}`}
              onClick={() => setPolarity("negUp")}
              title="Clinical EEG Standard: Negative Voltage Deflects Upward"
            >
              Neg↑
            </button>
            <button
              className={`btn-chip ${polarity === "posUp" ? "active" : ""}`}
              onClick={() => setPolarity("posUp")}
              title="ERP / Engineering Convention: Positive Voltage Deflects Upward"
            >
              Pos↑
            </button>
          </div>

          <select
            value={scaleMode}
            onChange={(e) => setScaleMode(e.target.value)}
            style={{ height: 26, fontSize: 11, fontWeight: 600 }}
            title="BESA Amplitude Sensitivity (Fixed keeps resting flat & spikes prominent)"
          >
            <option value="locked">Scale: Fixed (±{lockedMaxUv ?? "—"} µV)</option>
            <option value="auto">Scale: Auto Window</option>
            <option value="1">±1 µV</option>
            <option value="2">±2 µV</option>
            <option value="5">±5 µV</option>
            <option value="10">±10 µV</option>
            <option value="25">±25 µV</option>
            <option value="50">±50 µV</option>
            <option value="100">±100 µV</option>
          </select>

          {montage === "128ch" && (
            <div style={{ display: "flex", gap: 3 }}>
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
          )}

          <label style={{ fontSize: 11, fontWeight: 600, color: "#475569" }}>
            Gain ({gain.toFixed(1)}×)
            <input
              type="range"
              min="0.5"
              max="4.0"
              step="0.5"
              value={gain}
              onChange={(e) => setGain(parseFloat(e.target.value))}
              style={{ marginLeft: 5, verticalAlign: "middle", width: 70 }}
            />
          </label>

          <select
            value={selectedIdx === null ? "" : String(selectedIdx)}
            onChange={(e) => setSelectedIdx(e.target.value === "" ? null : Number(e.target.value))}
            style={{ height: 26, fontSize: 11 }}
          >
            <option value="">All ({visibleChannels.length})</option>
            {(windowData?.eeg?.labels || []).map((lbl, idx) => (
              <option key={lbl} value={idx}>
                Isolate: {lbl}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Guided Prompt Banner when user clicked Source Localization */}
      {selectingForSource && (
        <div
          style={{
            background: "#f0fdfa",
            borderBottom: "1px solid #b2d8d5",
            padding: "5px 12px",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 8,
            flexShrink: 0,
          }}
        >
          <span style={{ fontSize: 12, fontWeight: 700, color: "#0f766e" }}>
            Selection Mode: Click and drag across the EEG waveform (&ge; 0.20s) to open Source Localization.
          </span>
          <button className="btn-chip" onClick={() => onCancelSelectionMode?.()}>
            Cancel
          </button>
        </div>
      )}

      {/* ONLY the waveform plot area allows vertical scrolling when Stacked traces need readable spacing */}
      <div
        ref={wrapRef}
        style={{
          flex: 1,
          minHeight: 0,
          width: "100%",
          overflowY: viewMode === "stacked" && targetCanvasH > boxSize.h ? "auto" : "hidden",
          overflowX: "hidden",
          background: "#ffffff",
        }}
      >
        <canvas
          ref={canvasRef}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoverX(null)}
          style={{
            display: "block",
            width: "100%",
            height: targetCanvasH,
            cursor: selectingForSource ? "crosshair" : "default",
            userSelect: "none",
          }}
        />
      </div>
    </div>
  );
}
