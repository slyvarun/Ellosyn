import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  ArrowLeft,
  BarChart3,
  Brain,
  ChevronLeft,
  ChevronRight,
  Download,
  Edit3,
  Layers,
  LogOut,
  Pause,
  Play,
  SlidersHorizontal,
  Upload,
  Users,
  Zap,
} from "lucide-react";
import LoginView from "./components/LoginView.jsx";
import EntrySplash from "./components/EntrySplash.jsx";
import PatientManagementView from "./components/PatientManagementView.jsx";
import ChannelWavesPanel from "./components/ChannelWavesPanel.jsx";
import SourceLocalizationModal from "./components/SourceLocalizationModal.jsx";
import BenchmarksModalView from "./components/BenchmarksModalView.jsx";
import { EditPatientModal, UploadPatientModal } from "./components/PatientModals.jsx";
import { EventsMiniWindow, FiltersMiniWindow, MontageMiniWindow } from "./components/MiniWindowModals.jsx";

function formatClock(sec) {
  const s = Math.max(0, Math.floor(sec));
  const hh = String(Math.floor(s / 3600)).padStart(2, "0");
  const mm = String(Math.floor((s % 3600) / 60)).padStart(2, "0");
  const ss = String(s % 60).padStart(2, "0");
  return `${hh}:${mm}:${ss}`;
}

const CAT_COLORS = {
  spikes: { bg: "#fef2f2", fg: "#b91c1c", label: "SPIKE" },
  ictal: { bg: "#fffbeb", fg: "#b45309", label: "ICTAL" },
  spindles: { bg: "#f0fdfa", fg: "#0f766e", label: "SPINDLE" },
  slowing: { bg: "#f1f5f9", fg: "#475569", label: "SLOWING" },
  evoked: { bg: "#f0fdfa", fg: "#115e59", label: "EVOKED" },
};

function TimelineRibbon({ timeline, startS, durationS, onJump }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !timeline?.bins?.length) return;
    const w = canvas.clientWidth || 900;
    const h = 34;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");

    ctx.fillStyle = "#f8fafc";
    ctx.fillRect(0, 0, w, h);

    const bins = timeline.bins;
    const maxRms = Math.max(1e-6, ...bins.map((b) => b.eeg_rms));
    const bw = w / bins.length;

    for (let i = 0; i < bins.length; i++) {
      const b = bins[i];
      const x = i * bw;
      const barH = Math.max(2, (b.eeg_rms / maxRms) * (h - 6));
      if (b.category === "spikes") ctx.fillStyle = "#b91c1c";
      else if (b.category === "ictal") ctx.fillStyle = "#b45309";
      else if (b.category === "spindles") ctx.fillStyle = "#0f766e";
      else if (b.category === "slowing") ctx.fillStyle = "#64748b";
      else if (b.event_id >= 0) ctx.fillStyle = "#115e59";
      else ctx.fillStyle = "#cbd5e1";
      ctx.fillRect(x, h - barH, Math.max(1, bw - 0.5), barH);
    }

    const durTotal = Math.max(1, timeline.duration_s);
    const curX = (startS / durTotal) * w;
    const curW = Math.max(3, (durationS / durTotal) * w);
    ctx.fillStyle = "rgba(15, 118, 110, 0.16)";
    ctx.fillRect(curX, 0, curW, h);
    ctx.strokeStyle = "#0f766e";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(curX, 0);
    ctx.lineTo(curX, h);
    ctx.stroke();
  }, [timeline, startS, durationS]);

  const handleClick = (e) => {
    if (!timeline || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const maxStart = Math.max(0, timeline.duration_s - durationS);
    onJump(Math.min(maxStart, Math.floor(frac * timeline.duration_s)));
  };

  return (
    <canvas
      ref={canvasRef}
      onClick={handleClick}
      title="Click anywhere across recording to jump"
      style={{
        width: "100%",
        height: 34,
        borderRadius: 6,
        border: "1px solid #cbd5e1",
        cursor: "pointer",
        display: "block",
      }}
    />
  );
}

export default function App() {
  const [showSplash, setShowSplash] = useState(true);
  const [user, setUser] = useState(() => {
    try {
      const saved = sessionStorage.getItem("ellosyn_user");
      return saved ? JSON.parse(saved) : null;
    } catch {
      return null;
    }
  });

  const [slide, setSlide] = useState("patients"); // "patients" | "waves" | "benchmarks"
  // STRICT SINGLE-WINDOW MUTEX: null | "filters" | "montage" | "source" | "events" | "edit" | "upload"
  const [activeWindow, setActiveWindow] = useState(null);

  const [anatomy, setAnatomy] = useState(null);
  const [mriVolume, setMriVolume] = useState(null);
  const [patients, setPatients] = useState([]);
  const [patientId, setPatientId] = useState(null);
  const [editingTarget, setEditingTarget] = useState(null);

  const [timeline, setTimeline] = useState(null);
  const [startS, setStartS] = useState(0);
  const [durationS, setDurationS] = useState(2.0);
  const [lam, setLam] = useState("0.05");
  const [solver, setSolver] = useState("omninet");
  const [montage, setMontage] = useState("128ch");
  const [bank, setBank] = useState("all128");
  const [focusMode, setFocusMode] = useState("peak");
  const [band, setBand] = useState("raw");
  const [notch, setNotch] = useState("off");
  const [car, setCar] = useState(true);

  const [windowData, setWindowData] = useState(null);
  const [selection, setSelection] = useState(null); // { startS, endS } | null (min 0.20s)
  const [selectingForSource, setSelectingForSource] = useState(false);
  const [modalMode, setModalMode] = useState("compare"); // "omninet" | "eloreta" | "compare"
  const [compareData, setCompareData] = useState(null);
  const [compareLoading, setCompareLoading] = useState(false);
  const [benchmarks, setBenchmarks] = useState(null);
  const [playing, setPlaying] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleChangeModalMode = useCallback((mode) => {
    setModalMode(mode);
    if (mode === "omninet" || mode === "eloreta") {
      setSolver(mode);
    }
  }, []);

  const toggleWindow = (name) => {
    setSelectingForSource(false);
    setActiveWindow((cur) => (cur === name ? null : name));
  };

  const handleSourceButtonClick = () => {
    if (activeWindow === "source") {
      setActiveWindow(null);
      return;
    }
    if (selectingForSource) {
      setSelectingForSource(false);
      return;
    }
    setActiveWindow(null);
    setPlaying(false);
    setSelection(null);
    setSelectingForSource(true);
  };

  const handleSelectionCompleted = useCallback((slice) => {
    setSelection(slice);
    setSelectingForSource(false);
    setModalMode("compare");
    setActiveWindow("source");
  }, []);

  const handleAuth = (u) => {
    sessionStorage.setItem("ellosyn_user", JSON.stringify(u));
    setUser(u);
    setSlide("patients");
    setActiveWindow(null);
    setPatientId(null);
    setWindowData(null);
  };

  const handleLogout = () => {
    sessionStorage.removeItem("ellosyn_user");
    setUser(null);
    setPatients([]);
    setPatientId(null);
    setWindowData(null);
    setActiveWindow(null);
    setSlide("patients");
  };

  const refreshPatients = useCallback(async () => {
    if (!user) return [];
    const res = await fetch(`/api/patients?owner=${encodeURIComponent(user.username)}`);
    const data = await res.json();
    const list = data.patients || [];
    setPatients(list);
    return list;
  }, [user]);

  useEffect(() => {
    if (!user) return;
    Promise.all([
      fetch("/api/anatomy").then((r) => r.json()),
      refreshPatients(),
      fetch("/api/benchmarks").then((r) => r.json()),
      fetch("/api/mri_volume").then((r) => r.arrayBuffer()),
    ])
      .then(([anat, _, bms, volBuf]) => {
        setAnatomy(anat);
        setBenchmarks(bms);
        setMriVolume(new Uint8Array(volBuf));
      })
      .catch((err) => setError(`Backend unavailable: ${err.message}`));
  }, [user, refreshPatients]);

  useEffect(() => {
    if (!patientId) {
      setTimeline(null);
      setWindowData(null);
      return;
    }
    setPlaying(false);
    fetch(`/api/patients/${encodeURIComponent(patientId)}/timeline?bins=420`)
      .then((r) => r.json())
      .then((tl) => {
        setTimeline(tl);
        const firstEv = tl.events?.[0];
        setStartS(firstEv ? Math.max(0, Math.floor(firstEv.t_start_s)) : 0);
      })
      .catch((err) => setError(err.message));
  }, [patientId]);

  const activePatient = useMemo(
    () => patients.find((p) => p.id === patientId) || null,
    [patients, patientId]
  );

  useEffect(() => {
    setSelection(null);
  }, [patientId, startS, durationS]);

  const loadWindow = useCallback(async () => {
    if (!patientId) return;
    setLoading(true);
    setError(null);
    try {
      const params = new URLSearchParams({
        start_s: String(startS),
        duration_s: String(durationS),
        lam,
        solver,
        montage,
        band,
        notch,
        car: String(car),
        bank,
        focus_mode: focusMode,
      });
      if (selection) {
        params.set("sel_start_s", String(selection.startS));
        params.set("sel_end_s", String(selection.endS));
      }
      const res = await fetch(`/api/patients/${encodeURIComponent(patientId)}/window?${params}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setWindowData(await res.json());
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }, [patientId, startS, durationS, selection, lam, solver, montage, band, notch, car, bank, focusMode]);

  const loadCompare = useCallback(async () => {
    if (!patientId) return;
    setCompareLoading(true);
    try {
      const params = new URLSearchParams({
        start_s: String(startS),
        duration_s: String(durationS),
        lam,
        montage,
        band,
        notch,
        car: String(car),
        focus_mode: focusMode,
      });
      if (selection) {
        params.set("sel_start_s", String(selection.startS));
        params.set("sel_end_s", String(selection.endS));
      }
      const res = await fetch(`/api/patients/${encodeURIComponent(patientId)}/compare?${params}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setCompareData(await res.json());
    } catch (e) {
      setError(e.message);
    } finally {
      setCompareLoading(false);
    }
  }, [patientId, startS, durationS, selection, lam, montage, band, notch, car, focusMode]);

  useEffect(() => {
    if (slide === "waves" && patientId && activeWindow === "source" && modalMode === "compare") {
      loadCompare();
    }
  }, [slide, patientId, activeWindow, modalMode, loadCompare]);

  useEffect(() => {
    if (slide === "waves" && patientId) {
      loadWindow();
    }
  }, [slide, patientId, loadWindow]);

  useEffect(() => {
    if (!playing || !timeline) return;
    const id = setInterval(() => {
      setStartS((prev) => {
        const next = prev + Math.max(1, durationS * 0.5);
        return next >= timeline.duration_s - 1 ? 0 : Number(next.toFixed(1));
      });
    }, 850);
    return () => clearInterval(id);
  }, [playing, timeline, durationS]);

  const jumpRelativeEvent = (dir) => {
    const evs = timeline?.events || [];
    if (!evs.length) return;
    if (dir > 0) {
      const next = evs.find((e) => e.t_start_s > startS + 0.5) || evs[0];
      setStartS(Math.floor(next.t_start_s));
    } else {
      const prevs = evs.filter((e) => e.t_start_s < startS - 0.5);
      const prev = prevs.length ? prevs[prevs.length - 1] : evs[evs.length - 1];
      setStartS(Math.floor(prev.t_start_s));
    }
  };

  const handleDeletePatient = async (id) => {
    await fetch(`/api/patients/${encodeURIComponent(id)}`, { method: "DELETE" });
    if (patientId === id) {
      setPatientId(null);
      setSlide("patients");
      setActiveWindow(null);
    }
    refreshPatients();
  };

  const exportSnapshot = () => {
    if (!windowData) return;
    const payload = {
      clinician: user?.username,
      patient: activePatient,
      window: {
        start_s: windowData.start_s,
        duration_s: windowData.duration_s,
        solver: windowData.solver,
        lambda: windowData.lambda,
        montage: windowData.montage,
        focus_mode: windowData.focus_mode,
        filters: windowData.filters,
        peak_dipole: windowData.peak_dipole,
        peak_lobe: windowData.peak_lobe,
        peak_xyz_mm: windowData.peak_xyz_mm,
        lh_energy_fraction: windowData.lh_energy_fraction,
        fwd_cosine: windowData.fwd_cosine,
        top_foci: windowData.top_foci,
        gt_metrics: windowData.gt_metrics,
      },
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${patientId}_t${windowData.start_s}s_eloreta.json`;
    a.click();
  };

  // SLIDE 1: LOGIN PAGE
  if (!user) {
    return (
      <>
        {showSplash && <EntrySplash onDone={() => setShowSplash(false)} />}
        <LoginView onAuthenticated={handleAuth} />
      </>
    );
  }

  const counts = timeline?.category_counts || {};

  return (
    <div className="app-shell">
      {showSplash && <EntrySplash onDone={() => setShowSplash(false)} />}
      {/* Top Clinical Navigation */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">
            <img src="/ellosyn-logo.png" alt="Ellosyn" />
          </div>
          <div>
            <div className="brand-title">Ellosyn</div>
            <div className="brand-sub">
              @{user.username} · {user.full_name}
            </div>
          </div>
        </div>

        {/* Symbolized Action Bar when viewing a patient's EEG data */}
        {slide === "waves" && activePatient ? (
          <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
            <button
              className="btn"
              onClick={() => { setActiveWindow(null); setSlide("patients"); }}
              title="Back to Patients List"
            >
              <ArrowLeft size={14} />
              Patients
            </button>

            <button
              className={`btn ${activeWindow === "filters" ? "btn-primary" : ""}`}
              onClick={() => toggleWindow("filters")}
              title="DSP Filters & Regularization"
            >
              <SlidersHorizontal size={14} />
              Filters ({band.toUpperCase()})
            </button>

            <button
              className={`btn ${activeWindow === "montage" ? "btn-primary" : ""}`}
              onClick={() => toggleWindow("montage")}
              title="Montage & Channel Array Visualizer"
            >
              <Layers size={14} />
              Montage ({montage})
            </button>

            <button
              className={`btn ${activeWindow === "source" || selectingForSource ? "btn-primary" : ""}`}
              onClick={handleSourceButtonClick}
              title="Click, then drag a >= 0.20s EEG wave slice to run eLORETA + OmniNet-ESI"
            >
              <Brain size={14} />
              {selectingForSource ? "Select Wave Slice..." : "Source Localization"}
            </button>

            <button
              className={`btn ${activeWindow === "events" ? "btn-primary" : ""}`}
              onClick={() => toggleWindow("events")}
              title="Spikes & Clinical Events"
            >
              <Zap size={14} />
              Spikes ({counts.spikes || 0})
            </button>

            <button
              className={`btn ${activeWindow === "edit" ? "btn-primary" : ""}`}
              onClick={() => { setEditingTarget(activePatient); toggleWindow("edit"); }}
              title="Edit Patient Details"
            >
              <Edit3 size={14} />
            </button>

            <button className="btn" onClick={exportSnapshot} title="Export Snapshot JSON">
              <Download size={14} />
            </button>
          </div>
        ) : (
          <nav className="nav-tabs">
            <button
              className={`nav-tab ${slide === "patients" ? "active" : ""}`}
              onClick={() => { setActiveWindow(null); setSlide("patients"); }}
            >
              <Users size={15} />
              Patients List ({patients.length})
            </button>
            <button
              className={`nav-tab ${slide === "benchmarks" ? "active" : ""}`}
              onClick={() => { setActiveWindow(null); setSlide("benchmarks"); }}
            >
              <BarChart3 size={15} />
              Benchmarks
            </button>
          </nav>
        )}

        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          {loading && <span className="badge">Processing...</span>}
          {error && <span className="badge badge-red">{error}</span>}
          <button className="btn" onClick={handleLogout} title="Sign Out">
            <LogOut size={14} />
            Logout
          </button>
        </div>
      </header>

      {/* Main Content */}
      <main className="workspace">
        {/* SLIDE 2: PATIENTS LIST FOR LOGGED-IN CREDENTIALS */}
        {slide === "patients" && (
          <PatientManagementView
            user={user}
            patients={patients}
            onViewData={(id) => {
              setPatientId(id);
              setActiveWindow(null);
              setSlide("waves");
            }}
            onEditPatient={(p) => {
              setEditingTarget(p);
              setActiveWindow("edit");
            }}
            onDeletePatient={handleDeletePatient}
            onOpenUpload={() => setActiveWindow("upload")}
          />
        )}

        {/* SLIDE 3: PATIENT DETAILS + CHANNEL-WISE EEG WAVES */}
        {slide === "waves" && activePatient && (
          <div style={{ display: "flex", flexDirection: "column", gap: 8, height: "100%", minHeight: 0, overflow: "hidden" }}>
            <div className="patient-strip">
              <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 8 }}>
                <span className="badge badge-blue">{activePatient.case_id || activePatient.id}</span>
                <strong style={{ fontSize: 13 }}>{activePatient.name}</strong>
                <span className="badge">Age {activePatient.age ?? "—"} · {activePatient.sex || "—"}</span>
                {activePatient.medication && <span className="badge">Rx: {activePatient.medication}</span>}
                {windowData?.active_events?.length > 0 ? (
                  windowData.active_events.map((ev) => {
                    const cs = CAT_COLORS[ev.category] || { bg: "#fef2f2", fg: "#dc2626", label: "EVENT" };
                    return (
                      <span key={ev.event_id} className="badge" style={{ background: cs.bg, color: cs.fg, borderColor: cs.fg }}>
                        {cs.label}: {ev.waveform} ({ev.label})
                      </span>
                    );
                  })
                ) : (
                  <span className="badge">Resting Background Window</span>
                )}
              </div>
              <div style={{ fontSize: 12, color: "#475569" }}>
                {activePatient.physician_notes || activePatient.clinical_profile}
              </div>
            </div>

            <div style={{ flex: 1, minHeight: 0, overflow: "hidden" }}>
              <ChannelWavesPanel
                windowData={windowData}
                montage={montage}
                bank={bank}
                onSelectBank={setBank}
                selection={selection}
                onChangeSelection={setSelection}
                onLocalizeSelection={() => {
                  setSelectingForSource(false);
                  setModalMode("compare");
                  setActiveWindow("source");
                }}
                selectingForSource={selectingForSource}
                onCancelSelectionMode={() => setSelectingForSource(false)}
                onSelectionCompleted={handleSelectionCompleted}
              />
            </div>
          </div>
        )}

        {slide === "benchmarks" && <BenchmarksModalView benchmarks={benchmarks} />}
      </main>

      {/* Bottom Timeline Scrubber in Slide 3 */}
      {slide === "waves" && activePatient && (
        <footer className="timeline-dock">
          <div className="timeline-top">
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <button className="btn btn-primary" onClick={() => setPlaying((p) => !p)}>
                {playing ? <Pause size={14} /> : <Play size={14} />}
                {playing ? "Pause" : "Stream"}
              </button>
              <button className="btn" onClick={() => jumpRelativeEvent(-1)}>
                <ChevronLeft size={14} />
                Prev Event
              </button>
              <button className="btn" onClick={() => jumpRelativeEvent(1)}>
                Next Event
                <ChevronRight size={14} />
              </button>
              <span style={{ fontWeight: 700, fontSize: 13, marginLeft: 6 }}>
                {formatClock(startS)} / {formatClock(timeline?.duration_s || 0)}
              </span>
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
              <span className="badge badge-red">
                Spikes: {counts.spikes || 0}
              </span>
              <span className="badge" style={{ background: "#fffbeb", color: "#b45309", borderColor: "#fde68a" }}>
                Ictal: {counts.ictal || 0}
              </span>
              <span className="badge badge-blue">Spindles: {counts.spindles || 0}</span>
              <span className="badge" style={{ background: "#f1f5f9", color: "#475569", borderColor: "#cbd5e1" }}>
                Slowing: {counts.slowing || 0}
              </span>
            </div>
          </div>

          <TimelineRibbon
            timeline={timeline}
            startS={startS}
            durationS={durationS}
            onJump={(s) => setStartS(s)}
          />
        </footer>
      )}

      {/* STRICT SINGLE ACTIVE MINI WINDOW (NO TWO WINDOWS OPEN AT SAME TIME) */}
      <FiltersMiniWindow
        open={activeWindow === "filters"}
        onClose={() => setActiveWindow(null)}
        band={band}
        onChangeBand={setBand}
        notch={notch}
        onChangeNotch={setNotch}
        car={car}
        onChangeCar={setCar}
        durationS={durationS}
        onChangeDurationS={setDurationS}
        lam={lam}
        onChangeLam={setLam}
      />

      <MontageMiniWindow
        open={activeWindow === "montage"}
        onClose={() => setActiveWindow(null)}
        anatomy={anatomy}
        montage={montage}
        onSelectMontage={setMontage}
        bank={bank}
        onSelectBank={setBank}
      />

      <SourceLocalizationModal
        open={activeWindow === "source"}
        onClose={() => setActiveWindow(null)}
        patient={activePatient}
        anatomy={anatomy}
        mriVolume={mriVolume}
        windowData={windowData}
        compareData={compareData}
        compareLoading={compareLoading}
        modalMode={modalMode}
        onChangeModalMode={handleChangeModalMode}
        montage={montage}
        onSelectMontage={setMontage}
        lam={lam}
        onSelectLam={setLam}
        focusMode={focusMode}
        onSelectFocusMode={setFocusMode}
        selection={selection}
        onClearSelection={() => setSelection(null)}
        onPickNewSlice={() => {
          setActiveWindow(null);
          setPlaying(false);
          setSelection(null);
          setSelectingForSource(true);
        }}
        onExport={exportSnapshot}
        loading={loading}
      />

      <EventsMiniWindow
        open={activeWindow === "events"}
        onClose={() => setActiveWindow(null)}
        timeline={timeline}
        onJumpWaves={(t) => {
          setStartS(Math.floor(t));
          setActiveWindow(null);
        }}
        onJumpSource={(t) => {
          setStartS(Math.floor(t));
          setActiveWindow("source");
        }}
      />

      <EditPatientModal
        patient={activeWindow === "edit" ? editingTarget : null}
        onClose={() => setActiveWindow(null)}
        onSaved={() => refreshPatients()}
      />

      <UploadPatientModal
        open={activeWindow === "upload"}
        owner={user.username}
        onClose={() => setActiveWindow(null)}
        onUploaded={async (p) => {
          await refreshPatients();
          setPatientId(p.id);
          setActiveWindow(null);
          setSlide("waves");
        }}
      />
    </div>
  );
}
