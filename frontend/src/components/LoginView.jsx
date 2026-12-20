import React, { useState } from "react";
import { Lock, ShieldCheck, UserPlus } from "lucide-react";

export default function LoginView({ onAuthenticated }) {
  const [mode, setMode] = useState("login"); // "login" | "register"
  const [username, setUsername] = useState("dr.varun");
  const [password, setPassword] = useState("ellosyn123");
  const [fullName, setFullName] = useState("");
  const [role, setRole] = useState("Neurologist");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const submit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError("");
    try {
      const endpoint = mode === "login" ? "/api/auth/login" : "/api/auth/register";
      const body =
        mode === "login"
          ? { username, password }
          : { username, password, full_name: fullName, role };

      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        const txt = await res.text();
        let msg = txt;
        try {
          msg = JSON.parse(txt).detail || txt;
        } catch {}
        throw new Error(msg);
      }
      const data = await res.json();
      onAuthenticated(data.user);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div
      style={{
        minHeight: "100vh",
        background: "linear-gradient(180deg, #f0fdfa 0%, #ffffff 55%)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: 20,
      }}
    >
      <div className="modal-card" style={{ maxWidth: 430 }}>
        <div
          style={{
            padding: "22px 24px 16px",
            borderBottom: "1px solid var(--border)",
            background: "#ffffff",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 8 }}>
            <div className="brand-mark" style={{ width: 42, height: 42, borderRadius: 10 }}>
              <img src="/ellosyn-logo.png" alt="Ellosyn" />
            </div>
            <div>
              <div style={{ fontWeight: 700, fontSize: 19, color: "#0f2424", letterSpacing: "0.02em" }}>
                Ellosyn
              </div>
              <div style={{ fontSize: 12, color: "#526b6a" }}>
                Clinician Portal · EEG Source Imaging
              </div>
            </div>
          </div>

          <div className="nav-tabs" style={{ marginTop: 12, width: "100%" }}>
            <button
              type="button"
              className={`nav-tab ${mode === "login" ? "active" : ""}`}
              style={{ flex: 1, justifyContent: "center" }}
              onClick={() => { setMode("login"); setError(""); }}
            >
              <Lock size={14} />
              Sign In
            </button>
            <button
              type="button"
              className={`nav-tab ${mode === "register" ? "active" : ""}`}
              style={{ flex: 1, justifyContent: "center" }}
              onClick={() => { setMode("register"); setError(""); }}
            >
              <UserPlus size={14} />
              Create Clinician Account
            </button>
          </div>
        </div>

        <form onSubmit={submit} style={{ padding: "20px 24px", display: "grid", gap: 12 }}>
          <label className="form-field">
            <span>Clinician Username</span>
            <input
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              placeholder="e.g. dr.varun"
              required
            />
          </label>

          {mode === "register" && (
            <>
              <label className="form-field">
                <span>Full Name</span>
                <input
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  placeholder="Dr. Full Name"
                  required
                />
              </label>
              <label className="form-field">
                <span>Clinical Role</span>
                <input value={role} onChange={(e) => setRole(e.target.value)} />
              </label>
            </>
          )}

          <label className="form-field">
            <span>Password</span>
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Enter password"
              required
            />
          </label>

          {error && <div className="badge badge-red">{error}</div>}

          <button type="submit" className="btn btn-primary" style={{ height: 38, justifyContent: "center", fontWeight: 700 }} disabled={loading}>
            <ShieldCheck size={15} />
            {loading ? "Authenticating..." : mode === "login" ? "Sign In to Patient List" : "Create Account & Sign In"}
          </button>

          {mode === "login" && (
            <div
              style={{
                borderTop: "1px solid #e2e8f0",
                paddingTop: 12,
                marginTop: 4,
                fontSize: 11,
                color: "#64748b",
              }}
            >
              <div style={{ fontWeight: 600, marginBottom: 6 }}>Quick Demo Clinician Credentials (Separate Patient Lists):</div>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                <button
                  type="button"
                  className="btn-chip"
                  onClick={() => { setUsername("dr.varun"); setPassword("ellosyn123"); }}
                >
                  dr.varun / ellosyn123
                </button>
                <button
                  type="button"
                  className="btn-chip"
                  onClick={() => { setUsername("dr.neuro"); setPassword("neuro2026"); }}
                >
                  dr.neuro / neuro2026
                </button>
              </div>
            </div>
          )}
        </form>
      </div>
    </div>
  );
}
