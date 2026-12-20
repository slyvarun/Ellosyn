import React, { useEffect, useState } from "react";

export default function EntrySplash({ onDone }) {
  const [exiting, setExiting] = useState(false);

  useEffect(() => {
    const t1 = setTimeout(() => setExiting(true), 1350);
    const t2 = setTimeout(() => onDone?.(), 1820);
    return () => {
      clearTimeout(t1);
      clearTimeout(t2);
    };
  }, [onDone]);

  const dismiss = () => {
    setExiting(true);
    setTimeout(() => onDone?.(), 280);
  };

  return (
    <div className={`ellosyn-splash ${exiting ? "exiting" : ""}`} onClick={dismiss} title="Click to continue">
      <div className="ellosyn-splash-logo">
        <img src="/ellosyn-logo.png" alt="Ellosyn" />
      </div>
      <div className="ellosyn-splash-title">Ellosyn</div>
      <div className="ellosyn-splash-sub">EEG Source Imaging</div>
      <div className="ellosyn-splash-track">
        <div className="ellosyn-splash-bar" />
      </div>
    </div>
  );
}
