import React, { useEffect, useState, useRef } from "react";

// Vol dims: (97, 115, 97) C-order -> idx = (i * 115 + j) * 97 + k
// MNI RAS: x = 2*i - 96.5, y = 2*j - 132.5, z = 2*k - 78.5

export function computeSliceClientSide(vol, activeDipoles, axis, idx) {
  const NX = 97, NY = 115, NZ = 97;
  const inv2Sig2 = 1.0 / (2.0 * 13.0 * 13.0);

  if (axis === "axial") {
    const k = Math.max(0, Math.min(NZ - 1, idx));
    const pz = 2.0 * k - 78.5;
    const near = (activeDipoles || []).filter((d) => Math.abs(d[2] - pz) <= 28.0);
    const w = NX, h = NY;
    const t1 = Array.from({ length: h }, () => new Uint8Array(w));
    const heat = Array.from({ length: h }, () => new Float32Array(w));
    for (let row = 0; row < h; row++) {
      const j = NY - 1 - row; // flipud so Anterior (+Y) is top
      const gy = 2.0 * j - 132.5;
      for (let i = 0; i < w; i++) {
        const g = vol[(i * NY + j) * NZ + k];
        t1[row][i] = g;
        if (g >= 18 && near.length > 0) {
          const gx = 2.0 * i - 96.5;
          let best = 0;
          for (let m = 0; m < near.length; m++) {
            const d = near[m];
            const d2 = (gx - d[0]) ** 2 + (gy - d[1]) ** 2 + (pz - d[2]) ** 2;
            const v = d[3] * Math.exp(-d2 * inv2Sig2);
            if (v > best) best = v;
          }
          heat[row][i] = best;
        }
      }
    }
    return { w, h, t1, heat };
  }

  if (axis === "coronal") {
    const j = Math.max(0, Math.min(NY - 1, idx));
    const py = 2.0 * j - 132.5;
    const near = (activeDipoles || []).filter((d) => Math.abs(d[1] - py) <= 28.0);
    const w = NX, h = NZ;
    const t1 = Array.from({ length: h }, () => new Uint8Array(w));
    const heat = Array.from({ length: h }, () => new Float32Array(w));
    for (let row = 0; row < h; row++) {
      const k = NZ - 1 - row; // Superior (+Z) top
      const gz = 2.0 * k - 78.5;
      for (let i = 0; i < w; i++) {
        const g = vol[(i * NY + j) * NZ + k];
        t1[row][i] = g;
        if (g >= 18 && near.length > 0) {
          const gx = 2.0 * i - 96.5;
          let best = 0;
          for (let m = 0; m < near.length; m++) {
            const d = near[m];
            const d2 = (gx - d[0]) ** 2 + (py - d[1]) ** 2 + (gz - d[2]) ** 2;
            const v = d[3] * Math.exp(-d2 * inv2Sig2);
            if (v > best) best = v;
          }
          heat[row][i] = best;
        }
      }
    }
    return { w, h, t1, heat };
  }

  // sagittal
  const i = Math.max(0, Math.min(NX - 1, idx));
  const px = 2.0 * i - 96.5;
  const near = (activeDipoles || []).filter((d) => Math.abs(d[0] - px) <= 28.0);
  const w = NY, h = NZ;
  const t1 = Array.from({ length: h }, () => new Uint8Array(w));
  const heat = Array.from({ length: h }, () => new Float32Array(w));
  for (let row = 0; row < h; row++) {
    const k = NZ - 1 - row;
    const gz = 2.0 * k - 78.5;
    for (let j = 0; j < w; j++) {
      const g = vol[(i * NY + j) * NZ + k];
      t1[row][j] = g;
      if (g >= 18 && near.length > 0) {
        const gy = 2.0 * j - 132.5;
        let best = 0;
        for (let m = 0; m < near.length; m++) {
          const d = near[m];
          const d2 = (px - d[0]) ** 2 + (gy - d[1]) ** 2 + (gz - d[2]) ** 2;
          const v = d[3] * Math.exp(-d2 * inv2Sig2);
          if (v > best) best = v;
        }
        heat[row][j] = best;
      }
    }
  }
  return { w, h, t1, heat };
}

export function drawMriSlice(canvas, slice, cross, labels) {
  if (!canvas || !slice) return;
  const { w, h, t1, heat } = slice;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  const imgData = ctx.createImageData(w, h);
  const d = imgData.data;

  for (let row = 0; row < h; row++) {
    for (let col = 0; col < w; col++) {
      const idx = (row * w + col) * 4;
      const g = t1[row][col];
      const hv = heat[row][col];
      let r = g, gr = g, b = g;
      if (hv >= 0.22 && g >= 18) {
        const a = Math.min(1, (hv - 0.22) / 0.78);
        const hr = hv < 0.55 ? 245 : 220;
        const hg = hv < 0.55 ? 158 : 38;
        const hb = hv < 0.55 ? 11 : 38;
        r = r * (1 - 0.78 * a) + hr * (0.78 * a);
        gr = gr * (1 - 0.78 * a) + hg * (0.78 * a);
        b = b * (1 - 0.78 * a) + hb * (0.78 * a);
      }
      d[idx] = Math.min(255, r);
      d[idx + 1] = Math.min(255, gr);
      d[idx + 2] = Math.min(255, b);
      d[idx + 3] = 255;
    }
  }
  ctx.putImageData(imgData, 0, 0);

  if (cross) {
    const cx = cross[0] * w;
    const cy = cross[1] * h;
    ctx.strokeStyle = "#0d9488";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx, 0);
    ctx.lineTo(cx, h);
    ctx.moveTo(0, cy);
    ctx.lineTo(w, cy);
    ctx.stroke();
  }

  if (labels) {
    ctx.fillStyle = "#e2e8f0";
    ctx.font = "bold 9px sans-serif";
    ctx.fillText(labels[0], 3, h / 2 + 3);
    ctx.fillText(labels[1], w - 10, h / 2 + 3);
  }
}

function drawTopomap(canvas, sensorXyzMm, values) {
  if (!canvas || !sensorXyzMm || !values) return;
  const ctx = canvas.getContext("2d");
  canvas.width = 104;
  canvas.height = 104;
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, 104, 104);

  const cx = 52, cy = 54, rHead = 40;
  ctx.strokeStyle = "#94a3b8";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(cx - 6, cy - rHead + 2);
  ctx.lineTo(cx, cy - rHead - 6);
  ctx.lineTo(cx + 6, cy - rHead + 2);
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(cx, cy, rHead, 0, Math.PI * 2);
  ctx.fillStyle = "#f8fafc";
  ctx.fill();
  ctx.stroke();

  for (let i = 0; i < sensorXyzMm.length; i++) {
    const [sx, sy] = sensorXyzMm[i];
    const px = cx + (sx / 100.0) * rHead;
    const py = cy - (sy / 100.0) * rHead;
    const v = values[i];
    const mag = Math.min(1, Math.abs(v));
    ctx.fillStyle = v >= 0 ? `rgba(185, 28, 28, ${0.18 + 0.82 * mag})` : `rgba(15, 118, 110, ${0.18 + 0.82 * mag})`;
    ctx.beginPath();
    ctx.arc(px, py, 2.0, 0, Math.PI * 2);
    ctx.fill();
  }
}

export default function Cortical2DViews({ anatomy, windowData, mriVolume }) {
  const axialRef = useRef(null);
  const coronalRef = useRef(null);
  const sagittalRef = useRef(null);
  const topoRef = useRef(null);

  // Voxel indices [vi, vj, vk] in (97, 115, 97)
  const [vi, setVi] = useState(48);
  const [vj, setVj] = useState(66);
  const [vk, setVk] = useState(48);

  const lockToPeak = () => {
    if (!windowData?.peak_xyz_mm) return;
    const [px, py, pz] = windowData.peak_xyz_mm;
    setVi(Math.max(0, Math.min(96, Math.round((px + 96.5) / 2.0))));
    setVj(Math.max(0, Math.min(114, Math.round((py + 132.5) / 2.0))));
    setVk(Math.max(0, Math.min(96, Math.round((pz + 78.5) / 2.0))));
  };

  useEffect(() => {
    lockToPeak();
  }, [windowData?.peak_dipole, windowData?.start_s]);

  useEffect(() => {
    if (!windowData || !anatomy) return;
    const ms = windowData.mri_slices;
    const crossAx = [vi / 96.0, 1.0 - vj / 114.0];
    const crossCor = [vi / 96.0, 1.0 - vk / 96.0];
    const crossSag = [vj / 114.0, 1.0 - vk / 96.0];

    if (mriVolume) {
      drawMriSlice(axialRef.current, computeSliceClientSide(mriVolume, windowData.active_dipoles, "axial", vk), crossAx, ["L", "R"]);
      drawMriSlice(coronalRef.current, computeSliceClientSide(mriVolume, windowData.active_dipoles, "coronal", vj), crossCor, ["L", "R"]);
      drawMriSlice(sagittalRef.current, computeSliceClientSide(mriVolume, windowData.active_dipoles, "sagittal", vi), crossSag, ["P", "A"]);
    } else if (ms) {
      drawMriSlice(axialRef.current, ms.axial, ms.axial.cross, ["L", "R"]);
      drawMriSlice(coronalRef.current, ms.coronal, ms.coronal.cross, ["L", "R"]);
      drawMriSlice(sagittalRef.current, ms.sagittal, ms.sagittal.cross, ["P", "A"]);
    }
    drawTopomap(topoRef.current, anatomy.sensor_xyz_mm, windowData.scalp_peak_128);
  }, [anatomy, windowData, mriVolume, vi, vj, vk]);

  return (
    <div className="card" style={{ overflow: "hidden" }}>
      <div className="card-header" style={{ padding: "6px 12px" }}>
        <div>
          <div className="card-title">2D MNI152 Brain Layers & Scalp Topomap</div>
          <div className="card-sub">
            Slide Z / Y / X layers · Peak RAS [{windowData?.peak_xyz_mm?.join(", ") || "—"}] mm
          </div>
        </div>
        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <button className="btn-chip active" onClick={lockToPeak} title="Snap sliders back to peak dipole">
            Lock Peak
          </button>
          {windowData && <span className="badge badge-blue">t = {windowData.peak_time_s}s</span>}
        </div>
      </div>
      <div className="card-body" style={{ padding: 8, overflow: "hidden" }}>
        <div className="slices-row">
          <div className="slice-box">
            <div className="slice-label">Axial Z: {Math.round(2 * vk - 78.5)} mm</div>
            <canvas ref={axialRef} style={{ width: "100%", maxWidth: 96, borderRadius: 4, background: "#0f172a" }} />
            <input
              type="range"
              min="8"
              max="88"
              value={vk}
              onChange={(e) => setVk(Number(e.target.value))}
              style={{ width: "100%", marginTop: 3 }}
            />
          </div>
          <div className="slice-box">
            <div className="slice-label">Coronal Y: {Math.round(2 * vj - 132.5)} mm</div>
            <canvas ref={coronalRef} style={{ width: "100%", maxWidth: 96, borderRadius: 4, background: "#0f172a" }} />
            <input
              type="range"
              min="10"
              max="104"
              value={vj}
              onChange={(e) => setVj(Number(e.target.value))}
              style={{ width: "100%", marginTop: 3 }}
            />
          </div>
          <div className="slice-box">
            <div className="slice-label">Sagittal X: {Math.round(2 * vi - 96.5)} mm</div>
            <canvas ref={sagittalRef} style={{ width: "100%", maxWidth: 96, borderRadius: 4, background: "#0f172a" }} />
            <input
              type="range"
              min="8"
              max="88"
              value={vi}
              onChange={(e) => setVi(Number(e.target.value))}
              style={{ width: "100%", marginTop: 3 }}
            />
          </div>
          <div className="slice-box">
            <div className="slice-label">Scalp Topomap</div>
            <canvas ref={topoRef} style={{ width: "100%", maxWidth: 96 }} />
          </div>
        </div>
      </div>
    </div>
  );
}
