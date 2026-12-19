import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";

function buildMriHeatTexture(slice) {
  const { w, h, t1, heat } = slice;
  const data = new Uint8Array(w * h * 4);
  for (let row = 0; row < h; row++) {
    for (let col = 0; col < w; col++) {
      const idx = (row * w + col) * 4;
      const g = t1[row][col];
      const hv = heat[row][col];
      if (g < 18) {
        data[idx] = 248;
        data[idx + 1] = 250;
        data[idx + 2] = 252;
        data[idx + 3] = 25;
        continue;
      }
      // Subtle warm MRI tissue grayscale with vivid focal heatmap above 0.22
      let r = g * 0.85;
      let gr = g * 0.86;
      let b = g * 0.88;
      if (hv >= 0.22) {
        const a = Math.min(1, (hv - 0.22) / 0.78);
        const hr = hv < 0.55 ? 245 : 220;
        const hg = hv < 0.55 ? 158 : 38;
        const hb = hv < 0.55 ? 11 : 38;
        r = r * (1 - 0.78 * a) + hr * (0.78 * a);
        gr = gr * (1 - 0.78 * a) + hg * (0.78 * a);
        b = b * (1 - 0.78 * a) + hb * (0.78 * a);
      }
      data[idx] = Math.min(255, r);
      data[idx + 1] = Math.min(255, gr);
      data[idx + 2] = Math.min(255, b);
      data[idx + 3] = 235;
    }
  }
  const tex = new THREE.DataTexture(data, w, h, THREE.RGBAFormat);
  tex.flipY = true;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

export default function Axis3DModel({ anatomy, windowData }) {
  const mountRef = useRef(null);
  const ctxRef = useRef(null);
  const [axisMode, setAxisMode] = useState("all");

  useEffect(() => {
    if (!anatomy || !mountRef.current) return;
    const container = mountRef.current;
    const width = container.clientWidth || 440;
    const height = container.clientHeight || 250;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xffffff);

    const camera = new THREE.PerspectiveCamera(36, width / height, 1, 1500);
    camera.up.set(0, 0, 1);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    let dragging = false;
    let lastX = 0;
    let lastY = 0;
    let theta = -0.78;
    let phi = 1.05;
    const radius = 340;

    const updateCam = () => {
      camera.position.set(
        radius * Math.sin(phi) * Math.cos(theta),
        radius * Math.sin(phi) * Math.sin(theta),
        radius * Math.cos(phi)
      );
      camera.lookAt(0, 0, 0);
    };
    updateCam();

    const onDown = (e) => { dragging = true; lastX = e.clientX; lastY = e.clientY; };
    const onMove = (e) => {
      if (!dragging) return;
      theta -= (e.clientX - lastX) * 0.01;
      phi = Math.max(0.2, Math.min(Math.PI - 0.2, phi - (e.clientY - lastY) * 0.01));
      lastX = e.clientX;
      lastY = e.clientY;
      updateCam();
    };
    const onUp = () => { dragging = false; };
    renderer.domElement.addEventListener("pointerdown", onDown);
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);

    // MNI RAS Stereotactic Axes (+X Right=Red, +Y Anterior=Green, +Z Superior=Blue)
    scene.add(new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(-96, 0, 0), 192, 0xdc2626, 9, 5));
    scene.add(new THREE.ArrowHelper(new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, -114, 0), 228, 0x059669, 9, 5));
    scene.add(new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, 0, -96), 192, 0x1d4ed8, 9, 5));
    scene.add(new THREE.Box3Helper(new THREE.Box3(new THREE.Vector3(-96, -114, -96), new THREE.Vector3(96, 114, 96)), 0xe2e8f0));

    // Exact basis orientation for each orthogonal plane (no Euler flip ambiguity!)
    const axialPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(192, 228),
      new THREE.MeshBasicMaterial({ transparent: true, side: THREE.DoubleSide, depthWrite: false })
    );

    const coronalPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(192, 192),
      new THREE.MeshBasicMaterial({ transparent: true, side: THREE.DoubleSide, depthWrite: false })
    );
    const mCor = new THREE.Matrix4().makeBasis(
      new THREE.Vector3(1, 0, 0),  // local +X -> world +X (Right)
      new THREE.Vector3(0, 0, 1),  // local +Y -> world +Z (Superior)
      new THREE.Vector3(0, -1, 0)
    );
    coronalPlane.quaternion.setFromRotationMatrix(mCor);

    const sagittalPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(228, 192),
      new THREE.MeshBasicMaterial({ transparent: true, side: THREE.DoubleSide, depthWrite: false })
    );
    const mSag = new THREE.Matrix4().makeBasis(
      new THREE.Vector3(0, 1, 0),  // local +X -> world +Y (Anterior)
      new THREE.Vector3(0, 0, 1),  // local +Y -> world +Z (Superior)
      new THREE.Vector3(1, 0, 0)
    );
    sagittalPlane.quaternion.setFromRotationMatrix(mSag);

    scene.add(axialPlane);
    scene.add(coronalPlane);
    scene.add(sagittalPlane);

    const peakDot = new THREE.Mesh(
      new THREE.SphereGeometry(4.5, 16, 16),
      new THREE.MeshBasicMaterial({ color: 0x1d4ed8 })
    );
    scene.add(peakDot);

    let rafId = 0;
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      renderer.render(scene, camera);
    };
    animate();

    const ro = new ResizeObserver(() => {
      if (!container) return;
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (w > 0 && h > 0) {
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      }
    });
    ro.observe(container);

    ctxRef.current = {
      axialPlane, coronalPlane, sagittalPlane, peakDot,
      centroid: anatomy.centroid_mm,
      setCameraPreset: (m) => {
        if (m === "axial") { theta = -Math.PI / 2; phi = 0.15; }
        else if (m === "coronal") { theta = -Math.PI / 2; phi = 1.5; }
        else if (m === "sagittal") { theta = 0.05; phi = 1.48; }
        else { theta = -0.78; phi = 1.05; }
        updateCam();
      },
    };

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      renderer.domElement.removeEventListener("pointerdown", onDown);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      renderer.dispose();
    };
  }, [anatomy]);

  useEffect(() => {
    const ctx = ctxRef.current;
    if (!ctx || !windowData?.mri_slices) return;
    const [cx, cy, cz] = ctx.centroid;
    const [px, py, pz] = windowData.peak_xyz_mm;
    ctx.peakDot.position.set(px - cx, py - cy, pz - cz);

    const ms = windowData.mri_slices;
    for (const [plane, sl] of [
      [ctx.axialPlane, ms.axial],
      [ctx.coronalPlane, ms.coronal],
      [ctx.sagittalPlane, ms.sagittal],
    ]) {
      if (plane.material.map) plane.material.map.dispose();
      plane.material.map = buildMriHeatTexture(sl);
      plane.material.needsUpdate = true;
      plane.position.set(
        sl.world_center[0] - cx,
        sl.world_center[1] - cy,
        sl.world_center[2] - cz
      );
    }

    ctx.axialPlane.visible = axisMode === "all" || axisMode === "axial";
    ctx.coronalPlane.visible = axisMode === "all" || axisMode === "coronal";
    ctx.sagittalPlane.visible = axisMode === "all" || axisMode === "sagittal";
  }, [windowData, axisMode]);

  const switchMode = (m) => {
    setAxisMode(m);
    ctxRef.current?.setCameraPreset(m);
  };

  return (
    <div className="card" style={{ flex: 1, minHeight: 0, overflow: "hidden" }}>
      <div className="card-header" style={{ padding: "6px 12px" }}>
        <div>
          <div className="card-title">3D MNI Axis Planes Model (Axial · Coronal · Sagittal)</div>
          <div className="card-sub">
            Red +X Right · Green +Y Anterior · Blue +Z Superior · T1 MRI slices at [{windowData?.peak_xyz_mm?.join(", ") || "0, 0, 0"}] mm
          </div>
        </div>
        <div style={{ display: "flex", gap: 4 }}>
          {[
            ["all", "Tri-Planar"],
            ["axial", "Axial Z"],
            ["coronal", "Coronal Y"],
            ["sagittal", "Sagittal X"],
          ].map(([id, lbl]) => (
            <button key={id} className={`btn-chip ${axisMode === id ? "active" : ""}`} onClick={() => switchMode(id)}>
              {lbl}
            </button>
          ))}
        </div>
      </div>
      <div ref={mountRef} style={{ flex: 1, minHeight: 0, width: "100%", cursor: "grab" }} />
    </div>
  );
}
