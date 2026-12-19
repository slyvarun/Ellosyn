import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";

function heatToRGB(val, threshold) {
  if (val < threshold) return [0.85, 0.87, 0.91];
  const t = Math.min(1, Math.max(0, (val - threshold) / Math.max(1e-4, 1 - threshold)));
  if (t < 0.45) {
    const u = t / 0.45;
    return [0.85 + u * (0.96 - 0.85), 0.87 + u * (0.62 - 0.87), 0.91 + u * (0.04 - 0.91)];
  }
  const u = (t - 0.45) / 0.55;
  return [0.96 + u * (0.86 - 0.96), 0.62 + u * (0.14 - 0.62), 0.04 + u * (0.14 - 0.04)];
}

const VIEW_PRESETS = {
  Left: [-235, 0, 15],
  Right: [235, 0, 15],
  Superior: [0, -10, 245],
  Posterior: [0, -245, 15],
  Anterior: [0, 245, 15],
};

export default function Brain3DViewer({ anatomy, windowData, title, subtitle, compact = false }) {
  const mountRef = useRef(null);
  const ctxRef = useRef(null);
  const [threshold, setThreshold] = useState(0.22);
  const [brainOpacity, setBrainOpacity] = useState(0.72);
  const [showSensors, setShowSensors] = useState(false);
  const [showGroundTruth, setShowGroundTruth] = useState(true);
  const [showCerebellum, setShowCerebellum] = useState(false);
  const [meshLoaded, setMeshLoaded] = useState(false);

  useEffect(() => {
    if (!anatomy || !mountRef.current) return;
    const container = mountRef.current;
    const width = container.clientWidth || 640;
    const height = container.clientHeight || 460;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xf8fafc);

    const camera = new THREE.PerspectiveCamera(36, width / height, 1, 2000);
    camera.up.set(0, 0, 1);
    camera.position.set(-205, -135, 110);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0, 0, 0);

    scene.add(new THREE.HemisphereLight(0xffffff, 0x94a3b8, 1.0));
    const dir1 = new THREE.DirectionalLight(0xffffff, 0.85);
    dir1.position.set(180, 180, 220);
    scene.add(dir1);
    const dir2 = new THREE.DirectionalLight(0xe2e8f0, 0.55);
    dir2.position.set(-180, -150, -80);
    scene.add(dir2);

    const [cx, cy, cz] = anatomy.centroid_mm;
    const brainRoot = new THREE.Group();
    brainRoot.position.set(-cx, -cy, -cz);
    scene.add(brainRoot);

    const parcelEntries = [];
    const loader = new GLTFLoader();
    loader.load("/fsaverage.glb", (gltf) => {
      const rootObj = gltf.scene;
      rootObj.updateMatrixWorld(true);

      const vTmp = new THREE.Vector3();
      rootObj.traverse((child) => {
        if (!child.isMesh) return;
        const name = (child.name || "").toLowerCase();
        const isSubCtx =
          name.includes("cerebellum") ||
          name.includes("brain_stem") ||
          name.includes("ventricle") ||
          name.includes("corpus") ||
          name.includes("csf");

        child.geometry.computeVertexNormals();
        const pos = child.geometry.getAttribute("position");
        const nVerts = pos.count;
        const worldPos = new Float32Array(nVerts * 3);
        const colArr = new Float32Array(nVerts * 3);
        const box = new THREE.Box3();

        for (let i = 0; i < nVerts; i++) {
          vTmp.fromBufferAttribute(pos, i).applyMatrix4(child.matrixWorld);
          worldPos[i * 3] = vTmp.x;
          worldPos[i * 3 + 1] = vTmp.y;
          worldPos[i * 3 + 2] = vTmp.z;
          box.expandByPoint(vTmp);
          colArr[i * 3] = 0.85;
          colArr[i * 3 + 1] = 0.87;
          colArr[i * 3 + 2] = 0.91;
        }
        child.geometry.setAttribute("color", new THREE.BufferAttribute(colArr, 3));

        // Translucent anatomical cortex so deep & contralateral dipoles remain visible inside the brain
        child.material = new THREE.MeshStandardMaterial({
          vertexColors: true,
          roughness: 0.56,
          metalness: 0.04,
          side: THREE.FrontSide,
          transparent: true,
          depthWrite: true,
          opacity: isSubCtx ? 0.30 : 0.72,
        });

        parcelEntries.push({
          mesh: child,
          name,
          isSubCtx,
          worldPos,
          nVerts,
          box,
          dirtyReset: true,
        });
      });

      brainRoot.add(rootObj);
      setMeshLoaded(true);
    });

    // Peak markers rendered cleanly visible through semi-transparent cortex
    const predMarker = new THREE.Mesh(
      new THREE.SphereGeometry(4.5, 20, 20),
      new THREE.MeshBasicMaterial({ color: 0x1d4ed8, depthTest: false })
    );
    predMarker.renderOrder = 10;
    scene.add(predMarker);

    const gtMarker = new THREE.Mesh(
      new THREE.SphereGeometry(5.6, 20, 20),
      new THREE.MeshBasicMaterial({ color: 0x059669, wireframe: true, depthTest: false })
    );
    gtMarker.renderOrder = 11;
    gtMarker.visible = false;
    scene.add(gtMarker);

    const sPos = new Float32Array(anatomy.sensor_xyz_mm.length * 3);
    for (let i = 0; i < anatomy.sensor_xyz_mm.length; i++) {
      sPos[i * 3] = anatomy.sensor_xyz_mm[i][0] - cx;
      sPos[i * 3 + 1] = anatomy.sensor_xyz_mm[i][1] - cy;
      sPos[i * 3 + 2] = anatomy.sensor_xyz_mm[i][2] - cz;
    }
    const sGeom = new THREE.BufferGeometry();
    sGeom.setAttribute("position", new THREE.BufferAttribute(sPos, 3));
    const sensorPoints = new THREE.Points(
      sGeom,
      new THREE.PointsMaterial({ color: 0x475569, size: 3.0, transparent: true, opacity: 0.55 })
    );
    sensorPoints.visible = false;
    scene.add(sensorPoints);

    let rafId = 0;
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      controls.update();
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
      camera,
      controls,
      parcelEntries,
      predMarker,
      gtMarker,
      sensorPoints,
      centroid: [cx, cy, cz],
    };

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      controls.dispose();
      renderer.dispose();
    };
  }, [anatomy]);

  useEffect(() => {
    const ctx = ctxRef.current;
    if (!ctx || !windowData) return;

    const [cx, cy, cz] = ctx.centroid;
    const [px, py, pz] = windowData.peak_xyz_mm;
    ctx.predMarker.position.set(px - cx, py - cy, pz - cz);

    if (showGroundTruth && windowData.gt_metrics) {
      const [gx, gy, gz] = windowData.gt_metrics.gt_peak_xyz_mm;
      ctx.gtMarker.position.set(gx - cx, gy - cy, gz - cz);
      ctx.gtMarker.visible = true;
    } else {
      ctx.gtMarker.visible = false;
    }
    ctx.sensorPoints.visible = showSensors;

    const dipoles = windowData.active_dipoles || [];
    const inv2Sig2 = 1.0 / (2.0 * 14.0 * 14.0);
    const pad = 34.0;

    for (const p of ctx.parcelEntries) {
      if (p.isSubCtx) {
        p.mesh.visible = showCerebellum;
        p.mesh.material.opacity = Math.min(0.45, brainOpacity * 0.5);
        continue;
      }

      p.mesh.material.opacity = brainOpacity;

      const near = [];
      const b = p.box;
      for (let k = 0; k < dipoles.length; k++) {
        const d = dipoles[k];
        if (
          d[0] >= b.min.x - pad &&
          d[0] <= b.max.x + pad &&
          d[1] >= b.min.y - pad &&
          d[1] <= b.max.y + pad &&
          d[2] >= b.min.z - pad &&
          d[2] <= b.max.z + pad
        ) {
          near.push(d);
        }
      }

      const colAttr = p.mesh.geometry.getAttribute("color");
      if (near.length === 0) {
        if (p.dirtyReset) {
          for (let i = 0; i < p.nVerts; i++) colAttr.setXYZ(i, 0.85, 0.87, 0.91);
          colAttr.needsUpdate = true;
          p.dirtyReset = false;
        }
        continue;
      }

      p.dirtyReset = true;
      const wp = p.worldPos;
      for (let i = 0; i < p.nVerts; i++) {
        const vx = wp[i * 3];
        const vy = wp[i * 3 + 1];
        const vz = wp[i * 3 + 2];
        let best = 0.0;
        for (let k = 0; k < near.length; k++) {
          const d = near[k];
          const dx = vx - d[0];
          const dy = vy - d[1];
          const dz = vz - d[2];
          const dist2 = dx * dx + dy * dy + dz * dz;
          if (dist2 < pad * pad) {
            const val = d[3] * Math.exp(-dist2 * inv2Sig2);
            if (val > best) best = val;
          }
        }
        const [r, g, bl] = heatToRGB(best, threshold);
        colAttr.setXYZ(i, r, g, bl);
      }
      colAttr.needsUpdate = true;
    }
  }, [windowData, threshold, brainOpacity, showSensors, showGroundTruth, showCerebellum, meshLoaded]);

  const setPreset = (name) => {
    const ctx = ctxRef.current;
    if (!ctx) return;
    const [x, y, z] = VIEW_PRESETS[name];
    ctx.camera.position.set(x, y, z);
    ctx.controls.target.set(0, 0, 0);
    ctx.controls.update();
  };

  return (
    <div className="card" style={{ height: "100%", overflow: "hidden" }}>
      <div className="card-header" style={{ padding: compact ? "6px 10px" : "8px 12px" }}>
        <div>
          <div className="card-title" style={{ fontSize: compact ? 12 : undefined }}>
            {title || "3D Cortical Brain Model (FreeSurfer fsaverage · Semi-Transparent)"}
          </div>
          <div className="card-sub" style={{ fontSize: compact ? 10 : undefined }}>
            {subtitle || "Blue dot: Predicted peak · Green ring: Ground truth"}
          </div>
        </div>
        <div style={{ display: "flex", gap: 3, flexWrap: "wrap" }}>
          {Object.keys(VIEW_PRESETS).map((name) => (
            <button key={name} className="btn-chip" onClick={() => setPreset(name)} style={compact ? { padding: "2px 6px", fontSize: 10 } : undefined}>
              {name}
            </button>
          ))}
        </div>
      </div>

      <div
        style={{
          padding: compact ? "4px 10px" : "5px 12px",
          borderBottom: "1px solid #e2e8f0",
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          justifyContent: "space-between",
          gap: compact ? 5 : 8,
          background: "#ffffff",
          flexShrink: 0,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: compact ? 6 : 10 }}>
          <label style={{ fontSize: compact ? 10 : 11, fontWeight: 600, color: "#475569" }}>
            Thr ({Math.round(threshold * 100)}%)
            <input
              type="range"
              min="0.08"
              max="0.75"
              step="0.04"
              value={threshold}
              onChange={(e) => setThreshold(parseFloat(e.target.value))}
              style={{ marginLeft: 4, verticalAlign: "middle", width: compact ? 52 : 70 }}
            />
          </label>
          <label style={{ fontSize: compact ? 10 : 11, fontWeight: 600, color: "#475569" }}>
            Opacity ({Math.round(brainOpacity * 100)}%)
            <input
              type="range"
              min="0.25"
              max="1.0"
              step="0.05"
              value={brainOpacity}
              onChange={(e) => setBrainOpacity(parseFloat(e.target.value))}
              style={{ marginLeft: 4, verticalAlign: "middle", width: compact ? 52 : 70 }}
            />
          </label>
          {!meshLoaded && <span className="badge">Loading...</span>}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <label style={{ fontSize: 11, color: "#475569", display: "flex", alignItems: "center", gap: 3 }}>
            <input type="checkbox" checked={showGroundTruth} onChange={(e) => setShowGroundTruth(e.target.checked)} />
            Pin
          </label>
          <label style={{ fontSize: 11, color: "#475569", display: "flex", alignItems: "center", gap: 3 }}>
            <input type="checkbox" checked={showSensors} onChange={(e) => setShowSensors(e.target.checked)} />
            Sensors
          </label>
          <label style={{ fontSize: 11, color: "#475569", display: "flex", alignItems: "center", gap: 3 }}>
            <input type="checkbox" checked={showCerebellum} onChange={(e) => setShowCerebellum(e.target.checked)} />
            Cereb.
          </label>
        </div>
      </div>

      <div ref={mountRef} style={{ flex: 1, minHeight: 0, position: "relative" }} />
    </div>
  );
}
