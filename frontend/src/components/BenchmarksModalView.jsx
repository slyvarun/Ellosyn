import React from "react";

export default function BenchmarksModalView({ benchmarks }) {
  if (!benchmarks) {
    return <div className="card"><div className="card-body">Loading benchmark tables...</div></div>;
  }

  const ieeeRows = benchmarks.ieee_table?.benchmarks || [];
  const omninetAudvis = benchmarks.omninet_audvis?.conditions || {};
  const latency = benchmarks.latency?.latency || {};

  return (
    <div style={{ display: "grid", gridTemplateColumns: "1.35fr 1fr", gap: 10, height: "100%", overflow: "hidden" }}>
      <div className="card" style={{ overflow: "hidden" }}>
        <div className="card-header" style={{ padding: "8px 12px" }}>
          <div>
            <div className="card-title">IEEE Benchmark Table: Classical eLORETA vs OmniNet-ESI (128-Ch)</div>
            <div className="card-sub">
              Checkpoint: epoch {benchmarks.ieee_table?.checkpoint_epoch ?? "—"} · {benchmarks.ieee_table?.n_params ?? "10,466"} params · Exact symmetric GLE & Cortical EMD
            </div>
          </div>
        </div>
        <div className="card-body" style={{ padding: 8, overflow: "hidden" }}>
          <table className="clean-table" style={{ fontSize: 11 }}>
            <thead>
              <tr>
                <th>Suite</th>
                <th>Split</th>
                <th>N</th>
                <th>eLORETA GLE</th>
                <th>OmniNet GLE</th>
                <th>eLORETA EMD</th>
                <th>OmniNet EMD</th>
                <th>OmniNet r</th>
              </tr>
            </thead>
            <tbody>
              {ieeeRows.map((r) => (
                <tr key={`${r.suite}/${r.split}`}>
                  <td><span className="badge">{r.suite}</span></td>
                  <td style={{ fontWeight: 600 }}>{r.split.replace("test/", "").replace(".mat", "")}</td>
                  <td>{r.trials}</td>
                  <td>{r.eloreta_GLE_mm_mean}</td>
                  <td style={{ fontWeight: 700, color: r.omninet_GLE_mm_mean <= r.eloreta_GLE_mm_mean ? "#047857" : "#b45309" }}>
                    {r.omninet_GLE_mm_mean}
                  </td>
                  <td>{r.eloreta_EMD_mm_mean}</td>
                  <td style={{ fontWeight: 700, color: "#047857" }}>{r.omninet_EMD_mm_mean}</td>
                  <td>{r.omninet_Pearson_r_mean}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 10, minHeight: 0, overflow: "hidden" }}>
        <div className="card" style={{ overflow: "hidden" }}>
          <div className="card-header" style={{ padding: "8px 12px" }}>
            <div>
              <div className="card-title">Real Human AudVis N100 (OmniNet-ESI)</div>
              <div className="card-sub">128-Ch & Zero-Shot 64-Ch localization check</div>
            </div>
          </div>
          <div className="card-body" style={{ padding: 8, overflow: "hidden" }}>
            <table className="clean-table" style={{ fontSize: 11 }}>
              <thead>
                <tr>
                  <th>Condition</th>
                  <th>N100 Region</th>
                  <th>Lobe</th>
                  <th>Fwd cos</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(omninetAudvis).map(([k, v]) => (
                  <tr key={k}>
                    <td style={{ fontWeight: 600 }}>{k}</td>
                    <td>{v.n100_peak_aparc}</td>
                    <td><span className="badge badge-blue">{v.n100_peak_lobe}</span></td>
                    <td>{v.fwd_cosine}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card" style={{ overflow: "hidden" }}>
          <div className="card-header" style={{ padding: "8px 12px" }}>
            <div className="card-title">Single-Epoch Latency (1 × 128 × 100)</div>
          </div>
          <div className="card-body" style={{ padding: 8, overflow: "hidden" }}>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6, fontSize: 11 }}>
              {[
                ["OpenVINO ONNX (RTX 3050)", latency.openvino_onnx_GPU_1 || latency["openvino_onnx_GPU.1"]],
                ["PyTorch CUDA (RTX 3050)", latency.pytorch_cuda],
                ["OpenVINO FP16 (CPU)", latency.openvino_fp16_CPU],
                ["ONNX Runtime (CPU)", latency.onnxruntime_cpu],
              ].map(([lbl, item]) => (
                <div key={lbl} className="metric-box" style={{ padding: "5px 8px" }}>
                  <div className="metric-k">{lbl}</div>
                  <div className="metric-v" style={{ fontSize: 13 }}>{item?.mean_ms ? `${item.mean_ms} ms` : "—"}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
