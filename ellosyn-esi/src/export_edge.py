"""
Phase 4 Edge Export & Latency Benchmark for OmniNet-ESI (Ellosyn Omni-1).
  4.1 Exports checkpoints/omninet_final_v3.pt -> exports/omninet_final_v3.onnx and OpenVINO FP16 IR (exports/omninet_fp16.xml).
  4.2 Verifies numerical parity and benchmarks end-to-end single-epoch (1, 128, 100) latency across PyTorch, ONNX Runtime, and OpenVINO.
"""
import argparse
import json
import os
import time
import numpy as np
import onnx
import onnxruntime as ort
import openvino as ov
import torch
import yaml

from eval_omninet import load_omninet
from evaluate import set_seed
from physics_engine import PhysicsEngine, resolve_data_root


def benchmark_fn(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(arr.min()), 3),
    }


def main():
    parser = argparse.ArgumentParser(description="Export OmniNet-ESI to ONNX & OpenVINO FP16 and benchmark latency.")
    parser.add_argument("--config", default="configs/default_config.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--checkpoint", default="checkpoints/omninet_final_v3.pt")
    parser.add_argument("--export-dir", default="exports")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg_path = args.config if os.path.isabs(args.config) else os.path.join(base_dir, args.config)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    ds_root = resolve_data_root(base_dir, cli_root=args.data_root, cfg_root=cfg["dataset"].get("root"))
    ckpt_path = args.checkpoint if os.path.isabs(args.checkpoint) else os.path.join(base_dir, args.checkpoint)
    export_dir = args.export_dir if os.path.isabs(args.export_dir) else os.path.join(base_dir, args.export_dir)
    os.makedirs(export_dir, exist_ok=True)

    eng_v3 = PhysicsEngine(
        os.path.join(ds_root, cfg["dataset"]["v3_realistic"]["dir"]),
        radius_mm=float(cfg["physics"]["graph_radius_mm"]),
    )
    model_cpu, ckpt = load_omninet(ckpt_path, eng_v3, torch.device("cpu"))

    # Sample deterministic input (1, 128, 100) float32
    rng = np.random.RandomState(cfg["seed"])
    x_np = rng.randn(1, int(cfg["dataset"]["n_channels"]), int(cfg["dataset"]["nt"])).astype(np.float32)
    x_np -= x_np.mean(axis=1, keepdims=True)
    x_t = torch.from_numpy(x_np)

    with torch.no_grad():
        y_pt = model_cpu(x_t).numpy()

    # === 4.1 ONNX Export ===
    onnx_path = os.path.join(export_dir, "omninet_final_v3.onnx")
    torch.onnx.export(
        model_cpu,
        x_t,
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["eeg"],
        output_names=["j_hat"],
        dynamo=False,
    )
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    onnx_size_mb = round(os.path.getsize(onnx_path) / (1024 * 1024), 3)
    print(f"Exported ONNX: {onnx_path} ({onnx_size_mb} MB)", flush=True)

    # === 4.1 OpenVINO FP16 IR Export ===
    core = ov.Core()
    ov_model = core.read_model(onnx_path)
    xml_path = os.path.join(export_dir, "omninet_fp16.xml")
    bin_path = os.path.join(export_dir, "omninet_fp16.bin")
    ov.save_model(ov_model, xml_path, compress_to_fp16=True)
    ov_xml_kb = round(os.path.getsize(xml_path) / 1024.0, 2)
    ov_bin_mb = round(os.path.getsize(bin_path) / (1024 * 1024), 3)
    print(f"Exported OpenVINO FP16 IR: {xml_path} ({ov_xml_kb} KB) + .bin ({ov_bin_mb} MB)", flush=True)

    # === 4.2 Numerical Parity & Latency Benchmarks ===
    report = {
        "checkpoint": args.checkpoint,
        "checkpoint_epoch": ckpt.get("epoch"),
        "n_params": sum(p.numel() for p in model_cpu.parameters()),
        "input_shape": list(x_np.shape),
        "exports": {
            "onnx_path": "exports/omninet_final_v3.onnx",
            "onnx_size_mb": onnx_size_mb,
            "openvino_xml_path": "exports/omninet_fp16.xml",
            "openvino_xml_kb": ov_xml_kb,
            "openvino_bin_mb": ov_bin_mb,
        },
        "parity": {},
        "latency": {},
    }

    def record_parity(name, y_out):
        max_abs = float(np.max(np.abs(y_pt - y_out)))
        rel_l2 = float(np.linalg.norm(y_pt - y_out) / max(np.linalg.norm(y_pt), 1e-12))
        cos = float(np.sum(y_pt * y_out) / max(np.linalg.norm(y_pt) * np.linalg.norm(y_out), 1e-12))
        report["parity"][name] = {
            "max_abs_diff": round(max_abs, 6),
            "rel_l2_err": round(rel_l2, 6),
            "cosine_sim": round(cos, 6),
        }

    # PyTorch CPU
    def pt_cpu_fn():
        with torch.no_grad():
            _ = model_cpu(x_t)

    report["latency"]["pytorch_cpu"] = benchmark_fn(pt_cpu_fn)
    print(f"[PyTorch CPU] {report['latency']['pytorch_cpu']}", flush=True)

    # PyTorch CUDA
    if torch.cuda.is_available():
        model_cuda, _ = load_omninet(ckpt_path, eng_v3, torch.device("cuda"))
        x_cuda = x_t.to("cuda")

        def pt_cuda_fn():
            with torch.no_grad():
                _ = model_cuda(x_cuda)
            torch.cuda.synchronize()

        report["latency"]["pytorch_cuda"] = benchmark_fn(pt_cuda_fn)
        print(f"[PyTorch CUDA] {report['latency']['pytorch_cuda']}", flush=True)

    # ONNX Runtime CPU
    ort_sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    y_ort = ort_sess.run(None, {"eeg": x_np})[0]
    record_parity("onnxruntime_cpu", y_ort)
    report["latency"]["onnxruntime_cpu"] = benchmark_fn(lambda: ort_sess.run(None, {"eeg": x_np}))
    print(f"[ORT CPU] {report['latency']['onnxruntime_cpu']} | parity={report['parity']['onnxruntime_cpu']}", flush=True)

    # OpenVINO FP16 IR across available devices
    ov_fp16 = core.read_model(xml_path)
    for dev in core.available_devices:
        full_name = core.get_property(dev, "FULL_DEVICE_NAME")
        cfg_ov = {"PERFORMANCE_HINT": "LATENCY"}
        if dev == "CPU":
            cfg_ov["NUM_STREAMS"] = "1"
        try:
            comp = core.compile_model(ov_fp16, dev, cfg_ov)
            req = comp.create_infer_request()
            res = req.infer({0: x_np})
            y_ov = res[comp.output(0)]
            record_parity(f"openvino_fp16_{dev}", y_ov)
            lat = benchmark_fn(lambda r=req: r.infer({0: x_np}))
            lat["device_name"] = full_name
            report["latency"][f"openvino_fp16_{dev}"] = lat
            print(f"[OpenVINO FP16 {dev} ({full_name})] {lat} | parity={report['parity'][f'openvino_fp16_{dev}']}", flush=True)
        except Exception as e:
            report["latency"][f"openvino_fp16_{dev}"] = {"device_name": full_name, "error": str(e).splitlines()[0]}
            print(f"[OpenVINO FP16 {dev} ({full_name})] SKIPPED: {str(e).splitlines()[0]}", flush=True)

    # Also test raw ONNX on OpenVINO GPU.1 if FP16 IR failed on NVIDIA GPU plugin
    if "GPU.1" in core.available_devices and "error" in report["latency"].get("openvino_fp16_GPU.1", {}):
        try:
            comp_raw = core.compile_model(ov_model, "GPU.1", {"PERFORMANCE_HINT": "LATENCY"})
            req_raw = comp_raw.create_infer_request()
            y_raw = req_raw.infer({0: x_np})[comp_raw.output(0)]
            record_parity("openvino_onnx_GPU.1", y_raw)
            lat_raw = benchmark_fn(lambda: req_raw.infer({0: x_np}))
            lat_raw["device_name"] = core.get_property("GPU.1", "FULL_DEVICE_NAME")
            report["latency"]["openvino_onnx_GPU.1"] = lat_raw
            print(f"[OpenVINO ONNX GPU.1] {lat_raw}", flush=True)
        except Exception as e:
            print(f"[OpenVINO ONNX GPU.1] ERR: {e}", flush=True)

    out_json = os.path.join(base_dir, "results", "latency_benchmark.json")
    with open(out_json, "w", encoding="utf-8") as fj:
        json.dump(report, fj, indent=2)
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
