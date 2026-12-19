"""
Phase 2 Training Script for OmniNet-ESI (Ellosyn Omni-1).
Supports:
  --smoke-test       1-batch forward/backward pass verifying zero NaNs, CAR centering, & <4 GB RAM
  --data-root        Path to frozen kaggle_dataset root
  --checkpoint-dir   Directory to save checkpoints
  --epochs-v2        Epochs for Stage 1 (v2/train -> v2/val)
  --epochs-v3        Epochs for Stage 3 realistic hardware adaptation (v3_realistic/train -> val)
  --resume           Optional checkpoint path to resume from
"""
import argparse
import glob
import json
import os
import random
import time
import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader
import yaml

from dataset import ESIDataset
from losses import PhysicsInformedESILoss
from model import OmniNetESI
from physics_engine import PhysicsEngine, resolve_data_root


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_rss_gb():
    proc = psutil.Process(os.getpid())
    return proc.memory_info().rss / (1024 ** 3)


def build_normalized_adjacency(engine):
    """Build row-normalized intra-hemisphere cortical adjacency matrix with self-loops."""
    adj = engine.adj_sparse.toarray().astype(np.float32)
    np.fill_diagonal(adj, 1.0)
    # Enforce zero cross-hemisphere connections
    n_lh = engine.n_lh
    adj[:n_lh, n_lh:] = 0.0
    adj[n_lh:, :n_lh] = 0.0
    row_sum = adj.sum(axis=1, keepdims=True).clip(min=1e-8)
    return adj / row_sum


def build_model_and_loss(engine, device):
    adj_norm = build_normalized_adjacency(engine)
    model = OmniNetESI(
        K_low=engine.operators["K_0005"],
        K_mid=engine.operators["K_005"],
        K_high=engine.operators["K_025"],
        L=engine.L,
        adj_norm=adj_norm,
        n_lh=engine.n_lh,
        hidden_dim=24,
    ).to(device)
    criterion = PhysicsInformedESILoss().to(device)
    return model, criterion


def run_smoke_test(cfg, data_root, device):
    print("[Smoke Test] Initializing PhysicsEngine (v2 & v3_realistic) & OmniNetESI...")
    t0 = time.time()
    v2_dir = os.path.join(data_root, cfg["dataset"]["v2"]["dir"])
    v3_dir = os.path.join(data_root, cfg["dataset"]["v3_realistic"]["dir"])

    eng_v2 = PhysicsEngine(v2_dir, radius_mm=cfg["physics"]["graph_radius_mm"])
    eng_v3 = PhysicsEngine(v3_dir, radius_mm=cfg["physics"]["graph_radius_mm"])

    # Verify CAR behavior on v3_realistic first batch
    v3_train_files = sorted(glob.glob(os.path.join(v3_dir, cfg["dataset"]["v3_realistic"]["train_glob"])))
    ds_v3 = ESIDataset(v3_train_files[:1], split="train", nt=cfg["dataset"]["nt"])
    eeg_v3, _ = ds_v3[0]
    raw_car_res = float(torch.max(torch.abs(eeg_v3.mean(dim=0))))
    car_v3 = torch.matmul(torch.from_numpy(eng_v3.H_car), eeg_v3)
    centered_res = float(torch.max(torch.abs(car_v3.mean(dim=0))))
    assert centered_res < 1e-5, f"CAR centering failed: {centered_res}"
    ds_v3.close()

    # Load 1 training batch from v2/train
    v2_train_files = sorted(glob.glob(os.path.join(v2_dir, cfg["dataset"]["v2"]["train_glob"])))
    ds_v2 = ESIDataset(v2_train_files[:1], split="train", nt=cfg["dataset"]["nt"])
    dl = DataLoader(ds_v2, batch_size=4, shuffle=True, num_workers=0)
    eeg_b, src_b = next(iter(dl))
    eeg_b, src_b = eeg_b.to(device), src_b.to(device)

    model, criterion = build_model_and_loss(eng_v2, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # 1 batch forward + backward pass
    optimizer.zero_grad()
    j_hat = model(eeg_b)
    assert j_hat.shape == src_b.shape, f"Output shape mismatch: {j_hat.shape} vs {src_b.shape}"
    assert torch.isfinite(j_hat).all(), "NaN/Inf detected in forward output!"

    loss, metrics = criterion(j_hat, src_b, eeg_b, model.L_mat, model.H_car)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()

    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"NaN/Inf gradient in {name}!"
    optimizer.step()

    # Measure single-epoch (1, 128, 100) inference time
    model.eval()
    with torch.no_grad():
        x1 = eeg_b[:1]
        t_inf = time.time()
        _ = model(x1)
        inf_ms = (time.time() - t_inf) * 1000.0

    peak_ram_gb = get_rss_gb()
    n_params = sum(p.numel() for p in model.parameters())
    assert peak_ram_gb < 4.0, f"RAM exceeded 4 GB budget: {peak_ram_gb:.3f} GB"

    ds_v2.close()
    print(f"[Smoke Test] PASSED in {time.time() - t0:.2f}s")
    print(f"  Params: {n_params:,} | Batch: {tuple(eeg_b.shape)} -> {tuple(j_hat.shape)}")
    print(f"  Loss metrics: {metrics}")
    print(f"  v3 CAR residual raw={raw_car_res:.3e} -> after H_car={centered_res:.3e}")
    print(f"  Single-epoch forward latency ({device}): {inf_ms:.2f} ms")
    print(f"  Process RSS RAM: {peak_ram_gb:.3f} GB (< 4.0 GB limit)")


def train_stage(model, criterion, optimizer, train_ds, val_ds, epochs, batch_size, grad_accum, use_amp, num_workers, device, ckpt_path, stage_name):
    dl_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
    }
    if num_workers > 0:
        dl_kwargs["persistent_workers"] = True
        dl_kwargs["prefetch_factor"] = 2
    train_loader = DataLoader(train_ds, shuffle=True, **dl_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **dl_kwargs)
    amp_enabled = bool(use_amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_dtype == torch.float16))

    best_val = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        tr_loss = 0.0
        n_tr = 0
        optimizer.zero_grad()
        for step, (eeg_b, src_b) in enumerate(train_loader, start=1):
            eeg_b, src_b = eeg_b.to(device, non_blocking=True), src_b.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                j_hat = model(eeg_b)
                loss, _ = criterion(j_hat, src_b, eeg_b, model.L_mat, model.H_car)
            scaler.scale(loss / grad_accum).backward()
            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            tr_loss += float(loss.item()) * eeg_b.size(0)
            n_tr += eeg_b.size(0)

        model.eval()
        val_loss = 0.0
        n_val = 0
        with torch.no_grad():
            for eeg_b, src_b in val_loader:
                eeg_b, src_b = eeg_b.to(device, non_blocking=True), src_b.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    j_hat = model(eeg_b)
                    loss, _ = criterion(j_hat, src_b, eeg_b, model.L_mat, model.H_car)
                val_loss += float(loss.item()) * eeg_b.size(0)
                n_val += eeg_b.size(0)

        tr_avg = tr_loss / max(n_tr, 1)
        val_avg = val_loss / max(n_val, 1)
        history.append({"epoch": epoch, "train_loss": tr_avg, "val_loss": val_avg})
        print(f"[{stage_name}] Epoch {epoch}/{epochs} | train={tr_avg:.4f} | val={val_avg:.4f} | {time.time()-t_ep:.1f}s", flush=True)

        if val_avg < best_val:
            best_val = val_avg
            os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "val_loss": best_val, "history": history}, ckpt_path)
    return history


def main():
    parser = argparse.ArgumentParser(description="Train OmniNet-ESI (Ellosyn Omni-1).")
    parser.add_argument("--config", default="configs/default_config.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--epochs-v2", type=int, default=25)
    parser.add_argument("--epochs-v3", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg_path = args.config if os.path.isabs(args.config) else os.path.join(base_dir, args.config)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    data_root = resolve_data_root(base_dir, cli_root=args.data_root, cfg_root=cfg["dataset"].get("root"))
    ckpt_dir = args.checkpoint_dir if os.path.isabs(args.checkpoint_dir) else os.path.join(base_dir, args.checkpoint_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    if args.smoke_test:
        run_smoke_test(cfg, data_root, device)
        return

    # Full training stages (Phase 2.2 + 2.4)
    v2_dir = os.path.join(data_root, cfg["dataset"]["v2"]["dir"])
    v3_dir = os.path.join(data_root, cfg["dataset"]["v3_realistic"]["dir"])
    eng_v2 = PhysicsEngine(v2_dir, radius_mm=cfg["physics"]["graph_radius_mm"])
    model, criterion = build_model_and_loss(eng_v2, device)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Resumed weights from {args.resume}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    if args.epochs_v2 > 0:
        tr_v2 = ESIDataset(os.path.join(v2_dir, cfg["dataset"]["v2"]["train_glob"]), split="train", nt=cfg["dataset"]["nt"])
        va_v2 = ESIDataset([os.path.join(v2_dir, cfg["dataset"]["v2"]["val_file"])], split="val", nt=cfg["dataset"]["nt"])
        train_stage(
            model, criterion, optimizer, tr_v2, va_v2,
            args.epochs_v2, args.batch_size, args.grad_accum, args.amp, args.num_workers, device,
            os.path.join(ckpt_dir, "omninet_stage1_v2.pt"), "Stage1-v2",
        )
        tr_v2.close()
        va_v2.close()

    if args.epochs_v3 > 0:
        s1_ckpt_path = os.path.join(ckpt_dir, "omninet_stage1_v2.pt")
        if args.epochs_v2 > 0 and os.path.isfile(s1_ckpt_path):
            ckpt_s1 = torch.load(s1_ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt_s1["model_state_dict"])
            print(f"Loaded best Stage 1 checkpoint ({s1_ckpt_path}, epoch={ckpt_s1.get('epoch')}) for Stage 3.")
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.5, weight_decay=1e-4)
        eng_v3 = PhysicsEngine(v3_dir, radius_mm=cfg["physics"]["graph_radius_mm"])
        model.set_operators(eng_v3.operators["K_0005"], eng_v3.operators["K_005"], eng_v3.operators["K_025"], eng_v3.L)
        tr_v3 = ESIDataset(os.path.join(v3_dir, cfg["dataset"]["v3_realistic"]["train_glob"]), split="train", nt=cfg["dataset"]["nt"])
        va_v3 = ESIDataset([os.path.join(v3_dir, cfg["dataset"]["v3_realistic"]["val_file"])], split="val", nt=cfg["dataset"]["nt"])
        train_stage(
            model, criterion, optimizer, tr_v3, va_v3,
            args.epochs_v3, args.batch_size, args.grad_accum, args.amp, args.num_workers, device,
            os.path.join(ckpt_dir, "omninet_final_v3.pt"), "Stage3-v3",
        )
        tr_v3.close()
        va_v3.close()


if __name__ == "__main__":
    main()
