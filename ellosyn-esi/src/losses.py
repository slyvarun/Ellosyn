"""
PhysicsInformedESILoss for OmniNet-ESI.
Follows .agent/skills/esi-physics-integrity/SKILL.md:
  - CAR-consistent forward loss: compares H @ (L @ J_hat) vs H @ Y_obs
  - Scale-invariant source amplitude + cosine similarity + spatial energy concentration
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsInformedESILoss(nn.Module):
    def __init__(self, w_amp=1.0, w_cos=1.5, w_spatial=1.5, w_phys=0.5, w_sparse=0.05):
        super().__init__()
        self.w_amp = float(w_amp)
        self.w_cos = float(w_cos)
        self.w_spatial = float(w_spatial)
        self.w_phys = float(w_phys)
        self.w_sparse = float(w_sparse)

    def forward(self, j_hat, j_true, y_obs, L_mat, H_car):
        """
        j_hat:  (B, 2052, T)
        j_true: (B, 2052, T)
        y_obs:  (B, N_ch, T)
        L_mat:  (N_ch, 2052)
        H_car:  (N_ch, N_ch)
        """
        with torch.amp.autocast(device_type=j_hat.device.type, enabled=False):
            j_hat = j_hat.float()
            j_true = j_true.float()
            y_obs = y_obs.float()

            # 1. Scale-normalized source waveform fidelity (avoids zero-collapse & amplitude bias)
            j_scale = torch.sqrt(torch.mean(j_true ** 2, dim=(1, 2), keepdim=True) + 1e-8)
            jh_n = j_hat / j_scale
            jt_n = j_true / j_scale
            loss_amp = F.smooth_l1_loss(jh_n, jt_n)

            # 2. Spatiotemporal cosine similarity loss
            jh_flat = jh_n.reshape(jh_n.shape[0], -1)
            jt_flat = jt_n.reshape(jt_n.shape[0], -1)
            cos_sim = F.cosine_similarity(jh_flat, jt_flat, dim=1, eps=1e-8)
            loss_cos = torch.mean(1.0 - cos_sim)

            # 3. Spatial energy distribution loss (directly sharpens focal patches for GLE/EMD)
            p_hat = torch.sqrt(torch.mean(j_hat ** 2, dim=2) + 1e-8)
            p_true = torch.sqrt(torch.mean(j_true ** 2, dim=2) + 1e-8)
            p_hat_n = p_hat / (p_hat.sum(dim=1, keepdim=True) + 1e-8)
            p_true_n = p_true / (p_true.sum(dim=1, keepdim=True) + 1e-8)
            loss_spatial = F.l1_loss(p_hat_n, p_true_n) * 200.0 + (
                1.0 - F.cosine_similarity(p_hat_n, p_true_n, dim=1, eps=1e-8).mean()
            )

            # 4. Mandatory CAR-centered forward consistency loss: H @ (L @ J_hat) vs H @ Y_obs
            y_car = torch.matmul(H_car, y_obs)
            y_hat_car = torch.matmul(H_car, torch.matmul(L_mat, j_hat))
            y_scale = torch.sqrt(torch.mean(y_car ** 2, dim=(1, 2), keepdim=True) + 1e-8)
            loss_phys = F.smooth_l1_loss(y_hat_car / y_scale, y_car / y_scale)

            # 5. Mild sparsity prior on normalized spatial energy
            loss_sparse = torch.mean(torch.abs(jh_n))

            total = (
                self.w_amp * loss_amp
                + self.w_cos * loss_cos
                + self.w_spatial * loss_spatial
                + self.w_phys * loss_phys
                + self.w_sparse * loss_sparse
            )
            metrics = {
                "total": float(total.detach().item()),
                "amp": float(loss_amp.detach().item()),
                "cos": float(loss_cos.detach().item()),
                "spatial": float(loss_spatial.detach().item()),
                "phys": float(loss_phys.detach().item()),
            }
            return total, metrics
