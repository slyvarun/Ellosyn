"""
OmniNet-ESI: Hybrid Physics-Informed Spatio-Temporal Cortical Graph Network.
Follows .agent/skills/esi-physics-integrity/SKILL.md and esi-benchmark-reporter/SKILL.md:
  1. Computes on-the-fly eLORETA inputs [S_low, S_mid, S_high, S_res] from CAR-centered EEG.
  2. Normalizes inputs per trial by max(|S_mid|) and rescales J_hat back by the exact scalar.
  3. Uses an intra-hemisphere-only cortical geodesic graph (asserted zero LH<->RH edges).
  4. Supports dynamic operator hot-swapping via set_operators() for 64-ch zero-shot ablation.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CorticalGraphBlock(nn.Module):
    """Spatio-temporal residual block over cortical nodes (2052) + temporal features."""

    def __init__(self, channels, graph_rank=24, dilation=1):
        super().__init__()
        self.channels = channels
        # Temporal depthwise + pointwise conv along time axis (per cortical node)
        self.temp_dw = nn.Conv1d(
            channels, channels, kernel_size=5, padding=2 * dilation, dilation=dilation, groups=channels
        )
        self.temp_pw = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm1 = nn.GroupNorm(4, channels)

        # Compact spatial graph propagation + dynamic synchronicity attention
        self.to_graph = nn.Linear(channels, graph_rank)
        self.q_proj = nn.Linear(graph_rank, 16)
        self.k_proj = nn.Linear(graph_rank, 16)
        self.from_graph = nn.Linear(graph_rank * 2, channels)
        self.norm2 = nn.GroupNorm(4, channels)

    def forward(self, x, A_norm):
        """
        x: (B, C, N, T)
        A_norm: (N, N) row-normalized intra-hemisphere cortical adjacency
        """
        B, C, N, T = x.shape

        # 1. Temporal multi-scale residual conv (B*N, C, T)
        xt = x.permute(0, 2, 1, 3).reshape(B * N, C, T)
        ht = self.temp_pw(F.gelu(self.temp_dw(xt)))
        ht = ht.reshape(B, N, C, T).permute(0, 2, 1, 3)
        x = F.gelu(self.norm1(x + ht))

        # 2. Spatial geodesic graph conv + low-rank dynamic synchronicity modulation
        # Pool temporal summary (mean + rms energy) -> (B, N, C)
        z_mean = x.mean(dim=-1)
        z_rms = torch.sqrt(torch.mean(x ** 2, dim=-1) + 1e-8)
        z = (z_mean + z_rms).permute(0, 2, 1)  # (B, N, C) -> wait check permute: (B, C, N) -> (B, N, C)

        g = F.gelu(self.to_graph(z))  # (B, N, R)
        # Geodesic local neighborhood propagation: A_norm (N, N) @ g (B, N, R)
        g_local = torch.matmul(A_norm, g)

        # Dynamic synchronicity modulation via regional/low-rank attention (linear O(N*16))
        q = F.elu(self.q_proj(g)) + 1.0   # (B, N, 16)
        k = F.elu(self.k_proj(g)) + 1.0   # (B, N, 16)
        kv = torch.einsum("bnk,bnr->bkr", k, g)          # (B, 16, R)
        denom = torch.einsum("bnk,bk->bn", q, k.sum(dim=1)).unsqueeze(-1).clamp(min=1e-6)
        g_dyn = torch.einsum("bnk,bkr->bnr", q, kv) / denom

        delta_z = self.from_graph(torch.cat([g_local, g_dyn], dim=-1))  # (B, N, C)
        x = F.gelu(self.norm2(x + delta_z.permute(0, 2, 1).unsqueeze(-1)))
        return x


class OmniNetESI(nn.Module):
    def __init__(self, K_low, K_mid, K_high, L, adj_norm, n_lh=1026, hidden_dim=24):
        super().__init__()
        self.n_src = int(adj_norm.shape[0])
        self.n_lh = int(n_lh)

        # Verify strict zero cross-hemisphere edges before registering
        adj_np = np.asarray(adj_norm, dtype=np.float32)
        assert adj_np.shape == (self.n_src, self.n_src)
        assert np.all(adj_np[: self.n_lh, self.n_lh :] == 0.0), "Cross-hemisphere LH->RH edge detected!"
        assert np.all(adj_np[self.n_lh :, : self.n_lh] == 0.0), "Cross-hemisphere RH->LH edge detected!"

        self.register_buffer("A_norm", torch.from_numpy(adj_np))
        self.set_operators(K_low, K_mid, K_high, L)

        # 4 physics input channels: [S_low, S_mid, S_high, S_res]
        self.stem = nn.Sequential(
            nn.Conv2d(4, hidden_dim, kernel_size=1),
            nn.GroupNorm(4, hidden_dim),
            nn.GELU(),
        )
        self.block1 = CorticalGraphBlock(hidden_dim, graph_rank=24, dilation=1)
        self.block2 = CorticalGraphBlock(hidden_dim, graph_rank=24, dilation=2)
        self.block3 = CorticalGraphBlock(hidden_dim, graph_rank=24, dilation=4)

        # Head outputs spatial focal mask gate + refined current density residual
        self.head_delta = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        self.head_gate = nn.Conv2d(hidden_dim, 1, kernel_size=1)

    def set_operators(self, K_low, K_mid, K_high, L):
        """Hot-swap eLORETA operators & CAR matrix (supports 128-ch and 64-ch ablation)."""
        K_low_t = torch.as_tensor(K_low, dtype=torch.float32)
        K_mid_t = torch.as_tensor(K_mid, dtype=torch.float32)
        K_high_t = torch.as_tensor(K_high, dtype=torch.float32)
        L_t = torch.as_tensor(L, dtype=torch.float32)

        n_ch = int(L_t.shape[0])
        assert K_low_t.shape == (self.n_src, n_ch)
        assert K_mid_t.shape == (self.n_src, n_ch)
        assert K_high_t.shape == (self.n_src, n_ch)

        H_car = torch.eye(n_ch, dtype=torch.float32) - (1.0 / n_ch) * torch.ones((n_ch, n_ch), dtype=torch.float32)

        dev = self.A_norm.device
        self.register_buffer("K_0005", K_low_t.to(dev))
        self.register_buffer("K_005", K_mid_t.to(dev))
        self.register_buffer("K_025", K_high_t.to(dev))
        self.register_buffer("L_mat", L_t.to(dev))
        self.register_buffer("H_car", H_car.to(dev))

    def forward(self, eeg):
        """
        eeg: (B, N_ch, T) raw or preprocessed scalp EEG
        Returns:
          j_hat: (B, 2052, T) predicted cortical dipole currents
        """
        # Keep physics projections and per-trial scale invariance in float32 (safe under AMP fp16)
        with torch.amp.autocast(device_type=eeg.device.type, enabled=False):
            eeg_f32 = eeg.float()
            y_car = torch.matmul(self.H_car, eeg_f32)  # (B, N_ch, T)

            s_low = torch.matmul(self.K_0005, y_car)   # (B, 2052, T)
            s_mid = torch.matmul(self.K_005, y_car)    # (B, 2052, T)
            s_high = torch.matmul(self.K_025, y_car)   # (B, 2052, T)

            y_mid_car = torch.matmul(self.H_car, torch.matmul(self.L_mat, s_mid))
            s_res = torch.matmul(self.K_005, y_car - y_mid_car)  # (B, 2052, T)

            scale = torch.amax(torch.abs(s_mid), dim=(1, 2), keepdim=True).clamp(min=1e-8)  # (B, 1, 1)

            s_low_n = s_low / scale
            s_mid_n = s_mid / scale
            s_high_n = s_high / scale
            s_res_n = s_res / scale
            x = torch.stack([s_low_n, s_mid_n, s_high_n, s_res_n], dim=1)  # (B, 4, 2052, T)

        h = self.stem(x)
        h = self.block1(h, self.A_norm)
        h = self.block2(h, self.A_norm)
        h = self.block3(h, self.A_norm)

        gate = torch.sigmoid(self.head_gate(h)).squeeze(1)     # (B, 2052, T)
        delta = self.head_delta(h).squeeze(1)                  # (B, 2052, T)

        j_norm = gate * s_mid_n + delta.float()
        j_hat = j_norm * scale
        return j_hat
