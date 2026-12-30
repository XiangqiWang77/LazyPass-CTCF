"""Sequence probes and compact CNNs used as controls.

The compact paired CNN retains its historical class name. The training
adapter for the published DeepAllele architecture is scripts.ctcf.deepallele.
"""
from __future__ import annotations

import copy
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .constants import BASES, BASE_TO_IDX, RC_SNV_IDX
from .solver import (
    LazyPassModel,
    beta_binomial_depth_weights,
    estimate_beta_binomial_rho,
    refine_head_irls_betabinom,
    refine_head_irls_logistic,
    smoothed_log_ratio,
    solve_weighted_ridge_svd_loocv,
)


class TwoPassLinearProbe:
    """Two-Pass Linear Probe baseline: runs backbone on BOTH x_ref and x_alt.

    Feature modes:
      - "diff": z_alt - z_ref
      - "concat_diff": [z_ref, z_alt - z_ref]  (mathematically spans [z_ref, z_alt, z_alt-z_ref])
      - "concat_diff_12head": 12 substitution heads on [z_ref, z_alt - z_ref] (strongest linear ceiling)
    """

    def __init__(
        self,
        feature_mode: str = "concat_diff",
        weighting: str = "betabinom",
        irls_iters: int = 3,
        task: str = "allelic_counts",
        rho: Optional[float] = None,
        alpha: float = 0.5,
    ):
        self.feature_mode = feature_mode
        self.weighting = weighting
        self.irls_iters = irls_iters
        self.task = task
        self.rho_param = rho
        self.rho_: float = 0.0
        self.alpha = alpha
        self.fit_time_sec_: float = 0.0
        self._w: Optional[np.ndarray] = None
        self._b: float = 0.0
        self._lp_12: Optional[LazyPassModel] = None

    def _build_X(self, Z_ref: np.ndarray, Z_alt: np.ndarray) -> np.ndarray:
        diff = Z_alt - Z_ref
        if self.feature_mode == "diff":
            return diff
        elif self.feature_mode in ("concat_diff", "concat_diff_12head"):
            return np.concatenate([Z_ref, diff], axis=1)
        else:
            raise ValueError(self.feature_mode)

    def fit(
        self,
        Z_ref: np.ndarray,
        Z_alt: np.ndarray,
        snv_idx: Optional[np.ndarray] = None,
        c_ref: Optional[np.ndarray] = None,
        c_alt: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "TwoPassLinearProbe":
        t0 = time.perf_counter()
        X = self._build_X(np.asarray(Z_ref, dtype=np.float64), np.asarray(Z_alt, dtype=np.float64))

        if self.feature_mode == "concat_diff_12head":
            assert snv_idx is not None
            self._lp_12 = LazyPassModel(
                decoupling="block_12",
                weighting=self.weighting,
                rho=self.rho_param,
                alpha=self.alpha,
                irls_iters=self.irls_iters,
                task=self.task,
            ).fit(X, snv_idx, c_ref=c_ref, c_alt=c_alt, y=y, sample_weight=sample_weight)
            self.rho_ = self._lp_12.rho_
            self.fit_time_sec_ = time.perf_counter() - t0
            return self

        if self.task == "allelic_counts":
            assert c_ref is not None and c_alt is not None
            y_target = smoothed_log_ratio(c_ref, c_alt, alpha=self.alpha)
            if self.weighting == "unweighted":
                self.rho_ = 0.0
                omega = np.full(len(y_target), 0.25, dtype=np.float64)
            else:
                self.rho_ = (
                    float(self.rho_param)
                    if self.rho_param is not None
                    else estimate_beta_binomial_rho(c_ref, c_alt)
                )
                omega = beta_binomial_depth_weights(c_ref, c_alt, rho=self.rho_, fisher_scale=0.25)
            res = solve_weighted_ridge_svd_loocv(X, y_target, omega)
            w, b = res.w, res.b
            if self.irls_iters > 0 and self.weighting != "unweighted":
                w, b, _ = refine_head_irls_betabinom(
                    X, c_ref, c_alt, rho=self.rho_, w_init=w, b_init=b, lam=res.lam, n_iters=self.irls_iters
                )
            self._w, self._b = w, b

        elif self.task == "binary":
            assert y is not None
            y_bin = np.asarray(y, dtype=np.float64)
            p_bar = np.clip(float(np.mean(y_bin)), 1e-4, 1.0 - 1e-4)
            eta0 = np.log(p_bar / (1.0 - p_bar))
            y_target = eta0 + (y_bin - p_bar) / (p_bar * (1.0 - p_bar))
            omega = np.full(len(y_bin), p_bar * (1.0 - p_bar), dtype=np.float64)
            res = solve_weighted_ridge_svd_loocv(X, y_target, omega)
            w, b = res.w, res.b
            if self.irls_iters > 0:
                w, b, _ = refine_head_irls_logistic(X, y_bin, w, b, lam=res.lam, n_iters=self.irls_iters)
            self._w, self._b = w, b

        elif self.task == "regression":
            assert y is not None
            y_target = np.asarray(y, dtype=np.float64)
            omega = (
                np.asarray(sample_weight, dtype=np.float64)
                if (sample_weight is not None and self.weighting != "unweighted")
                else np.ones(len(y_target), dtype=np.float64)
            )
            res = solve_weighted_ridge_svd_loocv(X, y_target, omega)
            self._w, self._b = res.w, res.b

        self.fit_time_sec_ = time.perf_counter() - t0
        return self

    def predict(
        self, Z_ref: np.ndarray, Z_alt: np.ndarray, snv_idx: Optional[np.ndarray] = None
    ) -> np.ndarray:
        X = self._build_X(np.asarray(Z_ref, dtype=np.float64), np.asarray(Z_alt, dtype=np.float64))
        if self._lp_12 is not None:
            assert snv_idx is not None
            return self._lp_12.predict(X, snv_idx)
        assert self._w is not None
        return X @ self._w + self._b


# ---------------------------------------------------------------------------
# Compact convolutional baselines
# ---------------------------------------------------------------------------

def one_hot_encode_sequences(sequences: list[str]) -> np.ndarray:
    """Encode list of length-L DNA strings into float32 array of shape (N, 4, L)."""
    N = len(sequences)
    L = len(sequences[0])
    out = np.zeros((N, 4, L), dtype=np.float32)
    lut = np.full(128, -1, dtype=np.int8)
    for idx, ch in enumerate("ACGT"):
        lut[ord(ch)] = idx
        lut[ord(ch.lower())] = idx
    for i, s in enumerate(sequences):
        arr = np.frombuffer(s.encode("ascii"), dtype=np.uint8)
        codes = lut[np.minimum(arr, 127)]
        valid = codes >= 0
        pos = np.where(valid)[0]
        out[i, codes[valid], pos] = 1.0
    return out


class DeepAlleleEncoder(nn.Module):
    """Dilated sequence encoder used for the compact paired and reference CNNs."""

    def __init__(self, in_ch: int = 4, channels: int = 128, n_res_blocks: int = 4, dropout: float = 0.2):
        super().__init__()
        # Multi-scale first-layer motif filters (width 19 captures full CTCF core!)
        self.stem_conv = nn.Conv1d(in_ch, channels, kernel_size=19, padding=9)
        self.stem_bn = nn.BatchNorm1d(channels)

        blocks = []
        for i in range(n_res_blocks):
            dil = 2 ** i
            blocks.append(
                nn.Sequential(
                    nn.Conv1d(channels, channels, kernel_size=7, padding=3 * dil, dilation=dil),
                    nn.BatchNorm1d(channels),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Conv1d(channels, channels, kernel_size=3, padding=1),
                    nn.BatchNorm1d(channels),
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.out_dim = channels * 3  # center_w5 + local_w25 + global_avg

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 4, L)
        h = F.gelu(self.stem_bn(self.stem_conv(x)))
        for blk in self.blocks:
            h = F.gelu(h + blk(h))
        L = h.shape[-1]
        p = L // 2
        center = h[:, :, max(0, p - 5) : min(L, p + 6)].mean(dim=-1)
        local = h[:, :, max(0, p - 25) : min(L, p + 26)].mean(dim=-1)
        glob = h.mean(dim=-1)
        return torch.cat([center, local, glob], dim=-1)


class DeepAlleleSiameseNet(nn.Module):
    """Compact paired CNN with a shared encoder and a contextual contrast.

    The model uses both the difference and mean of the two hidden states.
    """

    def __init__(self, channels: int = 128, n_res_blocks: int = 4, dropout: float = 0.25):
        super().__init__()
        self.encoder = DeepAlleleEncoder(in_ch=4, channels=channels, n_res_blocks=n_res_blocks, dropout=dropout)
        d = self.encoder.out_dim
        self.head = nn.Sequential(
            nn.Linear(2 * d, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )
        # Direct scalar activity difference branch
        self.activity_head = nn.Linear(d, 1)

    def forward_single(self, x_ref: torch.Tensor, x_alt: torch.Tensor) -> torch.Tensor:
        h_ref = self.encoder(x_ref)
        h_alt = self.encoder(x_alt)
        delta_act = self.activity_head(h_alt) - self.activity_head(h_ref)
        pair_feat = torch.cat([h_alt - h_ref, 0.5 * (h_alt + h_ref)], dim=-1)
        return (delta_act + self.head(pair_feat)).squeeze(-1)

    def forward(self, x_ref: torch.Tensor, x_alt: torch.Tensor, rc_avg: bool = False) -> torch.Tensor:
        out = self.forward_single(x_ref, x_alt)
        if rc_avg:
            # RC of (B, 4, L) one-hot is flipping channel dim (A<->T, C<->G) and length dim!
            out_rc = self.forward_single(x_ref.flip(dims=(1, 2)), x_alt.flip(dims=(1, 2)))
            out = 0.5 * (out + out_rc)
        return out


class SimpleRefOnlyCNN(nn.Module):
    """Simple 1-Pass Ref-Only Motif CNN with 12 substitution heads (from-scratch control)."""

    def __init__(self, channels: int = 96, n_res_blocks: int = 3, dropout: float = 0.25):
        super().__init__()
        self.encoder = DeepAlleleEncoder(in_ch=4, channels=channels, n_res_blocks=n_res_blocks, dropout=dropout)
        d = self.encoder.out_dim
        self.head = nn.Sequential(
            nn.Linear(d, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 12),
        )

    def forward(self, x_ref: torch.Tensor, snv_idx: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x_ref)
        logits_12 = self.head(h)  # (B, 12)
        return logits_12.gather(1, snv_idx.unsqueeze(1)).squeeze(1)


def beta_binomial_quasi_nll_loss(
    pred_logit: torch.Tensor,
    c_ref: torch.Tensor,
    c_alt: torch.Tensor,
    rho: float,
) -> torch.Tensor:
    """Binomial log loss weighted by the inverse overdispersion factor."""
    n = c_ref + c_alt
    inv_disp = 1.0 / (1.0 + rho * torch.clamp(n - 1.0, min=0.0))
    log_p = F.logsigmoid(pred_logit)
    log_1mp = F.logsigmoid(-pred_logit)
    nll = -inv_disp * (c_alt * log_p + c_ref * log_1mp)
    return nll.mean()


def train_cnn_baseline(
    model_type: str,
    seqs_ref_tr: list[str],
    seqs_alt_tr: list[str],
    snv_tr: np.ndarray,
    c_ref_tr: np.ndarray,
    c_alt_tr: np.ndarray,
    seqs_ref_val: list[str],
    seqs_alt_val: list[str],
    snv_val: np.ndarray,
    c_ref_val: np.ndarray,
    c_alt_val: np.ndarray,
    seqs_ref_te: list[str],
    seqs_alt_te: list[str],
    snv_te: np.ndarray,
    rho: float,
    device: str = "cuda",
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    patience: int = 6,
    seed: int = 42,
) -> Dict:
    """Fit a compact CNN using dispersion-weighted binomial loss."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()

    x_ref_tr = torch.from_numpy(one_hot_encode_sequences(seqs_ref_tr))
    x_ref_val = torch.from_numpy(one_hot_encode_sequences(seqs_ref_val))
    x_ref_te = torch.from_numpy(one_hot_encode_sequences(seqs_ref_te))

    if model_type == "deepallele":
        x_alt_tr = torch.from_numpy(one_hot_encode_sequences(seqs_alt_tr))
        x_alt_val = torch.from_numpy(one_hot_encode_sequences(seqs_alt_val))
        x_alt_te = torch.from_numpy(one_hot_encode_sequences(seqs_alt_te))
        net = DeepAlleleSiameseNet(channels=128, n_res_blocks=4, dropout=0.25).to(device)
        tr_ds = TensorDataset(
            x_ref_tr, x_alt_tr, torch.from_numpy(c_ref_tr.astype(np.float32)), torch.from_numpy(c_alt_tr.astype(np.float32))
        )
        val_ds = TensorDataset(
            x_ref_val, x_alt_val, torch.from_numpy(c_ref_val.astype(np.float32)), torch.from_numpy(c_alt_val.astype(np.float32))
        )
    elif model_type == "ref_cnn":
        net = SimpleRefOnlyCNN(channels=96, n_res_blocks=3, dropout=0.25).to(device)
        tr_ds = TensorDataset(
            x_ref_tr,
            torch.from_numpy(snv_tr.astype(np.int64)),
            torch.from_numpy(c_ref_tr.astype(np.float32)),
            torch.from_numpy(c_alt_tr.astype(np.float32)),
        )
        val_ds = TensorDataset(
            x_ref_val,
            torch.from_numpy(snv_val.astype(np.int64)),
            torch.from_numpy(c_ref_val.astype(np.float32)),
            torch.from_numpy(c_alt_val.astype(np.float32)),
        )
    else:
        raise ValueError(model_type)

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(net.state_dict())
    no_imp = 0
    rc_snv_t = torch.from_numpy(RC_SNV_IDX).to(device)

    for ep in range(epochs):
        net.train()
        for batch in tr_loader:
            opt.zero_grad(set_to_none=True)
            if model_type == "deepallele":
                xr, xa, cr, ca = [b.to(device) for b in batch]
                # Reverse-complement half the batches in expectation.
                if torch.rand(1).item() < 0.5:
                    xr = xr.flip(dims=(1, 2))
                    xa = xa.flip(dims=(1, 2))
                pred = net(xr, xa)
            else:
                xr, si, cr, ca = [b.to(device) for b in batch]
                if torch.rand(1).item() < 0.5:
                    xr = xr.flip(dims=(1, 2))
                    si = rc_snv_t[si]
                pred = net(xr, si)
            loss = beta_binomial_quasi_nll_loss(pred, cr, ca, rho=rho)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

        # Validation
        net.eval()
        val_losses = []
        with torch.inference_mode():
            for batch in val_loader:
                if model_type == "deepallele":
                    xr, xa, cr, ca = [b.to(device) for b in batch]
                    pred = net(xr, xa, rc_avg=True)
                else:
                    xr, si, cr, ca = [b.to(device) for b in batch]
                    pred = 0.5 * (net(xr, si) + net(xr.flip(dims=(1, 2)), rc_snv_t[si]))
                val_losses.append(float(beta_binomial_quasi_nll_loss(pred, cr, ca, rho=rho).item()) * len(cr))
        val_loss = sum(val_losses) / len(c_ref_val)
        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = copy.deepcopy(net.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    train_time = time.perf_counter() - t0
    net.load_state_dict(best_state)
    net.eval()

    # Timed test inference
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t_inf0 = time.perf_counter()
    preds_te = []
    with torch.inference_mode():
        for start in range(0, len(seqs_ref_te), 256):
            end = min(len(seqs_ref_te), start + 256)
            xr = x_ref_te[start:end].to(device)
            if model_type == "deepallele":
                xa = x_alt_te[start:end].to(device)
                p = net(xr, xa, rc_avg=True)
            else:
                si = torch.from_numpy(snv_te[start:end].astype(np.int64)).to(device)
                p = 0.5 * (net(xr, si) + net(xr.flip(dims=(1, 2)), rc_snv_t[si]))
            preds_te.append(p.cpu().numpy())
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    inf_time = time.perf_counter() - t_inf0

    return {
        "pred_test": np.concatenate(preds_te),
        "train_time_sec": train_time,
        "infer_time_sec": inf_time,
        "infer_throughput_vps": len(seqs_ref_te) / max(inf_time, 1e-6),
        "best_val_loss": best_val_loss,
        "n_params": sum(p.numel() for p in net.parameters()),
    }
