"""ASTRANet: Log-wavelength multi-scale spectral classifiers with auxiliary anomaly tasks.

Architecture overview:
1. LogWaveFrontEnd: resamples observed-frame spectra (3850-9000 A, 4096 samples) onto a unified
   3072-bin logarithmic wavelength grid (2800-9000 A, ~115 km/s/bin) with six physical channels
   (normalized flux, continuum, broad features, narrow features, velocity derivative, validity mask).
2. Dual backbones (GroupNorm/LayerNorm only, invariant to batch statistics):
   - LogWaveConformer: multi-scale ConvNeXt-SE downsampler (3072 -> 48 tokens), two mask-aware
     pre-norm transformer layers with relative positional convolutions and redshift-gated positional
     encodings, and a two-layer masked spectral autoencoder (MAE) decoder.
   - LogWaveSpectraNetSE: five-stage multi-scale parallel convolutional residual backbone with
     blended average-and-max pooling, squeeze-and-excitation blocks, and mask-aware attention pooling.
3. Hierarchical and auxiliary heads:
   - Three coarse superclasses, seven fine classes, and 19 spectroscopic subtypes with contrastive
     projections.
   - Pre-metadata heteroscedastic Gaussian redshift head evaluated on observer-frame inputs.
   - Deterministic four-pass masked spectral inpainting residuals (Conformer).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASS_NAMES = ["Ia", "Ibc", "SLSN", "II", "AGN", "CV", "TDE"]
COARSE_NAMES = ["Thermonuclear", "Core-Collapse", "Non-SN"]
FINE_TO_COARSE = [0, 1, 1, 1, 2, 2, 2]
SUBTYPE_LIST = [
    "Ia_main", "Ia-91T", "Ia-pec", "Ia-91bg", "Ia-03fg", "Ia-CSM",
    "Ic", "Ib", "Ic-BL", "Ibn", "Ib/c", "Icn",
    "SLSN", "II_main", "IIn", "IIb",
    "AGN", "CV", "TDE",
]
SUBTYPE_TO_IDX = {s: i for i, s in enumerate(SUBTYPE_LIST)}


def map_subtype(raw_cls: str, parent_cls: str) -> int:
    """Map a raw spectroscopic label and 7-class parent label to one of 19 subtypes."""
    raw = str(raw_cls)
    if raw in ("Ia", "Ia-norm", "Ia-02cx", "Ia-99aa"):
        return SUBTYPE_TO_IDX["Ia_main"]
    if raw in ("Ia-91T", "Ia-pec", "Ia-91bg", "Ia-03fg", "Ia-CSM"):
        return SUBTYPE_TO_IDX[raw]
    if raw in ("Ic", "Ib", "Ic-BL", "Ibn", "Ib/c", "Icn"):
        return SUBTYPE_TO_IDX[raw]
    if raw == "Ib-pec":
        return SUBTYPE_TO_IDX["Ib"]
    if parent_cls == "SLSN":
        return SUBTYPE_TO_IDX["SLSN"]
    if raw in ("IIn", "IIb"):
        return SUBTYPE_TO_IDX[raw]
    if parent_cls == "II":
        return SUBTYPE_TO_IDX["II_main"]
    if parent_cls in ("AGN", "CV", "TDE"):
        return SUBTYPE_TO_IDX[parent_cls]
    return SUBTYPE_TO_IDX["Ia_main"]


def parse_opt_float(val) -> float:
    """Safely parse optional float without treating 0.0 as missing."""
    if val is None:
        return float("nan")
    try:
        v = float(val)
        return v if math.isfinite(v) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _gaussian_kernel_1d(sigma: float, radius: int) -> torch.Tensor:
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    k = k / k.sum()
    return k.view(1, 1, -1)


class LogWaveFrontEnd(nn.Module):
    """Differentiable GPU front-end mapping observer-frame linear flux (3850-9000 A, 4096 pix)
    onto a unified 3072-point log-wavelength grid (2800-9000 A) with 6 physical channels."""

    def __init__(
        self,
        in_len: int = 4096,
        wl_in_min: float = 3850.0,
        wl_in_max: float = 9000.0,
        log_len: int = 3072,
        wl_log_min: float = 2800.0,
        wl_log_max: float = 9000.0,
    ):
        super().__init__()
        self.in_len = in_len
        self.wl_in_min = wl_in_min
        self.wl_in_max = wl_in_max
        self.in_step = (wl_in_max - wl_in_min) / (in_len - 1)
        self.log_len = log_len

        grid_log = torch.exp(torch.linspace(math.log(wl_log_min), math.log(wl_log_max), log_len))
        self.register_buffer("grid_log", grid_log, persistent=False)

        # Boundary-normalized multi-scale Gaussian kernels (scaled for 3072 pix over 2800-9000 A, ~115 km/s/pix)
        # sigma=60 log-pix (~6,900 km/s) for continuum; sigma=9 (~1,035 km/s) for broad vs narrow
        self.r_wide = 180
        self.r_med = 27
        self.register_buffer("k_wide", _gaussian_kernel_1d(60.0, self.r_wide), persistent=False)
        self.register_buffer("k_med", _gaussian_kernel_1d(9.0, self.r_med), persistent=False)
        self.register_buffer("k_diff", torch.tensor([[[-0.5, 0.0, 0.5]]], dtype=torch.float32), persistent=False)

    def _norm_smooth(self, x: torch.Tensor, mask: torch.Tensor, kernel: torch.Tensor, pad: int) -> torch.Tensor:
        k = kernel.to(dtype=x.dtype)
        num = F.conv1d((x * mask)[:, None, :], k, padding=pad)[:, 0]
        den = F.conv1d(mask[:, None, :], k, padding=pad)[:, 0].clamp_min(1e-4)
        return (num / den) * mask

    def forward(
        self,
        flux: torch.Tensor,
        z: torch.Tensor | None = None,
        log_shift: torch.Tensor | None = None,
    ):
        """
        Args:
            flux: (B, 4096) or (B, 1, 4096) raw observed-frame flux
            z: (B,) redshift (NaN if missing/dropped)
            log_shift: (B,) optional training-time log-wavelength shift for unknown-z samples
        Returns:
            x6: (B, 6, 3072) physical spectral tensor
            valid_f: (B, 3072) float validity mask in {0, 1}
        """
        if flux.ndim == 3:
            flux = flux[:, 0]
        B, L_in = flux.shape
        device = flux.device
        dtype = flux.dtype

        if z is None:
            has_z = torch.zeros(B, dtype=torch.bool, device=device)
            z_safe = torch.zeros(B, dtype=torch.float32, device=device)
        else:
            has_z = torch.isfinite(z) & (z > -0.05) & (z < 4.0)
            z_safe = torch.where(has_z, z.float(), torch.zeros_like(z, dtype=torch.float32))

        if log_shift is None:
            shift_scale = torch.ones(B, dtype=torch.float32, device=device)
        else:
            shift_scale = torch.exp(log_shift.float())

        scale = torch.where(has_z, 1.0 + z_safe, shift_scale)
        wl_obs = self.grid_log[None, :] * scale[:, None]  # (B, 3072)
        valid = (wl_obs >= self.wl_in_min) & (wl_obs <= self.wl_in_max)

        # Fallback to observer frame if coverage is too tiny (< 128 valid pixels)
        too_small = valid.sum(dim=1) < 128
        if bool(too_small.any()):
            scale = torch.where(too_small, torch.ones_like(scale), scale)
            wl_obs = self.grid_log[None, :] * scale[:, None]
            valid = (wl_obs >= self.wl_in_min) & (wl_obs <= self.wl_in_max)

        # Linear interpolation on observed grid
        pos = ((wl_obs - self.wl_in_min) / self.in_step).clamp(0.0, L_in - 1.0)
        i0 = pos.floor().long().clamp(max=L_in - 2)
        w = (pos - i0.float()).to(dtype)
        f_int = flux.gather(1, i0) * (1.0 - w) + flux.gather(1, i0 + 1) * w

        # Valid-only robust scaling via fast masked sort (10x faster than nanquantile on GPU)
        f32 = f_int.float()
        f_fill = f32.masked_fill(~valid, 1e9)
        s_val, _ = torch.sort(f_fill, dim=1)
        nv = valid.sum(dim=1).clamp_min(1)
        i05 = (0.05 * (nv - 1).float()).long().unsqueeze(1)
        i50 = (0.50 * (nv - 1).float()).long().unsqueeze(1)
        i95 = (0.95 * (nv - 1).float()).long().unsqueeze(1)
        q05 = s_val.gather(1, i05).squeeze(1)
        q50 = s_val.gather(1, i50).squeeze(1)
        q95 = s_val.gather(1, i95).squeeze(1)
        has_any = valid.any(dim=1)
        q05 = torch.where(has_any, q05, torch.zeros_like(q05))
        q50 = torch.where(has_any, q50, torch.zeros_like(q50))
        q95 = torch.where(has_any, q95, torch.ones_like(q95))
        denom = (q95 - q05).clamp_min(1e-5)

        valid_f = valid.float()
        f_norm = ((f32 - q50[:, None]) / denom[:, None]).clamp(-6.0, 6.0) * valid_f
        f_norm = torch.nan_to_num(f_norm, nan=0.0)

        # Boundary-normalized multi-scale decomposition
        cont = self._norm_smooth(f_norm, valid_f, self.k_wide, self.r_wide)
        med = self._norm_smooth(f_norm, valid_f, self.k_med, self.r_med)
        line_broad = (med - cont) * valid_f
        line_narrow = (f_norm - med) * valid_f
        d1 = (F.conv1d(med[:, None, :], self.k_diff, padding=1)[:, 0] * 5.0).clamp(-6.0, 6.0) * valid_f

        x6 = torch.stack([f_norm, cont, line_broad, line_narrow, d1, valid_f], dim=1)
        return x6.to(dtype), valid_f


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0.0:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.bernoulli(torch.full(shape, keep, device=x.device, dtype=x.dtype))
        return x * mask / keep


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation channel attention."""
    def __init__(self, c: int, reduction: int = 4):
        super().__init__()
        mid = max(16, c // reduction)
        self.fc = nn.Sequential(
            nn.Linear(c, mid),
            nn.GELU(),
            nn.Linear(mid, c),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x.mean(dim=-1)).unsqueeze(-1)
        return x * w


class ConvGNAct(nn.Module):
    def __init__(self, in_c, out_c, k, stride=1, dilation=1, groups_conv=1, dropout=0.0):
        super().__init__()
        pad = (k // 2) * dilation
        self.conv = nn.Conv1d(in_c, out_c, k, stride=stride, padding=pad, dilation=dilation, groups=groups_conv)
        g = min(8, out_c)
        while out_c % g != 0:
            g -= 1
        self.gn = nn.GroupNorm(max(1, g), out_c)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.drop(self.act(self.gn(self.conv(x))))


class ConvNeXtSEBlock1D(nn.Module):
    """1D ConvNeXt residual block with Squeeze-and-Excitation and DropPath (zero BatchNorm)."""
    def __init__(self, c: int, k: int = 7, expand: int = 2, dropout: float = 0.1, drop_path: float = 0.0):
        super().__init__()
        self.dw = nn.Conv1d(c, c, kernel_size=k, padding=k // 2, groups=c)
        self.norm = nn.LayerNorm(c)
        self.pw1 = nn.Linear(c, c * expand)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.pw2 = nn.Linear(c * expand, c)
        self.se = SEBlock1D(c)
        self.gamma = nn.Parameter(torch.full((c,), 0.2))
        self.dp = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x).transpose(1, 2)  # (B, L, C)
        h = self.pw2(self.drop(self.act(self.pw1(self.norm(h)))))
        h = (h * self.gamma).transpose(1, 2)
        h = self.se(h)
        return x + self.dp(h)


class MultiScaleLogStem(nn.Module):
    def __init__(self, in_c: int = 6, out_c: int = 128, kernels=(5, 19, 65), dropout: float = 0.05):
        super().__init__()
        bc = out_c // len(kernels)
        rem = out_c - bc * len(kernels)
        cs = [bc + (1 if i < rem else 0) for i in range(len(kernels))]
        self.branches = nn.ModuleList([ConvGNAct(in_c, c, k, dropout=dropout) for c, k in zip(cs, kernels)])
        self.fuse = ConvGNAct(out_c, out_c, 1, dropout=dropout)

    def forward(self, x):
        return self.fuse(torch.cat([b(x) for b in self.branches], dim=1))


class MaskedMultiHeadAttnPool(nn.Module):
    """Mask-aware multi-head attention pooling + masked mean pooling."""
    def __init__(self, c: int, num_heads: int = 4, dropout: float = 0.05):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = c // num_heads
        assert c % num_heads == 0
        self.scores = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(self.head_dim, max(16, self.head_dim // 2), 1),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(max(16, self.head_dim // 2), 1, 1),
            )
            for _ in range(num_heads)
        ])
        self.out_proj = nn.Linear(c * 2, c)

    def forward(self, x: torch.Tensor, tok_valid: torch.Tensor):
        """
        x: (B, C, L)
        tok_valid: (B, L) bool mask (True = valid)
        """
        B, C, L = x.shape
        # Guarantee at least one valid token per sample
        any_v = tok_valid.any(dim=1, keepdim=True)
        v = torch.where(any_v, tok_valid, torch.ones_like(tok_valid))

        heads = x.view(B, self.num_heads, self.head_dim, L)
        pooled_parts = []
        ents = []
        for h in range(self.num_heads):
            hf = heads[:, h]  # (B, D, L)
            sc = self.scores[h](hf).squeeze(1)  # (B, L)
            sc = sc.masked_fill(~v, -1e4)
            attn = torch.softmax(sc, dim=-1)  # (B, L)
            pooled_parts.append((hf * attn.unsqueeze(1)).sum(dim=-1))
            ent = -(attn * (attn + 1e-8).log()).sum(dim=-1).mean()
            ents.append(ent)
        attn_pool = torch.cat(pooled_parts, dim=-1)  # (B, C)

        vf = v.float().unsqueeze(1)  # (B, 1, L)
        mean_pool = (x * vf).sum(dim=-1) / vf.sum(dim=-1).clamp_min(1.0)
        out = self.out_proj(torch.cat([attn_pool, mean_pool], dim=-1))
        return out, torch.stack(ents).mean()


class MetaEncoder(nn.Module):
    """Smooth, non-saturating metadata encoder for phase & redshift with explicit validity masks."""
    def __init__(self, hidden: int = 128, out_dim: int = 64):
        super().__init__()
        in_dim = 14  # 7 values + 7 masks
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, out_dim),
            nn.LayerNorm(out_dim),
        )
        self.res = nn.Linear(in_dim, out_dim)

    def forward(self, phase: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        ph_ok = torch.isfinite(phase).float()
        ph_raw = torch.nan_to_num(phase, nan=0.0).clamp(-1000.0, 1000.0)
        ph_asinh = torch.asinh(ph_raw / 20.0) / 4.0  # bounded ~ [-1.15, 1.15]
        ph_ang = (ph_raw.clamp(-180.0, 180.0)) / 30.0

        z_ok = torch.isfinite(z).float()
        z_raw = torch.nan_to_num(z, nan=0.0).clamp(-0.05, 4.0)
        z_log = torch.log1p(z_raw.clamp_min(0.0))
        z_tanh = torch.tanh(z_raw * 5.0)

        v7 = torch.stack([
            ph_asinh, torch.sin(ph_ang) * ph_ok, torch.cos(ph_ang) * ph_ok,
            ph_ok, z_log, z_tanh, z_ok,
        ], dim=-1)
        m7 = torch.stack([ph_ok, ph_ok, ph_ok, ph_ok, z_ok, z_ok, z_ok], dim=-1)
        inp = torch.cat([v7, m7], dim=-1)
        return self.net(inp) + self.res(inp)


class ResidualFiLM(nn.Module):
    def __init__(self, cond_dim: int, feat_dim: int):
        super().__init__()
        self.gamma = nn.Linear(cond_dim, feat_dim)
        self.beta = nn.Linear(cond_dim, feat_dim)
        nn.init.zeros_(self.gamma.weight); nn.init.zeros_(self.gamma.bias)
        nn.init.zeros_(self.beta.weight); nn.init.zeros_(self.beta.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            return x * (1.0 + self.gamma(cond).unsqueeze(-1)) + self.beta(cond).unsqueeze(-1)
        return x * (1.0 + self.gamma(cond)) + self.beta(cond)


class SpectraBlockSE(nn.Module):
    """Multi-scale parallel conv block with residual skip + SE + DropPath."""
    def __init__(self, in_c: int, out_c: int, kernel_sizes, do_pool: bool, dropout: float = 0.1, drop_path: float = 0.0):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(in_c, out_c, kernel_size=k, padding=k // 2) for k in kernel_sizes
        ])
        cat_c = out_c * len(kernel_sizes)
        self.norm = nn.LayerNorm(cat_c)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Conv1d(cat_c, out_c, kernel_size=1)
        self.se = SEBlock1D(out_c)
        self.skip = nn.Conv1d(in_c, out_c, kernel_size=1) if in_c != out_c else nn.Identity()
        self.dp = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.do_pool = do_pool
        self.pool = nn.AvgPool1d(4) if do_pool else nn.Identity()
        self.maxpool = nn.MaxPool1d(4) if do_pool else nn.Identity()
        self.pool_fuse = nn.Conv1d(out_c * 2, out_c, 1) if do_pool else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([c(x) for c in self.convs], dim=1)
        h = F.gelu(self.norm(h.transpose(1, 2)).transpose(1, 2))
        h = self.se(self.proj(self.drop(h)))
        y = self.skip(x) + self.dp(h)
        if self.do_pool:
            # Blend avg+max pooling to preserve both continuum and sharp narrow emission lines!
            y = self.pool_fuse(torch.cat([self.pool(y), self.maxpool(y)], dim=1))
        return y


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class ASTRANet(nn.Module):
    """Unified ASTRANet model supporting 'conformer' (ConvNeXt-SE + Transformer + MAE)
    and 'spectranet_se' (Wide Multi-Scale Residual SpectraNet-SE) backbones."""

    def __init__(
        self,
        backbone: str = "conformer",
        num_fine: int = 7,
        num_coarse: int = 3,
        num_subtypes: int = 19,
        emb_dim: int = 256,
        dropout: float = 0.15,
        drop_path: float = 0.12,
        use_mae: bool = True,
    ):
        super().__init__()
        self.backbone_name = backbone
        self.emb_dim = emb_dim
        self.num_fine = num_fine
        self.num_coarse = num_coarse
        self.num_subtypes = num_subtypes
        self.use_mae = use_mae and (backbone == "conformer")

        self.frontend = LogWaveFrontEnd()
        self.meta_enc = MetaEncoder(hidden=128, out_dim=64)

        if backbone == "conformer":
            self.stem = MultiScaleLogStem(in_c=6, out_c=128, kernels=(5, 29, 151), dropout=0.05)
            # 4 downsampling stages: 3072 -> 768 -> 192 -> 96 -> 48 tokens (64 pix/token)
            stage_specs = [(128, 160, 4, 11), (160, 224, 4, 11), (224, 256, 2, 9), (256, emb_dim, 2, 7)]
            stages = []
            dp_idx = 0
            total_blocks = len(stage_specs) * 2
            for in_c, out_c, st_stride, kk in stage_specs:
                down = ConvGNAct(in_c, out_c, k=st_stride * 2 + 1, stride=st_stride, dropout=dropout * 0.5)
                b1 = ConvNeXtSEBlock1D(out_c, k=kk, dropout=dropout, drop_path=drop_path * dp_idx / max(1, total_blocks - 1))
                dp_idx += 1
                b2 = ConvNeXtSEBlock1D(out_c, k=kk, dropout=dropout, drop_path=drop_path * dp_idx / max(1, total_blocks - 1))
                dp_idx += 1
                stages.append(nn.Sequential(down, b1, b2))
            self.stages = nn.ModuleList(stages)
            self.n_tokens = 48
            self.patch_size = 64
            self.mae_bins = 16  # 64 pix pooled x4 -> 16 target bins per token
            # Relative depthwise conv pos encoding (shift-equivariant for unknown-z!) + z-gated absolute rest pos_emb
            self.rel_pos = nn.Conv1d(emb_dim, emb_dim, kernel_size=7, padding=3, groups=emb_dim)
            self.pos_emb = nn.Parameter(torch.randn(1, self.n_tokens, emb_dim) * 0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=emb_dim, nhead=8, dim_feedforward=emb_dim * 3,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
            self.post_tf_norm = nn.LayerNorm(emb_dim)

            if self.use_mae:
                self.mask_token = nn.Parameter(torch.randn(1, 1, emb_dim) * 0.02)
                dec_dim = 192
                self.mae_proj_in = nn.Linear(emb_dim, dec_dim)
                self.mae_pos = nn.Parameter(torch.randn(1, self.n_tokens, dec_dim) * 0.02)
                dec_layer = nn.TransformerEncoderLayer(
                    d_model=dec_dim, nhead=6, dim_feedforward=dec_dim * 2,
                    dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
                )
                self.mae_decoder = nn.TransformerEncoder(dec_layer, num_layers=2, enable_nested_tensor=False)
                self.mae_norm = nn.LayerNorm(dec_dim)
                # Predict 16 pooled bins of f_norm + 16 pooled bins of line_narrow = 32 values per token
                self.mae_head = nn.Linear(dec_dim, self.mae_bins * 2)

        elif backbone == "spectranet_se":
            # 5-stage full-RF LogWave-SpectraNet-SE: 3072 -> 768 -> 192 -> 48 -> 12 tokens
            specs = [
                (6,   64,  (3, 41, 511), True),
                (64,  128, (3, 21, 191), True),
                (128, 256, (3, 15, 63),  True),
                (256, 384, (3, 11, 31),  True),
                (384, 512, (3, 7,  15),  False),
            ]
            blocks = []
            for i, (ic, oc, ks, pool) in enumerate(specs):
                blocks.append(SpectraBlockSE(ic, oc, ks, do_pool=pool, dropout=dropout, drop_path=drop_path * i / 4.0))
            self.sn_blocks = nn.ModuleList(blocks)
            self.sn_proj = ConvGNAct(512, emb_dim, k=1, dropout=dropout * 0.5)
            self.n_tokens = 12
            self.patch_size = 256
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        self.attn_pool = MaskedMultiHeadAttnPool(emb_dim, num_heads=4, dropout=dropout * 0.3)
        self.spec_norm = nn.LayerNorm(emb_dim)

        # Pre-metadata heteroscedastic redshift head (predicts mu_log1pz, log_sigma)
        self.z_head = nn.Sequential(
            nn.Linear(emb_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 2),
        )

        # FiLM metadata conditioning on pooled embedding
        self.film_emb = ResidualFiLM(cond_dim=64, feat_dim=emb_dim)
        self.final_norm = nn.LayerNorm(emb_dim)
        self.emb_drop = nn.Dropout(0.15)

        # 3-level hierarchical heads
        self.coarse_head = nn.Sequential(
            nn.Linear(emb_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(192, num_coarse),
        )
        self.fine_head = nn.Sequential(
            nn.Linear(emb_dim + num_coarse, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.40),
            nn.Linear(256, num_fine),
        )
        self.subtype_head = nn.Sequential(
            nn.Linear(emb_dim + num_fine, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(256, num_subtypes),
        )

        # Contrastive projections (fine & subtype)
        self.proj_fine = ProjectionHead(emb_dim, 256, 128)
        self.proj_sub = ProjectionHead(emb_dim, 256, 128)

    def _encode_tokens(self, x6: torch.Tensor, valid_f: torch.Tensor, has_z: torch.Tensor):
        if self.backbone_name == "conformer":
            h = self.stem(x6)
            for st in self.stages:
                h = st(h)
            # Translation-equivariant relative positional encoding on log-wavelength tokens
            h = h + self.rel_pos(h)
            # h: (B, emb_dim, 128)
            tok_cov = F.avg_pool1d(valid_f.unsqueeze(1), self.patch_size, self.patch_size).squeeze(1)
            tok_valid = tok_cov > 0.15
            tokens_pre = h.transpose(1, 2)  # (B, 128, emb_dim)
            # Guarantee at least 1 valid token for key_padding_mask safety
            any_v = tok_valid.any(dim=1, keepdim=True)
            tv_safe = torch.where(any_v, tok_valid, torch.ones_like(tok_valid))
            # Gate absolute wavelength pos_emb by has_z so unknown-z stays redshift-equivariant!
            pos = self.pos_emb * has_z.to(tokens_pre.dtype)[:, None, None]
            t = self.transformer(tokens_pre + pos, src_key_padding_mask=~tv_safe)
            t = self.post_tf_norm(t)
            return t.transpose(1, 2), tokens_pre, tok_valid, tok_cov
        else:
            h = x6
            for b in self.sn_blocks:
                h = b(h)
            h = self.sn_proj(h)  # (B, emb_dim, 32)
            tok_cov = F.avg_pool1d(valid_f.unsqueeze(1), self.patch_size, self.patch_size).squeeze(1)
            tok_valid = tok_cov > 0.15
            return h, None, tok_valid, tok_cov

    def _mae_forward(self, tokens_pre: torch.Tensor, tok_valid: torch.Tensor, mask_bool: torch.Tensor, has_z: torch.Tensor):
        """Run Transformer + MAE decoder with mask_bool tokens replaced by learned mask_token."""
        B, T, C = tokens_pre.shape
        x_m = torch.where(mask_bool.unsqueeze(-1), self.mask_token.expand(B, T, C), tokens_pre)
        any_v = tok_valid.any(dim=1, keepdim=True)
        tv_safe = torch.where(any_v, tok_valid, torch.ones_like(tok_valid))
        hz = has_z.to(tokens_pre.dtype)[:, None, None]
        enc = self.post_tf_norm(self.transformer(x_m + self.pos_emb * hz, src_key_padding_mask=~tv_safe))
        dec = self.mae_proj_in(enc) + self.mae_pos * hz
        dec = self.mae_norm(self.mae_decoder(dec, src_key_padding_mask=~tv_safe))
        pred = self.mae_head(dec)  # (B, T, 32) -> [f_norm(16), line_narrow(16)]
        pred_f = pred[:, :, :self.mae_bins].reshape(B, -1)
        pred_n = pred[:, :, self.mae_bins:].reshape(B, -1)
        return pred_f, pred_n

    def _sample_block_mask(self, tok_valid: torch.Tensor, mask_ratio: float = 0.25) -> torch.Tensor:
        """Pure GPU vectorized contiguous 3-token block mask (zero CPU-GPU syncs!)."""
        B, T = tok_valid.shape
        # Each seed impulse expands to 3 contiguous tokens -> p=0.095 gives ~25% masked tokens
        imp = (torch.rand(B, 1, T, device=tok_valid.device) < (mask_ratio / 2.7)).float()
        blk = F.max_pool1d(imp, kernel_size=3, stride=1, padding=1)[:, 0] > 0.5
        return blk & tok_valid

    def forward(
        self,
        flux: torch.Tensor,
        phase: torch.Tensor | None = None,
        z: torch.Tensor | None = None,
        log_shift: torch.Tensor | None = None,
        run_mae: bool = False,
        mix_perm: torch.Tensor | None = None,
        mix_lam: torch.Tensor | None = None,
    ) -> dict:
        B = flux.shape[0]
        device = flux.device
        if phase is None:
            phase = torch.full((B,), float("nan"), device=device)
        if z is None:
            z = torch.full((B,), float("nan"), device=device)

        has_z = torch.isfinite(z) & (z > -0.05) & (z < 4.0)
        x6, valid_f = self.frontend(flux, z=z, log_shift=log_shift)
        meta = self.meta_enc(phase, z)

        # Post-frontend aligned MixUp (in log-wavelength space between same-z-regime pairs!)
        if mix_perm is not None and mix_lam is not None:
            lam_x = mix_lam.to(x6.dtype)[:, None, None]
            lam_v = mix_lam.float()[:, None]
            x6 = lam_x * x6 + (1.0 - lam_x) * x6[mix_perm]
            valid_f = (lam_v * valid_f + (1.0 - lam_v) * valid_f[mix_perm] > 0.2).float()
            meta = mix_lam.to(meta.dtype)[:, None] * meta + (1.0 - mix_lam.to(meta.dtype)[:, None]) * meta[mix_perm]

        feat, tokens_pre, tok_valid, _ = self._encode_tokens(x6, valid_f, has_z)

        emb_spec, attn_ent = self.attn_pool(feat, tok_valid)
        emb_spec = self.spec_norm(emb_spec)

        # Pre-metadata redshift prediction
        z_out = self.z_head(emb_spec)
        z_mu = z_out[:, 0]
        z_log_sig = z_out[:, 1].clamp(-3.0, 1.5)

        # Metadata conditioning
        emb = self.final_norm(self.film_emb(emb_spec, meta))
        emb_d = self.emb_drop(emb)

        coarse_logits = self.coarse_head(emb_d)
        coarse_probs = F.softmax(coarse_logits, dim=-1).detach()
        fine_logits = self.fine_head(torch.cat([emb_d, coarse_probs], dim=-1))
        fine_probs = F.softmax(fine_logits, dim=-1).detach()
        subtype_logits = self.subtype_head(torch.cat([emb_d, fine_probs], dim=-1))

        out = {
            "fine_logits": fine_logits,
            "coarse_logits": coarse_logits,
            "subtype_logits": subtype_logits,
            "embedding": emb,
            "emb_spec": emb_spec,
            "proj_fine": self.proj_fine(emb),
            "proj_sub": self.proj_sub(emb),
            "z_mu": z_mu,
            "z_log_sig": z_log_sig,
            "attn_entropy": attn_ent,
        }

        if run_mae and self.use_mae and tokens_pre is not None and mix_perm is None:
            mask_tok = self._sample_block_mask(tok_valid, mask_ratio=0.25)
            pred_f, pred_n = self._mae_forward(tokens_pre, tok_valid, mask_tok, has_z)
            # Pool ground-truth channels to match mae_bins per token (stride = patch_size // mae_bins = 4)
            st = self.patch_size // self.mae_bins
            gt_f = F.avg_pool1d(x6[:, 0:1].float(), st, st)[:, 0]
            gt_n = F.avg_pool1d(x6[:, 3:4].float(), st, st)[:, 0]
            vf_p = (F.avg_pool1d(valid_f.unsqueeze(1), st, st)[:, 0] > 0.25).float()
            mask_bin = mask_tok.repeat_interleave(self.mae_bins, dim=1).float() * vf_p
            denom = mask_bin.sum().clamp_min(1.0)
            mse_f = (((pred_f - gt_f) ** 2) * mask_bin).sum() / denom
            mse_n = (((pred_n - gt_n) ** 2) * mask_bin).sum() / denom
            out["mae_loss"] = mse_f + 1.5 * mse_n

        return out

    @torch.no_grad()
    def mae_inpaint_scores(self, flux: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        """Deterministic 4-pass non-overlapping 2-token-block masked spectral inpainting AD scores.
        Returns (B, 6): [mse_f_mean, mse_f_p95, mse_f_max, mse_n_mean, mse_n_p95, mse_red_p95]."""
        assert self.use_mae, "MAE inpainting only available on conformer with use_mae=True"
        B = flux.shape[0]
        device = flux.device
        if z is None:
            has_z = torch.zeros(B, dtype=torch.bool, device=device)
        else:
            has_z = torch.isfinite(z) & (z > -0.05) & (z < 4.0)
        x6, valid_f = self.frontend(flux, z=z)
        _, tokens_pre, tok_valid, _ = self._encode_tokens(x6, valid_f, has_z)

        T = self.n_tokens
        P = self.mae_bins
        st = self.patch_size // self.mae_bins
        err_f = torch.zeros(B, T, device=device)
        err_n = torch.zeros(B, T, device=device)
        covered = torch.zeros(B, T, dtype=torch.bool, device=device)

        true_f = F.avg_pool1d(x6[:, 0:1].float(), st, st)[:, 0]
        true_n = F.avg_pool1d(x6[:, 3:4].float(), st, st)[:, 0]
        vf_p = (F.avg_pool1d(valid_f.unsqueeze(1), st, st)[:, 0] > 0.25).float()

        # 4 deterministic passes masking blocks of 2 consecutive tokens every 8 tokens -> 100% coverage!
        for k in range(4):
            m = torch.zeros(T, dtype=torch.bool, device=device)
            for s in range(k * 2, T, 8):
                m[s:min(s + 2, T)] = True
            m_b = m.unsqueeze(0).expand(B, T) & tok_valid
            pred_f, pred_n = self._mae_forward(tokens_pre, tok_valid, m_b, has_z)
            # Per-token masked MSE
            vf_tok = vf_p.view(B, T, P)
            cnt = vf_tok.sum(dim=-1).clamp_min(1.0)
            ef_tok = (((pred_f - true_f) ** 2).view(B, T, P) * vf_tok).sum(dim=-1) / cnt
            en_tok = (((pred_n - true_n) ** 2).view(B, T, P) * vf_tok).sum(dim=-1) / cnt
            err_f = torch.where(m_b, ef_tok, err_f)
            err_n = torch.where(m_b, en_tok, err_n)
            covered |= m_b

        # Token center rest-wavelengths (for red region >= 6500 A covering [Ca II] & Ca II NIR)
        tok_wl = self.frontend.grid_log.view(T, self.patch_size).mean(dim=-1)  # (48,)
        red_tok = (tok_wl >= 6500.0).unsqueeze(0) & covered

        out = torch.zeros(B, 6, device=device)
        for i in range(B):
            c = covered[i]
            if c.sum() < 4:
                continue
            ef_v = err_f[i, c]
            en_v = err_n[i, c]
            out[i, 0] = ef_v.mean()
            out[i, 1] = torch.quantile(ef_v, 0.95)
            out[i, 2] = ef_v.max()
            out[i, 3] = en_v.mean()
            out[i, 4] = torch.quantile(en_v, 0.95)
            rc = red_tok[i]
            if rc.sum() >= 3:
                out[i, 5] = torch.quantile(err_f[i, rc] + 1.5 * err_n[i, rc], 0.90)
            else:
                out[i, 5] = torch.quantile(ef_v + 1.5 * en_v, 0.90)
        return out
