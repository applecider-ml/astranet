"""Training driver for ASTRANet (LogWaveConformer and LogWaveSpectraNetSE).

Trains on object-grouped observed-frame spectra tensors and saves both the best EMA
checkpoint and the stochastic-weight-averaged (SWA) checkpoint per seed.
"""
from __future__ import annotations

import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "4"

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import balanced_accuracy_score, f1_score, accuracy_score

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from astranet.model import ASTRANet

CLASS_NAMES = ["Ia", "Ibc", "SLSN", "II", "AGN", "CV", "TDE"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
FINE_TO_COARSE = torch.tensor([0, 1, 1, 1, 2, 2, 2], dtype=torch.long)  # Thermonuclear / CC / NonSN

SUBTYPE_LIST = [
    "Ia_main", "Ia-91T", "Ia-pec", "Ia-91bg", "Ia-03fg", "Ia-CSM",
    "Ic", "Ib", "Ic-BL", "Ibn", "Ib/c", "Icn",
    "SLSN", "II_main", "IIn", "IIb",
    "AGN", "CV", "TDE",
]
SUBTYPE_TO_IDX = {s: i for i, s in enumerate(SUBTYPE_LIST)}


def map_subtype(raw_cls: str, parent_cls: str) -> int:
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
    """Safely parse optional float without treating 0.0 as NaN (preserving 0.0 as valid)."""
    if val is None:
        return float("nan")
    try:
        v = float(val)
        return v if math.isfinite(v) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class RawFluxAugmentor:
    """Physics-grounded stochastic augmentations on observed-frame 1D flux."""
    def __init__(self):
        self.mask_prob = 0.45
        self.noise_prob = 0.50
        self.warp_prob = 0.40
        self.res_prob = 0.25
        self.scale_prob = 0.35

    def __call__(self, flux: torch.Tensor) -> torch.Tensor:
        f = flux.clone()
        L = f.shape[0]
        if np.random.random() < self.warp_prob:
            knots = 5
            kv = 1.0 + np.random.uniform(-0.05, 0.05, size=knots)
            kp = np.linspace(0, L - 1, knots)
            w = torch.from_numpy(np.interp(np.arange(L), kp, kv).astype(np.float32))
            f = f * w
        if np.random.random() < self.scale_prob:
            f = f * float(np.random.uniform(0.85, 1.15))
        if np.random.random() < self.res_prob:
            # Instrument resolution degradation (simulates LRIS/DBSP -> SEDM smoothing)
            sig = float(np.random.uniform(1.0, 4.0))
            rad = int(math.ceil(3 * sig))
            kx = torch.arange(-rad, rad + 1, dtype=torch.float32)
            k = torch.exp(-0.5 * (kx / sig) ** 2)
            k = (k / k.sum()).view(1, 1, -1)
            f = F.conv1d(f.view(1, 1, -1), k, padding=rad).view(-1)
        if np.random.random() < self.noise_prob:
            std = float(f.std().item())
            if std > 1e-8:
                snr = float(np.random.uniform(8.0, 50.0))
                f = f + torch.randn_like(f) * (std / snr)
        if np.random.random() < self.mask_prob:
            frac = float(np.random.uniform(0.04, 0.25))
            n_reg = int(np.random.randint(1, 4))
            rlen = max(1, int(L * frac / n_reg))
            fill = float(torch.median(f).item())
            for _ in range(n_reg):
                st = int(np.random.randint(0, max(1, L - rlen)))
                f[st:st + rlen] = fill
        return f


class ObsSpectraDataset(Dataset):
    def __init__(self, pt_path: Path, augment: bool = False):
        d = torch.load(pt_path, map_location="cpu", weights_only=False)
        X = d["X"]
        if X.ndim == 3:
            X = X[:, 0]
        self.X = X.float()
        self.meta = d["meta"]
        self.y = torch.tensor([CLASS_TO_IDX[str(v)] for v in d["y"]], dtype=torch.long)
        self.y_sub = torch.tensor(
            [map_subtype(m.get("class", "?"), str(yv)) for m, yv in zip(self.meta, d["y"])],
            dtype=torch.long,
        )
        self.phase = torch.tensor([parse_opt_float(m.get("phase")) for m in self.meta], dtype=torch.float32)
        self.z = torch.tensor([parse_opt_float(m.get("z")) for m in self.meta], dtype=torch.float32)
        self.aug = RawFluxAugmentor() if augment else None

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i: int):
        f = self.X[i]
        if self.aug is not None:
            f = self.aug(f)
        return f, self.phase[i], self.z[i], self.y[i], self.y_sub[i]


class SupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, feat: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        B = feat.shape[0]
        if B < 2:
            return feat.sum() * 0.0
        sim = (feat @ feat.T) / self.temperature
        eye = torch.eye(B, dtype=torch.bool, device=feat.device)
        pos = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
        if pos.sum() == 0:
            return feat.sum() * 0.0
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()
        exp_sim = torch.exp(sim) * (~eye).float()
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)
        n_pos = pos.float().sum(dim=1)
        valid = n_pos > 0
        loss = -(pos.float() * log_prob).sum(dim=1) / n_pos.clamp_min(1.0)
        return loss[valid].mean()


def focal_ls_ce(logits: torch.Tensor, targets: torch.Tensor, gamma=1.0, ls: float = 0.04, reduction: str = "mean") -> torch.Tensor:
    C = logits.size(-1)
    y_oh = F.one_hot(targets, C).float()
    if ls > 0:
        y_oh = y_oh * (1.0 - ls) + ls / C
    log_p = F.log_softmax(logits, dim=-1)
    p = log_p.exp()
    p_t = (p * y_oh).sum(dim=-1)
    ce = -(y_oh * log_p).sum(dim=-1)
    if isinstance(gamma, torch.Tensor):
        g = gamma[targets]
        loss = ((1.0 - p_t).clamp_min(1e-6) ** g) * ce
    elif gamma > 0:
        loss = ((1.0 - p_t).clamp_min(1e-6) ** gamma) * ce
    else:
        loss = ce
    return loss.mean() if reduction == "mean" else loss


def confusion_penalty(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Gentle pairwise penalty suppressing key astrophysical confusions (Ibc->Ia, SLSN->Ibc, TDE->Ia, AGN->Ia)."""
    probs = F.softmax(logits, dim=-1)
    pairs = ((1, 0, 0.4), (2, 1, 0.4), (6, 0, 0.4), (4, 0, 0.3))
    pen = logits.sum() * 0.0
    n_act = 0
    for ti, ci, w in pairs:
        m = targets == ti
        if bool(m.any()):
            pen = pen + w * (probs[m, ci] ** 2).mean()
            n_act += 1
    return pen / max(1, n_act)


class EMAHelper:
    """Safe state_dict EMA (works identically for all non-BN modules)."""
    def __init__(self, model: nn.Module, decay: float = 0.996):
        self.decay = decay
        self.shadow = copy.deepcopy(model.state_dict())

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        for k, v in self.shadow.items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k], alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])

    def copy_to(self, model: nn.Module):
        model.load_state_dict(copy.deepcopy(self.shadow))


@torch.no_grad()
def evaluate_4regimes(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    regimes = {
        "full": (False, False),
        "z_only": (False, True),
        "phase_only": (True, False),
        "spec_only": (True, True),
    }
    res = {}
    max_logit = 0.0
    for rname, (mz, mph) in regimes.items():
        preds, trues = [], []
        for flux, ph, z, y, _ in loader:
            flux = flux.to(device, non_blocking=True)
            ph = ph.to(device, non_blocking=True)
            z = z.to(device, non_blocking=True)
            if mz:
                z = torch.full_like(z, float("nan"))
            if mph:
                ph = torch.full_like(ph, float("nan"))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(flux, ph, z, run_mae=False)
            lg = out["fine_logits"].float()
            max_logit = max(max_logit, float(lg.abs().max().item()))
            preds.append(lg.argmax(dim=-1).cpu().numpy())
            trues.append(y.numpy())
        p = np.concatenate(preds)
        t = np.concatenate(trues)
        per_cls = {CLASS_NAMES[c]: float((p[t == c] == c).mean()) for c in range(len(CLASS_NAMES))}
        res[rname] = {
            "acc": float(accuracy_score(t, p)),
            "macro_recall": float(balanced_accuracy_score(t, p)),
            "macro_f1": float(f1_score(t, p, average="macro")),
            "per_class": per_cls,
        }
    res["max_abs_logit"] = max_logit
    res["robust_recall"] = float(np.mean([res[r]["macro_recall"] for r in regimes]))
    res["robust_f1"] = float(np.mean([res[r]["macro_f1"] for r in regimes]))
    res["select_score"] = 0.5 * res["robust_recall"] + 0.5 * res["robust_f1"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["conformer", "spectranet_se"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=110)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--data-dir", type=str, default="data/object-split")
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    set_seed(args.seed)
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} | cuda_avail={torch.cuda.is_available()} | n_gpu={torch.cuda.device_count()}", flush=True)
    assert torch.cuda.is_available(), "CUDA is not available — refusing to train on CPU!"
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dd = Path(args.data_dir)
    tr_ds = ObsSpectraDataset(dd / "train.pt", augment=True)
    va_ds = ObsSpectraDataset(dd / "val.pt", augment=False)
    te_ds = ObsSpectraDataset(dd / "test.pt", augment=False)

    # Goldilocks power-0.78 balanced sampler (strong minority recall + crisp macro-F1 without 40:1 distortion)
    y_np = tr_ds.y.numpy()
    counts = np.bincount(y_np, minlength=len(CLASS_NAMES)).astype(np.float64)
    w_cls = (counts ** -0.78)
    w_cls /= w_cls.sum()
    w_samp = torch.tensor(w_cls[y_np], dtype=torch.double)
    g_tr = torch.Generator().manual_seed(args.seed)
    sampler = WeightedRandomSampler(w_samp, num_samples=len(w_samp), replacement=True, generator=g_tr)

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

    n_epochs = min(args.epochs, 80)
    model = ASTRANet(
        backbone=args.backbone,
        num_fine=len(CLASS_NAMES),
        num_coarse=3,
        num_subtypes=len(SUBTYPE_LIST),
        emb_dim=256,
        dropout=0.20,
        drop_path=0.12,
        use_mae=(args.backbone == "conformer"),
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Training ASTRANet ({args.backbone}) seed={args.seed} epochs={n_epochs} params={n_params:,} device={device}", flush=True)

    supcon = SupConLoss(temperature=0.07)
    f2c = FINE_TO_COARSE.to(device)
    gamma_fine = torch.tensor([1.5, 2.0, 2.0, 2.0, 2.0, 1.5, 2.2], device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-4)
    warmup = 5

    def lr_fn(ep):
        if ep < warmup:
            return (ep + 1) / warmup
        prog = (ep - warmup) / max(1, n_epochs - warmup)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
    ema = EMAHelper(model, decay=0.996)

    best_score = -1.0
    best_state = None
    best_epoch = 0
    swa_states = []
    history = []
    t_start = time.time()

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        n_steps = 0

        for flux, ph, z_true, y_fine, y_sub in tr_loader:
            flux = flux.to(device, non_blocking=True)
            ph = ph.to(device, non_blocking=True)
            z_true = z_true.to(device, non_blocking=True)
            y_fine = y_fine.to(device, non_blocking=True)
            y_sub = y_sub.to(device, non_blocking=True)
            y_coarse = f2c[y_fine]
            B = flux.shape[0]

            # Exact 4-regime metadata dropout: 35% full, 25% z-only, 15% phase-only, 25% spec-only
            u = torch.rand(B, device=device)
            drop_z = u >= 0.60
            drop_ph = ((u >= 0.35) & (u < 0.60)) | (u >= 0.75)

            z_in = torch.where(drop_z, torch.full_like(z_true, float("nan")), z_true)
            ph_in = torch.where(drop_ph, torch.full_like(ph, float("nan")), ph)

            # Physics-grounded log-redshift augmentation on 20% of observer-frame (z-dropped) samples!
            # Keep 80% at exact log_shift=0 so observer-frame [3850, 9000] support matches test exactly!
            # SIGN CHECK: wl_obs = grid_log * exp(log_shift) -> redshifting right requires log_shift = -delta!
            delta = torch.zeros(B, device=device)
            has_true_z = torch.isfinite(z_true) & (z_true >= 0.0)
            extra_z = drop_z & has_true_z & (z_true > 0.005) & (torch.rand(B, device=device) < 0.20)
            d_cand = torch.empty(B, device=device).uniform_(-0.02, 0.12)
            z_eff_cand = (1.0 + z_true.clamp_min(0.0)) * torch.exp(d_cand) - 1.0
            d_clamped = torch.log((z_eff_cand.clamp(0.002, 0.65) + 1.0) / (1.0 + z_true.clamp_min(0.0)))
            delta = torch.where(extra_z, d_clamped, delta)
            log_shift = -delta
            z_eff_target = (1.0 + z_true.clamp_min(0.0)) * torch.exp(delta) - 1.0

            # Post-frontend aligned MixUp (35% of batches, ONLY pairing same has_z regime so lines stay aligned!)
            use_mix = (np.random.random() < 0.35)
            mix_perm, mix_lam = None, None
            if use_mix:
                has_z_in = torch.isfinite(z_in) & (z_in > -0.05) & (z_in < 4.0)
                mix_perm = torch.arange(B, device=device)
                for reg_flag in (True, False):
                    idx_r = torch.nonzero(has_z_in == reg_flag, as_tuple=False).squeeze(-1)
                    if len(idx_r) > 1:
                        mix_perm[idx_r] = idx_r[torch.randperm(len(idx_r), device=device)]
                lam_np = np.random.beta(0.3, 0.3, size=B).astype(np.float32)
                lam_np = np.maximum(lam_np, 1.0 - lam_np)
                mix_lam = torch.from_numpy(lam_np).to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(
                    flux, ph_in, z_in, log_shift=log_shift,
                    run_mae=(args.backbone == "conformer" and not use_mix),
                    mix_perm=mix_perm, mix_lam=mix_lam,
                )
                if use_mix:
                    l_fine = (mix_lam * focal_ls_ce(out["fine_logits"].float(), y_fine, gamma=gamma_fine, ls=0.04, reduction="none")
                              + (1.0 - mix_lam) * focal_ls_ce(out["fine_logits"].float(), y_fine[mix_perm], gamma=gamma_fine, ls=0.04, reduction="none")).mean()
                    l_coarse = (mix_lam * focal_ls_ce(out["coarse_logits"].float(), y_coarse, gamma=0.0, ls=0.03, reduction="none")
                                + (1.0 - mix_lam) * focal_ls_ce(out["coarse_logits"].float(), y_coarse[mix_perm], gamma=0.0, ls=0.03, reduction="none")).mean()
                    l_sub = (mix_lam * focal_ls_ce(out["subtype_logits"].float(), y_sub, gamma=1.0, ls=0.04, reduction="none")
                             + (1.0 - mix_lam) * focal_ls_ce(out["subtype_logits"].float(), y_sub[mix_perm], gamma=1.0, ls=0.04, reduction="none")).mean()
                    loss = 1.5 * l_fine + 0.3 * l_coarse + 0.45 * l_sub - 0.008 * out["attn_entropy"].float()
                else:
                    l_fine = focal_ls_ce(out["fine_logits"].float(), y_fine, gamma=gamma_fine, ls=0.04)
                    l_coarse = focal_ls_ce(out["coarse_logits"].float(), y_coarse, gamma=0.0, ls=0.03)
                    l_sub = focal_ls_ce(out["subtype_logits"].float(), y_sub, gamma=1.0, ls=0.04)
                    l_cf = supcon(out["proj_fine"].float(), y_fine)
                    l_cs = supcon(out["proj_sub"].float(), y_sub)
                    l_conf = confusion_penalty(out["fine_logits"].float(), y_fine)
                    loss = 1.5 * l_fine + 0.3 * l_coarse + 0.45 * l_sub + 0.03 * l_cf + 0.05 * l_cs + 0.35 * l_conf - 0.008 * out["attn_entropy"].float()

                    if "mae_loss" in out:
                        loss = loss + 0.12 * out["mae_loss"].float()

                    # Auxiliary redshift heteroscedastic Gaussian NLL ONLY on z-dropped samples with finite true z
                    z_mask = drop_z & has_true_z
                    if bool(z_mask.any()):
                        zt_log = torch.log1p(z_eff_target[z_mask].clamp_min(0.0))
                        mu_z = out["z_mu"].float()[z_mask]
                        lsig = out["z_log_sig"].float()[z_mask]
                        inv_var = torch.exp(-2.0 * lsig)
                        err = F.smooth_l1_loss(mu_z, zt_log, beta=0.05, reduction="none")
                        l_z = (inv_var * err + lsig).mean()
                        loss = loss + 0.20 * l_z

            assert torch.isfinite(loss), f"Non-finite loss at epoch {epoch} step {n_steps}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ema.update(model)

            tr_loss_sum += float(loss.item())
            n_steps += 1

        scheduler.step()

        # Evaluate EMA model on validation every 3 epochs (<45), every 2 epochs (>=45), and final epoch
        if (epoch < 45 and epoch % 3 == 0) or (epoch >= 45 and epoch % 2 == 0) or epoch == n_epochs:
            eval_model = copy.deepcopy(model)
            ema.copy_to(eval_model)
            va = evaluate_4regimes(eval_model, va_loader, device)
            assert va["max_abs_logit"] < 150.0, f"Logit explosion detected: {va['max_abs_logit']}"
            sc = va["select_score"]
            star = ""
            if sc > best_score:
                best_score = sc
                best_epoch = epoch
                best_state = copy.deepcopy(eval_model.state_dict())
                torch.save({"epoch": epoch, "model": best_state, "val": va, "args": vars(args)}, out_dir / "checkpoint_best.pt")
                star = " *"
            if epoch >= 48 and epoch % 4 == 0:
                swa_states.append({k: v.detach().cpu().clone() for k, v in eval_model.state_dict().items()})
            history.append({"epoch": epoch, "train_loss": tr_loss_sum / max(1, n_steps), "val": va})
            print(
                f"[{epoch:03d}/{n_epochs}] {time.time()-t0:4.1f}s lr={optimizer.param_groups[0]['lr']:.1e} "
                f"loss={tr_loss_sum/max(1,n_steps):.3f} | "
                f"full={va['full']['acc']:.3f}/{va['full']['macro_recall']:.3f}/{va['full']['macro_f1']:.3f} | "
                f"zonly={va['z_only']['macro_recall']:.3f} noz={va['phase_only']['macro_recall']:.3f} "
                f"spec={va['spec_only']['acc']:.3f}/{va['spec_only']['macro_recall']:.3f} | "
                f"sel={sc:.4f} max|lg|={va['max_abs_logit']:.1f}{star}",
                flush=True,
            )
            del eval_model

    # Build SWA checkpoint from collected EMA snapshots (zero BatchNorm -> exact weight averaging!)
    if swa_states:
        swa_sd = {}
        for k in swa_states[0]:
            if swa_states[0][k].dtype.is_floating_point:
                swa_sd[k] = torch.stack([s[k].float() for s in swa_states], dim=0).mean(0).to(swa_states[0][k].dtype)
            else:
                swa_sd[k] = swa_states[-1][k].clone()
        model.load_state_dict(swa_sd)
        va_swa = evaluate_4regimes(model, va_loader, device)
        te_swa = evaluate_4regimes(model, te_loader, device)
        torch.save({"epoch": n_epochs, "model": copy.deepcopy(model.state_dict()), "val": va_swa, "test": te_swa, "args": vars(args)}, out_dir / "checkpoint_swa.pt")
        print(f"[SWA ({len(swa_states)} ckpts)] TEST full={te_swa['full']['acc']:.4f}/{te_swa['full']['macro_recall']:.4f}/{te_swa['full']['macro_f1']:.4f} | spec={te_swa['spec_only']['acc']:.4f}/{te_swa['spec_only']['macro_recall']:.4f}", flush=True)

    # Final evaluation of best checkpoint on test
    model.load_state_dict(best_state)
    te_best = evaluate_4regimes(model, te_loader, device)
    (out_dir / "test_best.json").write_text(json.dumps(te_best, indent=2))
    (out_dir / "history.json").write_text(json.dumps(history, indent=1))
    print(f"[BEST ep={best_epoch}] TEST full={te_best['full']['acc']:.4f}/{te_best['full']['macro_recall']:.4f}/{te_best['full']['macro_f1']:.4f} | "
          f"zonly={te_best['z_only']['acc']:.4f}/{te_best['z_only']['macro_recall']:.4f} | "
          f"noz={te_best['phase_only']['acc']:.4f}/{te_best['phase_only']['macro_recall']:.4f} | "
          f"spec={te_best['spec_only']['acc']:.4f}/{te_best['spec_only']['macro_recall']:.4f}", flush=True)
    print(f"Per-class full: { {k: round(v, 3) for k, v in te_best['full']['per_class'].items()} }", flush=True)
    print(f"Per-class spec: { {k: round(v, 3) for k, v in te_best['spec_only']['per_class'].items()} }", flush=True)
    print(f"Finished in {(time.time() - t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
