"""Inference with the twelve-member ASTRANet ensemble.

Six LogWaveConformer and six LogWaveSpectraNetSE checkpoints are loaded from
models/conformer and models/spectranet_se (three random seeds, best-validation
and stochastic-weight-averaged checkpoints):

    from astranet.predict import Ensemble
    ens = Ensemble.from_dir("models")
    out = ens.predict(wavelength, flux, redshift=0.05, phase=None)

Spectra enter in the observed frame (3850-9000 A, 4096 uniform samples). With a
known redshift, the front-end resamples onto its 3072-bin logarithmic rest-frame
grid (2800-9000 A); without a redshift, it processes the observed spectrum directly.
Member logits are averaged before softmax.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import ASTRANet, CLASS_NAMES, SUBTYPE_LIST, parse_opt_float
from .preprocess import preprocess

PARTS = (("conformer", "conformer"), ("spectranet_se", "spectranet_se"))
SEEDS = (42, 123, 7)
TAGS = ("best", "swa")


def _load_member(path: Path, backbone: str, device) -> ASTRANet:
    model = ASTRANet(
        backbone=backbone,
        num_fine=len(CLASS_NAMES),
        num_coarse=3,
        num_subtypes=len(SUBTYPE_LIST),
        emb_dim=256,
        dropout=0.15,
        drop_path=0.12,
        use_mae=(backbone == "conformer"),
    )
    model.load_state_dict(torch.load(str(path), map_location=device, weights_only=False)["model"])
    return model.to(device).eval()


class Ensemble:
    def __init__(self, members, names, device):
        self.members = members
        self.names = names
        self.device = device
        self.parts = PARTS
        self.classes = list(CLASS_NAMES)
        self.subtypes = list(SUBTYPE_LIST)

    @classmethod
    def from_dir(cls, models_dir, device: str | None = None) -> "Ensemble":
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        root = Path(models_dir)
        members, names = [], []
        for sub, backbone in PARTS:
            for seed in SEEDS:
                for tag in TAGS:
                    p = root / sub / f"seed{seed}" / f"checkpoint_{tag}.pt"
                    if not p.exists():
                        raise FileNotFoundError(f"missing checkpoint {p}; run tools/fetch_weights.py")
                    members.append(_load_member(p, backbone, dev))
                    names.append(f"{sub}/seed{seed}/{tag}")
        return cls(members, names, dev)

    @torch.no_grad()
    def features(
        self,
        grid_flux: np.ndarray,
        redshift: float | None = None,
        phase: float | None = None,
        compute_mae: bool = True,
    ) -> dict:
        """Compute ensemble logits, embeddings, and anomaly diagnostics for one 4096-point spectrum."""
        f = torch.as_tensor(np.asarray(grid_flux, dtype=np.float32))
        zv = parse_opt_float(redshift)
        pv = parse_opt_float(phase)
        z = torch.tensor([zv], dtype=torch.float32, device=self.device)
        ph = torch.tensor([pv], dtype=torch.float32, device=self.device)

        xb = f.unsqueeze(0).to(self.device)
        znan = torch.full_like(z, float("nan"))
        outs = [m(xb, ph, z, run_mae=False) for m in self.members]
        outs_noz = [m(xb, ph, znan, run_mae=False) for m in self.members]
        groups = [[o for o, n in zip(outs, self.names) if n.startswith(sub)] for sub, _ in self.parts]
        mean = lambda g, k: torch.stack([o[k][0] for o in g]).mean(0)

        member_logits = torch.stack([o["fine_logits"][0] for o in outs])
        fine_logits = member_logits.mean(0)
        coarse_logits = torch.stack([o["coarse_logits"][0] for o in outs]).mean(0)
        subtype_logits = torch.stack([o["subtype_logits"][0] for o in outs]).mean(0)

        emb = torch.cat([mean(g, "embedding") for g in groups])
        emb_spec = torch.cat([mean(g, "emb_spec") for g in groups])
        proj_fine = torch.cat([F.normalize(mean(g, "proj_fine"), dim=-1) for g in groups])
        proj_sub = torch.cat([F.normalize(mean(g, "proj_sub"), dim=-1) for g in groups])

        if compute_mae:
            mae_list = [m.mae_inpaint_scores(xb, z)[0].float() for m in self.members if m.use_mae]
            mae_scores = torch.stack(mae_list).mean(0).cpu().numpy().astype(np.float32)
        else:
            mae_scores = np.zeros(6, dtype=np.float32)

        z_mus = torch.stack([o["z_mu"][0].float() for o in outs_noz])
        z_sigs = torch.stack([torch.exp(o["z_log_sig"][0].float()) for o in outs_noz])
        z_mu = float(z_mus.mean().item())
        z_sig = float(torch.sqrt((z_sigs ** 2).mean() + z_mus.var(unbiased=False)).item())
        z_epistemic = float(z_mus.std(unbiased=False).item())

        p_all = torch.softmax(member_logits.float(), dim=-1)
        p_bar = p_all.mean(0).clamp_min(1e-12)
        h_bar = -(p_bar * p_bar.log()).sum()
        h_mem = -(p_all.clamp_min(1e-12) * p_all.clamp_min(1e-12).log()).sum(-1).mean()
        bald_mi = float((h_bar - h_mem).item())

        p_c = torch.stack([p_all[i] for i, n in enumerate(self.names) if n.startswith("conformer")]).mean(0).clamp_min(1e-12)
        p_s = torch.stack([p_all[i] for i, n in enumerate(self.names) if n.startswith("spectranet_se")]).mean(0).clamp_min(1e-12)
        pm = (0.5 * (p_c + p_s)).clamp_min(1e-12)
        jsd_bb = float((0.5 * (p_c * (p_c / pm).log()).sum() + 0.5 * (p_s * (p_s / pm).log()).sum()).item())

        return dict(
            member_logits=member_logits.cpu().numpy().astype(np.float32),
            fine_logits=fine_logits.cpu().numpy().astype(np.float32),
            coarse_logits=coarse_logits.cpu().numpy().astype(np.float32),
            subtype_logits=subtype_logits.cpu().numpy().astype(np.float32),
            emb=emb.cpu().numpy().astype(np.float32),
            emb_spec=emb_spec.cpu().numpy().astype(np.float32),
            proj_fine=proj_fine.cpu().numpy().astype(np.float32),
            proj_sub=proj_sub.cpu().numpy().astype(np.float32),
            mae_scores=mae_scores,
            z_mu=np.float32(z_mu),
            z_sig=np.float32(z_sig),
            z_epistemic=np.float32(z_epistemic),
            bald_mi=np.float32(bald_mi),
            jsd_bb=np.float32(jsd_bb),
        )

    def predict_grid(
        self,
        grid_flux: np.ndarray,
        redshift: float | None = None,
        phase: float | None = None,
        return_features: bool = False,
    ) -> dict:
        """Predict from an already-preprocessed 4096-point observed-frame spectrum."""
        ft = self.features(grid_flux, redshift, phase, compute_mae=return_features)
        L = torch.as_tensor(ft["member_logits"])
        p = torch.softmax(L.mean(0), -1).numpy()
        votes = L.argmax(1).numpy()
        top = int(p.argmax())
        z_used = parse_opt_float(redshift)
        ph_used = parse_opt_float(phase)
        psub = torch.softmax(torch.as_tensor(ft["subtype_logits"]), -1).numpy()
        top3 = np.argsort(psub)[::-1][:3]
        out = dict(
            predicted=self.classes[top],
            probability=float(p[top]),
            probabilities={c: float(v) for c, v in zip(self.classes, p)},
            top_subtypes={self.subtypes[i]: float(psub[i]) for i in top3},
            z_pred=float(np.expm1(max(float(ft["z_mu"]), 0.0))),
            member_votes={c: int((votes == i).sum()) for i, c in enumerate(self.classes)},
            member_agreement=float((votes == top).mean()),
            n_members=len(self.members),
            redshift_used=None if not np.isfinite(z_used) else float(z_used),
            phase_used=None if not np.isfinite(ph_used) else float(ph_used),
        )
        if return_features:
            out["_features"] = ft
        return out

    def predict(
        self,
        wavelength,
        flux,
        redshift: float | None = None,
        phase: float | None = None,
        return_features: bool = False,
    ) -> dict:
        grid = preprocess(wavelength, flux)
        out = self.predict_grid(grid, redshift, phase, return_features)
        if return_features:
            out["_grid"] = grid
        return out
