#!/usr/bin/env python3
"""Evaluate the twelve-member ASTRANet ensemble across all four metadata regimes and extract feature caches.

    python pipelines/extract.py --models-dir models --data-dir data --out-dir cache/astranet

Outputs:
  - <out-dir>/{train,val,test,rare}.npz + {train,val,test,rare}_meta.pkl
  - <out-dir>/svc_{val,test,rare}.npz (service condition: catalogued redshift, phase withheld)
  - <out-dir>/metrics.json (per-spectrum and per-object accuracy, macro recall, and macro F1)
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from astranet.model import CLASS_NAMES, parse_opt_float
from astranet.predict import Ensemble

CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}


def _find_pt(data_dir: Path, split: str) -> Path:
    cands = (
        [data_dir / "rare_unknown.pt", data_dir / "data_rare/rare_unknown.pt"]
        if split == "rare"
        else [data_dir / f"object-split/{split}.pt", data_dir / f"data/{split}.pt", data_dir / f"{split}.pt"]
    )
    for p in cands:
        if p.exists():
            return p
    raise FileNotFoundError(f"cannot locate {split}.pt under {data_dir}")


def load_split(data_dir: Path, split: str):
    raw = torch.load(_find_pt(data_dir, split), map_location="cpu", weights_only=False)
    if split == "rare":
        X = raw["flux"].float()
        meta = [
            dict(
                obj_id=str(raw["obj_id"][i]),
                file_path=str(raw["file_path"][i]),
                class_=str(raw["class"][i]),
                z=raw["z"][i] if "z" in raw else None,
                phase=raw["phase"][i] if "phase" in raw else None,
            )
            for i in range(len(X))
        ]
        for m in meta:
            m["class"] = m.pop("class_")
        y = None
    else:
        X = raw["X"][:, 0].float()
        meta = list(raw["meta"])
        y = np.array([CLASS_TO_IDX[str(v)] for v in raw["y"]], dtype=np.int64)
    phase = torch.tensor([parse_opt_float(m.get("phase")) for m in meta], dtype=torch.float32)
    z = torch.tensor([parse_opt_float(m.get("z")) for m in meta], dtype=torch.float32)
    return X, phase, z, y, meta


@torch.no_grad()
def run_member(model, X, phase, z, device, batch_size=256, mask_z=False, mask_ph=False, want_full=False, want_mae=False):
    N = len(X)
    fine_lg = np.zeros((N, len(CLASS_NAMES)), dtype=np.float32)
    coarse_lg = np.zeros((N, 3), dtype=np.float32)
    sub_lg = np.zeros((N, model.num_subtypes), dtype=np.float32)
    emb = np.zeros((N, model.emb_dim), dtype=np.float32) if want_full else None
    emb_spec = np.zeros((N, model.emb_dim), dtype=np.float32) if want_full else None
    proj_fine = np.zeros((N, 128), dtype=np.float32) if want_full else None
    proj_sub = np.zeros((N, 128), dtype=np.float32) if want_full else None
    mae = np.zeros((N, 6), dtype=np.float32) if (want_mae and model.use_mae) else None
    z_mu = np.zeros(N, dtype=np.float32) if want_full else None
    z_sig = np.zeros(N, dtype=np.float32) if want_full else None

    for i in range(0, N, batch_size):
        xb = X[i:i + batch_size].to(device)
        pb = phase[i:i + batch_size].to(device)
        zb = z[i:i + batch_size].to(device)
        if mask_ph:
            pb = torch.full_like(pb, float("nan"))
        if mask_z:
            zb = torch.full_like(zb, float("nan"))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(xb, pb, zb, run_mae=False)
        fine_lg[i:i + batch_size] = out["fine_logits"].float().cpu().numpy()
        coarse_lg[i:i + batch_size] = out["coarse_logits"].float().cpu().numpy()
        sub_lg[i:i + batch_size] = out["subtype_logits"].float().cpu().numpy()
        if want_full:
            emb[i:i + batch_size] = out["embedding"].float().cpu().numpy()
            emb_spec[i:i + batch_size] = out["emb_spec"].float().cpu().numpy()
            proj_fine[i:i + batch_size] = out["proj_fine"].float().cpu().numpy()
            proj_sub[i:i + batch_size] = out["proj_sub"].float().cpu().numpy()
            znan = torch.full_like(zb, float("nan"))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                oz = model(xb, pb, znan, run_mae=False)
            z_mu[i:i + batch_size] = oz["z_mu"].float().cpu().numpy()
            z_sig[i:i + batch_size] = torch.exp(oz["z_log_sig"].float()).cpu().numpy()
        if mae is not None:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                mae[i:i + batch_size] = model.mae_inpaint_scores(xb, zb).float().cpu().numpy()
    return dict(
        fine_logits=fine_lg, coarse_logits=coarse_lg, subtype_logits=sub_lg,
        emb=emb, emb_spec=emb_spec, proj_fine=proj_fine, proj_sub=proj_sub,
        mae=mae, z_mu=z_mu, z_sig=z_sig,
    )


def aggregate(ens: Ensemble, outs: list[dict], y=None) -> dict:
    fine_all = np.stack([o["fine_logits"] for o in outs], axis=0)
    def bb_cat(key, norm=False):
        parts = []
        for sub, _ in ens.parts:
            arr = np.mean([o[key] for n, o in zip(ens.names, outs) if n.startswith(sub)], axis=0)
            if norm:
                arr = arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
            parts.append(arr)
        return np.concatenate(parts, axis=1).astype(np.float32)

    z_mus = np.stack([o["z_mu"] for o in outs], axis=0)
    z_sigs = np.stack([o["z_sig"] for o in outs], axis=0)
    p_all = softmax(fine_all.astype(np.float64), axis=-1)
    p_bar = p_all.mean(0)
    h_bar = -(p_bar * np.log(np.clip(p_bar, 1e-12, 1.0))).sum(-1)
    h_mem = -(p_all * np.log(np.clip(p_all, 1e-12, 1.0))).sum(-1).mean(0)
    p_c = np.mean([p_all[i] for i, n in enumerate(ens.names) if n.startswith("conformer")], axis=0)
    p_s = np.mean([p_all[i] for i, n in enumerate(ens.names) if n.startswith("spectranet_se")], axis=0)
    pm = 0.5 * (p_c + p_s)
    jsd_bb = (0.5 * (p_c * np.log(np.clip(p_c / np.clip(pm, 1e-12, 1), 1e-12, 1e6))).sum(-1) +
              0.5 * (p_s * np.log(np.clip(p_s / np.clip(pm, 1e-12, 1), 1e-12, 1e6))).sum(-1)).astype(np.float32)
    res = dict(
        emb=bb_cat("emb"),
        emb_spec=bb_cat("emb_spec"),
        proj_fine=bb_cat("proj_fine", norm=True),
        proj_sub=bb_cat("proj_sub", norm=True),
        fine_logits=fine_all.mean(0).astype(np.float32),
        coarse_logits=np.mean([o["coarse_logits"] for o in outs], axis=0).astype(np.float32),
        subtype_logits=np.mean([o["subtype_logits"] for o in outs], axis=0).astype(np.float32),
        mae_scores=np.mean([o["mae"] for o in outs if o["mae"] is not None], axis=0).astype(np.float32),
        z_mu=z_mus.mean(0).astype(np.float32),
        z_sig=np.sqrt((z_sigs ** 2).mean(0) + z_mus.var(0)).astype(np.float32),
        z_epistemic=z_mus.std(0).astype(np.float32),
        bald_mi=(h_bar - h_mem).astype(np.float32),
        jsd_bb=jsd_bb,
    )
    if y is not None:
        res["labels"] = y.astype(np.int64)
    return res


def eval_regime(logits: np.ndarray, y: np.ndarray, ids: np.ndarray) -> dict:
    p = softmax(logits.astype(np.float64), axis=1)
    pred = logits.argmax(1)
    u, inv = np.unique(ids, return_inverse=True)
    oy = np.array([y[inv == i][0] for i in range(len(u))])
    op = np.array([p[inv == i].mean(0).argmax() for i in range(len(u))])
    return dict(
        spec_acc=float(accuracy_score(y, pred)),
        spec_macro_recall=float(balanced_accuracy_score(y, pred)),
        spec_macro_f1=float(f1_score(y, pred, average="macro")),
        obj_acc=float(accuracy_score(oy, op)),
        obj_macro_recall=float(balanced_accuracy_score(oy, op)),
        obj_macro_f1=float(f1_score(oy, op, average="macro")),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="cache/astranet")
    ap.add_argument("--batch-size", type=int, default=256)
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ens = Ensemble.from_dir(a.models_dir)
    data_dir = Path(a.data_dir)

    X_te, ph_te, z_te, y_te, m_te = load_split(data_dir, "test")
    ids_te = np.array([str(m["obj_id"]) for m in m_te])
    metrics = {}
    for name, (mz, mph) in (
        ("z_and_phase", (False, False)),
        ("z_only", (False, True)),
        ("phase_only", (True, False)),
        ("spectrum_only", (True, True)),
    ):
        outs = [run_member(m, X_te, ph_te, z_te, ens.device, a.batch_size, mz, mph) for m in ens.members]
        metrics[name] = eval_regime(np.mean([o["fine_logits"] for o in outs], axis=0), y_te, ids_te)
        print(name, {k: round(100 * v, 2) for k, v in metrics[name].items()}, flush=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    for split in ("train", "val", "test", "rare"):
        X, ph, z, y, meta = load_split(data_dir, split)
        outs = [run_member(m, X, ph, z, ens.device, a.batch_size, False, False, want_full=True, want_mae=True) for m in ens.members]
        np.savez_compressed(out_dir / f"{split}.npz", **aggregate(ens, outs, y))
        pickle.dump(meta, open(out_dir / f"{split}_meta.pkl", "wb"))
        print(f"cached {split} ({len(X)} spectra)", flush=True)
        if split != "train":
            outs_svc = [run_member(m, X, ph, z, ens.device, a.batch_size, False, True, want_full=True, want_mae=True) for m in ens.members]
            np.savez_compressed(out_dir / f"svc_{split}.npz", **aggregate(ens, outs_svc, y))
            print(f"cached svc_{split}", flush=True)


if __name__ == "__main__":
    main()
