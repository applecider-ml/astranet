#!/usr/bin/env python3
"""Build the ASTRANet-Sentinel and ASTRANet-CP service bundle (models/novelty.joblib).

    python tools/build_novelty.py --cache <cache dir> --data <data dir> --out models/novelty.joblib

Inputs:
  - <cache>/train.npz + train_meta.pkl (training features for unsupervised LUNA/geometry/PCA/xview fit)
  - <cache>/svc_{val,test,rare}.npz + {val,test,rare}_meta.pkl (service condition: z as catalogued, phase withheld)
  - <data>/object-split/{train,val,test}.pt and <data>/rare_unknown.pt (or data/{train,val,test}.pt + data_rare/rare_unknown.pt)

Ordinary objects: validation objects and novae from the out-of-taxonomy sample.
Exposed anomalies: the 60 non-nova rare objects across nine classes.
Thresholds come from 5-fold out-of-fold scores of the ordinary objects, one set
per redshift stratum (redshift known or unknown). Test objects enter nowhere in
fitting or calibration and measure the realised alarm rates.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from collections import defaultdict, deque
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.special import softmax
from sklearn.model_selection import StratifiedKFold

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from astranet.model import CLASS_NAMES, FINE_TO_COARSE, SUBTYPE_LIST, map_subtype
from astranet.novelty import (
    GEO7_METHODS,
    NATIVE_NAMES,
    RATES,
    Novelty,
    _to_nlp,
    compute_native_scores,
    conformal_threshold,
    fit_clean_geom_model,
    fit_crossview_model,
    fit_loc_pca_model,
    fit_nonneg_logistic,
    luna_dict,
    redshift_known,
    rest_physics,
    score_clean_geom_model,
    score_crossview_model,
    score_loc_pca_model,
)
import luna
from luna import LUNAPipeline

NOVA = ("Novae", "Classical Nova")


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


def aligned_flux(raw, meta, rare: bool) -> np.ndarray:
    ids = np.asarray(raw["obj_id"]).astype(str) if rare else np.array([str(m["obj_id"]) for m in raw["meta"]])
    files = np.asarray(raw["file_path"]).astype(str) if rare else np.array([str(m["file_path"]) for m in raw["meta"]])
    index = defaultdict(deque)
    for i, k in enumerate(zip(ids, files)):
        index[k].append(i)
    order = np.array([index[(str(m["obj_id"]), str(m["file_path"]))].popleft() for m in meta])
    X = np.asarray(raw["flux"] if rare else raw["X"][:, 0], dtype=np.float32).reshape(len(ids), -1)[order]
    assert X.shape[1] == 4096
    return X


def _q_conf(s: np.ndarray, alpha: float) -> float | None:
    k = math.ceil((len(s) + 1) * (1.0 - alpha))
    return float(np.sort(s)[k - 1]) if 0 < k <= len(s) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(REPO / "cache/astranet"))
    ap.add_argument("--data", default=str(REPO / "data"))
    ap.add_argument("--out", default=str(REPO / "models/novelty.joblib"))
    ap.add_argument("--report", default=str(REPO / "results/novelty_service.json"))
    a = ap.parse_args()
    cache, data = Path(a.cache), Path(a.data)

    tr = dict(np.load(cache / "train.npz"))
    meta = {s: pickle.load(open(cache / f"{s}_meta.pkl", "rb")) for s in ("train", "val", "test", "rare")}
    svc = {s: dict(np.load(cache / f"svc_{s}.npz")) for s in ("val", "test", "rare")}
    raw_flux = {
        s: aligned_flux(torch.load(_find_pt(data, s), weights_only=False, map_location="cpu"), meta[s], s == "rare")
        for s in ("train", "val", "test", "rare")
    }
    zs = {
        s: np.array([m.get("z") if m.get("z") is not None else np.nan for m in meta[s]], dtype=np.float64)
        for s in ("train", "val", "test", "rare")
    }

    y_tr_fine = tr["labels"].astype(int)
    y_tr_sub = np.array([SUBTYPE_LIST[map_subtype(m.get("class", "?"), CLASS_NAMES[int(y)])]
                         for m, y in zip(meta["train"], y_tr_fine)])

    # 1. Fit LUNA 16 on train only (normalize each 128-d projection block to match live Ensemble.features)
    tr_luna = luna_dict(tr)
    pf_tr = tr_luna["projections"].copy()
    if pf_tr.shape[1] == 256:
        pf_tr[:, :128] /= np.maximum(np.linalg.norm(pf_tr[:, :128], axis=1, keepdims=True), 1e-8)
        pf_tr[:, 128:] /= np.maximum(np.linalg.norm(pf_tr[:, 128:], axis=1, keepdims=True), 1e-8)
    tr_luna["projections"] = pf_tr
    pipe = LUNAPipeline(combiner="rank", fine_to_coarse=np.asarray(FINE_TO_COARSE, dtype=int))
    pipe.fit(tr_luna)
    methods = list(pipe.active_methods)

    # 2. Rest-frame physics descriptors (scaled on train)
    phys2 = {s: rest_physics(raw_flux[s], zs[s]) for s in ("train", "val", "test", "rare")}
    p2_med = np.median(phys2["train"], 0).astype(np.float32)
    p2_iqr = (np.subtract(*np.percentile(phys2["train"], [75, 25], 0)) + 1e-6).astype(np.float32)
    phys2_z = {s: np.clip((phys2[s] - p2_med) / p2_iqr, -10.0, 10.0) for s in phys2}

    # 3. Fit clean 19-subtype geometric scorers, cross-view physics, and localized rest-frame PCA on train
    geom_full = fit_clean_geom_model(tr["emb"], y_tr_sub, y_tr_fine)
    geom_conf = fit_clean_geom_model(tr["emb"][:, :256], y_tr_sub, y_tr_fine)
    geom_snse = fit_clean_geom_model(tr["emb"][:, 256:], y_tr_sub, y_tr_fine)
    geom_spec = fit_clean_geom_model(tr["emb_spec"], y_tr_sub, y_tr_fine)
    geom_phys2 = fit_clean_geom_model(phys2_z["train"], y_tr_sub, y_tr_fine)
    xview = fit_crossview_model(phys2_z["train"], y_tr_fine)
    loc_pca = fit_loc_pca_model(raw_flux["train"], zs["train"], y_tr_fine)
    # Set loc_pca fallback from val median
    val_loc_raw = score_loc_pca_model(loc_pca, raw_flux["val"], zs["val"], svc["val"]["fine_logits"].argmax(1))
    loc_pca["fallback"] = np.nanmedian(val_loc_raw, axis=0).astype(np.float64)

    # Train medians for z-consistency missing-z fallback
    has_tr = np.isfinite(zs["train"]) & (zs["train"] > 0.001)
    tr_z_err = np.abs(tr["z_mu"][has_tr] - np.log1p(zs["train"][has_tr]))
    tr_z_zsc = tr_z_err / np.maximum(tr["z_sig"][has_tr], 1e-3)
    med_z_err, med_z_zsc = float(np.median(tr_z_err)), float(np.median(tr_z_zsc))

    names = (
        [f"v2luna_{m}" for m in methods]
        + [f"v2full_{k}" for k in geom_full["names"]]
        + [f"v2conf_{k}" for k in geom_conf["names"]]
        + [f"v2snse_{k}" for k in geom_snse["names"]]
        + [f"v2spec_{k}" for k in geom_spec["names"]]
        + [f"phys2_{k}" for k in geom_phys2["names"]]
        + [f"nat_{k}" for k in NATIVE_NAMES]
        + [f"xview_{k}" for k in xview["names"]]
        + [f"loc_{k}" for k in loc_pca["names"]]
    )
    idx_map = {n: i for i, n in enumerate(names)}
    geo_all_idx = np.array(
        [idx_map[f"v2luna_{m}"] for m in GEO7_METHODS if f"v2luna_{m}" in idx_map]
        + [idx_map[k] for k in (
            "v2full_sub_mahal_shared", "v2conf_sub_mahal_shared", "v2snse_sub_mahal_shared",
            "v2spec_sub_mahal_shared", "v2full_sub_whitened_knn",
            "nat_mae_f_mean", "nat_mae_f_p95", "nat_mae_n_p95", "nat_mae_red_p95",
            "nat_z_sig", "nat_z_zscore", "nat_sub_entropy",
            "xview_pred_cls_phys_mahal", "xview_phys_emb_nll", "loc_loc_pca_p95_pred", "loc_loc_pca_red_p95_pred",
        )],
        dtype=int,
    )
    clean_idx = np.array([idx_map[k] for k in names if not any(bad in k for bad in ("_lof", "_iforest", "_hec"))], dtype=int)

    proto = Novelty(dict(
        luna=pipe, methods=methods, phys_med=p2_med, phys_iqr=p2_iqr,
        geom_full=geom_full, geom_conf=geom_conf, geom_snse=geom_snse, geom_spec=geom_spec,
        geom_phys=geom_phys2, xview=xview, loc_pca=loc_pca, med_z_err=med_z_err, med_z_zsc=med_z_zsc,
    ))
    M = {s: proto.score_matrix(svc[s], raw_flux[s], zs[s]) for s in ("val", "test", "rare")}

    # Object grouping
    O = {}
    for s in ("val", "test", "rare"):
        ids = np.array([str(m["obj_id"]) for m in meta[s]])
        u, inv = np.unique(ids, return_inverse=True)
        zk = np.array([any(redshift_known(v) for v in zs[s][inv == i]) for i in range(len(u))])
        P_obj = np.stack([softmax(svc[s]["fine_logits"][inv == i].astype(np.float64), axis=1).mean(0) for i in range(len(u))])
        O[s] = dict(ids=u, inv=inv, zk=zk, P=P_obj)
        if s == "rare":
            cl = np.array([str(m["class"]) for m in meta[s]])
            O[s]["classes"] = np.array([cl[inv == i][0] for i in range(len(u))])
        else:
            y_s = svc[s]["labels"].astype(int)
            O[s]["y"] = np.array([y_s[inv == i][0] for i in range(len(u))], dtype=int)

    is_nova_obj = np.isin(O["rare"]["classes"], NOVA)
    is_nova_spec = np.isin([str(m["class"]) for m in meta["rare"]], NOVA)

    # Reference empirical distribution on ordinary spectra (val + novae)
    ref_mat = np.vstack([M["val"], M["rare"][is_nova_spec]])
    ref_sorted = np.sort(ref_mat, axis=0).astype(np.float32)
    n_ref = ref_sorted.shape[0]

    def to_nlp_mat(mat: np.ndarray) -> np.ndarray:
        out = np.empty_like(mat)
        for j in range(mat.shape[1]):
            idx = np.searchsorted(ref_sorted[:, j], mat[:, j], side="left")
            out[:, j] = -np.log((n_ref - idx + 1.0) / (n_ref + 1.0))
        return out

    NLP = {s: to_nlp_mat(M[s]) for s in ("val", "test", "rare")}

    def agg_obj(s: str):
        inv = O[s]["inv"]
        n_u = len(O[s]["ids"])
        nm = np.stack([NLP[s][inv == i].mean(0) for i in range(n_u)])
        nx = np.stack([NLP[s][inv == i].max(0) for i in range(n_u)])
        nmm = 0.5 * (nm + nx)
        return (
            np.hstack([nm[:, clean_idx], nx[:, clean_idx]]),
            nm[:, geo_all_idx].mean(1),
            nmm[:, geo_all_idx].mean(1),
        )

    Xm_val, anc_val, zero_val = agg_obj("val")
    Xm_tst, anc_tst, zero_tst = agg_obj("test")
    Xm_rar, anc_rar, zero_rar = agg_obj("rare")

    X_ord = np.vstack([Xm_val, Xm_rar[is_nova_obj]])
    z_ord = np.r_[O["val"]["zk"], O["rare"]["zk"][is_nova_obj]]
    anc_ord = np.r_[anc_val, anc_rar[is_nova_obj]]
    zero_ord = np.r_[zero_val, zero_rar[is_nova_obj]]

    X_ex = Xm_rar[~is_nova_obj]
    z_ex = O["rare"]["zk"][~is_nova_obj]
    anc_ex = anc_rar[~is_nova_obj]

    anc_ref_sorted = np.sort(anc_ord).astype(np.float64)
    X_all = np.vstack([X_ord, X_ex])
    y_all = np.r_[np.zeros(len(X_ord)), np.ones(len(X_ex))]
    anc_all_nlp = np.r_[_to_nlp(anc_ref_sorted, anc_ord), _to_nlp(anc_ref_sorted, anc_ex)]

    oof = np.full(len(X_all), np.nan)
    for tr_i, te_i in StratifiedKFold(5, shuffle=True, random_state=0).split(X_all, y_all):
        w_f = fit_nonneg_logistic(X_all[tr_i], y_all[tr_i], l2=1.0)
        nf_ref = np.sort(X_all[tr_i][y_all[tr_i] == 0] @ w_f)
        oof[te_i] = _to_nlp(nf_ref, X_all[te_i] @ w_f) + anc_all_nlp[te_i]

    cal = {"redshift": np.sort(oof[:len(X_ord)][z_ord]), "no_redshift": np.sort(oof[:len(X_ord)][~z_ord])}
    thr = {k: {r: conformal_threshold(v, r) for r in RATES} for k, v in cal.items()}
    zero_cal = {"redshift": np.sort(zero_ord[z_ord]), "no_redshift": np.sort(zero_ord[~z_ord])}
    zero_thr = {k: {r: conformal_threshold(v, r) for r in RATES} for k, v in zero_cal.items()}

    w_full = fit_nonneg_logistic(X_all, y_all, l2=1.0)
    nn_ref_sorted = np.sort(X_ord @ w_full).astype(np.float64)

    # ASTRANet-CP joint 2x2 conformal thresholds calibrated on validation objects (strictly zero test usage!)
    sen_cut = float(np.quantile(zero_val, 0.80))
    cnf_cut = float(np.quantile(1.0 - O["val"]["P"].max(1), 0.80))
    g_val = 2 * (zero_val > sen_cut).astype(int) + ((1.0 - O["val"]["P"].max(1)) > cnf_cut).astype(int)
    s_val = 1.0 - O["val"]["P"][np.arange(len(O["val"]["y"])), O["val"]["y"]]
    cp_info = dict(
        classes=list(CLASS_NAMES),
        sentinel_cut=sen_cut,
        confidence_cut=cnf_cut,
        joint_thresholds={
            "90%": [_q_conf(s_val[g_val == k], 0.10) for k in range(4)],
            "95%": [_q_conf(s_val[g_val == k], 0.05) for k in range(4)],
        },
    )

    st_tst = _to_nlp(nn_ref_sorted, Xm_tst @ w_full) + _to_nlp(anc_ref_sorted, anc_tst)
    zt = O["test"]["zk"]
    tk = np.where(zt, "redshift", "no_redshift")
    rep = dict(
        ordinary_objects=int(len(X_ord)),
        novae_among_ordinary=int(is_nova_obj.sum()),
        exposed_rare_objects=int(len(X_ex)),
        exposed_classes=sorted(set(O["rare"]["classes"][~is_nova_obj])),
        calibration={k: int(len(v)) for k, v in cal.items()},
        out_of_fold_recall_exposed={
            f"{int(r * 100)}%": float(np.mean(oof[len(X_ord):] > np.array([thr["redshift" if z else "no_redshift"][r] for z in z_ex])))
            for r in RATES
        },
        test_objects=dict(
            n=int(len(st_tst)),
            n_no_redshift=int((~zt).sum()),
            alarm_rate={
                f"{int(r * 100)}%": dict(
                    all=float(np.mean(st_tst > np.array([thr[k][r] for k in tk]))),
                    redshift=float(np.mean(st_tst[zt] > thr["redshift"][r])),
                    no_redshift=float(np.mean(st_tst[~zt] > thr["no_redshift"][r])),
                )
                for r in RATES
            },
        ),
    )

    bundle = dict(
        luna=pipe,
        methods=methods,
        score_names=names,
        phys_med=p2_med,
        phys_iqr=p2_iqr,
        geom_full=geom_full,
        geom_conf=geom_conf,
        geom_snse=geom_snse,
        geom_spec=geom_spec,
        geom_phys=geom_phys2,
        xview=xview,
        loc_pca=loc_pca,
        med_z_err=med_z_err,
        med_z_zsc=med_z_zsc,
        ref_sorted=ref_sorted,
        geo_all_idx=geo_all_idx,
        clean_idx=clean_idx,
        nonneg_w=w_full,
        anc_ref_sorted=anc_ref_sorted,
        nn_ref_sorted=nn_ref_sorted,
        calibration=cal,
        thresholds=thr,
        zero_calibration=zero_cal,
        zero_thresholds=zero_thr,
        conformal=cp_info,
        rates=RATES,
        luna_version=luna.__version__,
        condition="redshift as catalogued, phase withheld",
        info=rep,
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, a.out, compress=3)
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(a.report, "w"), indent=1)
    print(json.dumps(rep, indent=1))
    print("bundle", a.out, f"{Path(a.out).stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
