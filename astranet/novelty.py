"""Object-level novelty stage (ASTRANet-Sentinel) and conformal set adapter (ASTRANet-CP).

Scores one astronomical object from one or more spectra using:
- LUNA representation-space uncertainty, distance, density, and reconstruction scores,
- 19-subtype shared-covariance Ledoit-Wolf Mahalanobis and whitened k-NN distances across
  full, per-backbone, and pre-metadata embeddings and rest-frame physics descriptors to 8900 A,
- Cross-view consistency between neural predictions and physical spectral descriptors,
- Localized rest-frame PCA peak residuals (3500-8900 A, full-band and red window),
- Auxiliary redshift-consistency and conformer masked-inpainting residuals,
- Fisher log-tail pooling (zero exposure) and a monotone non-negative log-tail combiner
  anchored to the zero-exposure score, calibrated per redshift stratum,
- Joint 2x2 Mondrian conformal prediction sets (ASTRANet-CP) at 90% and 95% targets.

    from astranet.novelty import Novelty
    nov = Novelty.load("models/novelty.joblib")
    out = nov.score(features, grid_fluxes, redshift=0.05)

The bundle is built by tools/build_novelty.py.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

RATES = (0.01, 0.05, 0.10, 0.15)
OBJECTS_PER_YEAR = 2200  # objects with a first classification spectrum per year (archival ZTF median)
FAR_LEVELS = (("1/year", 1.0), ("1/month", 12.0), ("1/week", 365.25 / 7), ("1/day", 365.25))
Z_MIN = 0.001
WL = np.linspace(3850.0, 9000.0, 4096)
LOC_GRID = np.exp(np.linspace(np.log(3500.0), np.log(8900.0), 512))
GEO7_METHODS = ("mahal_global", "mahal_class", "mahal_within", "knn", "typicality", "pca_recon", "mrs")
NATIVE_NAMES = [
    "mae_f_mean", "mae_f_p95", "mae_f_max", "mae_n_mean", "mae_n_p95", "mae_red_p95",
    "z_sig", "z_epistemic", "z_abs_err", "z_zscore",
    "sub_entropy", "sub_msp", "sub_energy", "bald_mi", "jsd_bb",
]


def far_text(per_year: float) -> str:
    """Format a false-alarm rate in alarms per year as one per day, week, month, or year."""
    if per_year <= 0 or not np.isfinite(per_year):
        return "below 1 per year"
    days = 365.25 / per_year
    for unit, n in (("year", 365.25), ("month", 365.25 / 12), ("week", 7.0), ("day", 1.0)):
        if days >= n:
            v = days / n
            return f"1 per {v:.0f} {unit}s" if v >= 1.5 else f"1 per {unit}"
    return f"{per_year / 365.25:.0f} per day"


def rest_physics(flux_arr: np.ndarray, zs: np.ndarray) -> np.ndarray:
    """Compute 28 rest-frame-aware spectral descriptors spanning 3850-9000 A.

    Captures continuum shape, broad/narrow line power, red diagnostic windows
    ([Ca II] 7291/7324, [O I] 6300/6364, Ca II NIR 8498-8662), and H-alpha profile structure.
    """
    flux_arr = np.atleast_2d(np.asarray(flux_arr, dtype=np.float64))
    zs = np.asarray(zs, dtype=np.float64).reshape(-1)
    N = len(flux_arr)
    feats = np.zeros((N, 28), dtype=np.float32)
    LINE_WINS = [
        (3950, 100), (4686, 120), (4861, 100), (5007, 80),
        (5876, 120), (6150, 150), (6330, 100), (6563, 150),
        (7307, 110), (7774, 120), (8560, 180),
    ]
    for i in range(N):
        f = flux_arr[i]
        p5, p95 = np.percentile(f, [5, 95])
        f = np.clip((f - p5) / max(p95 - p5, 1e-6), -2.0, 3.0)
        z = float(zs[i]) if np.isfinite(zs[i]) and zs[i] > Z_MIN else 0.0
        wl_rest = WL / (1.0 + z)

        cont = gaussian_filter1d(f, 80)
        med_sm = gaussian_filter1d(f, 12)
        res_broad = med_sm - cont
        res_narrow = f - med_sm
        res_tot = f - cont
        m = float(np.mean(np.abs(cont))) + 1e-3

        row = [float(b.mean() / m) for b in np.array_split(cont, 4)]
        x = np.linspace(-1.0, 1.0, len(f))
        row.extend([float(np.mean(cont * x) / m), float(np.mean(cont * (x ** 2 - 1.0 / 3.0)) / m)])

        p_broad = float(np.log(np.std(res_broad) + 1e-4))
        p_narrow = float(np.log(np.std(res_narrow) + 1e-4))
        p_tot = float(np.log(np.std(res_tot) + 1e-4))
        pos_b, neg_b = float(np.mean(np.clip(res_broad, 0, None))), float(np.mean(np.clip(-res_broad, 0, None)))
        pos_n, neg_n = float(np.mean(np.clip(res_narrow, 0, None))), float(np.mean(np.clip(-res_narrow, 0, None)))
        row.extend([p_broad, p_narrow, p_tot, p_broad - p_narrow, pos_b - neg_b, pos_n - neg_n])

        win_vals = {}
        for ctr, hw in LINE_WINS:
            mask = (wl_rest >= ctr - hw) & (wl_rest <= ctr + hw)
            val = float(res_tot[mask].mean() / m) if mask.sum() >= 10 else 0.0
            win_vals[ctr] = val
            row.append(val)

        ca_oi = win_vals[7307] - win_vals[6330]
        ha_core = (wl_rest >= 6533) & (wl_rest <= 6593)
        ha_wing = ((wl_rest >= 6350) & (wl_rest < 6510)) | ((wl_rest > 6615) & (wl_rest <= 6775))
        if ha_core.sum() >= 5 and ha_wing.sum() >= 10:
            ha_narrow_ratio = float((res_tot[ha_core].mean() - res_tot[ha_wing].mean()) / m)
            ha_peak = float(np.percentile(res_tot[ha_core], 90) / m)
        else:
            ha_narrow_ratio, ha_peak = 0.0, 0.0
        ca_mask = (wl_rest >= 7220) & (wl_rest <= 7390)
        ca_peak = float(np.percentile(res_tot[ca_mask], 90) / m) if ca_mask.sum() >= 8 else 0.0
        canir_mask = (wl_rest >= 8450) & (wl_rest <= 8720)
        canir_peak = float(np.percentile(res_tot[canir_mask], 90) / m) if canir_mask.sum() >= 8 else 0.0
        row.extend([ca_oi, ha_narrow_ratio, ha_peak, ca_peak, canir_peak])
        feats[i] = np.asarray(row, dtype=np.float32)
    return feats


def luna_dict(f: dict) -> dict:
    """Adapt an ensemble feature dictionary to LUNA's input format."""
    o = {
        "embeddings": f["emb"].astype(np.float32),
        "logits": f["fine_logits"].astype(np.float32),
        "coarse_logits": f["coarse_logits"].astype(np.float32),
        "projections": f["proj_fine"].astype(np.float32),
    }
    if f.get("labels") is not None:
        o["labels"] = np.asarray(f["labels"])
    return o


def redshift_known(z) -> bool:
    try:
        return z is not None and np.isfinite(float(z)) and float(z) > Z_MIN
    except (TypeError, ValueError):
        return False


def conformal_threshold(scores, rate: float) -> float:
    """Upper conformal quantile; an alarm fires when score > threshold."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    return float(s[min(int(np.ceil((n + 1) * (1 - rate))), n) - 1]) if n else float("inf")


def _class_balanced_weights(labels: np.ndarray) -> np.ndarray:
    classes, counts = np.unique(labels, return_counts=True)
    w_map = {c: 1.0 / (len(classes) * cnt) for c, cnt in zip(classes, counts)}
    w = np.array([w_map[c] for c in labels], dtype=np.float64)
    return w / w.sum()


def _fit_weighted_cov_prec(X: np.ndarray, w: np.ndarray, shrink: float = 0.05):
    mu = (w[:, None] * X).sum(0)
    Xc = X - mu
    cov = (Xc * w[:, None]).T @ Xc
    d = X.shape[1]
    tr = np.trace(cov) / d
    cov_reg = (1.0 - shrink) * cov + shrink * tr * np.eye(d)
    eigvals, eigvecs = np.linalg.eigh(cov_reg)
    eigvals = np.maximum(eigvals, 1e-6 * tr)
    prec = (eigvecs / eigvals[None, :]) @ eigvecs.T
    whitener = (eigvecs / np.sqrt(eigvals)[None, :]) @ eigvecs.T
    return mu, prec, whitener, eigvals, eigvecs


def fit_clean_geom_model(X_tr: np.ndarray, y_sub: np.ndarray, y_fine: np.ndarray) -> dict:
    """Fit 19-subtype Mahalanobis, fine-balanced Mahalanobis/PCA, and whitened k-NN on train."""
    from sklearn.covariance import LedoitWolf

    X = np.asarray(X_tr, dtype=np.float64)
    subs = sorted(set(y_sub))
    sub_to_i = {s: i for i, s in enumerate(subs)}
    y_sub_idx = np.array([sub_to_i[s] for s in y_sub], dtype=np.uint8)
    means = np.stack([X[y_sub_idx == i].mean(0) for i in range(len(subs))])
    resid = np.vstack([X[y_sub_idx == i] - means[i] for i in range(len(subs))])
    lw_shared = LedoitWolf().fit(resid)
    prec_shared = lw_shared.precision_
    lw_glob = LedoitWolf().fit(X)

    w_fine = _class_balanced_weights(y_fine)
    mu_bal, prec_bal, whitener_bal, evals_bal, evecs_bal = _fit_weighted_cov_prec(X, w_fine, shrink=0.05)
    order = np.argsort(evals_bal)[::-1]
    evals_s, evecs_s = evals_bal[order], evecs_bal[:, order]
    k95 = int(np.searchsorted(np.cumsum(evals_s) / evals_s.sum(), 0.95)) + 1
    V_pca = evecs_s[:, :k95]

    W_bal_ref = ((X - mu_bal) @ whitener_bal).astype(np.float32)

    return dict(
        names=[
            "sub_mahal_shared", "rel_sub_mahal", "bal_mahal_global",
            "bal_pca_recon", "whitened_knn", "whitened_cos_knn", "sub_whitened_knn",
        ],
        means=means.astype(np.float32),
        prec_shared=prec_shared.astype(np.float32),
        glob_mu=lw_glob.location_.astype(np.float32),
        glob_prec=lw_glob.precision_.astype(np.float32),
        mu_bal=mu_bal.astype(np.float32),
        prec_bal=prec_bal.astype(np.float32),
        V_pca=V_pca.astype(np.float32),
        whitener_bal=whitener_bal.astype(np.float32),
        W_bal_ref=W_bal_ref,
        y_sub_idx=y_sub_idx,
        n_subs=int(len(subs)),
    )


def _knn_all_np(ref: np.ndarray, qry: np.ndarray, y_sub_idx: np.ndarray, n_subs: int, batch: int = 512):
    """Compute Euclidean k=10 k-NN, cosine k=10 k-NN, and min-over-subtype k=5 k-NN in one pass."""
    ref = np.asarray(ref, dtype=np.float32)
    qry = np.atleast_2d(np.asarray(qry, dtype=np.float32))
    ref_u = ref / np.maximum(np.linalg.norm(ref, axis=1, keepdims=True), 1e-12)
    qry_u = qry / np.maximum(np.linalg.norm(qry, axis=1, keepdims=True), 1e-12)

    r_n2 = (ref * ref).sum(axis=1)[None, :]
    sub_masks = [np.flatnonzero(y_sub_idx == s) for s in range(n_subs)]
    k10 = min(10, len(ref))
    N = len(qry)
    w_knn = np.empty(N, dtype=np.float64)
    wc_knn = np.empty(N, dtype=np.float64)
    sw_knn = np.full(N, np.inf, dtype=np.float64)

    for i in range(0, N, batch):
        q = qry[i:i + batch]
        qu = qry_u[i:i + batch]
        q_n2 = (q * q).sum(axis=1, keepdims=True)
        d2 = np.maximum(q_n2 + r_n2 - 2.0 * (q @ ref.T), 0.0)
        part = np.partition(d2, k10 - 1, axis=1)[:, :k10]
        w_knn[i:i + batch] = np.sqrt(part).mean(axis=1)

        d2_u = np.maximum(2.0 - 2.0 * (qu @ ref_u.T), 0.0)
        part_u = np.partition(d2_u, k10 - 1, axis=1)[:, :k10]
        wc_knn[i:i + batch] = np.sqrt(part_u).mean(axis=1)

        cur_min = np.full(len(q), np.inf, dtype=np.float64)
        for idx_s in sub_masks:
            if len(idx_s) == 0:
                continue
            k5 = min(5, len(idx_s))
            d2_s = d2[:, idx_s]
            p_s = np.partition(d2_s, k5 - 1, axis=1)[:, :k5]
            cur_min = np.minimum(cur_min, np.sqrt(p_s).mean(axis=1))
        sw_knn[i:i + batch] = cur_min
    return w_knn, wc_knn, sw_knn


def score_clean_geom_model(model: dict, X: np.ndarray) -> np.ndarray:
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    means = model["means"].astype(np.float64)
    prec_sh = model["prec_shared"].astype(np.float64)
    d_sub = np.stack([np.einsum("ij,jk,ik->i", X - means[m], prec_sh, X - means[m]) for m in range(len(means))], axis=1)
    m_sub = d_sub.min(1)
    dg = np.einsum("ij,jk,ik->i", X - model["glob_mu"].astype(np.float64), model["glob_prec"].astype(np.float64),
                   X - model["glob_mu"].astype(np.float64))
    rmd = m_sub - dg
    Xc = X - model["mu_bal"].astype(np.float64)
    bal_m = np.einsum("ij,jk,ik->i", Xc, model["prec_bal"].astype(np.float64), Xc)
    V = model["V_pca"].astype(np.float64)
    rec = (Xc @ V) @ V.T
    bal_pca = np.linalg.norm(Xc - rec, axis=1)
    Xw = (Xc @ model["whitener_bal"].astype(np.float64)).astype(np.float32)
    w_knn, wc_knn, sw_knn = _knn_all_np(model["W_bal_ref"], Xw, model["y_sub_idx"], model["n_subs"])
    return np.column_stack([m_sub, rmd, bal_m, bal_pca, w_knn, wc_knn, sw_knn]).astype(np.float64)


def fit_crossview_model(phys_z_tr: np.ndarray, y_tr_fine: np.ndarray) -> dict:
    from sklearn.covariance import LedoitWolf
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    Xtr = np.asarray(phys_z_tr, dtype=np.float64)
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=42),
    ).fit(Xtr, y_tr_fine)
    means_d = {c: Xtr[y_tr_fine == c].mean(0) for c in range(7)}
    resid = np.vstack([Xtr[y_tr_fine == c] - means_d[c] for c in range(7)])
    cov_sh = LedoitWolf().fit(resid).covariance_
    means, precs = [], []
    for c in range(7):
        Xc = Xtr[y_tr_fine == c] - means_d[c]
        alpha = min(0.7, max(0.15, 30.0 / (len(Xc) + 30.0)))
        cov_c = (1.0 - alpha) * (Xc.T @ Xc / max(len(Xc), 1)) + alpha * cov_sh
        ev, U = np.linalg.eigh(cov_c)
        ev = np.maximum(ev, 1e-5 * np.mean(ev))
        prec_c = (U / ev[None, :]) @ U.T
        means.append(means_d[c].astype(np.float32))
        precs.append(prec_c.astype(np.float32))
    return dict(
        names=["pred_cls_phys_mahal", "phys_emb_nll", "phys_emb_kl"],
        clf=clf, means=np.stack(means), precs=np.stack(precs),
    )


def score_crossview_model(model: dict, phys_z: np.ndarray, pred_probs: np.ndarray) -> np.ndarray:
    Xs = np.atleast_2d(np.asarray(phys_z, dtype=np.float64))
    pe = np.clip(np.atleast_2d(np.asarray(pred_probs, dtype=np.float64)), 1e-6, 1.0)
    pe = pe / pe.sum(1, keepdims=True)
    pp = np.clip(model["clf"].predict_proba(Xs), 1e-6, 1.0)
    c_hat = pe.argmax(1)
    means = model["means"].astype(np.float64)
    precs = model["precs"].astype(np.float64)
    md_all = np.stack([np.einsum("ij,jk,ik->i", Xs - means[c], precs[c], Xs - means[c]) for c in range(7)], axis=1)
    md_pred = md_all[np.arange(len(Xs)), c_hat]
    nll = -np.log(pp[np.arange(len(Xs)), c_hat])
    kl = (pe * np.log(pe / pp)).sum(1)
    return np.column_stack([md_pred, nll, kl]).astype(np.float64)


def _prep_loc_pca(flux_arr: np.ndarray, zs: np.ndarray):
    flux_arr = np.atleast_2d(np.asarray(flux_arr, dtype=np.float64))
    zs = np.asarray(zs, dtype=np.float64).reshape(-1)
    N = len(flux_arr)
    X = np.zeros((N, len(LOC_GRID)), dtype=np.float32)
    M = np.zeros((N, len(LOC_GRID)), dtype=bool)
    for i in range(N):
        zv = float(zs[i]) if np.isfinite(zs[i]) and zs[i] > Z_MIN else 0.0
        rest = WL / (1.0 + zv)
        m = (LOC_GRID >= rest[0]) & (LOC_GRID <= rest[-1])
        if m.sum() < 40:
            continue
        v = np.interp(LOC_GRID[m], rest, flux_arr[i])
        v = v - median_filter(v, size=35, mode="nearest")
        mad = 1.4826 * np.median(np.abs(v - np.median(v)))
        X[i, m] = (v / max(mad, 1e-6)).astype(np.float32)
        M[i, m] = True
    return X, M


def fit_loc_pca_model(raw_flux_tr: np.ndarray, z_tr: np.ndarray, y_tr_fine: np.ndarray) -> dict:
    Xtr, Mtr = _prep_loc_pca(raw_flux_tr, z_tr)
    mus, Vs = [], []
    for c in range(7):
        idx = np.flatnonzero(y_tr_fine == c)
        A, Mb = Xtr[idx].astype(np.float64), Mtr[idx]
        cnt = Mb.sum(0)
        mu = np.where(cnt > 0, (A * Mb).sum(0) / np.maximum(cnt, 1), 0.0)
        Af = np.where(Mb, A, mu)
        _, _, Vt = np.linalg.svd(Af - mu, full_matrices=False)
        mus.append(mu.astype(np.float32))
        Vs.append(Vt[:16].astype(np.float32))
    return dict(names=["loc_pca_p95_pred", "loc_pca_red_p95_pred"], mus=np.stack(mus), Vs=np.stack(Vs), fallback=None)


def score_loc_pca_model(model: dict, raw_flux: np.ndarray, zs: np.ndarray, pred_cls: np.ndarray) -> np.ndarray:
    Xs, Ms = _prep_loc_pca(raw_flux, zs)
    red_mask = LOC_GRID >= 6200.0
    out = np.full((len(Xs), 2), np.nan, dtype=np.float64)
    for i in range(len(Xs)):
        m = Ms[i]
        if m.sum() < 40:
            continue
        c = int(pred_cls[i])
        mu = model["mus"][c].astype(np.float64)
        V = model["Vs"][c].astype(np.float64)
        f = np.where(m, Xs[i].astype(np.float64), mu)
        rec = mu + (f - mu) @ V.T @ V
        sq = (Xs[i].astype(np.float64) - rec) ** 2
        loc = np.convolve(sq * m, np.ones(12) / 12.0, mode="same")
        out[i, 0] = np.percentile(loc[m], 95)
        rm = m & red_mask
        out[i, 1] = np.percentile(loc[rm], 95) if rm.sum() >= 20 else out[i, 0]
    fb = model.get("fallback")
    if fb is not None:
        for j in range(2):
            bad = ~np.isfinite(out[:, j])
            out[bad, j] = fb[j]
    return out


def compute_native_scores(feat_dict: dict, zs: np.ndarray, med_z_err: float, med_z_zsc: float) -> np.ndarray:
    """Compute the 15 per-spectrum anomaly diagnostics from ASTRANet ensemble outputs."""
    mae = np.atleast_2d(np.asarray(feat_dict["mae_scores"], dtype=np.float64))
    z_mu = np.asarray(feat_dict["z_mu"], dtype=np.float64).reshape(-1)
    z_sig = np.asarray(feat_dict["z_sig"], dtype=np.float64).reshape(-1)
    z_ep = np.asarray(feat_dict["z_epistemic"], dtype=np.float64).reshape(-1)
    zs = np.asarray(zs, dtype=np.float64).reshape(-1)
    has = np.isfinite(zs) & (zs > Z_MIN)
    z_err = np.full(len(zs), med_z_err, dtype=np.float64)
    z_zsc = np.full(len(zs), med_z_zsc, dtype=np.float64)
    if has.any():
        z_err[has] = np.abs(z_mu[has] - np.log1p(zs[has]))
        z_zsc[has] = z_err[has] / np.maximum(z_sig[has], 1e-3)

    sub_lg = np.atleast_2d(np.asarray(feat_dict["subtype_logits"], dtype=np.float64))
    ps = softmax(sub_lg, axis=1)
    sub_ent = -(ps * np.log(np.clip(ps, 1e-12, 1.0))).sum(1)
    sub_msp = -ps.max(1)
    sub_eng = -logsumexp(sub_lg, axis=1)
    bald = np.asarray(feat_dict["bald_mi"], dtype=np.float64).reshape(-1)
    jsd = np.asarray(feat_dict["jsd_bb"], dtype=np.float64).reshape(-1)
    return np.column_stack([
        mae[:, 0], mae[:, 1], mae[:, 2], mae[:, 3], mae[:, 4], mae[:, 5],
        z_sig, z_ep, z_err, z_zsc, sub_ent, sub_msp, sub_eng, bald, jsd,
    ]).astype(np.float64)


def fit_nonneg_logistic(X_tr: np.ndarray, y_tr: np.ndarray, l2: float = 1.0) -> np.ndarray:
    """Monotone non-negative L2-regularized balanced logistic regression on -log(p) scores."""
    n_pos = max(1, int((y_tr == 1).sum()))
    n_neg = max(1, int((y_tr == 0).sum()))
    sw = np.where(y_tr == 1, 0.5 / n_pos, 0.5 / n_neg)
    d = X_tr.shape[1]

    def loss_grad(params):
        w, b = params[:d], params[d]
        z = np.clip(X_tr @ w + b, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = -np.sum(sw * (y_tr * np.log(p + 1e-12) + (1 - y_tr) * np.log(1 - p + 1e-12))) + 0.5 * l2 * np.sum(w ** 2)
        err = sw * (p - y_tr)
        return loss, np.r_[X_tr.T @ err + l2 * w, np.sum(err)]

    res = minimize(loss_grad, np.r_[np.full(d, 1.0 / d), 0.0], jac=True, method="L-BFGS-B",
                   bounds=[(0.0, None)] * d + [(None, None)])
    return res.x[:d].astype(np.float64)


def _to_nlp(sorted_ref: np.ndarray, vals: np.ndarray) -> np.ndarray:
    n = len(sorted_ref)
    idx = np.searchsorted(sorted_ref, vals, side="left")
    return -np.log((n - idx + 1.0) / (n + 1.0))


class Novelty:
    def __init__(self, bundle: dict):
        self.b = bundle

    @classmethod
    def load(cls, path) -> "Novelty":
        import joblib
        return cls(joblib.load(path))

    def score_matrix(self, feat_dict: dict, grid_fluxes: np.ndarray, zs: np.ndarray) -> np.ndarray:
        """Compute the per-spectrum raw score matrix for a batch of spectra."""
        b = self.b
        emb = np.atleast_2d(np.asarray(feat_dict["emb"], np.float32))
        emb_spec = np.atleast_2d(np.asarray(feat_dict["emb_spec"], np.float32))
        fl = np.atleast_2d(np.asarray(feat_dict["fine_logits"], np.float32))
        cl = np.atleast_2d(np.asarray(feat_dict["coarse_logits"], np.float32))
        pf = np.atleast_2d(np.asarray(feat_dict["proj_fine"], np.float32))
        grids = np.atleast_2d(np.asarray(grid_fluxes, np.float32))
        zs = np.asarray(zs, dtype=np.float64).reshape(-1)

        sl = b["luna"].score(dict(embeddings=emb, logits=fl, coarse_logits=cl, projections=pf))
        s_luna = np.column_stack([sl[m] for m in b["methods"]]).astype(np.float64)

        p_med = b.get("phys_med", b.get("phys2_med"))
        p_iqr = b.get("phys_iqr", b.get("phys2_iqr"))
        g_phys = b.get("geom_phys", b.get("geom_phys2"))
        p_raw = rest_physics(grids, zs)
        p_z = np.clip((p_raw - p_med) / p_iqr, -10.0, 10.0)
        probs = softmax(fl.astype(np.float64), axis=1)

        return np.hstack([
            s_luna,
            score_clean_geom_model(b["geom_full"], emb),
            score_clean_geom_model(b["geom_conf"], emb[:, :256]),
            score_clean_geom_model(b["geom_snse"], emb[:, 256:]),
            score_clean_geom_model(b["geom_spec"], emb_spec),
            score_clean_geom_model(g_phys, p_z),
            compute_native_scores(feat_dict, zs, b["med_z_err"], b["med_z_zsc"]),
            score_crossview_model(b["xview"], p_z, probs),
            score_loc_pca_model(b["loc_pca"], grids, zs, probs.argmax(1)),
        ]).astype(np.float64)

    def _calibrate_output(self, s: float, cal_dict: dict, thr_dict: dict, redshift, objects_per_year: float) -> dict:
        k = "redshift" if redshift_known(redshift) else "no_redshift"
        cal = cal_dict[k]
        p = float((1 + np.sum(cal >= s)) / (len(cal) + 1))
        alarm = {f"{int(round(r * 100))}%": bool(s > thr_dict[k][r]) for r in self.b["rates"]}
        first = next((a for a, v in alarm.items() if v), None)
        rate = float(objects_per_year)
        far = p * rate
        floor = rate / (len(cal) + 1)
        far_alarm = {name: bool(far <= lvl) for name, lvl in FAR_LEVELS}
        return dict(
            score=s, p_value=p, stratum=k, n_calibration=int(len(cal)),
            alarm=alarm, alarm_rate=first, objects_per_year=rate,
            far_per_year=far, far=far_text(far), far_floor_per_year=floor, far_floor=far_text(floor),
            far_alarm=far_alarm, far_alarm_level=next((a for a, v in far_alarm.items() if v), None),
        )

    def conformal_sets(self, obj_probs: np.ndarray, zero_score: float) -> dict | None:
        """Compute ASTRANet-CP joint 2x2 conformal prediction sets (90% and 95%)."""
        cp = self.b.get("conformal")
        if not cp:
            return None
        p = np.asarray(obj_probs, dtype=np.float64).reshape(-1)
        classes = cp["classes"]
        hi_sen = int(zero_score > cp["sentinel_cut"])
        lo_cnf = int((1.0 - float(p.max())) > cp["confidence_cut"])
        cell = 2 * hi_sen + lo_cnf
        cell_names = ["neither", "low_confidence_only", "high_sentinel_only", "both"]
        sets = {}
        for key, q_arr in cp["joint_thresholds"].items():
            qv = q_arr[cell]
            qv = float("inf") if qv is None else float(qv)
            sets[key] = [classes[i] for i in range(len(classes)) if (1.0 - p[i]) <= qv]
        return dict(
            stratum=cell_names[cell],
            high_sentinel=bool(hi_sen),
            low_confidence=bool(lo_cnf),
            sets=sets,
        )

    def score(self, features: list, grid_fluxes, redshift=None, objects_per_year: float = OBJECTS_PER_YEAR) -> dict:
        """Score an object from its list of per-spectrum feature dicts returned by Ensemble.features."""
        st = lambda k: np.stack([np.asarray(f[k], np.float32) for f in features])
        b = self.b
        n_ep = len(features)
        zs = np.full(n_ep, float(redshift) if redshift_known(redshift) else np.nan, dtype=np.float64)
        fd = {k: st(k) for k in ("emb", "emb_spec", "proj_fine", "fine_logits", "coarse_logits",
                                 "subtype_logits", "mae_scores", "z_mu", "z_sig", "z_epistemic", "bald_mi", "jsd_bb")}
        M = self.score_matrix(fd, np.asarray(grid_fluxes, dtype=np.float32), zs)
        ref_sorted = b["ref_sorted"]
        n_ref = ref_sorted.shape[0]
        nlp = np.empty_like(M)
        for j in range(M.shape[1]):
            idx = np.searchsorted(ref_sorted[:, j], M[:, j], side="left")
            nlp[:, j] = -np.log((n_ref - idx + 1.0) / (n_ref + 1.0))

        nlp_mean = nlp.mean(0)
        nlp_max = nlp.max(0)
        nlp_mm = 0.5 * (nlp_mean + nlp_max)

        zero_mm = float(nlp_mm[b["geo_all_idx"]].mean())
        zero_mean = float(nlp_mean[b["geo_all_idx"]].mean())
        x_mono = np.concatenate([nlp_mean[b["clean_idx"]], nlp_max[b["clean_idx"]]])
        raw_nn = float(x_mono @ b["nonneg_w"])
        anc_nlp = float(_to_nlp(b["anc_ref_sorted"], np.array([zero_mean]))[0])
        nn_nlp = float(_to_nlp(b["nn_ref_sorted"], np.array([raw_nn]))[0])
        sentinel_score = anc_nlp + nn_nlp

        out = self._calibrate_output(sentinel_score, b["calibration"], b["thresholds"], redshift, objects_per_year)
        out["zero_exposure"] = self._calibrate_output(
            zero_mm, b["zero_calibration"], b["zero_thresholds"], redshift, objects_per_year
        )
        obj_probs = softmax(fd["fine_logits"].astype(np.float64), axis=1).mean(0)
        cp = self.conformal_sets(obj_probs, zero_mm)
        if cp is not None:
            out["conformal"] = cp
        return out
