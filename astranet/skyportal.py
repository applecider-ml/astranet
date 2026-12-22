"""SkyPortal analysis-service adapter for ASTRANet.

`analyze()` takes one or more spectra parsed from a SkyPortal payload (wavelengths and fluxes in
the observed frame), the source redshift if available, and optional service parameters, and returns
the dictionary expected by a SkyPortal analysis callback: results, flat annotations, classifications,
and optional one-page PNG report.

Parameters (all optional):
- redshift: overrides the source redshift
- use_redshift: True by default; when False, spectra are evaluated in the observed frame
- models_dir: default $ASTRANET_MODELS or ./models
- novelty: path to the novelty bundle (default $ASTRANET_NOVELTY or <models_dir>/novelty.joblib;
  "off" disables the novelty stage)
- objects_per_year: expected annual classification cadence for survey-rate FAR conversion
- plot: False by default; when True, writes a one-page PNG report to work_dir

Command line, for exported spectra:

    python -m astranet.skyportal spectrum.dat --redshift 0.05 --report .
"""
from __future__ import annotations

import json
import math
import os

SKYPORTAL_TAXONOMY = "Sitewide Taxonomy"
SKYPORTAL_ORIGIN = "ASTRANet"
ASTRANET_TO_TAXONOMY = {
    "Ia": "Ia",
    "Ibc": "Ib/c",
    "II": "Type II",
    "AGN": "AGN",
    "CV": "Cataclysmic",
    "TDE": "Tidal Disruption Event",
    "SLSN": None,
}
_ENSEMBLE = {}
_NOVELTY = {}


def _to_float(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(out) else out


def _ensemble(models_dir):
    if models_dir not in _ENSEMBLE:
        from .predict import Ensemble
        _ENSEMBLE[models_dir] = Ensemble.from_dir(models_dir)
    return _ENSEMBLE[models_dir]


def _novelty(path):
    if path not in _NOVELTY:
        from .novelty import Novelty
        _NOVELTY[path] = Novelty.load(path)
    return _NOVELTY[path]


def analyze(spectra, redshift=None, params: dict | None = None, resource_id: str = "obj", work_dir: str = ".") -> dict:
    """`spectra`: list of dicts with `wavelengths`, `fluxes` and optionally `id`, `observed_at`, `instrument`."""
    import numpy as np
    from .preprocess import SpectrumRejected

    params = dict(params or {})
    z = _to_float(params.get("redshift"))
    z = _to_float(redshift) if z is None else z
    if str(params.get("use_redshift", True)).lower() in ("false", "0", "no"):
        z = None
    models_dir = params.get("models_dir") or os.environ.get("ASTRANET_MODELS", "models")
    ens = _ensemble(models_dir)
    nov_path = params.get("novelty") or os.environ.get("ASTRANET_NOVELTY") or os.path.join(models_dir, "novelty.joblib")
    feats, grids, rows = [], [], []
    for s in spectra:
        row = {k: s.get(k) for k in ("id", "observed_at", "instrument")}
        try:
            out = ens.predict(s["wavelengths"], s["fluxes"], redshift=z, return_features=True)
            feats.append(out.pop("_features"))
            grids.append(out.pop("_grid"))
            row.update(status="ok", **out)
        except SpectrumRejected as e:
            row.update(status="rejected", reason=str(e))
        rows.append(row)
    ok = [r for r in rows if r["status"] == "ok"]
    if not ok:
        return dict(status="failure", message="no spectrum could be placed on the model grid", results=dict(spectra=rows))

    P = np.mean([[r["probabilities"][c] for c in ens.classes] for r in ok], axis=0)
    top = int(P.argmax())
    cls = ens.classes[top]
    frame = "rest" if z is not None and -0.05 < z < 4.0 else "observed"
    obj = dict(
        predicted=cls,
        probability=float(P[top]),
        probabilities={c: float(v) for c, v in zip(ens.classes, P)},
        n_spectra=len(ok),
        n_rejected=len(rows) - len(ok),
        redshift_used=z,
        frame=frame,
        spectra_agreeing=int(sum(r["predicted"] == cls for r in ok)),
    )
    annotations = {
        "astranet_class": cls,
        "astranet_prob": round(float(P[top]), 4),
        "astranet_n_spectra": len(ok),
        "astranet_frame": frame,
        **{f"astranet_p_{c}": round(float(v), 4) for c, v in zip(ens.classes, P)},
    }

    if str(nov_path).lower() in ("off", "none", "false"):
        novelty = dict(status="off")
    elif not os.path.exists(nov_path):
        novelty = dict(status="unavailable", reason=f"no novelty bundle at {nov_path}")
    else:
        try:
            rate = _to_float(params.get("objects_per_year"))
            kw = {} if rate is None else dict(objects_per_year=rate)
            novelty = dict(status="ok", **_novelty(nov_path).score(feats, np.stack(grids), z, **kw))
        except ImportError as e:
            novelty = dict(status="unavailable", reason=f"missing dependency: {e.name}")

    message = f"ASTRANet: {cls} ({P[top]:.2f}) from {len(ok)} spectra"
    if novelty["status"] == "ok":
        annotations.update(
            astranet_novelty_p=round(novelty["p_value"], 4),
            astranet_novelty_alarm=novelty["alarm_rate"] or "none",
            astranet_novelty_stratum=novelty["stratum"],
            astranet_novelty_far_per_year=round(novelty["far_per_year"], 2),
            astranet_novelty_far_alarm=novelty["far_alarm_level"] or "none",
        )
        if "zero_exposure" in novelty:
            annotations["astranet_zero_p"] = round(novelty["zero_exposure"]["p_value"], 4)
            annotations["astranet_zero_alarm"] = novelty["zero_exposure"]["alarm_rate"] or "none"
        if "conformal" in novelty:
            cp90 = novelty["conformal"]["sets"].get("90%", [])
            annotations["astranet_cp90"] = ",".join(cp90) if cp90 else "empty"
            annotations["astranet_cp_stratum"] = novelty["conformal"]["stratum"]
        if novelty["alarm_rate"]:
            message += f"; novelty alarm at {novelty['alarm_rate']} (p = {novelty['p_value']:.3f}, FAR {novelty['far']})"

    label = ASTRANET_TO_TAXONOMY.get(cls)
    classifications = (
        []
        if label is None
        else [dict(obj_id=resource_id, classification=label, probability=round(float(P[top]), 4),
                   taxonomy=SKYPORTAL_TAXONOMY, origin=SKYPORTAL_ORIGIN, ml=True)]
    )
    out = dict(
        status="success",
        message=message,
        results=dict(object=obj, novelty=novelty, spectra=rows),
        annotations=annotations,
        classifications=classifications,
    )
    if str(params.get("plot", False)).lower() in ("true", "1", "yes"):
        from .report import make_report
        out["plot_files"] = [make_report(out, np.stack(grids), os.path.join(work_dir, f"astranet_{resource_id}.png"), title=str(resource_id))]
    return out


def main(argv=None):
    import argparse
    from .preprocess import read_dat

    ap = argparse.ArgumentParser(description="ASTRANet on exported SkyPortal spectra")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--redshift", type=float)
    ap.add_argument("--models-dir")
    ap.add_argument("--novelty", help='novelty bundle, or "off"')
    ap.add_argument("--observed-frame", action="store_true", help="withhold the redshift")
    ap.add_argument("--report", help="write the PNG report to this directory")
    a = ap.parse_args(argv)
    spectra = []
    for f in a.files:
        w, fl = read_dat(f)
        spectra.append(dict(id=os.path.basename(f), wavelengths=w, fluxes=fl))
    out = analyze(
        spectra, a.redshift,
        dict(models_dir=a.models_dir, novelty=a.novelty, use_redshift=not a.observed_frame, plot=bool(a.report)),
        resource_id=os.path.splitext(os.path.basename(a.files[0]))[0],
        work_dir=a.report or ".",
    )
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
