# ASTRANet

Anomaly-aware spectroscopic classification, object-level novelty detection (`ASTRANet-Sentinel`),
and conformal calibration (`ASTRANet-CP`) for astronomical transients: the official repository for
*Catching Disguised Transients with ASTRANet: Anomaly-Aware Spectroscopic Classification and
Conformal Calibration* (Sasli et al., submitted to PASP; `arXiv:2607.08044`).

Three coupled stages:

1. **Classifier (`astranet/model.py`, `astranet/predict.py`)**: maps observer-frame spectra
   ($3850$--$9000$ Å, 4,096 samples) onto a unified six-channel logarithmic wavelength grid
   ($2800$--$9000$ Å, 3,072 bins) with optional redshift and phase via residual FiLM conditioning
   and four-regime metadata dropout, predicting three coarse superclasses, seven fine classes
   (Ia, Ibc, SLSN, II, AGN, CV, TDE), and 19 spectroscopic subtypes alongside auxiliary pre-metadata
   redshift estimation and masked spectral inpainting. The ensemble pairs six `LogWaveSpectraNetSE`
   and six `LogWaveConformer` checkpoints (GroupNorm and LayerNorm only).
2. **ASTRANet-Sentinel (`astranet/novelty.py`, `tools/build_novelty.py`)**: combines
   [LUNA](https://github.com/asasli/luna) geometric scores, 19-subtype Ledoit-Wolf Mahalanobis and
   whitened $k$-NN distances, rest-frame spectral physics descriptors to 8,900 Å (`[Ca II]`, `[O I]`,
   `Ca II` NIR), localized rest-frame PCA peak residuals, auxiliary redshift-consistency scores, and
   red-region masked inpainting residuals via Fisher log-tail pooling (zero exposure) and a monotone
   non-negative log-tail combiner anchored to the zero-exposure score (outlier exposure), calibrated
   per object and per redshift stratum.
3. **ASTRANet-CP (`astranet/novelty.py`, `astranet/uq/`)**: object-level joint 2x2 Mondrian
   conformal prediction sets stratified jointly by Sentinel anomaly score and classifier confidence,
   paired with temperature scaling.

## Install

```bash
pip install ".[novelty]"
python tools/fetch_weights.py \
  --url https://github.com/applecider-ml/astranet/releases/latest/download/astranet_checkpoints.tar.gz \
  --novelty-url https://github.com/applecider-ml/astranet/releases/latest/download/novelty.joblib
```

## Classify and triage a spectrum

```bash
python -m astranet.skyportal spectrum.dat --redshift 0.05 --report .
```

```python
from astranet.predict import Ensemble
from astranet.novelty import Novelty

ens = Ensemble.from_dir("models")
out = ens.predict(wavelength, flux, redshift=0.05, return_features=True)
nov = Novelty.load("models/novelty.joblib")
sentinel = nov.score([out["_features"]], [out["_grid"]], redshift=0.05)
```

`astranet.skyportal.analyze` runs the twelve-member ensemble, `ASTRANet-Sentinel` (both monotone
outlier-exposed and zero-exposure alarms at 1, 5, 10, and 15 % and survey-rate FAR levels 1/year to
1/day), and `ASTRANet-CP` 90% and 95% joint conformal prediction sets, ready for deployment as a
SkyPortal analysis service.

## Headline results (3,394 test spectra / 1,666 objects; 60 non-nova rare objects across 9 classes)

| Quantity | Value |
|---|---|
| Per-spectrum / per-object accuracy (redshift + phase) | 90.2 % / 95.7 % (macro recall 83.3 %, macro-F1 79.8 %) |
| Redshift-only (service) / spectrum-only accuracy | 89.9 % / 87.1 % (object accuracy 95.3 % / 94.2 %) |
| Zero-exposure `ASTRANet-Sentinel` recall (1 / 5 / 10 / 15 % FAR) | 59.9 / 74.1 / 84.6 / 87.5 % (Ca-rich 20 / 53 %, ILRT 36 / 74 %) |
| Leave-class-out `ASTRANet-Sentinel` recall (1 / 5 / 10 / 15 % FAR) | 56.9 / 76.7 / 86.3 / 89.2 % (ILRT 20 / 87 / 100 / 100 %) |
| Withheld Tier 1 (35 explosive objects, Tier 2 exposure only) | 55.9 / 82.0 / 88.9 / 90.0 % |
| Withheld Tier 2 (25 nuclear objects, Tier 1 exposure only) | 54.6 / 67.6 / 79.4 / 87.2 % |
| `ASTRANet-CP` 90 % joint 2x2 conformal coverage across subgroups | 88.4 to 89.9 % (mean set size 1.02) |

Service condition (catalogued redshift, phase withheld):

| Target per-object FAR | 1 % | 5 % | 10 % | 15 % |
|---|---|---|---|---|
| Leave-class-out recall (60 rare objects) | 55.6 % | 75.2 % | 84.9 % | 87.7 % |
| Held-out novae alarming (47 objects) | 6 % | 12 % | 15 % | 20 % |
| Shipped bundle realised FAR (1,666 test objects) | 0.7 % | 4.6 % | 9.7 % | 15.6 % |

## Citation

Sasli, A., et al. 2026, *Catching Disguised Transients with ASTRANet: Anomaly-Aware Spectroscopic
Classification and Conformal Calibration*, submitted to PASP (`arXiv:2607.08044`).

## License

MIT, see `LICENSE`.
