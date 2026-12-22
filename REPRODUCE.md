# Reproducing the paper

| Stage | Command | Output |
|---|---|---|
| Train the twelve ensemble members (6 `LogWaveConformer` + 6 `LogWaveSpectraNetSE`) | `python pipelines/train.py --backbone {conformer,spectranet_se} --seed {42,123,7} --data-dir data/object-split --out-dir models/<backbone>/seed<seed>` (hyperparameters in `configs/{conformer,spectranet_se}.yaml`) | `models/{conformer,spectranet_se}/seed*/checkpoint_{best,swa}.pt` |
| Or download the published checkpoints and Sentinel bundle | `python tools/fetch_weights.py --url https://github.com/applecider-ml/astranet/releases/latest/download/astranet_checkpoints.tar.gz --novelty-url https://github.com/applecider-ml/astranet/releases/latest/download/novelty.joblib` | `models/{conformer,spectranet_se}/seed*/checkpoint_{best,swa}.pt`, `models/novelty.joblib` |
| Extract ensemble feature caches and evaluate all four metadata regimes | `python pipelines/extract.py --models-dir models --data-dir data --out-dir cache/astranet` | `cache/astranet/{train,val,test,rare,svc_val,svc_test,svc_rare}.npz`, `cache/astranet/metrics.json` |
| Build the SkyPortal `ASTRANet-Sentinel` and `ASTRANet-CP` bundle | `python tools/build_novelty.py --cache cache/astranet --data data --out models/novelty.joblib --report results/novelty_service.json` | `models/novelty.joblib`, `results/novelty_service.json` |
| Run the SkyPortal analysis service on exported spectra | `python -m astranet.skyportal spectrum.dat --redshift 0.05 --report .` | JSON annotations, classifications, `ASTRANet-Sentinel` alarms, `ASTRANet-CP` sets, and PNG report |

The input spectrum format and object-grouped split layout are described in `data/README.md`.
