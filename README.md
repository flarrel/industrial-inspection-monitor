# Industrial Inspection Monitor

Industrial Inspection Monitor is a local app for reviewing surface defects on manufactured parts and energy-yield forecasts for a gas turbine. Surface inspection shows each part image with its defect score, review threshold, and recorded label. Turbine forecast plots predicted and measured energy yield in MWh alongside the last recorded value. Both views use model results from historical data held out of training.

## Run locally

Use Python 3.12. Allow about 280 MB for downloads and up to 2 GB of free disk space for dependencies and local results.

```sh
python3 -m venv .venv
mkdir -p .local/cache .local/tmp
export PIP_CACHE_DIR="$PWD/.local/cache/pip"
export TMPDIR="$PWD/.local/tmp"
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python fetch.py
OMP_NUM_THREADS=4 .venv/bin/python train.py
.venv/bin/python app.py
```

Open [the local review app](http://127.0.0.1:8765). Choose Surface inspection or Turbine forecast. Each view has a record picker and an example of a model miss. Training writes the source hashes, fold and year metrics, training losses, and individual predictions to `.local/run/results.json`. Model files are in the same directory.

## Surface inspection

The [Kolektor Surface-Defect Dataset](https://www.vicos.si/resources/kolektorsdd/) contains 399 annotated views of 50 production parts, including 52 views with visible defects. A mask with any marked pixel gives that image a defect label. The model receives only the image. A MobileNetV3 Small trained head and final feature block are compared with class-weighted logistic regression on local gradient histograms.

In three grouped folds, every view of a part stays in the same split. Each fold selects its review threshold on validation images using F2, which gives more weight to recall. The reported scores use the held-out fold.

| Fold | Test images / defects | Model AP | Baseline AP | Model precision | Model recall | Missed defects / false alarms |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 136 / 18 | 0.692 | 0.451 | 0.394 | 0.722 | 5 / 20 |
| 2 | 128 / 17 | 0.749 | 0.530 | 0.900 | 0.529 | 8 / 1 |
| 3 | 135 / 17 | 0.804 | 0.487 | 0.909 | 0.588 | 7 / 1 |

The model improved average precision in every fold and missed 20 of 52 defects at the selected thresholds. Open record 6 to see a labeled defect scoring 0.407 against a review threshold of 0.450. The results describe image review under one controlled setup. They do not estimate whole-part rejection rates or performance under other lighting and camera setups. Dataset images and masks are downloaded from the source under its CC BY-NC-SA 4.0 license.

## Turbine forecast

The [UCI Gas Turbine CO and NOx dataset](https://doi.org/10.24432/C5WC95) provides 36,733 records from an operating power plant. The model uses the latest three available sensor records to predict turbine energy yield at the next recorded row. The source lacks exact timestamps. Each feature window stays within its source year. A histogram gradient boosting model was fit on 22,182 rows from 2011–2013. The baseline carries the last observed yield forward.

| Test year | Forecasts | Model MAE | Baseline MAE | Model RMSE | Baseline RMSE |
|---|---:|---:|---:|---:|---:|
| 2014 | 7,155 | 4.84 | 3.72 | 7.71 | 7.94 |
| 2015 | 7,381 | 5.17 | 4.12 | 8.19 | 8.47 |

Errors are in MWh. The baseline had lower mean absolute error in both years. The trained model had lower root mean squared error, which gives more weight to large misses. At 2015 record 6,366, the model forecast 154.08 MWh and the observed yield was 100.83 MWh. This record can be opened from the forecast view. The readings are published under CC BY 4.0.
