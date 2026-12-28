# MOT Failure Predictor

Batch pipeline and gradient-boosted models that score UK cars for MOT failure, built on 287.5 million
test records with PySpark, Delta Lake and XGBoost on Databricks. Returns a calibrated failure
probability, the likeliest failure areas and the feature contributions behind each score.

## Results

Version 1, on a temporal holdout of 15.8 million tests from July to December 2025. The holdout was
scored once, after feature, model and hyperparameter choices were frozen.

| | ROC AUC | Log loss | Precision at top 10% | Lift at top 10% |
| --- | --- | --- | --- | --- |
| XGBoost, all features | 0.723 | 0.528 | 59.5% | 2.13x |
| XGBoost, no vehicle history | 0.703 | 0.540 | 53.9% | 1.93x |
| Smoothed make, model and age rate | 0.676 | 0.553 | 47.8% | 1.71x |

The base rate is 27.9%. Expected calibration error is 0.009, nearly all of it a uniform
over-prediction. Per-make, per-age and per-fuel slices are in [results/](results).

<!-- version 2 -->

## Data

Every MOT test the Driver and Vehicle Standards Agency published for 2019 to 2025, with one row per
defect in a second file set. Contains public sector information licensed under the Open Government
Licence v3.0.

## Pipeline

| Step | Output |
| --- | --- |
| `fetch` | Source archives in a Unity Catalog volume, unmodified |
| `bronze` | All columns as strings in Delta, reconciled to the exact published row count |
| `silver` | Typed tests on class 4 vehicles, defects aggregated to eight areas per test |
| `history` | Point-in-time vehicle history, five-year window |
| `features` | 46 features as Parquet, partitioned by split |
| `train-*` | Failure model, ablation without history, one model per failure area |
| `app_data` | Model comparison at matched age and mileage |

Bronze years are replaced with a single `replaceWhere` commit, so a rerun is idempotent. The
holdout comparison is a separate job that refuses to run twice.

## Design decisions

**Temporal split.** A random split puts the same vehicle on both sides and hides drift. Group
rates come from 2022 and 2023, training from 2024, early stopping from January to March 2025.
Target encodings therefore never see a training label.

**Point-in-time history.** The window is `rangeBetween(-1826, -1)` over days, so a same-day test
cannot leak. A test in the suite mutates every outcome from a cut-off date onwards and asserts that
earlier features are unchanged.

**Label.** `PRS`, a defect repaired within the hour, counts as a failure because the car was
presented with it. Using the final result instead would lower the base rate and predict the
garage's turnaround as much as the car's condition.

**Second full tests.** A full test within 60 days of a failure is a repair check. It is dropped as a
training example but stays visible to later history.

**XGBoost over LightGBM.** Log loss differed by less than 0.0005 on the tuning months, the
tie threshold set beforehand. XGBoost's external iterator also bins data without holding the raw matrix.

**Single node over distributed training.** 32.6 million rows quantise to one byte per value and fit
one serverless machine. Distributed boosting would add a cluster and network cost to solve a memory
problem that quantisation already solves.

**Static app data.** The app loads model files and JSON extracts, so it needs no running warehouse.
The cost is a redeploy for every new model.

## Failure modes handled

- **Silent row loss.** The seven years use three CSV dialects: pipes, commas with backslash
  escapes and commas with doubled quotes. One column was also renamed. A tolerant reader dropped 1.65
  million rows. Reads now use `FAILFAST` and fail on any count mismatch.
- **Deflate64 archives.** Two years use a method `zipfile` can't read. They are streamed through
  `inflate64` with size and CRC-32 verified.
- **Out of memory in training.** Loading all rows killed the process. They are now memory-mapped and
  passed to XGBoost in slices of one million.
- **Shared identifiers.** One `vehicle_id` holds over 1,400 unrelated tests and is excluded.

## Limitations

- Labels are test outcomes, which reflect tester behaviour as well as condition. They don't measure
  roadworthiness between tests.
- Repairs made before a test aren't recorded, which caps achievable discrimination.
- Calibration varies by make. In version 1 Isuzu was over-predicted by 1.7 points.
- Failure rates drift year to year. The level correction is fitted on the latest quarter and needs
  refitting when new data is published.

## Run it

Needs Python 3.12, Java 17, the Databricks CLI and Terraform.

```sh
pip install -e ".[dev,model]" && pytest
python -m build
# run infra/bootstrap.sql once in the SQL editor, then:
terraform -chdir=infra init
terraform -chdir=infra apply -var profile=<databricks profile>

# the app, on Databricks
databricks sync app /Workspace/Users/<you>/mot-failure-predictor/app --profile <databricks profile>
databricks apps deploy mot-failure-predictor --profile <databricks profile> \
  --source-code-path /Workspace/Users/<you>/mot-failure-predictor/app
# or on your own machine
cd app && pip install -r requirements.txt && streamlit run app.py
```
