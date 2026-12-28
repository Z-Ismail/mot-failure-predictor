# MOT Failure Predictor

Machine learning model trained on 32.6 million MOT tests, built with PySpark and XGBoost on
Databricks. Predicts which cars are likely to fail, and shows why.

Two cars of the same make, model and age can have very different chances of passing. Averages miss
that, so this model adds each car's own MOT history. There are two hard parts: linking hundreds of
millions of tests car by car, and making sure the model only sees what was known before each test.

## Results

Version 1, scored once on 15.8 million tests from July to December 2025 that it had never seen:

| Model | Riskiest tenth that failed | ROC AUC | Log loss |
| --- | --- | --- | --- |
| XGBoost with the car's history | 59.5% | 0.723 | 0.528 |
| XGBoost without it | 53.9% | 0.703 | 0.540 |
| Average for the make, model and age | 47.8% | 0.676 | 0.553 |

- 27.9% of all cars failed, so the riskiest tenth failed 2.1 times as often as average.
- ROC AUC is how well the model ranks risky cars above safe ones: 0.5 is guessing, 1 is perfect.
- Predicted and actual risk differ by 0.9 points on average (expected calibration error).

Results by make, age and fuel are in [results/](results).

## Data

Every MOT test published by the Driver and Vehicle Standards Agency for 2019 to 2025: 287.5 million
tests, with a second set of files listing each fault. Version 1 used 2022 to 2025. Contains public
sector information licensed under the Open Government Licence v3.0.

## Pipeline

| Step | What it does |
| --- | --- |
| `fetch` | Downloads the published files and keeps them unchanged |
| `bronze` | Loads every row into Delta tables and checks the row counts against the source |
| `silver` | Types the values, keeps cars and light vans, and counts faults in eight areas per test |
| `history` | Works out what was known about each car the day before each test, up to five years back |
| `features` | Turns each test into 46 model inputs |
| `train-*` | Trains the main model, one without car history, and one for each area a car can fail on |
| `app_data` | Compares models of car at the same age and mileage |

The steps run as two Databricks jobs, `mot-pipeline` up to `features` and `mot-train` after it.
Reloading a year replaces it in one step, so a rerun can't leave duplicates.

## Decisions and trade-offs

**Train on the past, test on the future.** The model learns from 2024 and is checked on 2025, which
is how it would be used. A random split could put the same car in both halves and flatter the
score. The cost is that it learns from one year only.

**Only use what was known at the time.** History stops the day before each test, so a same-day test
can't leak in. An automated test rewrites later results and checks that earlier inputs don't change.

**A car fixed within the hour counts as failed.** It arrived with a fault. Counting it as a pass
would partly predict how fast the garage works.

**A second full test within 60 days of a fail is left out.** It checks a repair and isn't the car's
yearly test. It still counts towards the car's later history.

**XGBoost over LightGBM.** They tied, and XGBoost was set to win a tie before the comparison. It can
also take the data in slices, which keeps memory low.

**All the data, on one machine.** XGBoost stores one byte per value once the data is binned, so 32.6
million rows fit. A cluster would add cost and moving parts to solve a problem that is already
solved.

**The model lives inside the app.** There is no separate service to run or pay for. Updating the
model means deploying the app again.

## What went wrong, and the fix

- **Missing rows.** The files mix three CSV formats, and a forgiving reader silently dropped 1.65
  million rows. Loads now stop on any bad row or count mismatch.
- **Zip files Python can't open.** Two years use Deflate64. They are unpacked with `inflate64`, and
  the size and checksum are verified.
- **Out of memory in training.** Loading every row at once killed the run. Rows are now read from
  disk a million at a time.
- **A vehicle number that isn't one car.** It holds over 1,400 tests, so it is left out.

## Limits

- It predicts the test result, not whether a car is safe to drive.
- It can't see repairs made just before a test, because they aren't recorded.
- Version 1 runs slightly high, and more so for some makes: 1.7 points for Isuzu. Version 2
  corrects the overall level, which needs repeating as new data is published.
- Comparisons between models allow for age and mileage, but not for how the cars were driven or
  looked after.
- It isn't retrained automatically yet.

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

## Licence

The code is under the [MIT licence](LICENSE). The MOT data, and the figures made from it in
`app/data` and `results`, contain public sector information under the Open Government Licence v3.0.
