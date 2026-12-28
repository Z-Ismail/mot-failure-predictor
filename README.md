# MOT Failure Predictor

Predicts whether a car will fail its next MOT from its age, mileage and own test history, using
PySpark and XGBoost on Databricks. Shows which cars are most likely to fail, and why.

Work in progress: loading, cleaning and car history are built. The model and the app come next.

## Data

All 169.2 million MOT tests published by the Driver and Vehicle Standards Agency for 2022 to 2025.
Contains public sector information licensed under the Open Government Licence v3.0.

## Pipeline

| Step | What it does |
| --- | --- |
| `fetch` | Downloads the published files, unchanged |
| `bronze` | Loads every row as text into Delta tables and checks the row counts |
| `silver` | Types the values, keeps decided tests on cars and light vans, counts faults by area |
| `history` | Adds what was known about each car before each test |

## Decisions

- **A car fixed within the hour counts as failed.** It arrived with a fault.
- **History stops the day before the test.** A test in the suite rewrites later results and expects
  earlier features to stay the same.
- **A second full test within 60 days of a fail is left out.** It checks a repair and isn't the
  car's yearly test.
- **Two file layouts.** Files up to 2023 use pipes with no quoting. Later ones use commas and write
  an inner quote mark as `\"`. Reading them with the usual settings loses rows.
- **Two zip formats.** The 2022 and 2023 test files use Deflate64, which Python can't open by itself,
  so `fetch` unpacks those with `inflate64` and checks the result against the archive.
- **One vehicle number is dropped.** It holds over 1,400 tests, so it can't be one car.

## Run it

Needs Python 3.12, Java 17, the Databricks CLI and Terraform.

```sh
pip install -e ".[dev,model]" && pytest
python -m build
# run infra/bootstrap.sql once in the SQL editor, then:
terraform -chdir=infra init
terraform -chdir=infra apply -var profile=<databricks profile>
```
