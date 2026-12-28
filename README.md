# MOT Failure Predictor

Predicts whether a car will fail its next MOT from its age, mileage and own test history, using
PySpark and XGBoost on Databricks. Shows which cars are most likely to fail, and why.

## Results

The model learned from 2024 tests, was chosen on January to June 2025, and was tested once on
15.8 million tests from July to December 2025.

| Riskiest tenth of cars, picked by | Share that failed |
| --- | --- |
| The model | 59.5% |
| The model without the car's own history | 53.9% |
| Make, model and age only | 47.8% |
| Average for all cars | 27.9% |

Its risks run about one point high on average. Full figures are in [results/](results).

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
| `features` | Turns each test into 33 numbers |
| `train-*`, `compare` | Trains XGBoost and LightGBM on 32.6 million tests and picks one |
| `app_data` | Compares models at the same age and mileage, for the app |

The final test is a separate job. It refuses to run a second time.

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

- **XGBoost over LightGBM.** Both put cars that failed 59.9% of the time in the riskiest tenth.
- **Rows are read from disk in slices.** Loading 32.6 million at once ran out of memory.

## Limits

- It predicts a test result. It doesn't say whether a car is safe.
- Repairs made just before a test aren't in the data.
- Risks for a few makes are further off, such as Isuzu, about 1.7 points high.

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
