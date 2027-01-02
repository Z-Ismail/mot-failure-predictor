# MOT Failure Predictor

Machine learning model trained on 32.6 million MOT tests, built with PySpark and XGBoost on
Databricks. Predicts which cars are likely to fail, and shows why.

Two cars of the same make, model and age can have very different chances of passing. Averages miss
that, so this model adds each car's own MOT history. There are two hard parts: linking hundreds of
millions of tests car by car, and making sure the model only sees what was known before each test.

![The app, drawn as a car's dial: the needle shows an 11-year-old Corsa with a 46% chance of failing, and warning lights are on for its suspension, lights and visibility](docs/app.png)

The needle is the chance of failing. Drag the mileage and it moves. A warning light comes on for each
part with at least a 10% chance of failing.

## Results

Both versions were scored once on the same 7.1 million tests from April to June 2025:

| Model | Riskiest tenth that failed | ROC AUC | Log loss | Average risk (27.3% really failed) |
| --- | --- | --- | --- | --- |
| **Version 2** | **60.6%** | **0.730** | **0.518** | **27.4%** |
| Version 1 | 59.5% | 0.725 | 0.522 | 28.5% |
| Version 2 without the car's history | 54.8% | 0.708 | 0.532 | 27.4% |
| Average for the make, model and age | 48.8% | 0.681 | 0.546 | 28.1% |

- **Finding risky cars:** the riskiest tenth failed 2.2 times as often as average.
- **Trusting the number:** predicted and actual risk differ by 0.1 points on average, down from 1.2
  (expected calibration error). Of the cars given a 30 to 40% risk, 34.7% failed.
- **What it will fail on:** for cars that failed, one of the model's two best guesses was right 71%
  of the time. Always guessing the two commonest faults gets 61%.
- ROC AUC is how well the model ranks risky cars above safe ones: 0.5 is guessing, 1 is perfect.

The comparison leans slightly towards version 1, which used April to June to decide when to stop
training. Version 2 never saw those months.

Version 1 also had a final test on 15.8 million tests from July to December 2025: 59.5% of its
riskiest tenth failed, with a ROC AUC of 0.723. Version 2 wasn't scored on those months, because
they had already been used. Its own final test needs the 2026 data, which isn't published yet.

Results by make, age, fuel and fault are in [results/](results).

### What version 2 changed

- **Longer history.** It looks back five years instead of two, using 118 million older tests.
- **What will fail.** Eight extra models cover brakes, tyres, suspension, steering, lights, bodywork,
  emissions and visibility.
- **A level correction.** Fewer cars failed in 2025 than in 2024, so version 1 ran 1.2 points high.
  Version 2 shifts its risks to match January to March 2025.

## Data

Every MOT test published by the Driver and Vehicle Standards Agency for 2019 to 2025: 287.5 million
tests, with a second set of files listing each fault. Contains public sector information licensed
under the Open Government Licence v3.0.

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/architecture-dark.png">
  <img src="docs/architecture-light.png" alt="Published MOT files are copied to Databricks, loaded, cleaned and turned into features with Spark. XGBoost trains on them, is tested on 2025, and is deployed inside a FastAPI app on Databricks Apps. Terraform sets up the storage, jobs and app.">
</picture>

1. **Copy and load.** The published files are kept unchanged, then loaded into Delta tables with every row counted.
2. **Clean.** Values get proper types, and only cars and light vans stay.
3. **Add history.** Each test gets what was known about that car the day before.
4. **Train.** XGBoost learns from 2024: one model for the overall risk, and one for each of eight kinds of fault.
5. **Test.** Each version is scored once, on 2025 tests it never trained on.
6. **Deploy.** The models go out inside the app, so a prediction needs no other service.

These are the steps as they run:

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

**No outside data.** Weather, postcode area and safety recalls were each tried on 4% of the cars.
None moved ROC AUC by more than 0.0005, about the size of the noise, so none was worth another
source to maintain.

**XGBoost over LightGBM.** They tied, and XGBoost was set to win a tie before the comparison. It can
also take the data in slices, which keeps memory low.

**All the data, on one machine.** XGBoost stores one byte per value once the data is binned, so 32.6
million rows fit. A cluster would add cost and moving parts to solve a problem that is already
solved.

**The model lives inside the app.** There is no separate service to run or pay for. Updating the
model means deploying the app again.

**A small web page over Streamlit.** The first version of the app was quick to build in Streamlit,
but every page looks like a Streamlit page. Now FastAPI answers from the model and two plain HTML
pages draw the result. The cost is more code: about 540 lines of HTML, CSS and JavaScript.

## What went wrong, and the fix

- **Missing rows.** The files mix three CSV formats, and a forgiving reader silently dropped 1.65
  million rows. Loads now stop on any bad row or count mismatch.
- **Zip files Python can't open.** Two years use Deflate64. They are unpacked with `inflate64`, and
  the size and checksum are verified.
- **Out of memory in training.** Loading every row at once killed the run. Rows are now read from
  disk a million at a time.
- **Vehicle numbers that aren't random.** Even numbers belong to much older cars: 41% fail, against
  22% of odd ones. Samples taken by number were skewed, so cars are now dealt out by a hash.
- **Jobs that wouldn't start.** Databricks Free Edition refused a job of nine steps and accepted one
  of five, so the work is split into two jobs.
- **A vehicle number that isn't one car.** It holds over 1,400 tests, so it is left out.

## Limits

- It predicts the test result, not whether a car is safe to drive.
- It can't see repairs made just before a test, because they aren't recorded.
- The overall level is right, but some makes are still slightly off: Isuzu is 1.1 points high. The
  level correction needs repeating as new data is published.
- The gain in ranking from version 1 to version 2 is small. Most of what a car's record can say was
  already in version 1.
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
cd app && pip install -r requirements.txt && python app.py   # http://localhost:8000
```

## Licence

The code is under the [MIT licence](LICENSE). The fonts in `app/static/fonts` are under the SIL Open
Font License, included beside them. The MOT data, and the figures made from it in
`app/data` and `results`, contain public sector information under the Open Government Licence v3.0.
