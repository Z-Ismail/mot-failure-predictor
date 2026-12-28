"""Command line steps, run in order by the Databricks job."""

import argparse
import time

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from mot import checks, clean, compare_models, defects, features, fetch, history, ingest
from mot.sources import RESULT_ROWS

RATE_TABLES = ("model_rate", "make_rate", "area_rate")
# The first version's rows and models stay as they were, so the two can be compared.
FIRST_ROWS, FIRST_MODELS = "model_rows", "models"
ROWS, MODELS = "model_rows_2", "models_2"


def _replace_year(df: DataFrame, table: str, year: int) -> None:
    """Swaps one year in a single commit, so a rerun can't leave duplicates."""
    writer = df.write.format("delta").mode("overwrite")
    if df.sparkSession.catalog.tableExists(table):
        writer = writer.option("replaceWhere", f"source_year = {year}")
    writer.saveAsTable(table)


def _replace_all(df: DataFrame, table: str) -> None:
    writer = df.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
    writer.saveAsTable(table)


def run_fetch(args: argparse.Namespace) -> None:
    fetch.fetch_lookups(args.raw)
    for year in args.years:
        for kind in ("results", "items"):
            names = fetch.fetch_year(args.raw, kind, year, args.scratch)
            print(f"{kind} {year}: {len(names)} files")


def run_bronze(spark: SparkSession, args: argparse.Namespace) -> None:
    db = args.database
    for year in args.years:
        results = f"{db}.bronze_results"
        _replace_year(ingest.read_results(spark, f"{args.raw}/results/{year}", year), results, year)
        loaded = spark.table(results).where(F.col("source_year") == year)
        if args.partial:
            print(f"results {year}: {loaded.count():,} rows (partial files, count not checked)")
        else:
            rows = checks.check_row_count(loaded, RESULT_ROWS[year], f"results {year}")
            print(f"results {year}: {rows:,} rows")
        items = ingest.read_items(spark, f"{args.raw}/items/{year}", year)
        _replace_year(items, f"{db}.bronze_items", year)
    for name in ("item_detail", "item_group"):
        lookup = ingest.read_lookup(spark, f"{args.raw}/lookups/{name}.csv")
        _replace_all(lookup, f"{db}.bronze_{name}")


def run_silver(spark: SparkSession, args: argparse.Namespace) -> None:
    db = args.database
    _replace_all(clean.clean_results(spark.table(f"{db}.bronze_results")), f"{db}.silver_tests")
    print(checks.check_clean(spark.table(f"{db}.silver_tests")))
    areas = defects.rule_areas(
        spark.table(f"{db}.bronze_item_detail"), spark.table(f"{db}.bronze_item_group")
    )
    checks.check_areas(areas)
    per_test = defects.defects_per_test(spark.table(f"{db}.bronze_items"), areas)
    _replace_all(per_test, f"{db}.silver_defects")


def run_history(spark: SparkSession, args: argparse.Namespace) -> None:
    db = args.database
    rows = history.add_history(
        spark.table(f"{db}.silver_tests"), spark.table(f"{db}.silver_defects")
    )
    _replace_all(history.add_split(rows), f"{db}.gold_yearly_tests")
    spark.table(f"{db}.gold_yearly_tests").groupBy("split").agg(
        F.count("*").alias("tests"),
        F.round(F.avg("failed"), 4).alias("fail_rate"),
        F.round(F.avg((F.col("past_tests") > 0).cast("int")), 4).alias("with_history"),
    ).orderBy("split").show()


def run_features(spark: SparkSession, args: argparse.Namespace) -> None:
    db = args.database
    yearly = spark.table(f"{db}.gold_yearly_tests")
    for name, rates in features.rate_tables(yearly).items():
        _replace_all(rates, f"{db}.gold_{name}")
    saved = {n: spark.table(f"{db}.gold_{n}") for n in RATE_TABLES}
    rows = features.model_rows(yearly, saved)
    # Plain Parquet, so the training step can read it without Spark.
    rows.write.mode("overwrite").partitionBy("split").parquet(f"{args.raw}/{ROWS}")


def run_app_data(spark: SparkSession, args: argparse.Namespace) -> None:
    db = args.database
    yearly = spark.table(f"{db}.gold_yearly_tests")
    rows = compare_models.compare(yearly, spark.table(f"{db}.silver_defects"))
    _replace_all(rows, f"{db}.gold_model_comparison")
    saved = spark.table(f"{db}.gold_model_comparison")
    rates = {n: spark.table(f"{db}.gold_{n}") for n in RATE_TABLES}
    compare_models.export(saved, compare_models.average(yearly), rates, f"{args.raw}/app")
    print(f"{saved.select('make', 'model').distinct().count():,} models, {saved.count():,} rows")


def run_evaluate(args: argparse.Namespace) -> None:
    from mot import evaluate

    folders = (ROWS, MODELS, FIRST_ROWS, FIRST_MODELS)
    evaluate.run(*[f"{args.raw}/{folder}" for folder in folders])


def run_train(args: argparse.Namespace) -> None:
    from mot import train  # needs the modelling libraries, which only this step installs

    rows, models = f"{args.raw}/{ROWS}", f"{args.raw}/{MODELS}"
    if args.step == "train-faults":
        train.fit_faults(rows, models)
    else:
        train.fit(args.step.removeprefix("train-"), rows, models)


MODEL_STEPS = ("train-xgboost", "train-without_history", "train-faults")
STEPS = {
    "bronze": run_bronze,
    "silver": run_silver,
    "history": run_history,
    "features": run_features,
    "app_data": run_app_data,
}


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="mot")
    parser.add_argument("step", choices=["fetch", *STEPS, *MODEL_STEPS, "evaluate"])
    parser.add_argument("--raw", required=True, help="folder holding the raw files")
    parser.add_argument("--database", default="mot", help="catalog.schema for the tables")
    parser.add_argument("--years", type=int, nargs="+", default=sorted(RESULT_ROWS))
    parser.add_argument("--scratch", help="folder for downloads in progress")
    parser.add_argument("--partial", action="store_true", help="files are a sample")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse(argv)
    started = time.monotonic()
    if args.step == "fetch":
        run_fetch(args)
    elif args.step in MODEL_STEPS:
        run_train(args)
    elif args.step == "evaluate":
        run_evaluate(args)
    else:
        STEPS[args.step](SparkSession.builder.getOrCreate(), args)
    print(f"{args.step}: {time.monotonic() - started:.0f} s")


if __name__ == "__main__":
    main()
