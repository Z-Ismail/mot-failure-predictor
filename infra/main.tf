locals {
  database = "${databricks_schema.mot.catalog_name}.${databricks_schema.mot.name}"
  raw      = "/Volumes/${databricks_schema.mot.catalog_name}/${databricks_schema.mot.name}/${databricks_volume.raw.name}"
  years    = [for y in var.years : tostring(y)]

  # Each step waits for the one before it.
  steps = {
    fetch                 = null
    bronze                = "fetch"
    silver                = "bronze"
    history               = "silver"
    features              = "history"
    train-xgboost         = "features"
    train-lightgbm        = "train-xgboost"
    train-without_history = "train-lightgbm"
    compare               = "train-without_history"
    app_data              = "compare"
  }
}

# The catalog is made by bootstrap.sql: with default storage, only SQL can create one.
resource "databricks_schema" "mot" {
  catalog_name = var.catalog
  name         = var.schema
  comment      = "MOT Failure Predictor"
}

resource "databricks_volume" "raw" {
  catalog_name = databricks_schema.mot.catalog_name
  schema_name  = databricks_schema.mot.name
  name         = "raw"
  volume_type  = "MANAGED"
  comment      = "Published MOT files, unchanged"
}

resource "databricks_volume" "code" {
  catalog_name = databricks_schema.mot.catalog_name
  schema_name  = databricks_schema.mot.name
  name         = "code"
  volume_type  = "MANAGED"
}

resource "databricks_file" "wheel" {
  source = var.wheel
  path   = "/Volumes/${databricks_schema.mot.catalog_name}/${databricks_schema.mot.name}/${databricks_volume.code.name}/${basename(var.wheel)}"
}

resource "databricks_job" "pipeline" {
  name                = "mot-pipeline"
  max_concurrent_runs = 1

  # Databricks returns these in name order, so any other order shows up as a change.
  environment {
    environment_key = "model"
    spec {
      environment_version = "5"
      dependencies = [
        databricks_file.wheel.path,
        "xgboost==3.1.1",
        "lightgbm==4.7.0",
        "scikit-learn==1.6.1",
      ]
    }
  }

  environment {
    environment_key = "mot"
    spec {
      environment_version = "5"
      dependencies        = [databricks_file.wheel.path]
    }
  }

  dynamic "task" {
    for_each = local.steps
    content {
      task_key        = task.key
      environment_key = (startswith(task.key, "train-") || task.key == "compare") ? "model" : "mot"
      max_retries     = 0
      # Without this, serverless retries a failed step anyway and spends compute.
      disable_auto_optimization = true

      dynamic "depends_on" {
        for_each = task.value == null ? [] : [task.value]
        content {
          task_key = depends_on.value
        }
      }

      python_wheel_task {
        package_name = "mot-failure-predictor"
        entry_point  = "mot"
        parameters = concat(
          [task.key, "--raw", local.raw, "--database", local.database, "--years"],
          local.years,
        )
      }
    }
  }
}

# Kept out of the pipeline, because it is meant to run once.
resource "databricks_job" "final_test" {
  name                = "mot-final-test"
  max_concurrent_runs = 1

  environment {
    environment_key = "model"
    spec {
      environment_version = "5"
      dependencies        = [databricks_file.wheel.path, "xgboost==3.1.1", "scikit-learn==1.6.1"]
    }
  }

  task {
    task_key                  = "final"
    environment_key           = "model"
    max_retries               = 0
    disable_auto_optimization = true

    python_wheel_task {
      package_name = "mot-failure-predictor"
      entry_point  = "mot"
      parameters   = ["final", "--raw", local.raw, "--database", local.database]
    }
  }
}

output "final_test_job_id" {
  value = databricks_job.final_test.id
}

# Terraform makes the app. Its code goes up with `databricks apps deploy` (see README).
resource "databricks_app" "mot" {
  name        = "mot-failure-predictor"
  description = "Check a car's chance of failing its MOT, and compare models"
}

output "app_url" {
  value = databricks_app.mot.url
}

output "job_id" {
  value = databricks_job.pipeline.id
}
