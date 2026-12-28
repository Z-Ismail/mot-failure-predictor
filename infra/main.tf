locals {
  database = "${databricks_schema.mot.catalog_name}.${databricks_schema.mot.name}"
  raw      = "/Volumes/${databricks_schema.mot.catalog_name}/${databricks_schema.mot.name}/${databricks_volume.raw.name}"
  years    = [for y in var.years : tostring(y)]

  # Each step waits for the one before it. Free Edition runs at most five tasks at once, and
  # has refused a job with more than five, so the work is split into two jobs.
  jobs = {
    mot-pipeline = {
      fetch    = null
      bronze   = "fetch"
      silver   = "bronze"
      history  = "silver"
      features = "history"
    }
    mot-train = {
      train-xgboost         = null
      train-faults          = "train-xgboost"
      train-without_history = "train-faults"
      app_data              = "train-without_history"
    }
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

moved {
  from = databricks_job.pipeline
  to   = databricks_job.pipeline["mot-pipeline"]
}

resource "databricks_job" "pipeline" {
  for_each            = local.jobs
  name                = each.key
  max_concurrent_runs = 1

  # Databricks returns these in name order, so any other order shows up as a change.
  environment {
    environment_key = "model"
    spec {
      environment_version = "5"
      dependencies = [
        databricks_file.wheel.path,
        "xgboost==3.1.1",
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
    for_each = each.value
    content {
      task_key        = task.key
      environment_key = startswith(task.key, "train-") ? "model" : "mot"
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
  name                = "mot-check-new-version"
  max_concurrent_runs = 1

  environment {
    environment_key = "model"
    spec {
      environment_version = "5"
      dependencies        = [databricks_file.wheel.path, "xgboost==3.1.1", "scikit-learn==1.6.1"]
    }
  }

  task {
    task_key                  = "evaluate"
    environment_key           = "model"
    max_retries               = 0
    disable_auto_optimization = true

    python_wheel_task {
      package_name = "mot-failure-predictor"
      entry_point  = "mot"
      parameters   = ["evaluate", "--raw", local.raw, "--database", local.database]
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

output "job_ids" {
  value = { for name, job in databricks_job.pipeline : name => job.id }
}
