locals {
  database = "${databricks_schema.mot.catalog_name}.${databricks_schema.mot.name}"
  raw      = "/Volumes/${databricks_schema.mot.catalog_name}/${databricks_schema.mot.name}/${databricks_volume.raw.name}"
  years    = [for y in var.years : tostring(y)]

  # Each step waits for the one before it.
  steps = {
    fetch   = null
    bronze  = "fetch"
    silver  = "bronze"
    history = "silver"
  }
}

resource "databricks_catalog" "mot" {
  name    = var.catalog
  comment = "MOT Failure Predictor"
}

resource "databricks_schema" "mot" {
  catalog_name = databricks_catalog.mot.name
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
      environment_key = "mot"
      max_retries     = 0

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

output "job_id" {
  value = databricks_job.pipeline.id
}
