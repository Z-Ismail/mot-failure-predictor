terraform {
  required_version = ">= 1.9"
  required_providers {
    databricks = {
      source  = "databricks/databricks"
      version = "~> 1.149"
    }
  }
}

# Sign-in comes from a named Databricks CLI profile, so no token is stored here.
provider "databricks" {
  profile = var.profile
}
