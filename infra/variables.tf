variable "profile" {
  description = "Databricks CLI profile to sign in with."
  type        = string
}

variable "catalog" {
  description = "Catalog made by bootstrap.sql. Nothing outside it is managed."
  type        = string
  default     = "mot_dev"
}

variable "schema" {
  description = "Schema that holds the tables and files."
  type        = string
  default     = "core"
}

variable "years" {
  description = "Years of MOT files to load."
  type        = list(number)
  default     = [2019, 2020, 2021, 2022, 2023, 2024, 2025]
}

variable "wheel" {
  description = "Path to the built wheel."
  type        = string
  default     = "../dist/mot_failure_predictor-0.5.0-py3-none-any.whl"
}
