variable "profile" {
  description = "Databricks CLI profile to sign in with."
  type        = string
}

variable "catalog" {
  description = "Existing catalog that holds the project's schema."
  type        = string
  default     = "workspace"
}

variable "schema" {
  description = "Schema created for this project. Nothing outside it is managed."
  type        = string
  default     = "mot"
}

variable "years" {
  description = "Years of MOT files to load."
  type        = list(number)
  default     = [2022, 2023, 2024, 2025]
}

variable "wheel" {
  description = "Path to the built wheel."
  type        = string
  default     = "../dist/mot_failure_predictor-0.1.0-py3-none-any.whl"
}
