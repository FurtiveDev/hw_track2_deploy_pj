variable "environment" {
  type = string
}

variable "folder_id" {
  type = string
}

variable "bucket_prefix" {
  type    = string
  default = "credit-scoring-mlops"
}

variable "kms_key_id" {
  type = string
}
