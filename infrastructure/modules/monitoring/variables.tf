variable "environment" {
  type = string
}

variable "namespace" {
  type    = string
  default = "monitoring"
}

variable "prometheus_retention" {
  type    = string
  default = "15d"
}

variable "loki_retention_hours" {
  type    = number
  default = 168
}
