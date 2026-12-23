variable "environment" {
  description = "Имя окружения (staging или production)"
  type        = string
}

variable "zone" {
  description = "Основная зона доступности Yandex Cloud"
  type        = string
  default     = "ru-central1-a"
}

variable "secondary_zone" {
  description = "Вторичная зона доступности для отказоустойчивости"
  type        = string
  default     = "ru-central1-b"
}

variable "subnet_cidr_a" {
  description = "CIDR подсети в зоне A"
  type        = string
  default     = "10.10.1.0/24"
}

variable "subnet_cidr_b" {
  description = "CIDR подсети в зоне B"
  type        = string
  default     = "10.10.2.0/24"
}

variable "allowed_admin_cidrs" {
  description = "Разрешенные CIDR-адреса для доступа к Kubernetes API"
  type        = list(string)
  default     = ["10.0.0.0/8"]
}
