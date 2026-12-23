variable "environment" {
  description = "Имя окружения (staging или production)"
  type        = string
}

variable "folder_id" {
  description = "Идентификатор каталога Yandex Cloud"
  type        = string
}

variable "network_id" {
  type = string
}

variable "subnet_id" {
  type = string
}

variable "secondary_subnet_id" {
  type = string
}

variable "secondary_zone" {
  type    = string
  default = "ru-central1-b"
}

variable "zone" {
  type    = string
  default = "ru-central1-a"
}

variable "k8s_version" {
  type    = string
  default = "1.29"
}

variable "cluster_sg_id" {
  type = string
}

variable "nodes_sg_id" {
  type = string
}

variable "cpu_min_nodes" {
  type    = number
  default = 2
}

variable "cpu_max_nodes" {
  type    = number
  default = 10
}

variable "cpu_cores" {
  type    = number
  default = 4
}

variable "cpu_memory_gb" {
  type    = number
  default = 8
}

variable "enable_gpu_node_group" {
  type    = bool
  default = false
}

variable "gpu_max_nodes" {
  type    = number
  default = 2
}

variable "public_master_ip" {
  type    = bool
  default = false
}
