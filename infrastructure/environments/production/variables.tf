variable "cloud_id" {
  type = string
}

variable "folder_id" {
  type = string
}

variable "zone" {
  type    = string
  default = "ru-central1-a"
}

variable "allowed_admin_cidrs" {
  type    = list(string)
  default = ["10.0.0.0/8"]
}

variable "enable_gpu_node_group" {
  type    = bool
  default = true
}
