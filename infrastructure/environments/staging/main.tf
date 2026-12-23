provider "yandex" {
  cloud_id  = var.cloud_id
  folder_id = var.folder_id
  zone      = var.zone
}

provider "helm" {
  kubernetes {
    host                   = module.kubernetes.cluster_endpoint
    cluster_ca_certificate = module.kubernetes.cluster_ca_certificate
    exec {
      api_version = "client.authentication.k8s.io/v1beta1"
      command     = "yc"
      args        = ["managed-kubernetes", "create-token"]
    }
  }
}

locals {
  environment = "staging"
}

module "network" {
  source              = "../../modules/network"
  environment         = local.environment
  zone                = var.zone
  subnet_cidr_a       = "10.20.1.0/24"
  subnet_cidr_b       = "10.20.2.0/24"
  allowed_admin_cidrs = var.allowed_admin_cidrs
}

module "kubernetes" {
  source                = "../../modules/kubernetes"
  environment           = local.environment
  folder_id             = var.folder_id
  network_id            = module.network.network_id
  subnet_id             = module.network.subnet_a_id
  secondary_subnet_id   = module.network.subnet_b_id
  zone                  = var.zone
  cluster_sg_id         = module.network.k8s_cluster_sg_id
  nodes_sg_id           = module.network.k8s_nodes_sg_id
  cpu_min_nodes         = 2
  cpu_max_nodes         = 4
  cpu_cores             = 2
  cpu_memory_gb         = 4
  enable_gpu_node_group = false
  public_master_ip      = true
}

module "storage" {
  source      = "../../modules/storage"
  environment = local.environment
  folder_id   = var.folder_id
  kms_key_id  = module.kubernetes.kms_key_id
}

module "monitoring" {
  source               = "../../modules/monitoring"
  environment          = local.environment
  prometheus_retention = "7d"
  loki_retention_hours = 72

  depends_on = [module.kubernetes]
}
