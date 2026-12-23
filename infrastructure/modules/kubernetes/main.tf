resource "yandex_iam_service_account" "cluster" {
  name        = "k8s-cluster-sa-${var.environment}"
  description = "Сервисный аккаунт control plane Kubernetes"
}

resource "yandex_iam_service_account" "nodes" {
  name        = "k8s-nodes-sa-${var.environment}"
  description = "Сервисный аккаунт worker-узлов Kubernetes"
}

resource "yandex_resourcemanager_folder_iam_member" "k8s_agent" {
  folder_id = var.folder_id
  role      = "k8s.clusters.agent"
  member    = "serviceAccount:${yandex_iam_service_account.cluster.id}"
}

resource "yandex_resourcemanager_folder_iam_member" "vpc_public_admin" {
  folder_id = var.folder_id
  role      = "vpc.publicAdmin"
  member    = "serviceAccount:${yandex_iam_service_account.cluster.id}"
}

resource "yandex_resourcemanager_folder_iam_member" "images_puller" {
  folder_id = var.folder_id
  role      = "container-registry.images.puller"
  member    = "serviceAccount:${yandex_iam_service_account.nodes.id}"
}

resource "yandex_kms_symmetric_key" "kms_key" {
  name              = "k8s-kms-key-${var.environment}"
  description       = "Ключ шифрования секретов Kubernetes (envelope encryption)"
  default_algorithm = "AES_256"
  rotation_period   = "8760h"
}

resource "yandex_kubernetes_cluster" "credit_scoring" {
  name                    = "credit-scoring-${var.environment}"
  network_id              = var.network_id
  network_policy_provider = "CALICO"

  master {
    version   = var.k8s_version
    public_ip = var.public_master_ip

    master_location {
      zone      = var.zone
      subnet_id = var.subnet_id
    }

    security_group_ids = [var.cluster_sg_id]
  }

  service_account_id      = yandex_iam_service_account.cluster.id
  node_service_account_id = yandex_iam_service_account.nodes.id

  kms_provider {
    key_id = yandex_kms_symmetric_key.kms_key.id
  }

  release_channel = "STABLE"

  depends_on = [
    yandex_resourcemanager_folder_iam_member.k8s_agent,
    yandex_resourcemanager_folder_iam_member.vpc_public_admin,
    yandex_resourcemanager_folder_iam_member.images_puller,
  ]
}

resource "yandex_kubernetes_node_group" "cpu_nodes" {
  cluster_id = yandex_kubernetes_cluster.credit_scoring.id
  name       = "cpu-nodes-${var.environment}"
  version    = var.k8s_version

  instance_template {
    platform_id = "standard-v2"

    resources {
      memory = var.cpu_memory_gb
      cores  = var.cpu_cores
    }

    boot_disk {
      type = "network-ssd"
      size = 64
    }

    network_interface {
      nat                = false
      subnet_ids         = [var.subnet_id, var.secondary_subnet_id]
      security_group_ids = [var.nodes_sg_id]
    }

    scheduling_policy {
      preemptible = var.environment != "production"
    }

    metadata = {
      ssh-keys = ""
    }
  }

  scale_policy {
    auto_scale {
      min     = var.cpu_min_nodes
      max     = var.cpu_max_nodes
      initial = var.cpu_min_nodes
    }
  }

  allocation_policy {
    location {
      zone = var.zone
    }
    location {
      zone = var.secondary_zone
    }
  }

  node_labels = {
    workload = "cpu-inference"
    env      = var.environment
  }
}

resource "yandex_kubernetes_node_group" "gpu_nodes" {
  count      = var.enable_gpu_node_group ? 1 : 0
  cluster_id = yandex_kubernetes_cluster.credit_scoring.id
  name       = "gpu-nodes-${var.environment}"
  version    = var.k8s_version

  instance_template {
    platform_id = "gpu-standard-v2"

    resources {
      memory = 32
      cores  = 8
      gpus   = 1
    }

    boot_disk {
      type = "network-ssd"
      size = 100
    }

    network_interface {
      nat                = false
      subnet_ids         = [var.subnet_id]
      security_group_ids = [var.nodes_sg_id]
    }

    scheduling_policy {
      preemptible = var.environment != "production"
    }
  }

  scale_policy {
    auto_scale {
      min     = 0
      max     = var.gpu_max_nodes
      initial = 0
    }
  }

  allocation_policy {
    location {
      zone = var.zone
    }
  }

  node_labels = {
    workload = "gpu-training"
    env      = var.environment
  }

  node_taints = [
    "nvidia.com/gpu=present:NoSchedule"
  ]
}
