output "cluster_id" {
  value = module.kubernetes.cluster_id
}

output "dvc_bucket" {
  value = module.storage.dvc_bucket
}

output "mlflow_bucket" {
  value = module.storage.mlflow_bucket
}

output "monitoring_namespace" {
  value = module.monitoring.monitoring_namespace
}

output "ingress_security_group_id" {
  value = module.network.ingress_sg_id
}

output "monitoring_security_group_id" {
  value = module.network.monitoring_sg_id
}
