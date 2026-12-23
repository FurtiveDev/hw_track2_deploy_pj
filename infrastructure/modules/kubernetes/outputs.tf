output "cluster_id" {
  value = yandex_kubernetes_cluster.credit_scoring.id
}

output "cluster_name" {
  value = yandex_kubernetes_cluster.credit_scoring.name
}

output "cluster_endpoint" {
  value     = yandex_kubernetes_cluster.credit_scoring.master[0].internal_v4_endpoint
  sensitive = true
}

output "cluster_ca_certificate" {
  value     = yandex_kubernetes_cluster.credit_scoring.master[0].cluster_ca_certificate
  sensitive = true
}

output "kms_key_id" {
  value = yandex_kms_symmetric_key.kms_key.id
}
