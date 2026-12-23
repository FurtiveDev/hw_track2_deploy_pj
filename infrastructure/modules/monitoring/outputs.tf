output "monitoring_namespace" {
  value = var.namespace
}

output "prometheus_release" {
  value = helm_release.kube_prometheus_stack.name
}

output "loki_release" {
  value = helm_release.loki_stack.name
}
