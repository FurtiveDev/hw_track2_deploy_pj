resource "helm_release" "kube_prometheus_stack" {
  name             = "kube-prometheus-stack-${var.environment}"
  repository       = "https://prometheus-community.github.io/helm-charts"
  chart            = "kube-prometheus-stack"
  version          = "65.3.2"
  namespace        = var.namespace
  create_namespace = true
  wait             = true
  timeout          = 600

  set {
    name  = "prometheus.prometheusSpec.retention"
    value = var.prometheus_retention
  }

  set {
    name  = "grafana.enabled"
    value = "true"
  }

  set {
    name  = "alertmanager.enabled"
    value = "true"
  }
}

resource "helm_release" "loki_stack" {
  name             = "loki-stack-${var.environment}"
  repository       = "https://grafana.github.io/helm-charts"
  chart            = "loki-stack"
  version          = "2.10.2"
  namespace        = var.namespace
  create_namespace = true
  wait             = true
  timeout          = 600

  set {
    name  = "promtail.enabled"
    value = "true"
  }

  set {
    name  = "loki.config.table_manager.retention_period"
    value = "${var.loki_retention_hours}h"
  }
}
