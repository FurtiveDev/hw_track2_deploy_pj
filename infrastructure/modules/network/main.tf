resource "yandex_vpc_network" "main" {
  name        = "credit-scoring-vpc-${var.environment}"
  description = "Изолированная VPC-сеть для системы кредитного скоринга (${var.environment})"
}

resource "yandex_vpc_gateway" "nat" {
  name = "credit-scoring-nat-${var.environment}"
  shared_egress_gateway {}
}

resource "yandex_vpc_route_table" "private_egress" {
  name       = "credit-scoring-rt-${var.environment}"
  network_id = yandex_vpc_network.main.id

  static_route {
    destination_prefix = "0.0.0.0/0"
    gateway_id         = yandex_vpc_gateway.nat.id
  }
}

resource "yandex_vpc_subnet" "zone_a" {
  name           = "credit-scoring-subnet-a-${var.environment}"
  zone           = var.zone
  network_id     = yandex_vpc_network.main.id
  v4_cidr_blocks = [var.subnet_cidr_a]
  route_table_id = yandex_vpc_route_table.private_egress.id
}

resource "yandex_vpc_subnet" "zone_b" {
  name           = "credit-scoring-subnet-b-${var.environment}"
  zone           = var.secondary_zone
  network_id     = yandex_vpc_network.main.id
  v4_cidr_blocks = [var.subnet_cidr_b]
  route_table_id = yandex_vpc_route_table.private_egress.id
}

resource "yandex_vpc_security_group" "k8s_cluster" {
  name        = "k8s-cluster-sg-${var.environment}"
  description = "Правила безопасности для control plane Managed Kubernetes"
  network_id  = yandex_vpc_network.main.id

  ingress {
    protocol          = "TCP"
    description       = "Доступ к Kubernetes API (HTTPS)"
    port              = 443
    v4_cidr_blocks    = var.allowed_admin_cidrs
  }

  ingress {
    protocol          = "TCP"
    description       = "Служебные порты API и webhooks"
    port              = 6443
    v4_cidr_blocks    = [var.subnet_cidr_a, var.subnet_cidr_b]
  }

  ingress {
    protocol          = "TCP"
    description       = "Проверки состояния балансировщика Yandex Cloud"
    predefined_target = "loadbalancer_healthchecks"
    from_port         = 0
    to_port           = 65535
  }

  egress {
    protocol       = "ANY"
    description    = "Исходящий трафик до узлов кластера"
    v4_cidr_blocks = [var.subnet_cidr_a, var.subnet_cidr_b]
  }
}

resource "yandex_vpc_security_group" "k8s_nodes" {
  name        = "k8s-nodes-sg-${var.environment}"
  description = "Правила безопасности для worker-узлов (CPU и GPU)"
  network_id  = yandex_vpc_network.main.id

  ingress {
    protocol          = "ANY"
    description       = "Внутреннее взаимодействие подов и узлов"
    predefined_target = "self_security_group"
  }

  ingress {
    protocol          = "TCP"
    description       = "Внутренний трафик от балансировщика к NodePort"
    predefined_target = "loadbalancer_healthchecks"
    from_port         = 30000
    to_port           = 32767
  }

  ingress {
    protocol       = "ICMP"
    description    = "Диагностика связности внутри VPC"
    v4_cidr_blocks = ["10.0.0.0/8"]
  }

  egress {
    protocol       = "ANY"
    description    = "Выход в интернет через NAT (реестр образов, Object Storage)"
    v4_cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "yandex_vpc_security_group" "ingress" {
  name        = "credit-scoring-ingress-sg-${var.environment}"
  description = "Публичный вход HTTP/HTTPS на Ingress Controller"
  network_id  = yandex_vpc_network.main.id

  ingress {
    protocol       = "TCP"
    description    = "HTTPS трафик клиентов"
    port           = 443
    v4_cidr_blocks = ["0.0.0.0/0"]
  }

  ingress {
    protocol       = "TCP"
    description    = "HTTP трафик (редирект на HTTPS)"
    port           = 80
    v4_cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    protocol       = "TCP"
    description    = "Проксирование на worker-узлы"
    from_port      = 30000
    to_port        = 32767
    v4_cidr_blocks = [var.subnet_cidr_a, var.subnet_cidr_b]
  }
}

resource "yandex_vpc_security_group" "monitoring" {
  name        = "credit-scoring-monitoring-sg-${var.environment}"
  description = "Ограниченный доступ к Prometheus, Grafana и Loki"
  network_id  = yandex_vpc_network.main.id

  ingress {
    protocol       = "TCP"
    description    = "Grafana UI из административной сети"
    port           = 3000
    v4_cidr_blocks = var.allowed_admin_cidrs
  }

  ingress {
    protocol       = "TCP"
    description    = "Prometheus scrape внутри VPC"
    port           = 9090
    v4_cidr_blocks = [var.subnet_cidr_a, var.subnet_cidr_b]
  }

  ingress {
    protocol       = "TCP"
    description    = "Loki push API внутри VPC"
    port           = 3100
    v4_cidr_blocks = [var.subnet_cidr_a, var.subnet_cidr_b]
  }

  egress {
    protocol       = "ANY"
    description    = "Сбор метрик и отправка алертов"
    v4_cidr_blocks = [var.subnet_cidr_a, var.subnet_cidr_b]
  }
}
