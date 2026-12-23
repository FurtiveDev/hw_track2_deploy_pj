output "network_id" {
  value = yandex_vpc_network.main.id
}

output "subnet_a_id" {
  value = yandex_vpc_subnet.zone_a.id
}

output "subnet_b_id" {
  value = yandex_vpc_subnet.zone_b.id
}

output "k8s_cluster_sg_id" {
  value = yandex_vpc_security_group.k8s_cluster.id
}

output "k8s_nodes_sg_id" {
  value = yandex_vpc_security_group.k8s_nodes.id
}

output "ingress_sg_id" {
  value = yandex_vpc_security_group.ingress.id
}

output "monitoring_sg_id" {
  value = yandex_vpc_security_group.monitoring.id
}
