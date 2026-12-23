output "tf_state_bucket" {
  value = yandex_storage_bucket.tf_state.bucket
}

output "dvc_bucket" {
  value = yandex_storage_bucket.dvc_artifacts.bucket
}

output "mlflow_bucket" {
  value = yandex_storage_bucket.mlflow_artifacts.bucket
}

output "storage_access_key" {
  value     = yandex_iam_service_account_static_access_key.storage_key.access_key
  sensitive = true
}

output "storage_secret_key" {
  value     = yandex_iam_service_account_static_access_key.storage_key.secret_key
  sensitive = true
}
