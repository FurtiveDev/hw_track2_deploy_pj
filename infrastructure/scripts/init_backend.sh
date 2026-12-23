#!/usr/bin/env bash
set -euo pipefail

ENV="${1:-staging}"
if [[ "$ENV" != "staging" && "$ENV" != "production" ]]; then
  echo "Использование: bash infrastructure/scripts/init_backend.sh [staging|production]"
  exit 1
fi

: "${AWS_ACCESS_KEY_ID:?Установите AWS_ACCESS_KEY_ID для Yandex Object Storage}"
: "${AWS_SECRET_ACCESS_KEY:?Установите AWS_SECRET_ACCESS_KEY для Yandex Object Storage}"

STATE_BUCKET="credit-scoring-mlops-tfstate-${ENV}"

# Предварительный bootstrap бакета для remote state (разрывает циклическую зависимость)
if command -v yc >/dev/null 2>&1; then
  if ! yc storage bucket get --name "${STATE_BUCKET}" >/dev/null 2>&1; then
    echo "Создание bootstrap-бакета ${STATE_BUCKET}..."
    yc storage bucket create --name "${STATE_BUCKET}" --default-storage-class standard
  fi
else
  echo "Внимание: yc CLI не найден; убедитесь, что бакет ${STATE_BUCKET} создан заранее."
fi

cd "infrastructure/environments/${ENV}"
terraform init -reconfigure

# Импорт bootstrap-бакета в state, чтобы первый apply не падал с BucketAlreadyOwnedByYou
if ! terraform state show module.storage.yandex_storage_bucket.tf_state >/dev/null 2>&1; then
  echo "Импорт ${STATE_BUCKET} в Terraform state (выполните после создания tfvars)..."
  echo "Команда: terraform import module.storage.yandex_storage_bucket.tf_state ${STATE_BUCKET}"
fi

terraform validate
echo "Terraform backend и валидация завершены для окружения: ${ENV}"
