# Промышленное развертывание кредитной скоринговой системы с полным MLOps-циклом

Итоговый проект по дисциплине "Автоматизация процессов доставки и развертывания моделей машинного обучения" (магистратура НИЯУ МИФИ / SkillFactory, 3 семестр, Трек 2).

Проект развивает базовый пайплайн скоринга вероятности дефолта (PD) на датасете Default of Credit Card Clients (UCI) до промышленной архитектуры: нейросеть PyTorch с экспортом и оптимизацией в ONNX, модульный Terraform >= 1.6.0 для Yandex Cloud, легкие многостадийные Docker-образы (с DVC и веб-интерфейсом), манифесты Kubernetes (PSA restricted, HPA, NetworkPolicy, PDB, Ingress rewrite), 5 workflow GitHub Actions, стек наблюдаемости Prometheus + Grafana + Loki + Alertmanager, мониторинг дрифта и деградации модели (Evidently AI с резервным PSI/KS-движком), A/B-роутинг в FastAPI и Airflow DAG переобучения.

## Архитектура

```text
Клиенты / Браузер
    |
    v
Nginx Ingress (TLS, /api rewrite, Canary weights) + Nginx Frontend (port 8080, non-root)
    |
    v
FastAPI PD Scoring Service (port 8000, non-root, readOnlyRootFilesystem)
  |-- A/B Router: v1 (ONNX FP32) / v2 (ONNX INT8) / gb (GradientBoosting)
  |-- Middleware учета HTTP-ошибок (422 / 5xx) в Prometheus
  |-- Structured JSON logs -> Promtail -> Loki (с ruler alert rules) -> Grafana
  |-- /metrics -> Prometheus -> Alertmanager -> RUNBOOK.md
  |-- Опциональные манифесты: Redis cache, Istio VirtualService
    |
    v
Drift Monitor (Evidently AI / PSI + KS) -> drift_summary.json -> Airflow DAG
  |-- check_data_drift -> retrain_model (ml-training K8s Pod + PVC) -> validate_new_model -> canary
```

## Этап 1: PyTorch NN, ONNX и бенчмарки

Табличная модель `CreditScoringNN` (MLP `40 - 128 - 64 - 32 - 1`, LayerNorm, ReLU, Dropout 0.2) обучена без утечки тестовой выборки: стратифицированное разбиение `train` 19 200 (64%) / `val` 4 800 (16%) / `test` 6 000 (20%, тот же holdout `random_state=42`, что и у `GradientBoosting` из части 1: ROC-AUC 0.780, F1 0.47). Выбор чекпойнта (`val ROC-AUC = 0.7751`) и подбор порога F1 (`0.27`, `F1@0.27 = 0.5239` на `test`) выполнены строго на `val`.

| Вариант | Размер (КБ) | Test ROC-AUC | F1 (@0.5) | Max diff vs PyTorch | p50 batch=1 (мс) | Throughput batch=256 (1 поток) |
|---|---:|---:|---:|---:|---:|---:|
| `pytorch_fp32` | 68.09 | 0.7719 | 0.4684 | 0.00e+00 | 0.171 | 648 836 /с |
| `onnx_fp32` | 64.57 | 0.7719 | 0.4684 | 1.19e-07 | 0.026 | 913 057 /с |
| `onnx_int8` | 24.02 | 0.7696 | 0.4724 | 2.43e-01 | 0.035 | 1 112 447 /с |
| `onnx_pruned` (30%) | 64.57 | 0.7694 | 0.4781 | 1.28e-01 | 0.026 | 855 093 /с |

![Сравнение инференса PyTorch FP32 и ONNX вариантов на CPU](benchmarks/benchmark_charts.png)

Основные выводы из замеров на локальном CPU (12 логических ядер, Python 3.14.7, PyTorch 2.15.0+cpu, ONNX Runtime 1.32.0):

- Численная эквивалентность PyTorch FP32 и ONNX FP32 подтверждена (`max_abs_diff = 1.19e-07`, порог `1e-4`).
- ONNX FP32 снижает медианную задержку `batch=1` в 6.6 раза (с 0.171 мс до 0.026 мс).
- Динамическая квантизация INT8 уменьшает размер файла в 2.69 раза относительно ONNX FP32 (в 2.83 раза относительно `.pt`) и повышает throughput на `batch=256` до 1 112 447 объектов/с. Ограничение: при близком ROC-AUC максимальное точечное расхождение вероятности составляет `0.2430`, поэтому перед полным переводом пограничных кредитных заявок на `v2` рекомендуется калибровка или A/B-проверка.
- На малых табличных матрицах 1 поток CPU работает быстрее 4 потоков (0.026 мс против 0.027 мс для `onnx_fp32` и 0.035 мс против 0.048 мс для `onnx_int8` на `batch=1`), поэтому в `src/api/app.py` зафиксировано `intra_op_num_threads=1`.
- GPU `gpu-standard-v2` (NVIDIA T4) описан в Terraform как опциональный пул с масштабированием от 0 узлов (аналитическая оценка, локальный узел без CUDA). Подробности в `benchmarks/benchmark_report.md`.

## Этапы 2-4: Terraform, Docker, Kubernetes и CI/CD

### Terraform (`infrastructure/`)
- 4 модуля (`network`, `kubernetes`, `storage`, `monitoring`), 2 окружения (`staging` и `production`), 20 `.tf`-файлов, `required_version = ">= 1.6.0"`.
- В обоих окружениях настроен `provider "helm"` (привязан к `module.kubernetes`) с `depends_on = [module.kubernetes]`, многозонное размещение узлов (`secondary_subnet_id`), KMS-шифрование секретов Kubernetes и бакетов Object Storage, роль `kms.keys.encrypterDecrypter` для `storage_sa`, security groups и `ingress/monitoring` SG IDs в outputs.
- **Bootstrap remote state**: чтобы разорвать циклическую зависимость (бакет `tfstate` как backend до первого `apply`), сначала запустите `bash infrastructure/scripts/init_backend.sh staging` (или `production`). Скрипт создаст бакет через `yc storage bucket create`, выполнит `terraform init -reconfigure` и `terraform validate`.
- Статическая проверка без установленного `terraform`: `python infrastructure/scripts/validate_terraform.py`.

### Docker и Kubernetes (`deployment/`)
- Легковесный `requirements-runtime.txt` (без `torch`, CUDA, `mlflow`, `evidently`, `pytest`) используется в 3-стадийном `Dockerfile` и `deployment/docker/Dockerfile.backend` (стадии: `builder`, `dvc`, non-root `final`).
- Для обучения в Airflow добавлен `deployment/docker/Dockerfile.trainer`.
- 2-стадийный `Dockerfile.frontend` на `nginx-unprivileged` и `docker-compose.yml` (c `condition: service_healthy` и монтированием `loki-alert-rules.yml`).
- В `deployment/kubernetes/`: namespace `credit-scoring` и `ml-training` (оба с `pod-security: restricted`), ConfigMap, Secret template (подключен как optional `secretRef`), Deployments `v1` и `v2` (оба со `startupProbe`, `readinessProbe`, `livenessProbe`, `readOnlyRootFilesystem`), Frontend (`readOnlyRootFilesystem` + `emptyDir`), Services (`v1`, `v2`, `all` для Istio subsets), Nginx Ingress с regex-rewrite `/api(/|$)(.*) -> /$2` и Canary, HPA (`min=2`, `max=10`), NetworkPolicy (включая UDP и TCP 53 для DNS), v1-scoped PDB, PVC `credit-scoring-models-pvc` и опциональные Istio и Redis (PSA restricted-совместимый; клиент Redis в API пока не подключен и вынесен в следующий этап).

### CI/CD (`.github/workflows/`)
5 workflow: `build-and-test.yml`, `deploy-staging.yml`, `deploy-production.yml`, `canary-release.yml`, `rollback.yml`.
- `flake8` и `black --check --line-length=100` проверяют `src tests scripts monitoring` по `.flake8`.
- `Trivy` (fs и image) настроен на `exit-code: "1"` (CRITICAL/HIGH).
- Имена образов GHCR приводятся к lowercase; все `inputs` и `secrets` передаются через `env:`.
- `deploy-staging.yml` использует `github.event.workflow_run.head_sha`.
- `deploy-production.yml` проверяет 5xx SLO через Prometheus (`clamp_min(..., 1e-6)`) и откатывает и backend, и frontend.
- `canary-release.yml` применяет `ingress-canary.yaml` и проверяет `readyReplicas` + Prometheus error rate на каждом шаге `10% -> 50% -> 100%`.
- `rollback.yml` принимает раздельные `backend_revision` и `frontend_revision`.

### Требуемые GitHub Actions Secrets

| Секрет | Назначение |
|---|---|
| `KUBECONFIG_STAGING` | Base64-кодированный kubeconfig staging-кластера |
| `KUBECONFIG_PROD` | Base64-кодированный kubeconfig production-кластера |
| `PROMETHEUS_URL` | URL Prometheus для SLO-проверок в production и canary |
| `DVC_AWS_ACCESS_KEY_ID` | Ключ доступа к Yandex Object Storage (DVC remote) |
| `DVC_AWS_SECRET_ACCESS_KEY` | Секретный ключ доступа к Yandex Object Storage (DVC remote) |

## Этапы 5-7: Наблюдаемость, дрифт, A/B-роутинг и Airflow

- **FastAPI v2 (`src/api/`)**: одновременно обслуживает `v1` (ONNX FP32), `v2` (ONNX INT8) и `gb` (GradientBoosting). Поддерживает взвешенный и детерминированный по `X-Client-Id` A/B-роутинг, заголовок `X-Model-Version`, пакетный `/predict/batch` (также учитывается в `/ab/stats`), middleware учета 422 и необработанных 500 в Prometheus `/metrics` и JSON-логи.
- **Мониторинг и алертинг (`monitoring/`)**: явные `uid: Prometheus` и `uid: Loki` в `datasources.yml`, 9 панелей Grafana (фильтр `{endpoint="/predict"}` на задержках), 6 правил Prometheus, Loki ruler (`loki-alert-rules.yml`, `LogErrorSpike`) и регламент `monitoring/RUNBOOK.md` (все 7 алертов).
- **Мониторинг дрифта (`monitoring/drift_monitor.py`)**: поддерживает нативный `evidently` (на `pandas>=2.0,<3.0` в Docker/CI) и резервный движок PSI + KS с фиксацией реального текста исключения и флагом `--no-simulate-drift`. Эталон и текущий срез формируются строго из отложенной `test`-выборки (`3000` против `3000` строк). На локальной среде с `pandas 3.1.1` отчет честно помечен как `scipy_psi_ks_fallback` (`ImportError: infer_dtype_from_object`). На симулированном сдвиге: доля признаков с дрифтом **46.15%** (6 из 13: `LIMIT_BAL`, `AGE`, `PAY_0`, `pay_mean_delay`, `pay_max_delay`, `pay_late_count`), макс. PSI **0.2603**, `prediction_drift_psi` **0.0599**, concept drift **+0.0367** (`detected: true`), ROC-AUC упал с **0.7860** до **0.7062** (падение **0.0798**), `retrain_recommended: true`.
- **Airflow (`scripts/orchestration/retraining_dag.py`)**: DAG `credit_scoring_retraining` без вызовов `Variable.get()` при парсинге (используются Jinja-шаблоны `var.value.get(...)`). Переобучение запускается в namespace `ml-training` с общим PVC `credit-scoring-models-pvc` для передачи `nn_metrics.json` в quality gate (`MIN_ROC_AUC_GATE=0.75`) и последующего canary-релиза.

## Быстрый запуск и проверка

```bash
# 1. Установка зависимостей (для нативного Evidently рекомендуется Python 3.12 и pandas < 3)
pip install -r requirements.txt

# 2. Обучение NN (без утечки test), экспорт ONNX, оптимизация и бенчмарк
python scripts/model_training/train_nn.py
python scripts/model_training/onnx_conversion.py
python scripts/model_training/benchmark_inference.py

# 3. Проверка дрифта и деградации модели (или с --no-simulate-drift)
python monitoring/drift_monitor.py

# 4. Статическая проверка Terraform и bootstrap remote state
python infrastructure/scripts/validate_terraform.py
bash infrastructure/scripts/init_backend.sh staging

# 5. Полный набор тестов и проверка стиля
pytest tests -v
flake8 src tests scripts monitoring --config=.flake8
black --check --line-length=100 src tests scripts monitoring

# 6. Сборка образов backend, frontend и trainer
docker build -t credit-scoring-backend:latest -f deployment/docker/Dockerfile.backend .
docker build -t credit-scoring-frontend:latest -f deployment/docker/Dockerfile.frontend .
docker build -t credit-scoring-trainer:latest -f deployment/docker/Dockerfile.trainer .

# 7. Локальный стек (API, Frontend, Prometheus, Grafana, Loki, Promtail, Alertmanager)
docker compose -f deployment/docker/docker-compose.yml up --build
```
