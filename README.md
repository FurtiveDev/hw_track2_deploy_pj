# Кредитный скоринг: развертывание и MLOps-пайплайн

Итоговый проект по курсу "Автоматизация процессов доставки и развертывания моделей машинного обучения" (магистратура НИЯУ МИФИ / SkillFactory, 3 семестр, Трек 2).

Репозиторий содержит сервис оценки вероятности дефолта (PD) на датасете Default of Credit Card Clients (UCI) и инфраструктуру вокруг него: обучение табличной нейросети на PyTorch и экспорт в ONNX, описание облака на Terraform (Yandex Cloud), Docker-образы и манифесты Kubernetes, пайплайны GitHub Actions, стек мониторинга (Prometheus, Grafana, Loki, Alertmanager), проверку дрифта данных и DAG переобучения в Airflow.

## Архитектура

```text
Клиенты / Браузер
    |
    v
Nginx Ingress (TLS, /api rewrite, Canary) + Nginx Frontend (port 8080, non-root)
    |
    v
FastAPI PD Scoring Service (port 8000, non-root, readOnlyRootFilesystem)
  |-- A/B-роутер: v1 (ONNX FP32) / v2 (ONNX INT8) / gb (GradientBoosting)
  |-- Логи в JSON -> Promtail -> Loki -> Grafana
  |-- Метрики /metrics -> Prometheus -> Alertmanager (регламент в monitoring/RUNBOOK.md)
  |-- Дополнительно: манифесты Redis и Istio VirtualService
    |
    v
Drift Monitor (Evidently AI / PSI + KS) -> drift_summary.json -> Airflow DAG
  |-- check_data_drift -> retrain_model (K8s Pod + PVC) -> validate_new_model -> canary
```

## Этап 1. Модель PyTorch, экспорт в ONNX и бенчмарки

Для задачи скоринга используется табличная нейросеть `CreditScoringNN` (MLP `40 - 128 - 64 - 32 - 1` с LayerNorm, ReLU и Dropout 0.2). Данные разбиты стратифицированно: `train` 19 200 (64%), `val` 4 800 (16%) и отложенный `test` 6 000 (20%, тот же `random_state=42`, на котором ранее оценивался `GradientBoosting` с ROC-AUC 0.780 и F1 0.47). Чекпойнт (`val ROC-AUC = 0.7751`) и порог классификации (`0.27`, дает `F1 = 0.5239` на `test`) подбирались на валидации.

| Вариант | Размер (КБ) | Test ROC-AUC | F1 (@0.5) | Max diff vs PyTorch | p50 batch=1 (мс) | Throughput batch=256 (1 поток) |
|---|---:|---:|---:|---:|---:|---:|
| `pytorch_fp32` | 68.09 | 0.7719 | 0.4684 | 0.00e+00 | 0.171 | 648 836 /с |
| `onnx_fp32` | 64.57 | 0.7719 | 0.4684 | 1.19e-07 | 0.026 | 913 057 /с |
| `onnx_int8` | 24.02 | 0.7696 | 0.4724 | 2.43e-01 | 0.035 | 1 112 447 /с |
| `onnx_pruned` (30%) | 64.57 | 0.7694 | 0.4781 | 1.28e-01 | 0.026 | 855 093 /с |

![Сравнение инференса PyTorch FP32 и ONNX вариантов на CPU](benchmarks/benchmark_charts.png)

Что показали замеры на CPU:

- ONNX FP32 полностью совпадает с PyTorch FP32 по выходам (`max_abs_diff = 1.19e-07`), но ускоряет одиночный инференс (`batch=1`) в 6.6 раза: с 0.171 мс до 0.026 мс.
- Квантизация в INT8 сжимает модель в 2.69 раза относительно ONNX FP32 и поднимает пропускную способность на `batch=256` до 1 112 447 объектов/с. При этом на отдельных заявках вероятность может расходиться до 0.243, поэтому `v2` выводится через A/B-тестирование и канареечный релиз, а не полной заменой сразу.
- На небольших табличных батчах 1 поток CPU работает быстрее 4 потоков (меньше накладных расходов на синхронизацию), поэтому в сервисе `src/api/app.py` выставлено `intra_op_num_threads=1`.
- Опциональный GPU-пул `gpu-standard-v2` (NVIDIA T4, масштабирование от 0 узлов) описан в Terraform и разобран аналитически в `benchmarks/benchmark_report.md`.

## Этапы 2-4. Инфраструктура, контейнеры, Kubernetes и CI/CD

### Terraform (`infrastructure/`)
Инфраструктура для Yandex Cloud разделена на 4 модуля (`network`, `kubernetes`, `storage`, `monitoring`) и два окружения (`staging`, `production`), всего 20 `.tf`-файлов под `terraform >= 1.6.0`. Настроены многозонный кластер Kubernetes, KMS-шифрование секретов и бакетов Object Storage, группы безопасности и Helm-провайдер для стека мониторинга.

Для первичного создания бакета под удаленный state нужно один раз выполнить скрипт инициализации:

```bash
bash infrastructure/scripts/init_backend.sh staging
```

Для проверки конфигурации без установленного CLI Terraform есть скрипт `python infrastructure/scripts/validate_terraform.py`.

### Docker и Kubernetes (`deployment/`)
- Для инференс-сервиса используется отдельный `requirements-runtime.txt` без `torch`, `mlflow`, `evidently` и тестовых пакетов. Сборка `Dockerfile` / `deployment/docker/Dockerfile.backend` идет в 3 стадии (`builder`, `dvc`, финальный non-root образ).
- Отдельно собраны `Dockerfile.frontend` (на `nginx-unprivileged`) и `Dockerfile.trainer` для задач переобучения.
- Локальный стек поднимается через `deployment/docker/docker-compose.yml`.
- В `deployment/kubernetes/` лежат манифесты для namespace `credit-scoring` и `ml-training` (с политикой `pod-security: restricted`): деплойменты `v1` и `v2` с пробами и `readOnlyRootFilesystem`, frontend, сервисы, Nginx Ingress (с rewrite `/api` и канареечным роутингом), HPA (`min=2`, `max=10`), NetworkPolicy, PDB, общий PVC `credit-scoring-models-pvc` под артефакты моделей, а также дополнительные манифесты для Istio и Redis.

### CI/CD (`.github/workflows/`)
Настроено 5 пайплайнов GitHub Actions:
- `build-and-test.yml` - линтинг (`flake8`, `black`), валидация Terraform и DVC, тесты (`pytest`), сканирование безопасности (`bandit`, `Trivy`), сборка и публикация образов в GHCR.
- `deploy-staging.yml` - автоматический деплой в staging после успешной сборки.
- `deploy-production.yml` - деплой в production с проверкой уровня 5xx по Prometheus и откатом при деградации.
- `canary-release.yml` - поэтапный перевод трафика `10% -> 50% -> 100%` через canary Ingress с проверкой готовности подов и метрик ошибок.
- `rollback.yml` - ручной откат к нужным ревизиям backend и frontend.

Необходимые секреты в настройках репозитория (GitHub Actions Secrets):

| Секрет | Назначение |
|---|---|
| `KUBECONFIG_STAGING` | Base64-кодированный kubeconfig staging-кластера |
| `KUBECONFIG_PROD` | Base64-кодированный kubeconfig production-кластера |
| `PROMETHEUS_URL` | Адрес Prometheus для проверки SLO при релизах |
| `DVC_AWS_ACCESS_KEY_ID` | Ключ доступа к Yandex Object Storage (DVC remote) |
| `DVC_AWS_SECRET_ACCESS_KEY` | Секретный ключ доступа к Yandex Object Storage (DVC remote) |

## Этапы 5-7. Наблюдаемость, дрифт и переобучение

- **Сервис FastAPI (`src/api/`)**: одновременно держит `v1` (ONNX FP32), `v2` (ONNX INT8) и `gb` (GradientBoosting). Поддерживает A/B-роутинг по весам и по заголовку `X-Client-Id`, принудительный выбор версии через `X-Model-Version`, пакетный эндпоинт `/predict/batch`, статистику `/ab/stats`, метрики `/metrics` (включая учет 422 и 5xx) и логирование в JSON.
- **Мониторинг (`monitoring/`)**: настроены источники данных Prometheus и Loki, дашборд Grafana на 9 панелей, правила алертов для Prometheus и Loki (`loki-alert-rules.yml`), а также регламент реагирования `monitoring/RUNBOOK.md`.
- **Мониторинг дрифта (`monitoring/drift_monitor.py`)**: сравнивает эталонный и текущий срезы из тестовой выборки (3000 против 3000 строк) через `evidently` (на `pandas < 3.0`), а при несовместимости версии `pandas` переключается на расчет PSI и теста Колмогорова-Смирнова на `scipy`. На прогоне с искусственным сдвигом данных зафиксирован дрифт у 6 из 13 признаков (46.15%, макс. PSI 0.2603), дрифт предсказаний PSI 0.0599 и падение ROC-AUC с 0.7860 до 0.7062 (-0.0798), после чего выставляется флаг `retrain_recommended: true`. Для запуска без сдвига есть флаг `--no-simulate-drift`.
- **Переобучение (`scripts/orchestration/retraining_dag.py`)**: Airflow DAG `credit_scoring_retraining` читает результат проверки дрифта, при необходимости запускает обучение в поде namespace `ml-training` с общим PVC `credit-scoring-models-pvc`, проверяет качество новой модели (порог `MIN_ROC_AUC_GATE=0.75`) и запускает канареечное обновление.

## Запуск и проверка

```bash
# 1. Установка зависимостей (для нативного Evidently лучше использовать Python 3.12 и pandas < 3)
pip install -r requirements.txt

# 2. Обучение нейросети, экспорт в ONNX и замер производительности
python scripts/model_training/train_nn.py
python scripts/model_training/onnx_conversion.py
python scripts/model_training/benchmark_inference.py

# 3. Проверка дрифта данных (можно передать --no-simulate-drift)
python monitoring/drift_monitor.py

# 4. Проверка Terraform
python infrastructure/scripts/validate_terraform.py

# 5. Тесты и стиль кода
pytest tests -v
flake8 src tests scripts monitoring --config=.flake8
black --check --line-length=100 src tests scripts monitoring

# 6. Сборка контейнеров
docker build -t credit-scoring-backend:latest -f deployment/docker/Dockerfile.backend .
docker build -t credit-scoring-frontend:latest -f deployment/docker/Dockerfile.frontend .
docker build -t credit-scoring-trainer:latest -f deployment/docker/Dockerfile.trainer .

# 7. Локальный запуск всего стека
docker compose -f deployment/docker/docker-compose.yml up --build
```
