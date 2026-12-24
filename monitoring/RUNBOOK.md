# Runbook по реагированию на инциденты

Регламент действий дежурного инженера при срабатывании алертов Prometheus и Loki для сервиса кредитного скоринга.

## ServiceDown

- Симптом: цель `credit-scoring-api` недоступна более 1 минуты.
- Диагностика:
  1. Проверить статус подов: `kubectl get pods -n credit-scoring`.
  2. Проверить события и причину перезапуска: `kubectl describe pod <pod-name> -n credit-scoring`.
  3. Проверить логи последнего контейнера: `kubectl logs <pod-name> -n credit-scoring --previous`.
- Устранение: при ошибке нового релиза запустить workflow `Emergency Rollback` (`.github/workflows/rollback.yml`). При нехватке памяти проверить `OOMKilled` и скорректировать limits.

## HighErrorRate

- Симптом: доля ответов 5xx превышает 2% в течение 2 минут.
- Диагностика:
  1. В Grafana открыть панель "Распределение A/B-трафика" и проверить, связана ли ошибка с `v2`.
  2. В Loki выполнить фильтр `{job="credit-scoring-logs", level="ERROR"}`.
- Устранение: если ошибки идут из `v2`, перевести вес canary на `0` (`kubectl annotate ingress credit-scoring-ingress-canary nginx.ingress.kubernetes.io/canary-weight="0" --overwrite -n credit-scoring`). При общем сбое выполнить откат `kubectl rollout undo deployment/credit-scoring-backend -n credit-scoring`.

## HighLatencyP95

- Симптом: 95-й перцентиль задержки `/predict` превышает 250 мс в течение 5 минут.
- Диагностика:
  1. Проверить число реплик и состояние HPA: `kubectl get hpa -n credit-scoring`.
  2. Проверить загрузку CPU/памяти на нодах и наличие throttling.
- Устранение: при росте нагрузки дождаться масштабирования HPA или временно поднять `minReplicas`. Проверить, не переключен ли трафик на тяжелую модель без кэша Redis.

## DataDriftDetected

- Симптом: доля признаков с дрифтом (`pd_scoring_data_drift_share`) превышает 0.3.
- Диагностика:
  1. Открыть последний HTML-отчет `monitoring/reports/drift_report.html`.
  2. Изучить `monitoring/reports/drift_summary.json` (поля `drifted_features`, `max_psi`).
  3. Исключить ошибку в upstream ETL (изменение единиц измерения, пропуски, смена кодировки категорий).
- Устранение: если данные корректны, запустить Airflow DAG `credit_scoring_retraining` с флагом `trigger_reason=data_drift`.

## ModelPerformanceDecay

- Симптом: оцененный `pd_scoring_model_roc_auc` упал ниже 0.72.
- Диагностика:
  1. Сверить задержку поступления фактических меток дефолта.
  2. Сравнить метрики `v1` и `v2` через `GET /ab/stats` и отчет дрифта.
- Устранение: временно зафиксировать стабильную версию модели (`MODEL_VERSION_DEFAULT=gb` или `v1`), затем инициировать внеплановое переобучение и проверку на отложенной выборке.

## HighCPUUsage

- Симптом: потребление CPU контейнера выше 85% от 1 ядра более 5 минут.
- Диагностика: проверить RPS, размер batch-запросов на `/predict/batch` и состояние HPA.
- Устранение: проверить лимит размера batch, убедиться в использовании `intra_op_num_threads=1` для ONNX Runtime (по результатам бенчмарка 1 поток быстрее 4 на малых матрицах).

## LogErrorSpike

- Симптом: интенсивность сообщений уровня `ERROR` в Loki (`{job="credit-scoring-logs", level="ERROR"}`) превышает 0.5/с в течение 3 минут.
- Диагностика:
  1. Открыть в Grafana панель "Журнал ошибок приложения (Loki)" или выполнить запрос `{job="credit-scoring-logs", level="ERROR"} | json`.
  2. Определить, связан ли всплеск с конкретной `model_version` или ошибками валидации входных данных.
- Устранение: при ошибках новой версии модели выполнить откат canary (`canary-weight="0"`) или `Emergency Rollback`. При ошибках схемы данных проверить изменения на стороне вызывающего сервиса.
