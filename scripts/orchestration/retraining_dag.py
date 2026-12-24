# -*- coding: utf-8 -*-
"""Airflow DAG для регулярного и drift-triggered переобучения модели кредитного скоринга."""

import json
import os
from datetime import datetime, timedelta, timezone

DRIFT_SUMMARY_DEFAULT = os.getenv(
    "DRIFT_SUMMARY_PATH", "monitoring/reports/drift_summary.json"
)
MIN_ROC_AUC_GATE = float(os.getenv("MIN_ROC_AUC_GATE", "0.75"))
SHARED_MODELS_DIR = os.getenv("SHARED_MODELS_DIR", "models")


def check_drift_task(
    summary_path: str = DRIFT_SUMMARY_DEFAULT, force_retrain: bool = False
) -> str:
    """Решает, запускать ли переобучение, по отчету дрифта или флагу force_retrain."""
    if force_retrain:
        return "retrain_model"
    if not os.path.isfile(summary_path):
        return "retrain_model"
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    if summary.get("retrain_recommended", False):
        return "retrain_model"
    if float(summary.get("drift_share", 0.0)) >= 0.30:
        return "retrain_model"
    return "skip_retraining"


def validate_new_model_task(
    metrics_path: str = os.path.join(SHARED_MODELS_DIR, "nn_metrics.json"),
    min_roc_auc: float = MIN_ROC_AUC_GATE,
) -> dict:
    """Quality gate перед canary-развертыванием новой версии модели."""
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    roc_auc = float(metrics["metrics_threshold_0_5"]["roc_auc"])
    if roc_auc < min_roc_auc:
        raise ValueError(
            f"Quality gate failed: ROC-AUC {roc_auc:.4f} < {min_roc_auc:.4f}"
        )
    version_tag = f"nn-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M')}"
    return {"approved": True, "roc_auc": roc_auc, "model_version": version_tag}


def _branch_callable(**context):
    dag_run = context.get("dag_run")
    conf = getattr(dag_run, "conf", None) or {}
    force = bool(conf.get("force_retrain", False))
    summary_path = conf.get("drift_summary_path", DRIFT_SUMMARY_DEFAULT)
    return check_drift_task(summary_path=summary_path, force_retrain=force)


def _validate_callable(**context):
    return validate_new_model_task()


def build_dag():
    """Создает Airflow DAG при наличии apache-airflow (без Variable.get при парсинге)."""
    from airflow import DAG
    from airflow.operators.empty import EmptyOperator
    from airflow.operators.python import BranchPythonOperator, PythonOperator
    from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator
    from kubernetes.client import models as k8s

    # Общий PVC передает обученные артефакты и nn_metrics.json в задачу валидации
    models_volume = k8s.V1Volume(
        name="shared-models",
        persistent_volume_claim=k8s.V1PersistentVolumeClaimVolumeSource(
            claim_name="credit-scoring-models-pvc"
        ),
    )
    models_mount = k8s.V1VolumeMount(name="shared-models", mount_path="/shared/models")

    default_args = {
        "owner": "ml-platform-team",
        "depends_on_past": False,
        "start_date": datetime(2026, 1, 1),
        "retries": 2,
        "retry_delay": timedelta(minutes=5),
    }

    with DAG(
        dag_id="credit_scoring_retraining",
        default_args=default_args,
        description="Automated weekly and drift-triggered retraining pipeline",
        schedule=timedelta(weeks=1),
        catchup=False,
        tags=["mlops", "retraining", "credit-scoring"],
    ) as dag:
        check_drift = BranchPythonOperator(
            task_id="check_data_drift",
            python_callable=_branch_callable,
        )

        skip_retraining = EmptyOperator(task_id="skip_retraining")

        retrain_cmd = (
            "python scripts/model_training/train_nn.py --models-dir /shared/models && "
            "python scripts/model_training/onnx_conversion.py --models-dir /shared/models"
        )
        retrain_model = KubernetesPodOperator(
            task_id="retrain_model",
            namespace="ml-training",
            image=(
                "{{ var.value.get('trainer_image', "
                "'ghcr.io/furtivedev/credit-scoring-trainer:latest') }}"
            ),
            arguments=["bash", "-c", retrain_cmd],
            name="retrain-model-pod",
            is_delete_operator_pod=True,
            get_logs=True,
            security_context=k8s.V1PodSecurityContext(
                run_as_non_root=True,
                run_as_user=1001,
                run_as_group=1001,
                fs_group=1001,
                seccomp_profile=k8s.V1SeccompProfile(type="RuntimeDefault"),
            ),
            container_security_context=k8s.V1SecurityContext(
                allow_privilege_escalation=False,
                capabilities=k8s.V1Capabilities(drop=["ALL"]),
            ),
            volumes=[models_volume],
            volume_mounts=[models_mount],
            env_vars={
                "MLFLOW_TRACKING_URI": (
                    "{{ var.value.get('mlflow_tracking_uri', 'http://mlflow:5000') }}"
                ),
                "DVC_REMOTE_URL": (
                    "{{ var.value.get('dvc_remote_url', "
                    "'s3://credit-scoring-mlops-dvc-production') }}"
                ),
            },
        )

        validate_model = PythonOperator(
            task_id="validate_new_model",
            python_callable=_validate_callable,
        )

        # bitnami/kubectl:1.30 уже имеет entrypoint ["kubectl"], поэтому не дублируем
        deploy_canary = KubernetesPodOperator(
            task_id="deploy_canary_release",
            namespace="credit-scoring",
            image="{{ var.value.get('deployer_image', 'bitnami/kubectl:1.30') }}",
            arguments=[
                "annotate",
                "ingress",
                "credit-scoring-ingress-canary",
                "nginx.ingress.kubernetes.io/canary-weight=10",
                "--overwrite",
                "-n",
                "credit-scoring",
            ],
            name="deploy-canary-pod",
            is_delete_operator_pod=True,
            get_logs=True,
            security_context=k8s.V1PodSecurityContext(
                run_as_non_root=True,
                run_as_user=1001,
                seccomp_profile=k8s.V1SeccompProfile(type="RuntimeDefault"),
            ),
            container_security_context=k8s.V1SecurityContext(
                allow_privilege_escalation=False,
                capabilities=k8s.V1Capabilities(drop=["ALL"]),
            ),
        )

        notify_status = EmptyOperator(
            task_id="notify_status",
            trigger_rule="none_failed_min_one_success",
        )

        check_drift >> [retrain_model, skip_retraining]
        retrain_model >> validate_model >> deploy_canary >> notify_status
        skip_retraining >> notify_status

    return dag


try:
    import airflow  # noqa: F401

    dag = build_dag()
except ImportError:
    dag = None
