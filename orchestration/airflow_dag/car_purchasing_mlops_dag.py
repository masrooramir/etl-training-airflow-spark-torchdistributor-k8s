import os
from datetime import datetime, timedelta
from airflow import DAG
from airflow.providers.cncf.kubernetes.operators.spark_kubernetes import SparkKubernetesOperator

MINIO_HOST = os.getenv("MINIO_HOST", "minio-service.storage.svc.cluster.local")
MINIO_PORT = os.getenv("MINIO_PORT", "9000")


# Shared Spark & MinIO S3A configuration for all Medallion pipeline stages
SPARK_S3A_CONF = {
    "spark.executor.instances": "2",
    "spark.driver.memory": "512m",
    "spark.executor.memory": "512m",
    "spark.kubernetes.driver.request.cores": "250m",
    "spark.kubernetes.executor.request.cores": "250m",
    "spark.kubernetes.container.image.pullPolicy": "IfNotPresent",
    "spark.hadoop.fs.s3a.endpoint": f"http://{MINIO_HOST}:{MINIO_PORT}",
    "spark.hadoop.fs.s3a.access.key": os.getenv("MINIO_ACCESS_KEY", "masroor"),
    "spark.hadoop.fs.s3a.secret.key": os.getenv("MINIO_SECRET_KEY", "masroor123"),
    "spark.hadoop.fs.s3a.path.style.access": "true",
    "spark.hadoop.fs.s3a.impl": "org.apache.hadoop.fs.s3a.S3AFileSystem",
    "spark.hadoop.fs.s3a.connection.ssl.enabled": "false",
}


def build_spark_application_spec(app_name: str, main_script: str, py_files: list | None = None) -> dict:
    """Generates a Kubernetes SparkApplication CRD manifest for SparkKubernetesOperator."""
    spec = {
        "type": "Python",
        "pythonVersion": "3",
        "mode": "cluster",
        "image": "spark-s3:3.5.3",
        "imagePullPolicy": "IfNotPresent",
        "mainApplicationFile": main_script,
        "sparkVersion": "3.5.3",
        "restartPolicy": {"type": "Never"},
        "sparkConf": SPARK_S3A_CONF,
        "driver": {
            "cores": 1,
            "coreLimit": "500m",
            "memory": "512m",
            "serviceAccount": "spark",
            "labels": {"version": "3.5.3", "pipeline": "car-purchasing-mlops"},
        },
        "executor": {
            "cores": 1,
            "instances": 2,
            "memory": "512m",
            "labels": {"version": "3.5.3", "pipeline": "car-purchasing-mlops"},
        },
    }
    if py_files:
        spec["deps"] = {"pyFiles": py_files}

    return {
        "apiVersion": "sparkoperator.k8s.io/v1beta2",
        "kind": "SparkApplication",
        "metadata": {
            "name": f"{app_name}-{{{{ ts_nodash | lower }}}}",
            "namespace": "spark-jobs",
        },
        "spec": spec,
    }


default_args = {
    "owner": "masroor",
    "depends_on_past": False,
    "email_on_failure": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

with DAG(
    dag_id="car_purchasing_medallion_mlops",
    default_args=default_args,
    description="End-to-End Medallion Lakehouse & Distributed ANN MLOps Pipeline on Kubernetes",
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,

    tags=["mlops", "spark", "pytorch", "minio", "medallion"],
) as dag:

    # Stage 1: Bronze -> Silver (Feature Engineering, Encoding & [0, 1] MinMax Scaling)
    bronze_to_silver_etl = SparkKubernetesOperator(
        watch=True,
        do_xcom_push=False,
        task_id="bronze_to_silver_transform",
        namespace="spark-jobs",
        application_file=build_spark_application_spec(
            app_name="car-purchasing-transform",
            main_script="s3a://script/transform.py",
        ),
    )

    # Stage 2: Silver -> Gold (Distributed PyTorch ANN Hyperparameter Training)
    silver_to_gold_training = SparkKubernetesOperator(
        watch=True,
        do_xcom_push=False,
        task_id="distributed_ann_training",
        namespace="spark-jobs",
        application_file=build_spark_application_spec(
            app_name="car-purchasing-train",
            main_script="s3a://script/training.py",
            py_files=["s3a://script/model.py"],
        ),
    )

    # Stage 3: Gold Model Fusion (R2-Weighted Ensemble & Batch Predictions)
    gold_model_fusion = SparkKubernetesOperator(
        watch=True,
        do_xcom_push=False,
        task_id="gold_model_fusion_inference",
        namespace="spark-jobs",
        application_file=build_spark_application_spec(
            app_name="car-purchasing-fusion",
            main_script="s3a://script/model_fusion.py",
            py_files=["s3a://script/model.py"],
        ),
    )

    # Orchestrate Medallion DAG Dependencies
    bronze_to_silver_etl >> silver_to_gold_training >> gold_model_fusion
