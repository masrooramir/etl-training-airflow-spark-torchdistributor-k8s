import logging
import torch
import torch.nn as nn
from pyspark.sql import SparkSession

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("CarPurchaseModelFusion")


def download_artifact_from_s3(spark: SparkSession, s3_uri: str, local_path: str) -> None:
    """Downloads a checkpoint file from S3/MinIO to local storage via Spark Hadoop FS."""
    sc = spark.sparkContext
    jvm = sc._jvm
    hadoop_conf = sc._jsc.hadoopConfiguration()

    src_path = jvm.org.apache.hadoop.fs.Path(s3_uri)
    dst_path = jvm.org.apache.hadoop.fs.Path(f"file://{local_path}")
    fs = src_path.getFileSystem(hadoop_conf)
    fs.copyToLocalFile(False, src_path, dst_path, True)


def upload_artifact_to_s3(spark: SparkSession, local_path: str, s3_uri: str) -> None:
    """Uploads a local checkpoint file to S3/MinIO via Spark Hadoop FS."""
    sc = spark.sparkContext
    jvm = sc._jvm
    hadoop_conf = sc._jsc.hadoopConfiguration()

    src_path = jvm.org.apache.hadoop.fs.Path(f"file://{local_path}")
    dst_path = jvm.org.apache.hadoop.fs.Path(s3_uri)
    fs = dst_path.getFileSystem(hadoop_conf)
    fs.copyFromLocalFile(False, True, src_path, dst_path)


def main() -> None:
    spark = (
        SparkSession.builder
        .appName("CarPurchaseModelFusion")
        .getOrCreate()
    )
    spark.sparkContext.addPyFile("s3a://script/model.py")
    from model import CarPurchaseANN

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Running Model Fusion on device: %s", device)

    # 1. Fetch both trained checkpoints from Gold layer
    ckpt0_path = "/tmp/ann_model_0.pt"
    ckpt1_path = "/tmp/ann_model_1.pt"
    download_artifact_from_s3(spark, "s3a://gold/models/ann_model_0.pt", ckpt0_path)
    download_artifact_from_s3(spark, "s3a://gold/models/ann_model_1.pt", ckpt1_path)

    ckpt0 = torch.load(ckpt0_path, map_location=device)
    ckpt1 = torch.load(ckpt1_path, map_location=device)
    input_dim = ckpt0["input_dim"]

    model0 = CarPurchaseANN(input_dim).to(device)
    model1 = CarPurchaseANN(input_dim).to(device)
    model0.load_state_dict(ckpt0["model_state_dict"])
    model1.load_state_dict(ckpt1["model_state_dict"])
    model0.eval()
    model1.eval()

    # 2. Load Test dataset from Silver layer
    test_pdf = spark.read.parquet("s3a://silver/car_purchasing/test/").toPandas()
    X_test = torch.tensor(test_pdf["features"].tolist(), dtype=torch.float32, device=device)
    y_test = torch.tensor(test_pdf["label"].tolist(), dtype=torch.float32, device=device).unsqueeze(1)

    # 3. R2-Weighted Ensemble Prediction Fusion
    w0 = max(float(ckpt0["r2_score"]), 0.01)
    w1 = max(float(ckpt1["r2_score"]), 0.01)
    total_weight = w0 + w1

    with torch.no_grad():
        pred0 = model0(X_test)
        pred1 = model1(X_test)
        fused_preds = (w0 * pred0 + w1 * pred1) / total_weight

        criterion = nn.MSELoss()
        fused_mse = criterion(fused_preds, y_test).item()
        ss_res = torch.sum((y_test - fused_preds) ** 2)
        ss_tot = torch.sum((y_test - torch.mean(y_test)) ** 2)
        fused_r2 = (1.0 - (ss_res / ss_tot)).item()

    logger.info("Candidate 0 R2: %.4f | Candidate 1 R2: %.4f", ckpt0["r2_score"], ckpt1["r2_score"])
    logger.info("Fused Ensemble -> Test MSE: %.6f | Test R2: %.4f", fused_mse, fused_r2)

    # 4. Save R2-Weighted Parameter-Averaged Fused Checkpoint to Gold
    fused_state = {}
    for key in ckpt0["model_state_dict"]:
        fused_state[key] = (
            (w0 * ckpt0["model_state_dict"][key] + w1 * ckpt1["model_state_dict"][key]) / total_weight
        ).detach().cpu()

    fused_ckpt_path = "/tmp/fused_ann_model.pt"
    torch.save(
        {
            "input_dim": input_dim,
            "fusion_weights": {"model_0": w0 / total_weight, "model_1": w1 / total_weight},
            "model_state_dict": fused_state,
            "fused_mse": fused_mse,
            "fused_r2": fused_r2,
        },
        fused_ckpt_path,
    )
    upload_artifact_to_s3(spark, fused_ckpt_path, "s3a://gold/models/fused_ann_model.pt")
    logger.info("Saved fused model checkpoint to s3a://gold/models/fused_ann_model.pt")

    # 5. Write Batch Predictions Parquet Table to Gold
    test_pdf["predicted_scaled"] = fused_preds.detach().cpu().squeeze(1).numpy()
    predictions_sdf = spark.createDataFrame(
        test_pdf[["actual_amount", "label", "predicted_scaled"]]
    )
    predictions_sdf.coalesce(1).write.mode("overwrite").parquet("s3a://gold/predictions/fused_results/")
    logger.info("Saved fused predictions to s3a://gold/predictions/fused_results/")

    spark.stop()


if __name__ == "__main__":
    main()
