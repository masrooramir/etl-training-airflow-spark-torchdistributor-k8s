import logging
import os
from typing import Any, Dict, List

import torch
import torch.nn as nn
from pyspark import SparkFiles
from pyspark.ml.torch.distributor import TorchDistributor
from pyspark.sql import SparkSession
from torch.utils.data import DataLoader, TensorDataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("CarPurchaseTraining")


def train_worker(
    model_source: str,
    train_features: List[List[float]],
    train_labels: List[float],
    test_features: List[List[float]],
    test_labels: List[float],
    epochs: int = 120,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
) -> Dict[str, Any]:
   
    namespace: Dict[str, Any] = {}
    exec(model_source, namespace)
    CarPurchaseANN = namespace["CarPurchaseANN"]

    rank = int(os.environ.get("RANK", "0"))
    torch.manual_seed(42 + rank)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Worker %d initialized on device: %s", rank, device)

    X_train = torch.tensor(train_features, dtype=torch.float32, device=device)
    y_train = torch.tensor(train_labels, dtype=torch.float32, device=device).unsqueeze(1)
    X_test = torch.tensor(test_features, dtype=torch.float32, device=device)
    y_test = torch.tensor(test_labels, dtype=torch.float32, device=device).unsqueeze(1)

    input_dim = X_train.shape[1]
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = CarPurchaseANN(input_dim).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            predictions = model(batch_x)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * batch_x.size(0)

        if epoch % 30 == 0 or epoch == 1:
            avg_loss = running_loss / len(X_train)
            logger.info(
                "[Worker %d] Epoch %03d/%d - Train MSE: %.6f",
                rank,
                epoch,
                epochs,
                avg_loss,
            )

    model.eval()
    with torch.no_grad():
        test_preds = model(X_test)
        test_mse = criterion(test_preds, y_test).item()
        ss_res = torch.sum((y_test - test_preds) ** 2)
        ss_tot = torch.sum((y_test - torch.mean(y_test)) ** 2)
        r2_score = (1.0 - (ss_res / ss_tot)).item()

    logger.info(
        "[Worker %d] Evaluation Complete - Test MSE: %.6f | Test R2: %.4f",
        rank,
        test_mse,
        r2_score,
    )

    cpu_state_dict = {k: v.detach().cpu().tolist() for k, v in model.state_dict().items()}

    return {
        "rank": rank,
        "device": str(device),
        "input_dim": input_dim,
        "state_dict": cpu_state_dict,
        "test_mse": test_mse,
        "r2_score": r2_score,
    }


def upload_artifact_to_s3(spark: SparkSession, local_path: str, s3_uri: str) -> None:
    """Copies a local checkpoint file to S3/MinIO using Spark's Hadoop FileSystem."""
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
        .appName("CarPurchaseDistributedANNTraining")
        .getOrCreate()
    )
    spark.sparkContext.addPyFile("s3a://script/model.py")

    with open(SparkFiles.get("model.py"), "r", encoding="utf-8") as model_file:
        model_source = model_file.read()

    logger.info("Loading scaled feature datasets from Silver layer...")
    train_pdf = spark.read.parquet("s3a://silver/car_purchasing/train/").toPandas()
    test_pdf = spark.read.parquet("s3a://silver/car_purchasing/test/").toPandas()

    train_X = train_pdf["features"].tolist()
    train_y = train_pdf["label"].tolist()
    test_X = test_pdf["features"].tolist()
    test_y = test_pdf["label"].tolist()

    model_configs = [
        {"epochs": 120, "learning_rate": 1e-3},
        {"epochs": 150, "learning_rate": 5e-4},
    ]

    use_gpu = torch.cuda.is_available()
    logger.info("Starting TorchDistributor training (GPU enabled: %s)...", use_gpu)

    for idx, cfg in enumerate(model_configs):
        result = TorchDistributor(
            num_processes=1,
            local_mode=False,
            use_gpu=use_gpu,
        ).run(
            train_worker,
            model_source,
            train_X,
            train_y,
            test_X,
            test_y,
            epochs=cfg["epochs"],
            learning_rate=cfg["learning_rate"],
        )

        local_ckpt = f"/tmp/ann_model_{idx}.pt"
        tensor_state = {
            k: torch.tensor(v, dtype=torch.float32) for k, v in result["state_dict"].items()
        }

        torch.save(
            {
                "model_id": idx,
                "input_dim": result["input_dim"],
                "hyperparameters": cfg,
                "model_state_dict": tensor_state,
                "test_mse": result["test_mse"],
                "r2_score": result["r2_score"],
            },
            local_ckpt,
        )

        s3_destination = f"s3a://gold/models/ann_model_{idx}.pt"
        upload_artifact_to_s3(spark, local_ckpt, s3_destination)
        logger.info(
            "Saved Model %d to %s (Device: %s | R2: %.4f)",
            idx,
            s3_destination,
            result["device"],
            result["r2_score"],
        )

    spark.stop()


if __name__ == "__main__":
    main()
