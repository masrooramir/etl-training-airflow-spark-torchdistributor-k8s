# ETL - Training - Airflow - Spark - TorchDistributor - K8s

[![Apache Spark](https://img.shields.io/badge/Apache%20Spark-3.5.3-E25A1C?style=for-the-badge&logo=apachespark&logoColor=white)](https://spark.apache.org/)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-v1.31.2%20(Kind)-326CE5?style=for-the-badge&logo=kubernetes&logoColor=white)](https://kubernetes.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-TorchDistributor-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MinIO](https://img.shields.io/badge/MinIO-S3A%20Lakehouse-C72E49?style=for-the-badge&logo=minio&logoColor=white)](https://min.io/)
[![Apache Airflow](https://img.shields.io/badge/Apache%20Airflow-%40daily%20DAG-017CEE?style=for-the-badge&logo=apacheairflow&logoColor=white)](https://airflow.apache.org/)
[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)

---

## 1. Executive Overview & Cloud Equivalence

**SPARK-DATA-LAKEHOUSE** is a production-grade, end-to-end **Medallion Lakehouse (Bronze $\rightarrow$ Silver $\rightarrow$ Gold)** and **Distributed Deep Learning** pipeline running natively on a local 3-node Kubernetes cluster (`spark-cluster-control-plane`, `spark-cluster-worker`, `spark-cluster-worker2`).

Designed to mirror enterprise cloud data and MLOps architectures without cloud spend, the system decouples compute, storage, and workflow orchestration across isolated Kubernetes namespaces (`spark-jobs`, `storage`, `airflow`). Every pipeline stage executes inside ephemeral Spark driver and executor pods, exchanging immutable Snappy Parquet partitions and serialized PyTorch model checkpoints (`.pt`) over the S3A protocol—guaranteeing zero local disk coupling between stages.

### System Architecture & Data Flow

```mermaid
flowchart TB
    subgraph ORCH["Orchestration Layer (Namespace: airflow)"]
        AF["Apache Airflow Scheduler & Webserver<br/>DAG: car_purchasing_medallion_mlops (@daily)"]
        OP1["Task 1: bronze_to_silver_transform<br/>(SparkKubernetesOperator)"]
        OP2["Task 2: distributed_ann_training<br/>(SparkKubernetesOperator)"]
        OP3["Task 3: gold_model_fusion_inference<br/>(SparkKubernetesOperator)"]
        AF --> OP1 --> OP2 --> OP3
    end

    subgraph K8S["Compute Layer — 3-Node Kind K8s v1.31.2 (Namespace: spark-jobs)"]
        DRV["Spark 3.5.3 Driver Pod<br/>(ServiceAccount: spark | Image: spark-s3:3.5.3)"]
        EX1["Spark Executor Pod 1<br/>(worker node)"]
        EX2["Spark Executor Pod 2<br/>(worker2 node)"]
        TD["PySpark TorchDistributor<br/>(Parallel PyTorch MLP Workers)"]
        DRV <--> EX1
        DRV <--> EX2
        EX1 --- TD
        EX2 --- TD
    end

    subgraph S3["Decoupled Object Storage — MinIO / SILO (Namespace: storage)"]
        MINIO["minio-service.storage.svc.cluster.local<br/>API: :9000 (NodePort 30090) | Console: :9001 (NodePort 30091)"]
        B_SCR[("s3a://script/<br/>transform.py, model.py,<br/>training.py, model_fusion.py")]
        B_BRZ[("s3a://bronze/<br/>car_purchasing.csv")]
        B_SLV[("s3a://silver/<br/>train/*.parquet, test/*.parquet")]
        B_GLD[("s3a://gold/<br/>models/*.pt, predictions/*.parquet")]
        MINIO --- B_SCR
        MINIO --- B_BRZ
        MINIO --- B_SLV
        MINIO --- B_GLD
    end

    OP1 -. "K8s API Submit" .-> DRV
    OP2 -. "K8s API Submit" .-> DRV
    OP3 -. "K8s API Submit" .-> DRV

    B_SCR -- "Fetch Code & Broadcast model.py" --> DRV
    B_BRZ -- "1. Raw CSV Ingest" --> EX1
    EX1 -- "2. Leak-Free Snappy Parquet" --> B_SLV
    B_SLV -- "3. Load Scaled Tensors" --> TD
    TD -- "4. Save Candidate Checkpoints" --> B_GLD
    B_GLD -- "5. R²-Weighted Fusion & Batch Score" --> B_GLD
```

### Enterprise Cloud Architecture Mapping

| Architectural Layer | Local Implementation (`SPARK-DATA-LAKEHOUSE`) | AWS Cloud Equivalent | GCP Cloud Equivalent |
| :--- | :--- | :--- | :--- |
| **Container Orchestration** | Kind Kubernetes v1.31.2 (1 Control-Plane + 2 Workers) | Amazon EKS | Google Kubernetes Engine (GKE) |
| **Distributed Compute & DL** | Apache Spark 3.5.3 on K8s + PyTorch `TorchDistributor` | Amazon EMR on EKS | Dataproc on GKE |
| **Medallion Object Storage** | MinIO / SILO (`s3a://` Bronze, Silver, Gold, Script) | Amazon S3 | Google Cloud Storage (GCS) |
| **Workflow Automation** | Apache Airflow (`SparkKubernetesOperator`, `@daily`) | Amazon MWAA | Cloud Composer |
| **IAM & Pod Security** | Kubernetes `ServiceAccount` (`spark`) + RBAC Roles | IAM Roles for Service Accounts (IRSA) | Workload Identity |

---

## 2. Repository Structure

```text
SPARK-DATA-LAKEHOUSE/
├── data/
│   └── car_purchasing.csv                   # 56.96 KiB raw customer purchasing dataset (Bronze source)
├── src/
│   ├── transform.py                         # Stage 1: Bronze -> Silver leak-free PySpark ETL & scaling
│   ├── model.py                             # PyTorch MLP architecture (broadcast via sc.addPyFile)
│   ├── training.py                          # Stage 2: Silver -> Gold distributed ANN hyperparameter search
│   └── model_fusion.py                      # Stage 3: Gold R²-weighted model fusion & batch inference
├── orchestration/
│   ├── airflow_dag/
│   │   └── car_purchasing_mlops_dag.py      # @daily Airflow DAG orchestrating Spark K8s pods sequentially
│   └── k8s/
│       ├── kind-config.yaml                 # 3-node Kind cluster topology & NodePort mappings
│       ├── minio.yaml                       # storage namespace, MinIO/SILO Deployment & ClusterIP/NodePort
│       ├── spark-rbac.yaml                  # spark-jobs namespace, ServiceAccount & driver pod RBAC
│       └── airflow.yaml                     # airflow namespace, standalone Airflow deployment & UI service
├── setup.sh                                 # One-command cluster creation, image streaming & bucket setup
├── run.mk                                   # Makefile automating lifecycle, manual jobs, Airflow & memory ops
└── run.sh                                   # Shell wrapper for cluster image loading & Stage 1 execution
```

---

## 3. Prerequisites & Cross-Platform Setup (Linux, macOS, Windows WSL2)

### Required Host Tooling

Ensure the following tools are installed and available on your `$PATH`:

* **Docker Engine / Docker Desktop:** Minimum **6–8 GB RAM** allocated to the Docker daemon.
* **Kind (`kind`):** `v0.20+` for provisioning local multi-node Kubernetes clusters (`kindest/node:v1.31.2`).
* **Kubernetes CLI (`kubectl`):** Matching `v1.31+`.
* **GNU Make (`make`):** Used to execute targets in `run.mk`.
* **Apache Spark (`spark-submit`):** Version `3.5.3` installed locally to submit driver pods to the Kind API server.
* **Python 3:** `3.9+` (aligned with the runtime inside `spark-s3:3.5.3`).

### Required Container Images (Offline Air-Gapped Loading)

This cluster runs completely offline without pulling from external registries at runtime (`imagePullPolicy: IfNotPresent`). Ensure both images exist in your local Docker daemon before running `./setup.sh`:

1. **`pgsty/silo:latest`**: S3-compatible MinIO/SILO object storage server and `mc` (MinIO Client) CLI.
2. **`spark-s3:3.5.3`**: Custom Apache Spark `3.5.3` image pre-baked with `hadoop-aws`, `aws-java-sdk-bundle`, `PyTorch`, and `scikit-learn` / `numpy` dependencies.

During initialization, `setup.sh` streams both images directly into the `containerd` runtime of all three Kind nodes using:
```bash
docker save <image> | docker exec -i <node> ctr -n k8s.io images import -
```

### OS-Specific Notes

* **Linux (Ubuntu / Debian):** Works natively. After heavy Spark runs, reclaim host page cache using `make -f run.mk free-mem`.
* **macOS (Apple Silicon / Intel):** Open **Docker Desktop $\rightarrow$ Settings $\rightarrow$ Resources** and set **Memory** to at least **8 GB** (and Swap to 2 GB) to prevent `OOMKilled` executor pods.
* **Windows (WSL2):** Run all commands inside an Ubuntu WSL2 terminal. Configure `%UserProfile%\.wslconfig` with `memory=8GB` and ensure Docker Desktop WSL2 integration is enabled.

---

## 4. Step 1: One-Command Infrastructure Bootstrap

Make the scripts executable and run `./setup.sh` from the repository root:

```bash
chmod +x setup.sh run.sh
./setup.sh
```

### What `./setup.sh` Executes Under the Hood

1. **Cluster Provisioning:** Tears down any stale `spark-cluster` and creates a fresh 3-node Kubernetes `v1.31.2` cluster using `orchestration/k8s/kind-config.yaml` with host port mappings:
   * `localhost:4040` $\rightarrow$ NodePort `30040` (Spark Driver Web UI)
   * `localhost:9000` $\rightarrow$ NodePort `30090` (MinIO S3 API)
   * `localhost:9001` $\rightarrow$ NodePort `30091` (MinIO / SILO Web Console)
2. **Containerd Image Injection:** Streams `pgsty/silo:latest` and `spark-s3:3.5.3` into `spark-cluster-control-plane`, `spark-cluster-worker`, and `spark-cluster-worker2`.
3. **Namespace & RBAC Deployment:** Applies `orchestration/k8s/minio.yaml` (creating the `storage` namespace) and `orchestration/k8s/spark-rbac.yaml` (creating the `spark-jobs` namespace and `spark` ServiceAccount with permissions to spawn executor pods).
4. **Object Storage Initialization:** Waits for the MinIO pod to reach `Ready` state and creates the four Medallion buckets: `bronze`, `silver`, `gold`, and `script`.

### Cluster Lifecycle Management

When pausing work or rebooting your machine, use the safe start/stop targets in `run.mk`:

```bash
# Stop all 3 Kind node containers cleanly
make -f run.mk stop

# Start control-plane first (5s delay prevents Docker bridge IP scrambling), then workers
make -f run.mk start
```

---

## 5. Step 2: Running the Pipeline — Option A (Manual Execution via Makefile & Shell)

Use this workflow during active development or when stepping through each Medallion tier interactively.

### Sequential Pipeline Execution

```bash
# 0. Upload raw dataset (s3a://bronze/) and PySpark scripts (s3a://script/)
make -f run.mk upload-script

# 1. Stage 1: Bronze -> Silver Leak-Free PySpark ETL (car-purchasing-transform)
./run.sh run
# (Equivalent to: make -f run.mk submit)

# 2. Stage 2: Silver -> Gold Distributed PyTorch Training via TorchDistributor (car-purchasing-train)
make -f run.mk train

# 3. Stage 3: Gold R²-Weighted Model Fusion & Batch Scoring (car-purchasing-fusion)
make -f run.mk fusion
```

### Observability & Maintenance Commands

```bash
# Watch live Spark driver and executor pod scheduling across worker nodes
kubectl get pods -n spark-jobs -o wide -w

# Stream logs from the currently running Spark driver pod
kubectl logs -n spark-jobs -l spark-role=driver -f

# Port-forward the live Spark Application UI to http://localhost:4040
kubectl port-forward -n spark-jobs $(kubectl get pods -n spark-jobs -l spark-role=driver -o jsonpath='{.items[0].metadata.name}') 4040:4040

# Delete completed/failed Spark pods in spark-jobs
make -f run.mk clean

# Clean Spark pods and flush Linux OS page cache (Linux hosts only)
make -f run.mk free-mem
```

---

## 6. Step 3: Running the Pipeline — Option B (Automated `@daily` Scheduling via Apache Airflow)

For hands-free production orchestration, deploy Apache Airflow into the `airflow` namespace. The DAG (`car_purchasing_medallion_mlops` in `orchestration/airflow_dag/car_purchasing_mlops_dag.py`) schedules all three stages `@daily` (`catchup=False`, `max_active_runs=1`) using native `SparkKubernetesOperator` tasks with `watch=True`:

```text
bronze_to_silver_transform  ──▶  distributed_ann_training  ──▶  gold_model_fusion_inference
```

### Deploying & Triggering Airflow

```bash
# 1. Ensure raw data and latest Python scripts are staged in MinIO
make -f run.mk upload-script

# 2. Create the 'airflow' namespace, mount the DAG via ConfigMap, and deploy Airflow
make -f run.mk airflow-up
```

Once the pod is running, open the Airflow Web UI at **`http://localhost:30080`** and sign in with:
* **Username:** `admin`
* **Password:** `admin`

Toggle the **`car_purchasing_medallion_mlops`** DAG switch to **Unpause** (or click **Trigger DAG** for an immediate run). Alternatively, unpause and trigger directly from your terminal:

```bash
# Unpause and trigger the DAG via Airflow CLI inside the Kubernetes pod
AIRFLOW_POD=$(kubectl get pods -n airflow -l app=airflow -o jsonpath='{.items[0].metadata.name}')
kubectl exec -n airflow "$AIRFLOW_POD" -- airflow dags unpause car_purchasing_medallion_mlops
kubectl exec -n airflow "$AIRFLOW_POD" -- airflow dags trigger car_purchasing_medallion_mlops
```

### Tearing Down Airflow

```bash
# Remove the Airflow deployment to free cluster RAM while keeping MinIO & K8s intact
make -f run.mk airflow-down
```

---

## 7. Pipeline Engineering Deep Dive (Stage-by-Stage Technical Breakdown)

### Stage 01 — Leak-Free Feature Engineering (`src/transform.py`)
* **Input:** `s3a://bronze/car_purchasing.csv` (`56.96 KiB`)
* **Privacy & Schema Hygiene:** Strips PII columns (`customer name`, `customer e-mail`) and floors continuous floating-point `age` values to clean integers.
* **Domain Feature Engineering:** Computes financial ratios prior to vectorization, including `avg_purchasing_power`, `avg_remaining_power`, and `avg_spend_ratio`.
* **Zero Data Leakage Split:** Executes an `80/20` `randomSplit` **before** fitting any stateful Spark ML transformers (`StringIndexer`, `OneHotEncoder`, and `MinMaxScaler` bounded to `[0, 1]`), preventing validation statistics from bleeding into training features or targets.
* **Output:** Partitioned Snappy Parquet datasets (`s3a://silver/car_purchasing/train/` and `test/`) with `_SUCCESS` commit markers.

### Stage 02 — Distributed PyTorch Training (`src/model.py` & `src/training.py`)
* **Input:** `s3a://silver/car_purchasing/train/`
* **Code Broadcast:** Distributes `model.py` across all Spark executors via `sc.addPyFile("s3a://script/model.py")`.
* **Neural Network Topology (`model.py`):** Tabular Multi-Layer Perceptron (MLP) tailored for `[0, 1]` scaled regression targets:
  $$\text{Input}(D) \rightarrow \text{Linear}(64) + \text{ReLU} \rightarrow \text{Linear}(32) + \text{ReLU} \rightarrow \text{Dropout}(0.1) \rightarrow \text{Linear}(16) + \text{ReLU} \rightarrow \text{Linear}(1) + \text{Sigmoid}$$
* **Distributed Hyperparameter Search (`training.py`):** Uses PySpark `TorchDistributor` to spawn isolated PyTorch worker processes across the Kubernetes executors with automatic CUDA GPU / multi-core CPU detection:
  * **Candidate 0 (`ann_model_0.pt`):** 120 epochs, Adam optimizer (`lr = 1e-3`) for rapid initial convergence.
  * **Candidate 1 (`ann_model_1.pt`):** 150 epochs, Adam optimizer (`lr = 5e-4`) for fine-grained weight optimization.
* **Output:** Serialized PyTorch model checkpoints saved to `s3a://gold/models/`.

### Stage 03 — R²-Weighted Model Fusion & Batch Inference (`src/model_fusion.py`)
* **Inputs:** `s3a://gold/models/ann_model_0.pt`, `ann_model_1.pt`, and `s3a://silver/car_purchasing/test/`
* **Performance-Weighted Ensembling:** Evaluates each candidate checkpoint on the holdout test split to compute its coefficient of determination ($R^2_i$), derives normalized fusion weights $w_i = \frac{\max(0, R^2_i)}{\sum_j \max(0, R^2_j)}$, and performs weighted state-dict parameter averaging to synthesize a unified model artifact.
* **Outputs:**
  * Unified model weights: `s3a://gold/models/fused_ann_model.pt`
  * Batch inference table: `s3a://gold/predictions/fused_results/` (Snappy Parquet)

---

## 8. Resource Allocation, Security Hygiene & Production Scaling Notes

### Local Kubernetes Resource Profile (`run.mk`)

To run a 3-node Kind cluster, MinIO, Airflow, and multi-executor Spark jobs concurrently within an 8 GB RAM workstation budget, `SPARK_COMMON_CONF` enforces strict pod resource boundaries:

| Spark Configuration Key | Configured Value | Purpose |
| :--- | :--- | :--- |
| `spark.executor.instances` | `2` | Schedules 1 executor pod per Kind worker node |
| `spark.driver.memory` | `768m` | Keeps JVM driver footprint compact on worker nodes |
| `spark.executor.memory` | `1536m` | Allocates sufficient heap for Arrow/Parquet + PyTorch tensors |
| `spark.executor.memoryOverhead` | `512m` | Protects Python/PyTorch off-heap allocations from K8s OOMKiller |
| `spark.kubernetes.*.request.cores` | `250m` | Prevents CPU starvation alongside `kube-system` and MinIO pods |

### Security Hygiene & Credential Management
* The repository uses local-only development credentials (`masroor` / `masroor123`) scoped strictly to the internal Kind Docker bridge network (`minio-service.storage.svc.cluster.local:9000`).
* When promoting to staging or production environments, externalize S3A credentials (`MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`, `MINIO_HOST`, `MINIO_PORT`) into Kubernetes `Secret` objects or cloud-native IAM roles (AWS IRSA / GCP Workload Identity) rather than passing them via CLI flags.

### Scaling from Local Kind to Terabyte Production Clusters
1. **Storage Format Upgrade:** Swap raw Parquet writes for **Delta Lake** or **Apache Iceberg** on S3/GCS to gain ACID transactions, time-travel rollbacks, and schema evolution.
2. **Dynamic Executor Allocation:** Enable `spark.dynamicAllocation.enabled=true` with shuffle tracking so Kubernetes scales executor pods from 2 to 100+ during peak ETL windows and scales down to zero when idle.
3. **GPU Scheduling & Model Registry:** Attach `nvidia.com/gpu: 1` resource limits to executor pods for multi-node NCCL distributed training, and log $R^2$ metrics, hyperparameters, and `.pt` artifacts directly to **MLflow** or **Weights & Biases**.

---

## 9. Verification & Troubleshooting FAQ

| Symptom / Task | Diagnostic & Resolution Command |
| :--- | :--- |
| **Verify all cluster nodes & namespaces are healthy** | `kubectl get nodes -o wide && kubectl get pods -A` |
| **Inspect Bronze, Silver, Gold & Script buckets** | Open **`http://localhost:9001`** in your browser (`masroor` / `masroor123`) or run:<br>`kubectl exec -n storage deploy/minio -- mc ls --recursive local/` |
| **Spark pods stuck in `Pending` state** | Check node memory/CPU pressure or lingering driver pods:<br>`kubectl describe pod -n spark-jobs <pod-name>`<br>`make -f run.mk clean` |
| **Spark job fails with `ImagePullBackOff`** | Re-stream local Docker images into all 3 Kind node containerd runtimes:<br>`make -f run.mk load-image` |
| **Airflow UI shows *"The scheduler does not appear to be running"*** | Restart the standalone Airflow pod in the `airflow` namespace:<br>`kubectl rollout restart deployment/airflow-standalone -n airflow` |
| **Kind API port mismatch after Docker restart** | `run.mk` dynamically resolves `K8S_PORT` via `kubectl config view --minify`. Ensure you start nodes with `make -f run.mk start` so the control-plane retains its IP. |
````[cite: 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12]
