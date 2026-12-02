#!/usr/bin/env bash
set -e

CLUSTER_NAME="spark-cluster"
STORAGE_NS="storage"

echo "1. Recreating Kind cluster..."
kind delete cluster --name "$CLUSTER_NAME" || true
kind create cluster --name "$CLUSTER_NAME" --config orchestration/k8s/kind-config.yaml

echo "2. Loading Docker images into Kind nodes..."
for node in ${CLUSTER_NAME}-control-plane ${CLUSTER_NAME}-worker ${CLUSTER_NAME}-worker2; do
  echo "Streaming pgsty/silo:latest and spark-s3:3.5.3 into $node..."
  docker save pgsty/silo:latest | docker exec -i "$node" ctr -n k8s.io images import -
  docker save spark-s3:3.5.3 | docker exec -i "$node" ctr -n k8s.io images import -
done

echo "3. Applying Kubernetes manifests..."
kubectl apply -f orchestration/k8s/minio.yaml
kubectl apply -f orchestration/k8s/spark-rbac.yaml

echo "4. Waiting for MinIO pod to be Ready..."
kubectl wait --for=condition=Ready pod -l app=minio -n "$STORAGE_NS" --timeout=120s

echo "5. Creating all 4 buckets (bronze, silver, gold, script)..."
POD=$(kubectl get pods -n "$STORAGE_NS" -l app=minio -o jsonpath='{.items[0].metadata.name}')
kubectl exec -n "$STORAGE_NS" "$POD" -- sh -c '
  until mc alias set local http://127.0.0.1:9000 masroor masroor123 >/dev/null 2>&1; do
    echo "Waiting for MinIO API on port 9000..."
    sleep 5
  done
  mc mb --ignore-existing local/bronze local/silver local/gold local/script
  mc ls local
'

echo "Setup complete! All 4 buckets are ready."
