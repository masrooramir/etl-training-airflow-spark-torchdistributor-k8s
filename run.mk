CLUSTER_NAME := spark-cluster
SPARK_NS     := spark-jobs
STORAGE_NS   := storage
AIRFLOW_NS   := airflow
SPARK_IMAGE  := spark-s3:3.5.3
MINIO_IMAGE  := pgsty/silo:latest
K8S_PORT     := $(shell kubectl config view --minify | grep "server:" | awk -F: '{print $$NF}' | tr -d ' ')

SPARK_COMMON_CONF := \
	  --master k8s://https://127.0.0.1:$(K8S_PORT) \
	  --deploy-mode cluster \
	  --conf spark.kubernetes.namespace=$(SPARK_NS) \
	  --conf spark.kubernetes.authenticate.driver.serviceAccountName=spark \
	  --conf spark.kubernetes.container.image=$(SPARK_IMAGE) \
	  --conf spark.kubernetes.container.image.pullPolicy=IfNotPresent \
	  --conf spark.executor.instances=2 \
	  --conf spark.driver.memory=768m \
	  --conf spark.executor.memory=1536m \
	  --conf spark.executor.memoryOverhead=512m \
	  --conf spark.kubernetes.driver.request.cores=250m \
	  --conf spark.kubernetes.executor.request.cores=250m \
	  --conf spark.hadoop.fs.s3a.endpoint=http://minio-service.$(STORAGE_NS).svc.cluster.local:9000 \
	  --conf spark.hadoop.fs.s3a.access.key=masroor \
	  --conf spark.hadoop.fs.s3a.secret.key=masroor123 \
	  --conf spark.hadoop.fs.s3a.path.style.access=true \
	  --conf spark.hadoop.fs.s3a.impl=org.apache.hadoop.fs.s3a.S3AFileSystem \
	  --conf spark.hadoop.fs.s3a.connection.ssl.enabled=false


.PHONY: start stop load-image upload-script submit train fusion airflow-up airflow-down free-mem clean

start:
	docker start $(CLUSTER_NAME)-control-plane
	@sleep 5
	docker start $(CLUSTER_NAME)-worker $(CLUSTER_NAME)-worker2
	@kubectl wait --for=condition=Ready nodes --all --timeout=90s
	@kubectl get nodes

stop:
	docker stop $(CLUSTER_NAME)-worker $(CLUSTER_NAME)-worker2 $(CLUSTER_NAME)-control-plane

load-image:
	@for node in $(CLUSTER_NAME)-control-plane $(CLUSTER_NAME)-worker $(CLUSTER_NAME)-worker2; do \
		echo "Streaming $(SPARK_IMAGE) and $(MINIO_IMAGE) into $$node..."; \
		docker save $(SPARK_IMAGE) | docker exec -i $$node ctr -n k8s.io images import -; \
		docker save $(MINIO_IMAGE) | docker exec -i $$node ctr -n k8s.io images import -; \
	done

upload-script:
	@kubectl wait --for=condition=Ready pod -l app=minio -n $(STORAGE_NS) --timeout=60s
	@POD=$$(kubectl get pods -n $(STORAGE_NS) -l app=minio -o jsonpath='{.items[0].metadata.name}'); \
	cat $(PWD)/data/car_purchasing.csv | kubectl exec -i -n $(STORAGE_NS) $$POD -- sh -c "cat > /tmp/car_purchasing.csv"; \
	for f in transform.py training.py model.py model_fusion.py; do \
		cat $(PWD)/src/$$f | kubectl exec -i -n $(STORAGE_NS) $$POD -- sh -c "cat > /tmp/$$f"; \
	done; \
	kubectl exec -i -n $(STORAGE_NS) $$POD -- sh -c "\
		mc alias set local http://127.0.0.1:9000 masroor masroor123 && \
		mc mb --ignore-existing local/bronze local/silver local/gold local/script && \
		mc cp /tmp/car_purchasing.csv local/bronze/car_purchasing.csv && \
		mc cp /tmp/transform.py local/script/transform.py && \
		mc cp /tmp/training.py local/script/training.py && \
		mc cp /tmp/model.py local/script/model.py && \
		mc cp /tmp/model_fusion.py local/script/model_fusion.py"


submit: clean upload-script
	spark-submit --name car-purchasing-transform $(SPARK_COMMON_CONF) s3a://script/transform.py

train: clean upload-script
	spark-submit --name car-purchasing-train $(SPARK_COMMON_CONF) s3a://script/training.py

fusion: clean upload-script
	spark-submit --name car-purchasing-fusion $(SPARK_COMMON_CONF) s3a://script/model_fusion.py


airflow-up:
	kubectl create namespace $(AIRFLOW_NS) --dry-run=client -o yaml | kubectl apply -f -
	kubectl create configmap airflow-dags \
		--from-file=$(PWD)/orchestration/airflow_dag/car_purchasing_mlops_dag.py \
		-n $(AIRFLOW_NS) --dry-run=client -o yaml | kubectl apply -f -
	kubectl apply -f orchestration/k8s/airflow.yaml
	@echo "Airflow UI starting at http://localhost:30080 (admin / admin)"

airflow-down:
	kubectl delete deployment airflow-standalone -n $(AIRFLOW_NS) --ignore-not-found

free-mem: clean
	sudo sync && echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null
	@free -h

clean:
	kubectl delete pods -n $(SPARK_NS) --all --ignore-not-found











































# CLUSTER_NAME := spark-cluster
# SPARK_NS     := spark-jobs
# STORAGE_NS   := storage
# SPARK_IMAGE  := spark-s3:3.5.3
# MINIO_IMAGE  := pgsty/silo:latest 
# K8S_PORT     := $(shell kubectl config view --minify | grep "server:" | awk -F: '{print $$NF}' | tr -d ' ')

# .PHONY: start stop load-image upload-script submit ui watch logs clean

# start:
# 	@echo "Starting control plane first (prevents IP scrambling)..."
# 	docker start $(CLUSTER_NAME)-control-plane
# 	@sleep 5
# 	@echo "Starting workers..."
# 	docker start $(CLUSTER_NAME)-worker $(CLUSTER_NAME)-worker2
# 	@kubectl wait --for=condition=Ready nodes --all --timeout=90s
# 	@kubectl get nodes

# stop:
# 	docker stop $(CLUSTER_NAME)-worker $(CLUSTER_NAME)-worker2 $(CLUSTER_NAME)-control-plane

# load-image:
# 	@for node in $(CLUSTER_NAME)-control-plane $(CLUSTER_NAME)-worker $(CLUSTER_NAME)-worker2; do \
# 		echo "Streaming $(SPARK_IMAGE) and $(MINIO_IMAGE) into $$node..."; \
# 		docker save $(SPARK_IMAGE) | docker exec -i $$node ctr -n k8s.io images import -; \
# 		docker save $(MINIO_IMAGE) | docker exec -i $$node ctr -n k8s.io images import -; \
# 	done
# 	@echo "Images loaded into all nodes!"

# upload-script:
# 	@echo "Uploading data and scripts to SILO..."
# 	@kubectl wait --for=condition=Ready pod -l app=minio -n $(STORAGE_NS) --timeout=60s
# 	@POD=$$(kubectl get pods -n $(STORAGE_NS) -l app=minio -o jsonpath='{.items[0].metadata.name}'); \
# 	cat $(PWD)/data/car_purchasing.csv | kubectl exec -i -n $(STORAGE_NS) $$POD -- sh -c "cat > /tmp/car_purchasing.csv"; \
# 	for f in transform.py training.py model.py model_fusion.py; do \
# 		cat $(PWD)/src/$$f | kubectl exec -i -n $(STORAGE_NS) $$POD -- sh -c "cat > /tmp/$$f"; \
# 	done; \
# 	kubectl exec -i -n $(STORAGE_NS) $$POD -- sh -c "\
# 		mc alias set local http://127.0.0.1:9000 masroor masroor123 && \
# 		mc mb --ignore-existing local/bronze local/silver local/gold local/script && \
# 		mc cp /tmp/car_purchasing.csv local/bronze/car_purchasing.csv && \
# 		mc cp /tmp/transform.py local/script/transform.py && \
# 		mc cp /tmp/training.py local/script/training.py && \
# 		mc cp /tmp/model.py local/script/model.py && \
# 		mc cp /tmp/model_fusion.py local/script/model_fusion.py && \
# 		mc ls --recursive local/"

# train: upload-script
# 	@echo "Step 2: Submitting Silver -> Gold Modular TorchSpark Training..."
# 	kubectl delete pods -n $(SPARK_NS) -l spark-app-name=car-purchasing-train --ignore-not-found
# 	spark-submit \
# 	  --name car-purchasing-train \
# 	  --py-files s3a://script/model.py \
# 	  $(SPARK_COMMON_CONF) \
# 	  s3a://script/training.py



# submit: clean upload-script
# 	@echo "Submitting job to Kubernetes API on port $(K8S_PORT)..."
# 	spark-submit \
# 	  --master k8s://https://127.0.0.1:$(K8S_PORT) \
# 	  --deploy-mode cluster \
# 	  --name car-purchasing-transform \
# 	  --conf spark.kubernetes.namespace=$(SPARK_NS) \
# 	  --conf spark.kubernetes.authenticate.driver.serviceAccountName=spark \
# 	  --conf spark.kubernetes.container.image=$(SPARK_IMAGE) \
# 	  --conf spark.kubernetes.container.image.pullPolicy=IfNotPresent \
# 	  --conf spark.executor.instances=2 \
# 	  --conf spark.driver.memory=512m \
# 	  --conf spark.executor.memory=512m \
# 	  --conf spark.kubernetes.driver.request.cores=250m \
# 	  --conf spark.kubernetes.executor.request.cores=250m \
# 	  --conf spark.hadoop.fs.s3a.endpoint=http://minio-service.$(STORAGE_NS).svc.cluster.local:9000 \
# 	  --conf spark.hadoop.fs.s3a.access.key=masroor \
# 	  --conf spark.hadoop.fs.s3a.secret.key=masroor123 \
# 	  --conf spark.hadoop.fs.s3a.path.style.access=true \
# 	  --conf spark.hadoop.fs.s3a.impl=org.apache.hadoop.fs.s3a.S3AFileSystem \
# 	  --conf spark.hadoop.fs.s3a.connection.ssl.enabled=false \
# 	  s3a://script/transform.py

# ui:
# 	@echo "Waiting for driver pod..."
# 	@kubectl wait --for=condition=Ready pod -l spark-role=driver -n $(SPARK_NS) --timeout=60s
# 	kubectl port-forward -n $(SPARK_NS) $$(kubectl get pods -n $(SPARK_NS) -l spark-role=driver -o jsonpath='{.items[0].metadata.name}') 4040:4040

# watch:
# 	kubectl get pods -n $(SPARK_NS) -o wide -w

# logs:
# 	kubectl logs -n $(SPARK_NS) -l spark-role=driver

# clean:
# 	kubectl delete pods -n $(SPARK_NS) -l spark-app-name=car-purchasing-transform --ignore-not-found
