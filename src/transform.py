from pyspark.sql import SparkSession
from pyspark.sql.functions import col, floor
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, MinMaxScaler
from pyspark.ml.functions import vector_to_array

spark = (
    SparkSession.builder
    .appName("VictusSupervisedBronzeToSilver")
    .config("spark.sql.parquet.compression.codec", "snappy")
    .config("spark.hadoop.fs.s3a.fast.upload", "true")
    .config("spark.hadoop.fs.s3a.fast.upload.buffer", "bytebuffer")
    .getOrCreate()
)

# 1. Read Bronze CSV
df = (
    spark.read.option("header", "true")
    .option("inferSchema", "true")
    .option("escape", "\"")
    .option("multiLine", "true")
    .csv("s3a://bronze/car_purchasing.csv")
)

# 2. Drop useless identifiers & engineer features (no target leakage)
clean_df = (
    df.drop("customer name", "customer e-mail")
    .dropna()
    .withColumn("age", floor(col("age")))
    .withColumn(
        "purchasing_power",
        col("annual Salary") + (0.10 * col("net worth")) - col("credit card debt")
    )
)

# Split before fitting scalers to prevent data leakage
train_raw, test_raw = clean_df.randomSplit([0.8, 0.2], seed=42)

# 3. Encode 'country' & scale predictors (X) to
country_indexer = StringIndexer(
    inputCol="country",
    outputCol="country_idx",
    handleInvalid="keep"
)
country_encoder = OneHotEncoder(
    inputCols=["country_idx"],
    outputCols=["country_vec"]
)

predictor_cols = [
    "gender",
    "age",
    "annual Salary",
    "credit card debt",
    "net worth",
    "purchasing_power"
]

x_assembler = VectorAssembler(
    inputCols=["country_vec"] + predictor_cols,
    outputCol="raw_features"
)
x_scaler = MinMaxScaler(
    inputCol="raw_features",
    outputCol="scaled_features",
    min=0.0,
    max=1.0
)

# 4. Also scale target 'car purchase amount' (y) to for stable ANN training
y_assembler = VectorAssembler(inputCols=["car purchase amount"], outputCol="raw_label")
y_scaler = MinMaxScaler(inputCol="raw_label", outputCol="scaled_label", min=0.0, max=1.0)

pipeline = Pipeline(
    stages=[country_indexer, country_encoder, x_assembler, x_scaler, y_assembler, y_scaler]
)

fitted_pipeline = pipeline.fit(train_raw)
train_scaled = fitted_pipeline.transform(train_raw)
test_scaled = fitted_pipeline.transform(test_raw)

# 5. Extract clean arrays/floats for PyTorch
train_final = train_scaled.select(
    vector_to_array("scaled_features").alias("features"),
    vector_to_array("scaled_label").getItem(0).alias("label"),
    col("car purchase amount").alias("actual_amount")
)

test_final = test_scaled.select(
    vector_to_array("scaled_features").alias("features"),
    vector_to_array("scaled_label").getItem(0).alias("label"),
    col("car purchase amount").alias("actual_amount")
)

# 6. Write Parquet to Silver bucket
train_final.coalesce(1).write.mode("overwrite").parquet("s3a://silver/car_purchasing/train/")
test_final.coalesce(1).write.mode("overwrite").parquet("s3a://silver/car_purchasing/test/")

spark.stop()
