from pyspark.sql import SparkSession
from pyspark.sql.functions import current_timestamp

spark = SparkSession.builder \
    .appName("Bronze Layer") \
    .getOrCreate()

df = spark.read.csv(
    "data/training.1600000.processed.noemoticon.csv",
    header=False,
    inferSchema=True,
    encoding="ISO-8859-1"
)

df = df.toDF(
    "target",
    "id",
    "date",
    "flag",
    "user",
    "text"
)

df = df.withColumn(
    "ingestion_time",
    current_timestamp()
)

df.show(5)

print("Bronze layer completed")
