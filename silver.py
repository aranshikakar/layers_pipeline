from pyspark.sql import SparkSession
from pyspark.sql.functions import *

# create spark session
spark = SparkSession.builder \
    .appName("Silver Layer") \
    .getOrCreate()

# load dataset
df = spark.read.csv(
    "data/training.1600000.processed.noemoticon.csv",
    header=False,
    inferSchema=True,
    encoding="ISO-8859-1"
)

# rename columns
df = df.toDF(
    "target",
    "id",
    "date",
    "flag",
    "user",
    "text"
)

# keep only required columns
df = df.select("target", "text")

# remove null values
df = df.dropna()

# remove duplicate rows
df = df.dropDuplicates()

# convert labels
# 0 = negative
# 4 = positive → convert to 1

df = df.withColumn(
    "target",
    when(col("target") == 4, 1).otherwise(0)
)

# convert text to lowercase
df = df.withColumn(
    "text",
    lower(col("text"))
)

# remove urls
df = df.withColumn(
    "text",
    regexp_replace("text", "http\\S+", "")
)

# remove mentions
df = df.withColumn(
    "text",
    regexp_replace("text", "@\\w+", "")
)

# remove special characters
df = df.withColumn(
    "text",
    regexp_replace("text", "[^a-zA-Z\\s]", "")
)

# remove extra spaces
df = df.withColumn(
    "text",
    regexp_replace("text", "\\s+", " ")
)

# show cleaned data
df.show(5)

print("Silver layer completed")