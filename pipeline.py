from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.ml.feature import Tokenizer
from pyspark.ml.feature import StopWordsRemover
from pyspark.ml.feature import HashingTF
from pyspark.ml.feature import IDF
from pyspark.ml.classification import LogisticRegression
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import BinaryClassificationEvaluator

# create spark session
spark = SparkSession.builder \
    .appName("Sentiment Pipeline") \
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

# keep required columns
df = df.select("target", "text")

# remove null values
df = df.dropna()

# convert labels
df = df.withColumn(
    "target",
    when(col("target") == 4, 1).otherwise(0)
)

# text cleaning
df = df.withColumn(
    "text",
    lower(col("text"))
)

df = df.withColumn(
    "text",
    regexp_replace("text", "[^a-zA-Z\\s]", "")
)

# split dataset
train_data, test_data = df.randomSplit(
    [0.8, 0.2],
    seed=42
)

# tokenizer
tokenizer = Tokenizer(
    inputCol="text",
    outputCol="words"
)

# stopword remover
remover = StopWordsRemover(
    inputCol="words",
    outputCol="filtered_words"
)

# hashing tf
hashingTF = HashingTF(
    inputCol="filtered_words",
    outputCol="raw_features",
    numFeatures=10000
)

# tf-idf
idf = IDF(
    inputCol="raw_features",
    outputCol="features"
)

# logistic regression
lr = LogisticRegression(
    labelCol="target",
    featuresCol="features"
)

# create pipeline
pipeline = Pipeline(stages=[
    tokenizer,
    remover,
    hashingTF,
    idf,
    lr
])

# train model
model = pipeline.fit(train_data)

# predictions
predictions = model.transform(test_data)

# evaluate model
evaluator = BinaryClassificationEvaluator(
    labelCol="target"
)

accuracy = evaluator.evaluate(predictions)

print("Model Accuracy :", accuracy)

# show predictions
predictions.select(
    "text",
    "target",
    "prediction"
).show(10)