from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.ml.feature import Tokenizer
from pyspark.ml.feature import StopWordsRemover
from pyspark.ml.feature import HashingTF
from pyspark.ml.feature import IDF

# create spark session
spark = SparkSession.builder \
    .appName("Gold Layer") \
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

# keep needed columns
df = df.select("target", "text")

# clean text
df = df.dropna()

df = df.withColumn(
    "target",
    when(col("target") == 4, 1).otherwise(0)
)

df = df.withColumn(
    "text",
    lower(col("text"))
)

df = df.withColumn(
    "text",
    regexp_replace("text", "[^a-zA-Z\\s]", "")
)

# tokenize text
tokenizer = Tokenizer(
    inputCol="text",
    outputCol="words"
)

words_data = tokenizer.transform(df)

# remove stopwords
remover = StopWordsRemover(
    inputCol="words",
    outputCol="filtered_words"
)

filtered_data = remover.transform(words_data)

# convert words into numerical vectors
hashingTF = HashingTF(
    inputCol="filtered_words",
    outputCol="raw_features",
    numFeatures=10000
)

featurized_data = hashingTF.transform(filtered_data)

# apply tf-idf
idf = IDF(
    inputCol="raw_features",
    outputCol="features"
)

idf_model = idf.fit(featurized_data)

final_data = idf_model.transform(featurized_data)

# final output
final_data.select(
    "target",
    "features"
).show(5)

print("Gold layer completed")