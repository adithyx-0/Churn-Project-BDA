package churn

import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._

object DataLoader {

  def load(spark: SparkSession, path: String): DataFrame = {
    val raw = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .csv(path)

    val withCast = raw.withColumn(
      "TotalCharges",
      when(trim(col("TotalCharges")) === "", null)
        .otherwise(col("TotalCharges").cast("double"))
    )

    val median = withCast.stat.approxQuantile("TotalCharges", Array(0.5), 0.01)(0)
    withCast.na.fill(median, Seq("TotalCharges")).drop("customerID")
  }
}
