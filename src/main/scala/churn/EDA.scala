package churn

import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._
import java.io.File

object EDA {

  private val DataPath = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
  private val OutDir   = "outputs/eda_stats"

  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("ChurnEDA")
      .config("spark.driver.memory", "4g")
      .master("local[*]")
      .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    new File(OutDir).mkdirs()

    val df = DataLoader.load(spark, DataPath)
    println(s"Spark ${spark.version} | Rows: ${df.count()} | Cols: ${df.columns.length}")

    // 1 — overall churn split
    saveCsv(
      df.groupBy("Churn").count().orderBy("Churn"),
      "churn_distribution"
    )

    // 2 — numeric describe (all four numeric cols)
    saveCsv(
      df.select("tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen").describe(),
      "numeric_describe"
    )

    // 3 — quantiles for key numeric columns via approxQuantile
    val numericCols = Seq("tenure", "MonthlyCharges", "TotalCharges")
    val pcts        = Array(0.0, 0.25, 0.5, 0.75, 1.0)
    val qRows = numericCols.map { c =>
      val q = df.stat.approxQuantile(c, pcts, 0.01)
      (c, q(0), q(1), q(2), q(3), q(4))
    }
    import spark.implicits._
    saveCsv(
      qRows.toDF("column", "min", "q25", "median", "q75", "max"),
      "numeric_quantiles"
    )

    // 4 — churn by contract type
    saveCsv(
      df.groupBy("Contract", "Churn").count().orderBy("Contract", "Churn"),
      "churn_by_contract"
    )

    // 5 — churn by tenure group (binned with when/otherwise)
    val withGroup = df.withColumn("tenure_group",
      when(col("tenure") <= 12, "0-12 months")
        .when(col("tenure") <= 24, "13-24 months")
        .when(col("tenure") <= 48, "25-48 months")
        .otherwise("49-72 months")
    )
    saveCsv(
      withGroup.groupBy("tenure_group", "Churn").count().orderBy("tenure_group", "Churn"),
      "churn_by_tenure_group"
    )

    // 6 — monthly charges histogram (5-unit bins)
    val binWidth = 5.0
    saveCsv(
      df.withColumn("bin", floor(col("MonthlyCharges") / binWidth) * binWidth)
        .groupBy("Churn", "bin").count().orderBy("Churn", "bin"),
      "monthly_charges_hist"
    )

    // 7 — monthly charges 5-number summary by churn (for box-plot in viz)
    saveCsv(
      df.groupBy("Churn").agg(
        expr("percentile_approx(MonthlyCharges, 0.0)").alias("min"),
        expr("percentile_approx(MonthlyCharges, 0.25)").alias("q25"),
        expr("percentile_approx(MonthlyCharges, 0.5)").alias("median"),
        expr("percentile_approx(MonthlyCharges, 0.75)").alias("q75"),
        expr("percentile_approx(MonthlyCharges, 1.0)").alias("max")
      ).orderBy("Churn"),
      "monthly_charges_quantiles"
    )

    // 8 — churn by internet service
    saveCsv(
      df.groupBy("InternetService", "Churn").count().orderBy("InternetService", "Churn"),
      "churn_by_internetservice"
    )

    // 9 — churn by senior citizen status
    saveCsv(
      df.groupBy("SeniorCitizen", "Churn").count().orderBy("SeniorCitizen", "Churn"),
      "churn_by_senior"
    )

    // 10 — churn by gender
    saveCsv(
      df.groupBy("gender", "Churn").count().orderBy("gender", "Churn"),
      "churn_by_gender"
    )

    println(s"\nEDA complete — all CSVs saved to $OutDir/")
    spark.stop()
  }

  private def saveCsv(df: DataFrame, name: String): Unit = {
    df.coalesce(1)
      .write
      .option("header", "true")
      .mode("overwrite")
      .csv(s"$OutDir/$name")
    println(s"  Saved: $name/")
  }
}
