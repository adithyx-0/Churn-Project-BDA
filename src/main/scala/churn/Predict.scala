package churn

import org.apache.spark.ml.PipelineModel
import org.apache.spark.ml.functions.vector_to_array
import org.apache.spark.sql.{Row, SparkSession}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._

object Predict {

  private val ModelPath = "outputs/churn_rf_model"

  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("ChurnPredictor")
      .config("spark.driver.memory", "4g")
      .master("local[*]")
      .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    val model = PipelineModel.load(ModelPath)
    println(s"Model loaded from $ModelPath\n")

    val schema = StructType(Seq(
      StructField("gender",           StringType),
      StructField("SeniorCitizen",    IntegerType),
      StructField("Partner",          StringType),
      StructField("Dependents",       StringType),
      StructField("tenure",           IntegerType),
      StructField("PhoneService",     StringType),
      StructField("MultipleLines",    StringType),
      StructField("InternetService",  StringType),
      StructField("OnlineSecurity",   StringType),
      StructField("OnlineBackup",     StringType),
      StructField("DeviceProtection", StringType),
      StructField("TechSupport",      StringType),
      StructField("StreamingTV",      StringType),
      StructField("StreamingMovies",  StringType),
      StructField("Contract",         StringType),
      StructField("PaperlessBilling", StringType),
      StructField("PaymentMethod",    StringType),
      StructField("MonthlyCharges",   DoubleType),
      StructField("TotalCharges",     DoubleType),
      StructField("Churn",            StringType)
    ))

    // Customer A — high-risk: month-to-month, fiber optic, no security add-ons, short tenure
    val customerA = Row(
      "Male", 0, "No", "No", 2, "Yes", "No",
      "Fiber optic", "No", "No", "No", "No", "Yes", "Yes",
      "Month-to-month", "Yes", "Electronic check",
      85.0, 170.0, "No"
    )

    // Customer B — low-risk: two-year contract, DSL, all add-ons, long tenure
    val customerB = Row(
      "Female", 0, "Yes", "Yes", 60, "Yes", "Yes",
      "DSL", "Yes", "Yes", "Yes", "Yes", "No", "No",
      "Two year", "No", "Bank transfer (automatic)",
      55.0, 3300.0, "No"
    )

    val inputDf = spark.createDataFrame(
      spark.sparkContext.parallelize(Seq(customerA, customerB)),
      schema
    )

    val results = model.transform(inputDf)
      .withColumn("churnProb", vector_to_array(col("probability")).getItem(1))
      .withColumn("stayProb",  vector_to_array(col("probability")).getItem(0))
      .select(
        "tenure", "Contract", "MonthlyCharges", "InternetService",
        "prediction", "churnProb", "stayProb"
      )
      .collect()

    val labels = Array("Customer A (High Risk Profile)", "Customer B (Low Risk Profile)")

    println("-" * 60)
    println("CHURN PREDICTION RESULTS")
    println("-" * 60)

    results.zip(labels).foreach { case (row, label) =>
      val verdict  = if (row.getDouble(4) == 1.0) "WILL CHURN" else "WILL NOT CHURN"
      val churnPct = "%.2f".format(row.getDouble(5) * 100)
      val stayPct  = "%.2f".format(row.getDouble(6) * 100)
      println(s"\n$label")
      println(s"  Tenure          : ${row.getInt(0)} months")
      println(s"  Contract        : ${row.getString(1)}")
      println(s"  Monthly Charges : $$${row.getDouble(2)}")
      println(s"  Internet Service: ${row.getString(3)}")
      println(s"  Prediction      : $verdict")
      println(s"  Churn Prob      : $churnPct%")
      println(s"  Stay Prob       : $stayPct%")
    }

    println("\n" + "-" * 60)
    spark.stop()
    println("Prediction complete.")
  }
}
