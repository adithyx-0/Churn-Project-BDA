package churn

import org.apache.spark.ml.{Pipeline, PipelineStage}
import org.apache.spark.ml.classification.{
  LogisticRegression, RandomForestClassificationModel, RandomForestClassifier
}
import org.apache.spark.ml.evaluation.{BinaryClassificationEvaluator, MulticlassClassificationEvaluator}
import org.apache.spark.ml.feature.{StandardScaler, StringIndexer, VectorAssembler}
import org.apache.spark.ml.functions.vector_to_array
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._
import java.io.File

object ChurnPipeline {

  val ModelPath: String = "outputs/churn_rf_model"

  private val DataPath   = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
  private val MetricsDir = "outputs/metrics"

  val categoricalCols: Seq[String] = Seq(
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod"
  )
  val numericalCols: Seq[String] = Seq("tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen")

  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("CustomerChurnPrediction")
      .config("spark.driver.memory", "4g")
      .master("local[*]")
      .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    new File(MetricsDir).mkdirs()
    new File("outputs").mkdirs()

    val df = DataLoader.load(spark, DataPath)
    println(s"Spark ${spark.version} | Rows: ${df.count()} | Cols: ${df.columns.length}")

    println("\nChurn distribution:")
    df.groupBy("Churn").count().orderBy("Churn").show()

    println("Numeric statistics:")
    df.select("tenure", "MonthlyCharges", "TotalCharges").describe().show()

    val Array(trainDf, testDf) = df.randomSplit(Array(0.8, 0.2), seed = 42)
    println(s"Train: ${trainDf.count()} | Test: ${testDf.count()}")

    val shared = buildSharedStages()

    // --- Random Forest ---
    val rf = new RandomForestClassifier()
      .setLabelCol("label").setFeaturesCol("features")
      .setNumTrees(100).setMaxDepth(10).setSeed(42)

    println("\nTraining Random Forest...")
    val rfModel = new Pipeline().setStages((shared :+ rf).toArray).fit(trainDf)
    println("Random Forest complete")

    // --- Logistic Regression ---
    val lr = new LogisticRegression()
      .setLabelCol("label").setFeaturesCol("features").setMaxIter(100)

    println("Training Logistic Regression...")
    val lrModel = new Pipeline().setStages((shared :+ lr).toArray).fit(trainDf)
    println("Logistic Regression complete")

    // --- Predictions ---
    val rfPreds = rfModel.transform(testDf)
    val lrPreds = lrModel.transform(testDf)

    // --- Spark MLlib evaluators ---
    val aucEval = new BinaryClassificationEvaluator()
      .setLabelCol("label").setMetricName("areaUnderROC")
    val accEval = new MulticlassClassificationEvaluator()
      .setLabelCol("label").setMetricName("accuracy")
    val f1Eval  = new MulticlassClassificationEvaluator()
      .setLabelCol("label").setMetricName("f1")

    val rfAuc    = aucEval.evaluate(rfPreds)
    val lrAuc    = aucEval.evaluate(lrPreds)
    val rfAcc    = accEval.evaluate(rfPreds)
    val lrAcc    = accEval.evaluate(lrPreds)
    val rfF1     = f1Eval.evaluate(rfPreds)
    val lrF1     = f1Eval.evaluate(lrPreds)
    val rfPrec20 = precisionAtTop20(rfPreds)
    val lrPrec20 = precisionAtTop20(lrPreds)

    val rfAucStatus  = if (rfAuc >= 0.83) "PASS" else "FAIL"
    val rfPrecStatus = if (rfPrec20 >= 0.45) "PASS" else "FAIL"

    println("\n" + "=" * 52)
    println("MODEL EVALUATION RESULTS")
    println("=" * 52)
    println("%-18s %14s %14s".format("Metric", "RandomForest", "LogisticReg"))
    println("-" * 52)
    println("%-18s %14.4f %14.4f".format("AUC-ROC",      rfAuc,    lrAuc))
    println("%-18s %14.4f %14.4f".format("Accuracy",     rfAcc,    lrAcc))
    println("%-18s %14.4f %14.4f".format("F1 Score",     rfF1,     lrF1))
    println("%-18s %14.4f %14.4f".format("Prec@Top20%",  rfPrec20, lrPrec20))
    println("=" * 52)
    println(s"AUC-ROC >= 0.83:     $rfAucStatus")
    println(s"Prec@Top20% >= 0.45: $rfPrecStatus")

    // --- Feature importances ---
    val featureCols = (categoricalCols.map(_ + "_idx") ++ numericalCols).toArray
    val importances = rfModel.stages.last
      .asInstanceOf[RandomForestClassificationModel]
      .featureImportances.toArray

    import spark.implicits._
    val fiDf = featureCols.zip(importances).toSeq
      .toDF("Feature", "Importance")
      .orderBy(desc("Importance"))

    println("\nTop 10 Feature Importances:")
    fiDf.show(10, truncate = false)

    fiDf.coalesce(1).write
      .option("header", "true")
      .mode("overwrite")
      .csv(s"$MetricsDir/feature_importances")

    // --- Metrics CSV ---
    Seq(
      ("RandomForest",       rfAuc, rfAcc, rfF1, rfPrec20),
      ("LogisticRegression", lrAuc, lrAcc, lrF1, lrPrec20)
    ).toDF("model", "auc_roc", "accuracy", "f1_score", "precision_at_top20pct")
      .coalesce(1).write
      .option("header", "true")
      .mode("overwrite")
      .csv(s"$MetricsDir/model_metrics")

    println(s"\nMetrics saved to $MetricsDir/")

    // --- Save model ---
    rfModel.write.overwrite().save(ModelPath)
    println(s"Model saved to $ModelPath")

    spark.stop()
    println("Pipeline complete")
  }

  def buildSharedStages(): Seq[PipelineStage] = {
    val indexers: Seq[PipelineStage] = categoricalCols.map { c =>
      new StringIndexer()
        .setInputCol(c).setOutputCol(c + "_idx").setHandleInvalid("keep")
    }
    val labelIndexer = new StringIndexer().setInputCol("Churn").setOutputCol("label")
    val assembler    = new VectorAssembler()
      .setInputCols((categoricalCols.map(_ + "_idx") ++ numericalCols).toArray)
      .setOutputCol("raw_features")
    val scaler = new StandardScaler()
      .setInputCol("raw_features").setOutputCol("features")
    indexers ++ Seq[PipelineStage](labelIndexer, assembler, scaler)
  }

  private def precisionAtTop20(preds: DataFrame): Double = {
    val total  = preds.count()
    val top20n = math.max(1, (total * 0.2).toInt)
    val hits   = preds
      .withColumn("churnProb", vector_to_array(col("probability")).getItem(1))
      .orderBy(desc("churnProb"))
      .limit(top20n)
      .filter(col("label") === 1.0)
      .count()
    hits.toDouble / top20n
  }
}
