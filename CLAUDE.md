# Churn Project — Scala/Spark Rebuild

Academic project for 22AIE312 Big Data Analytics (Amritapuri).
Rebuilds the sibling PySpark project (`/home/adithyx/churn_project/`) using native Spark throughout — no Pandas, no sklearn anywhere in the Scala code.

## File Map

| File | Role | Status |
|------|------|--------|
| `build.sbt` | SBT config — Spark 4.1.1, Scala 2.13.17 | Done |
| `project/build.properties` | SBT version 1.9.8 | Done |
| `src/.../DataLoader.scala` | Load CSV, fix TotalCharges blanks (median imputation via `approxQuantile`), drop customerID | Done |
| `src/.../EDA.scala` | 10 Spark aggregations → CSVs in `outputs/eda_stats/` | Done |
| `src/.../ChurnPipeline.scala` | StringIndexer×15 → VectorAssembler → StandardScaler → RF + LR; Spark MLlib evaluators; saves model | Done |
| `src/.../Predict.scala` | Loads saved PipelineModel, runs two hardcoded profiles | Done |
| `viz/plot.py` | Pure Python/matplotlib — reads EDA CSVs, saves 7 plots to `outputs/plots/` | Done |

## Abstract Requirements

- Dataset: 7,043 customers, 21 features, binary Churn
- **Target metrics:** AUC-ROC ≥ 0.83, precision@top20% ≥ 0.45 (Random Forest)
- Must demonstrate: Spark MLlib pipeline, distributed feature engineering, ensemble learning

## Confirmed Results (end-to-end verified 2026-05-04)

| Metric | RandomForest | LogisticReg | Target | Status |
|--------|-------------|-------------|--------|--------|
| AUC-ROC | 0.8534 | 0.8439 | ≥ 0.83 | PASS |
| Accuracy | 0.7978 | 0.8015 | — | — |
| F1 Score | 0.7860 | 0.7928 | — | — |
| Prec@Top20% | 0.6580 | 0.6729 | ≥ 0.45 | PASS |

All 4 run steps confirmed working in order: EDA → ChurnPipeline → Predict → viz/plot.py.

## Constraints

- **Zero Pandas on raw data.** `viz/plot.py` is the only Python file, and it reads only pre-computed CSVs.
- **Zero sklearn.** All evaluation uses `BinaryClassificationEvaluator` and `MulticlassClassificationEvaluator`.
- EDA outputs are Spark-style directories (`outputs/eda_stats/<name>/part-*.csv`).

## How to Run

```bash
# 1 — EDA (produces outputs/eda_stats/)
sbt "runMain churn.EDA"

# 2 — Train & evaluate (produces outputs/churn_rf_model/ and outputs/metrics/)
sbt "runMain churn.ChurnPipeline"

# 3 — Inference on two sample customers (requires step 2 first)
sbt "runMain churn.Predict"

# 4 — Generate plots (requires step 1 and 2 first)
python3 viz/plot.py
```

## Output Locations

| Output | Path |
|--------|------|
| EDA CSVs | `outputs/eda_stats/<name>/part-*.csv` |
| Model | `outputs/churn_rf_model/` |
| Metrics CSVs | `outputs/metrics/model_metrics/` and `outputs/metrics/feature_importances/` |
| Plots | `outputs/plots/*.png` |

## Notes

- `run / fork := true` in `build.sbt` — required for Spark's JVM to start cleanly under SBT.
- **`scalaVersion` must be exactly `2.13.17`** — Spark 4.1.1 was compiled against Scala 2.13.17. Using 2.13.12 or 2.13.16 causes a runtime `NoSuchMethodError` on `MurmurHash3.caseClassHash$default$2` during query analysis. Do not downgrade the Scala patch version.
- `viz/plot.py` depends on `matplotlib` and `pandas` — install with `pip install matplotlib pandas`.
