[README.md](https://github.com/user-attachments/files/25742126/README.md)
# 🏥 Insurance Charges Prediction with PySpark ML

> End-to-end Machine Learning pipeline built with **PySpark** and **Spark MLlib** to predict insurance charges based on patient demographics and health indicators.

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![PySpark](https://img.shields.io/badge/PySpark-Spark%20ML-orange?logo=apachespark)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

---

## 📌 Overview

This project builds a **regression pipeline** using PySpark ML to predict individual medical insurance costs. It covers the full data engineering and ML workflow: data loading, quality checks, feature engineering, model training, evaluation and comparison.

**Two models are compared:**
- **Linear Regression** (with default and regularized parameters)
- **Random Forest Regressor** (with hyperparameter tuning)

**Key finding:** Feature engineering (`bmi × smoker` interaction) dramatically improves model performance, proving that domain-informed transformations outperform raw feature tuning.

---

## 🏗️ Pipeline Architecture

```
insurance.csv
     │
     ▼
┌─────────────────────┐
│  Data Loading        │  SparkSession · CSV InferSchema
├─────────────────────┤
│  Data Quality        │  Nulls · NaNs · Duplicates check
├─────────────────────┤
│  Encoding            │  StringIndexer · OneHotEncoder
├─────────────────────┤
│  Feature Engineering │  bmi_smoker · age² · bmi_smoker_age
├─────────────────────┤
│  VectorAssembler     │  Features vector creation
├─────────────────────┤
│  Train / Test Split  │  80/20 split (seed=2022)
├─────────────────────┤
│  Model Training      │  LinearRegression · RandomForest
├─────────────────────┤
│  Evaluation          │  RMSE · R² · MAE · Variance
└─────────────────────┘
```

---

## 📊 Dataset

| Feature    | Type        | Description                        |
|------------|-------------|-------------------------------------|
| `age`      | Integer     | Age of the insured                  |
| `sex`      | Categorical | Gender (male/female)                |
| `bmi`      | Float       | Body Mass Index                     |
| `children` | Integer     | Number of dependents                |
| `smoker`   | Categorical | Smoking status (yes/no)             |
| `region`   | Categorical | US residential region               |
| `charges`  | Float       | **Target** — Individual medical costs |

**Source:** [Kaggle – Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance)

---

## ⚙️ Tech Stack

| Tool              | Usage                                      |
|-------------------|--------------------------------------------|
| **PySpark**       | Distributed data processing                |
| **Spark MLlib**   | ML Pipeline, Regression models             |
| **StringIndexer** | Categorical → Numeric encoding             |
| **OneHotEncoder** | Sparse vector encoding                     |
| **VectorAssembler** | Feature vector creation                  |
| **Pipeline**      | End-to-end ML workflow                     |
| **Matplotlib**    | Visualization (scatter, correlation plots) |
| **Pandas**        | Conversion for plotting                    |

---

## 🔬 Feature Engineering

Three engineered features were tested to capture non-linear relationships:

| Feature           | Formula                    | Rationale                                      |
|-------------------|----------------------------|-------------------------------------------------|
| `bmi_smoker`      | `bmi × smoker_index`      | Captures the cost amplification of BMI for smokers |
| `age_squared`     | `age²`                    | Models the non-linear growth of charges with age |
| `bmi_smoker_age`  | `bmi × smoker_index × age`| Triple interaction for age-dependent smoker costs |

**`bmi_smoker` proved to be the most impactful feature**, significantly boosting the R² across both models.

---

## 📈 Results Summary

| Model                              | R²     | RMSE     |
|-------------------------------------|--------|----------|
| Linear Regression (default)         | ~0.75  | ~6,100   |
| Linear Regression (regularized)     | ~0.75  | ~6,100   |
| LR + `bmi_smoker` feature           | **~0.86** | **~4,500** |
| Random Forest (default)             | ~0.85  | ~4,700   |
| Random Forest + `bmi_smoker`        | **~0.88** | **~4,200** |

> Regularization had minimal impact on Linear Regression. Feature engineering (`bmi_smoker`) was the game-changer for both models.

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install pyspark matplotlib pandas
```

### Run

```bash
# Launch Jupyter
jupyter notebook Insurance Charges Prediction — PySpark ML Pipeline.ipynb

# Or run with spark-submit
spark-submit Insurance Charges Prediction — PySpark ML Pipeline.py
```

---

## 📁 Project Structure

```
├── Insurance Charges Prediction — PySpark ML Pipeline.ipynb   # Main notebook (full pipeline)
├── insurance.csv          # Dataset
└── README.md
```

---

## 📝 Key Takeaways

1. **Data quality first** — Spark SQL functions (`isNull`, `isnan`, `dropDuplicates`) ensure clean data before modeling.
2. **Feature engineering > hyperparameter tuning** — The `bmi × smoker` interaction improved R² by +11 points, more than any parameter change.
3. **Spark ML Pipelines** — Chaining transformers and estimators (StringIndexer → OHE → Assembler → Model) ensures reproducibility and clean code.
4. **Random Forest** generalizes better than Linear Regression on this dataset, especially with engineered features.

---

## 👤 Author

**Amine Harkane**
- LinkedIn: [linkedin.com/in/aharkane](https://www.linkedin.com/in/aharkane)
- GitHub: [github.com/aharkane](https://github.com/aharkane)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
