# Water Quality Prediction and Analysis using Machine Learning

**VOIS AICTE Internship Major Project (Batch 2: 2026–2027)**

---

## 1. Project Introduction

Access to safe drinking water is essential for public health. Determining whether water is potable depends on multiple chemical, physical, and treatment-related measurements evaluated together. This project builds an end-to-end Machine Learning workflow and an interactive **Streamlit** web application to analyze water quality data and predict whether a water sample is **Potable (`1`)** or **Non-Potable (`0`)**.

---

## 2. Problem Statement

Raw water-quality spreadsheets do not immediately reveal how individual measurements relate to potability, and real-world datasets contain missing values and class imbalance. The objective is to clean and prepare the official dataset without data leakage, explore feature distributions and relationships, train classification models using Scikit-learn pipelines, evaluate them using appropriate metrics, and deploy the best model in a clean web dashboard.

---

## 3. Objectives

- Load and inspect the official `water_potability.csv` dataset (shape, data types, missing values, duplicates, and class balance).
- Handle missing values using **Median Imputation** inside **Scikit-learn Pipelines** after a stratified train-test split to avoid data leakage.
- Visualize class distribution, missing values, pH distribution, feature correlations, and comparisons between potable and non-potable samples.
- Train and compare **Logistic Regression**, **Decision Tree Classifier**, and **Random Forest Classifier**.
- Evaluate all models using **Accuracy, Precision, Recall, F1-Score, Confusion Matrix, and Classification Report**.
- Analyze **Feature Importance** from tree-based models.
- Save the best trained pipeline with **Joblib** and build a clean, light-themed **Streamlit** web application for interactive screening predictions.

---

## 4. Dataset Description

- **Source File:** `data/water_potability.csv` (Official VOIS Project Dataset)
- **Shape:** `3,276` rows × `10` columns (`9` numeric features + `1` binary target)
- **Duplicate Records:** `0`
- **Target Variable (`Potability`):**
  - `0` — Non-Potable: **1,998 samples (60.99%)**
  - `1` — Potable: **1,278 samples (39.01%)**
- **Missing Values:**
  - `Sulfate`: **781** missing (**23.84%**)
  - `ph`: **491** missing (**14.99%**)
  - `Trihalomethanes`: **162** missing (**4.95%**)
  - All other columns have `0` missing values.

| Feature | Description |
| :--- | :--- |
| `ph` | Acidity or alkalinity level of water (0 to 14) |
| `Hardness` | Capacity of water to precipitate soap (mg/L) |
| `Solids` | Total dissolved solids (ppm) |
| `Chloramines` | Concentration of chloramines disinfectant (ppm) |
| `Sulfate` | Dissolved sulfate concentration (mg/L) |
| `Conductivity` | Electrical conductivity of water (uS/cm) |
| `Organic_carbon` | Total organic carbon (ppm) |
| `Trihalomethanes` | Chlorination byproducts concentration (ug/L) |
| `Turbidity` | Measure of light-scattering suspended particles (NTU) |
| `Potability` | Target variable (`1` = Potable, `0` = Non-Potable) |

---

## 5. Technologies Used

- **Python**
- **Pandas** & **NumPy** (data handling and numerical computation)
- **Matplotlib** & **Seaborn** (exploratory data visualization)
- **Scikit-learn** (pipelines, imputation, scaling, model training & evaluation)
- **Jupyter Notebook** (documented step-by-step analysis)
- **Streamlit** (interactive web application)
- **Joblib** (model and pipeline serialization)

---

## 6. Project Structure

```text
Water_Quality_Prediction/
├── .streamlit/
│   └── config.toml
├── data/
│   └── water_potability.csv
├── models/
│   ├── best_water_quality_model.joblib
│   └── model_metadata.json
├── notebooks/
│   └── Water_Quality_Prediction.ipynb
├── src/
│   ├── __init__.py
│   └── ml_pipeline.py
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 7. Installation Instructions

1. Navigate to the project directory:
   ```bash
   cd Water_Quality_Prediction
   ```
2. (Recommended) Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 8. How to Run the Project

### A. Train & Save the Best Model Pipeline
```bash
python train_model.py
```
This runs the stratified 80/20 split, trains all 3 Scikit-learn pipelines, prints the evaluation table, and saves `models/best_water_quality_model.joblib` along with `models/model_metadata.json`.

### B. Open the Jupyter Notebook
```bash
jupyter notebook notebooks/Water_Quality_Prediction.ipynb
```

### C. Launch the Streamlit Web Application
```bash
streamlit run app.py
```
Then open the local URL displayed in your terminal (typically `http://localhost:8501`).

---

## 9. Model Evaluation Results

All models were trained on `2,620` training samples and evaluated on `656` stratified test samples (`random_state=42`, `class_weight="balanced"`, median imputation inside Scikit-learn `Pipeline`):

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest Classifier** *(Selected Best)* | **0.6418** | **0.5544** | **0.4180** | **0.4766** |
| Decision Tree Classifier | 0.5945 | 0.4797 | 0.4609 | 0.4701 |
| Logistic Regression | 0.5244 | 0.4146 | 0.5312 | 0.4658 |

**Top Influential Features (Random Forest Feature Importance):**
1. `ph` (`0.1301`)
2. `Sulfate` (`0.1261`)
3. `Hardness` (`0.1190`)
4. `Chloramines` (`0.1161`)
5. `Solids` (`0.1132`)

---

## 10. Project Limitations & Water Safety Disclaimer

- **Moderate Classification Accuracy:** Even the best model achieves ~64.18% accuracy and 0.4766 F1-score because chemical/physical measurements overlap substantially between Potable and Non-Potable samples in this dataset.
- **No Microbiological or Heavy-Metal Features:** The dataset does not measure pathogens (such as *E. coli*, bacteria, or viruses), heavy metals (lead, arsenic, mercury), or pesticides that determine real-world drinking water safety.
- **Missing Data Imputation:** Significant missing values in `Sulfate` (23.84%) and `ph` (14.99%) are imputed with training-set medians, which introduces approximation uncertainty.
- **Educational Screening Only:** This application and model are designed strictly for **educational machine learning analysis and early screening demonstration**. Predictions **do not guarantee** that water is safe to drink and **cannot replace official laboratory water testing**.
