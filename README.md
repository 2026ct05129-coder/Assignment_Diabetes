# Predicting 30-Day Hospital Readmission of Diabetic Patients

Machine Learning – Assignment 2 (M.Tech AIML, BITS Pilani WILP)

---

## 1. Problem statement

Hospital readmission within 30 days of discharge is costly for hospitals and is often a sign that
a patient's care was not complete. The goal of this project is to predict, **at the time of
discharge**, whether a diabetic patient will be **readmitted within 30 days** (`1`) or not (`0`),
using the demographics, admission details, diagnoses, lab tests and medications recorded during the
hospital stay.

This is a **binary classification** problem with a strongly **imbalanced** target (about 9% positives).
Five classification models are trained on the same data and compared using Accuracy, AUC,
Precision, Recall, F1 score and the Matthews Correlation Coefficient (MCC).

---

## 2. Dataset description

| Item | Details |
|---|---|
| Name | Diabetes 130-US Hospitals for Years 1999–2008 |
| Source | UCI Machine Learning Repository, dataset id 296 – <https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008> |
| Original paper | Strack B. et al. (2014), *Impact of HbA1c Measurement on Hospital Readmission Rates*, BioMed Research International |
| Raw size | 101,766 hospital encounters × 50 columns (130 US hospitals, 1999–2008) |
| Size after cleaning | 69,970 encounters (one per patient) × 44 features + target |
| Target variable | `readmitted` (`<30`, `>30`, `NO`) → converted to `readmit_30d` = 1 if `<30`, else 0 |

**Why this dataset was chosen**

* It is a real clinical dataset with a clear, useful prediction task.
* It meets every assignment requirement: 47 usable features (≥ 12), 101,766 rows (≥ 1,000),
  genuine missing values, and a clearly imbalanced target.
* It has a **mix of numeric and categorical features**, so missing-value handling, categorical
  encoding and scaling all have real work to do.
* It has a hidden "duplicate" problem (the same patient appears many times), which has to be
  handled to avoid data leakage.

**Feature types (44 features used)**

| Type | Count | Features |
|---|---|---|
| Numeric | 9 | `age_years` (from age bracket), `time_in_hospital`, `num_lab_procedures`, `num_procedures`, `num_medications`, `number_outpatient`, `number_emergency`, `number_inpatient`, `number_diagnoses` |
| Categorical – demographics / admin | 7 | `race`, `gender`, `admission_type_id`, `discharge_disposition_id`, `admission_source_id`, `payer_code`, `medical_specialty` |
| Categorical – diagnoses | 3 | `diag_1`, `diag_2`, `diag_3` (ICD-9 codes grouped into 9 disease groups) |
| Categorical – lab results | 2 | `max_glu_serum`, `A1Cresult` (`None` = test not done, `Norm`, `>7`, `>8`, …) |
| Categorical – medications | 23 | `metformin`, `insulin`, `glipizide`, … (`No` / `Steady` / `Up` / `Down`) |

**Missing values in the raw data** (`?` = missing)

| Column | Missing % | Handling |
|---|---|---|
| `weight` | 96.86 % | column dropped – too little information |
| `medical_specialty` | 49.08 % | filled with category `"Unknown"` |
| `payer_code` | 39.56 % | filled with category `"Unknown"` |
| `race` | 2.23 % | filled with category `"Unknown"` |
| `diag_3` / `diag_2` / `diag_1` | 1.40 / 0.35 / 0.02 % | filled with category `"Unknown"` |

**Class distribution (class imbalance examined)**

| Split | Rows | Not readmitted < 30 d | Readmitted < 30 d |
|---|---|---|---|
| Raw data (all encounters) | 101,766 | 88.84 % | 11.16 % |
| After cleaning | 69,970 | 91.03 % | **8.97 %** |
| Train (80 %) | 55,976 | 91.03 % | 8.97 % |
| Test (20 %) | 13,994 | 91.03 % | 8.97 % |

![Class distribution](results/class_distribution.png)

The data is imbalanced at roughly **10 : 1**. A model that always predicts "not readmitted"
already reaches about 91 % accuracy, so **accuracy alone is misleading** here. AUC, F1 and MCC
are the more informative metrics. To counter the imbalance, Logistic Regression, Decision Tree and
Random Forest use `class_weight="balanced"`.

---

## 3. GitHub repository link

**Repository:** `https://github.com/2026ct05129-coder/Assignment_Diabetes`

```
Assignment_Diabetes/
│-- README.md
│-- requirements.txt
│-- test_data.csv                  # 20 % stratified test split (13,994 rows, cleaned features + target)
│-- data/
│   │-- diabetic_data.csv          # raw UCI data
│   └-- IDS_mapping.csv            # meaning of the admission / discharge ID codes
│-- model/
│   │-- data_prep.py               # loading, cleaning, preprocessing pipeline, train-test split
│   │-- evaluation.py              # shared train / evaluate / save routine and metric calculation
│   │-- logistic_regression.py     # Model 1
│   │-- decision_tree.py           # Model 2
│   │-- knn.py                     # Model 3
│   │-- naive_bayes.py             # Model 4
│   │-- random_forest.py           # Model 5 (ensemble)
│   │-- run_all_models.py          # trains all 5 models and writes the comparison table
│   │-- plot_results.py            # metric charts and confusion matrices
│   └-- saved_models/              # trained pipelines (*.joblib), one per model
└-- results/
    │-- model_comparison.csv       # final metrics table
    │-- metrics/*.json             # metrics + hyper-parameters of each model
    └-- *.png                      # charts
```

### How to run

```bash
pip install -r requirements.txt

python model/data_prep.py        # Step 1-2: data summary, preprocessing, writes test_data.csv
python model/run_all_models.py   # Step 3  : trains + evaluates all 5 models
python model/plot_results.py     # charts for the README
```

Each model can also be run on its own, e.g. `python model/random_forest.py`.
Run every command from the `Assignment_Diabetes` folder. The whole run takes about 1 minute.

### Preprocessing steps

1. **Missing values:** `?` is read as missing. In `max_glu_serum` / `A1Cresult` the text `None` means
   "test not performed" and is kept as its own category (it is *not* missing).
   `weight` is dropped (97 % missing). Other categorical gaps → `"Unknown"`, numeric gaps → median.
2. **Duplicates:** there are no exactly identical rows, but **30,248 encounters are repeat visits** of
   patients already in the data. Only the **first encounter of each patient** is kept, so the same
   patient can never be in both the training and test set (prevents leakage). 101,766 → 71,518 rows.
3. **Irrelevant records:** encounters where the patient died or was discharged to hospice
   (discharge codes 11, 13, 14, 19, 20, 21) are removed, since they cannot be readmitted. 3 rows with
   gender `Unknown/Invalid` are removed. → 69,970 rows.
4. **Feature engineering:** age bracket `[70-80)` → 75; the ~700 ICD-9 diagnosis codes are grouped
   into 9 disease groups (Circulatory, Respiratory, Digestive, Diabetes, Injury, Musculoskeletal,
   Genitourinary, Neoplasms, Other); the coded ID columns are treated as categories; ID columns and the
   two constant columns (`examide`, `citoglipton`) are dropped.
5. **Encoding:** one-hot encoding for all 35 categorical features. Categories seen fewer than 100
   times in the training data are merged into one "infrequent" column. 44 features → 184 columns.
6. **Scaling:** `StandardScaler` on the 9 numeric features for Logistic Regression, kNN and Naive Bayes.
   The tree models (Decision Tree, Random Forest) use unscaled values because they do not need scaling.
7. **Train-test split:** 80 : 20, **stratified** on the target, fixed `random_state = 42`.
8. **No leakage:** imputers, encoder and scaler sit inside a scikit-learn `Pipeline` together with the
   model, so they are **fitted on the training data only** and then applied to the test data.

### Model configurations

| Model | Key hyper-parameters | Scaled input |
|---|---|---|
| Logistic Regression | `C=0.5`, `solver="lbfgs"`, `max_iter=2000`, `class_weight="balanced"` | Yes |
| Decision Tree | `max_depth=8`, `min_samples_leaf=50`, `class_weight="balanced"` | No |
| kNN | `n_neighbors=25`, `weights="distance"` (Euclidean) | Yes |
| Naive Bayes | `GaussianNB(var_smoothing=1e-2)` | Yes |
| Random Forest (Ensemble) | `n_estimators=300`, `max_depth=12`, `min_samples_leaf=20`, `class_weight="balanced_subsample"` | No |

`random_state = 42` everywhere it applies.

---

## 4. Models used

Precision, Recall and F1 are reported for the positive class (readmitted < 30 days).
AUC is calculated from the predicted probabilities. All numbers are on the **20 % test set (13,994 patients)**.

### Comparison table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.6581 | 0.6466 | 0.1381 | 0.5363 | 0.2196 | 0.1238 |
| Decision Tree | 0.5987 | 0.6242 | 0.1246 | 0.5769 | 0.2050 | 0.1031 |
| kNN | 0.9102 | 0.5727 | 0.0000 | 0.0000 | 0.0000 | -0.0027 |
| Naive Bayes | 0.7900 | 0.6335 | 0.1605 | 0.3171 | 0.2131 | 0.1150 |
| Random Forest (Ensemble) | 0.7013 | **0.6526** | 0.1489 | 0.4940 | **0.2288** | **0.1348** |

### Visualisation of the metrics

![Metrics bar chart](results/metrics_bar_chart.png)

![Metrics heatmap](results/metrics_heatmap.png)

![Confusion matrices](results/confusion_matrices.png)

### Observations on model performance

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Second-best model overall (AUC 0.647, MCC 0.124), very close to Random Forest. With balanced class weights it finds 54 % of the readmitted patients (recall 0.536), but only about 1 in 7 of the patients it flags is actually readmitted (precision 0.138). Because a simple linear model performs almost as well as the ensemble, most of the usable signal in this data seems to be simple and additive. |
| Decision Tree | Highest recall (0.577, catches 724 of 1,255 readmissions), but it also produces the most false alarms (5,085). That gives it the lowest accuracy (0.599), the lowest MCC among the useful models (0.103) and the lowest AUC apart from kNN. A single tree is high-variance, and even with depth 8 and 50-sample leaves its splits do not generalise as well as the averaged forest. |
| kNN | Shows the **accuracy paradox**: it has the highest accuracy (0.910), yet it predicts "not readmitted" for 13,993 of 13,994 patients, so Precision, Recall and F1 are 0 and MCC ≈ 0. Its accuracy equals the majority-class share (91 %). kNN has no class-weight option, so in 184 mostly one-hot dimensions the neighbourhood of almost every patient is dominated by the majority class. It also has the lowest AUC (0.573). |
| Naive Bayes | The most "conservative" of the useful models: highest precision (0.161) and second-highest accuracy (0.790), but it finds only 32 % of readmissions. Its AUC (0.634) is reasonable even though its independence assumption is clearly violated (for example, the 23 medication columns and `change` / `diabetesMed` are related). |
| Random Forest (Ensemble) | Best AUC (0.653), F1 (0.229) and MCC (0.135). Averaging 300 trees beats the single Decision Tree on every metric except recall (accuracy +10 points, AUC +0.03, MCC +0.03), which shows how bagging reduces variance. It is still only slightly better than Logistic Regression. |
| **Overall Winner for your dataset?** | **Random Forest (Ensemble)**: best on the imbalance-aware metrics (AUC, F1, MCC), with Logistic Regression a close second. Note that all models are weak (MCC < 0.14, AUC ≈ 0.65), which matches published results for this dataset: 30-day readmission is hard to predict from these administrative features alone. Accuracy is not a useful metric here, as the kNN result shows. |

---

## 5. Notes

* All results are reproducible: fixed random seeds, stratified split, and preprocessing fitted only on the training data.
* `test_data.csv` contains the cleaned test split (before encoding/scaling). The saved pipelines in
  `model/saved_models/` can be loaded with `joblib.load(...)` and applied directly to it.
